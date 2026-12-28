//! Comprehensive offline regression tests for GitHub Issue #30:
//! Persistent `openai_compat` embedding configuration, query-time remote embeddings
//! across CLI/HTTP/MCP/search, and Golden Invariant non-clobber guarantees.

use axum::extract::State;
use axum::http::StatusCode;
use axum::routing::post;
use axum::{Json, Router};
use panyaforge::brain::tokens::{create_guest_token, AuthContext, TokenPermission};
use panyaforge::brain::types::{
    BrainChunk, BrainDocKind, EmbeddingConfig, RagQueryRequest, RetrievalMode,
};
use panyaforge::cli_brain::{run_rag_command, RagCommand};
use panyaforge::config::{atomic_write, StorePaths};
use panyaforge::mcp_brain::try_handle_brain_tool_scoped;
use panyaforge::rag::bm25::{bm25_index_path, Bm25Index};
use panyaforge::rag::vector::{
    embed_texts_openai_compat_strict_blocking, embedding_config_path, load_embedding_config,
    resolve_effective_embedding_config, save_embedding_config, validate_api_key_env,
    vector_index_path, VectorIndex,
};
use panyaforge::rag::{
    index_brain, index_brain_with_config, load_stats, query_rag, query_rag_adaptive,
    query_rag_adaptive_scoped, query_rag_scoped, rag_stats_path, similar_chunks,
    similar_chunks_scoped, sync_doc_chunks_incremental, upsert_chunks_into_indexes,
};
use panyaforge::search::{unified_search, unified_search_scoped};
use panyaforge::server::{build_router, AppState};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::BTreeMap;
use std::fs;
use std::net::SocketAddr;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use tempfile::tempdir;
use tokio::net::TcpListener;

#[derive(Clone)]
struct MockEmbedState {
    calls: Arc<AtomicUsize>,
    last_batch_len: Arc<AtomicUsize>,
    dim: Arc<AtomicUsize>,
    fail_requests: Arc<AtomicBool>,
    seen_models: Arc<Mutex<Vec<String>>>,
}

impl MockEmbedState {
    fn new(dim: usize) -> Self {
        Self {
            calls: Arc::new(AtomicUsize::new(0)),
            last_batch_len: Arc::new(AtomicUsize::new(0)),
            dim: Arc::new(AtomicUsize::new(dim)),
            fail_requests: Arc::new(AtomicBool::new(false)),
            seen_models: Arc::new(Mutex::new(Vec::new())),
        }
    }

    fn call_count(&self) -> usize {
        self.calls.load(Ordering::SeqCst)
    }

    fn set_fail(&self, fail: bool) {
        self.fail_requests.store(fail, Ordering::SeqCst);
    }

    fn set_dim(&self, dim: usize) {
        self.dim.store(dim, Ordering::SeqCst);
    }
}

#[derive(Deserialize)]
struct MockEmbedReq {
    model: String,
    input: Vec<String>,
}

#[derive(Serialize)]
struct MockEmbedResp {
    data: Vec<MockEmbedItem>,
}

#[derive(Serialize)]
struct MockEmbedItem {
    index: usize,
    embedding: Vec<f32>,
}

/// Deterministic topic-aware unit vector of length `dim` (e.g. 1024) so semantically
/// related texts share high positive cosine similarity while unrelated texts are orthogonal.
fn deterministic_semantic_vec(text: &str, dim: usize) -> Vec<f32> {
    let lower = text.to_ascii_lowercase();
    let mut vec = vec![0.0_f32; dim];

    let topics: &[(&[&str], usize)] = &[
        (&["quantum", "photon", "entanglement", "qubit"], 0),
        (&["mango", "sticky", "rice", "coconut", "dessert"], 64),
        (&["zephyr", "turbine", "aerodynamics", "blade"], 128),
        (&["nebula", "pulsar", "supernova", "cosmos"], 192),
        (&["cobalt", "battery", "cathode", "lithium"], 256),
    ];

    let mut matched = false;
    for (keywords, base) in topics {
        if keywords.iter().any(|kw| lower.contains(kw)) {
            matched = true;
            for offset in 0..16 {
                vec[(base + offset) % dim] += 1.0;
            }
        }
    }

    if !matched {
        // Fallback deterministic non-zero unit vector in a disjoint band.
        let mut h: u64 = 0xcbf2_9ce4_8422_2325;
        for b in lower.as_bytes() {
            h ^= u64::from(*b);
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
        let slot = 320 + ((h as usize) % (dim.saturating_sub(320).max(1)));
        vec[slot % dim] = 1.0;
    }

    let norm: f32 = vec.iter().map(|v| v * v).sum::<f32>().sqrt();
    if norm > 0.0 {
        for v in &mut vec {
            *v /= norm;
        }
    }
    vec
}

async fn mock_embeddings_handler(
    State(state): State<MockEmbedState>,
    Json(req): Json<MockEmbedReq>,
) -> Result<Json<MockEmbedResp>, StatusCode> {
    state.calls.fetch_add(1, Ordering::SeqCst);
    state
        .last_batch_len
        .store(req.input.len(), Ordering::SeqCst);
    if let Ok(mut models) = state.seen_models.lock() {
        models.push(req.model);
    }

    if state.fail_requests.load(Ordering::SeqCst) {
        return Err(StatusCode::SERVICE_UNAVAILABLE);
    }

    let dim = state.dim.load(Ordering::SeqCst);
    let data = req
        .input
        .iter()
        .enumerate()
        .map(|(index, text)| MockEmbedItem {
            index,
            embedding: deterministic_semantic_vec(text, dim),
        })
        .collect();
    Ok(Json(MockEmbedResp { data }))
}

struct MockEmbedServer {
    endpoint_url: String,
    state: MockEmbedState,
    handle: tokio::task::JoinHandle<()>,
}

impl MockEmbedServer {
    async fn start(dim: usize) -> Self {
        let state = MockEmbedState::new(dim);
        let app = Router::new()
            .route("/v1/embeddings", post(mock_embeddings_handler))
            .with_state(state.clone());
        let listener = TcpListener::bind("127.0.0.1:0")
            .await
            .expect("bind mock embed server");
        let addr: SocketAddr = listener.local_addr().expect("mock local_addr");
        let handle = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });
        Self {
            endpoint_url: format!("http://127.0.0.1:{}/v1", addr.port()),
            state,
            handle,
        }
    }

    fn stop(self) {
        self.handle.abort();
    }
}

fn make_chunk(id: &str, namespace: &str, title: &str, text: &str) -> BrainChunk {
    BrainChunk {
        id: id.to_string(),
        doc_id: format!("doc-{id}"),
        doc_title: title.to_string(),
        kind: BrainDocKind::Markdown,
        namespace: namespace.to_string(),
        source: "issue30-test".to_string(),
        source_path: None,
        section: "Body".to_string(),
        chunk_index: 0,
        total_chunks: 1,
        text: text.to_string(),
        token_estimate: text.split_whitespace().count().max(1),
        char_start: 0,
        char_end: text.len(),
        tags: vec!["issue30".to_string()],
        created_at: "2026-12-20T00:00:00Z".to_string(),
        content_hash: format!("hash-{id}"),
    }
}

fn write_chunks(paths: &StorePaths, chunks: &[BrainChunk]) {
    let mut buf = String::new();
    for chunk in chunks {
        buf.push_str(&serde_json::to_string(chunk).unwrap());
        buf.push('\n');
    }
    atomic_write(&panyaforge::brain::ingest::chunks_file(paths), buf.as_bytes()).unwrap();
}

fn snapshot_dir_tree(root: &Path) -> BTreeMap<String, Vec<u8>> {
    let mut out = BTreeMap::new();
    for entry in walkdir::WalkDir::new(root).into_iter().flatten() {
        if entry.file_type().is_file() {
            let rel = entry
                .path()
                .strip_prefix(root)
                .unwrap()
                .to_string_lossy()
                .to_string();
            let bytes = fs::read(entry.path()).unwrap_or_default();
            out.insert(rel, bytes);
        }
    }
    out
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_issue30_end_to_end_query_across_cli_http_mcp_search_and_restart() {
    let mock = MockEmbedServer::start(1024).await;
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().unwrap();

    let chunks = vec![
        make_chunk(
            "c-quantum",
            "alpha",
            "Quantum Optics Notes",
            "Entanglement of photon pairs inside a superconducting qubit cavity.",
        ),
        make_chunk(
            "c-mango",
            "alpha",
            "Thai Dessert Guide",
            "Sweet mango served over coconut sticky rice dessert.",
        ),
        make_chunk(
            "c-secret",
            "beta",
            "Beta Nebula Report",
            "Supernova pulsar nebula observations in the deep cosmos.",
        ),
    ];
    write_chunks(&paths, &chunks);

    // Index with openai_compat and CLI default dim=256; actual server output is 1024d.
    let cfg = EmbeddingConfig {
        provider: "openai_compat".to_string(),
        dim: 256,
        endpoint_url: Some(mock.endpoint_url.clone()),
        model: Some("bge-m3-test".to_string()),
        api_key_env: Some("ISSUE30_TEST_API_KEY".to_string()),
    };
    let stats = index_brain_with_config(&paths, &cfg)
        .await
        .expect("index_brain_with_config should succeed");
    assert_eq!(stats.embedding_provider, "openai_compat");
    assert_eq!(stats.embedding_dim, 1024);
    assert_eq!(stats.chunks_indexed, 3);

    // Verify persisted embedding_config.json (actual 1024d, 0o600 on Unix, no secrets).
    let cfg_path = embedding_config_path(&paths);
    assert!(cfg_path.is_file());
    let raw_cfg = fs::read_to_string(&cfg_path).unwrap();
    assert!(!raw_cfg.contains("allow_remote"));
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        let mode = fs::metadata(&cfg_path).unwrap().permissions().mode() & 0o777;
        assert_eq!(mode, 0o600, "embedding_config.json must have 0o600 mode");
    }

    let loaded_cfg = load_embedding_config(&paths)
        .unwrap()
        .expect("embedding_config.json should load");
    assert_eq!(loaded_cfg.provider, "openai_compat");
    assert_eq!(loaded_cfg.dim, 1024);
    assert_eq!(loaded_cfg.endpoint_url.as_deref(), Some(mock.endpoint_url.as_str()));
    assert_eq!(loaded_cfg.model.as_deref(), Some("bge-m3-test"));
    assert_eq!(loaded_cfg.api_key_env.as_deref(), Some("ISSUE30_TEST_API_KEY"));

    let loaded_vec = VectorIndex::load(&paths).unwrap().unwrap();
    assert_eq!(loaded_vec.provider(), "openai_compat");
    assert_eq!(loaded_vec.dim(), 1024);
    assert_eq!(loaded_vec.endpoint_url(), Some(mock.endpoint_url.as_str()));
    assert_eq!(loaded_vec.model(), Some("bge-m3-test"));
    assert_eq!(loaded_vec.api_key_env(), Some("ISSUE30_TEST_API_KEY"));

    // Simulate process restart with a fresh StorePaths handle.
    let restarted_paths = StorePaths::from_root(dir.path().to_path_buf());

    // 1. Library / CLI query_rag (Vector + Hybrid)
    let before = mock.state.call_count();
    let vec_resp = query_rag(
        &restarted_paths,
        &RagQueryRequest {
            query: "quantum entanglement".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    )
    .expect("query_rag vector mode should succeed");
    assert_eq!(mock.state.call_count(), before + 1);
    assert!(!vec_resp.hits.is_empty());
    assert_eq!(vec_resp.hits[0].chunk.id, "c-quantum");
    assert!(vec_resp.hits[0].vector_score > 0.5);

    let before = mock.state.call_count();
    let hyb_resp = query_rag(
        &restarted_paths,
        &RagQueryRequest {
            query: "coconut dessert".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    )
    .expect("query_rag hybrid mode should succeed");
    assert_eq!(mock.state.call_count(), before + 1);
    assert_eq!(hyb_resp.hits[0].chunk.id, "c-mango");
    assert!(hyb_resp.hits[0].vector_score > 0.5);

    // Also verify query_rag_adaptive and query_rag_adaptive_scoped call remote embedder.
    let before = mock.state.call_count();
    let (adapt_resp, _) = query_rag_adaptive(
        &restarted_paths,
        &RagQueryRequest {
            query: "quantum photon".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 2,
            ..RagQueryRequest::default()
        },
    )
    .expect("query_rag_adaptive should succeed");
    assert_eq!(mock.state.call_count(), before + 1);
    assert_eq!(adapt_resp.hits[0].chunk.id, "c-quantum");
    assert!(adapt_resp.hits[0].vector_score > 0.5);

    let alpha_scopes = vec!["alpha".to_string()];
    let before = mock.state.call_count();
    let (adapt_scoped, _) = query_rag_adaptive_scoped(
        &restarted_paths,
        &RagQueryRequest {
            query: "quantum photon".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 2,
            ..RagQueryRequest::default()
        },
        Some(alpha_scopes.as_slice()),
    )
    .expect("query_rag_adaptive_scoped should succeed");
    assert_eq!(mock.state.call_count(), before + 1);
    assert_eq!(adapt_scoped.hits[0].chunk.id, "c-quantum");
    assert!(adapt_scoped.hits.iter().all(|h| h.chunk.namespace == "alpha"));

    // 2. HTTP POST /api/rag/query (Admin + ReadOnly Guest with ZERO disk writes) & GET /api/rag/health
    let guest_ro = create_guest_token(
        &restarted_paths,
        "ro-guest",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create read-only guest token");

    let app_state = Arc::new(AppState::new(restarted_paths.clone()));
    let router = build_router(
        app_state,
        Arc::new(|_| "<html><body>ok</body></html>".to_string()),
    );
    let http_listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let http_addr = http_listener.local_addr().unwrap();
    let http_handle = tokio::spawn(async move {
        let _ = axum::serve(http_listener, router).await;
    });
    let http_base = format!("http://127.0.0.1:{}", http_addr.port());
    let http_client = reqwest::Client::new();

    // Admin HTTP /api/rag/query (vector + hybrid)
    for mode in ["vector", "hybrid"] {
        let before = mock.state.call_count();
        let resp = http_client
            .post(format!("{http_base}/api/rag/query"))
            .json(&json!({
                "query": "quantum photon",
                "mode": mode,
                "top_k": 3
            }))
            .send()
            .await
            .expect("http admin rag query");
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(mock.state.call_count(), before + 1);
        let hits = body["hits"].as_array().expect("hits array");
        assert!(!hits.is_empty());
        assert_eq!(hits[0]["chunk"]["id"], "c-quantum");
        assert!(hits[0]["vector_score"].as_f64().unwrap_or(0.0) > 0.5);
    }

    // ReadOnly Guest HTTP /api/rag/query: must use remote embeddings AND perform zero disk writes
    // (Note: bearer auth updates token last_used_at in tokens.json; verify rag/ directory has zero writes!)
    let rag_snapshot_before = snapshot_dir_tree(&restarted_paths.rag);
    for mode in ["vector", "hybrid"] {
        let before = mock.state.call_count();
        let resp = http_client
            .post(format!("{http_base}/api/rag/query"))
            .bearer_auth(&guest_ro.plaintext_token)
            .json(&json!({
                "query": "quantum photon",
                "mode": mode,
                "top_k": 3
            }))
            .send()
            .await
            .expect("http guest rag query");
        assert_eq!(resp.status(), StatusCode::OK);
        let body: Value = resp.json().await.unwrap();
        assert_eq!(mock.state.call_count(), before + 1);
        let hits = body["hits"].as_array().expect("hits array");
        assert!(!hits.is_empty());
        assert_eq!(hits[0]["chunk"]["id"], "c-quantum");
        assert!(hits[0]["vector_score"].as_f64().unwrap_or(0.0) > 0.5);
        assert!(hits.iter().all(|h| h["chunk"]["namespace"] == "alpha"));
    }
    let rag_snapshot_after = snapshot_dir_tree(&restarted_paths.rag);
    assert_eq!(
        rag_snapshot_before, rag_snapshot_after,
        "ReadOnly Guest HTTP query must cause zero disk writes under rag/"
    );

    // Scoped Guest GET /api/rag/health must report actual openai_compat 1024d (not fake 256d local_hash)
    let health_resp = http_client
        .get(format!("{http_base}/api/rag/health"))
        .bearer_auth(&guest_ro.plaintext_token)
        .send()
        .await
        .expect("http guest rag health");
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_json: Value = health_resp.json().await.unwrap();
    assert_eq!(health_json["vector_health"]["provider"], "openai_compat");
    assert_eq!(health_json["vector_health"]["dim"], 1024);
    assert_eq!(health_json["vector_health"]["count"], 2);

    // HTTP POST /api/rag/index rejects raw secret in api_key_env (400 Bad Request)
    // and rejects dim > 2048 for local_hash while allowing dim <= 8192 for openai_compat.
    let bad_secret_resp = http_client
        .post(format!("{http_base}/api/rag/index"))
        .json(&json!({
            "provider": "openai_compat",
            "dim": 3072,
            "endpoint_url": mock.endpoint_url,
            "api_key_env": "sk-raw-secret-rejected"
        }))
        .send()
        .await
        .expect("http index bad api_key_env");
    assert_eq!(bad_secret_resp.status(), StatusCode::BAD_REQUEST);

    let bad_local_dim_resp = http_client
        .post(format!("{http_base}/api/rag/index"))
        .json(&json!({
            "provider": "local_hash",
            "dim": 3072
        }))
        .send()
        .await
        .expect("http index oversized local_hash dim");
    assert_eq!(bad_local_dim_resp.status(), StatusCode::BAD_REQUEST);

    // 3. MCP panyaforge_rag_query & panyaforge_rag_pack (Admin + ReadOnly Guest with zero disk writes)
    let admin_auth = AuthContext::LocalOpen;
    let ro_auth = AuthContext::Guest {
        token_id: guest_ro.record.id.clone(),
        label: "ro-guest".to_string(),
        scopes: vec!["alpha".to_string()],
        permission: TokenPermission::ReadOnly,
    };

    let full_store_before_mcp_ro = snapshot_dir_tree(restarted_paths.root.as_path());
    for (label, auth) in [("admin", &admin_auth), ("guest_ro", &ro_auth)] {
        let before = mock.state.call_count();
        let query_args = json!({
            "query": "quantum entanglement",
            "mode": "vector",
            "top_k": 3
        });
        let mcp_res = try_handle_brain_tool_scoped(
            &restarted_paths,
            "panyaforge_rag_query",
            query_args.as_object().unwrap(),
            auth,
        )
        .expect("handled by brain tools")
        .unwrap_or_else(|e| panic!("MCP {label} rag_query failed: {e}"));
        assert_eq!(mock.state.call_count(), before + 1);
        let hits = mcp_res["structuredContent"]["hits"]
            .as_array()
            .expect("mcp hits");
        assert!(!hits.is_empty());
        assert_eq!(hits[0]["chunk"]["id"], "c-quantum");
        assert!(hits[0]["vector_score"].as_f64().unwrap_or(0.0) > 0.5);

        let before = mock.state.call_count();
        let pack_args = json!({
            "query": "mango sticky rice",
            "mode": "vector",
            "include_graph": false,
            "top_k": 2
        });
        let pack_res = try_handle_brain_tool_scoped(
            &restarted_paths,
            "panyaforge_rag_pack",
            pack_args.as_object().unwrap(),
            auth,
        )
        .expect("handled by brain tools")
        .unwrap_or_else(|e| panic!("MCP {label} rag_pack failed: {e}"));
        assert_eq!(mock.state.call_count(), before + 1);
        assert!(
            !pack_res["structuredContent"]["packed_context"]["text"]
                .as_str()
                .unwrap_or("")
                .is_empty()
        );
    }
    let full_store_after_mcp_ro = snapshot_dir_tree(restarted_paths.root.as_path());
    assert_eq!(
        full_store_before_mcp_ro, full_store_after_mcp_ro,
        "MCP queries must perform zero disk writes"
    );

    // 4. Unified search & unified_search_scoped also invoke remote query embedding
    let before = mock.state.call_count();
    let search_res = unified_search(&restarted_paths, "quantum photon", 3).unwrap();
    assert_eq!(mock.state.call_count(), before + 1);
    assert!(
        search_res["rag_hits"][0]["vector_score"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.5
    );

    let before = mock.state.call_count();
    let scoped_search =
        unified_search_scoped(&restarted_paths, "quantum photon", 3, Some(&alpha_scopes)).unwrap();
    assert_eq!(mock.state.call_count(), before + 1);
    assert_eq!(scoped_search["rag_hits"][0]["chunk"]["id"], "c-quantum");
    assert!(
        scoped_search["rag_hits"][0]["vector_score"]
            .as_f64()
            .unwrap_or(0.0)
            > 0.5
    );

    http_handle.abort();
    mock.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_issue30_writable_guest_remember_up_and_down_never_clobbers_openai_compat() {
    let mock = MockEmbedServer::start(1024).await;
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().unwrap();

    let seed = vec![make_chunk(
        "c-seed",
        "alpha",
        "Quantum Seed",
        "Quantum photon cavity baseline.",
    )];
    write_chunks(&paths, &seed);

    let cfg = EmbeddingConfig {
        provider: "openai_compat".to_string(),
        dim: 256,
        endpoint_url: Some(mock.endpoint_url.clone()),
        model: Some("bge-m3-test".to_string()),
        api_key_env: None,
    };
    index_brain_with_config(&paths, &cfg).await.unwrap();

    let rw_guest = AuthContext::Guest {
        token_id: "tok-rw".to_string(),
        label: "rw-guest".to_string(),
        scopes: vec!["alpha".to_string()],
        permission: TokenPermission::ReadWrite,
    };

    // Case A: Mock server UP -> embeds ONLY the new chunk, preserves openai_compat 1024d, searchable in vector mode.
    let calls_before = mock.state.call_count();
    let remember_up_args = json!({
        "content": "Zephyr turbine aerodynamics blade optimization note.",
        "namespace": "alpha",
        "title": "Zephyr Blade Note"
    });
    let remember_up = try_handle_brain_tool_scoped(
        &paths,
        "panyaforge_brain_remember",
        remember_up_args.as_object().unwrap(),
        &rw_guest,
    )
    .expect("handled")
    .expect("remember with server UP should succeed");

    assert_eq!(remember_up["structuredContent"]["rag_upserted"], true);
    assert_eq!(mock.state.call_count(), calls_before + 1);
    assert_eq!(
        mock.state.last_batch_len.load(Ordering::SeqCst),
        1,
        "incremental upsert must embed ONLY the new chunk"
    );

    let vec_after_up = VectorIndex::load(&paths).unwrap().unwrap();
    assert_eq!(vec_after_up.provider(), "openai_compat");
    assert_eq!(vec_after_up.dim(), 1024);
    assert_eq!(vec_after_up.len(), 2);
    assert_eq!(vec_after_up.endpoint_url(), Some(mock.endpoint_url.as_str()));

    let stats_after_up = load_stats(&paths).unwrap();
    assert_eq!(stats_after_up.embedding_provider, "openai_compat");
    assert_eq!(stats_after_up.embedding_dim, 1024);

    let search_new = query_rag_scoped(
        &paths,
        &RagQueryRequest {
            query: "zephyr turbine blade".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 3,
            ..RagQueryRequest::default()
        },
        Some(&["alpha".to_string()]),
    )
    .expect("vector search for newly remembered chunk should succeed");
    assert!(!search_new.hits.is_empty());
    assert!(search_new.hits[0].chunk.text.contains("Zephyr turbine"));
    assert!(search_new.hits[0].vector_score > 0.5);

    // Case B: Mock server DOWN -> memory + BM25 saved, rag_upserted == false,
    // vectors.json & stats.json remain UNTOUCHED as openai_compat 1024d!
    mock.state.set_fail(true);
    let vectors_bytes_before = fs::read(vector_index_path(&paths)).unwrap();
    let stats_bytes_before = fs::read(rag_stats_path(&paths)).unwrap();

    let remember_down_args = json!({
        "content": "Cobalt lithium cathode battery chemistry discovery.",
        "namespace": "alpha",
        "title": "Cobalt Battery Note"
    });
    let remember_down = try_handle_brain_tool_scoped(
        &paths,
        "panyaforge_brain_remember",
        remember_down_args.as_object().unwrap(),
        &rw_guest,
    )
    .expect("handled")
    .expect("remember with server DOWN must still succeed");

    assert_eq!(remember_down["structuredContent"]["rag_upserted"], false);
    assert_eq!(
        fs::read(vector_index_path(&paths)).unwrap(),
        vectors_bytes_before,
        "vectors.json must be byte-for-byte untouched when remote embedding fails"
    );
    assert_eq!(
        fs::read(rag_stats_path(&paths)).unwrap(),
        stats_bytes_before,
        "stats.json must be byte-for-byte untouched when remote embedding fails"
    );

    // Verify BM25 WAS updated despite remote vector outage (searchable via BM25 & degraded Hybrid).
    let bm25_hit = query_rag(
        &paths,
        &RagQueryRequest {
            query: "cobalt lithium cathode".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    )
    .unwrap();
    assert!(!bm25_hit.hits.is_empty());
    assert!(bm25_hit.hits[0].chunk.text.contains("Cobalt lithium"));

    // Hybrid degrades cleanly to BM25-only (no bogus 0.0 vector hits).
    let hybrid_degraded = query_rag(
        &paths,
        &RagQueryRequest {
            query: "cobalt lithium cathode".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    )
    .unwrap();
    assert!(!hybrid_degraded.hits.is_empty());
    assert_eq!(hybrid_degraded.hits[0].vector_score, 0.0);
    assert!(hybrid_degraded.hits[0].bm25_score > 0.0);

    // Vector mode returns explicit Err when remote endpoint is DOWN.
    let vector_err = query_rag(
        &paths,
        &RagQueryRequest {
            query: "cobalt lithium cathode".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    );
    assert!(vector_err.is_err());

    // Case C: Missing bm25.json + existing openai_compat vectors.json -> rebuilds BM25 without touching vectors locally.
    mock.state.set_fail(false);
    fs::remove_file(bm25_index_path(&paths)).unwrap();
    let extra = make_chunk(
        "c-extra",
        "alpha",
        "Extra Nebula",
        "Nebula supernova cosmos note.",
    );
    let upserted_stats = upsert_chunks_into_indexes(&paths, std::slice::from_ref(&extra))
        .expect("upsert with missing bm25 should rebuild bm25 and embed only new chunk");
    assert_eq!(upserted_stats.embedding_provider, "openai_compat");
    assert_eq!(upserted_stats.embedding_dim, 1024);
    assert!(Bm25Index::load(&paths).unwrap().is_some());
    let vec_after_missing_bm25 = VectorIndex::load(&paths).unwrap().unwrap();
    assert_eq!(vec_after_missing_bm25.provider(), "openai_compat");
    assert_eq!(vec_after_missing_bm25.dim(), 1024);
    assert!(vec_after_missing_bm25.vector_for("c-extra").is_some());

    mock.stop();
}

#[tokio::test(flavor = "multi_thread", worker_threads = 2)]
async fn test_issue30_incremental_sync_reindex_similar_dim_mismatch_security_and_cli_switch() {
    let mock = MockEmbedServer::start(1024).await;
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().unwrap();

    let c1 = make_chunk("c1", "work", "Quantum Doc", "Quantum entanglement photon.");
    let c2 = make_chunk("c2", "work", "Mango Doc", "Mango sticky rice coconut.");
    write_chunks(&paths, &[c1.clone(), c2.clone()]);

    // 1. CLI RagCommand::Index with --provider openai_compat --endpoint ... --api-key-env ...
    run_rag_command(
        &paths,
        RagCommand::Index {
            provider: Some("openai_compat".to_string()),
            dim: None,
            endpoint: Some(mock.endpoint_url.clone()),
            model: Some("bge-m3-cli".to_string()),
            api_key_env: Some("CLI_EMBED_TOKEN".to_string()),
            json: false,
        },
    )
    .await
    .expect("CLI openai_compat index should succeed");

    let cfg_after_cli = load_embedding_config(&paths).unwrap().unwrap();
    assert_eq!(cfg_after_cli.provider, "openai_compat");
    assert_eq!(cfg_after_cli.dim, 1024);
    assert_eq!(cfg_after_cli.api_key_env.as_deref(), Some("CLI_EMBED_TOKEN"));

    // 2. sync_doc_chunks_incremental: remove c2, add c3 -> embeds only c3, keeps openai_compat 1024d.
    let c3 = make_chunk("c3", "work", "Zephyr Doc", "Zephyr turbine blade.");
    write_chunks(&paths, &[c1.clone(), c3.clone()]);
    let calls_before = mock.state.call_count();
    let sync_stats =
        sync_doc_chunks_incremental(&paths, &["c2".to_string()], std::slice::from_ref(&c3))
            .expect("sync_doc_chunks_incremental should succeed");
    assert_eq!(mock.state.call_count(), calls_before + 1);
    assert_eq!(mock.state.last_batch_len.load(Ordering::SeqCst), 1);
    assert_eq!(sync_stats.embedding_provider, "openai_compat");
    assert_eq!(sync_stats.embedding_dim, 1024);

    let vec_synced = VectorIndex::load(&paths).unwrap().unwrap();
    assert_eq!(vec_synced.provider(), "openai_compat");
    assert_eq!(vec_synced.dim(), 1024);
    assert!(vec_synced.vector_for("c2").is_none());
    assert!(vec_synced.vector_for("c3").is_some());

    // 3. similar_chunks / similar_chunks_scoped non-clobber on missing chunk ID!
    let c_unindexed = make_chunk(
        "c-unindexed",
        "work",
        "Unindexed Doc",
        "Unindexed chunk present in chunks.jsonl but missing from vectors.json.",
    );
    write_chunks(&paths, &[c1.clone(), c3.clone(), c_unindexed]);
    let vectors_before_similar = fs::read(vector_index_path(&paths)).unwrap();

    assert!(similar_chunks(&paths, "c-unindexed", 5, -1.0)
        .unwrap()
        .is_empty());
    assert!(
        similar_chunks_scoped(&paths, "c-unindexed", 5, -1.0, None)
            .unwrap()
            .is_empty()
    );
    assert!(similar_chunks_scoped(
        &paths,
        "c-unindexed",
        5,
        -1.0,
        Some(&["work".to_string()])
    )
    .unwrap()
    .is_empty());
    assert_eq!(
        fs::read(vector_index_path(&paths)).unwrap(),
        vectors_before_similar,
        "similar_chunks / similar_chunks_scoped must NEVER overwrite vectors.json on a read"
    );

    // 4. Dim mismatch guard (512d query vs 1024d index):
    // 4a. VectorIndex::search_vector returns empty directly on dim mismatch (never 0.0 alphabetical hits).
    let wrong_dim_qvec = vec![1.0_f32; 512];
    assert!(vec_synced.search_vector(&wrong_dim_qvec, 5).is_empty());

    // 4b. Remote server returning 512d against 1024d index:
    //     Vector mode -> Err, Hybrid mode -> degrades cleanly to BM25-only, upsert -> Err & untouched.
    mock.state.set_dim(512);
    let dim_mismatch_vec_err = query_rag(
        &paths,
        &RagQueryRequest {
            query: "quantum photon".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    );
    assert!(
        dim_mismatch_vec_err.is_err(),
        "Vector mode must error on 512d vs 1024d mismatch"
    );

    let dim_mismatch_hybrid = query_rag(
        &paths,
        &RagQueryRequest {
            query: "quantum photon".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            ..RagQueryRequest::default()
        },
    )
    .expect("Hybrid mode should degrade cleanly to BM25-only on dim mismatch");
    assert!(!dim_mismatch_hybrid.hits.is_empty());
    assert_eq!(dim_mismatch_hybrid.hits[0].vector_score, 0.0);

    let bad_upsert = upsert_chunks_into_indexes(
        &paths,
        &[make_chunk("c-bad", "work", "Bad", "cobalt battery")],
    );
    assert!(bad_upsert.is_err());
    assert_eq!(
        fs::read(vector_index_path(&paths)).unwrap(),
        vectors_before_similar,
        "dim mismatch during upsert must leave vectors.json untouched"
    );
    mock.state.set_dim(1024);

    // 5. index_brain preserves openai_compat when UP, and fails WITHOUT clobbering when DOWN.
    write_chunks(&paths, &[c1.clone(), c3.clone()]);
    mock.state.set_fail(true);
    let vectors_before_reindex = fs::read(vector_index_path(&paths)).unwrap();
    assert!(
        index_brain(&paths).is_err(),
        "index_brain must error when openai_compat server is offline"
    );
    assert_eq!(
        fs::read(vector_index_path(&paths)).unwrap(),
        vectors_before_reindex,
        "failed index_brain must NOT clobber existing openai_compat vectors.json"
    );

    mock.state.set_fail(false);
    let reindexed = index_brain(&paths).expect("index_brain should preserve openai_compat");
    assert_eq!(reindexed.embedding_provider, "openai_compat");
    assert_eq!(reindexed.embedding_dim, 1024);

    // 6. Bare CLI `panyaforge rag index` preserves persisted openai_compat config!
    run_rag_command(
        &paths,
        RagCommand::Index {
            provider: None,
            dim: None,
            endpoint: None,
            model: None,
            api_key_env: None,
            json: false,
        },
    )
    .await
    .expect("bare CLI rag index should preserve openai_compat");
    let vec_after_bare = VectorIndex::load(&paths).unwrap().unwrap();
    assert_eq!(vec_after_bare.provider(), "openai_compat");
    assert_eq!(vec_after_bare.dim(), 1024);

    // 7. api_key_env raw-secret rejection & SSRF rejection
    for bad_env in [
        "sk-proj-secret12345",
        "sk-12345",
        "Bearer token",
        "123_BAD",
        "KEY=VALUE",
        "bad-hyphen",
        "",
    ] {
        assert!(
            validate_api_key_env(bad_env).is_err(),
            "raw secret / invalid env var {bad_env:?} must be rejected"
        );
    }
    assert_eq!(
        validate_api_key_env("OPENAI_API_KEY").unwrap(),
        "OPENAI_API_KEY"
    );

    let secret_cfg = EmbeddingConfig {
        provider: "openai_compat".to_string(),
        dim: 1024,
        endpoint_url: Some(mock.endpoint_url.clone()),
        model: Some("bge-m3".to_string()),
        api_key_env: Some("sk-live-do-not-store".to_string()),
    };
    assert!(save_embedding_config(&paths, &secret_cfg).is_err());
    assert!(index_brain_with_config(&paths, &secret_cfg).await.is_err());

    let ssrf_cfg = EmbeddingConfig {
        provider: "openai_compat".to_string(),
        dim: 1024,
        endpoint_url: Some("http://169.254.169.254/latest/meta-data".to_string()),
        model: None,
        api_key_env: None,
    };
    assert!(save_embedding_config(&paths, &ssrf_cfg).is_err());

    // 8. Explicit CLI `--provider local_hash` cleanly switches back and updates embedding_config.json!
    run_rag_command(
        &paths,
        RagCommand::Index {
            provider: Some("local_hash".to_string()),
            dim: None,
            endpoint: None,
            model: None,
            api_key_env: None,
            json: false,
        },
    )
    .await
    .expect("explicit --provider local_hash should succeed");

    let vec_local = VectorIndex::load(&paths).unwrap().unwrap();
    assert_eq!(vec_local.provider(), "local_hash");
    assert_eq!(vec_local.dim(), 256);
    assert!(vec_local.endpoint_url().is_none());

    let cfg_local = load_embedding_config(&paths).unwrap().unwrap();
    assert_eq!(cfg_local.provider, "local_hash");
    assert_eq!(cfg_local.dim, 256);
    assert!(cfg_local.endpoint_url.is_none());
    assert!(cfg_local.model.is_none());
    assert!(cfg_local.api_key_env.is_none());

    let resolved = resolve_effective_embedding_config(&paths, Some(&vec_local));
    assert_eq!(resolved.provider, "local_hash");
    assert_eq!(resolved.dim, 256);

    mock.stop();
}

#[tokio::test]
async fn test_issue30_blocking_embedder_safe_inside_current_thread_tokio_test() {
    // Run the mock server on its own OS thread so the single-threaded #[tokio::test]
    // runtime can call `embed_texts_openai_compat_strict_blocking` directly without panicking
    // or deadlocking.
    let (tx, rx) = std::sync::mpsc::channel::<String>();
    let server_thread = std::thread::spawn(move || {
        let rt = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()
            .unwrap();
        rt.block_on(async move {
            let state = MockEmbedState::new(1024);
            let app = Router::new()
                .route("/v1/embeddings", post(mock_embeddings_handler))
                .with_state(state);
            let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let _ = tx.send(format!("http://127.0.0.1:{}/v1", addr.port()));
            let _ = tokio::time::timeout(
                std::time::Duration::from_secs(10),
                axum::serve(listener, app),
            )
            .await;
        });
    });

    let endpoint = rx.recv().expect("mock server endpoint");
    let cfg = EmbeddingConfig {
        provider: "openai_compat".to_string(),
        dim: 1024,
        endpoint_url: Some(endpoint),
        model: Some("test-current-thread".to_string()),
        api_key_env: None,
    };

    let vecs = embed_texts_openai_compat_strict_blocking(&["quantum photon".to_string()], &cfg)
        .expect("blocking embedder must work inside current_thread #[tokio::test]");
    assert_eq!(vecs.len(), 1);
    assert_eq!(vecs[0].len(), 1024);

    drop(server_thread);
}
