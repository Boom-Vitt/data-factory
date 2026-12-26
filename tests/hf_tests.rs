use axum::body::Body;
use axum::extract::Query;
use axum::http::{header, HeaderMap, StatusCode};
use axum::response::Response;
use axum::routing::get;
use axum::Router;
use futures_util::stream;
use panyaforge::config::StorePaths;
use panyaforge::hf::download::DownloadManager;
use panyaforge::hf::local::list_local_models;
use panyaforge::hf::HfClient;
use panyaforge::server::{build_router, AppState, HtmlRenderer};
use panyaforge::types::{HfDownloadRequest, HfDownloadStatus, HfDownloadTask};
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Duration;
use tempfile::tempdir;
use tokio::sync::{broadcast, watch};
use tokio::task::JoinHandle;
use walkdir::WalkDir;

async fn spawn_mock_server(app: Router) -> (String, JoinHandle<()>) {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind local mock HF server");
    let addr = listener.local_addr().expect("mock server local_addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{}", addr), handle)
}

fn is_terminal(status: HfDownloadStatus) -> bool {
    matches!(
        status,
        HfDownloadStatus::Completed | HfDownloadStatus::Failed | HfDownloadStatus::Cancelled
    )
}

async fn wait_for_terminal_task(
    mgr: &DownloadManager,
    task_id: &str,
    rx: &mut broadcast::Receiver<HfDownloadTask>,
    timeout: Duration,
) -> (HfDownloadTask, Vec<HfDownloadStatus>) {
    let mut seen_statuses = Vec::new();
    let deadline = tokio::time::Instant::now() + timeout;

    loop {
        if let Some(task) = mgr.get_task(task_id) {
            if is_terminal(task.status) {
                if seen_statuses.last() != Some(&task.status) {
                    seen_statuses.push(task.status);
                }
                return (task, seen_statuses);
            }
        }

        let remaining = deadline.saturating_duration_since(tokio::time::Instant::now());
        if remaining.is_zero() {
            let latest = mgr.get_task(task_id);
            panic!(
                "timed out waiting for download task {} to finish; latest={:?}",
                task_id, latest
            );
        }

        match tokio::time::timeout(remaining.min(Duration::from_millis(50)), rx.recv()).await {
            Ok(Ok(ev)) if ev.id == task_id => {
                if seen_statuses.last() != Some(&ev.status) {
                    seen_statuses.push(ev.status);
                }
                if is_terminal(ev.status) {
                    return (ev, seen_statuses);
                }
            }
            Ok(Ok(_)) => {}
            Ok(Err(broadcast::error::RecvError::Lagged(_))) => {}
            Ok(Err(broadcast::error::RecvError::Closed)) => {
                let latest = mgr
                    .get_task(task_id)
                    .expect("task must exist after broadcast close");
                return (latest, seen_statuses);
            }
            Err(_) => {}
        }
    }
}

#[tokio::test]
async fn test_hf_search_and_auth_header() {
    let captured_query: Arc<Mutex<Option<HashMap<String, String>>>> = Arc::new(Mutex::new(None));
    let captured_auth: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));

    let q_state = captured_query.clone();
    let a_state = captured_auth.clone();

    let app = Router::new().route(
        "/api/models",
        get(
            move |Query(params): Query<HashMap<String, String>>, headers: HeaderMap| {
                let q_state = q_state.clone();
                let a_state = a_state.clone();
                async move {
                    *q_state.lock().unwrap() = Some(params);
                    *a_state.lock().unwrap() = headers
                        .get(header::AUTHORIZATION)
                        .and_then(|v| v.to_str().ok())
                        .map(|s| s.to_string());

                    let payload = serde_json::json!([
                        {
                            "id": "scb10x/typhoon2.1-gemma3-4b",
                            "downloads": 125000,
                            "likes": 450,
                            "pipeline_tag": "text-generation",
                            "tags": ["transformers", "safetensors", "thai"],
                            "gated": false,
                            "private": false,
                            "lastModified": "2026-01-15T10:00:00.000Z"
                        },
                        {
                            "id": "meta-llama/Llama-3.2-3B-Instruct",
                            "downloads": 980000,
                            "likes": 2100,
                            "pipeline_tag": "text-generation",
                            "tags": ["transformers", "safetensors"],
                            "gated": "auto",
                            "private": false
                        },
                        {
                            "id": "google/gemma-3-4b-it-mlx",
                            "downloads": 64000,
                            "likes": 310,
                            "pipeline_tag": "text-generation",
                            "tags": ["mlx", "safetensors"],
                            "gated": true,
                            "private": false
                        },
                        {
                            "id": "bartowski/typhoon2.1-gemma3-4b-GGUF",
                            "downloads": 42000,
                            "likes": 180,
                            "pipeline_tag": "text-generation",
                            "tags": ["gguf", "thai"],
                            "gated": "false",
                            "private": false
                        }
                    ]);
                    (StatusCode::OK, payload.to_string())
                }
            },
        ),
    );

    let (base_url, server) = spawn_mock_server(app).await;
    let client = HfClient::with_base_url(base_url);

    let models = client
        .search_models("typhoon", 12, Some("thai"), Some("hf_search_token_abc123"))
        .await
        .expect("search_models should succeed");

    // Verify query params and Authorization header forwarding
    let params = captured_query
        .lock()
        .unwrap()
        .clone()
        .expect("mock /api/models should have been called");
    assert_eq!(params.get("search").map(String::as_str), Some("typhoon"));
    assert_eq!(params.get("limit").map(String::as_str), Some("12"));
    assert_eq!(params.get("sort").map(String::as_str), Some("downloads"));
    assert_eq!(params.get("direction").map(String::as_str), Some("-1"));
    assert_eq!(params.get("filter").map(String::as_str), Some("thai"));

    assert_eq!(
        captured_auth.lock().unwrap().as_deref(),
        Some("Bearer hf_search_token_abc123")
    );

    // Verify mixed gated (bool + string "auto"/"false") and engine inference
    assert_eq!(models.len(), 4);

    let typhoon = &models[0];
    assert_eq!(typhoon.id, "scb10x/typhoon2.1-gemma3-4b");
    assert_eq!(typhoon.author, "scb10x");
    assert!(!typhoon.gated);
    assert!(typhoon.tags.iter().any(|t| t == "thai"));
    assert!(typhoon.engines.contains(&"vllm".to_string()));
    assert!(typhoon.engines.contains(&"sglang".to_string()));
    assert!(typhoon.engines.contains(&"tensorrt_llm".to_string()));

    let llama = &models[1];
    assert_eq!(llama.id, "meta-llama/Llama-3.2-3B-Instruct");
    assert!(llama.gated, "gated=\"auto\" must deserialize as true");
    assert!(llama.engines.contains(&"vllm".to_string()));

    let mlx = &models[2];
    assert_eq!(mlx.id, "google/gemma-3-4b-it-mlx");
    assert!(mlx.gated, "gated=true must deserialize as true");
    assert_eq!(mlx.engines, vec!["mlx".to_string()]);

    let gguf = &models[3];
    assert_eq!(gguf.id, "bartowski/typhoon2.1-gemma3-4b-GGUF");
    assert!(!gguf.gated, "gated=\"false\" must deserialize as false");
    assert_eq!(
        gguf.engines,
        vec!["llama_cpp".to_string(), "ollama".to_string()]
    );

    server.abort();
}

#[tokio::test]
async fn test_hf_gated_401_and_403_bilingual_error() {
    let app = Router::new()
        .route(
            "/api/models/meta-llama/gated-401/tree/main",
            get(|| async { (StatusCode::UNAUTHORIZED, "Unauthorized") }),
        )
        .route(
            "/api/models/meta-llama/gated-403/tree/main",
            get(|| async { (StatusCode::FORBIDDEN, "Forbidden: gated repo") }),
        );

    let (base_url, server) = spawn_mock_server(app).await;
    let client = HfClient::with_base_url(base_url);

    for repo in ["meta-llama/gated-401", "meta-llama/gated-403"] {
        let err = client
            .list_repo_files(repo, "main", None)
            .await
            .expect_err("gated/private repo must return an error");
        let msg = err.to_string();
        assert!(
            msg.contains("HF_TOKEN"),
            "error for {} should mention HF_TOKEN, got: {}",
            repo,
            msg
        );
        assert!(
            msg.contains("gated or private"),
            "error for {} should include English guidance, got: {}",
            repo,
            msg
        );
        assert!(
            msg.contains("โมเดลนี้ต้องใช้ HF_TOKEN") && msg.contains("License"),
            "error for {} should include Thai bilingual guidance, got: {}",
            repo,
            msg
        );
    }

    // Also confirm DownloadManager surfaces the same bilingual error on Failed task
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let mgr = DownloadManager::with_client(client);
    let mut rx = mgr.subscribe();
    let task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "meta-llama/gated-403".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download should enqueue task");

    let (final_task, _) = wait_for_terminal_task(&mgr, &task.id, &mut rx, Duration::from_secs(5)).await;
    assert_eq!(final_task.status, HfDownloadStatus::Failed);
    let task_err = final_task.error.expect("failed task must have error text");
    assert!(task_err.contains("HF_TOKEN"));
    assert!(task_err.contains("โมเดลนี้ต้องใช้ HF_TOKEN"));

    server.abort();
}

#[tokio::test]
async fn test_hf_full_multifile_download_and_metadata() {
    const SECRET_TOKEN: &str = "hf_super_secret_token_do_not_leak_999";

    let config_bytes = br#"{"architectures":["Gemma3ForCausalLM"],"model_type":"gemma3"}"#.to_vec();
    let weights_bytes: Vec<u8> = (0..8192usize).map(|i| ((i * 17 + 3) % 251) as u8).collect();
    let expected_total = (config_bytes.len() + weights_bytes.len()) as u64;

    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": config_bytes.len(),
            "oid": "blob-config"
        },
        {
            "type": "file",
            "path": "weights.bin",
            "size": weights_bytes.len(),
            "oid": "blob-weights"
        }
    ])
    .to_string();

    let auth_headers: Arc<Mutex<Vec<Option<String>>>> = Arc::new(Mutex::new(Vec::new()));
    let a_tree = auth_headers.clone();
    let a_cfg = auth_headers.clone();
    let a_wt = auth_headers.clone();

    let cfg_body = config_bytes.clone();
    let wt_body = weights_bytes.clone();

    let app = Router::new()
        .route(
            "/api/models/scb10x/typhoon-mock-test/tree/main",
            get(move |headers: HeaderMap| {
                let a = a_tree.clone();
                let body = tree_json.clone();
                async move {
                    a.lock().unwrap().push(
                        headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(|s| s.to_string()),
                    );
                    (StatusCode::OK, body)
                }
            }),
        )
        .route(
            "/scb10x/typhoon-mock-test/resolve/main/config.json",
            get(move |headers: HeaderMap| {
                let a = a_cfg.clone();
                let body = cfg_body.clone();
                async move {
                    a.lock().unwrap().push(
                        headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(|s| s.to_string()),
                    );
                    (StatusCode::OK, body)
                }
            }),
        )
        .route(
            "/scb10x/typhoon-mock-test/resolve/main/weights.bin",
            get(move |headers: HeaderMap| {
                let a = a_wt.clone();
                let body = wt_body.clone();
                async move {
                    a.lock().unwrap().push(
                        headers
                            .get(header::AUTHORIZATION)
                            .and_then(|v| v.to_str().ok())
                            .map(|s| s.to_string()),
                    );
                    (StatusCode::OK, body)
                }
            }),
        );

    let (base_url, server) = spawn_mock_server(app).await;
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let mgr = DownloadManager::with_client(HfClient::with_base_url(base_url));
    let mut rx = mgr.subscribe();

    let task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "scb10x/typhoon-mock-test".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: Some(SECRET_TOKEN.to_string()),
                dest_subdir: None,
            },
        )
        .expect("start_download should succeed");

    let (final_task, seen) =
        wait_for_terminal_task(&mgr, &task.id, &mut rx, Duration::from_secs(10)).await;

    assert_eq!(final_task.status, HfDownloadStatus::Completed);
    assert!(seen.contains(&HfDownloadStatus::Completed));
    assert_eq!(final_task.error, None);
    assert_eq!(final_task.total_files, 2);
    assert_eq!(final_task.completed_files, 2);
    assert_eq!(final_task.total_bytes, expected_total);
    assert_eq!(final_task.bytes_downloaded, final_task.total_bytes);
    assert!(final_task.finished_at.is_some());

    // Verify Bearer token was forwarded on tree + both file requests
    let observed_auth = auth_headers.lock().unwrap().clone();
    assert_eq!(observed_auth.len(), 3);
    for h in &observed_auth {
        assert_eq!(h.as_deref(), Some("Bearer hf_super_secret_token_do_not_leak_999"));
    }

    // Verify exact file bytes on disk and absence of .part files
    let dest_dir = PathBuf::from(&final_task.dest_dir);
    assert_eq!(fs::read(dest_dir.join("config.json")).unwrap(), config_bytes);
    assert_eq!(fs::read(dest_dir.join("weights.bin")).unwrap(), weights_bytes);
    assert!(!dest_dir.join("config.json.part").exists());
    assert!(!dest_dir.join("weights.bin.part").exists());

    // Verify panyaforge_meta.json written cleanly WITHOUT leaking token
    let meta_path = dest_dir.join("panyaforge_meta.json");
    let meta_raw = fs::read_to_string(&meta_path).expect("panyaforge_meta.json must exist");
    assert!(
        !meta_raw.contains(SECRET_TOKEN),
        "panyaforge_meta.json must never leak HF token"
    );
    assert!(
        !meta_raw.to_ascii_lowercase().contains("token"),
        "panyaforge_meta.json must not serialize token fields"
    );
    let meta_json: serde_json::Value =
        serde_json::from_str(&meta_raw).expect("panyaforge_meta.json must be valid JSON");
    assert_eq!(meta_json["repo_id"], "scb10x/typhoon-mock-test");
    assert_eq!(meta_json["revision"], "main");
    assert_eq!(meta_json["total_files"], 2);
    assert_eq!(meta_json["total_bytes"], expected_total);

    // Verify list_local_models discovers the downloaded model
    let local_models = list_local_models(&paths);
    let discovered = local_models
        .iter()
        .find(|m| m.source == "panyaforge" && m.repo_id == "scb10x/typhoon-mock-test")
        .expect("list_local_models must discover the downloaded model");
    assert!(discovered.deletable);
    assert_eq!(discovered.path, dest_dir.to_string_lossy());
    assert_eq!(discovered.format, "PyTorch");
    assert_eq!(discovered.file_count, 3); // config.json + weights.bin + panyaforge_meta.json
    assert!(discovered.size_bytes >= expected_total);

    server.abort();
}

#[tokio::test]
async fn test_hf_resumable_download_http_206() {
    let full_payload: Vec<u8> = (0..4096usize).map(|i| ((i * 31 + 7) % 251) as u8).collect();
    let half = full_payload.len() / 2;
    let first_half = full_payload[..half].to_vec();
    let second_half = full_payload[half..].to_vec();
    let total_len = full_payload.len();
    let expected_range = format!("bytes={}-", half);

    let observed_range: Arc<Mutex<Option<String>>> = Arc::new(Mutex::new(None));
    let range_state = observed_range.clone();
    let second_half_body = second_half.clone();
    let expected_range_hdr = expected_range.clone();

    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "weights.bin",
            "size": total_len,
            "oid": "blob-resume"
        }
    ])
    .to_string();

    let app = Router::new()
        .route(
            "/api/models/org/resume-model/tree/main",
            get(move || {
                let body = tree_json.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/resume-model/resolve/main/weights.bin",
            get(move |headers: HeaderMap| {
                let range_state = range_state.clone();
                let second_half_body = second_half_body.clone();
                let expected_range_hdr = expected_range_hdr.clone();
                async move {
                    let got = headers
                        .get(header::RANGE)
                        .and_then(|v| v.to_str().ok())
                        .map(|s| s.to_string());
                    *range_state.lock().unwrap() = got.clone();

                    if got.as_deref() != Some(expected_range_hdr.as_str()) {
                        return Response::builder()
                            .status(StatusCode::BAD_REQUEST)
                            .body(Body::from(format!("unexpected Range header: {:?}", got)))
                            .unwrap();
                    }

                    Response::builder()
                        .status(StatusCode::PARTIAL_CONTENT)
                        .header(
                            header::CONTENT_RANGE,
                            format!("bytes {}-{}/{}", half, total_len - 1, total_len),
                        )
                        .header(header::CONTENT_LENGTH, second_half_body.len().to_string())
                        .body(Body::from(second_half_body))
                        .unwrap()
                }
            }),
        );

    let (base_url, server) = spawn_mock_server(app).await;
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    // Pre-create <dest>/weights.bin.part with the first half of the payload
    let dest_dir = paths.models.join("org--resume-model");
    fs::create_dir_all(&dest_dir).unwrap();
    fs::write(dest_dir.join("weights.bin.part"), &first_half).unwrap();

    let mgr = DownloadManager::with_client(HfClient::with_base_url(base_url));
    let mut rx = mgr.subscribe();

    let task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "org/resume-model".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download should succeed");

    let (final_task, _) =
        wait_for_terminal_task(&mgr, &task.id, &mut rx, Duration::from_secs(10)).await;

    assert_eq!(final_task.status, HfDownloadStatus::Completed);
    assert_eq!(final_task.error, None);
    assert_eq!(final_task.bytes_downloaded, total_len as u64);
    assert_eq!(final_task.total_bytes, total_len as u64);
    assert_eq!(
        observed_range.lock().unwrap().as_deref(),
        Some(expected_range.as_str())
    );

    let final_bytes = fs::read(dest_dir.join("weights.bin")).expect("weights.bin must exist");
    assert_eq!(final_bytes, full_payload);
    assert!(!dest_dir.join("weights.bin.part").exists());

    server.abort();
}

#[tokio::test]
async fn test_hf_skip_already_downloaded_file() {
    let payload: Vec<u8> = (0..1024usize).map(|i| (i % 251) as u8).collect();
    let resolve_hits = Arc::new(AtomicUsize::new(0));
    let hits_state = resolve_hits.clone();
    let payload_for_route = payload.clone();

    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "model.safetensors",
            "size": payload.len(),
            "oid": "blob-cached"
        }
    ])
    .to_string();

    let app = Router::new()
        .route(
            "/api/models/org/cached-model/tree/main",
            get(move || {
                let body = tree_json.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/cached-model/resolve/main/model.safetensors",
            get(move || {
                let hits = hits_state.clone();
                let body = payload_for_route.clone();
                async move {
                    hits.fetch_add(1, Ordering::SeqCst);
                    (StatusCode::OK, body)
                }
            }),
        );

    let (base_url, server) = spawn_mock_server(app).await;
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    // Pre-create complete file with exact matching byte length
    let dest_dir = paths.models.join("org--cached-model");
    fs::create_dir_all(&dest_dir).unwrap();
    fs::write(dest_dir.join("model.safetensors"), &payload).unwrap();

    let mgr = DownloadManager::with_client(HfClient::with_base_url(base_url));
    let mut rx = mgr.subscribe();

    let task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "org/cached-model".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download should succeed");

    let (final_task, _) =
        wait_for_terminal_task(&mgr, &task.id, &mut rx, Duration::from_secs(5)).await;

    assert_eq!(final_task.status, HfDownloadStatus::Completed);
    assert_eq!(final_task.completed_files, 1);
    assert_eq!(final_task.total_files, 1);
    assert_eq!(final_task.bytes_downloaded, payload.len() as u64);
    assert_eq!(final_task.total_bytes, payload.len() as u64);
    assert_eq!(
        resolve_hits.load(Ordering::SeqCst),
        0,
        "already-complete file must be skipped with 0 resolve requests"
    );
    assert_eq!(fs::read(dest_dir.join("model.safetensors")).unwrap(), payload);

    server.abort();
}

#[tokio::test]
async fn test_hf_cancel_mid_stream() {
    const TOTAL_CHUNKS: usize = 80;
    const CHUNK_SIZE: usize = 4096;
    let total_size = (TOTAL_CHUNKS * CHUNK_SIZE) as u64;

    let (started_tx, mut started_rx) = watch::channel(false);
    let started_tx = Arc::new(started_tx);
    let chunks_sent = Arc::new(AtomicUsize::new(0));

    let tx_for_route = started_tx.clone();
    let sent_for_route = chunks_sent.clone();

    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "slow_weights.bin",
            "size": total_size,
            "oid": "blob-slow"
        }
    ])
    .to_string();

    let app = Router::new()
        .route(
            "/api/models/org/slow-model/tree/main",
            get(move || {
                let body = tree_json.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/slow-model/resolve/main/slow_weights.bin",
            get(move || {
                let tx = tx_for_route.clone();
                let sent = sent_for_route.clone();
                async move {
                    let body_stream = stream::unfold(0usize, move |idx| {
                        let tx = tx.clone();
                        let sent = sent.clone();
                        async move {
                            if idx >= TOTAL_CHUNKS {
                                return None;
                            }
                            if idx == 0 {
                                sent.fetch_add(1, Ordering::SeqCst);
                                let _ = tx.send(true);
                                return Some((
                                    Ok::<Vec<u8>, std::io::Error>(vec![0xAB; CHUNK_SIZE]),
                                    idx + 1,
                                ));
                            }
                            tokio::time::sleep(Duration::from_millis(80)).await;
                            sent.fetch_add(1, Ordering::SeqCst);
                            Some((
                                Ok::<Vec<u8>, std::io::Error>(vec![0xAB; CHUNK_SIZE]),
                                idx + 1,
                            ))
                        }
                    });

                    Response::builder()
                        .status(StatusCode::OK)
                        .header(header::CONTENT_LENGTH, total_size.to_string())
                        .body(Body::from_stream(body_stream))
                        .unwrap()
                }
            }),
        );

    let (base_url, server) = spawn_mock_server(app).await;
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let mgr = DownloadManager::with_client(HfClient::with_base_url(base_url));
    let mut rx = mgr.subscribe();

    let task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "org/slow-model".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download should succeed");

    // Wait until streaming has genuinely begun
    tokio::time::timeout(
        Duration::from_secs(5),
        started_rx.wait_for(|&started| started),
    )
    .await
    .expect("timed out waiting for slow stream to start")
    .expect("watch channel closed unexpectedly");

    // Give the client a moment to consume the first chunk into the streaming loop
    tokio::time::sleep(Duration::from_millis(30)).await;

    assert!(
        mgr.cancel_task(&task.id),
        "cancel_task should return true for active task"
    );

    let (final_task, seen) =
        wait_for_terminal_task(&mgr, &task.id, &mut rx, Duration::from_secs(5)).await;

    assert_eq!(final_task.status, HfDownloadStatus::Cancelled);
    assert!(seen.contains(&HfDownloadStatus::Cancelled));
    assert!(final_task.finished_at.is_some());
    assert_eq!(final_task.speed_bps, 0);

    // Wait slightly past one chunk interval to ensure the cancelled task does not overwrite status
    tokio::time::sleep(Duration::from_millis(120)).await;
    let settled = mgr.get_task(&task.id).expect("task should remain tracked");
    assert_eq!(settled.status, HfDownloadStatus::Cancelled);

    let dest_dir = PathBuf::from(&final_task.dest_dir);
    assert!(
        !dest_dir.join("slow_weights.bin").exists(),
        "cancelled download must not finalize target file"
    );
    assert!(
        !dest_dir.join("panyaforge_meta.json").exists(),
        "cancelled download must not write panyaforge_meta.json"
    );
    assert!(
        chunks_sent.load(Ordering::SeqCst) < TOTAL_CHUNKS,
        "stream should be interrupted mid-flight before all chunks finish"
    );

    server.abort();
}

#[tokio::test]
async fn test_hf_path_traversal_rejected() {
    let resolve_hits = Arc::new(AtomicUsize::new(0));
    let hits_state = resolve_hits.clone();

    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": 12,
            "oid": "blob-ok"
        },
        {
            "type": "file",
            "path": "../../escape.txt",
            "size": 16,
            "oid": "blob-evil"
        }
    ])
    .to_string();

    let app = Router::new()
        .route(
            "/api/models/org/evil-repo/tree/main",
            get(move || {
                let body = tree_json.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .fallback(move || {
            let hits = hits_state.clone();
            async move {
                hits.fetch_add(1, Ordering::SeqCst);
                (StatusCode::OK, "pwned")
            }
        });

    let (base_url, server) = spawn_mock_server(app).await;
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let mgr = DownloadManager::with_client(HfClient::with_base_url(base_url));
    let mut rx = mgr.subscribe();

    let task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "org/evil-repo".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download should register task");

    let (final_task, _) =
        wait_for_terminal_task(&mgr, &task.id, &mut rx, Duration::from_secs(5)).await;

    assert_eq!(final_task.status, HfDownloadStatus::Failed);
    let err_msg = final_task
        .error
        .expect("path traversal download must record an error");
    assert!(
        err_msg.contains("unsafe file path rejected") || err_msg.contains("path traversal"),
        "expected path traversal error, got: {}",
        err_msg
    );

    // Zero file downloads should have occurred because all paths are validated upfront
    assert_eq!(resolve_hits.load(Ordering::SeqCst), 0);

    // Verify ZERO files were written anywhere in the tempdir (outside or inside paths.models)
    assert!(!tmp.path().join("escape.txt").exists());
    assert!(!paths.root.join("escape.txt").exists());
    assert!(!paths.models.join("escape.txt").exists());
    assert!(!PathBuf::from(&final_task.dest_dir).exists());

    let files_outside_models: Vec<PathBuf> = WalkDir::new(tmp.path())
        .into_iter()
        .filter_map(|e| e.ok())
        .filter(|e| e.file_type().is_file() && !e.path().starts_with(&paths.models))
        .map(|e| e.path().to_path_buf())
        .collect();
    assert!(
        files_outside_models.is_empty(),
        "expected zero files outside paths.models, found: {:?}",
        files_outside_models
    );

    server.abort();
}

#[tokio::test]
async fn test_hf_lfs_sha256_verified_and_mismatch_rejected() {
    let good_bytes: Vec<u8> = (0..4096usize).map(|i| ((i * 29 + 11) % 251) as u8).collect();
    let valid_sha256 = hex::encode(Sha256::digest(&good_bytes));

    let bad_bytes: Vec<u8> = (0..2048usize).map(|i| ((i * 13 + 5) % 251) as u8).collect();
    let bad_len = bad_bytes.len();
    let wrong_sha256 = "0".repeat(64);

    let good_tree = serde_json::json!([
        {
            "type": "file",
            "path": "weights.bin",
            "size": good_bytes.len(),
            "oid": "blob-good-lfs",
            "lfs": {
                "oid": valid_sha256,
                "sha256": valid_sha256,
                "size": good_bytes.len()
            }
        }
    ])
    .to_string();

    let bad_tree = serde_json::json!([
        {
            "type": "file",
            "path": "bad.bin",
            "size": bad_len,
            "oid": "blob-bad-lfs",
            "lfs": {
                "oid": wrong_sha256,
                "sha256": wrong_sha256,
                "size": bad_len
            }
        }
    ])
    .to_string();

    let good_body = good_bytes.clone();
    let app = Router::new()
        .route(
            "/api/models/org/good-lfs/tree/main",
            get(move || {
                let body = good_tree.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/good-lfs/resolve/main/weights.bin",
            get(move || {
                let body = good_body.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/api/models/org/bad-lfs/tree/main",
            get(move || {
                let body = bad_tree.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/bad-lfs/resolve/main/bad.bin",
            get(move || {
                let body = bad_bytes.clone();
                async move { (StatusCode::OK, body) }
            }),
        );

    let (base_url, server) = spawn_mock_server(app).await;
    let tmp = tempdir().unwrap();
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();

    let mgr = DownloadManager::with_client(HfClient::with_base_url(base_url));
    let mut rx = mgr.subscribe();

    // 1. Valid LFS SHA-256 succeeds and writes weights.bin cleanly
    let good_task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "org/good-lfs".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download for good-lfs should succeed");

    let (good_final, _) =
        wait_for_terminal_task(&mgr, &good_task.id, &mut rx, Duration::from_secs(10)).await;
    assert_eq!(good_final.status, HfDownloadStatus::Completed);
    assert_eq!(good_final.error, None);
    assert_eq!(good_final.completed_files, 1);

    let good_dest = PathBuf::from(&good_final.dest_dir);
    assert_eq!(
        fs::read(good_dest.join("weights.bin")).expect("weights.bin must exist"),
        good_bytes
    );
    assert!(!good_dest.join("weights.bin.part").exists());

    // 2. Wrong LFS SHA-256 fails and removes both bad.bin and bad.bin.part
    let bad_task = mgr
        .start_download(
            &paths,
            HfDownloadRequest {
                repo_id: "org/bad-lfs".to_string(),
                revision: "main".to_string(),
                include_patterns: vec![],
                token: None,
                dest_subdir: None,
            },
        )
        .expect("start_download for bad-lfs should enqueue task");

    let (bad_final, _) =
        wait_for_terminal_task(&mgr, &bad_task.id, &mut rx, Duration::from_secs(10)).await;
    assert_eq!(bad_final.status, HfDownloadStatus::Failed);

    let err_msg = bad_final
        .error
        .expect("SHA-256 mismatch task must record an error");
    let err_lower = err_msg.to_ascii_lowercase();
    assert!(
        (err_lower.contains("sha-256") || err_lower.contains("sha256"))
            && err_lower.contains("mismatch"),
        "expected SHA-256 mismatch error, got: {}",
        err_msg
    );

    let bad_dest = PathBuf::from(&bad_final.dest_dir);
    assert!(
        !bad_dest.join("bad.bin").exists(),
        "corrupted bad.bin must not exist on disk"
    );
    assert!(
        !bad_dest.join("bad.bin.part").exists(),
        "corrupted bad.bin.part must be cleaned up on SHA-256 mismatch"
    );

    server.abort();
}

#[tokio::test]
async fn test_hf_429_rate_limit_retries_and_succeeds() {
    let attempts = Arc::new(AtomicUsize::new(0));
    let attempts_state = attempts.clone();

    let app = Router::new().route(
        "/api/models",
        get(move || {
            let attempts = attempts_state.clone();
            async move {
                let n = attempts.fetch_add(1, Ordering::SeqCst);
                if n == 0 {
                    return Response::builder()
                        .status(StatusCode::TOO_MANY_REQUESTS)
                        .header(header::RETRY_AFTER, "0")
                        .body(Body::from("rate limit exceeded"))
                        .unwrap();
                }

                let payload = serde_json::json!([
                    {
                        "id": "Qwen/Qwen2.5-7B-Instruct",
                        "downloads": 500000,
                        "likes": 1200,
                        "pipeline_tag": "text-generation",
                        "tags": ["transformers", "safetensors"],
                        "gated": false,
                        "private": false
                    }
                ]);
                Response::builder()
                    .status(StatusCode::OK)
                    .header(header::CONTENT_TYPE, "application/json")
                    .body(Body::from(payload.to_string()))
                    .unwrap()
            }
        }),
    );

    let (base_url, server) = spawn_mock_server(app).await;
    let client = HfClient::with_base_url(base_url);

    let models = client
        .search_models("qwen", 5, None, None)
        .await
        .expect("search_models should retry after HTTP 429 and succeed");

    assert_eq!(
        attempts.load(Ordering::SeqCst),
        2,
        "expected exactly 2 requests (initial 429 + 1 retry)"
    );
    assert_eq!(models.len(), 1);
    assert_eq!(models[0].id, "Qwen/Qwen2.5-7B-Instruct");
    assert_eq!(models[0].author, "Qwen");

    server.abort();
}

#[tokio::test]
async fn test_hf_server_routes_download_and_get_by_id() {
    let config_bytes = br#"{"model_type":"qwen2"}"#.to_vec();
    let weights_bytes: Vec<u8> = (0..2048usize).map(|i| ((i * 23 + 1) % 251) as u8).collect();
    let tree_json = serde_json::json!([
        {
            "type": "file",
            "path": "config.json",
            "size": config_bytes.len(),
            "oid": "blob-cfg"
        },
        {
            "type": "file",
            "path": "model.safetensors",
            "size": weights_bytes.len(),
            "oid": "blob-st"
        }
    ])
    .to_string();

    let mock_hf_app = Router::new()
        .route(
            "/api/models/org/route-test-model/tree/main",
            get(move || {
                let body = tree_json.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/route-test-model/resolve/main/config.json",
            get(move || {
                let body = config_bytes.clone();
                async move { (StatusCode::OK, body) }
            }),
        )
        .route(
            "/org/route-test-model/resolve/main/model.safetensors",
            get(move || {
                let body = weights_bytes.clone();
                async move { (StatusCode::OK, body) }
            }),
        );

    let (mock_url, mock_hf_server) = spawn_mock_server(mock_hf_app).await;

    let tmp = tempdir().unwrap();
    let mut paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().unwrap();
    paths.legacy_mlx_models = None;

    let state = Arc::new(AppState::with_hf(
        paths.clone(),
        DownloadManager::with_client(HfClient::with_base_url(mock_url)),
    ));
    let html_renderer: HtmlRenderer = Arc::new(|_| "<html><body>test</body></html>".to_string());
    let app = build_router(state, html_renderer);
    let (api_url, api_server) = spawn_mock_server(app).await;

    let http = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client");

    // 1. POST /api/hf/download -> 202 Accepted + task id
    let post_resp = http
        .post(format!("{api_url}/api/hf/download"))
        .json(&serde_json::json!({
            "repo_id": "org/route-test-model",
            "revision": "main"
        }))
        .send()
        .await
        .expect("POST /api/hf/download should succeed");
    assert_eq!(post_resp.status(), reqwest::StatusCode::ACCEPTED);

    let created: HfDownloadTask = post_resp
        .json()
        .await
        .expect("POST /api/hf/download should return HfDownloadTask JSON");
    assert!(!created.id.is_empty(), "download task id must not be empty");
    assert_eq!(created.repo_id, "org/route-test-model");
    let task_id = created.id;

    // 2. Poll GET /api/hf/downloads/:id until completed
    let deadline = tokio::time::Instant::now() + Duration::from_secs(10);
    let final_task = loop {
        let resp = http
            .get(format!("{api_url}/api/hf/downloads/{task_id}"))
            .send()
            .await
            .expect("GET /api/hf/downloads/:id should succeed");
        assert_eq!(
            resp.status(),
            reqwest::StatusCode::OK,
            "GET /api/hf/downloads/:id must return 200 OK"
        );

        let body: serde_json::Value = resp
            .json()
            .await
            .expect("GET /api/hf/downloads/:id must return valid JSON");
        let task_val = body.get("task").unwrap_or(&body);
        assert_eq!(task_val["id"].as_str(), Some(task_id.as_str()));

        let status = task_val["status"].as_str().unwrap_or("");
        if status == "completed" {
            break task_val.clone();
        }
        assert_ne!(
            status, "failed",
            "download task unexpectedly failed: {task_val}"
        );
        assert_ne!(
            status, "cancelled",
            "download task unexpectedly cancelled: {task_val}"
        );

        if tokio::time::Instant::now() >= deadline {
            panic!("timed out waiting for download task {task_id} to complete; last={task_val}");
        }
        tokio::time::sleep(Duration::from_millis(25)).await;
    };

    assert_eq!(final_task["completed_files"].as_u64(), Some(2));
    assert_eq!(final_task["total_files"].as_u64(), Some(2));

    // 3. Verify GET /api/hf/local lists the downloaded model
    let local_resp = http
        .get(format!("{api_url}/api/hf/local"))
        .send()
        .await
        .expect("GET /api/hf/local should succeed");
    assert_eq!(local_resp.status(), reqwest::StatusCode::OK);

    let local_json: serde_json::Value = local_resp
        .json()
        .await
        .expect("GET /api/hf/local must return JSON");
    let models = local_json["models"]
        .as_array()
        .expect("GET /api/hf/local must contain 'models' array");
    let model_entry = models
        .iter()
        .find(|m| {
            m["source"].as_str() == Some("panyaforge")
                && m["repo_id"].as_str() == Some("org/route-test-model")
        })
        .expect("GET /api/hf/local must list the downloaded model");

    let model_name = model_entry["name"]
        .as_str()
        .expect("local model entry must include name")
        .to_string();
    assert_eq!(model_name, "org--route-test-model");
    assert_eq!(model_entry["deletable"].as_bool(), Some(true));
    assert_eq!(model_entry["format"].as_str(), Some("Safetensors"));

    let model_dir = paths.models.join(&model_name);
    assert!(model_dir.is_dir(), "downloaded model directory must exist");

    // 4. Call DELETE /api/hf/local/:name and verify clean deletion
    let del_resp = http
        .delete(format!("{api_url}/api/hf/local/{model_name}"))
        .send()
        .await
        .expect("DELETE /api/hf/local/:name should succeed");
    assert_eq!(del_resp.status(), reqwest::StatusCode::OK);

    let del_json: serde_json::Value = del_resp
        .json()
        .await
        .expect("DELETE /api/hf/local/:name must return JSON");
    assert_eq!(del_json["deleted"].as_str(), Some(model_name.as_str()));
    assert!(
        !model_dir.exists(),
        "model directory must be deleted from disk"
    );

    let after_resp = http
        .get(format!("{api_url}/api/hf/local"))
        .send()
        .await
        .expect("GET /api/hf/local after delete should succeed");
    assert_eq!(after_resp.status(), reqwest::StatusCode::OK);
    let after_json: serde_json::Value = after_resp.json().await.unwrap();
    let still_present = after_json["models"]
        .as_array()
        .expect("'models' must be an array")
        .iter()
        .any(|m| {
            m["source"].as_str() == Some("panyaforge")
                && m["name"].as_str() == Some(model_name.as_str())
        });
    assert!(
        !still_present,
        "deleted model must no longer appear in GET /api/hf/local"
    );

    api_server.abort();
    mock_hf_server.abort();
}

#[tokio::test]
async fn hf_embeddings_catalog_and_hardware_rag_tier_endpoint() {
    let tmp = tempdir().expect("create tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    let html_renderer: HtmlRenderer = Arc::new(|_| "<html><body>test</body></html>".to_string());

    let (addr, listener, router) = panyaforge::server::bind_server(paths, 0, html_renderer)
        .await
        .expect("bind server on 127.0.0.1:0");
    let server = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let resp = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback client")
        .get(format!("http://{addr}/api/hf/embeddings-catalog"))
        .send()
        .await
        .expect("GET /api/hf/embeddings-catalog should succeed");
    assert_eq!(resp.status(), reqwest::StatusCode::OK);

    let body: serde_json::Value = resp
        .json()
        .await
        .expect("GET /api/hf/embeddings-catalog must return valid JSON");
    server.abort();

    let models = body["models"]
        .as_array()
        .expect("response must include 'models' array");
    assert_eq!(models.len(), 4);

    let expected_ids = [
        "BAAI/bge-m3",
        "intfloat/multilingual-e5-large",
        "BAAI/bge-reranker-v2-m3",
        "nomic-ai/nomic-embed-text-v1.5",
    ];
    for expected_id in expected_ids {
        let entry = models
            .iter()
            .find(|m| m["id"].as_str() == Some(expected_id))
            .unwrap_or_else(|| {
                panic!("curated model {expected_id} missing from embeddings catalog")
            });
        let desc_en = entry["description_en"]
            .as_str()
            .expect("model entry must include description_en");
        let desc_th = entry["description_th"]
            .as_str()
            .expect("model entry must include description_th");
        assert!(
            !desc_en.trim().is_empty(),
            "model {expected_id} must have non-empty description_en"
        );
        assert!(
            desc_th
                .chars()
                .any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)),
            "model {expected_id} must have Thai description_th, got: {desc_th}"
        );
    }

    assert!(
        models
            .iter()
            .any(|m| m["pipeline_tag"].as_str() == Some("feature-extraction")),
        "embeddings catalog must include feature-extraction embedding models"
    );
    assert!(
        models
            .iter()
            .any(|m| m["pipeline_tag"].as_str() == Some("text-ranking")),
        "embeddings catalog must include a text-ranking reranker model"
    );

    let hw_rec = body["hardware_recommendation"]
        .as_object()
        .expect("response must include 'hardware_recommendation' object");
    assert_eq!(
        hw_rec
            .get("fallback_model")
            .and_then(serde_json::Value::as_str),
        Some("local_hash"),
        "hardware_recommendation.fallback_model must be local_hash"
    );
    assert!(
        hw_rec
            .get("tier")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| !s.trim().is_empty()),
        "hardware_recommendation.tier must be a non-empty string"
    );
    assert!(
        hw_rec
            .get("primary_model")
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| !s.trim().is_empty()),
        "hardware_recommendation.primary_model must be a non-empty string"
    );
    assert!(
        hw_rec
            .get("recommended_dim")
            .and_then(serde_json::Value::as_u64)
            .is_some_and(|d| d > 0),
        "hardware_recommendation.recommended_dim must be positive"
    );
    let notes_en = hw_rec
        .get("notes_en")
        .and_then(serde_json::Value::as_str)
        .expect("hardware_recommendation must include notes_en");
    assert!(
        !notes_en.trim().is_empty(),
        "hardware_recommendation.notes_en must be non-empty"
    );
    let notes_th = hw_rec
        .get("notes_th")
        .and_then(serde_json::Value::as_str)
        .expect("hardware_recommendation must include notes_th");
    assert!(
        !notes_th.trim().is_empty()
            && notes_th
                .chars()
                .any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)),
        "hardware_recommendation.notes_th must be non-empty bilingual Thai guidance, got: {notes_th}"
    );
}
