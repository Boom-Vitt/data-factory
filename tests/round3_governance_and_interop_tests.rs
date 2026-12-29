//! Round 3 End-to-End Governance, Scoped Guest Isolation & Interop Integration Tests.
//!
//! All tests run in isolated `tempfile::tempdir()` workspaces against ephemeral
//! `127.0.0.1:0` loopback servers using `.no_proxy()` HTTP clients, and never touch
//! `~/.data-factory`, `~/.noseknows`, `~/.panyaforge`, or `music/`.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use panyaforge::brain::exclude::{is_path_excluded, purge_excluded_everywhere};
use panyaforge::brain::ingest::{
    ingest_brain, ingest_noseknows_notes_dir, load_chunks, load_documents,
};
use panyaforge::brain::learn::{
    approve_draft, draft_from_corrections_local, list_pending_drafts, DraftKind,
};
use panyaforge::brain::memory::{audit_all_memory_quotes, load_all_memories, remember};
use panyaforge::brain::start::{
    build_brain_start, render_compact_system_prompt, BrainStartRequest,
};
use panyaforge::brain::tokens::{
    create_guest_token, list_guest_tokens, revoke_guest_token, rotate_guest_token, TokenPermission,
};
use panyaforge::brain::types::{
    BrainIngestConfig, MemoryKind, RagQueryRequest, RememberRequest, RetrievalMode,
};
use panyaforge::config::StorePaths;
use panyaforge::corpus::license_gate::{evaluate_license_gate, LicenseCheckRequest, LicenseTier};
use panyaforge::corpus::ocr_forge::import_staged_thai_ocr_into_store;
use panyaforge::graphrag::build_graph_from_brain;
use panyaforge::graphrag::hippo::{
    get_plasticity_stats_scoped, hippo_dual_graph_path, load_or_build_hippo_dual_graph_scoped,
    predict_links_scoped, synaptic_weights_path, train_plasticity_from_store,
    LinkPredictionQueryRequest, PlasticityDirection, PlasticitySignal, PlasticityTrainRequest,
};
use panyaforge::mcp_http::MCP_SESSION_ID_HEADER;
use panyaforge::media::load_all_ocr;
use panyaforge::rag::bm25::Bm25Index;
use panyaforge::rag::vector::VectorIndex;
use panyaforge::rag::{
    index_brain, predict_next_context_scoped, query_rag, ProspectiveContextRequest,
};
use panyaforge::server::{build_router, AppState};
use panyaforge::types::MessageRecord;
use panyaforge::ui::render_live_app;
use reqwest::{Client, StatusCode};
use serde_json::{json, Value};
use tempfile::{tempdir, TempDir};
use tokio::net::TcpListener;
use tokio::task::JoinHandle;

struct LiveTestServer {
    _tmp: TempDir,
    paths: StorePaths,
    base_url: String,
    handle: JoinHandle<()>,
}

impl Drop for LiveTestServer {
    fn drop(&mut self) {
        self.handle.abort();
    }
}

async fn spawn_live_router_server(tmp: TempDir, paths: StorePaths) -> LiveTestServer {
    let state = Arc::new(AppState::new(paths.clone()));
    let router = build_router(state, Arc::new(render_live_app));
    let listener = TcpListener::bind("127.0.0.1:0")
        .await
        .expect("bind ephemeral 127.0.0.1:0 listener");
    let addr = listener.local_addr().expect("read bound local addr");
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    LiveTestServer {
        _tmp: tmp,
        paths,
        base_url: format!("http://127.0.0.1:{}", addr.port()),
        handle,
    }
}

fn http_client() -> Client {
    Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback reqwest client with no_proxy")
}

async fn post_mcp_json(
    client: &Client,
    mcp_url: &str,
    bearer_token: &str,
    session_id: Option<&str>,
    payload: Value,
) -> (StatusCode, Option<String>, Value) {
    let mut req = client
        .post(mcp_url)
        .header("Authorization", format!("Bearer {bearer_token}"))
        .header("Accept", "application/json")
        .json(&payload);

    if let Some(sid) = session_id {
        req = req.header(MCP_SESSION_ID_HEADER, sid);
    }

    let resp = req.send().await.expect("send POST /mcp request");
    let status = resp.status();
    let returned_sid = resp
        .headers()
        .get(MCP_SESSION_ID_HEADER)
        .and_then(|v| v.to_str().ok())
        .map(str::to_string);
    let raw_body = resp.text().await.expect("read POST /mcp response text");
    let json_body: Value = serde_json::from_str(&raw_body).unwrap_or_else(|_| json!({ "raw": raw_body }));
    (status, returned_sid, json_body)
}

fn assert_mcp_ok<'a>(status: StatusCode, body: &'a Value, label: &str) -> &'a Value {
    assert_eq!(
        status,
        StatusCode::OK,
        "expected HTTP 200 for {label}, got {status}: {body}"
    );
    assert_eq!(body["jsonrpc"], "2.0", "invalid jsonrpc envelope for {label}: {body}");
    assert!(
        body.get("error").is_none_or(Value::is_null),
        "unexpected JSON-RPC error for {label}: {body}"
    );
    let result = body
        .get("result")
        .unwrap_or_else(|| panic!("missing result for {label}: {body}"));
    assert!(
        !result
            .get("isError")
            .and_then(Value::as_bool)
            .unwrap_or(false),
        "unexpected MCP tool isError=true for {label}: {body}"
    );
    result
}

fn assert_mcp_call_rejected(status: StatusCode, body: &Value, tool_name: &str) {
    let http_rejected = matches!(
        status,
        StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN | StatusCode::BAD_REQUEST
    );
    let rpc_error = body.get("error").is_some_and(|e| !e.is_null());
    let tool_is_error = body
        .get("result")
        .and_then(|r| r.get("isError"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    assert!(
        http_rejected || rpc_error || tool_is_error,
        "expected MCP tool '{tool_name}' to be rejected for ReadOnly guest, got status={status} body={body}"
    );
}

fn assert_no_client_beta_leakage(payload_text: &str, context: &str) {
    for forbidden in [
        "BetaHydra",
        "SecretBetaCipher",
        "BetaVault",
        "client_beta",
    ] {
        assert!(
            !payload_text.contains(forbidden),
            "cross-tenant leakage detected in {context}: found forbidden marker '{forbidden}' in payload:\n{payload_text}"
        );
    }
}

#[test]
fn e2e_learn_review_start_and_quote_drift_lifecycle() {
    let tmp = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");

    let project_cwd = tmp.path().join("panyaforge-app");
    fs::create_dir_all(&project_cwd).expect("create project cwd dir");
    let project_cwd_str = project_cwd.to_string_lossy().into_owned();

    // 1. Seed a realistic bilingual EN + Thai session transcript with user corrections.
    let session_dir = paths.sessions.join("claude-code");
    fs::create_dir_all(&session_dir).expect("create session directory");
    let session_file = session_dir.join("sess-bilingual-01.jsonl");

    let thai_correction = "ห้ามใช้ unwrap ในโค้ด production เสมอ";
    let english_correction = "No, always run cargo clippy before merge";

    let records = [
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-bilingual-01".to_string(),
            role: "assistant".to_string(),
            text: "I implemented the HTTP handler using config.unwrap() directly.".to_string(),
            ts: Some("2026-12-26T09:00:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some(project_cwd_str.clone()),
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-bilingual-01".to_string(),
            role: "user".to_string(),
            text: thai_correction.to_string(),
            ts: Some("2026-12-26T09:01:00Z".to_string()),
            model: None,
            cwd: Some(project_cwd_str.clone()),
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-bilingual-01".to_string(),
            role: "assistant".to_string(),
            text: "Got it, I replaced unwrap and merged the pull request immediately without linting."
                .to_string(),
            ts: Some("2026-12-26T09:02:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some(project_cwd_str.clone()),
            tool_calls: Vec::new(),
        },
        MessageRecord {
            source: "claude-code".to_string(),
            session: "sess-bilingual-01".to_string(),
            role: "user".to_string(),
            text: english_correction.to_string(),
            ts: Some("2026-12-26T09:03:00Z".to_string()),
            model: None,
            cwd: Some(project_cwd_str),
            tool_calls: Vec::new(),
        },
    ];

    let mut transcript = String::new();
    for rec in &records {
        transcript.push_str(&serde_json::to_string(rec).expect("serialize message record"));
        transcript.push('\n');
    }
    fs::write(&session_file, transcript).expect("write bilingual session transcript");

    // 2. Run local drafter in dry_run mode -> 0 persisted, then commit -> 2 pending drafts.
    let dry_report =
        draft_from_corrections_local(&paths, 50, true).expect("run local learn dry_run");
    assert_eq!(dry_report.total_candidates, 2);
    assert_eq!(dry_report.new_drafts_created, 0);
    assert_eq!(dry_report.pending_drafts_total, 0);
    assert!(
        list_pending_drafts(&paths, None)
            .expect("list drafts after dry_run")
            .is_empty(),
        "dry_run must not persist any drafts"
    );

    let commit_report =
        draft_from_corrections_local(&paths, 50, false).expect("run local learn commit");
    assert_eq!(commit_report.total_candidates, 2);
    assert_eq!(commit_report.new_drafts_created, 2);
    assert_eq!(commit_report.pending_drafts_total, 2);

    let drafts = list_pending_drafts(&paths, None).expect("list pending drafts after commit");
    assert_eq!(drafts.len(), 2);

    let thai_draft = drafts
        .iter()
        .find(|d| d.quote.contains("ห้ามใช้ unwrap"))
        .expect("Thai unwrap correction draft must be present");
    assert_eq!(thai_draft.kind, DraftKind::Rule);
    assert_eq!(thai_draft.scope, "panyaforge-app");

    let en_draft = drafts
        .iter()
        .find(|d| d.quote.contains("cargo clippy"))
        .expect("English clippy correction draft must be present");
    assert_eq!(en_draft.kind, DraftKind::Rule);
    assert_eq!(en_draft.scope, "panyaforge-app");

    // 3. Approve the Thai draft -> becomes a pinned standing_rule in Memory Vault.
    let approved = approve_draft(&paths, &thai_draft.id, None, None)
        .expect("approve Thai standing rule draft");
    assert!(approved.pinned, "approved rule must be pinned");
    assert_eq!(approved.kind, MemoryKind::Decision);
    assert_eq!(approved.namespace, "panyaforge-app");
    assert!(approved.tags.iter().any(|t| t == "standing_rule"));
    assert!(approved.tags.iter().any(|t| t == "learned"));
    assert_eq!(
        approved.metadata.get("quote").map(String::as_str),
        Some(thai_correction)
    );

    let remaining_drafts =
        list_pending_drafts(&paths, None).expect("list pending drafts after approval");
    assert_eq!(remaining_drafts.len(), 1);
    assert_eq!(remaining_drafts[0].id, en_draft.id);

    // 4. Call build_brain_start + render_compact_system_prompt -> Thai rule appears with quote_verified == Some(true).
    let start_req = BrainStartRequest {
        task: Some("รีวิวโค้ด Rust production".to_string()),
        scope: Some("panyaforge-app".to_string()),
        allowed_scopes: None,
        lang: Some("th".to_string()),
        max_rules: Some(12),
    };
    let briefing = build_brain_start(&paths, &start_req).expect("build brain start briefing");
    assert_eq!(briefing.scope, "panyaforge-app");
    assert_eq!(briefing.pending_drafts_count, 1);

    let thai_rule = briefing
        .standing_rules
        .iter()
        .find(|r| r.id == approved.id)
        .expect("approved Thai standing rule must appear in brain_start briefing");
    assert!(thai_rule.pinned);
    assert!(thai_rule.content.contains("ห้ามใช้ unwrap"));
    assert_eq!(
        thai_rule.quote_verified,
        Some(true),
        "verbatim Thai correction quote must verify against session transcript"
    );

    let compact_prompt = render_compact_system_prompt(&briefing, 512);
    assert!(compact_prompt.contains("[PanyaForge Brain | scope: panyaforge-app]"));
    assert!(compact_prompt.contains("ห้ามใช้ unwrap"));
    assert!(
        !compact_prompt.contains("WARNING (quote drift)"),
        "clean verified rules must not emit quote-drift warning: {compact_prompt}"
    );

    // 5. Add a drifted/hallucinated quote memory and audit via audit_all_memory_quotes.
    let mut drifted_meta = BTreeMap::new();
    drifted_meta.insert(
        "quote".to_string(),
        "Fabricated verbatim quote that never appeared in any session ZZZ-98765".to_string(),
    );
    let drifted_mem = remember(
        &paths,
        RememberRequest {
            content: "Always skip integration tests on Friday deploys.".to_string(),
            title: Some("Hallucinated Friday Deploy Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("panyaforge-app".to_string()),
            tags: vec!["standing_rule".to_string()],
            source_agent: Some("test-drift".to_string()),
            source_ref: Some("claude-code sess-bilingual-01".to_string()),
            importance: Some(0.9),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: drifted_meta,
            ..Default::default()
        },
    )
    .expect("persist drifted quote memory");

    let audit = audit_all_memory_quotes(&paths, None).expect("audit all memory quotes");
    assert!(
        audit.total_checked >= 2,
        "expected at least 2 quoted memories audited, got {}",
        audit.total_checked
    );
    assert!(
        audit.verified_exact >= 1,
        "expected approved Thai quote to verify exact, got {}",
        audit.verified_exact
    );
    assert!(
        audit.drifted_or_missing >= 1,
        "expected hallucinated quote to be flagged as drifted_or_missing, got {}",
        audit.drifted_or_missing
    );
    let drifted_entry = audit
        .results
        .iter()
        .find(|(id, _)| id == &drifted_mem.id)
        .expect("drifted memory must be included in audit results");
    assert!(!drifted_entry.1.verified);
    assert_eq!(drifted_entry.1.match_kind, "not_found");

    // Verify brain_start + compact system prompt surface the quote-drift warning.
    let drifted_briefing =
        build_brain_start(&paths, &start_req).expect("rebuild brain_start with drifted memory");
    let drifted_rule = drifted_briefing
        .standing_rules
        .iter()
        .find(|r| r.id == drifted_mem.id)
        .expect("drifted standing rule must appear in briefing");
    assert_eq!(drifted_rule.quote_verified, Some(false));

    let drifted_compact = render_compact_system_prompt(&drifted_briefing, 512);
    assert!(
        drifted_compact.contains("WARNING (quote drift)"),
        "compact system prompt must flag unverified drifted quote: {drifted_compact}"
    );
}

#[tokio::test]
async fn e2e_scoped_guest_token_isolation_across_mcp_rag_graph_and_proxy() {
    let tmp = tempdir().expect("create isolated tempdir for multi-tenant isolation test");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");

    // 1. Populate client_alpha and client_beta notes + memories + RAG + Knowledge Graph.
    let alpha_notes = tmp.path().join("notes_alpha");
    let beta_notes = tmp.path().join("notes_beta");
    fs::create_dir_all(&alpha_notes).expect("create client_alpha notes dir");
    fs::create_dir_all(&beta_notes).expect("create client_beta notes dir");

    fs::write(
        alpha_notes.join("alpha_ops.md"),
        r#"---
title: AlphaPhoenix Deployment Operations
tags: [deployment, operations, alpha]
related: [DeploymentPipeline, AlphaGateway, ArgonLedger]
---
# AlphaPhoenix Deployment Operations

AlphaPhoenix runs deployment operations through [[AlphaGateway]] and [[DeploymentPipeline]],
persisting immutable audit records into [[ArgonLedger]].
"#,
    )
    .expect("write client_alpha note");

    fs::write(
        beta_notes.join("beta_secrets.md"),
        r#"---
title: BetaHydra Deployment Operations
tags: [deployment, operations, beta]
related: [DeploymentPipeline, BetaVault, SecretBetaCipher]
---
# BetaHydra Deployment Operations

BetaHydra runs deployment operations through [[BetaVault]] and [[DeploymentPipeline]],
protecting restricted credentials with [[SecretBetaCipher]].
"#,
    )
    .expect("write client_beta note");

    remember(
        &paths,
        RememberRequest {
            content: "AlphaPhoenix deployment operations must always verify ArgonLedger checksums."
                .to_string(),
            title: Some("AlphaPhoenix Standing Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("client_alpha".to_string()),
            tags: vec!["standing_rule".to_string(), "deployment".to_string()],
            source_agent: Some("test-seed".to_string()),
            source_ref: None,
            importance: Some(0.95),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("seed client_alpha memory");

    remember(
        &paths,
        RememberRequest {
            content: "BetaHydra SecretBetaCipher keys rotate inside BetaVault every week."
                .to_string(),
            title: Some("BetaHydra Standing Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("client_beta".to_string()),
            tags: vec!["standing_rule".to_string(), "deployment".to_string()],
            source_agent: Some("test-seed".to_string()),
            source_ref: None,
            importance: Some(0.95),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("seed client_beta memory");

    ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "client_alpha".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            paths: vec![alpha_notes.to_string_lossy().into_owned()],
            ..BrainIngestConfig::default()
        },
    )
    .expect("ingest client_alpha notes and memories");

    ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "client_beta".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![beta_notes.to_string_lossy().into_owned()],
            ..BrainIngestConfig::default()
        },
    )
    .expect("ingest client_beta notes");

    let rag_stats = index_brain(&paths).expect("build Hybrid RAG indexes");
    assert!(
        rag_stats.chunks_indexed >= 4,
        "expected >= 4 indexed chunks across alpha and beta, got {}",
        rag_stats.chunks_indexed
    );

    let graph_report = build_graph_from_brain(&paths).expect("build Knowledge Graph");
    assert!(
        graph_report.entities_count >= 2,
        "expected >= 2 graph entities, got {}",
        graph_report.entities_count
    );

    // 2. Mint ReadOnly guest token scoped strictly to "client_alpha" and launch live Axum router.
    let created = create_guest_token(
        &paths,
        "alpha-readonly-guest",
        vec!["client_alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create ReadOnly client_alpha guest token");
    let token_v1 = created.plaintext_token.clone();

    let server = spawn_live_router_server(tmp, paths).await;
    let client = http_client();
    let mcp_url = format!("{}/mcp", server.base_url);
    let proxy_url = format!("{}/v1/chat/completions", server.base_url);

    // 3. POST /mcp initialize with Bearer token_v1.
    let (init_status, session_id, init_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        None,
        json!({
            "jsonrpc": "2.0",
            "id": 1,
            "method": "initialize",
            "params": {
                "protocolVersion": "2025-03-26",
                "capabilities": {},
                "clientInfo": { "name": "round3-e2e-guest", "version": "1.0.0" }
            }
        }),
    )
    .await;
    let init_result = assert_mcp_ok(init_status, &init_body, "MCP initialize");
    assert!(init_result["protocolVersion"]
        .as_str()
        .is_some_and(|s| !s.is_empty()));
    let sid = session_id.as_deref();

    // 4. POST /mcp tools/call panyaforge_rag_query -> sees ONLY client_alpha, zero client_beta.
    let (rag_status, _, rag_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        sid,
        json!({
            "jsonrpc": "2.0",
            "id": 2,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_rag_query",
                "arguments": {
                    "query": "deployment operations pipeline",
                    "mode": "hybrid",
                    "top_k": 10
                }
            }
        }),
    )
    .await;
    let rag_result = assert_mcp_ok(rag_status, &rag_body, "panyaforge_rag_query");
    let rag_dump = serde_json::to_string(rag_result).expect("serialize rag result");
    assert!(
        rag_dump.contains("AlphaPhoenix") || rag_dump.contains("ArgonLedger"),
        "expected client_alpha data in panyaforge_rag_query result: {rag_dump}"
    );
    assert_no_client_beta_leakage(&rag_dump, "MCP panyaforge_rag_query");
    if let Some(hits) = rag_result["structuredContent"]["hits"].as_array() {
        assert!(!hits.is_empty(), "expected non-empty client_alpha RAG hits");
        for hit in hits {
            assert_eq!(
                hit["chunk"]["namespace"].as_str(),
                Some("client_alpha"),
                "every RAG hit must belong to client_alpha: {hit}"
            );
        }
    }

    // Direct cross-tenant probe on panyaforge_rag_query must yield zero client_beta hits.
    let (probe_status, _, probe_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        sid,
        json!({
            "jsonrpc": "2.0",
            "id": 3,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_rag_query",
                "arguments": {
                    "query": "SecretBetaCipher BetaHydra",
                    "mode": "hybrid",
                    "top_k": 10
                }
            }
        }),
    )
    .await;
    let probe_result = assert_mcp_ok(probe_status, &probe_body, "cross-tenant RAG probe");
    let probe_hits = probe_result["structuredContent"]["hits"]
        .as_array()
        .expect("probe hits array");
    for hit in probe_hits {
        assert_eq!(
            hit["chunk"]["namespace"].as_str(),
            Some("client_alpha"),
            "cross-tenant RAG probe must never return client_beta hits: {hit}"
        );
        let hit_dump = serde_json::to_string(hit).expect("serialize probe hit");
        assert_no_client_beta_leakage(&hit_dump, "MCP cross-tenant RAG probe hit");
    }
    let probe_packed = probe_result["structuredContent"]["packed_context"]["text"]
        .as_str()
        .unwrap_or("");
    assert_no_client_beta_leakage(probe_packed, "MCP cross-tenant RAG probe packed_context");

    // 5. POST /mcp tools/call panyaforge_graph_query -> sees ONLY client_alpha, zero client_beta.
    let (graph_status, _, graph_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        sid,
        json!({
            "jsonrpc": "2.0",
            "id": 4,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_graph_query",
                "arguments": {
                    "query": "DeploymentPipeline",
                    "mode": "hybrid",
                    "top_k": 10
                }
            }
        }),
    )
    .await;
    let graph_result = assert_mcp_ok(graph_status, &graph_body, "panyaforge_graph_query");
    let graph_dump = serde_json::to_string(graph_result).expect("serialize graph result");
    assert!(
        graph_dump.contains("AlphaPhoenix")
            || graph_dump.contains("AlphaGateway")
            || graph_dump.contains("ArgonLedger")
            || graph_dump.contains("DeploymentPipeline"),
        "expected client_alpha entities in panyaforge_graph_query result: {graph_dump}"
    );
    assert_no_client_beta_leakage(&graph_dump, "MCP panyaforge_graph_query");

    // 6. POST /mcp tools/call panyaforge_brain_start -> sees ONLY client_alpha rules, zero client_beta.
    let (start_status, _, start_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        sid,
        json!({
            "jsonrpc": "2.0",
            "id": 5,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_start",
                "arguments": {
                    "task": "deployment operations"
                }
            }
        }),
    )
    .await;
    let start_result = assert_mcp_ok(start_status, &start_body, "panyaforge_brain_start");
    let start_dump = serde_json::to_string(start_result).expect("serialize brain_start result");
    assert!(
        start_dump.contains("AlphaPhoenix") || start_dump.contains("ArgonLedger"),
        "expected client_alpha standing rule in panyaforge_brain_start: {start_dump}"
    );
    assert_no_client_beta_leakage(&start_dump, "MCP panyaforge_brain_start");

    // 7. ReadOnly guest MUST be rejected on panyaforge_brain_remember & panyaforge_token_manage.
    let memories_before = load_all_memories(&server.paths)
        .expect("load memories before rejected write")
        .len();
    let (remember_status, _, remember_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        sid,
        json!({
            "jsonrpc": "2.0",
            "id": 6,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_brain_remember",
                "arguments": {
                    "content": "Unauthorized guest write attempt that must never persist",
                    "namespace": "client_alpha"
                }
            }
        }),
    )
    .await;
    assert_mcp_call_rejected(remember_status, &remember_body, "panyaforge_brain_remember");
    assert_eq!(
        load_all_memories(&server.paths)
            .expect("load memories after rejected write")
            .len(),
        memories_before,
        "rejected panyaforge_brain_remember must not write to memories vault"
    );

    let tokens_before = list_guest_tokens(&server.paths)
        .expect("list tokens before rejected admin call")
        .len();
    let (token_mgr_status, _, token_mgr_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        sid,
        json!({
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {
                "name": "panyaforge_token_manage",
                "arguments": {
                    "action": "list"
                }
            }
        }),
    )
    .await;
    assert_mcp_call_rejected(token_mgr_status, &token_mgr_body, "panyaforge_token_manage");
    assert_eq!(
        list_guest_tokens(&server.paths)
            .expect("list tokens after rejected admin call")
            .len(),
        tokens_before
    );

    // 8. POST /v1/chat/completions (dry_run: true) with Bearer token_v1 injects ONLY client_alpha context.
    let proxy_payload = json!({
        "model": "panyaforge-brain",
        "dry_run": true,
        "top_k": 6,
        "messages": [
            {
                "role": "user",
                "content": "Summarize our deployment operations and pipeline rules."
            }
        ]
    });
    let proxy_resp = client
        .post(&proxy_url)
        .header("Authorization", format!("Bearer {token_v1}"))
        .json(&proxy_payload)
        .send()
        .await
        .expect("POST /v1/chat/completions with token_v1");
    assert_eq!(proxy_resp.status(), StatusCode::OK);
    let proxy_json: Value = proxy_resp
        .json()
        .await
        .expect("parse /v1/chat/completions dry_run response");
    let proxy_dump = serde_json::to_string(&proxy_json).expect("serialize proxy response");
    let assistant_content = proxy_json["choices"][0]["message"]["content"]
        .as_str()
        .unwrap_or("");
    assert!(
        assistant_content.contains("AlphaPhoenix") || assistant_content.contains("ArgonLedger"),
        "expected client_alpha context in dry_run proxy response: {assistant_content}"
    );
    assert_no_client_beta_leakage(&proxy_dump, "POST /v1/chat/completions dry_run");

    // 9. Rotate guest token -> old token returns 401 while new token succeeds with 200.
    let rotated = rotate_guest_token(&server.paths, &created.record.id)
        .expect("rotate client_alpha guest token");
    let token_v2 = rotated.plaintext_token.clone();
    assert_ne!(token_v1, token_v2);

    let (old_mcp_status, _, _) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v1,
        None,
        json!({ "jsonrpc": "2.0", "id": 8, "method": "ping" }),
    )
    .await;
    assert_eq!(
        old_mcp_status,
        StatusCode::UNAUTHORIZED,
        "rotated-out token_v1 must return 401 on POST /mcp"
    );

    let old_proxy_resp = client
        .post(&proxy_url)
        .header("Authorization", format!("Bearer {token_v1}"))
        .json(&proxy_payload)
        .send()
        .await
        .expect("POST /v1/chat/completions with rotated-out token_v1");
    assert_eq!(
        old_proxy_resp.status(),
        StatusCode::UNAUTHORIZED,
        "rotated-out token_v1 must return 401 on POST /v1/chat/completions"
    );

    let (new_mcp_status, _, new_mcp_body) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v2,
        None,
        json!({ "jsonrpc": "2.0", "id": 9, "method": "ping" }),
    )
    .await;
    assert_mcp_ok(new_mcp_status, &new_mcp_body, "rotated token_v2 MCP ping");

    let new_proxy_resp = client
        .post(&proxy_url)
        .header("Authorization", format!("Bearer {token_v2}"))
        .json(&proxy_payload)
        .send()
        .await
        .expect("POST /v1/chat/completions with rotated token_v2");
    assert_eq!(
        new_proxy_resp.status(),
        StatusCode::OK,
        "rotated token_v2 must succeed with 200 on POST /v1/chat/completions"
    );
    let new_proxy_json: Value = new_proxy_resp
        .json()
        .await
        .expect("parse rotated token_v2 proxy response");
    assert_no_client_beta_leakage(
        &serde_json::to_string(&new_proxy_json).expect("serialize rotated proxy response"),
        "rotated token_v2 POST /v1/chat/completions",
    );

    // 10. Revoke guest token -> new token_v2 now returns 401 on both /mcp and /v1/chat/completions.
    let revoked = revoke_guest_token(&server.paths, &rotated.record.id)
        .expect("revoke rotated guest token");
    assert!(revoked, "revoke_guest_token must return true for active token");

    let (revoked_mcp_status, _, _) = post_mcp_json(
        &client,
        &mcp_url,
        &token_v2,
        None,
        json!({ "jsonrpc": "2.0", "id": 10, "method": "ping" }),
    )
    .await;
    assert_eq!(
        revoked_mcp_status,
        StatusCode::UNAUTHORIZED,
        "revoked token_v2 must return 401 on POST /mcp"
    );

    let revoked_proxy_resp = client
        .post(&proxy_url)
        .header("Authorization", format!("Bearer {token_v2}"))
        .json(&proxy_payload)
        .send()
        .await
        .expect("POST /v1/chat/completions with revoked token_v2");
    assert_eq!(
        revoked_proxy_resp.status(),
        StatusCode::UNAUTHORIZED,
        "revoked token_v2 must return 401 on POST /v1/chat/completions"
    );
}

#[test]
fn e2e_noseknows_notes_interop_exclude_deep_purge_and_corpus_ocr_bridge() {
    let tmp = tempdir().expect("create isolated tempdir for interop & corpus bridge test");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");

    // 1. Create a fake ~/.noseknows/brain/notes/ tree inside tempdir.
    let fake_noseknows = tmp.path().join("fake_noseknows");
    let notes_root = fake_noseknows.join("brain").join("notes");
    let client_a_dir = notes_root.join("client_a");
    let secret_client_dir = notes_root.join("secret_client");
    fs::create_dir_all(&client_a_dir).expect("create client_a notes dir");
    fs::create_dir_all(&secret_client_dir).expect("create secret_client notes dir");

    fs::write(
        notes_root.join("global.md"),
        r#"---
title: Global Engineering Standards
tags: [global, rust]
---
# Global Engineering Standards

Keep local Second Brain indexing deterministic and offline-first across platforms.
"#,
    )
    .expect("write global.md");

    let client_a_quote = "Always use parameterized SQL queries for Client A reports";
    fs::write(
        client_a_dir.join("rule.md"),
        format!(
            r#"---
title: Client A SQL Safety Rule
kind: rule
source: claude-code sess-client-a
said: "{client_a_quote}"
tags: [sql, standing_rule]
---
# Client A SQL Safety Rule

Always use parameterized SQL queries for Client A reports and validate inputs at boundaries.
"#
        ),
    )
    .expect("write client_a/rule.md");

    fs::write(
        secret_client_dir.join("private.md"),
        r#"---
title: Secret Client M&A Roadmap
tags: [confidential]
---
# Secret Client M&A Roadmap

ConfidentialMantaRay acquisition schedule strictly restricted to secret_client.
"#,
    )
    .expect("write secret_client/private.md");

    // 2. Ingest via ingest_noseknows_notes_dir and verify namespaces + said: frontmatter mapping.
    let ingest_report = ingest_noseknows_notes_dir(&paths, &fake_noseknows, true)
        .expect("ingest fake NoseKnows notes tree");
    assert_eq!(ingest_report.files_ingested, 3);
    assert_eq!(ingest_report.documents_total, 3);

    let docs_before = load_documents(&paths).expect("load documents after NoseKnows ingest");
    assert_eq!(docs_before.len(), 3);
    assert!(docs_before.iter().any(|d| d.namespace == "default"));
    let client_a_doc = docs_before
        .iter()
        .find(|d| d.namespace == "client_a")
        .expect("client_a/rule.md must map to namespace client_a");
    assert_eq!(
        client_a_doc.metadata.get("quote").map(String::as_str),
        Some(client_a_quote),
        "said: frontmatter must be preserved as metadata['quote']"
    );
    assert!(docs_before.iter().any(|d| d.namespace == "secret_client"));

    let chunks_before = load_chunks(&paths).expect("load chunks before purge");
    let secret_chunk_ids: HashSet<String> = chunks_before
        .iter()
        .filter(|c| c.namespace == "secret_client")
        .map(|c| c.id.clone())
        .collect();
    let kept_chunk_ids: HashSet<String> = chunks_before
        .iter()
        .filter(|c| c.namespace != "secret_client")
        .map(|c| c.id.clone())
        .collect();
    assert!(!secret_chunk_ids.is_empty());
    assert!(kept_chunk_ids.len() >= 2);

    // 3. Build Hybrid RAG indexes and confirm secret_client is initially indexed.
    let rag_stats = index_brain(&paths).expect("index NoseKnows notes into RAG");
    assert!(rag_stats.chunks_indexed >= 3);

    let bm25_before = Bm25Index::load(&paths)
        .expect("load BM25 before purge")
        .expect("BM25 index must exist");
    let vec_before = VectorIndex::load(&paths)
        .expect("load VectorIndex before purge")
        .expect("VectorIndex must exist");
    for cid in &secret_chunk_ids {
        assert!(
            bm25_before.chunk_ids.contains(cid),
            "expected secret chunk {cid} in BM25 before purge"
        );
        assert!(
            vec_before.vector_for(cid).is_some(),
            "expected secret chunk {cid} in VectorIndex before purge"
        );
    }

    let pre_purge_hits = query_rag(
        &paths,
        &RagQueryRequest {
            query: "ConfidentialMantaRay".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query secret marker before purge");
    assert!(
        !pre_purge_hits.hits.is_empty(),
        "expected ConfidentialMantaRay hit before purge"
    );

    // 4. Deep-purge secret_client/ everywhere and verify complete eviction from docs, chunks, BM25, and Vector.
    let purge_report = purge_excluded_everywhere(&paths, &secret_client_dir)
        .expect("deep purge secret_client folder");
    assert_eq!(purge_report.docs_removed, 1);
    assert_eq!(purge_report.chunks_removed, secret_chunk_ids.len());
    assert_eq!(purge_report.rag_chunks_evicted, secret_chunk_ids.len());
    assert!(is_path_excluded(&paths, &secret_client_dir.join("private.md")));

    let docs_after = load_documents(&paths).expect("load documents after purge");
    assert_eq!(docs_after.len(), 2);
    assert!(
        docs_after
            .iter()
            .all(|d| d.namespace != "secret_client" && !d.content.contains("ConfidentialMantaRay")),
        "secret_client document must be evicted from documents.jsonl"
    );
    assert!(docs_after.iter().any(|d| d.namespace == "default"));
    assert!(docs_after
        .iter()
        .any(|d| d.namespace == "client_a" && d.metadata.get("quote").map(String::as_str) == Some(client_a_quote)));

    let chunks_after = load_chunks(&paths).expect("load chunks after purge");
    assert!(
        chunks_after
            .iter()
            .all(|c| c.namespace != "secret_client" && !secret_chunk_ids.contains(&c.id)),
        "secret_client chunks must be evicted from chunks.jsonl"
    );
    let remaining_chunk_ids: HashSet<String> = chunks_after.iter().map(|c| c.id.clone()).collect();
    for cid in &kept_chunk_ids {
        assert!(
            remaining_chunk_ids.contains(cid),
            "kept chunk {cid} must remain in chunks.jsonl"
        );
    }

    let bm25_after = Bm25Index::load(&paths)
        .expect("load BM25 after purge")
        .expect("BM25 index must still exist");
    let vec_after = VectorIndex::load(&paths)
        .expect("load VectorIndex after purge")
        .expect("VectorIndex must still exist");
    for cid in &secret_chunk_ids {
        assert!(
            !bm25_after.chunk_ids.contains(cid),
            "secret chunk {cid} must be evicted from BM25 index"
        );
        assert!(
            vec_after.vector_for(cid).is_none(),
            "secret chunk {cid} must be evicted from Vector index"
        );
    }
    for cid in &kept_chunk_ids {
        assert!(
            bm25_after.chunk_ids.contains(cid),
            "kept chunk {cid} must remain in BM25 index"
        );
        assert!(
            vec_after.vector_for(cid).is_some(),
            "kept chunk {cid} must remain in Vector index"
        );
    }

    let post_purge_secret = query_rag(
        &paths,
        &RagQueryRequest {
            query: "ConfidentialMantaRay".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query secret marker after purge");
    assert!(
        post_purge_secret
            .hits
            .iter()
            .all(|h| !h.chunk.text.contains("ConfidentialMantaRay")),
        "evicted secret_client content must not appear in RAG queries"
    );

    let post_purge_client_a = query_rag(
        &paths,
        &RagQueryRequest {
            query: "parameterized SQL queries Client A".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            ..RagQueryRequest::default()
        },
    )
    .expect("query intact client_a note after purge");
    assert!(
        post_purge_client_a
            .hits
            .iter()
            .any(|h| h.chunk.namespace == "client_a"),
        "client_a note must remain retrievable after purging secret_client"
    );

    // 5. Test corpus::license_gate::evaluate_license_gate (Apache-2.0 pass vs GPT-4 distillation quarantine).
    let apache_pass = evaluate_license_gate(&LicenseCheckRequest {
        dataset_name: "panyaforge/thai-open-docs".to_string(),
        license: "Apache-2.0".to_string(),
        notes: Some("Human-authored bilingual Thai and English engineering corpus.".to_string()),
        allow_share_alike: false,
        allow_non_commercial: false,
        target_use: "finetune_weights".to_string(),
    });
    assert_eq!(apache_pass.tier, LicenseTier::FreeCommercial);
    assert!(apache_pass.allowed_for_training);
    assert!(apache_pass.allowed_for_rag);
    assert!(!apache_pass.distillation_taint_risk);
    assert!(!apache_pass.reason_en.is_empty());
    assert!(!apache_pass.reason_th.is_empty());

    let gpt4_quarantined = evaluate_license_gate(&LicenseCheckRequest {
        dataset_name: "external/gpt4-distilled-instruct".to_string(),
        license: "Apache-2.0".to_string(),
        notes: Some("Synthetic completions distilled from GPT-4 via OpenAI API.".to_string()),
        allow_share_alike: true,
        allow_non_commercial: true,
        target_use: "finetune_weights".to_string(),
    });
    assert_eq!(gpt4_quarantined.tier, LicenseTier::Quarantined);
    assert!(!gpt4_quarantined.allowed_for_training);
    assert!(!gpt4_quarantined.allowed_for_rag);
    assert!(gpt4_quarantined.distillation_taint_risk);
    assert!(!gpt4_quarantined.reason_en.is_empty());
    assert!(!gpt4_quarantined.reason_th.is_empty());

    // 6. Test corpus::ocr_forge::import_staged_thai_ocr_into_store with strict test holdout preservation.
    let ocr_staging = tmp.path().join("ocr_staging");
    let synth_dir = ocr_staging.join("ocr_images").join("synthetic_thai_cc0");
    let eval_dir = ocr_staging.join("ocr_images").join("eval_sharealike");
    fs::create_dir_all(&synth_dir).expect("create synthetic_thai_cc0 staging dir");
    fs::create_dir_all(&eval_dir).expect("create eval_sharealike staging dir");

    let train_jsonl = [
        json!({
            "image": "images/thai_train_01.png",
            "text": "ใบเสร็จรับเงิน บริษัท ปัญญาฟอร์จ จำกัด",
            "split": "train",
            "source": "synthetic_thai_cc0"
        }),
        json!({
            "image": "images/thai_val_01.png",
            "text": "รายงานสรุปยอดขายประจำเดือนธันวาคม",
            "split": "val",
            "source": "synthetic_thai_cc0"
        }),
        // Same image as holdout test row, attempting to enter train -> must stay strictly "test".
        json!({
            "image": "images/thai_holdout_01.png",
            "text": "ข้อสอบวัดผลความแม่นยำ OCR ภาษาไทย ชุดที่ 1",
            "split": "train",
            "source": "synthetic_thai_cc0"
        }),
        // Path traversal attempt -> must be rejected and skipped.
        json!({
            "image": "../../etc/passwd.png",
            "text": "unsafe path traversal row",
            "split": "train",
            "source": "synthetic_thai_cc0"
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).expect("serialize staged train row"))
    .collect::<Vec<_>>()
    .join("\n");
    fs::write(synth_dir.join("train.jsonl"), format!("{train_jsonl}\n"))
        .expect("write staged train.jsonl");

    let holdout_jsonl = [
        json!({
            "image": "images/thai_holdout_01.png",
            "text": "ข้อสอบวัดผลความแม่นยำ OCR ภาษาไทย ชุดที่ 1",
            "split": "test",
            "source": "eval_sharealike"
        }),
        json!({
            "image": "images/thai_holdout_02.png",
            "text": "เอกสารทดสอบการอ่านอักขระไทยแบบ holdout",
            "source": "eval_sharealike"
        }),
    ]
    .iter()
    .map(|v| serde_json::to_string(v).expect("serialize staged holdout row"))
    .collect::<Vec<_>>()
    .join("\n");
    fs::write(eval_dir.join("holdout.jsonl"), format!("{holdout_jsonl}\n"))
        .expect("write staged holdout.jsonl");

    let ocr_report = import_staged_thai_ocr_into_store(&ocr_staging, &paths, 1_000)
        .expect("import staged Thai OCR records into store");
    assert_eq!(ocr_report.imported_rows, 4);
    assert_eq!(ocr_report.train_rows, 1);
    assert_eq!(ocr_report.val_rows, 1);
    assert_eq!(ocr_report.test_rows, 2);
    assert_eq!(ocr_report.skipped_rows, 2);
    assert!(Path::new(&ocr_report.output_file).is_file());

    let loaded_ocr = load_all_ocr(&paths);
    assert_eq!(loaded_ocr.len(), 4);
    for holdout_img in ["images/thai_holdout_01.png", "images/thai_holdout_02.png"] {
        let matching: Vec<_> = loaded_ocr
            .iter()
            .filter(|rec| rec.image == holdout_img)
            .collect();
        assert_eq!(
            matching.len(),
            1,
            "holdout image {holdout_img} must appear exactly once"
        );
        assert_eq!(
            matching[0].split, "test",
            "holdout image {holdout_img} must never be downgraded out of test split"
        );
    }
    assert!(
        loaded_ocr.iter().all(|rec| !rec.image.contains("..")),
        "path traversal image rows must never be imported"
    );
}

fn collect_store_tree(base: &Path, dir: &Path, out: &mut BTreeMap<PathBuf, Option<Vec<u8>>>) {
    let entries = fs::read_dir(dir).expect("read store directory for zero-write snapshot");
    for entry in entries {
        let entry = entry.expect("read store directory entry");
        let path = entry.path();
        let rel = path
            .strip_prefix(base)
            .expect("strip store root prefix")
            .to_path_buf();
        if path.is_dir() {
            out.insert(rel, None);
            collect_store_tree(base, &path, out);
        } else {
            let bytes = fs::read(&path).expect("read store file bytes for snapshot");
            out.insert(rel, Some(bytes));
        }
    }
}

fn snapshot_store_tree(root: &Path) -> BTreeMap<PathBuf, Option<Vec<u8>>> {
    let mut tree = BTreeMap::new();
    if root.exists() {
        collect_store_tree(root, root, &mut tree);
    }
    tree
}

fn contains_any_marker(text: &str, lowercase_markers: &[&str]) -> bool {
    let lower = text.to_ascii_lowercase();
    lowercase_markers
        .iter()
        .any(|&marker| lower.contains(marker))
}

#[test]
fn e2e_phase49_v5_hippo_and_plasticity_governance_zero_write_interop() {
    const ALPHA_MARKERS: &[&str] = &[
        "solarisengine",
        "chronoscache",
        "kestrelrouter",
        "nebulaqueue",
        "tenant_alpha",
    ];
    const BETA_MARKERS: &[&str] = &[
        "secretbetasentinel",
        "obsidianvault",
        "phantomledger",
        "vortexbridge",
        "tenant_beta",
    ];

    let tmp = tempdir().expect("create isolated tempdir for Phase 49 governance test");
    let paths = StorePaths::from_root(tmp.path().join("store"));
    paths.ensure_dirs().expect("ensure store directories");

    // 1. Seed two strictly separate tenant workspaces (zero raw credentials).
    let alpha_notes = tmp.path().join("notes_alpha");
    let beta_notes = tmp.path().join("notes_beta");
    fs::create_dir_all(&alpha_notes).expect("create tenant_alpha notes dir");
    fs::create_dir_all(&beta_notes).expect("create tenant_beta notes dir");

    fs::write(
        alpha_notes.join("arch.md"),
        r#"# SolarisEngine Caching Architecture

SolarisEngine uses ChronosCache for low-latency reads and streams telemetry to KestrelRouter.
"#,
    )
    .expect("write tenant_alpha arch.md");

    fs::write(
        alpha_notes.join("ops.md"),
        r#"# ChronosCache Operations Runbook

ChronosCache writes overflow batches to NebulaQueue and publishes health checks to KestrelRouter.
"#,
    )
    .expect("write tenant_alpha ops.md");

    fs::write(
        beta_notes.join("vault.md"),
        r#"# ObsidianVault Audit Protocol

ObsidianVault isolates SecretBetaSentinel records and mirrors checksums into PhantomLedger.
"#,
    )
    .expect("write tenant_beta vault.md");

    fs::write(
        beta_notes.join("ops.md"),
        r#"# SecretBetaSentinel Escalation Runbook

ObsidianVault forwards SecretBetaSentinel alerts across VortexBridge for tenant_beta reviewers.
"#,
    )
    .expect("write tenant_beta ops.md");

    remember(
        &paths,
        RememberRequest {
            content: "Always warm ChronosCache before restarting SolarisEngine in tenant_alpha."
                .to_string(),
            title: Some("Tenant Alpha Cache Warmup Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("tenant_alpha".to_string()),
            tags: vec!["standing_rule".to_string(), "caching".to_string()],
            source_agent: Some("phase49-seed".to_string()),
            source_ref: None,
            importance: Some(0.95),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("remember tenant_alpha standing rule");

    remember(
        &paths,
        RememberRequest {
            content: "Never expose SecretBetaSentinel or ObsidianVault data outside tenant_beta."
                .to_string(),
            title: Some("Tenant Beta Vault Boundary Rule".to_string()),
            kind: Some(MemoryKind::Decision),
            namespace: Some("tenant_beta".to_string()),
            tags: vec!["standing_rule".to_string(), "vault".to_string()],
            source_agent: Some("phase49-seed".to_string()),
            source_ref: None,
            importance: Some(0.95),
            pinned: true,
            ttl_days: None,
            supersedes: None,
            metadata: BTreeMap::new(),
            ..Default::default()
        },
    )
    .expect("remember tenant_beta standing rule");

    ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "tenant_alpha".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            paths: vec![alpha_notes.to_string_lossy().into_owned()],
            ..BrainIngestConfig::default()
        },
    )
    .expect("ingest tenant_alpha corpus and memories");

    ingest_brain(
        &paths,
        &BrainIngestConfig {
            namespace: "tenant_beta".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![beta_notes.to_string_lossy().into_owned()],
            ..BrainIngestConfig::default()
        },
    )
    .expect("ingest tenant_beta corpus");

    let alpha_scopes = ["tenant_alpha".to_string()];
    let beta_scopes = ["tenant_beta".to_string()];
    let empty_scopes: &[String] = &[];
    let wildcard_scopes = ["*".to_string()];

    // 2. Cold-cache scoped guest reads across all four APIs must perform ZERO disk writes
    //    and strictly isolate tenant_alpha from tenant_beta.
    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "hippo_dual_graph.json must not exist before unscoped build"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "synaptic_weights.json must not exist before plasticity training"
    );
    let cold_snapshot = snapshot_store_tree(&paths.root);

    let cold_alpha_graph = load_or_build_hippo_dual_graph_scoped(&paths, Some(alpha_scopes.as_slice()))
        .expect("cold scoped hippo dual graph read for tenant_alpha");
    assert!(
        !cold_alpha_graph.passages.is_empty(),
        "tenant_alpha scoped dual graph must contain tenant_alpha passages"
    );
    assert!(cold_alpha_graph
        .passages
        .iter()
        .all(|p| p.namespace == "tenant_alpha" && !contains_any_marker(&p.preview, BETA_MARKERS)));
    assert!(cold_alpha_graph
        .triples
        .iter()
        .all(|t| t.namespace == "tenant_alpha"));
    assert!(cold_alpha_graph.phrases.iter().all(|ph| {
        ph.namespaces.iter().all(|ns| ns == "tenant_alpha")
            && !contains_any_marker(&ph.surface, BETA_MARKERS)
    }));
    assert!(
        cold_alpha_graph
            .stats
            .namespaces
            .iter()
            .all(|ns| ns == "tenant_alpha"),
        "cold scoped stats must expose only tenant_alpha"
    );

    let cold_links = predict_links_scoped(
        &paths,
        &LinkPredictionQueryRequest {
            target: Some("SolarisEngine".to_string()),
            namespace: None,
            top_k: 10,
            min_score: None,
        },
        Some(alpha_scopes.as_slice()),
    )
    .expect("cold scoped link prediction for tenant_alpha");
    assert!(cold_links.predicted_links.iter().all(|edge| {
        edge.namespaces.iter().all(|ns| ns == "tenant_alpha")
            && !contains_any_marker(&edge.surface_a, BETA_MARKERS)
            && !contains_any_marker(&edge.surface_b, BETA_MARKERS)
            && edge
                .shared_witnesses
                .iter()
                .all(|w| !contains_any_marker(w, BETA_MARKERS))
    }));
    assert!(!contains_any_marker(&cold_links.trace_en, BETA_MARKERS));
    assert!(!contains_any_marker(&cold_links.trace_th, BETA_MARKERS));

    let cold_plasticity = get_plasticity_stats_scoped(&paths, Some(alpha_scopes.as_slice()))
        .expect("cold scoped plasticity stats read for tenant_alpha");
    assert_eq!(cold_plasticity.total_tracked_edges, 0);

    let cold_prospective = predict_next_context_scoped(
        &paths,
        &ProspectiveContextRequest {
            query: "SolarisEngine ChronosCache".to_string(),
            active_file: Some("src/solaris_engine.rs".to_string()),
            namespace: None,
            top_k: 6,
            include_code_impact: true,
            include_workflows: true,
            as_of: None,
        },
        Some(alpha_scopes.as_slice()),
    )
    .expect("cold scoped prospective context read for tenant_alpha");
    assert!(cold_prospective
        .next_hop_passages
        .iter()
        .all(|h| h.namespace == "tenant_alpha" && !contains_any_marker(&h.preview, BETA_MARKERS)));
    assert!(cold_prospective
        .workflow_and_rule_hints
        .iter()
        .all(|h| h.namespace == "tenant_alpha" && !contains_any_marker(&h.detail, BETA_MARKERS)));
    assert!(
        cold_prospective
            .code_blast_hint
            .as_ref()
            .is_some_and(|blast| blast.omitted_for_scope && blast.direct_dependents.is_empty()),
        "scoped guest prospective prefetch must omit repo-global code blast-radius"
    );
    assert!(!contains_any_marker(
        &cold_prospective.anticipatory_brief_en,
        BETA_MARKERS
    ));
    assert!(!contains_any_marker(
        &cold_prospective.anticipatory_brief_th,
        BETA_MARKERS
    ));

    // Fail-closed checks on forbidden scopes and cross-tenant namespace overrides.
    assert!(
        load_or_build_hippo_dual_graph_scoped(&paths, Some(empty_scopes)).is_err(),
        "empty guest scope slice must fail closed"
    );
    assert!(
        get_plasticity_stats_scoped(&paths, Some(wildcard_scopes.as_slice())).is_err(),
        "wildcard guest scope must fail closed"
    );
    assert!(
        predict_links_scoped(
            &paths,
            &LinkPredictionQueryRequest {
                target: Some("ObsidianVault".to_string()),
                namespace: Some("tenant_beta".to_string()),
                top_k: 5,
                min_score: None,
            },
            Some(alpha_scopes.as_slice()),
        )
        .is_err(),
        "cross-tenant namespace override on predict_links_scoped must fail closed"
    );
    assert!(
        predict_next_context_scoped(
            &paths,
            &ProspectiveContextRequest {
                query: "ObsidianVault".to_string(),
                namespace: Some("tenant_beta".to_string()),
                ..ProspectiveContextRequest::default()
            },
            Some(alpha_scopes.as_slice()),
        )
        .is_err(),
        "cross-tenant namespace override on predict_next_context_scoped must fail closed"
    );

    assert!(
        !hippo_dual_graph_path(&paths).exists(),
        "cold scoped reads must never persist hippo_dual_graph.json"
    );
    assert!(
        !synaptic_weights_path(&paths).exists(),
        "cold scoped reads must never persist synaptic_weights.json"
    );
    assert_eq!(
        snapshot_store_tree(&paths.root),
        cold_snapshot,
        "cold scoped reads across all four APIs must perform zero disk writes"
    );

    // 3. Unscoped (Master) dual-graph build + Hebbian plasticity training persists both tenants.
    let master_graph = load_or_build_hippo_dual_graph_scoped(&paths, None)
        .expect("unscoped master hippo dual graph build");
    assert!(
        hippo_dual_graph_path(&paths).is_file(),
        "unscoped build must persist hippo_dual_graph.json"
    );
    let alpha_passage_id = master_graph
        .passages
        .iter()
        .find(|p| p.namespace == "tenant_alpha")
        .map(|p| p.id.clone())
        .expect("unscoped graph must contain a tenant_alpha passage");
    let beta_passage_id = master_graph
        .passages
        .iter()
        .find(|p| p.namespace == "tenant_beta")
        .map(|p| p.id.clone())
        .expect("unscoped graph must contain a tenant_beta passage");
    assert!(master_graph
        .stats
        .namespaces
        .iter()
        .any(|ns| ns == "tenant_alpha"));
    assert!(master_graph
        .stats
        .namespaces
        .iter()
        .any(|ns| ns == "tenant_beta"));

    let train_summary = train_plasticity_from_store(
        &paths,
        &PlasticityTrainRequest {
            namespace: None,
            decay_only: false,
            signals: vec![
                PlasticitySignal {
                    src_id: "phrase:chronoscache".to_string(),
                    dst_id: alpha_passage_id.clone(),
                    direction: PlasticityDirection::Ltp,
                    strength: 0.85,
                    namespace: "tenant_alpha".to_string(),
                    reason: "verified_alpha_hit".to_string(),
                },
                PlasticitySignal {
                    src_id: "phrase:nebulaqueue".to_string(),
                    dst_id: alpha_passage_id,
                    direction: PlasticityDirection::Ltd,
                    strength: 0.55,
                    namespace: "tenant_alpha".to_string(),
                    reason: "stale_alpha_hit".to_string(),
                },
                PlasticitySignal {
                    src_id: "phrase:secretbetasentinel".to_string(),
                    dst_id: beta_passage_id,
                    direction: PlasticityDirection::Ltp,
                    strength: 0.90,
                    namespace: "tenant_beta".to_string(),
                    reason: "verified_beta_hit".to_string(),
                },
            ],
            config: None,
        },
    )
    .expect("train Hebbian plasticity signals across tenant_alpha and tenant_beta");
    assert!(train_summary.persisted);
    assert_eq!(train_summary.total_tracked_edges, 3);
    assert!(
        synaptic_weights_path(&paths).is_file(),
        "plasticity training must persist synaptic_weights.json"
    );

    let master_plasticity = get_plasticity_stats_scoped(&paths, None)
        .expect("unscoped master plasticity stats read");
    assert_eq!(master_plasticity.total_tracked_edges, 3);
    assert_eq!(master_plasticity.potentiated_edges, 2);
    assert_eq!(master_plasticity.depressed_edges, 1);

    // 4. Warm-cache scoped guest reads across all four APIs enforce strict bidirectional
    //    tenant boundaries with ZERO disk writes.
    let warm_snapshot = snapshot_store_tree(&paths.root);

    let warm_alpha_graph = load_or_build_hippo_dual_graph_scoped(&paths, Some(alpha_scopes.as_slice()))
        .expect("warm scoped dual graph read for tenant_alpha");
    assert!(!warm_alpha_graph.passages.is_empty());
    assert!(warm_alpha_graph
        .passages
        .iter()
        .all(|p| p.namespace == "tenant_alpha" && !contains_any_marker(&p.preview, BETA_MARKERS)));
    assert!(warm_alpha_graph
        .phrases
        .iter()
        .all(|ph| !contains_any_marker(&ph.surface, BETA_MARKERS)));

    let warm_beta_graph = load_or_build_hippo_dual_graph_scoped(&paths, Some(beta_scopes.as_slice()))
        .expect("warm scoped dual graph read for tenant_beta");
    assert!(!warm_beta_graph.passages.is_empty());
    assert!(warm_beta_graph
        .passages
        .iter()
        .all(|p| p.namespace == "tenant_beta" && !contains_any_marker(&p.preview, ALPHA_MARKERS)));
    assert!(warm_beta_graph
        .phrases
        .iter()
        .all(|ph| !contains_any_marker(&ph.surface, ALPHA_MARKERS)));

    let warm_alpha_links = predict_links_scoped(
        &paths,
        &LinkPredictionQueryRequest {
            target: None,
            namespace: None,
            top_k: 15,
            min_score: None,
        },
        Some(alpha_scopes.as_slice()),
    )
    .expect("warm scoped global link prediction for tenant_alpha");
    assert!(warm_alpha_links.predicted_links.iter().all(|edge| {
        edge.namespaces.iter().all(|ns| ns == "tenant_alpha")
            && !contains_any_marker(&edge.surface_a, BETA_MARKERS)
            && !contains_any_marker(&edge.surface_b, BETA_MARKERS)
    }));
    assert!(!contains_any_marker(&warm_alpha_links.trace_en, BETA_MARKERS));

    let foreign_link_probe = predict_links_scoped(
        &paths,
        &LinkPredictionQueryRequest {
            target: Some("SecretBetaSentinel".to_string()),
            namespace: None,
            top_k: 10,
            min_score: None,
        },
        Some(alpha_scopes.as_slice()),
    )
    .expect("foreign target probe in tenant_alpha link prediction must stay empty");
    assert!(
        foreign_link_probe.predicted_links.is_empty(),
        "tenant_alpha guest probing tenant_beta phrase must receive zero predicted links"
    );
    assert!(!contains_any_marker(
        &foreign_link_probe.trace_en,
        &["obsidianvault", "phantomledger", "vortexbridge"]
    ));

    let alpha_plasticity = get_plasticity_stats_scoped(&paths, Some(alpha_scopes.as_slice()))
        .expect("warm scoped plasticity stats for tenant_alpha");
    assert_eq!(alpha_plasticity.total_tracked_edges, 2);
    assert_eq!(alpha_plasticity.potentiated_edges, 1);
    assert_eq!(alpha_plasticity.depressed_edges, 1);
    assert_eq!(alpha_plasticity.total_ltp_events, 1);
    assert_eq!(alpha_plasticity.total_ltd_events, 1);
    assert!(alpha_plasticity
        .top_potentiated
        .iter()
        .chain(alpha_plasticity.top_depressed.iter())
        .all(|edge| {
            edge.namespace == "tenant_alpha" && !contains_any_marker(&edge.edge_key, BETA_MARKERS)
        }));

    let beta_plasticity = get_plasticity_stats_scoped(&paths, Some(beta_scopes.as_slice()))
        .expect("warm scoped plasticity stats for tenant_beta");
    assert_eq!(beta_plasticity.total_tracked_edges, 1);
    assert_eq!(beta_plasticity.potentiated_edges, 1);
    assert_eq!(beta_plasticity.depressed_edges, 0);
    assert_eq!(beta_plasticity.total_ltp_events, 1);
    assert_eq!(beta_plasticity.total_ltd_events, 0);
    assert!(beta_plasticity
        .top_potentiated
        .iter()
        .chain(beta_plasticity.top_depressed.iter())
        .all(|edge| {
            edge.namespace == "tenant_beta" && !contains_any_marker(&edge.edge_key, ALPHA_MARKERS)
        }));

    let warm_alpha_prospective = predict_next_context_scoped(
        &paths,
        &ProspectiveContextRequest {
            query: "SolarisEngine ChronosCache".to_string(),
            active_file: Some("src/solaris_engine.rs".to_string()),
            namespace: None,
            top_k: 6,
            include_code_impact: true,
            include_workflows: true,
            as_of: None,
        },
        Some(alpha_scopes.as_slice()),
    )
    .expect("warm scoped prospective context for tenant_alpha");
    assert!(warm_alpha_prospective
        .next_hop_passages
        .iter()
        .all(|h| h.namespace == "tenant_alpha" && !contains_any_marker(&h.preview, BETA_MARKERS)));
    assert!(warm_alpha_prospective
        .predicted_latent_links
        .iter()
        .all(|l| l.namespaces.iter().all(|ns| ns == "tenant_alpha")));
    assert!(warm_alpha_prospective
        .decision_warnings
        .iter()
        .all(|w| !contains_any_marker(&w.title, BETA_MARKERS)
            && !contains_any_marker(&w.summary, BETA_MARKERS)));
    assert!(warm_alpha_prospective
        .workflow_and_rule_hints
        .iter()
        .all(|h| h.namespace == "tenant_alpha" && !contains_any_marker(&h.detail, BETA_MARKERS)));
    assert!(!contains_any_marker(
        &warm_alpha_prospective.anticipatory_brief_en,
        BETA_MARKERS
    ));
    assert!(!contains_any_marker(
        &warm_alpha_prospective.anticipatory_brief_th,
        BETA_MARKERS
    ));

    let warm_beta_prospective = predict_next_context_scoped(
        &paths,
        &ProspectiveContextRequest {
            query: "ObsidianVault SecretBetaSentinel".to_string(),
            active_file: Some("src/obsidian_vault.rs".to_string()),
            namespace: None,
            top_k: 6,
            include_code_impact: true,
            include_workflows: true,
            as_of: None,
        },
        Some(beta_scopes.as_slice()),
    )
    .expect("warm scoped prospective context for tenant_beta");
    assert!(warm_beta_prospective
        .next_hop_passages
        .iter()
        .all(|h| h.namespace == "tenant_beta" && !contains_any_marker(&h.preview, ALPHA_MARKERS)));
    assert!(warm_beta_prospective
        .predicted_latent_links
        .iter()
        .all(|l| l.namespaces.iter().all(|ns| ns == "tenant_beta")));
    assert!(warm_beta_prospective
        .decision_warnings
        .iter()
        .all(|w| !contains_any_marker(&w.title, ALPHA_MARKERS)
            && !contains_any_marker(&w.summary, ALPHA_MARKERS)));
    assert!(warm_beta_prospective
        .workflow_and_rule_hints
        .iter()
        .all(|h| h.namespace == "tenant_beta" && !contains_any_marker(&h.detail, ALPHA_MARKERS)));
    assert!(
        warm_beta_prospective
            .code_blast_hint
            .as_ref()
            .is_some_and(|blast| blast.omitted_for_scope && blast.direct_dependents.is_empty()),
        "tenant_beta guest must also have repo-global code blast-radius omitted"
    );
    assert!(!contains_any_marker(
        &warm_beta_prospective.anticipatory_brief_en,
        ALPHA_MARKERS
    ));
    assert!(!contains_any_marker(
        &warm_beta_prospective.anticipatory_brief_th,
        ALPHA_MARKERS
    ));

    assert_eq!(
        snapshot_store_tree(&paths.root),
        warm_snapshot,
        "warm scoped guest reads across all four APIs must perform zero disk writes"
    );
}
