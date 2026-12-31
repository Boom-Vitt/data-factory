use panyaforge::brain::memory::remember;
use panyaforge::brain::tokens::{create_guest_token, AuthContext, TokenPermission};
use panyaforge::brain::types::{IdeaStatus, MemoryKind, RememberRequest};
use panyaforge::config::StorePaths;
use panyaforge::mcp_brain::{brain_tool_definitions, try_handle_brain_tool_scoped};
use panyaforge::rag::budget::{
    clear_stratified_session_cache, pack_stratified_budget_scoped, StratifiedBudgetRequest,
};
use panyaforge::server::{build_router, AppState};
use reqwest::{Client, Method, StatusCode};
use serde_json::{json, Map, Value};
use std::sync::Arc;
use tempfile::tempdir;
use tokio::net::TcpListener;

async fn spawn_test_server(paths: StorePaths) -> (String, tokio::task::JoinHandle<()>) {
    let app = build_router(
        Arc::new(AppState::new(paths)),
        Arc::new(panyaforge::ui::render_live_app),
    );
    let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let handle = tokio::spawn(async move {
        let _ = axum::serve(listener, app).await;
    });
    (format!("http://{addr}"), handle)
}

async fn send_json(
    client: &Client,
    base_url: &str,
    method: Method,
    path: &str,
    bearer: Option<&str>,
    body: Option<Value>,
) -> (StatusCode, Value) {
    let mut req = client.request(method, format!("{base_url}{path}"));
    if let Some(tok) = bearer {
        req = req.bearer_auth(tok);
    }
    if let Some(payload) = body {
        req = req.json(&payload);
    }
    let resp = req.send().await.unwrap();
    let status = resp.status();
    let parsed = resp.json::<Value>().await.unwrap_or(Value::Null);
    (status, parsed)
}

fn call_mcp_scoped(
    paths: &StorePaths,
    tool: &str,
    args: Value,
    auth: &AuthContext,
) -> Result<Value, String> {
    let map: Map<String, Value> = args.as_object().cloned().unwrap_or_default();
    let res = try_handle_brain_tool_scoped(paths, tool, &map, auth)
        .unwrap_or_else(|| panic!("tool {tool} must be registered"))?;
    Ok(res["structuredContent"].clone())
}

#[tokio::test]
async fn test_v06_http_telemetry_heal_and_guest_isolation() {
    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    clear_stratified_session_cache(&paths, None);

    // Seed public-scope memories: a pinned rule, a Falsified dead-end, and near-duplicates.
    remember(
        &paths,
        RememberRequest {
            title: Some("Standing Rule: Never Bypass Auth".to_string()),
            content: "Always enforce fail-closed guest scope checks on every brain endpoint."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("public".to_string()),
            tags: vec!["standing_rule".to_string()],
            pinned: true,
            ..Default::default()
        },
    )
    .unwrap();

    remember(
        &paths,
        RememberRequest {
            title: Some("Falsified Regex Tokenizer".to_string()),
            content: "Tried naive whitespace regex for Thai tokenization; failed recall."
                .to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("public".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Thai has no spaces so regex split dropped 70% recall".into()),
            ..Default::default()
        },
    )
    .unwrap();

    remember(
        &paths,
        RememberRequest {
            title: Some("Postgres pool config note A".to_string()),
            content: "Configure PostgreSQL connection pool max_connections to 64 for worker fleet."
                .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("public".to_string()),
            importance: Some(0.9),
            ..Default::default()
        },
    )
    .unwrap();

    remember(
        &paths,
        RememberRequest {
            title: Some("Postgres pool config note B".to_string()),
            content:
                "Configure PostgreSQL connection pool max_connections to 64 for worker fleet nodes."
                    .to_string(),
            kind: Some(MemoryKind::Semantic),
            namespace: Some("public".to_string()),
            importance: Some(0.6),
            ..Default::default()
        },
    )
    .unwrap();

    // Seed secret private-scope memory that guests MUST never observe.
    remember(
        &paths,
        RememberRequest {
            title: Some("Private Launch Secret".to_string()),
            content: "Internal acquisition target codename ORION_PRIVATE_99.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("private".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Confidential private board decision".into()),
            ..Default::default()
        },
    )
    .unwrap();

    // Warm a stratified KV-cache session in "public" scope across 2 turns so live telemetry > 0.
    for turn_q in [
        "PostgreSQL connection pool settings",
        "Check standing auth rules and pool settings",
    ] {
        let _ = pack_stratified_budget_scoped(
            &paths,
            StratifiedBudgetRequest {
                query: turn_q.to_string(),
                namespace: Some("public".to_string()),
                session_id: Some("sess-v06-e2e".to_string()),
                ..Default::default()
            },
            Some(&["public".to_string()]),
        )
        .unwrap();
    }

    let guest_created = create_guest_token(
        &paths,
        "v06-guest-ro",
        vec!["public".to_string()],
        TokenPermission::ReadOnly,
        None,
    )
    .unwrap();

    let (base_url, server_handle) = spawn_test_server(paths.clone()).await;
    let client = Client::new();

    // 1. Local/Admin GET /api/brain/telemetry sees live KV-cache session + falsified items + health score.
    let (status, telemetry) = send_json(
        &client,
        &base_url,
        Method::GET,
        "/api/brain/telemetry?probe_providers=false",
        None,
        None,
    )
    .await;
    assert_eq!(status, StatusCode::OK, "telemetry failed: {telemetry}");
    assert!(telemetry["health_score"].as_u64().unwrap_or(0) <= 100);
    assert!(telemetry["health_grade"].as_str().is_some());
    assert_eq!(telemetry["kv_cache"]["active_sessions"].as_u64(), Some(1));
    assert!(
        telemetry["kv_cache"]["avg_hit_ratio"].as_f64().unwrap_or(0.0) > 0.0,
        "warm 2-turn session should report positive KV-cache hit ratio: {telemetry}"
    );
    assert!(telemetry["falsified_count"].as_u64().unwrap_or(0) >= 2);

    // 2. Guest GET /api/brain/telemetry MUST NOT leak private-scope falsified dead-ends.
    let (g_status, g_telemetry) = send_json(
        &client,
        &base_url,
        Method::GET,
        "/api/brain/telemetry?probe_providers=false",
        Some(&guest_created.plaintext_token),
        None,
    )
    .await;
    assert_eq!(
        g_status,
        StatusCode::OK,
        "guest telemetry failed: {g_telemetry}"
    );
    let g_serialized = g_telemetry.to_string();
    assert!(
        !g_serialized.contains("ORION_PRIVATE_99") && !g_serialized.contains("Private Launch"),
        "guest telemetry leaked private scope: {g_serialized}"
    );
    assert_eq!(g_telemetry["falsified_count"].as_u64(), Some(1));

    // 3. Guest POST /api/brain/heal MUST be rejected 403 Forbidden.
    let (gh_status, _) = send_json(
        &client,
        &base_url,
        Method::POST,
        "/api/brain/heal",
        Some(&guest_created.plaintext_token),
        Some(json!({ "dry_run": false })),
    )
    .await;
    assert_eq!(gh_status, StatusCode::FORBIDDEN);

    // 4. Local/Admin POST /api/brain/heal (dry_run=true -> 0 writes, then dry_run=false -> compacts dupes & protects Falsified).
    let (dry_status, dry_report) = send_json(
        &client,
        &base_url,
        Method::POST,
        "/api/brain/heal",
        None,
        Some(json!({ "dry_run": true, "scope": "public" })),
    )
    .await;
    assert_eq!(dry_status, StatusCode::OK);
    assert_eq!(dry_report["dry_run"], json!(true));
    assert_eq!(dry_report["duplicates_compacted"].as_u64(), Some(0));
    assert!(dry_report["duplicate_clusters_found"].as_u64().unwrap_or(0) >= 1);

    let (live_status, live_report) = send_json(
        &client,
        &base_url,
        Method::POST,
        "/api/brain/heal",
        None,
        Some(json!({
            "dry_run": false,
            "scope": "public",
            "auto_compact_duplicates": true,
            "auto_prune_expired": true,
            "auto_compile_skills": true
        })),
    )
    .await;
    assert_eq!(live_status, StatusCode::OK);
    assert_eq!(live_report["dry_run"], json!(false));
    assert!(live_report["duplicates_compacted"].as_u64().unwrap_or(0) >= 1);
    assert_eq!(
        live_report["falsified_dead_ends_count"].as_u64(),
        Some(1),
        "Falsified dead-end must be protected during live self-heal"
    );

    server_handle.abort();
    clear_stratified_session_cache(&paths, None);
}

#[tokio::test]
async fn test_v06_http_cursor_delta_sync_and_tamper_guard() {
    let src_dir = tempdir().unwrap();
    let dst_dir = tempdir().unwrap();
    let src_paths = StorePaths::from_root(src_dir.path().to_path_buf());
    let dst_paths = StorePaths::from_root(dst_dir.path().to_path_buf());

    remember(
        &src_paths,
        RememberRequest {
            title: Some("Delta Sync Fact 1".to_string()),
            content: "Cloud sync uses SHA-256 verified incremental cursors.".to_string(),
            namespace: Some("sync_ns".to_string()),
            ..Default::default()
        },
    )
    .unwrap();

    let (src_url, src_handle) = spawn_test_server(src_paths).await;
    let (dst_url, dst_handle) = spawn_test_server(dst_paths).await;
    let client = Client::new();

    let (exp_status, exp_json) = send_json(
        &client,
        &src_url,
        Method::POST,
        "/api/brain/sync/delta",
        None,
        Some(json!({ "action": "export", "scope": "sync_ns" })),
    )
    .await;
    assert_eq!(exp_status, StatusCode::OK, "delta export failed: {exp_json}");
    let bundle = exp_json["bundle"].clone();
    assert_eq!(bundle["total_exported"].as_u64(), Some(1));
    let cursor = bundle["next_cursor"].as_str().unwrap().to_string();

    // Verify valid bundle.
    let (ver_status, ver_json) = send_json(
        &client,
        &dst_url,
        Method::POST,
        "/api/brain/sync/delta",
        None,
        Some(json!({ "action": "verify", "bundle": bundle.clone() })),
    )
    .await;
    assert_eq!(ver_status, StatusCode::OK);
    assert_eq!(ver_json["valid"], json!(true));

    // Tampered bundle must fail closed on import.
    let mut tampered = bundle.clone();
    tampered["memories"][0]["content"] = json!("TAMPERED MALICIOUS CONTENT");
    let (tamper_status, _) = send_json(
        &client,
        &dst_url,
        Method::POST,
        "/api/brain/sync/delta",
        None,
        Some(json!({ "action": "import", "bundle": tampered, "dry_run": false })),
    )
    .await;
    assert!(
        tamper_status.is_client_error(),
        "tampered bundle must be rejected, got {tamper_status}"
    );

    // Valid import into dst succeeds cleanly.
    let (imp_status, imp_json) = send_json(
        &client,
        &dst_url,
        Method::POST,
        "/api/brain/sync/delta",
        None,
        Some(json!({ "action": "import", "bundle": bundle, "dry_run": false })),
    )
    .await;
    assert_eq!(imp_status, StatusCode::OK, "delta import failed: {imp_json}");
    assert_eq!(imp_json["report"]["imported_memories"].as_u64(), Some(1));

    // Subsequent delta export from `next_cursor` returns 0 unchanged items.
    let (exp2_status, exp2_json) = send_json(
        &client,
        &src_url,
        Method::POST,
        "/api/brain/sync/delta",
        None,
        Some(json!({ "action": "export", "scope": "sync_ns", "since_cursor": cursor })),
    )
    .await;
    assert_eq!(exp2_status, StatusCode::OK);
    assert_eq!(exp2_json["bundle"]["total_exported"].as_u64(), Some(0));

    src_handle.abort();
    dst_handle.abort();
}

#[test]
fn test_v06_mcp_e2e_temporal_crosslingual_heal_and_tool_count_contract() {
    // 1. Exact MCP tool count preserved (50 brain tools -> 62 total with 12 core tools).
    assert_eq!(brain_tool_definitions().len(), 50);

    let dir = tempdir().unwrap();
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    let local = AuthContext::LocalOpen;

    // 2. Remember with valid_from / valid_until, then supersede and time-travel with as_of.
    let m1 = call_mcp_scoped(
        &paths,
        "panyaforge_brain_remember",
        json!({
            "title": "Primary Database Engine Q1",
            "content": "PostgreSQL database query latency target is 200ms in Q1 2026.",
            "namespace": "eng",
            "valid_from": "2026-01-01T00:00:00Z",
            "valid_until": "2026-06-01T00:00:00Z"
        }),
        &local,
    )
    .unwrap();
    let m1_id = m1["memory"]["id"].as_str().unwrap().to_string();

    let m2 = call_mcp_scoped(
        &paths,
        "panyaforge_brain_remember",
        json!({
            "title": "Primary Database Engine Q3",
            "content": "Migrated database engine to DuckDB with 45ms query latency in Q3 2026.",
            "namespace": "eng",
            "supersedes": m1_id,
            "valid_from": "2026-06-01T00:00:00Z"
        }),
        &local,
    )
    .unwrap();
    let m2_id = m2["memory"]["id"].as_str().unwrap().to_string();

    // Time-travel to March 2026 using a THAI cross-lingual query ("ความหน่วงฐานข้อมูล")!
    let past = call_mcp_scoped(
        &paths,
        "panyaforge_brain_recall",
        json!({
            "query": "ความหน่วงฐานข้อมูล",
            "namespace": "eng",
            "as_of": "2026-03-15T00:00:00Z"
        }),
        &local,
    )
    .unwrap();
    let past_ids: Vec<&str> = past["hits"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|h| h["item"]["id"].as_str())
        .collect();
    assert!(
        past_ids.contains(&m1_id.as_str()),
        "expected m1 at 2026-03-15: {past}"
    );
    assert!(
        !past_ids.contains(&m2_id.as_str()),
        "m2 not valid yet at 2026-03-15: {past}"
    );

    // Time-travel to August 2026 returns m2 and NOT m1.
    let present = call_mcp_scoped(
        &paths,
        "panyaforge_brain_recall",
        json!({
            "query": "ความหน่วงฐานข้อมูล",
            "namespace": "eng",
            "as_of": "2026-08-15T00:00:00Z"
        }),
        &local,
    )
    .unwrap();
    let present_ids: Vec<&str> = present["hits"]
        .as_array()
        .unwrap()
        .iter()
        .filter_map(|h| h["item"]["id"].as_str())
        .collect();
    assert!(
        present_ids.contains(&m2_id.as_str()),
        "expected m2 at 2026-08-15: {present}"
    );
    assert!(
        !present_ids.contains(&m1_id.as_str()),
        "m1 expired before 2026-08-15: {present}"
    );

    // 3. MCP action='heal' dry_run succeeds for scoped guest, live heal rejected for guest.
    let guest_ro = AuthContext::Guest {
        token_id: "g1".to_string(),
        label: "guest-eng".to_string(),
        scopes: vec!["eng".to_string()],
        permission: TokenPermission::ReadOnly,
    };
    let dry_heal = call_mcp_scoped(
        &paths,
        "panyaforge_brain_consolidate",
        json!({ "action": "heal", "scope": "eng", "dry_run": true }),
        &guest_ro,
    )
    .unwrap();
    assert_eq!(dry_heal["action"], json!("heal"));
    assert_eq!(dry_heal["dry_run"], json!(true));
    assert_eq!(dry_heal["health_score"].as_u64(), Some(100));

    let live_guest_err = call_mcp_scoped(
        &paths,
        "panyaforge_brain_consolidate",
        json!({ "action": "heal", "scope": "eng", "dry_run": false }),
        &guest_ro,
    )
    .unwrap_err();
    assert!(live_guest_err.to_ascii_lowercase().contains("forbidden"));

    // 4. MCP cursor delta_export -> delta_verify -> delta_import.
    let exp = call_mcp_scoped(
        &paths,
        "panyaforge_sync_bundle",
        json!({ "action": "delta_export", "namespace": "eng" }),
        &local,
    )
    .unwrap();
    let delta_bundle = exp["bundle"].clone();
    assert_eq!(delta_bundle["total_exported"].as_u64(), Some(1));

    let ver = call_mcp_scoped(
        &paths,
        "panyaforge_sync_bundle",
        json!({ "action": "delta_verify", "bundle": delta_bundle.clone() }),
        &local,
    )
    .unwrap();
    assert_eq!(ver["valid"], json!(true));

    // ReadOnly guest rejected on delta_import.
    let ro_imp_err = call_mcp_scoped(
        &paths,
        "panyaforge_sync_bundle",
        json!({ "action": "delta_import", "bundle": delta_bundle }),
        &guest_ro,
    )
    .unwrap_err();
    assert!(ro_imp_err.to_ascii_lowercase().contains("forbidden"));

    // 5. Rendered Web Studio HTML uses Pure Rust SSR with zero <script> tags and inline SVG.
    let html = panyaforge::ui::render_live_app(&paths);
    assert!(html.contains("brain-telemetry-panel"));
    assert!(html.contains("<svg"));
    assert_eq!(html.to_ascii_lowercase().matches("<script").count(), 0);
}
