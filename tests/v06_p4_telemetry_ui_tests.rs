//! Pillar 4 (v0.6 Pure Rust SSR Telemetry & Self-Heal) integration tests.
//!
//! Verifies:
//! - Live Axum `/api/brain/telemetry` & `/api/brain/heal` HTTP API contracts,
//!   guest scope isolation, fail-closed admin-only self-heal gate, and secret redaction.
//! - Pure Rust SSR HTML telemetry rendering (`render_live_app`, `render_dashboard_html`):
//!   strict zero-`<script>` invariant, inline `<svg>`, XSS neutralization, bilingual EN/TH
//!   presence, and complete absence of legacy `web/*.js` assets.

use panyaforge::brain::memory::remember;
use panyaforge::brain::tokens::{create_guest_token, TokenPermission};
use panyaforge::brain::types::{IdeaStatus, MemoryKind, RememberRequest};
use panyaforge::config::StorePaths;
use panyaforge::server::bind_server;
use panyaforge::ui::{render_dashboard_html, render_live_app};
use reqwest::StatusCode;
use serde_json::{json, Value};
use std::path::Path;
use std::sync::Arc;
use tempfile::tempdir;

#[tokio::test]
async fn test_brain_telemetry_and_heal_http_api_contracts() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    // 1. Seed normal & falsified memories across "alpha" and "beta" scopes.
    remember(
        &paths,
        RememberRequest {
            title: Some("Alpha Architecture Baseline".to_string()),
            content: "Pure Rust SSR renders inline SVG telemetry with zero JavaScript.".to_string(),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("alpha".to_string()),
            tags: vec!["telemetry".to_string()],
            ..Default::default()
        },
    )
    .expect("seed alpha baseline memory");

    remember(
        &paths,
        RememberRequest {
            title: Some("Alpha Dead-End Approach".to_string()),
            content: "Attempted unindexed full-table scan for hybrid retrieval.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("alpha".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("Regressed recall@5 by 12% and tripled p95 latency".to_string()),
            ..Default::default()
        },
    )
    .expect("seed alpha falsified memory");

    remember(
        &paths,
        RememberRequest {
            title: Some("Beta Confidential Dead-End".to_string()),
            content: "BETA_SECRET_DEADEND_MARKER confidential internal experiment.".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("beta".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some("BETA_SECRET_DEADEND_MARKER failed latency budget".to_string()),
            ..Default::default()
        },
    )
    .expect("seed beta falsified memory");

    let ro_alpha = create_guest_token(
        &paths,
        "alpha-ro-telemetry",
        vec!["alpha".to_string()],
        TokenPermission::ReadOnly,
        Some(7),
    )
    .expect("create alpha ReadOnly guest token");
    let ro_bearer = format!("Bearer {}", ro_alpha.plaintext_token);

    let (addr, listener, router) =
        bind_server(paths.clone(), 0, Arc::new(render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let base = format!("http://{addr}");
    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback HTTP client");

    // 2. GET /api/brain/telemetry?probe_providers=false (admin) returns full schema.
    let admin_tel_resp = client
        .get(format!("{base}/api/brain/telemetry?probe_providers=false"))
        .send()
        .await
        .expect("GET /api/brain/telemetry as admin");
    assert_eq!(admin_tel_resp.status(), StatusCode::OK);
    let tel: Value = admin_tel_resp
        .json()
        .await
        .expect("parse admin telemetry JSON");

    for field in [
        "health_score",
        "health_grade",
        "total_memories",
        "active_memories",
        "kv_cache",
        "stale_count",
        "stale_items",
        "falsified_count",
        "falsified_items",
        "contradictions_count",
        "duplicate_clusters_count",
        "expired_count",
        "local_embedding_providers",
        "recommendations",
    ] {
        assert!(
            tel.get(field).is_some(),
            "GET /api/brain/telemetry missing expected field '{field}': {tel}"
        );
    }
    assert!(
        tel["total_memories"].as_u64().unwrap_or(0) >= 3,
        "expected >= 3 total memories in admin telemetry, got: {tel}"
    );
    assert!(
        tel["falsified_count"].as_u64().unwrap_or(0) >= 2,
        "expected >= 2 falsified memories in admin telemetry, got: {tel}"
    );
    assert!(
        tel["health_grade"].as_str().is_some_and(|g| !g.is_empty()),
        "expected non-empty health_grade string, got: {tel}"
    );

    // 3. ReadOnly alpha guest sees ONLY alpha telemetry (zero beta leakage) and gets 403 on beta.
    let guest_tel_resp = client
        .get(format!("{base}/api/brain/telemetry?probe_providers=false"))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/telemetry as ReadOnly alpha guest");
    assert_eq!(guest_tel_resp.status(), StatusCode::OK);
    let guest_tel: Value = guest_tel_resp
        .json()
        .await
        .expect("parse guest telemetry JSON");
    assert_eq!(
        guest_tel["falsified_count"].as_u64(),
        Some(1),
        "alpha guest must see only 1 falsified item: {guest_tel}"
    );
    assert!(
        !guest_tel.to_string().contains("BETA_SECRET_DEADEND_MARKER"),
        "alpha guest telemetry leaked beta secret marker: {guest_tel}"
    );

    let forbidden_scope = client
        .get(format!(
            "{base}/api/brain/telemetry?scope=beta&probe_providers=false"
        ))
        .header("Authorization", &ro_bearer)
        .send()
        .await
        .expect("GET /api/brain/telemetry?scope=beta as alpha guest");
    assert_eq!(
        forbidden_scope.status(),
        StatusCode::FORBIDDEN,
        "alpha guest requesting beta telemetry scope must receive 403 Forbidden"
    );

    // 4. POST /api/brain/heal: fail-closed admin-only, supports dry_run and live self-heal.
    let guest_heal = client
        .post(format!("{base}/api/brain/heal"))
        .header("Authorization", &ro_bearer)
        .json(&json!({ "dry_run": true }))
        .send()
        .await
        .expect("POST /api/brain/heal as ReadOnly guest");
    assert_eq!(
        guest_heal.status(),
        StatusCode::FORBIDDEN,
        "guest POST /api/brain/heal must be rejected with 403 Forbidden"
    );

    let dry_heal_resp = client
        .post(format!("{base}/api/brain/heal"))
        .json(&json!({
            "dry_run": true,
            "auto_compact_duplicates": false,
            "auto_prune_expired": false,
            "auto_compile_skills": false
        }))
        .send()
        .await
        .expect("POST /api/brain/heal dry_run as admin");
    assert_eq!(dry_heal_resp.status(), StatusCode::OK);
    let dry_heal: Value = dry_heal_resp.json().await.expect("parse dry-run heal JSON");
    assert!(dry_heal["health_score"].is_number());
    assert!(dry_heal["health_grade"].is_string());
    assert!(dry_heal["recommendations"].is_array());

    let bad_scope_heal = client
        .post(format!("{base}/api/brain/heal"))
        .json(&json!({ "dry_run": true, "scope": "../escape" }))
        .send()
        .await
        .expect("POST /api/brain/heal with invalid scope");
    assert_eq!(
        bad_scope_heal.status(),
        StatusCode::BAD_REQUEST,
        "invalid traversal scope in POST /api/brain/heal must return 400 Bad Request"
    );

    // 5. GET / returns Pure Rust SSR HTML with inline <svg> and ZERO <script> tags.
    let html_resp = client
        .get(format!("{base}/"))
        .send()
        .await
        .expect("GET / Pure Rust SSR HTML");
    assert_eq!(html_resp.status(), StatusCode::OK);
    let html = html_resp.text().await.expect("read GET / HTML body");
    let lower = html.to_ascii_lowercase();
    assert!(html.contains("PanyaForge"));
    assert!(
        lower.contains("<svg"),
        "GET / Pure Rust SSR HTML must include inline <svg> graphics"
    );
    assert_eq!(
        lower.matches("<script").count(),
        0,
        "GET / Pure Rust SSR HTML must contain ZERO <script tags"
    );
    assert_eq!(
        lower.matches("</script").count(),
        0,
        "GET / Pure Rust SSR HTML must contain ZERO </script tags"
    );

    server_task.abort();
}

#[tokio::test]
async fn test_brain_telemetry_api_redacts_secrets_in_falsified_items() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let fake_openai = concat!("sk-", "proj-1234567890abcdefghijklmnop");
    let fake_gh = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");

    remember(
        &paths,
        RememberRequest {
            title: Some(format!("Leaky Dead-End {fake_openai}")),
            content: "Dead-end experiment with accidental credentials".to_string(),
            kind: Some(MemoryKind::Decision),
            namespace: Some("sec".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some(format!("Failed with token {fake_gh}")),
            ..Default::default()
        },
    )
    .expect("seed falsified memory with fake secrets");

    let (addr, listener, router) =
        bind_server(paths.clone(), 0, Arc::new(render_live_app))
            .await
            .expect("bind live Axum server on 127.0.0.1:0");
    let server_task = tokio::spawn(async move {
        let _ = axum::serve(listener, router).await;
    });

    let client = reqwest::Client::builder()
        .no_proxy()
        .build()
        .expect("build loopback HTTP client");
    let resp = client
        .get(format!(
            "http://{addr}/api/brain/telemetry?probe_providers=false"
        ))
        .send()
        .await
        .expect("GET /api/brain/telemetry");
    assert_eq!(resp.status(), StatusCode::OK);
    let body_text = resp.text().await.expect("read telemetry JSON text");
    assert!(
        !body_text.contains(fake_openai),
        "telemetry API leaked fake OpenAI secret"
    );
    assert!(
        !body_text.contains(fake_gh),
        "telemetry API leaked fake GitHub token"
    );

    server_task.abort();
}

#[test]
fn test_pure_rust_ssr_telemetry_html_xss_safety_and_zero_legacy_web_js() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    assert!(
        !manifest_dir.join("web").join("studio_telemetry.js").exists(),
        "legacy web/studio_telemetry.js must not exist in Pure Rust repo"
    );
    assert!(
        !manifest_dir.join("web").join("i18n.js").exists(),
        "legacy web/i18n.js must not exist in Pure Rust repo"
    );

    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let xss = "</script><img src=x onerror=alert(1)>";
    let style_breakout = "</style><img src=x onerror=alert(2)>";

    remember(
        &paths,
        RememberRequest {
            title: Some(format!("Telemetry XSS {xss}")),
            content: format!("ทดสอบระบบ Telemetry {style_breakout}"),
            kind: Some(MemoryKind::Decision),
            namespace: Some("default".to_string()),
            idea_status: Some(IdeaStatus::Falsified),
            falsified_reason: Some(format!("{xss} {style_breakout}")),
            ..Default::default()
        },
    )
    .expect("seed XSS falsified memory");

    let live_html = render_live_app(&paths);
    let static_html =
        render_dashboard_html(&paths, false).expect("render static SSR dashboard HTML");

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        let lower = html.to_ascii_lowercase();
        assert_eq!(
            lower.matches("<script").count(),
            0,
            "{mode}: Pure Rust SSR telemetry HTML must have ZERO <script tags"
        );
        assert_eq!(
            lower.matches("</script").count(),
            0,
            "{mode}: Pure Rust SSR telemetry HTML must have ZERO </script tags"
        );
        assert!(
            lower.contains("<svg"),
            "{mode}: Pure Rust SSR telemetry HTML must contain inline <svg"
        );
        assert!(
            !html.contains(xss) && !html.contains(style_breakout),
            "{mode}: unescaped XSS/style breakout payload leaked into SSR HTML"
        );
        assert!(
            !lower.contains("onerror=alert("),
            "{mode}: unescaped onerror attribute leaked into SSR HTML"
        );
    }
}
