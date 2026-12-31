//! Pure Rust SSR UI contract integration tests for PanyaForge.
//!
//! Verifies:
//! - Strict zero-`<script>` invariant across `render_live_app`, `render_dashboard_html`,
//!   and `write_static_dashboard` (100% Pure Rust SSR, zero client-side JavaScript).
//! - Inline `<svg>` visualization rendering and self-contained CSS without CDN links.
//! - Bilingual EN/TH support and zero fake gamification terms.
//! - Complete XSS, `</style>` breakout, `<!--` comment injection, and `javascript:` URI
//!   neutralization on populated Thai stores (sessions, memories, blackboard, feedback).
//! - Backend Axum `/api/...` route surface, 15 `FinetuneParadigm` variants, and
//!   9 `DeployEngine` variants remain intact.

use panyaforge::brain::types::{MemoryKind, RememberRequest};
use panyaforge::brain::{post_blackboard, remember, BlackboardKind, BlackboardPostRequest};
use panyaforge::bridge::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};
use panyaforge::collect::save_session;
use panyaforge::config::StorePaths;
use panyaforge::types::{DeployEngine, FinetuneParadigm, MessageRecord};
use panyaforge::ui::{html_escape, render_dashboard_html, render_live_app, write_static_dashboard};
use regex::Regex;
use std::collections::BTreeSet;
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

fn collect_files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    if !dir.is_dir() {
        return Vec::new();
    }
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("failed to read directory {}: {err}", dir.display()))
        .map(|entry| entry.expect("read directory entry").path())
        .filter(|path| path.is_file() && path.extension().and_then(|e| e.to_str()) == Some(ext))
        .collect();
    files.sort();
    files
}

fn contains_thai_char(s: &str) -> bool {
    s.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
}

#[test]
fn test_pure_rust_ssr_zero_script_svg_bilingual_and_no_gamification() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let live_html = render_live_app(&paths);
    let live_direct = render_dashboard_html(&paths, true).expect("render live dashboard HTML");
    let static_direct =
        render_dashboard_html(&paths, false).expect("render static dashboard HTML");
    let static_path = write_static_dashboard(&paths).expect("write static dashboard");
    assert_eq!(static_path, paths.index_html);
    assert!(
        static_path.is_file(),
        "expected static dashboard file at {}",
        static_path.display()
    );
    let static_disk_html = fs::read_to_string(&static_path).expect("read static dashboard HTML");

    let placeholder_re = Regex::new(r"__[A-Z][A-Z0-9_]{2,}__").expect("compile placeholder regex");
    let store_str = paths.root.display().to_string();

    for (label, html) in [
        ("render_live_app", &live_html),
        ("render_dashboard_html(live=true)", &live_direct),
        ("render_dashboard_html(live=false)", &static_direct),
        ("write_static_dashboard", &static_disk_html),
    ] {
        let lower = html.to_ascii_lowercase();

        // 1. Valid HTML document with Pure Rust zero-JS invariant.
        assert!(
            lower.contains("<!doctype html>"),
            "{label}: missing <!doctype html> declaration"
        );
        assert!(
            lower.contains("<html") && lower.contains("</html>"),
            "{label}: missing <html>...</html> root tags"
        );
        assert_eq!(
            lower.matches("<script").count(),
            0,
            "{label}: Pure Rust SSR must contain ZERO <script tags"
        );
        assert_eq!(
            lower.matches("</script").count(),
            0,
            "{label}: Pure Rust SSR must contain ZERO </script tags"
        );

        // 2. Inline SVG visualization & self-contained styling (no external CDN assets).
        assert!(
            lower.contains("<svg") && lower.contains("</svg>"),
            "{label}: Pure Rust SSR must render inline <svg>...</svg> visuals"
        );
        assert!(
            lower.contains("<style") && lower.contains("</style>"),
            "{label}: Pure Rust SSR must include inline <style>...</style> CSS"
        );
        for forbidden_cdn in [
            "cdn.jsdelivr.net",
            "unpkg.com",
            "cdnjs.cloudflare.com",
            "fonts.googleapis.com",
        ] {
            assert!(
                !lower.contains(forbidden_cdn),
                "{label}: local-first Pure Rust SSR must not reference external CDN '{forbidden_cdn}'"
            );
        }

        // 3. Bilingual EN/TH branding & content support.
        assert!(
            html.contains("PanyaForge"),
            "{label}: missing English brand name PanyaForge"
        );
        assert!(
            html.contains("ปัญญาฟอร์จ") || contains_thai_char(html),
            "{label}: missing Thai bilingual branding/text in Pure Rust SSR HTML"
        );

        // 4. Zero unreplaced __TOKEN__ template placeholders.
        let unexpected_tokens: BTreeSet<String> = placeholder_re
            .find_iter(html)
            .map(|m| m.as_str())
            .filter(|tok| !store_str.contains(tok))
            .map(str::to_owned)
            .collect();
        assert!(
            unexpected_tokens.is_empty(),
            "{label}: unexpected unreplaced __TOKEN__ placeholders: {unexpected_tokens:?}"
        );

        // 5. Zero fake gamification terms.
        for forbidden in [
            "xp_bar",
            "xpbar",
            "daily_streak",
            "daily streak",
            "level-up",
            "levelup",
            "streak_bonus",
        ] {
            assert!(
                !lower.contains(forbidden),
                "{label}: rendered HTML must not contain fake gamification term '{forbidden}'"
            );
        }
    }
}

#[test]
fn test_rendered_ui_neutralizes_xss_on_populated_thai_store() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let script_breakout = "</script><img src=x onerror=alert(1)>";
    let style_breakout = "</style><img src=x onerror=alert(2)>";
    let attr_xss_payload = "\" onmouseover=\"alert(1)";
    let html_comment = "<!--xss-comment-->";
    let js_uri = "javascript:alert(1)";
    let line_seps = "line\u{2028}sep\u{2029}end";
    let thai_bidi = "สวัสดี ปัญญาฟอร์จ \u{202E}ทดสอบความปลอดภัย";
    let combined_hostile = format!(
        "{script_breakout} {style_breakout} {attr_xss_payload} {html_comment} {js_uri} {line_seps} {thai_bidi}"
    );

    // 1. Seed hostile payloads across sessions (Thai + XSS).
    let kept_1 = save_session(
        &paths,
        "claude-code",
        "thai-xss-1",
        vec![
            MessageRecord {
                source: "claude-code".to_string(),
                session: "thai-xss-1".to_string(),
                role: "user".to_string(),
                text: format!("{script_breakout} {style_breakout} สวัสดี ปัญญาฟอร์จ ช่วยสรุปข้อมูลภาษาไทย"),
                ts: Some("2026-12-26T00:00:00Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "thai-xss-1".to_string(),
                role: "assistant".to_string(),
                text: format!("{js_uri} {line_seps} รับทราบครับ ปัญญาฟอร์จพร้อมช่วยเตรียมชุดข้อมูลภาษาไทย"),
                ts: Some("2026-12-26T00:00:01Z".to_string()),
                model: Some("claude-sonnet".to_string()),
                cwd: None,
                tool_calls: Vec::new(),
            },
        ],
    )
    .expect("save first Thai XSS session");
    assert_eq!(kept_1, 2);

    let kept_2 = save_session(
        &paths,
        "codex",
        "thai-xss-2",
        vec![
            MessageRecord {
                source: "codex".to_string(),
                session: "thai-xss-2".to_string(),
                role: "user".to_string(),
                text: format!("{attr_xss_payload} {html_comment} ทดสอบการป้องกัน XSS ในหน้าแดชบอร์ด"),
                ts: Some("2026-12-26T00:01:00Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "codex".to_string(),
                session: "thai-xss-2".to_string(),
                role: "assistant".to_string(),
                text: "ดำเนินการตรวจสอบความปลอดภัยเรียบร้อยแล้ว".to_string(),
                ts: Some("2026-12-26T00:01:01Z".to_string()),
                model: Some("gpt-5".to_string()),
                cwd: None,
                tool_calls: Vec::new(),
            },
        ],
    )
    .expect("save second Thai XSS session");
    assert_eq!(kept_2, 2);

    // 2. Seed hostile payloads into Second Brain memories, blackboard, and feedback.
    let memory = remember(
        &paths,
        RememberRequest {
            content: combined_hostile.clone(),
            title: Some(format!("Memory {script_breakout} {style_breakout}")),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("sec-ssr".to_string()),
            tags: vec!["pure-rust".to_string(), "xss-guard".to_string()],
            source_agent: Some("claude-code".to_string()),
            source_ref: Some(js_uri.to_string()),
            importance: Some(0.9),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("seed hostile memory");
    assert!(!memory.id.is_empty());

    let bb_entry = post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("sec-ssr".to_string()),
            agent: Some("codex".to_string()),
            kind: Some(BlackboardKind::Warning),
            title: format!("Blackboard {script_breakout} {html_comment}"),
            content: combined_hostile.clone(),
            tags: vec!["security".to_string()],
            ttl_minutes: Some(60),
        },
    )
    .expect("seed hostile blackboard entry");
    assert!(!bb_entry.id.is_empty());

    let fb_event = log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: format!("{script_breakout} {html_comment} {thai_bidi}"),
            namespace: Some("sec-ssr".to_string()),
            expected_answer: Some(format!("{js_uri} {line_seps}")),
            correct_chunk_ids: vec!["chunk-ok".to_string()],
            wrong_chunk_ids: vec!["chunk-bad".to_string()],
            bad_answer: Some(format!("{style_breakout} {line_seps}")),
            top_score: Some(0.42),
            agent_id: Some("claude-code".to_string()),
            note: Some(format!("{html_comment} {js_uri} {thai_bidi}")),
        },
    )
    .expect("seed hostile retrieval feedback event");
    assert!(!fb_event.id.is_empty());

    // Direct html_escape verification for all 5 HTML special characters.
    let escaped_xss = html_escape(script_breakout);
    assert_eq!(
        escaped_xss,
        "&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;"
    );
    assert_eq!(
        html_escape(attr_xss_payload),
        "&quot; onmouseover=&quot;alert(1)"
    );
    assert_eq!(html_escape("a & b 'c'"), "a &amp; b &#x27;c&#x27;");

    let live_html = render_live_app(&paths);
    let static_path = write_static_dashboard(&paths).expect("write static dashboard");
    let static_html = fs::read_to_string(&static_path).expect("read static dashboard HTML");

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        let lower = html.to_ascii_lowercase();

        // Zero <script> tags and zero unescaped XSS / style breakout payloads.
        assert_eq!(
            lower.matches("<script").count(),
            0,
            "{mode}: Pure Rust SSR HTML must contain ZERO <script tags"
        );
        assert_eq!(
            lower.matches("</script").count(),
            0,
            "{mode}: Pure Rust SSR HTML must contain ZERO </script tags"
        );
        assert!(
            lower.matches("</style").count() <= 1,
            "{mode}: rendered HTML must have at most 1 template </style tag (no style breakout)"
        );
        assert!(
            !html.contains(script_breakout),
            "{mode}: raw </script><img ...> XSS payload leaked into HTML"
        );
        assert!(
            !html.contains(style_breakout),
            "{mode}: raw </style><img ...> XSS payload leaked into HTML"
        );
        assert!(
            !html.contains(attr_xss_payload),
            "{mode}: raw attribute breakout XSS payload leaked into HTML"
        );
        assert!(
            !html.contains(html_comment),
            "{mode}: raw HTML comment injection payload leaked into HTML"
        );
        assert!(
            !lower.contains("<img src=x"),
            "{mode}: unescaped <img tag found in rendered HTML"
        );
        assert!(
            !lower.contains("onerror=alert("),
            "{mode}: unescaped onerror attribute found in rendered HTML"
        );
        assert!(
            !lower.contains("onmouseover=\"alert(1)"),
            "{mode}: unescaped onmouseover attribute found in rendered HTML"
        );
        assert!(
            !lower.contains("href=\"javascript:alert(1)")
                && !lower.contains("href='javascript:alert(1)"),
            "{mode}: executable javascript: URI attribute leaked into rendered HTML"
        );

        // Intact Pure Rust branding & inline SVG.
        assert!(
            html.contains("PanyaForge"),
            "{mode}: missing PanyaForge brand name"
        );
        assert!(
            lower.contains("<svg"),
            "{mode}: missing inline <svg visualization"
        );
        assert!(
            html.contains("ปัญญาฟอร์จ") || contains_thai_char(html),
            "{mode}: missing intact Thai content in rendered SSR output"
        );
    }
}

#[test]
fn test_rust_server_api_surface_paradigms_engines_and_zero_web_js() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));

    // 1. Zero legacy web/*.js bundles exist in Pure Rust architecture.
    let web_dir = manifest_dir.join("web");
    let js_files = collect_files_with_ext(&web_dir, "js");
    assert!(
        js_files.is_empty(),
        "Pure Rust repository must contain ZERO web/*.js files, found: {js_files:?}"
    );

    // 2. All 15 FinetuneParadigm and 9 DeployEngine enum variants remain intact.
    assert_eq!(
        FinetuneParadigm::all().len(),
        15,
        "expected 15 FinetuneParadigm variants"
    );
    assert_eq!(
        DeployEngine::all().len(),
        9,
        "expected 9 DeployEngine variants"
    );

    // 3. Collect all registered /api/... routes from src/server/*.rs.
    let server_dir = manifest_dir.join("src").join("server");
    let route_re = Regex::new(r#"\.route\(\s*"(/api/[^"]+)""#).expect("compile server route regex");
    let server_files = collect_files_with_ext(&server_dir, "rs");
    assert!(
        !server_files.is_empty(),
        "expected Rust server source files in {}",
        server_dir.display()
    );

    let mut server_routes = BTreeSet::new();
    for file_path in &server_files {
        let src = fs::read_to_string(file_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", file_path.display()));
        for cap in route_re.captures_iter(&src) {
            server_routes.insert(cap[1].to_string());
        }
    }

    for required_route in [
        "/api/health",
        "/api/overview",
        "/api/hardware",
        "/api/capabilities",
        "/api/hf/catalog",
        "/api/finetune/paradigms",
        "/api/deploy/engines",
        "/api/deploy/plan",
        "/api/deploy/serve",
        "/api/brain/overview",
        "/api/brain/remember",
        "/api/brain/telemetry",
        "/api/brain/heal",
        "/api/brain/skills",
        "/api/brain/skills/video",
        "/api/brain/beyond-paper/summary",
        "/api/graph/hippo/wave2",
        "/api/rag/prospective",
        "/api/system/version",
        "/api/system/update",
    ] {
        assert!(
            server_routes.contains(required_route),
            "expected core Pure Rust Axum route '{required_route}' to remain registered"
        );
    }
}
