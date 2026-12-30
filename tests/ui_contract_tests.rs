//! UI contract integration tests for PanyaForge.
//!
//! Verifies rendered HTML studio controls, frontend-to-backend API route parity,
//! and XSS neutralization on populated Thai stores using isolated temp directories.

use panyaforge::brain::types::{MemoryKind, RememberRequest};
use panyaforge::brain::{post_blackboard, remember, BlackboardKind, BlackboardPostRequest};
use panyaforge::bridge::{log_retrieval_feedback, FeedbackKind, LogFeedbackRequest};
use panyaforge::collect::save_session;
use panyaforge::config::StorePaths;
use panyaforge::types::{DeployEngine, FinetuneParadigm, MessageRecord};
use panyaforge::ui::{html_escape, js_string_escape, render_live_app, write_static_dashboard};
use regex::Regex;
use std::collections::{BTreeMap, BTreeSet};
use std::fs;
use std::path::{Path, PathBuf};
use tempfile::tempdir;

fn extract_select_block<'a>(html: &'a str, select_id: &str) -> &'a str {
    let marker = format!("<select id=\"{select_id}\">");
    let start = html
        .find(&marker)
        .unwrap_or_else(|| panic!("missing select element {marker}"));
    let rest = &html[start..];
    let end = rest
        .find("</select>")
        .unwrap_or_else(|| panic!("unclosed select element {marker}"));
    &rest[..end]
}

fn collect_files_with_ext(dir: &Path, ext: &str) -> Vec<PathBuf> {
    let mut files: Vec<PathBuf> = fs::read_dir(dir)
        .unwrap_or_else(|err| panic!("failed to read directory {}: {err}", dir.display()))
        .map(|entry| entry.expect("read directory entry").path())
        .filter(|path| path.is_file() && path.extension().and_then(|e| e.to_str()) == Some(ext))
        .collect();
    files.sort();
    files
}

#[test]
fn test_rendered_ui_contains_all_tabs_hf_controls_paradigms_and_deploy_engines() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let html = render_live_app(&paths);
    assert!(
        html.contains("window.__PF_LIVE_MODE__ = true;"),
        "render_live_app must render with live mode enabled"
    );

    // 1. All 7 studio tab panels and tab triggers
    for tab_id in [
        "tab-factory",
        "tab-hf",
        "tab-preprocess",
        "tab-finetune",
        "tab-postprocess",
        "tab-deploy",
        "tab-explore",
    ] {
        let panel_attr = format!("id=\"{tab_id}\"");
        let trigger_attr = format!("data-tab=\"{tab_id}\"");
        assert!(
            html.contains(&panel_attr),
            "missing tab panel attribute {panel_attr}"
        );
        assert!(
            html.contains(&trigger_attr),
            "missing tab trigger attribute {trigger_attr}"
        );
    }

    // 2. Tab count badges
    for badge_id in ["badge-hf-active", "badge-ft-jobs", "badge-deploy-serves"] {
        let badge_attr = format!("id=\"{badge_id}\"");
        assert!(
            html.contains(&badge_attr),
            "missing tab count badge {badge_attr}"
        );
    }

    // 3. HuggingFace Hub controls and direct download action buttons
    for control_id in [
        "hf-repo-input",
        "btn-hf-direct-download",
        "hf-catalog-filters",
        "hf-downloads-list",
        "hf-local-tbody",
    ] {
        let control_attr = format!("id=\"{control_id}\"");
        assert!(
            html.contains(&control_attr),
            "missing HuggingFace Hub control {control_attr}"
        );
    }
    assert!(
        html.contains("data-hf-download="),
        "missing data-hf-download action attribute in rendered UI"
    );

    // 4. All 15 FinetuneParadigm values (sft_chatml..speech_asr)
    let paradigms = FinetuneParadigm::all();
    assert_eq!(paradigms.len(), 15, "expected 15 FinetuneParadigm variants");
    let paradigm_select = extract_select_block(&html, "ft-paradigm-select");
    for paradigm in paradigms {
        let val = paradigm.as_str();
        let option_attr = format!("value=\"{val}\"");
        assert!(
            paradigm_select.contains(&option_attr),
            "missing FinetuneParadigm option {option_attr} in #ft-paradigm-select"
        );
    }

    // 5. All 9 DeployEngine values (vllm..openvino)
    let engines = DeployEngine::all();
    assert_eq!(engines.len(), 9, "expected 9 DeployEngine variants");
    let engine_select = extract_select_block(&html, "deploy-engine-select");
    for engine in engines {
        let val = engine.as_str();
        let option_attr = format!("value=\"{val}\"");
        assert!(
            engine_select.contains(&option_attr),
            "missing DeployEngine option {option_attr} in #deploy-engine-select"
        );
    }

    // 6. All 11 GPU / hardware profiles
    let gpu_profiles = [
        "auto",
        "rtx_3060_12g",
        "rtx_3090_24g",
        "rtx_4070_12g",
        "rtx_4090_24g",
        "rtx_5090_32g",
        "l40s_48g",
        "h100_80g",
        "apple_silicon",
        "rocm",
        "cpu",
    ];
    assert_eq!(gpu_profiles.len(), 11, "expected 11 GPU profile options");
    let gpu_select = extract_select_block(&html, "deploy-gpu-profile");
    for profile in gpu_profiles {
        let option_attr = format!("value=\"{profile}\"");
        assert!(
            gpu_select.contains(&option_attr),
            "missing GPU profile option {option_attr} in #deploy-gpu-profile"
        );
    }

    // 7. Zero unreplaced __TOKEN__ server placeholders
    for token in [
        "__STYLES__",
        "__SCRIPTS__",
        "__NOW__",
        "__APP_VERSION__",
        "__LIVE_MODE__",
        "__SESSIONS__",
        "__MESSAGES__",
        "__PAIRS__",
        "__NSOURCES__",
        "__STORE__",
        "__OCRLINE__",
        "__SCENE__",
        "__GW__",
        "__GD__",
        "__SH__",
        "__FIT__",
        "__RECS__",
        "__MORE__",
        "__SOURCES__",
        "__RECENT__",
    ] {
        assert!(
            !html.contains(token),
            "unreplaced server template placeholder found: {token}"
        );
    }

    let token_re = Regex::new(r"__[A-Z][A-Z0-9_]*__").expect("compile placeholder regex");
    let allowed_js_globals = ["__PF_LIVE_MODE__", "__PF_VERSION__"];
    let store_str = paths.root.display().to_string();
    let unexpected_tokens: BTreeSet<String> = token_re
        .find_iter(&html)
        .map(|m| m.as_str())
        .filter(|&tok| !allowed_js_globals.contains(&tok) && !store_str.contains(tok))
        .map(str::to_owned)
        .collect();
    assert!(
        unexpected_tokens.is_empty(),
        "unexpected unreplaced __TOKEN__ placeholders in rendered HTML: {unexpected_tokens:?}"
    );
}

#[test]
fn test_every_js_api_endpoint_exists_in_rust_server() {
    let manifest_dir = Path::new(env!("CARGO_MANIFEST_DIR"));
    let server_dir = manifest_dir.join("src").join("server");
    let web_dir = manifest_dir.join("web");

    // 1. Collect all registered /api/... routes from src/server/*.rs
    let route_re = Regex::new(r#"\.route\(\s*"(/api/[^"]+)""#).expect("compile server route regex");
    let param_re =
        Regex::new(r"(?::[A-Za-z0-9_]+|\{\*?[A-Za-z0-9_]+\})").expect("compile route param regex");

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
    assert!(
        server_routes.contains("/api/health"),
        "expected /api/health to be registered in Rust server routes"
    );

    let normalized_server_routes: BTreeSet<String> = server_routes
        .iter()
        .map(|route| param_re.replace_all(route, ":param").into_owned())
        .collect();

    // 2. Scan all web/*.js files for static API paths/prefixes and dynamic API URLs
    let js_files = collect_files_with_ext(&web_dir, "js");
    assert!(
        js_files.len() >= 5,
        "expected at least 5 frontend JS bundles in {}, found {}",
        web_dir.display(),
        js_files.len()
    );
    assert!(
        js_files
            .iter()
            .any(|path| path.file_name().and_then(|n| n.to_str()) == Some("studio_beyond_paper.js")),
        "expected web/studio_beyond_paper.js to be included in scanned frontend JS bundles"
    );

    let static_api_re =
        Regex::new(r#"['"`](/api/[a-z0-9_/-]+)"#).expect("compile JS static API regex");
    let template_api_re = Regex::new(r"`(/api/[a-z0-9_/-]+/)\$\{[^}]+\}(/[a-z0-9_-]+)?")
        .expect("compile JS template API regex");
    let concat_api_re = Regex::new(
        r#"['"](/api/[a-z0-9_/-]+/)['"]\s*\+\s*encodeURIComponent\([^)]+\)(?:\s*\+\s*['"](/[a-z0-9_-]+))?"#,
    )
    .expect("compile JS concat API regex");

    let mut static_endpoints: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    let mut dynamic_endpoints: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();

    for file_path in &js_files {
        let file_name = file_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown")
            .to_string();
        let src = fs::read_to_string(file_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", file_path.display()));

        for cap in static_api_re.captures_iter(&src) {
            static_endpoints
                .entry(cap[1].to_string())
                .or_default()
                .insert(file_name.clone());
        }
        for cap in template_api_re.captures_iter(&src) {
            let prefix = &cap[1];
            let suffix = cap.get(2).map_or("", |m| m.as_str());
            dynamic_endpoints
                .entry(format!("{prefix}:param{suffix}"))
                .or_default()
                .insert(file_name.clone());
        }
        for cap in concat_api_re.captures_iter(&src) {
            let prefix = &cap[1];
            let suffix = cap.get(2).map_or("", |m| m.as_str());
            dynamic_endpoints
                .entry(format!("{prefix}:param{suffix}"))
                .or_default()
                .insert(file_name.clone());
        }
    }

    assert!(
        static_endpoints.len() >= 30,
        "expected >= 30 unique frontend API paths/prefixes, found {}",
        static_endpoints.len()
    );
    assert!(
        dynamic_endpoints.len() >= 7,
        "expected >= 7 unique parameterized frontend API routes, found {}",
        dynamic_endpoints.len()
    );

    // 3. Every static API path or prefix referenced in web/*.js must match a Rust server route
    let mut missing_static = Vec::new();
    for (endpoint, sources) in &static_endpoints {
        let matched = if endpoint.ends_with('/') {
            server_routes.iter().any(|route| {
                route
                    .strip_prefix(endpoint.as_str())
                    .is_some_and(|rest| rest.starts_with(':') || rest.starts_with('{'))
            })
        } else {
            server_routes.contains(endpoint)
        };
        if !matched {
            missing_static.push(format!("{endpoint} (referenced in {sources:?})"));
        }
    }
    assert!(
        missing_static.is_empty(),
        "frontend JS references unregistered API endpoints: {missing_static:#?}\nregistered routes: {server_routes:#?}"
    );

    // 4. Every parameterized JS route (template literal or string concat) must also exist
    let mut missing_dynamic = Vec::new();
    for (endpoint, sources) in &dynamic_endpoints {
        if !normalized_server_routes.contains(endpoint) {
            missing_dynamic.push(format!("{endpoint} (referenced in {sources:?})"));
        }
    }
    assert!(
        missing_dynamic.is_empty(),
        "frontend JS references unregistered parameterized API routes: {missing_dynamic:#?}\nnormalized server routes: {normalized_server_routes:#?}"
    );
}

#[test]
fn test_rendered_ui_neutralizes_xss_on_populated_thai_store() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let xss_payload = "</script><img src=x onerror=alert(1)>";
    let attr_xss_payload = "\" onmouseover=\"alert(1)";
    let thai_prompt = format!("{xss_payload} สวัสดี ปัญญาฟอร์จ ช่วยสรุปข้อมูลภาษาไทย");
    let thai_prompt_2 = format!("{attr_xss_payload} ทดสอบการป้องกัน XSS ในหน้าแดชบอร์ด");

    let kept_1 = save_session(
        &paths,
        "claude-code",
        "thai-xss-1",
        vec![
            MessageRecord {
                source: "claude-code".to_string(),
                session: "thai-xss-1".to_string(),
                role: "user".to_string(),
                text: thai_prompt,
                ts: Some("2026-12-26T00:00:00Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "thai-xss-1".to_string(),
                role: "assistant".to_string(),
                text: "รับทราบครับ ปัญญาฟอร์จพร้อมช่วยเตรียมชุดข้อมูลภาษาไทย".to_string(),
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
                text: thai_prompt_2,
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

    let live_html = render_live_app(&paths);
    let static_path = write_static_dashboard(&paths).expect("write static dashboard");
    assert_eq!(static_path, paths.index_html);
    assert!(
        static_path.is_file(),
        "expected static dashboard file at {}",
        static_path.display()
    );
    let static_html = fs::read_to_string(&static_path).expect("read static dashboard HTML");

    assert!(
        live_html.contains("window.__PF_LIVE_MODE__ = true;"),
        "live HTML must set __PF_LIVE_MODE__ = true"
    );
    assert!(
        static_html.contains("window.__PF_LIVE_MODE__ = false;"),
        "static HTML must set __PF_LIVE_MODE__ = false"
    );

    let escaped_xss = html_escape(xss_payload);
    let escaped_attr_xss = html_escape(attr_xss_payload);

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        let lower = html.to_ascii_lowercase();

        // Zero unescaped XSS payloads or script tag breakouts
        assert!(
            !html.contains(xss_payload),
            "{mode}: raw </script><img ...> XSS payload leaked into HTML"
        );
        assert!(
            !html.contains(attr_xss_payload),
            "{mode}: raw attribute breakout XSS payload leaked into HTML"
        );
        assert!(
            !lower.contains("<img"),
            "{mode}: unescaped <img tag found in rendered HTML"
        );
        assert!(
            !lower.contains("onmouseover=\""),
            "{mode}: unescaped onmouseover attribute found in rendered HTML"
        );
        assert_eq!(
            lower.matches("<script").count(),
            2,
            "{mode}: expected exactly 2 template <script> tags"
        );
        assert_eq!(
            lower.matches("</script").count(),
            2,
            "{mode}: expected exactly 2 template </script> tags"
        );

        // Escaped payloads must appear in rendered recent-conversations table
        assert!(
            html.contains(&escaped_xss),
            "{mode}: expected HTML-escaped script/img payload in rendered output"
        );
        assert!(
            html.contains(&escaped_attr_xss),
            "{mode}: expected HTML-escaped attribute payload in rendered output"
        );

        // Intact Thai branding and seeded Thai conversation text
        assert!(
            html.contains("ปัญญาฟอร์จ"),
            "{mode}: missing intact Thai brand name ปัญญาฟอร์จ"
        );
        assert!(
            html.contains("โรงงานปัญญา"),
            "{mode}: missing intact Thai subtitle โรงงานปัญญา"
        );
        assert!(
            html.contains("PanyaForge"),
            "{mode}: missing PanyaForge brand name"
        );
        assert!(
            html.contains("สวัสดี ปัญญาฟอร์จ ช่วยสรุปข้อมูลภาษาไทย"),
            "{mode}: missing seeded Thai prompt text"
        );
        assert!(
            html.contains("ทดสอบการป้องกัน XSS ในหน้าแดชบอร์ด"),
            "{mode}: missing second seeded Thai prompt text"
        );
    }
}

fn extract_dict_section<'a>(i18n_js: &'a str, lang: &str) -> &'a str {
    let dict_start = i18n_js
        .find("const DICT = {")
        .expect("missing `const DICT = {` in web/i18n.js");
    let after_dict = &i18n_js[dict_start..];
    let header_re =
        Regex::new(&format!(r"(?m)^\s*{lang}:\s*\{{")).expect("compile DICT language regex");
    let header_match = header_re
        .find(after_dict)
        .unwrap_or_else(|| panic!("missing `{lang}: {{` block inside DICT in web/i18n.js"));
    let body = &after_dict[header_match.end()..];

    let mut depth = 1usize;
    let mut in_single = false;
    let mut in_double = false;
    let mut in_line_comment = false;
    let mut escaped = false;
    let mut prev_slash = false;

    for (idx, ch) in body.char_indices() {
        if in_line_comment {
            if ch == '\n' {
                in_line_comment = false;
            }
            continue;
        }
        if escaped {
            escaped = false;
            continue;
        }
        if in_single {
            if ch == '\\' {
                escaped = true;
            } else if ch == '\'' {
                in_single = false;
            }
            continue;
        }
        if in_double {
            if ch == '\\' {
                escaped = true;
            } else if ch == '"' {
                in_double = false;
            }
            continue;
        }
        if prev_slash {
            prev_slash = false;
            if ch == '/' {
                in_line_comment = true;
                continue;
            }
        }
        match ch {
            '/' => prev_slash = true,
            '\'' => in_single = true,
            '"' => in_double = true,
            '{' => depth += 1,
            '}' => {
                depth -= 1;
                if depth == 0 {
                    return &body[..idx];
                }
            }
            _ => {}
        }
    }

    panic!("unclosed `{lang}: {{` block inside DICT in web/i18n.js");
}

fn parse_dict_keys(section: &str) -> BTreeSet<String> {
    let key_re = Regex::new(r#"^\s*(?:'([^']+)'|"([^"]+)"|([A-Za-z_][A-Za-z0-9_]*))\s*:"#)
        .expect("compile DICT key regex");
    let mut keys = BTreeSet::new();
    for line in section.lines() {
        let trimmed = line.trim_start();
        if trimmed.is_empty() || trimmed.starts_with("//") {
            continue;
        }
        if let Some(key) = key_re
            .captures(line)
            .and_then(|cap| cap.get(1).or_else(|| cap.get(2)).or_else(|| cap.get(3)))
        {
            keys.insert(key.as_str().to_string());
        }
    }
    keys
}

#[test]
fn ui_contract_second_brain_tab_graph_canvas_and_3d_vault() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let html = render_live_app(&paths);
    assert!(
        html.contains("window.__PF_LIVE_MODE__ = true;"),
        "render_live_app must render with live mode enabled"
    );

    // 1. Tab 8 Second Brain panel, trigger, badge, graph canvas, memory & bridge controls
    assert!(
        html.contains("data-tab=\"tab-brain\""),
        "missing Second Brain tab trigger data-tab=\"tab-brain\""
    );
    for element_id in [
        "tab-btn-brain",
        "tab-brain",
        "badge-brain-nodes",
        "brain-graph-canvas",
        "brain-readiness-strip",
        "graph-entity-search",
        "graph-health-bar",
        "btn-brain-remember",
        "btn-brain-backup",
        "btn-brain-conflicts",
        "btn-brain-export-md",
        "btn-bridge-export-mcp",
        "btn-bridge-compare-modes",
        "mcp-clients-grid",
    ] {
        let id_attr = format!("id=\"{element_id}\"");
        assert!(
            html.contains(&id_attr),
            "missing Second Brain UI element {id_attr}"
        );
    }

    // 2. 3D scene renders Second Brain tag and all bay/vault cubes
    assert!(
        html.contains("Second Brain · MCP"),
        "3D scene missing \"Second Brain · MCP\" label"
    );
    let cube_re = Regex::new(r#"class="cube\s+([^"]*)""#).expect("compile 3D cube class regex");
    let cube_classes: Vec<&str> = cube_re
        .captures_iter(&html)
        .filter_map(|cap| cap.get(1).map(|m| m.as_str()))
        .collect();
    for required_bay in ["hf-dock", "serving-bay", "brain-vault", "brain-core"] {
        assert!(
            cube_classes
                .iter()
                .any(|classes| classes.split_whitespace().any(|tok| tok == required_bay)),
            "3D scene missing cube element with class '{required_bay}'"
        );
    }

    // 3. web/studio_brain.js is bundled cleanly with zero raw </script or </style tags
    let studio_brain_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("web")
        .join("studio_brain.js");
    let studio_brain_js = fs::read_to_string(&studio_brain_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", studio_brain_path.display()));
    assert!(
        !studio_brain_js.trim().is_empty(),
        "web/studio_brain.js must not be empty"
    );

    let studio_brain_lower = studio_brain_js.to_ascii_lowercase();
    assert!(
        !studio_brain_lower.contains("</script"),
        "web/studio_brain.js must not contain raw </script tags"
    );
    assert!(
        !studio_brain_lower.contains("</style"),
        "web/studio_brain.js must not contain raw </style tags"
    );
    assert!(
        html.contains(&studio_brain_js),
        "rendered live app must bundle web/studio_brain.js cleanly"
    );

    let lower_html = html.to_ascii_lowercase();
    assert_eq!(
        lower_html.matches("</script").count(),
        2,
        "rendered live app must have exactly 2 template </script tags (no raw script breakout)"
    );
    assert_eq!(
        lower_html.matches("</style").count(),
        1,
        "rendered live app must have exactly 1 template </style tag (no raw style breakout)"
    );
}

#[test]
fn ui_contract_i18n_complete_en_th_parity_including_second_brain() {
    let web_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
    let index_html_path = web_dir.join("index.html");
    let i18n_js_path = web_dir.join("i18n.js");

    let index_html = fs::read_to_string(&index_html_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", index_html_path.display()));
    let i18n_js = fs::read_to_string(&i18n_js_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", i18n_js_path.display()));

    let i18n_attr_re = Regex::new(r#"data-i18n="([^"]+)""#).expect("compile data-i18n regex");
    let html_keys: BTreeSet<String> = i18n_attr_re
        .captures_iter(&index_html)
        .map(|cap| cap[1].to_string())
        .collect();

    assert!(
        !html_keys.is_empty(),
        "expected data-i18n attributes in web/index.html"
    );
    assert!(
        html_keys.contains("tabs.brain"),
        "expected tabs.brain data-i18n key in web/index.html"
    );
    assert!(
        html_keys.iter().any(|key| key.starts_with("brain.")),
        "expected brain.* data-i18n keys in web/index.html"
    );

    let en_keys = parse_dict_keys(extract_dict_section(&i18n_js, "en"));
    let th_keys = parse_dict_keys(extract_dict_section(&i18n_js, "th"));
    assert!(
        !en_keys.is_empty(),
        "expected non-empty DICT.en in web/i18n.js"
    );
    assert!(
        !th_keys.is_empty(),
        "expected non-empty DICT.th in web/i18n.js"
    );

    let missing_en: Vec<&str> = html_keys
        .iter()
        .filter(|key| !en_keys.contains(*key))
        .map(String::as_str)
        .collect();
    let missing_th: Vec<&str> = html_keys
        .iter()
        .filter(|key| !th_keys.contains(*key))
        .map(String::as_str)
        .collect();

    assert!(
        missing_en.is_empty(),
        "data-i18n keys in web/index.html missing from DICT.en: {missing_en:#?}"
    );
    assert!(
        missing_th.is_empty(),
        "data-i18n keys in web/index.html missing from DICT.th: {missing_th:#?}"
    );
}

#[test]
fn ui_contract_phase24_governance_corpus_and_round3_panels() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let html = render_live_app(&paths);
    assert!(
        html.contains("window.__PF_LIVE_MODE__ = true;"),
        "render_live_app must render with live mode enabled"
    );

    // 1. Governance Console DOM IDs
    for element_id in [
        "card-brain-governance",
        "brain-start-task-input",
        "btn-brain-start-preview",
        "brain-gov-start-panel",
        "btn-brain-learn-scan",
        "btn-brain-learn-commit",
        "brain-drafts-list",
        "btn-brain-quote-audit",
        "brain-quote-audit-panel",
        "brain-exclude-input",
        "btn-brain-exclude-add",
        "btn-brain-exclude-purge",
        "brain-exclude-list",
        "brain-token-label",
        "btn-brain-token-create",
        "brain-tokens-list",
        "brain-noseknows-path",
        "btn-brain-ingest-noseknows",
        "btn-brain-export-noseknows",
    ] {
        let id_attr = format!("id=\"{element_id}\"");
        assert!(
            html.contains(&id_attr),
            "missing Phase 24 Governance Console element {id_attr}"
        );
    }

    // 2. Corpus & License Gate DOM IDs
    for element_id in [
        "card-corpus-governance",
        "corpus-overview-strip",
        "corpus-search-query",
        "btn-corpus-search",
        "corpus-results-list",
        "corpus-lic-dataset",
        "corpus-lic-license",
        "btn-corpus-lic-check",
        "corpus-lic-result",
    ] {
        let id_attr = format!("id=\"{element_id}\"");
        assert!(
            html.contains(&id_attr),
            "missing Phase 24 Corpus & License Gate element {id_attr}"
        );
    }

    // 3. HF / Preprocess / Finetune / Explore Round 3 controls
    for element_id in [
        "btn-hf-license-check",
        "hf-license-badge",
        "btn-pp-turn-kinds",
        "pp-turn-kinds-panel",
        "btn-ft-governance-refresh",
        "ft-governance-panel",
        "media-attach-path",
        "btn-media-attach-capture",
        "media-attachments-list",
    ] {
        let id_attr = format!("id=\"{element_id}\"");
        assert!(
            html.contains(&id_attr),
            "missing Phase 24 Round 3 control element {id_attr}"
        );
    }

    // 4. web/studio_governance.js exists, is non-empty, has zero raw </script or </style
    //    substrings, and is bundled cleanly inside render_live_app(&paths)
    let studio_gov_path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("web")
        .join("studio_governance.js");
    assert!(
        studio_gov_path.is_file(),
        "expected {} to exist",
        studio_gov_path.display()
    );
    let studio_gov_js = fs::read_to_string(&studio_gov_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", studio_gov_path.display()));
    assert!(
        !studio_gov_js.trim().is_empty(),
        "web/studio_governance.js must not be empty"
    );

    let studio_gov_lower = studio_gov_js.to_ascii_lowercase();
    assert!(
        !studio_gov_lower.contains("</script"),
        "web/studio_governance.js must not contain raw </script tags"
    );
    assert!(
        !studio_gov_lower.contains("</style"),
        "web/studio_governance.js must not contain raw </style tags"
    );
    assert!(
        html.contains(&studio_gov_js),
        "rendered live app must bundle web/studio_governance.js cleanly"
    );

    let lower_html = html.to_ascii_lowercase();
    assert_eq!(
        lower_html.matches("</script").count(),
        2,
        "rendered live app must have exactly 2 template </script tags (no raw script breakout)"
    );
    assert_eq!(
        lower_html.matches("</style").count(),
        1,
        "rendered live app must have exactly 1 template </style tag (no raw style breakout)"
    );
}

#[test]
fn ui_contract_phase31_beyond_paper_workbench_and_svg_arena() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let web_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");

    // 1. web/studio_beyond_paper.js exists, is non-empty, has zero raw </script or </style
    //    substrings, and defines PF.beyondPaper
    let studio_bp_path = web_dir.join("studio_beyond_paper.js");
    assert!(
        studio_bp_path.is_file(),
        "expected {} to exist",
        studio_bp_path.display()
    );
    let studio_bp_js = fs::read_to_string(&studio_bp_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", studio_bp_path.display()));
    assert!(
        !studio_bp_js.trim().is_empty(),
        "web/studio_beyond_paper.js must not be empty"
    );

    let studio_bp_lower = studio_bp_js.to_ascii_lowercase();
    assert!(
        !studio_bp_lower.contains("</script"),
        "web/studio_beyond_paper.js must not contain raw </script tags"
    );
    assert!(
        !studio_bp_lower.contains("</style"),
        "web/studio_beyond_paper.js must not contain raw </style tags"
    );
    assert!(
        studio_bp_js.contains("PF.beyondPaper"),
        "web/studio_beyond_paper.js must define PF.beyondPaper"
    );

    // 2. Rendered live and static HTML bundle PF.beyondPaper, all Phase 31-35 workbench/panel/button
    //    IDs, the SVG benchmark arena container, and preserve exact </script and </style counts
    let live_html = render_live_app(&paths);
    let static_path = write_static_dashboard(&paths).expect("write static dashboard");
    let static_html = fs::read_to_string(&static_path).expect("read static dashboard HTML");

    assert!(
        live_html.contains("window.__PF_LIVE_MODE__ = true;"),
        "render_live_app must render with live mode enabled"
    );
    assert!(
        static_html.contains("window.__PF_LIVE_MODE__ = false;"),
        "write_static_dashboard must render with live mode disabled"
    );

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        assert!(
            html.contains(&studio_bp_js),
            "{mode}: rendered HTML must bundle web/studio_beyond_paper.js cleanly"
        );
        assert!(
            html.contains("PF.beyondPaper"),
            "{mode}: rendered HTML missing PF.beyondPaper"
        );

        for element_id in [
            "bp-workbench",
            "bp-bitemporal-panel",
            "bp-blackboard-panel",
            "bp-consolidate-panel",
            "bp-agentic-panel",
            "bp-code-impact-panel",
            "bp-benchmark-panel",
            "bp-benchmark-chart",
            "bp-code-hotspots-btn",
            "bp-verify-answer-btn",
            "bp-workflows-btn",
            "bp-gaps-btn",
        ] {
            let id_attr = format!("id=\"{element_id}\"");
            assert!(
                html.contains(&id_attr),
                "{mode}: missing Phase 31-35 Beyond-Paper element {id_attr}"
            );
        }

        let lower_html = html.to_ascii_lowercase();
        assert_eq!(
            lower_html.matches("</script").count(),
            2,
            "{mode}: rendered HTML must have exactly 2 template </script tags (no raw script breakout)"
        );
        assert_eq!(
            lower_html.matches("</style").count(),
            1,
            "{mode}: rendered HTML must have exactly 1 template </style tag (no raw style breakout)"
        );
    }

    // 3. All 40 Phase 31-35 bp.* i18n keys appear in both DICT.en and DICT.th in web/i18n.js
    let required_bp_keys = [
        "bp.title",
        "bp.subtitle",
        "bp.refresh_all",
        "bp.bitemporal_title",
        "bp.as_of_label",
        "bp.btn_time_travel",
        "bp.btn_bitemporal_audit",
        "bp.btn_belief_diff",
        "bp.blackboard_title",
        "bp.bb_topic_placeholder",
        "bp.bb_body_placeholder",
        "bp.btn_bb_post",
        "bp.btn_watch_sync",
        "bp.consolidate_title",
        "bp.btn_consolidate_dry",
        "bp.btn_consolidate_run",
        "bp.btn_load_skills",
        "bp.btn_workflows",
        "bp.btn_gaps",
        "bp.agentic_title",
        "bp.agentic_query_placeholder",
        "bp.btn_agentic_run",
        "bp.btn_raptor_build",
        "bp.btn_raptor_query",
        "bp.btn_verify_answer",
        "bp.code_impact_title",
        "bp.code_target_placeholder",
        "bp.btn_code_build",
        "bp.btn_code_blast",
        "bp.btn_code_hotspots",
        "bp.btn_explain_why",
        "bp.btn_decisions",
        "bp.benchmark_title",
        "bp.btn_bench_run",
        "bp.btn_bench_latest",
        "bp.btn_flywheel_run",
        "bp.btn_flywheel_ledger",
        "bp.status_ready",
        "bp.status_loading",
        "bp.empty_state",
    ];
    assert_eq!(
        required_bp_keys.len(),
        40,
        "expected 40 Phase 31-35 bp.* i18n keys"
    );

    let i18n_js_path = web_dir.join("i18n.js");
    let i18n_js = fs::read_to_string(&i18n_js_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", i18n_js_path.display()));
    let en_keys = parse_dict_keys(extract_dict_section(&i18n_js, "en"));
    let th_keys = parse_dict_keys(extract_dict_section(&i18n_js, "th"));

    let missing_en: Vec<&str> = required_bp_keys
        .iter()
        .copied()
        .filter(|&key| !en_keys.contains(key))
        .collect();
    let missing_th: Vec<&str> = required_bp_keys
        .iter()
        .copied()
        .filter(|&key| !th_keys.contains(key))
        .collect();

    assert!(
        missing_en.is_empty(),
        "Phase 31-35 bp.* keys missing from DICT.en in web/i18n.js: {missing_en:#?}"
    );
    assert!(
        missing_th.is_empty(),
        "Phase 31-35 bp.* keys missing from DICT.th in web/i18n.js: {missing_th:#?}"
    );
}

fn extract_script_blocks(html: &str) -> Vec<&str> {
    let lower = html.to_ascii_lowercase();
    let mut blocks = Vec::new();
    let mut cursor = 0;

    while let Some(rel_open) = lower[cursor..].find("<script") {
        let open_start = cursor + rel_open;
        let Some(rel_tag_end) = lower[open_start..].find('>') else {
            break;
        };
        let body_start = open_start + rel_tag_end + 1;
        let Some(rel_close) = lower[body_start..].find("</script") else {
            blocks.push(&html[body_start..]);
            break;
        };
        let body_end = body_start + rel_close;
        blocks.push(&html[body_start..body_end]);
        let after_close = body_end + "</script".len();
        cursor = lower[after_close..]
            .find('>')
            .map_or(html.len(), |rel| after_close + rel + 1);
    }

    blocks
}

#[test]
fn ui_contract_phase38_xss_script_breakout_and_u2028_neutralization() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let script_breakout = "</script><img src=x onerror=alert(1)>";
    let raw_img_tag = "<img src=x onerror=alert(1)>";
    let html_comment = "<!--";
    let js_uri = "javascript:alert(1)";
    let line_seps = "line\u{2028}sep\u{2029}end";
    let thai_bidi = "สวัสดี ปัญญาฟอร์จ \u{202E}ทดสอบความปลอดภัย";
    let combined_hostile =
        format!("{script_breakout} {html_comment} {js_uri} {line_seps} {thai_bidi}");

    // 1. Seed hostile payloads across sessions
    let kept_1 = save_session(
        &paths,
        "claude-code",
        "p38-xss-breakout",
        vec![
            MessageRecord {
                source: "claude-code".to_string(),
                session: "p38-xss-breakout".to_string(),
                role: "user".to_string(),
                text: format!("{script_breakout} {html_comment} {thai_bidi}"),
                ts: Some("2026-12-26T22:00:00Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "claude-code".to_string(),
                session: "p38-xss-breakout".to_string(),
                role: "assistant".to_string(),
                text: format!("{js_uri} {line_seps} รับทราบครับ"),
                ts: Some("2026-12-26T22:00:01Z".to_string()),
                model: Some("claude-sonnet".to_string()),
                cwd: None,
                tool_calls: Vec::new(),
            },
        ],
    )
    .expect("save hostile XSS breakout session");
    assert_eq!(kept_1, 2);

    let kept_2 = save_session(
        &paths,
        "codex",
        "p38-xss-u2028-bidi",
        vec![
            MessageRecord {
                source: "codex".to_string(),
                session: "p38-xss-u2028-bidi".to_string(),
                role: "user".to_string(),
                text: format!("{js_uri} {line_seps} {thai_bidi}"),
                ts: Some("2026-12-26T22:01:00Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            },
            MessageRecord {
                source: "codex".to_string(),
                session: "p38-xss-u2028-bidi".to_string(),
                role: "assistant".to_string(),
                text: format!("{script_breakout} {html_comment}"),
                ts: Some("2026-12-26T22:01:01Z".to_string()),
                model: Some("gpt-5".to_string()),
                cwd: None,
                tool_calls: Vec::new(),
            },
        ],
    )
    .expect("save hostile U+2028/BiDi session");
    assert_eq!(kept_2, 2);

    // 2. Seed hostile payloads into Second Brain memories
    let memory = remember(
        &paths,
        RememberRequest {
            content: combined_hostile.clone(),
            title: Some(format!("Memory {script_breakout} {html_comment}")),
            kind: Some(MemoryKind::ProjectFact),
            namespace: Some("p38-sec".to_string()),
            tags: vec!["phase38".to_string(), "xss-guard".to_string()],
            source_agent: Some("claude-code".to_string()),
            source_ref: Some(js_uri.to_string()),
            importance: Some(0.9),
            pinned: true,
            ..RememberRequest::default()
        },
    )
    .expect("seed hostile memory");
    assert!(!memory.id.is_empty());

    // 3. Seed hostile payloads into multi-agent blackboard
    let bb_entry = post_blackboard(
        &paths,
        BlackboardPostRequest {
            scope: Some("p38-sec".to_string()),
            agent: Some("codex".to_string()),
            kind: Some(BlackboardKind::Warning),
            title: format!("Blackboard {script_breakout} {html_comment}"),
            content: combined_hostile.clone(),
            tags: vec!["phase38".to_string(), "security".to_string()],
            ttl_minutes: Some(60),
        },
    )
    .expect("seed hostile blackboard entry");
    assert!(!bb_entry.id.is_empty());

    // 4. Seed hostile payloads into retrieval feedback flywheel
    let fb_event = log_retrieval_feedback(
        &paths,
        LogFeedbackRequest {
            kind: FeedbackKind::UserCorrection,
            query: format!("{script_breakout} {html_comment} {thai_bidi}"),
            namespace: Some("p38-sec".to_string()),
            expected_answer: Some(format!("{js_uri} {line_seps}")),
            correct_chunk_ids: vec!["chunk-p38-ok".to_string()],
            wrong_chunk_ids: vec!["chunk-p38-bad".to_string()],
            bad_answer: Some(format!("{script_breakout} {line_seps}")),
            top_score: Some(0.42),
            agent_id: Some("claude-code".to_string()),
            note: Some(format!("{html_comment} {js_uri} {thai_bidi}")),
        },
    )
    .expect("seed hostile retrieval feedback event");
    assert!(!fb_event.id.is_empty());

    // Verify JS string escaper neutralizes script breakout and U+2028/U+2029 directly
    let escaped_js = js_string_escape(&combined_hostile);
    assert!(
        !escaped_js.to_ascii_lowercase().contains("</script"),
        "js_string_escape must neutralize </script breakout"
    );
    assert!(
        !escaped_js.contains('\u{2028}') && !escaped_js.contains('\u{2029}'),
        "js_string_escape must escape U+2028 and U+2029 line/paragraph separators"
    );
    assert!(
        escaped_js.contains("\\u2028") && escaped_js.contains("\\u2029"),
        "js_string_escape must emit \\u2028 and \\u2029 escape sequences"
    );

    // 5. Render both live and static HTML
    let live_html = render_live_app(&paths);
    let static_path = write_static_dashboard(&paths).expect("write static dashboard");
    assert_eq!(static_path, paths.index_html);
    let static_html = fs::read_to_string(&static_path).expect("read static dashboard HTML");

    assert!(
        live_html.contains("window.__PF_LIVE_MODE__ = true;"),
        "live HTML must set __PF_LIVE_MODE__ = true"
    );
    assert!(
        static_html.contains("window.__PF_LIVE_MODE__ = false;"),
        "static HTML must set __PF_LIVE_MODE__ = false"
    );

    let escaped_breakout = html_escape(script_breakout);
    let escaped_comment = html_escape(html_comment);

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        let lower = html.to_ascii_lowercase();

        assert_eq!(
            lower.matches("</script").count(),
            2,
            "{mode}: rendered HTML must have exact </script count == 2"
        );
        assert_eq!(
            lower.matches("</style").count(),
            1,
            "{mode}: rendered HTML must have exact </style count == 1"
        );
        assert!(
            !lower.contains(raw_img_tag),
            "{mode}: raw <img src=x onerror=alert(1)> leaked into rendered HTML"
        );
        assert!(
            !html.contains(script_breakout),
            "{mode}: raw </script><img ...> breakout payload leaked into rendered HTML"
        );
        assert!(
            !html.contains(&format!("{html_comment} {thai_bidi}")),
            "{mode}: raw hostile HTML comment payload leaked unescaped"
        );
        assert!(
            !lower.contains("href=\"javascript:alert(1)")
                && !lower.contains("href='javascript:alert(1)"),
            "{mode}: executable javascript: URI attribute leaked into rendered HTML"
        );
        assert!(
            html.contains(&escaped_breakout),
            "{mode}: expected HTML-escaped script breakout payload in rendered output"
        );
        assert!(
            html.contains(&escaped_comment),
            "{mode}: expected HTML-escaped comment opener in rendered output"
        );

        let script_blocks = extract_script_blocks(html);
        assert_eq!(
            script_blocks.len(),
            2,
            "{mode}: expected exactly 2 <script> blocks"
        );
        for (idx, block) in script_blocks.iter().enumerate() {
            assert!(
                !block.contains('\u{2028}'),
                "{mode}: raw U+2028 line separator found inside <script> block #{idx}"
            );
            assert!(
                !block.contains('\u{2029}'),
                "{mode}: raw U+2029 paragraph separator found inside <script> block #{idx}"
            );
            assert!(
                !block.to_ascii_lowercase().contains("</script"),
                "{mode}: raw </script sequence found inside <script> block #{idx}"
            );
        }
    }

    // 6. Verify ZERO raw </script across all web/*.js files
    let web_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
    let js_files = collect_files_with_ext(&web_dir, "js");
    assert!(
        !js_files.is_empty(),
        "expected frontend JS files in {}",
        web_dir.display()
    );
    for js_path in &js_files {
        let js_src = fs::read_to_string(js_path)
            .unwrap_or_else(|err| panic!("failed to read {}: {err}", js_path.display()));
        assert!(
            !js_src.to_ascii_lowercase().contains("</script"),
            "{} must not contain raw </script",
            js_path.display()
        );
    }
}

#[test]
fn test_phase48_studio_v5_hippo_workbench_and_8arch_contracts() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    // 1. Render live app in an isolated tempdir and verify live mode
    let html = render_live_app(&paths);
    assert!(
        html.contains("window.__PF_LIVE_MODE__ = true;"),
        "render_live_app must render with live mode enabled"
    );

    // 2. Assert exact </script == 2 and </style == 1
    let lower_html = html.to_ascii_lowercase();
    assert_eq!(
        lower_html.matches("</script").count(),
        2,
        "rendered HTML must have exact </script count == 2"
    );
    assert_eq!(
        lower_html.matches("</style").count(),
        1,
        "rendered HTML must have exact </style count == 1"
    );

    // 3. Assert all Neuro-Hippocampal v5 Workbench DOM IDs exist
    for element_id in [
        "bp-hippo-v5-panel",
        "bp-hippo-query-input",
        "bp-hippo-file-input",
        "bp-hippo-asof-input",
        "bp-hippo-intent-select",
        "bp-hippo-wave2-btn",
        "bp-hippo-conductance-btn",
        "bp-hippo-predict-btn",
        "bp-hippo-plasticity-btn",
        "bp-hippo-prospective-btn",
        "bp-hippo-out",
    ] {
        let id_attr = format!("id=\"{element_id}\"");
        assert!(
            html.contains(&id_attr),
            "missing Phase 48 Neuro-Hippocampal v5 Workbench DOM element {id_attr}"
        );
    }

    let web_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");

    // 4. Assert web/studio_beyond_paper.js references all Hippo v5 endpoints and gain fields
    let studio_bp_path = web_dir.join("studio_beyond_paper.js");
    let studio_bp_js = fs::read_to_string(&studio_bp_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", studio_bp_path.display()));
    for needle in [
        "/api/graph/hippo/wave2",
        "/api/graph/hippo/conductance",
        "/api/graph/hippo/predict-links",
        "/api/graph/hippo/plasticity",
        "/api/rag/prospective",
        "panyaforge_vs_hipporag_v2_gain",
        "panyaforge_vs_hipporag_v3_gain",
    ] {
        assert!(
            studio_bp_js.contains(needle),
            "web/studio_beyond_paper.js missing Phase 48 contract reference: {needle}"
        );
    }

    // 5. Assert web/studio_train_deploy.js includes panyaforge-hippo and panyaforge-prospective
    let studio_td_path = web_dir.join("studio_train_deploy.js");
    let studio_td_js = fs::read_to_string(&studio_td_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", studio_td_path.display()));
    for model_id in ["panyaforge-hippo", "panyaforge-prospective"] {
        assert!(
            studio_td_js.contains(model_id),
            "web/studio_train_deploy.js missing Phase 48 virtual model: {model_id}"
        );
    }

    // 6. Verify all 10 bpHippo* keys appear in BOTH en and th sections of web/i18n.js
    let required_bp_hippo_keys = [
        "bpHippoTitle",
        "bpHippoDesc",
        "bpHippoQueryPh",
        "bpHippoFilePh",
        "bpHippoAsofPh",
        "bpHippoWave2Btn",
        "bpHippoConductanceBtn",
        "bpHippoPredictBtn",
        "bpHippoPlasticityBtn",
        "bpHippoProspectiveBtn",
    ];
    assert_eq!(
        required_bp_hippo_keys.len(),
        10,
        "expected 10 Phase 48 bpHippo* i18n keys"
    );

    let i18n_js_path = web_dir.join("i18n.js");
    let i18n_js = fs::read_to_string(&i18n_js_path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", i18n_js_path.display()));
    let en_keys = parse_dict_keys(extract_dict_section(&i18n_js, "en"));
    let th_keys = parse_dict_keys(extract_dict_section(&i18n_js, "th"));

    let missing_en: Vec<&str> = required_bp_hippo_keys
        .iter()
        .copied()
        .filter(|&key| !en_keys.contains(key))
        .collect();
    let missing_th: Vec<&str> = required_bp_hippo_keys
        .iter()
        .copied()
        .filter(|&key| !th_keys.contains(key))
        .collect();

    assert!(
        missing_en.is_empty(),
        "Phase 48 bpHippo* keys missing from DICT.en in web/i18n.js: {missing_en:#?}"
    );
    assert!(
        missing_th.is_empty(),
        "Phase 48 bpHippo* keys missing from DICT.th in web/i18n.js: {missing_th:#?}"
    );
}

#[test]
fn ui_contract_v03_living_cortex_home_quickstart_and_paxa_skills() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let live_html = render_live_app(&paths);
    let static_path = write_static_dashboard(&paths).expect("write static dashboard");
    let static_html = fs::read_to_string(&static_path).expect("read static dashboard HTML");

    for (mode, html) in [("live", &live_html), ("static", &static_html)] {
        let lower_html = html.to_ascii_lowercase();
        assert_eq!(
            lower_html.matches("</script").count(),
            2,
            "{mode}: rendered HTML must have exact </script count == 2"
        );
        assert_eq!(
            lower_html.matches("</style").count(),
            1,
            "{mode}: rendered HTML must have exact </style count == 1"
        );

        for element_id in [
            "qs-video-skill-card",
            "qs-video-route-badge",
            "qs-video-url",
            "qs-video-title",
            "qs-video-provenance",
            "qs-video-file",
            "qs-video-transcript",
            "qs-video-allow-network",
            "qs-video-submit-btn",
            "qs-video-draft-result",
            "brain-skills-panel",
            "brain-skill-route-badge",
            "brain-skill-url",
            "brain-skill-title",
            "brain-skill-provenance",
            "brain-skill-scope",
            "brain-skill-file",
            "brain-skill-transcript",
            "brain-skill-allow-network",
            "btn-brain-skill-ingest",
            "btn-brain-skill-drafts-refresh",
            "btn-brain-skills-refresh",
            "brain-skill-drafts-list",
            "brain-skills-list",
        ] {
            let id_attr = format!("id=\"{element_id}\"");
            assert!(
                html.contains(&id_attr),
                "{mode}: missing v0.3 Living Cortex / Video-to-Skill element {id_attr}"
            );
        }
    }

    let web_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");

    // 1. web/factory3d.js hooks pf:skill-approved & /api/brain/skills within the 80-node cap,
    //    with 0 new shaders (VERT, DOT, LINE only) and zero fake XP/streak gamification.
    let factory3d_js = fs::read_to_string(web_dir.join("factory3d.js"))
        .expect("read web/factory3d.js");
    for needle in [
        "pf:skill-approved",
        "/api/brain/skills",
        "/api/graph/snapshot?max_nodes=60",
        "slice(0, 60)",
        "slice(0, 20)",
        "slice(0, 80)",
        "const VERT =",
        "const DOT =",
        "const LINE =",
    ] {
        assert!(
            factory3d_js.contains(needle),
            "web/factory3d.js missing v0.3 Living Cortex contract: {needle}"
        );
    }
    assert_eq!(
        factory3d_js.matches("makeProg(").count(),
        2,
        "web/factory3d.js must keep strictly 2 shader programs (DOT and LINE)"
    );
    assert_eq!(
        factory3d_js.matches("gl.createShader(").count(),
        1,
        "web/factory3d.js must not add extra gl.createShader call sites"
    );
    let factory3d_lower = factory3d_js.to_ascii_lowercase();
    for forbidden in ["xp_bar", "xpbar", "daily_streak", "daily streak", "level-up", "levelup"] {
        assert!(
            !factory3d_lower.contains(forbidden),
            "web/factory3d.js must not contain fake gamification term '{forbidden}'"
        );
    }

    // 2. web/studio_brain.js references Paxa defaults without Whisper/Qwen-VL and enforces
    //    http(s)-only proof links with zero raw </script or </style tags.
    let studio_brain_js = fs::read_to_string(web_dir.join("studio_brain.js"))
        .expect("read web/studio_brain.js");
    for needle in [
        "paxalabs/paxa-poopeyasr-50m",
        "wayu-ai/wayu-paxa-ocr-zero",
        "pf:skill-approved",
        "isSafeHttpUrl",
        "/api/brain/skills",
        "/api/brain/skills/video",
        "/api/brain/skills/drafts/",
        "/export-md",
    ] {
        assert!(
            studio_brain_js.contains(needle),
            "web/studio_brain.js missing v0.3 Video-to-Skill contract: {needle}"
        );
    }
    let studio_brain_lower = studio_brain_js.to_ascii_lowercase();
    for forbidden in [
        "whisper",
        "qwen",
        "xp_bar",
        "xpbar",
        "daily_streak",
        "daily streak",
        "level-up",
        "levelup",
        "</script",
        "</style",
    ] {
        assert!(
            !studio_brain_lower.contains(forbidden),
            "web/studio_brain.js must not contain '{forbidden}'"
        );
    }

    // 3. Verify all data-i18n-placeholder keys and v0.3 skill.* / qs.video_* / brain.skills_*
    //    keys exist in BOTH DICT.en and DICT.th in web/i18n.js.
    let index_html = fs::read_to_string(web_dir.join("index.html"))
        .expect("read web/index.html");
    let i18n_js = fs::read_to_string(web_dir.join("i18n.js"))
        .expect("read web/i18n.js");
    let en_keys = parse_dict_keys(extract_dict_section(&i18n_js, "en"));
    let th_keys = parse_dict_keys(extract_dict_section(&i18n_js, "th"));

    let ph_re = Regex::new(r#"data-i18n-placeholder="([^"]+)""#).expect("compile placeholder regex");
    let mut required_keys: BTreeSet<String> = ph_re
        .captures_iter(&index_html)
        .map(|cap| cap[1].to_string())
        .collect();
    for key in [
        "qs.video_title",
        "qs.video_desc",
        "skill.route_default",
        "skill.url_lbl",
        "skill.url_ph",
        "skill.title_lbl",
        "skill.title_ph",
        "skill.provenance_lbl",
        "skill.prov_external",
        "skill.prov_sop",
        "skill.file_lbl",
        "skill.transcript_lbl",
        "skill.transcript_ph",
        "skill.allow_network_lbl",
        "skill.extract_btn",
        "brain.skills_title",
        "brain.skills_subtitle",
        "brain.skills_refresh_drafts",
        "brain.skills_refresh_active",
        "brain.skills_drafts_head",
        "brain.skills_active_head",
    ] {
        required_keys.insert(key.to_string());
    }

    let missing_en: Vec<&str> = required_keys
        .iter()
        .filter(|k| !en_keys.contains(*k))
        .map(String::as_str)
        .collect();
    let missing_th: Vec<&str> = required_keys
        .iter()
        .filter(|k| !th_keys.contains(*k))
        .map(String::as_str)
        .collect();
    assert!(
        missing_en.is_empty(),
        "v0.3 / placeholder i18n keys missing from DICT.en: {missing_en:#?}"
    );
    assert!(
        missing_th.is_empty(),
        "v0.3 / placeholder i18n keys missing from DICT.th: {missing_th:#?}"
    );
}

#[test]
fn ui_contract_minimal_ui_and_self_updater_controls() {
    let dir = tempdir().expect("create isolated tempdir");
    let paths = StorePaths::from_root(dir.path().to_path_buf());
    paths.ensure_dirs().expect("ensure store directories");

    let html = render_live_app(&paths);

    // 1. Quiet version badge + hidden-by-default 1-click update button + restart banner
    for needle in [
        "id=\"pf-version-badge\"",
        "id=\"btn-system-update\"",
        "id=\"pf-update-status\"",
        "id=\"pf-update-banner\"",
        "id=\"home-more-tools\"",
        "id=\"btn-nav-pro-tools\"",
        "data-ux-mode=\"easy\"",
    ] {
        assert!(
            html.contains(needle),
            "rendered UI missing minimal UI / self-updater element: {needle}"
        );
    }

    // Update button must stay hidden until /api/system/version reports update_available === true
    assert!(
        html.contains("id=\"btn-system-update\" class=\"btn btn-sm pf-update-btn\" hidden"),
        "update button must be hidden by default when up-to-date"
    );

    // 2. factory3d.js wires /api/system/version and /api/system/update safely
    let web_dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("web");
    let factory3d_js =
        fs::read_to_string(web_dir.join("factory3d.js")).expect("read web/factory3d.js");
    for needle in [
        "/api/system/version",
        "/api/system/update",
        "isSafeGithubReleaseUrl",
        "checkSystemVersion",
        "triggerSystemUpdate",
    ] {
        assert!(
            factory3d_js.contains(needle),
            "web/factory3d.js missing self-updater contract: {needle}"
        );
    }
}
