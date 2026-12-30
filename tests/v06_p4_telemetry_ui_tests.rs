//! Pillar 4 (v0.6 Web Studio Live Telemetry Panel) UI contract tests.
//!
//! Verifies:
//! - `web/studio_telemetry.js` XSS safety (no raw `innerHTML` / `</script`),
//!   exact API endpoint allowlist (`/api/brain/telemetry`, `/api/brain/heal`,
//!   `/api/brain/memories/{id}`), and bilingual re-render hook.
//! - `web/index.html` Pro-mode (`data-ux-min="pro"`) telemetry container,
//!   DOM IDs, and 2-`<script>` inline bundling invariant.
//! - `web/styles.css` responsive dark/light telemetry classes.
//! - `web/i18n.js` 100% EN<->TH exact key parity (both `telemetry_*` and overall)
//!   and full coverage of all telemetry keys used in HTML & JS.

use regex::Regex;
use std::collections::BTreeSet;
use std::fs;
use std::path::Path;

fn web_file(name: &str) -> String {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("web")
        .join(name);
    fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("failed to read {}: {err}", path.display()))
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
fn test_studio_telemetry_js_contract_xss_safety_and_api_paths() {
    let js = web_file("studio_telemetry.js");
    assert!(
        !js.trim().is_empty(),
        "web/studio_telemetry.js must not be empty"
    );
    assert!(
        js.contains("PF.telemetry = {"),
        "web/studio_telemetry.js must register PF.telemetry namespace"
    );

    // Inline bundling & strict XSS safety checks
    let lower = js.to_ascii_lowercase();
    for forbidden in [
        "</script",
        "</style",
        "innerhtml",
        "outerhtml",
        "insertadjacenthtml",
        "document.write",
    ] {
        assert!(
            !lower.contains(forbidden),
            "web/studio_telemetry.js must not contain unsafe pattern '{forbidden}'"
        );
    }

    // Must use safe DOM construction via createElement + textContent
    assert!(
        js.contains("document.createElement(") && js.contains(".textContent ="),
        "web/studio_telemetry.js must construct dynamic nodes via createElement + textContent"
    );

    // Verify exact API allowlist matching tests/ui_contract_tests.rs extractors
    let static_api_re =
        Regex::new(r#"['"`](/api/[a-z0-9_/-]+)"#).expect("compile JS static API regex");
    let static_paths: BTreeSet<String> = static_api_re
        .captures_iter(&js)
        .map(|cap| cap[1].to_string())
        .collect();

    let expected_static: BTreeSet<String> = [
        "/api/brain/telemetry".to_string(),
        "/api/brain/heal".to_string(),
        "/api/brain/memories/".to_string(),
    ]
    .into_iter()
    .collect();
    assert_eq!(
        static_paths, expected_static,
        "web/studio_telemetry.js must reference ONLY the exact allowed /api/... endpoints"
    );

    // Verify required self-heal payload fields, repair query params, and i18n event hook
    for needle in [
        "dry_run",
        "auto_compact_duplicates",
        "auto_prune_expired",
        "auto_compile_skills",
        "?repair=true&source_agent=web-studio",
        "pf:langchange",
    ] {
        assert!(
            js.contains(needle),
            "web/studio_telemetry.js missing expected contract token: {needle}"
        );
    }
}

#[test]
fn test_index_html_pro_telemetry_panel_and_invariants() {
    let html = web_file("index.html");

    // Telemetry panel must be gated to Pro mode so Simple mode remains uncluttered
    assert!(
        html.contains(r#"<article id="brain-telemetry-panel" class="card telemetry-panel" data-ux-min="pro""#),
        "web/index.html must contain #brain-telemetry-panel tagged with data-ux-min=\"pro\""
    );

    // All core telemetry DOM IDs must be present
    for element_id in [
        "brain-telemetry-panel",
        "telemetry-panel-title",
        "btn-telemetry-refresh",
        "btn-telemetry-audit",
        "btn-telemetry-heal",
        "telemetry-status-banner",
        "telemetry-summary-grid",
        "telemetry-health-grade",
        "telemetry-health-score",
        "telemetry-memories-meta",
        "telemetry-kv-hit",
        "telemetry-kv-meta",
        "telemetry-stale-count",
        "telemetry-issues-meta",
        "telemetry-falsified-count",
        "telemetry-providers-meta",
        "telemetry-heal-feedback",
        "telemetry-stale-badge",
        "telemetry-stale-list",
        "telemetry-falsified-details",
        "telemetry-falsified-badge",
        "telemetry-falsified-list",
    ] {
        let attr = format!(r#"id="{element_id}""#);
        assert!(
            html.contains(&attr),
            "web/index.html missing telemetry DOM element {attr}"
        );
    }

    // Preserve the single-file __SCRIPTS__ bundler invariant (exactly 2 <script> tags)
    let lower = html.to_ascii_lowercase();
    assert!(
        html.contains("<script>__SCRIPTS__</script>"),
        "web/index.html must keep <script>__SCRIPTS__</script> bundler placeholder"
    );
    assert_eq!(
        lower.matches("<script").count(),
        2,
        "web/index.html must preserve exactly 2 template <script> tags"
    );
    assert_eq!(
        lower.matches("</script").count(),
        2,
        "web/index.html must preserve exactly 2 template </script> tags"
    );
}

#[test]
fn test_styles_css_telemetry_classes_and_theme_tokens() {
    let css = web_file("styles.css");
    for selector in [
        ".telemetry-panel",
        ".telemetry-grid",
        ".telemetry-grade-a",
        ".telemetry-grade-b",
        ".telemetry-grade-c",
        ".telemetry-grade-d",
        ".telemetry-grade-f",
        ".telemetry-list",
        ".telemetry-btn",
    ] {
        assert!(
            css.contains(selector),
            "web/styles.css missing telemetry style selector '{selector}'"
        );
    }
}

#[test]
fn test_i18n_telemetry_and_global_en_th_exact_parity() {
    let i18n_js = web_file("i18n.js");
    let index_html = web_file("index.html");
    let telemetry_js = web_file("studio_telemetry.js");

    let en_keys = parse_dict_keys(extract_dict_section(&i18n_js, "en"));
    let th_keys = parse_dict_keys(extract_dict_section(&i18n_js, "th"));

    // 1. Overall 100% EN <-> TH key parity
    let only_en: Vec<&str> = en_keys.difference(&th_keys).map(String::as_str).collect();
    let only_th: Vec<&str> = th_keys.difference(&en_keys).map(String::as_str).collect();
    assert!(
        only_en.is_empty(),
        "keys present in DICT.en but missing from DICT.th: {only_en:#?}"
    );
    assert!(
        only_th.is_empty(),
        "keys present in DICT.th but missing from DICT.en: {only_th:#?}"
    );

    // 2. Telemetry-specific EN <-> TH key parity
    let en_tel: BTreeSet<&str> = en_keys
        .iter()
        .filter(|k| k.starts_with("telemetry_"))
        .map(String::as_str)
        .collect();
    let th_tel: BTreeSet<&str> = th_keys
        .iter()
        .filter(|k| k.starts_with("telemetry_"))
        .map(String::as_str)
        .collect();
    assert!(
        en_tel.len() >= 25,
        "expected >= 25 telemetry_* keys in DICT.en, found {}",
        en_tel.len()
    );
    assert_eq!(
        en_tel, th_tel,
        "telemetry_* keys must match 100% between DICT.en and DICT.th"
    );

    // 3. Every telemetry_* key referenced in index.html & studio_telemetry.js exists in BOTH dicts
    let used_re = Regex::new(r#"['"](telemetry_[a-z0-9_]+)['"]"#).expect("compile telemetry key re");
    let mut referenced = BTreeSet::new();
    for cap in used_re.captures_iter(&index_html) {
        referenced.insert(cap[1].to_string());
    }
    for cap in used_re.captures_iter(&telemetry_js) {
        referenced.insert(cap[1].to_string());
    }
    assert!(
        !referenced.is_empty(),
        "expected telemetry_* i18n keys referenced in index.html and studio_telemetry.js"
    );

    for key in &referenced {
        assert!(
            en_keys.contains(key),
            "referenced telemetry key '{key}' missing from DICT.en"
        );
        assert!(
            th_keys.contains(key),
            "referenced telemetry key '{key}' missing from DICT.th"
        );
    }
}
