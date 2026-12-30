use crate::brand::{agent_display_name, APP_NAME, VERSION};
use crate::collect::{list_session_files, read_jsonl_records};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::profile::{build_recommendations, load_or_compute_profile};
use crate::types::Recommendation;
use anyhow::Result;
use chrono::{DateTime, Local};
use std::collections::{HashMap, HashSet};
use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::SystemTime;

const INDEX_HTML: &str = include_str!("../web/index.html");
const STYLES_CSS: &str = include_str!("../web/styles.css");
const I18N_JS: &str = include_str!("../web/i18n.js");
const FACTORY3D_JS: &str = include_str!("../web/factory3d.js");
const STUDIO_HF_JS: &str = include_str!("../web/studio_hf.js");
const STUDIO_BRAIN_JS: &str = include_str!("../web/studio_brain.js");
const STUDIO_DATA_JS: &str = include_str!("../web/studio_data.js");
const STUDIO_TRAIN_DEPLOY_JS: &str = include_str!("../web/studio_train_deploy.js");
const STUDIO_GOVERNANCE_JS: &str = include_str!("../web/studio_governance.js");
const STUDIO_BEYOND_PAPER_JS: &str = include_str!("../web/studio_beyond_paper.js");
const STUDIO_TELEMETRY_JS: &str = include_str!("../web/studio_telemetry.js");

const PAINTS: [&str; 8] = [
    "#2f7d6b", "#2b5fa8", "#a63f2b", "#6a5a9c", "#b07a1e", "#1f7f8c", "#8a3f6b", "#55626e",
];
const CRATE_COLOR: &str = "#c9a063";
const HF_GOLD: &str = "#ff9d00";
const HF_YELLOW: &str = "#ffd21e";
const SERVE_CYAN: &str = "#0284c7";
const BRAIN_VIOLET: &str = "#7c3aed";
const BRAIN_INDIGO: &str = "#6366f1";
const BRAIN_GLOW: &str = "#a78bfa";

/// Escape HTML special characters (`&`, `<`, `>`, `"`, `'`) to prevent XSS.
pub fn html_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#x27;"),
            _ => out.push(ch),
        }
    }
    out
}

/// Escape a string for safe interpolation inside a JS string literal embedded
/// within an HTML `<script>` element (prevents quote breakout, newline injection,
/// and `</script>` tag breakout).
pub fn js_string_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    for ch in s.chars() {
        match ch {
            '\\' => out.push_str("\\\\"),
            '"' => out.push_str("\\\""),
            '\'' => out.push_str("\\'"),
            '`' => out.push_str("\\u0060"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '/' => out.push_str("\\/"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            c if c.is_ascii_control() => {
                let _ = write!(out, "\\u{:04x}", u32::from(c));
            }
            _ => out.push(ch),
        }
    }
    out
}

/// Escape a serialized JSON string for safe embedding inside an HTML `<script>` element.
/// Neutralizes `<` (`\u003c`), `>` (`\u003e`), `&` (`\u0026`), and Unicode line/paragraph
/// separators (`\u{2028}` -> `\u2028`, `\u{2029}` -> `\u2029`) while preserving valid JSON
/// that parses back to the identical value.
pub fn escape_json_for_script(json: &str) -> String {
    let mut out = String::with_capacity(json.len());
    for ch in json.chars() {
        match ch {
            '<' => out.push_str("\\u003c"),
            '>' => out.push_str("\\u003e"),
            '&' => out.push_str("\\u0026"),
            '\u{2028}' => out.push_str("\\u2028"),
            '\u{2029}' => out.push_str("\\u2029"),
            _ => out.push(ch),
        }
    }
    out
}

/// Neutralize any case-insensitive `</tag` sequence inside an embedded raw-text HTML
/// element (`<script>` or `<style>`) by escaping `/` as `\/`, preventing premature tag
/// breakout by the HTML parser.
fn escape_closing_tag(content: &str, needle_lower: &[u8]) -> String {
    let bytes = content.as_bytes();
    if bytes.len() < needle_lower.len() || needle_lower.len() < 2 {
        return content.to_string();
    }
    let mut out = String::with_capacity(content.len());
    let mut last = 0;
    let mut i = 0;
    while i + needle_lower.len() <= bytes.len() {
        if bytes[i] == needle_lower[0]
            && bytes[i..i + needle_lower.len()].eq_ignore_ascii_case(needle_lower)
        {
            out.push_str(&content[last..i]);
            out.push_str("<\\/");
            last = i + 2;
            i += needle_lower.len();
        } else {
            i += 1;
        }
    }
    out.push_str(&content[last..]);
    out
}

fn sanitize_inline_script(js: &str) -> String {
    let no_script_close = escape_closing_tag(js, b"</script");
    escape_closing_tag(&no_script_close, b"</style")
        .replace("<!--", "\\u003c!--")
        .replace("-->", "--\\u003e")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

fn format_num(n: usize) -> String {
    let s = n.to_string();
    let bytes = s.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len + len / 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 && (len - i).is_multiple_of(3) {
            out.push(',');
        }
        out.push(b as char);
    }
    out
}

fn count_non_empty_lines(path: &Path) -> usize {
    let Ok(bytes) = fs::read(path) else {
        return 0;
    };
    bytes
        .split(|&b| b == b'\n')
        .filter(|line| line.iter().any(|b| !b.is_ascii_whitespace()))
        .count()
}

struct Cube<'a> {
    x: f64,
    y: f64,
    w: f64,
    d: f64,
    h: f64,
    z: f64,
    color: &'a str,
    cls: &'a str,
}

fn push_cube(out: &mut String, cube: Cube<'_>) {
    let Cube {
        x,
        y,
        w,
        d,
        h,
        z,
        color,
        cls,
    } = cube;
    let cls_sep = if cls.is_empty() { "" } else { " " };
    let _ = write!(
        out,
        "<div class=\"cube{cls_sep}{cls}\" style=\"--x:{x:.0}px;--y:{y:.0}px;--w:{w:.0}px;--d:{d:.0}px;--h:{h:.0}px;--z:{z:.0}px;--c:{color}\"><i class=\"t\"></i><i class=\"f\"></i><i class=\"b\"></i><i class=\"r\"></i><i class=\"l\"></i></div>"
    );
}

fn push_tag(out: &mut String, x: f64, y: f64, z: f64, title: &str, note: &str, color: &str) {
    let _ = write!(
        out,
        "<div class=\"tag\" style=\"--x:{x:.0}px;--y:{y:.0}px;--z:{z:.0}px;--c:{color}\"><b>{}</b>{}</div>",
        html_escape(title),
        html_escape(note)
    );
}

fn push_riders(out: &mut String, x: f64, y: f64, length: f64, seconds: f64, color: &str) {
    for k in 0..3 {
        let delay = -seconds * (k as f64) / 3.0;
        let _ = write!(
            out,
            "<div class=\"rider\" style=\"--x:{x:.0}px;--y:{y:.0}px;--len:{length:.0}px;--t:{seconds:.1}s;--dl:{delay:.1}s\">"
        );
        push_cube(
            out,
            Cube {
                x: 0.0,
                y: 0.0,
                w: 12.0,
                d: 12.0,
                h: 10.0,
                z: 0.0,
                color,
                cls: "",
            },
        );
        out.push_str("</div>");
    }
}

fn push_puff(out: &mut String, x: f64, y: f64, z: f64, delay: &str) {
    let _ = write!(
        out,
        "<div class=\"puff\" style=\"--x:{x:.0}px;--y:{y:.0}px;--z:{z:.0}px;--dl:{delay}\"></div>"
    );
}

fn push_zone(out: &mut String, left: f64, top: f64, width: f64, height: f64) {
    let _ = write!(
        out,
        "<div class=\"zone\" style=\"left:{left:.0}px;top:{top:.0}px;width:{width:.0}px;height:{height:.0}px\"></div>"
    );
}

/// Render the 3D isometric PanyaForge factory floor:
///
/// - Left: AI agent machine cubes, conveyor belts, 3 animated riders each, floating tags
/// - Center: PanyaForge foundry building (hazard roof, 2 chimneys, 3 animated smoke puffs, tag)
/// - Right: Outbound training crate dock, HuggingFace Model Dock, Multi-Platform Serving Bay
///   (vLLM · SGLang · TRT · MLX), and Second Brain Core & MCP Vault Bay.
///
/// Returns `(html, floor_width_px, floor_depth_px)`.
pub fn render_scene(
    agents: &[(String, usize, usize)],
    total: usize,
    pairs_n: usize,
) -> (String, usize, usize) {
    let fallback;
    let list: &[(String, usize, usize)] = if agents.is_empty() {
        fallback = [("nothing collected yet".to_string(), 0, 0)];
        &fallback
    } else {
        agents
    };

    let n = list.len();
    let slot = (560 / n).clamp(72, 96);
    let slot_f = slot as f64;
    let mw = slot_f * 0.62;
    let agent_span = (n * slot) as f64;
    let depth = agent_span.max(260.0);
    let y_offset = 40.0 + (depth - agent_span) / 2.0;

    let fx = 460.0;
    let fw = 190.0;
    let fh = 112.0;
    let cy = 40.0 + depth / 2.0;
    let top = list.iter().map(|a| a.2).max().unwrap_or(0).max(1) as f64;

    let mut out = String::with_capacity(4096 + n * 768);

    // 1. Agent machines + inbound belts + animated riders + non-overlapping floating tags
    for (i, (name, _sessions, msgs)) in list.iter().enumerate() {
        let y = y_offset + (i as f64) * slot_f;
        let color = PAINTS[i % PAINTS.len()];
        let h = 26.0 + 120.0 * ((*msgs as f64).ln_1p() / top.ln_1p());
        let seconds = (9.0 - 5.0 * ((*msgs as f64) / top)).max(2.0);
        let note = format!("{} messages", format_num(*msgs));

        push_cube(
            &mut out,
            Cube {
                x: 40.0,
                y: y + (slot_f - mw) / 2.0,
                w: mw,
                d: mw,
                h,
                z: 0.0,
                color,
                cls: "agent-machine",
            },
        );
        push_cube(
            &mut out,
            Cube {
                x: 40.0 + mw,
                y: y + slot_f / 2.0 - 9.0,
                w: fx - 40.0 - mw,
                d: 18.0,
                h: 8.0,
                z: 0.0,
                color: "var(--belt)",
                cls: "belt",
            },
        );
        push_riders(
            &mut out,
            40.0 + mw / 2.0,
            y + slot_f / 2.0 - 6.0,
            fx - 20.0 - mw / 2.0,
            seconds,
            color,
        );
        // Stagger odd rows along their conveyor belt when multiple agents exist so
        // isometric billboard tags never collide even with 8+ similarly sized agents.
        let (tag_x, tag_z) = if n >= 2 && !i.is_multiple_of(2) {
            (40.0 + mw + 132.0, 26.0)
        } else {
            (40.0 + mw / 2.0, h + 12.0)
        };
        push_tag(
            &mut out,
            tag_x,
            y + slot_f / 2.0,
            tag_z,
            &agent_display_name(name),
            &note,
            color,
        );
    }

    // 2. Central PanyaForge foundry building (hazard roof, 2 chimneys, animated smoke puffs)
    push_cube(
        &mut out,
        Cube {
            x: fx,
            y: 40.0,
            w: fw,
            d: depth,
            h: fh,
            z: 0.0,
            color: "var(--wall)",
            cls: "fac",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: fx - 8.0,
            y: 32.0,
            w: fw + 16.0,
            d: depth + 16.0,
            h: 8.0,
            z: fh,
            color: "var(--hazard)",
            cls: "roof",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: fx + fw - 52.0,
            y: 50.0,
            w: 22.0,
            d: 22.0,
            h: 74.0,
            z: fh + 8.0,
            color: "var(--wall)",
            cls: "chimney",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: fx + fw - 52.0,
            y: 84.0,
            w: 22.0,
            d: 22.0,
            h: 52.0,
            z: fh + 8.0,
            color: "var(--wall)",
            cls: "chimney",
        },
    );
    push_puff(&mut out, fx + fw - 41.0, 61.0, fh + 96.0, "0s");
    push_puff(&mut out, fx + fw - 41.0, 61.0, fh + 96.0, "-2.5s");
    push_puff(&mut out, fx + fw - 41.0, 95.0, fh + 74.0, "-1.2s");
    push_tag(
        &mut out,
        fx + fw / 2.0 - 12.0,
        cy + 12.0,
        fh + 28.0,
        APP_NAME,
        &format!("{} messages stored", format_num(total)),
        "var(--hazard)",
    );

    // 3. Outbound belt & training pairs crate dock
    push_cube(
        &mut out,
        Cube {
            x: fx + fw,
            y: cy - 9.0,
            w: 108.0,
            d: 18.0,
            h: 8.0,
            z: 0.0,
            color: "var(--belt)",
            cls: "belt",
        },
    );
    push_riders(&mut out, fx + fw - 14.0, cy - 6.0, 114.0, 5.0, CRATE_COLOR);
    push_zone(&mut out, fx + fw + 96.0, cy - 52.0, 104.0, 104.0);
    push_cube(
        &mut out,
        Cube {
            x: fx + fw + 108.0,
            y: cy - 38.0,
            w: 34.0,
            d: 34.0,
            h: 28.0,
            z: 0.0,
            color: CRATE_COLOR,
            cls: "crate",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: fx + fw + 108.0,
            y: cy + 4.0,
            w: 34.0,
            d: 34.0,
            h: 28.0,
            z: 0.0,
            color: CRATE_COLOR,
            cls: "crate",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: fx + fw + 148.0,
            y: cy - 18.0,
            w: 34.0,
            d: 34.0,
            h: 28.0,
            z: 0.0,
            color: CRATE_COLOR,
            cls: "crate",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: fx + fw + 116.0,
            y: cy - 18.0,
            w: 34.0,
            d: 34.0,
            h: 28.0,
            z: 28.0,
            color: CRATE_COLOR,
            cls: "crate",
        },
    );
    push_tag(
        &mut out,
        fx + fw + 148.0,
        cy,
        74.0,
        "Training pairs",
        &format!("{} ready", format_num(pairs_n)),
        CRATE_COLOR,
    );

    // 4. Outbound distribution belts connecting Training pairs dock to HF, Serving & Second Brain bays
    let tp_end_x = fx + fw + 200.0;
    let spine_x = tp_end_x + 36.0;
    let dock_x = fx + fw + 300.0;
    let hf_x = dock_x;
    let hf_y = 32.0;
    let hf_belt_y = hf_y + 38.0;
    let srv_x = dock_x;
    let srv_y = (40.0 + depth - 82.0).max(hf_y + 204.0);
    let srv_belt_y = srv_y + 41.0;
    let brain_x = dock_x;
    let brain_y = srv_y + 224.0;
    let brain_belt_y = brain_y + 38.0;

    // Stub belt from Training pairs dock to distribution spine
    push_cube(
        &mut out,
        Cube {
            x: tp_end_x,
            y: cy - 9.0,
            w: spine_x - tp_end_x,
            d: 18.0,
            h: 8.0,
            z: 0.0,
            color: "var(--belt)",
            cls: "belt",
        },
    );
    push_riders(
        &mut out,
        tp_end_x - 6.0,
        cy - 6.0,
        spine_x - tp_end_x + 4.0,
        3.6,
        CRATE_COLOR,
    );
    // North-south distributor rail linking HF Model Dock, Serving Bay, and Second Brain Vault
    let spine_top = (hf_belt_y - 9.0).min(cy - 9.0);
    let spine_bottom = (brain_belt_y + 9.0).max(srv_belt_y + 9.0).max(cy + 9.0);
    push_cube(
        &mut out,
        Cube {
            x: spine_x,
            y: spine_top,
            w: 18.0,
            d: spine_bottom - spine_top,
            h: 8.0,
            z: 0.0,
            color: "var(--belt)",
            cls: "belt",
        },
    );
    // Upper branch belt into HF Model Dock (amber-gold crates)
    push_cube(
        &mut out,
        Cube {
            x: spine_x + 18.0,
            y: hf_belt_y - 9.0,
            w: hf_x - (spine_x + 18.0),
            d: 18.0,
            h: 8.0,
            z: 0.0,
            color: "var(--belt)",
            cls: "belt",
        },
    );
    push_riders(
        &mut out,
        spine_x + 8.0,
        hf_belt_y - 6.0,
        hf_x - spine_x - 10.0,
        4.0,
        HF_GOLD,
    );
    // Middle branch belt into Multi-Platform Serving Bay (cyan crates)
    push_cube(
        &mut out,
        Cube {
            x: spine_x + 18.0,
            y: srv_belt_y - 9.0,
            w: srv_x - (spine_x + 18.0),
            d: 18.0,
            h: 8.0,
            z: 0.0,
            color: "var(--belt)",
            cls: "belt",
        },
    );
    push_riders(
        &mut out,
        spine_x + 8.0,
        srv_belt_y - 6.0,
        srv_x - spine_x - 10.0,
        4.2,
        SERVE_CYAN,
    );
    // South branch belt into Second Brain & MCP Vault (violet memory packets)
    push_cube(
        &mut out,
        Cube {
            x: spine_x + 18.0,
            y: brain_belt_y - 9.0,
            w: brain_x - (spine_x + 18.0),
            d: 18.0,
            h: 8.0,
            z: 0.0,
            color: "var(--belt)",
            cls: "belt",
        },
    );
    push_riders(
        &mut out,
        spine_x + 8.0,
        brain_belt_y - 6.0,
        brain_x - spine_x - 10.0,
        4.4,
        BRAIN_VIOLET,
    );

    // 5. HF Model Dock (north-east bay, accent #ff9d00)
    push_zone(&mut out, hf_x - 10.0, hf_y - 10.0, 114.0, 96.0);
    push_cube(
        &mut out,
        Cube {
            x: hf_x,
            y: hf_y,
            w: 94.0,
            d: 76.0,
            h: 12.0,
            z: 0.0,
            color: "#3b4252",
            cls: "hf-dock",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: hf_x + 8.0,
            y: hf_y + 10.0,
            w: 32.0,
            d: 56.0,
            h: 52.0,
            z: 12.0,
            color: HF_GOLD,
            cls: "hf-hub hf-dock",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: hf_x + 48.0,
            y: hf_y + 10.0,
            w: 38.0,
            d: 24.0,
            h: 38.0,
            z: 12.0,
            color: HF_YELLOW,
            cls: "hf-shard hf-dock",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: hf_x + 48.0,
            y: hf_y + 42.0,
            w: 38.0,
            d: 24.0,
            h: 28.0,
            z: 12.0,
            color: HF_YELLOW,
            cls: "hf-shard hf-dock",
        },
    );
    push_tag(
        &mut out,
        hf_x + 47.0,
        hf_y + 38.0,
        82.0,
        "HF Model Dock",
        "Hub · Safetensors · GGUF",
        HF_GOLD,
    );

    // 6. Multi-Platform Serving Bay (south-east bay: vLLM · SGLang · TRT · MLX)
    push_zone(&mut out, srv_x - 10.0, srv_y - 10.0, 134.0, 102.0);
    push_cube(
        &mut out,
        Cube {
            x: srv_x,
            y: srv_y,
            w: 114.0,
            d: 82.0,
            h: 10.0,
            z: 0.0,
            color: "#2a2e32",
            cls: "serve-bay serving-bay",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: srv_x + 6.0,
            y: srv_y + 8.0,
            w: 22.0,
            d: 66.0,
            h: 56.0,
            z: 10.0,
            color: "#0284c7",
            cls: "serve-node serving-bay",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: srv_x + 33.0,
            y: srv_y + 8.0,
            w: 22.0,
            d: 66.0,
            h: 48.0,
            z: 10.0,
            color: "#7c3aed",
            cls: "serve-node serving-bay",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: srv_x + 60.0,
            y: srv_y + 8.0,
            w: 22.0,
            d: 66.0,
            h: 62.0,
            z: 10.0,
            color: "#16a34a",
            cls: "serve-node serving-bay",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: srv_x + 87.0,
            y: srv_y + 8.0,
            w: 22.0,
            d: 66.0,
            h: 44.0,
            z: 10.0,
            color: "#e11d48",
            cls: "serve-node serving-bay",
        },
    );
    push_tag(
        &mut out,
        srv_x + 57.0,
        srv_y + 41.0,
        88.0,
        "Serving Bay",
        "vLLM · SGLang · TRT · MLX",
        SERVE_CYAN,
    );

    // 7. Second Brain Core & MCP Vault Bay (south-east bay, glowing violet/indigo)
    push_zone(&mut out, brain_x - 10.0, brain_y - 10.0, 114.0, 96.0);
    push_cube(
        &mut out,
        Cube {
            x: brain_x,
            y: brain_y,
            w: 94.0,
            d: 76.0,
            h: 12.0,
            z: 0.0,
            color: "#1e1b4b",
            cls: "brain-vault",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: brain_x + 6.0,
            y: brain_y + 12.0,
            w: 16.0,
            d: 52.0,
            h: 36.0,
            z: 12.0,
            color: BRAIN_INDIGO,
            cls: "brain-shard",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: brain_x + 28.0,
            y: brain_y + 16.0,
            w: 38.0,
            d: 44.0,
            h: 52.0,
            z: 12.0,
            color: BRAIN_VIOLET,
            cls: "brain-core",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: brain_x + 36.0,
            y: brain_y + 24.0,
            w: 22.0,
            d: 28.0,
            h: 14.0,
            z: 64.0,
            color: BRAIN_GLOW,
            cls: "brain-core",
        },
    );
    push_cube(
        &mut out,
        Cube {
            x: brain_x + 72.0,
            y: brain_y + 12.0,
            w: 16.0,
            d: 52.0,
            h: 36.0,
            z: 12.0,
            color: BRAIN_INDIGO,
            cls: "brain-shard",
        },
    );
    push_tag(
        &mut out,
        brain_x + 47.0,
        brain_y + 38.0,
        86.0,
        "Second Brain · MCP",
        "FTS5 · Vectors · Memory",
        BRAIN_VIOLET,
    );

    let gw = (srv_x + 154.0).round() as usize;
    let floor_bottom = (40.0 + depth).max(brain_y + 102.0);
    let gd = (floor_bottom + 40.0).round() as usize;

    (out, gw, gd)
}

fn status_meta(status: &str) -> (&'static str, &'static str, &'static str) {
    match status {
        "ready" => ("ready", "Ready now", "พร้อมใช้งานแล้ว"),
        "prep" => ("prep", "Needs preparation", "ต้องเตรียมข้อมูลก่อน"),
        "more" => ("more", "Needs more examples", "ต้องการข้อมูลเพิ่ม"),
        "missing" => ("missing", "Not collected yet", "ยังไม่มีข้อมูล"),
        "no" => ("no", "Not recommended", "ไม่แนะนำ"),
        _ => ("more", "Needs more examples", "ต้องการข้อมูลเพิ่ม"),
    }
}

/// Render recommendation cards with progress meters, status chips, bilingual `data-en` / `data-th`
/// spans, model labels, and direct HuggingFace Download + Fine-Tune action buttons.
pub fn render_recommendations_html(recs: &[Recommendation]) -> String {
    let mut out = String::with_capacity(recs.len() * 640);

    for rec in recs {
        let (status_cls, status_en, status_th) = status_meta(&rec.status);
        let meter_html = if rec.target > 0 {
            let pct = ((rec.have as f64 / rec.target as f64) * 100.0)
                .clamp(0.0, 100.0)
                .round() as usize;
            let have_s = format_num(rec.have);
            let target_s = format_num(rec.target);
            let (cnt_en, cnt_th) = if rec.have >= rec.target {
                (
                    format!("{have_s} examples; {target_s} is enough"),
                    format!("มี {have_s} ตัวอย่าง (เป้าหมาย {target_s} เพียงพอแล้ว)"),
                )
            } else {
                (
                    format!("{have_s} of {target_s} examples"),
                    format!("มี {have_s} จาก {target_s} ตัวอย่าง"),
                )
            };
            format!(
                "<div class=\"meter\"><i style=\"width:{pct}%\"></i></div><p class=\"cnt\"><span data-en=\"{}\" data-th=\"{}\">{}</span></p>",
                html_escape(&cnt_en),
                html_escape(&cnt_th),
                html_escape(&cnt_en)
            )
        } else if rec.have > 0 {
            let have_s = format_num(rec.have);
            let cnt_en = format!("{have_s} messages to search");
            let cnt_th = format!("มี {have_s} ข้อความพร้อมค้นหา");
            format!(
                "<p class=\"cnt\"><span data-en=\"{}\" data-th=\"{}\">{}</span></p>",
                html_escape(&cnt_en),
                html_escape(&cnt_th),
                html_escape(&cnt_en)
            )
        } else {
            String::new()
        };

        let escaped_repo = html_escape(&rec.hf_repo_id);
        let escaped_paradigm = html_escape(&rec.paradigm);
        let escaped_model = html_escape(&rec.model_label);
        let escaped_quant = html_escape(&rec.hf_quant_hint);

        let model_block = if !rec.hf_repo_id.is_empty() {
            let quant_span = if rec.hf_quant_hint.is_empty() {
                String::new()
            } else {
                format!(" <span class=\"quant\">{escaped_quant}</span>")
            };
            format!(
                "<p class=\"model\"><strong>{escaped_model}</strong> <code>{escaped_repo}</code>{quant_span}</p>\
                 <div class=\"rec-actions\">\
                   <button type=\"button\" class=\"btn btn-hf\" data-hf-download=\"{escaped_repo}\" data-i18n=\"btn_download_hf\">Download from HuggingFace</button>\
                   <button type=\"button\" class=\"btn btn-ft\" data-ft-paradigm=\"{escaped_paradigm}\" data-ft-model=\"{escaped_repo}\" data-i18n=\"btn_finetune\">Fine-Tune</button>\
                 </div>"
            )
        } else if !rec.model_label.is_empty() {
            format!("<p class=\"model\">{escaped_model}</p>")
        } else {
            String::new()
        };

        let _ = write!(
            out,
            "<li class=\"rec s-{status_cls}\" data-rec-id=\"{}\">\
               <div>\
                 <h3><span data-en=\"{}\" data-th=\"{}\">{}</span></h3>\
                 <p><span data-en=\"{}\" data-th=\"{}\">{}</span></p>\
                 <p class=\"next\"><span data-en=\"{}\" data-th=\"{}\">{}</span></p>\
               </div>\
               <div>\
                 <span class=\"chip\" data-en=\"{status_en}\" data-th=\"{status_th}\">{status_en}</span>\
                 {meter_html}\
                 {model_block}\
               </div>\
             </li>",
            html_escape(&rec.id),
            html_escape(&rec.title_en),
            html_escape(&rec.title_th),
            html_escape(&rec.title_en),
            html_escape(&rec.what_en),
            html_escape(&rec.what_th),
            html_escape(&rec.what_en),
            html_escape(&rec.next_en),
            html_escape(&rec.next_th),
            html_escape(&rec.next_en),
        );
    }

    out
}

fn render_more_sources_html(have: &HashSet<String>) -> String {
    let tips: [(&str, &str); 3] = [
        (
            "chatgpt",
            "<li><b>ChatGPT:</b> <span data-en=\"Ask for your data export in ChatGPT settings, then run\" data-th=\"ขอส่งออกข้อมูลในการตั้งค่า ChatGPT แล้วรัน\">Ask for your data export in ChatGPT settings, then run</span> <code>panyaforge import export.zip</code></li>",
        ),
        (
            "claude-chat",
            "<li><b>Claude chat:</b> <span data-en=\"Export your data in Claude settings, then run\" data-th=\"ส่งออกข้อมูลในการตั้งค่า Claude แล้วรัน\">Export your data in Claude settings, then run</span> <code>panyaforge import conversations.json</code></li>",
        ),
        (
            "grok",
            "<li><b>Grok, Cowork &amp; MCP:</b> <span data-en=\"Connect PanyaForge as an MCP server and ask agents to save answers with\" data-th=\"เชื่อมต่อ PanyaForge เป็น MCP server แล้วให้เอเจนต์บันทึกคำตอบด้วย\">Connect PanyaForge as an MCP server and ask agents to save answers with</span> <code>factory_log</code></li>",
        ),
    ];

    let mut out = String::new();
    for (key, html) in tips {
        if !have.contains(key) {
            out.push_str(html);
        }
    }
    if out.is_empty() {
        out.push_str(
            "<li><span data-en=\"Every agent PanyaForge knows about is already sending conversations in.\" data-th=\"เอเจนต์หลักทุกตัวที่ PanyaForge รู้จักกำลังส่งบทสนทนาเข้าสู่ PanyaForge แล้ว\">Every agent PanyaForge knows about is already sending conversations in.</span></li>",
        );
    }
    out
}

fn is_pos_inside_tag(template: &str, pos: usize, tag_name: &str) -> bool {
    let before_lower = template[..pos].to_ascii_lowercase();
    let tag_lower = tag_name.to_ascii_lowercase();
    let open_pat = format!("<{tag_lower}");
    let close_pat = format!("</{tag_lower}");
    let Some(last_open) = before_lower.rfind(&open_pat) else {
        return false;
    };
    let after_open = &before_lower[last_open + open_pat.len()..];
    let valid_boundary = after_open
        .chars()
        .next()
        .is_some_and(|c| c == '>' || c.is_ascii_whitespace());
    if !valid_boundary {
        return false;
    }
    after_open.contains('>') && !after_open.contains(&close_pat)
}

fn is_inside_tag(template: &str, token: &str, tag_name: &str) -> bool {
    template
        .find(token)
        .is_some_and(|pos| is_pos_inside_tag(template, pos, tag_name))
}

/// Single-pass exact template placeholder substitution so user data containing `__TOKEN__`
/// is never re-scanned or double-substituted. Placeholders matching `script_overrides`
/// automatically use their JS-safe replacement when the occurrence sits inside a `<script>`
/// block (e.g. `__APP_VERSION__` in `window.__PF_VERSION__ = "__APP_VERSION__";`).
fn render_template(
    template: &str,
    replacements: &[(&str, &str)],
    script_overrides: &[(&str, &str)],
) -> String {
    let mut out = String::with_capacity(template.len() + 32_768);
    let bytes = template.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        if bytes[i] == b'_' && i + 1 < bytes.len() && bytes[i + 1] == b'_' {
            let rest = &template[i..];
            if let Some(&(key, val)) = replacements.iter().find(|&&(k, _)| rest.starts_with(k)) {
                let effective = script_overrides
                    .iter()
                    .find(|&&(k, _)| k == key)
                    .filter(|_| is_pos_inside_tag(template, i, "script"))
                    .map_or(val, |&(_, v)| v);
                out.push_str(effective);
                i += key.len();
                continue;
            }
        }
        let ch = template[i..].chars().next().unwrap();
        out.push(ch);
        i += ch.len_utf8();
    }

    out
}

fn combined_scripts(wrapped_in_script_tag: bool) -> String {
    let scripts = [
        I18N_JS,
        FACTORY3D_JS,
        STUDIO_HF_JS,
        STUDIO_BRAIN_JS,
        STUDIO_DATA_JS,
        STUDIO_TRAIN_DEPLOY_JS,
        STUDIO_GOVERNANCE_JS,
        STUDIO_BEYOND_PAPER_JS,
        STUDIO_TELEMETRY_JS,
    ];
    if wrapped_in_script_tag {
        let mut out = String::new();
        for (idx, js) in scripts.iter().enumerate() {
            if idx > 0 {
                out.push_str("\n;\n");
            }
            out.push_str(&sanitize_inline_script(js));
        }
        out
    } else {
        let mut out = String::new();
        for js in scripts {
            out.push_str("<script>\n");
            out.push_str(&sanitize_inline_script(js));
            out.push_str("\n</script>\n");
        }
        out
    }
}

fn combined_styles(wrapped_in_style_tag: bool) -> String {
    let css = escape_closing_tag(STYLES_CSS, b"</style");
    if wrapped_in_style_tag {
        css
    } else {
        format!("<style>\n{css}\n</style>")
    }
}

/// Render the complete PanyaForge HTML dashboard / live Studio page.
pub fn render_dashboard_html(paths: &StorePaths, live_mode: bool) -> Result<String> {
    let files = list_session_files(paths);
    let mut per_agent: HashMap<String, (usize, usize)> = HashMap::new();

    for file in &files {
        let source = file
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("unknown")
            .to_string();
        let msg_count = count_non_empty_lines(file);
        let entry = per_agent.entry(source).or_insert((0, 0));
        entry.0 += 1;
        entry.1 += msg_count;
    }

    let mut agents: Vec<(String, usize, usize)> = per_agent
        .iter()
        .map(|(k, &(s, m))| (k.clone(), s, m))
        .collect();
    agents.sort_by(|a, b| b.2.cmp(&a.2).then_with(|| a.0.cmp(&b.0)));

    let paint_map: HashMap<&str, &str> = agents
        .iter()
        .enumerate()
        .map(|(i, (name, _, _))| (name.as_str(), PAINTS[i % PAINTS.len()]))
        .collect();

    let total_messages: usize = agents.iter().map(|a| a.2).sum();
    let top_messages: usize = agents.iter().map(|a| a.2).max().unwrap_or(0).max(1);

    let mut sources_html = String::new();
    for (name, sess_n, msg_n) in &agents {
        let color = paint_map.get(name.as_str()).copied().unwrap_or(PAINTS[0]);
        let width_pct = 100.0 * (*msg_n as f64) / (top_messages as f64);
        let _ = write!(
            sources_html,
            "<tr style=\"--c:{color}\"><td class=\"a\"><i></i>{}</td><td class=\"n\">{}</td><td class=\"n\">{}</td><td class=\"bar\"><i style=\"width:{width_pct:.1}%\"></i></td></tr>",
            html_escape(&agent_display_name(name)),
            format_num(*sess_n),
            format_num(*msg_n),
        );
    }
    if sources_html.is_empty() {
        sources_html.push_str(
            "<tr><td colspan=\"4\"><span data-en=\"Nothing collected yet. Run: panyaforge collect\" data-th=\"ยังไม่ได้เก็บข้อมูล รันคำสั่ง: panyaforge collect\">Nothing collected yet. Run: panyaforge collect</span></td></tr>",
        );
    }

    let mut recent_html = String::new();
    for file in files.iter().take(25) {
        let source = file
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        let color = paint_map.get(source).copied().unwrap_or(PAINTS[0]);

        let records = read_jsonl_records(file);
        let first_prompt = records
            .iter()
            .find(|r| r.role == "user" && !r.text.trim().is_empty())
            .map_or("(no prompt)", |r| r.text.as_str());
        let collapsed = first_prompt
            .split_whitespace()
            .collect::<Vec<_>>()
            .join(" ");
        let snippet = truncate_chars(
            if collapsed.is_empty() {
                "(no prompt)"
            } else {
                &collapsed
            },
            160,
        );

        let mtime = fs::metadata(file)
            .and_then(|m| m.modified())
            .unwrap_or(SystemTime::UNIX_EPOCH);
        let epoch_secs = mtime
            .duration_since(SystemTime::UNIX_EPOCH)
            .map_or(0, |d| d.as_secs());
        let ts_local = DateTime::<Local>::from(mtime)
            .format("%Y-%m-%d %H:%M")
            .to_string();

        let _ = write!(
            recent_html,
            "<tr style=\"--c:{color}\"><td class=\"t\" data-t=\"{epoch_secs}\">{ts_local}</td><td class=\"a\"><i></i>{}</td><td class=\"q\">{}</td></tr>",
            html_escape(&agent_display_name(source)),
            html_escape(&snippet),
        );
    }
    if recent_html.is_empty() {
        recent_html.push_str(
            "<tr><td colspan=\"3\"><span data-en=\"No conversations yet.\" data-th=\"ยังไม่มีประวัติการสนทนา\">No conversations yet.</span></td></tr>",
        );
    }

    let counts = load_or_compute_profile(paths)?;
    let legacy_train_lines = count_non_empty_lines(&paths.root.join("train.jsonl"));
    let pairs_n = legacy_train_lines.max(counts.total_pairs);

    let recs = build_recommendations(&counts);
    let recs_html = render_recommendations_html(&recs);

    let have_sources: HashSet<String> = per_agent.keys().cloned().collect();
    let more_html = render_more_sources_html(&have_sources);

    let (scene_html, gw, gd) = render_scene(&agents, total_messages, pairs_n);
    let sh = (((gw + gd) as f64) * 0.38 + 156.0).round() as usize;
    let fit = (((gw + gd) as f64) * 0.72).round() as usize;

    let ocr_line = match (counts.ocr_pairs > 0, counts.asr_pairs > 0) {
        (true, true) => {
            let o = format_num(counts.ocr_pairs);
            let a = format_num(counts.asr_pairs);
            let en = format!(" It also indexes {o} OCR image pairs and {a} ASR audio clips.");
            let th = format!(" รวมถึงภาพเอกสาร OCR {o} คู่ และไฟล์เสียง ASR {a} คู่");
            format!(
                "<span data-en=\"{}\" data-th=\"{}\">{}</span>",
                html_escape(&en),
                html_escape(&th),
                html_escape(&en)
            )
        }
        (true, false) => {
            let o = format_num(counts.ocr_pairs);
            let en = format!(" It also indexes {o} images with their correct text for OCR training.");
            let th = format!(" รวมถึงภาพเอกสารพร้อมข้อความเฉลย {o} คู่สำหรับฝึก OCR");
            format!(
                "<span data-en=\"{}\" data-th=\"{}\">{}</span>",
                html_escape(&en),
                html_escape(&th),
                html_escape(&en)
            )
        }
        (false, true) => {
            let a = format_num(counts.asr_pairs);
            let en = format!(" It also indexes {a} audio clips with transcripts for ASR training.");
            let th = format!(" รวมถึงไฟล์เสียงพร้อมข้อความถอดเสียง {a} คู่สำหรับฝึก ASR");
            format!(
                "<span data-en=\"{}\" data-th=\"{}\">{}</span>",
                html_escape(&en),
                html_escape(&th),
                html_escape(&en)
            )
        }
        (false, false) => String::new(),
    };

    let n_sources = per_agent.len();
    let nsources_label = if n_sources == 1 {
        "1 AI agent".to_string()
    } else {
        format!("{} AI agents", format_num(n_sources))
    };

    let now_str = Local::now().format("%Y-%m-%d %H:%M").to_string();
    let version_html = html_escape(VERSION);
    let version_js = js_string_escape(VERSION);
    let live_mode_str = if live_mode { "true" } else { "false" };
    let sessions_str = format_num(files.len());
    let messages_str = format_num(total_messages);
    let pairs_str = format_num(pairs_n);
    let raw_store = paths.root.display().to_string();
    let store_html = html_escape(&raw_store);
    let store_js = js_string_escape(&raw_store);
    let gw_str = gw.to_string();
    let gd_str = gd.to_string();
    let sh_str = sh.to_string();
    let fit_str = fit.to_string();

    let styles_val = combined_styles(is_inside_tag(INDEX_HTML, "__STYLES__", "style"));
    let scripts_val = combined_scripts(is_inside_tag(INDEX_HTML, "__SCRIPTS__", "script"));

    let replacements: [(&str, &str); 20] = [
        ("__STYLES__", &styles_val),
        ("__SCRIPTS__", &scripts_val),
        ("__NOW__", &now_str),
        ("__APP_VERSION__", &version_html),
        ("__LIVE_MODE__", live_mode_str),
        ("__SESSIONS__", &sessions_str),
        ("__MESSAGES__", &messages_str),
        ("__PAIRS__", &pairs_str),
        ("__NSOURCES__", &nsources_label),
        ("__STORE__", &store_html),
        ("__OCRLINE__", &ocr_line),
        ("__SCENE__", &scene_html),
        ("__GW__", &gw_str),
        ("__GD__", &gd_str),
        ("__SH__", &sh_str),
        ("__FIT__", &fit_str),
        ("__RECS__", &recs_html),
        ("__MORE__", &more_html),
        ("__SOURCES__", &sources_html),
        ("__RECENT__", &recent_html),
    ];
    let script_overrides: [(&str, &str); 2] = [
        ("__APP_VERSION__", &version_js),
        ("__STORE__", &store_js),
    ];

    Ok(render_template(INDEX_HTML, &replacements, &script_overrides))
}

/// Write the static dashboard atomically to `paths.index_html` and return its path.
pub fn write_static_dashboard(paths: &StorePaths) -> Result<PathBuf> {
    let html = render_dashboard_html(paths, false)?;
    atomic_write(&paths.index_html, html.as_bytes())?;
    Ok(paths.index_html.clone())
}

/// Render the live Studio application HTML (for the local Axum HTTP server),
/// falling back to a safe HTML error page if rendering fails.
pub fn render_live_app(paths: &StorePaths) -> String {
    match render_dashboard_html(paths, true) {
        Ok(html) => html,
        Err(err) => {
            let safe_err = html_escape(&err.to_string());
            format!(
                "<!doctype html><html lang=\"en\"><meta charset=\"utf-8\">\
                 <title>{APP_NAME} — Error</title>\
                 <body style=\"font-family:system-ui,sans-serif;padding:32px;max-width:720px;margin:0 auto\">\
                 <h1>{APP_NAME}</h1>\
                 <p>Unable to render dashboard: <code>{safe_err}</code></p>\
                 </body></html>"
            )
        }
    }
}

/// Rebuild the static dashboard and optionally open it in the default browser
/// (respecting `PANYAFORGE_NO_OPEN` / `DATA_FACTORY_NO_OPEN`).
pub fn show_dashboard(paths: &StorePaths, open_browser: bool) -> Result<String> {
    let page = write_static_dashboard(paths)?;
    if open_browser && !StorePaths::should_suppress_browser_open() {
        if let Err(err) = open::that_detached(&page) {
            eprintln!("warning: could not open browser for {}: {err}", page.display());
        }
    }
    Ok(format!("PanyaForge page: {}", page.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::collect::save_session;
    use crate::types::{MessageRecord, ProfileStats};
    use tempfile::tempdir;

    #[test]
    fn test_html_escape() {
        assert_eq!(
            html_escape(r#"<script>alert("x" & 'y')</script>"#),
            "&lt;script&gt;alert(&quot;x&quot; &amp; &#x27;y&#x27;)&lt;/script&gt;"
        );
        assert_eq!(html_escape("สวัสดี ปัญญาForge"), "สวัสดี ปัญญาForge");
        assert_eq!(html_escape(""), "");
    }

    #[test]
    fn test_render_scene_has_foundry_docks_and_escapes_xss() {
        let agents = vec![
            ("claude-code".to_string(), 12, 420),
            ("codex".to_string(), 8, 210),
            ("<script>alert(1)</script>".to_string(), 1, 5),
        ];
        let (html, gw, gd) = render_scene(&agents, 635, 190);
        assert!(gw >= 900);
        assert!(gd >= 250);
        assert!(html.contains("PanyaForge"));
        assert!(html.contains("635 messages stored"));
        assert!(html.contains("Training pairs"));
        assert!(html.contains("190 ready"));
        assert!(html.contains("HF Model Dock"));
        assert!(html.contains("Serving Bay"));
        assert!(html.contains("vLLM · SGLang · TRT · MLX"));
        assert!(html.contains("Second Brain · MCP"));
        assert!(html.contains("FTS5 · Vectors · Memory"));
        assert!(html.contains("class=\"puff\""));
        assert!(html.contains("class=\"rider\""));
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));

        let (empty_html, egw, egd) = render_scene(&[], 0, 0);
        assert!(egw >= 900 && egd >= 250);
        assert!(empty_html.contains("nothing collected yet"));
    }

    #[test]
    fn test_render_scene_tags_non_overlapping_for_1_and_8_agents() {
        let rx = 58.0_f64.to_radians();
        let rz = 40.0_f64.to_radians();

        let assert_no_tag_collisions = |agents: &[(String, usize, usize)], label: &str| {
            let total: usize = agents.iter().map(|a| a.2).sum();
            let (html, gw, gd) = render_scene(agents, total, total / 2);
            assert!(gw >= 1000 && gd >= 350, "{label}: unexpected floor {gw}x{gd}");
            assert!(html.contains("--c:#ff9d00"), "{label}: missing HF accent #ff9d00");
            assert!(html.contains("HF Model Dock"), "{label}: missing HF Model Dock");
            assert!(html.contains("Serving Bay"), "{label}: missing Serving Bay");
            assert!(
                html.contains("vLLM · SGLang · TRT · MLX"),
                "{label}: missing Serving Bay engines"
            );
            assert!(
                html.contains("--c:#7c3aed"),
                "{label}: missing Second Brain accent #7c3aed"
            );
            assert!(
                html.contains("Second Brain · MCP"),
                "{label}: missing Second Brain · MCP tag"
            );
            assert!(html.contains("class=\"cube chimney\""), "{label}: missing smokestacks");
            assert!(html.contains("class=\"puff\""), "{label}: missing smoke puffs");
            assert!(
                html.contains("class=\"cube hf-dock\""),
                "{label}: missing HF dock plinth"
            );
            assert!(
                html.contains("class=\"cube hf-hub hf-dock\""),
                "{label}: missing HF hub cube"
            );
            assert!(
                html.contains("class=\"cube hf-shard hf-dock\""),
                "{label}: missing HF shard cubes"
            );
            assert!(
                html.contains("class=\"cube serve-bay serving-bay\""),
                "{label}: missing serving bay plinth"
            );
            assert!(
                html.contains("class=\"cube serve-node serving-bay\""),
                "{label}: missing serving bay racks"
            );
            assert!(
                html.contains("class=\"cube brain-vault\""),
                "{label}: missing Second Brain vault base"
            );
            assert!(
                html.contains("class=\"cube brain-core\""),
                "{label}: missing Second Brain neural core"
            );
            assert!(
                html.contains("class=\"cube brain-shard\""),
                "{label}: missing Second Brain shard pillars"
            );

            let mut boxes: Vec<(String, f64, f64, f64, f64)> = Vec::new();
            for chunk in html.split("<div class=\"tag\" style=\"").skip(1) {
                let (style, rest) = chunk.split_once("\">").unwrap();
                let mut x = 0.0_f64;
                let mut y = 0.0_f64;
                let mut z = 0.0_f64;
                for part in style.split(';') {
                    if let Some(v) = part.strip_prefix("--x:").and_then(|s| s.strip_suffix("px")) {
                        x = v.parse().unwrap();
                    } else if let Some(v) =
                        part.strip_prefix("--y:").and_then(|s| s.strip_suffix("px"))
                    {
                        y = v.parse().unwrap();
                    } else if let Some(v) =
                        part.strip_prefix("--z:").and_then(|s| s.strip_suffix("px"))
                    {
                        z = v.parse().unwrap();
                    }
                }
                let title = rest
                    .strip_prefix("<b>")
                    .and_then(|s| s.split_once("</b>"))
                    .map_or("", |(t, _)| t);
                let tag_w = match title {
                    "Second Brain · MCP" => 190.0,
                    "Serving Bay" => 180.0,
                    "HF Model Dock" => 170.0,
                    APP_NAME => 160.0,
                    _ => 130.0,
                };
                let tag_h = 46.0;
                let x1 = x * rz.cos() - y * rz.sin();
                let y1 = x * rz.sin() + y * rz.cos();
                let sx = x1;
                let sy = y1 * rx.cos() - z * rx.sin();
                boxes.push((
                    title.to_string(),
                    sx - tag_w / 2.0,
                    sy - tag_h,
                    sx + tag_w / 2.0,
                    sy,
                ));
            }

            assert_eq!(
                boxes.len(),
                agents.len().max(1) + 5,
                "{label}: expected all agent + 5 landmark tags"
            );
            for (i, (n1, x1a, y1a, x1b, y1b)) in boxes.iter().enumerate() {
                for (n2, x2a, y2a, x2b, y2b) in &boxes[i + 1..] {
                    let separated = x1a >= x2b || x2a >= x1b || y1a >= y2b || y2a >= y1b;
                    assert!(
                        separated,
                        "{label}: tag '{n1}' ({x1a:.1}..{x1b:.1}, {y1a:.1}..{y1b:.1}) overlaps '{n2}' ({x2a:.1}..{x2b:.1}, {y2a:.1}..{y2b:.1})"
                    );
                }
            }
        };

        let one_agent = vec![("claude-code".to_string(), 14, 620)];
        assert_no_tag_collisions(&one_agent, "1-agent");

        let eight_desc: Vec<(String, usize, usize)> = [
            ("claude-code", 40, 1200),
            ("codex", 25, 840),
            ("gemini", 18, 520),
            ("antigravity", 14, 390),
            ("chatgpt", 12, 260),
            ("claude-chat", 9, 175),
            ("grok", 6, 95),
            ("cursor", 4, 48),
        ]
        .into_iter()
        .map(|(n, s, m)| (n.to_string(), s, m))
        .collect();
        assert_no_tag_collisions(&eight_desc, "8-agents-desc");

        let eight_equal: Vec<(String, usize, usize)> = eight_desc
            .iter()
            .map(|(n, s, _)| (n.clone(), *s, 300))
            .collect();
        assert_no_tag_collisions(&eight_equal, "8-agents-equal");
    }

    #[test]
    fn test_render_scene_second_brain_vault_non_overlapping_for_0_to_12_agents() {
        struct TagBox {
            title: String,
            wx: f64,
            wy: f64,
            sx: f64,
            sy: f64,
            x_min: f64,
            y_min: f64,
            x_max: f64,
            y_max: f64,
        }

        let rx = 58.0_f64.to_radians();
        let rz = 40.0_f64.to_radians();
        let agent_pool = [
            "claude-code",
            "codex",
            "gemini",
            "antigravity",
            "chatgpt",
            "claude-chat",
            "grok",
            "cursor",
            "windsurf",
            "aider",
            "cline",
            "opencode",
        ];

        for count in 0..=12 {
            let desc_agents: Vec<(String, usize, usize)> = agent_pool
                .iter()
                .take(count)
                .enumerate()
                .map(|(i, name)| ((*name).to_string(), 20 - i, 1500_usize.saturating_sub(i * 110)))
                .collect();
            let equal_agents: Vec<(String, usize, usize)> = desc_agents
                .iter()
                .map(|(n, s, _)| (n.clone(), *s, 400))
                .collect();

            for (mode, agents) in [("desc", &desc_agents), ("equal", &equal_agents)] {
                let total: usize = agents.iter().map(|a| a.2).sum();
                let (html, gw, gd) = render_scene(agents, total, total / 2);
                assert!(
                    gw >= 1100 && gd >= 600,
                    "{count}-{mode}: unexpected stage floor {gw}x{gd}"
                );
                assert!(
                    html.contains("Second Brain · MCP"),
                    "{count}-{mode}: missing Second Brain · MCP tag"
                );
                assert!(
                    html.contains("HF Model Dock") && html.contains("Serving Bay"),
                    "{count}-{mode}: missing existing dock labels"
                );

                let mut tags: Vec<TagBox> = Vec::new();
                for chunk in html.split("<div class=\"tag\" style=\"").skip(1) {
                    let (style, rest) = chunk.split_once("\">").unwrap();
                    let mut x = 0.0_f64;
                    let mut y = 0.0_f64;
                    let mut z = 0.0_f64;
                    for part in style.split(';') {
                        if let Some(v) = part.strip_prefix("--x:").and_then(|s| s.strip_suffix("px"))
                        {
                            x = v.parse().unwrap();
                        } else if let Some(v) =
                            part.strip_prefix("--y:").and_then(|s| s.strip_suffix("px"))
                        {
                            y = v.parse().unwrap();
                        } else if let Some(v) =
                            part.strip_prefix("--z:").and_then(|s| s.strip_suffix("px"))
                        {
                            z = v.parse().unwrap();
                        }
                    }
                    let title = rest
                        .strip_prefix("<b>")
                        .and_then(|s| s.split_once("</b>"))
                        .map_or("", |(t, _)| t);
                    let tag_w = match title {
                        "Second Brain · MCP" => 190.0,
                        "Serving Bay" => 180.0,
                        "HF Model Dock" => 170.0,
                        APP_NAME => 160.0,
                        _ => 130.0,
                    };
                    let tag_h = 46.0;
                    let x1 = x * rz.cos() - y * rz.sin();
                    let y1 = x * rz.sin() + y * rz.cos();
                    let sx = x1;
                    let sy = y1 * rx.cos() - z * rx.sin();
                    tags.push(TagBox {
                        title: title.to_string(),
                        wx: x,
                        wy: y,
                        sx,
                        sy,
                        x_min: sx - tag_w / 2.0,
                        y_min: sy - tag_h,
                        x_max: sx + tag_w / 2.0,
                        y_max: sy,
                    });
                }

                assert_eq!(
                    tags.len(),
                    count.max(1) + 5,
                    "{count}-{mode}: expected all agent + 5 landmark tags"
                );

                let brain = tags
                    .iter()
                    .find(|t| t.title == "Second Brain · MCP")
                    .expect("Second Brain · MCP tag present");

                for (i, t1) in tags.iter().enumerate() {
                    if t1.title != brain.title {
                        let world_sep = (t1.wx - brain.wx).hypot(t1.wy - brain.wy);
                        let screen_sep = (t1.sx - brain.sx).hypot(t1.sy - brain.sy);
                        assert!(
                            world_sep >= 140.0 && screen_sep >= 140.0,
                            "{count}-{mode}: Second Brain · MCP too close to '{}' (world={world_sep:.1}px, screen={screen_sep:.1}px)",
                            t1.title
                        );
                    }
                    for t2 in &tags[i + 1..] {
                        let separated = t1.x_min >= t2.x_max
                            || t2.x_min >= t1.x_max
                            || t1.y_min >= t2.y_max
                            || t2.y_min >= t1.y_max;
                        assert!(
                            separated,
                            "{count}-{mode}: tag '{}' ({:.1}..{:.1}, {:.1}..{:.1}) overlaps '{}' ({:.1}..{:.1}, {:.1}..{:.1})",
                            t1.title,
                            t1.x_min,
                            t1.x_max,
                            t1.y_min,
                            t1.y_max,
                            t2.title,
                            t2.x_min,
                            t2.x_max,
                            t2.y_min,
                            t2.y_max
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn test_render_recommendations_html_buttons_bilingual_and_xss() {
        let stats = ProfileStats {
            asked: 250,
            thai: 120,
            total_messages: 600,
            total_pairs: 250,
            ..Default::default()
        };
        let recs = build_recommendations(&stats);
        let html = render_recommendations_html(&recs);

        assert!(html.contains("data-hf-download=\"BAAI/bge-m3\""));
        assert!(html.contains("data-hf-download=\"scb10x/typhoon2.1-gemma3-12b\""));
        assert!(html.contains("class=\"btn btn-hf\""));
        assert!(html.contains("data-i18n=\"btn_download_hf\""));
        assert!(html.contains("data-ft-paradigm=\"sft_chatml\""));
        assert!(html.contains("data-ft-model=\"Qwen/Qwen2.5-7B-Instruct\""));
        assert!(html.contains("data-en="));
        assert!(html.contains("data-th="));
        assert!(html.contains("class=\"meter\""));
        assert!(html.contains("class=\"chip\""));

        let xss_rec = Recommendation {
            id: "xss<1>".to_string(),
            title_en: "<script>alert(1)</script>".to_string(),
            title_th: "ทดสอบ<b>ไทย</b>".to_string(),
            what_en: "desc".to_string(),
            what_th: "คำอธิบาย".to_string(),
            have: 10,
            target: 100,
            status: "more".to_string(),
            model_label: "Model <evil>".to_string(),
            hf_repo_id: "org/<script>".to_string(),
            hf_quant_hint: "4bit".to_string(),
            paradigm: "sft_chatml".to_string(),
            next_en: "next".to_string(),
            next_th: "ถัดไป".to_string(),
        };
        let xss_html = render_recommendations_html(&[xss_rec]);
        assert!(!xss_html.contains("<script>alert(1)</script>"));
        assert!(xss_html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(xss_html.contains("data-hf-download=\"org/&lt;script&gt;\""));
    }

    #[test]
    fn test_single_pass_template_prevents_double_substitution() {
        let tpl = "<div>__RECENT__</div><footer>__STORE__</footer>";
        let out = render_template(
            tpl,
            &[("__RECENT__", "user wrote __STORE__"), ("__STORE__", "/real/store")],
            &[],
        );
        assert_eq!(out, "<div>user wrote __STORE__</div><footer>/real/store</footer>");
    }

    #[test]
    fn test_is_inside_tag_detection() {
        assert!(is_inside_tag("<style>__STYLES__</style>", "__STYLES__", "style"));
        assert!(!is_inside_tag("<head>__STYLES__</head>", "__STYLES__", "style"));
        assert!(is_inside_tag(
            "<script>\nconst x=1;\n__SCRIPTS__\n</script>",
            "__SCRIPTS__",
            "script"
        ));
        assert!(!is_inside_tag(
            "<script>const x=1;</script>\n__SCRIPTS__",
            "__SCRIPTS__",
            "script"
        ));
    }

    #[test]
    fn test_dashboard_xss_no_unreplaced_tokens_and_hf_buttons() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let thai_long = format!(
            "<script>alert(1)</script> {}",
            "ทดสอบภาษาไทยยาวมากเพื่อตรวจการตัดข้อความแบบปลอดภัย".repeat(6)
        );
        save_session(
            &paths,
            "claude-code",
            "sess-1",
            vec![
                MessageRecord {
                    source: "claude-code".to_string(),
                    session: "sess-1".to_string(),
                    role: "user".to_string(),
                    text: thai_long,
                    ts: Some("2026-12-26T00:00:00Z".to_string()),
                    model: None,
                    cwd: None,
                    tool_calls: Vec::new(),
                },
                MessageRecord {
                    source: "claude-code".to_string(),
                    session: "sess-1".to_string(),
                    role: "assistant".to_string(),
                    text: "เรียบร้อยครับ".to_string(),
                    ts: Some("2026-12-26T00:00:01Z".to_string()),
                    model: Some("claude-sonnet".to_string()),
                    cwd: None,
                    tool_calls: Vec::new(),
                },
            ],
        )
        .unwrap();

        let html = render_dashboard_html(&paths, true).unwrap();

        // XSS payload must be escaped
        assert!(!html.contains("<script>alert(1)</script>"));
        assert!(html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));

        // HuggingFace download buttons and 3D docks must be present
        assert!(html.contains("data-hf-download="));
        assert!(html.contains("data-ft-paradigm="));
        assert!(html.contains("HF Model Dock"));
        assert!(html.contains("Serving Bay"));
        assert!(html.contains("Second Brain · MCP"));

        // Every template placeholder must be replaced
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
            assert!(!html.contains(token), "unreplaced template token: {token}");
        }

        // Static write & show_dashboard (without browser open)
        let msg = show_dashboard(&paths, false).unwrap();
        assert!(msg.starts_with("PanyaForge page: "));
        assert!(paths.index_html.is_file());

        let live = render_live_app(&paths);
        assert!(live.contains("PanyaForge"));
    }

    #[test]
    fn test_adversarial_xss_payloads_in_sessions_and_recs() {
        let payload_script = "</script><img src=x onerror=alert(1)>";
        let payload_attr = "\" onclick=\"alert(1)";
        let payload_js_uri = "javascript:alert(1)";

        let dir = tempdir().unwrap();
        #[cfg(unix)]
        let store_root = dir.path().join("store_<img src=x> \"'&");
        #[cfg(not(unix))]
        let store_root = dir.path().to_path_buf();

        let paths = StorePaths::from_root(store_root);
        paths.ensure_dirs().unwrap();

        // 1. Adversarial payloads in user prompts across sessions
        for (idx, (agent, prompt)) in [
            ("claude-code", payload_script),
            ("codex", payload_attr),
            ("gemini", payload_js_uri),
        ]
        .into_iter()
        .enumerate()
        {
            save_session(
                &paths,
                agent,
                &format!("xss-sess-{idx}"),
                vec![
                    MessageRecord {
                        source: agent.to_string(),
                        session: format!("xss-sess-{idx}"),
                        role: "user".to_string(),
                        text: prompt.to_string(),
                        ts: Some("2026-12-26T00:00:00Z".to_string()),
                        model: None,
                        cwd: None,
                        tool_calls: Vec::new(),
                    },
                    MessageRecord {
                        source: agent.to_string(),
                        session: format!("xss-sess-{idx}"),
                        role: "assistant".to_string(),
                        text: "acknowledged".to_string(),
                        ts: Some("2026-12-26T00:00:01Z".to_string()),
                        model: None,
                        cwd: None,
                        tool_calls: Vec::new(),
                    },
                ],
            )
            .unwrap();
        }

        // 1b. Adversarial agent directory names on disk (simulating untrusted session folder names)
        #[cfg(unix)]
        for (idx, dir_agent) in [
            "<img src=x onerror=alert(1)>",
            payload_attr,
            payload_js_uri,
        ]
        .into_iter()
        .enumerate()
        {
            let agent_dir = paths.sessions.join(dir_agent);
            fs::create_dir_all(&agent_dir).unwrap();
            let rec = MessageRecord {
                source: dir_agent.to_string(),
                session: format!("raw-{idx}"),
                role: "user".to_string(),
                text: payload_script.to_string(),
                ts: Some("2026-12-26T00:00:02Z".to_string()),
                model: None,
                cwd: None,
                tool_calls: Vec::new(),
            };
            let line = format!("{}\n", serde_json::to_string(&rec).unwrap());
            fs::write(agent_dir.join(format!("raw-{idx}.jsonl")), line).unwrap();
        }

        let html = render_dashboard_html(&paths, true).unwrap();
        let html_lower = html.to_ascii_lowercase();

        // Only the 2 legitimate template <script> blocks may exist; zero script breakout
        assert_eq!(html_lower.matches("<script").count(), 2);
        assert_eq!(html_lower.matches("</script").count(), 2);
        // No unescaped HTML tags or attribute breakouts
        assert!(!html_lower.contains("<img"));
        assert!(!html.contains(payload_script));
        assert!(!html.contains(payload_attr));
        assert!(!html_lower.contains("onclick=\""));
        assert!(!html_lower.contains("onclick='"));
        // Neutralized forms must be present in rendered HTML
        assert!(html.contains(&html_escape(payload_script)));
        assert!(html.contains(&html_escape(payload_attr)));
        // javascript: URI must never appear in executable href/src/action attributes
        assert!(html.contains(payload_js_uri));
        assert!(!html_lower.contains("href=\"javascript:"));
        assert!(!html_lower.contains("href='javascript:"));
        assert!(!html_lower.contains("href=javascript:"));
        assert!(!html_lower.contains("src=\"javascript:"));
        assert!(!html_lower.contains("src='javascript:"));
        assert!(!html_lower.contains("src=javascript:"));
        assert!(!html_lower.contains("action=\"javascript:"));
        assert!(!html_lower.contains("formaction=\"javascript:"));

        #[cfg(unix)]
        {
            // Verify __STORE__ path was HTML-escaped
            assert!(!html.contains("store_<img src=x>"));
            assert!(html.contains("store_&lt;img src=x&gt; &quot;&#x27;&amp;"));
        }

        // 2. Adversarial agent names directly in render_scene
        let (scene_html, _, _) = render_scene(
            &[
                (payload_script.to_string(), 1, 10),
                (payload_attr.to_string(), 1, 8),
                (payload_js_uri.to_string(), 1, 5),
            ],
            23,
            10,
        );
        let scene_lower = scene_html.to_ascii_lowercase();
        assert!(!scene_lower.contains("</script"));
        assert!(!scene_lower.contains("<img"));
        assert!(!scene_html.contains(payload_attr));
        assert!(!scene_lower.contains("onclick=\""));
        assert!(!scene_lower.contains("href=\"javascript:"));
        assert!(!scene_lower.contains("src=\"javascript:"));
        assert!(scene_html.contains(&html_escape(payload_script)));
        assert!(scene_html.contains(&html_escape(payload_attr)));
        assert!(scene_html.contains("<b>javascript:alert(1)</b>"));

        // 3. Adversarial payloads across every Recommendation field
        let adv_recs = vec![
            Recommendation {
                id: payload_attr.to_string(),
                title_en: payload_script.to_string(),
                title_th: payload_attr.to_string(),
                what_en: payload_js_uri.to_string(),
                what_th: payload_script.to_string(),
                have: 5,
                target: 50,
                status: payload_attr.to_string(),
                model_label: payload_script.to_string(),
                hf_repo_id: payload_attr.to_string(),
                hf_quant_hint: payload_script.to_string(),
                paradigm: payload_attr.to_string(),
                next_en: payload_js_uri.to_string(),
                next_th: payload_script.to_string(),
            },
            Recommendation {
                id: payload_js_uri.to_string(),
                title_en: payload_js_uri.to_string(),
                title_th: payload_js_uri.to_string(),
                what_en: payload_attr.to_string(),
                what_th: payload_js_uri.to_string(),
                have: 10,
                target: 10,
                status: "ready".to_string(),
                model_label: payload_js_uri.to_string(),
                hf_repo_id: payload_js_uri.to_string(),
                hf_quant_hint: payload_attr.to_string(),
                paradigm: payload_js_uri.to_string(),
                next_en: payload_attr.to_string(),
                next_th: payload_js_uri.to_string(),
            },
        ];
        let recs_html = render_recommendations_html(&adv_recs);
        let recs_lower = recs_html.to_ascii_lowercase();
        assert!(!recs_lower.contains("</script"));
        assert!(!recs_lower.contains("<img"));
        assert!(!recs_html.contains(payload_attr));
        assert!(!recs_lower.contains("onclick=\""));
        assert!(!recs_lower.contains("onclick='"));
        assert!(!recs_lower.contains("href=\"javascript:"));
        assert!(!recs_lower.contains("src=\"javascript:"));
        assert!(recs_html.contains(&html_escape(payload_script)));
        assert!(recs_html.contains(&html_escape(payload_attr)));
        assert!(recs_html.contains("class=\"rec s-more\""));

        // 4. Context-aware JS string escaping for __APP_VERSION__ and embedded __SCRIPTS__
        let evil_ver = "1.0\";</script><img src=x onerror=alert(1)>\n\u{2028}";
        let ver_html = html_escape(evil_ver);
        let ver_js = js_string_escape(evil_ver);
        assert!(
            !ver_js.contains('<')
                && !ver_js.contains('>')
                && !ver_js.contains('\n')
                && !ver_js.contains('\u{2028}')
        );
        let tpl = "<span>v__APP_VERSION__</span><script>window.__PF_VERSION__ = \"__APP_VERSION__\";</script>";
        let rendered = render_template(
            tpl,
            &[("__APP_VERSION__", &ver_html)],
            &[("__APP_VERSION__", &ver_js)],
        );
        assert_eq!(rendered.to_ascii_lowercase().matches("</script").count(), 1);
        assert!(!rendered.to_ascii_lowercase().contains("<img"));
        assert!(rendered.contains("<span>v1.0&quot;;&lt;/script&gt;&lt;img src=x onerror=alert(1)&gt;"));
        assert!(rendered.contains(
            r#"window.__PF_VERSION__ = "1.0\";\u003c\/script\u003e\u003cimg src=x onerror=alert(1)\u003e\n\u2028";</script>"#
        ));

        let sanitized_js = sanitize_inline_script(
            "const a = \"</script><img src=x>\"; const b = '</SCRIPT></ScRiPt>';",
        );
        assert!(!sanitized_js.to_ascii_lowercase().contains("</script"));
        assert!(sanitized_js.contains(r"<\/script><img src=x>"));
        assert!(sanitized_js.contains(r"<\/SCRIPT><\/ScRiPt>"));

        // Verify all real embedded JS bundles have zero unescaped </script sequences
        assert!(!combined_scripts(true).to_ascii_lowercase().contains("</script"));
    }

    #[test]
    fn test_render_live_app_bundles_governance_js_without_script_breakout() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let live = render_live_app(&paths);
        assert!(
            live.contains("PF.governance") || live.contains("studio_governance"),
            "rendered live app must bundle web/studio_governance.js"
        );
        assert!(
            live.contains(&sanitize_inline_script(STUDIO_GOVERNANCE_JS)),
            "rendered live app must include sanitized STUDIO_GOVERNANCE_JS"
        );
        assert!(
            live.contains("PF.beyondPaper") || live.contains("studio_beyond_paper"),
            "rendered live app must bundle web/studio_beyond_paper.js"
        );
        assert!(
            live.contains(&sanitize_inline_script(STUDIO_BEYOND_PAPER_JS)),
            "rendered live app must include sanitized STUDIO_BEYOND_PAPER_JS"
        );

        let live_lower = live.to_ascii_lowercase();
        assert_eq!(live_lower.matches("</script").count(), 2);
        assert_eq!(live_lower.matches("</style").count(), 1);
        assert!(!combined_scripts(true).to_ascii_lowercase().contains("</script"));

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
            assert!(!live.contains(token), "unreplaced template token: {token}");
        }

        let static_path = write_static_dashboard(&paths).unwrap();
        let static_html = fs::read_to_string(static_path).unwrap();
        assert!(static_html.contains("PF.governance") || static_html.contains("studio_governance"));
        assert!(
            static_html.contains("PF.beyondPaper") || static_html.contains("studio_beyond_paper"),
            "rendered static dashboard must bundle web/studio_beyond_paper.js"
        );
        assert!(
            static_html.contains(&sanitize_inline_script(STUDIO_BEYOND_PAPER_JS)),
            "rendered static dashboard must include sanitized STUDIO_BEYOND_PAPER_JS"
        );
        let static_lower = static_html.to_ascii_lowercase();
        assert_eq!(static_lower.matches("</script").count(), 2);
        assert_eq!(static_lower.matches("</style").count(), 1);
    }

    #[test]
    fn test_phase38_ui_neutralizes_u2028_u2029_html_comments_and_script_breakout() {
        let payload = serde_json::json!({
            "line_sep": "before\u{2028}after",
            "para_sep": "before\u{2029}after",
            "comments": "<!-- hidden --> <!--> <!---->",
            "breakout": "</script></SCRIPT></ScRiPt></style></STYLE><script>alert(1)&x</script>",
        });
        let raw_json = serde_json::to_string(&payload).unwrap();
        let safe_json = escape_json_for_script(&raw_json);
        let safe_json_lower = safe_json.to_ascii_lowercase();

        assert!(!safe_json.contains('\u{2028}'));
        assert!(!safe_json.contains('\u{2029}'));
        assert!(!safe_json.contains('<'));
        assert!(!safe_json.contains('>'));
        assert!(!safe_json.contains('&'));
        assert!(!safe_json.contains("<!--"));
        assert!(!safe_json.contains("-->"));
        assert!(!safe_json_lower.contains("</script"));
        assert!(!safe_json_lower.contains("</style"));
        assert!(safe_json.contains("\\u2028"));
        assert!(safe_json.contains("\\u2029"));
        assert!(safe_json.contains("\\u003c"));
        assert!(safe_json.contains("\\u003e"));
        assert!(safe_json.contains("\\u0026"));

        let roundtrip: serde_json::Value = serde_json::from_str(&safe_json).unwrap();
        assert_eq!(roundtrip, payload);

        let embedded = render_template(
            "<script>window.__DATA__ = __DATA__;</script>",
            &[("__DATA__", &safe_json)],
            &[],
        );
        let embedded_lower = embedded.to_ascii_lowercase();
        assert_eq!(embedded_lower.matches("<script").count(), 1);
        assert_eq!(embedded_lower.matches("</script").count(), 1);
        assert!(!embedded.contains('\u{2028}'));
        assert!(!embedded.contains('\u{2029}'));
        assert!(!embedded.contains("<!--"));
        assert!(!embedded.contains("-->"));

        let raw_script = "const s = \"a\u{2028}b\u{2029}c<!-- --> <!--> </script></SCRIPT></style></STYLE>\";";
        let safe_script = sanitize_inline_script(raw_script);
        let safe_script_lower = safe_script.to_ascii_lowercase();
        assert!(!safe_script.contains('\u{2028}'));
        assert!(!safe_script.contains('\u{2029}'));
        assert!(!safe_script.contains("<!--"));
        assert!(!safe_script.contains("-->"));
        assert!(!safe_script_lower.contains("</script"));
        assert!(!safe_script_lower.contains("</style"));
        assert!(safe_script.contains("\\u2028"));
        assert!(safe_script.contains("\\u2029"));
        assert!(safe_script.contains("\\u003c!--"));
        assert!(safe_script.contains("--\\u003e"));
        assert!(safe_script.contains("<\\/script>"));
        assert!(safe_script.contains("<\\/SCRIPT>"));
        assert!(safe_script.contains("<\\/style>"));
        assert!(safe_script.contains("<\\/STYLE>"));

        let js_escaped = js_string_escape("x\u{2028}\u{2029}<!-- --> </script></STYLE>");
        let js_escaped_lower = js_escaped.to_ascii_lowercase();
        assert!(!js_escaped.contains('\u{2028}'));
        assert!(!js_escaped.contains('\u{2029}'));
        assert!(!js_escaped.contains('<'));
        assert!(!js_escaped.contains('>'));
        assert!(!js_escaped_lower.contains("</script"));
        assert!(!js_escaped_lower.contains("</style"));
        assert!(js_escaped.contains("\\u2028"));
        assert!(js_escaped.contains("\\u2029"));
        assert!(js_escaped.contains("\\u003c"));
        assert!(js_escaped.contains("\\u003e"));

        let html_escaped = html_escape("<!-- comment --> </script></style>");
        let html_escaped_lower = html_escaped.to_ascii_lowercase();
        assert!(!html_escaped.contains("<!--"));
        assert!(!html_escaped.contains("-->"));
        assert!(!html_escaped_lower.contains("</script"));
        assert!(!html_escaped_lower.contains("</style"));
    }

    #[test]
    fn test_phase48_rendered_html_includes_hippo_v5_workbench_and_8arch_labels() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let live = render_live_app(&paths);
        for needle in [
            "bp-hippo-v5-panel",
            "bp-hippo-wave2-btn",
            "bp-hippo-prospective-btn",
            "panyaforge-hippo",
            "panyaforge-prospective",
        ] {
            assert!(
                live.contains(needle),
                "rendered live app must include Phase 48 marker: {needle}"
            );
        }

        let live_lower = live.to_ascii_lowercase();
        assert_eq!(live_lower.matches("</script").count(), 2);
        assert_eq!(live_lower.matches("</style").count(), 1);
    }
}
