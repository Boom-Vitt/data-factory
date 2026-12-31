use crate::brain::consolidate::{load_mined_skills, SkillLevel, SkillPlaybook};
use crate::brain::heal::{run_brain_heal_scoped, BrainHealConfig, BrainHealthReport};
use crate::brain::memory::{list_active_memories, recall_scoped};
use crate::brain::types::{BrainOverview, MemoryItem, MemoryRecallHit, RecallQuery};
use crate::brain::workspace::{
    check_topic_drift_scoped, read_temp_memories_scoped, workspace_overview_scoped, AgentStatus,
    AgentTreeNode, DriftLevel, DriftRecommendedAction, TaskFrame, TempMemoryItem,
    TempMemoryReadQuery, TopicDriftAssessment, TopicDriftRequest, WorkspaceOverview,
};
use crate::brain::{brain_overview, brain_overview_scoped};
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

/// Query parameters controlling the Pure Rust Server-Side Rendered (SSR) Studio UI.
#[derive(Debug, Clone, Default)]
pub struct SsrStudioQuery {
    pub lang: Option<String>,
    pub mode: Option<String>,
    pub tab: Option<String>,
    pub scope: Option<String>,
    pub q: Option<String>,
    pub drift: Option<String>,
    pub notice: Option<String>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiLang {
    En,
    Th,
}

impl UiLang {
    fn from_opt(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("th") | Some("th-th") | Some("thai") => Self::Th,
            _ => Self::En,
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Th => "th",
        }
    }

    fn t<'a>(self, en: &'a str, th: &'a str) -> &'a str {
        match self {
            Self::En => en,
            Self::Th => th,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiMode {
    Simple,
    Pro,
}

impl UiMode {
    fn from_opt(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("pro") | Some("advanced") | Some("full") => Self::Pro,
            _ => Self::Simple,
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::Simple => "simple",
            Self::Pro => "pro",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum UiTab {
    Overview,
    Workspace,
    Brain,
    Telemetry,
}

impl UiTab {
    fn from_opt(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("workspace") | Some("agents") | Some("tasks") => Self::Workspace,
            Some("brain") | Some("memory") | Some("skills") => Self::Brain,
            Some("telemetry") | Some("foundry") | Some("data") => Self::Telemetry,
            _ => Self::Overview,
        }
    }

    fn code(self) -> &'static str {
        match self {
            Self::Overview => "overview",
            Self::Workspace => "workspace",
            Self::Brain => "brain",
            Self::Telemetry => "telemetry",
        }
    }
}

struct NavCtx<'a> {
    lang: UiLang,
    mode: UiMode,
    scope: Option<&'a str>,
}

impl<'a> NavCtx<'a> {
    fn href(&self, lang: UiLang, mode: UiMode, tab: UiTab, scope: Option<&str>) -> String {
        let mut out = format!(
            "/?lang={}&mode={}&tab={}",
            lang.code(),
            mode.code(),
            tab.code()
        );
        if let Some(sc) = scope.map(str::trim).filter(|s| !s.is_empty()) {
            out.push_str("&scope=");
            out.push_str(&url_encode_component(sc));
        }
        out
    }

    fn hidden_inputs(&self, target_tab: UiTab) -> String {
        let mut out = format!(
            "<input type=\"hidden\" name=\"lang\" value=\"{}\">\
             <input type=\"hidden\" name=\"mode\" value=\"{}\">\
             <input type=\"hidden\" name=\"tab\" value=\"{}\">",
            self.lang.code(),
            self.mode.code(),
            target_tab.code()
        );
        if let Some(sc) = self.scope {
            let _ = write!(
                out,
                "<input type=\"hidden\" name=\"scope\" value=\"{}\">",
                html_escape(sc)
            );
        }
        out
    }
}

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
/// within an HTML element (prevents quote breakout, newline injection,
/// and closing tag breakout).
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

/// Escape a serialized JSON string for safe embedding inside HTML/JSON contexts.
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

fn url_encode_component(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    for b in raw.as_bytes() {
        if b.is_ascii_alphanumeric() || matches!(*b, b'-' | b'_' | b'.' | b'~') {
            out.push(*b as char);
        } else {
            let _ = write!(out, "%{b:02X}");
        }
    }
    out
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
/// spans, model labels, and pure-HTML HuggingFace / Fine-Tune action hints.
pub fn render_recommendations_html(recs: &[Recommendation]) -> String {
    render_recommendations_localized(recs, UiLang::En)
}

fn render_recommendations_localized(recs: &[Recommendation], lang: UiLang) -> String {
    let mut out = String::with_capacity(recs.len() * 640);

    for rec in recs {
        let (status_cls, status_en, status_th) = status_meta(&rec.status);
        let status_vis = lang.t(status_en, status_th);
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
            let cnt_vis = lang.t(&cnt_en, &cnt_th);
            format!(
                "<div class=\"meter\"><i style=\"width:{pct}%\"></i></div><p class=\"cnt\"><span data-en=\"{}\" data-th=\"{}\">{}</span></p>",
                html_escape(&cnt_en),
                html_escape(&cnt_th),
                html_escape(cnt_vis)
            )
        } else if rec.have > 0 {
            let have_s = format_num(rec.have);
            let cnt_en = format!("{have_s} messages to search");
            let cnt_th = format!("มี {have_s} ข้อความพร้อมค้นหา");
            let cnt_vis = lang.t(&cnt_en, &cnt_th);
            format!(
                "<p class=\"cnt\"><span data-en=\"{}\" data-th=\"{}\">{}</span></p>",
                html_escape(&cnt_en),
                html_escape(&cnt_th),
                html_escape(cnt_vis)
            )
        } else {
            String::new()
        };

        let escaped_repo = html_escape(&rec.hf_repo_id);
        let escaped_paradigm = html_escape(&rec.paradigm);
        let escaped_model = html_escape(&rec.model_label);
        let escaped_quant = html_escape(&rec.hf_quant_hint);

        let dl_label = lang.t("Download from HuggingFace", "ดาวน์โหลดจาก HuggingFace");
        let ft_label = lang.t("Fine-Tune", "ปรับแต่งโมเดล");

        let model_block = if !rec.hf_repo_id.is_empty() {
            let quant_span = if rec.hf_quant_hint.is_empty() {
                String::new()
            } else {
                format!(" <span class=\"quant\">{escaped_quant}</span>")
            };
            format!(
                "<p class=\"model\"><strong>{escaped_model}</strong> <code>{escaped_repo}</code>{quant_span}</p>\
                 <div class=\"rec-actions\">\
                   <span class=\"btn btn-hf\" data-hf-download=\"{escaped_repo}\" data-i18n=\"btn_download_hf\">{dl_label}</span>\
                   <span class=\"btn btn-ft\" data-ft-paradigm=\"{escaped_paradigm}\" data-ft-model=\"{escaped_repo}\" data-i18n=\"btn_finetune\">{ft_label}</span>\
                 </div>"
            )
        } else if !rec.model_label.is_empty() {
            format!("<p class=\"model\">{escaped_model}</p>")
        } else {
            String::new()
        };

        let title_vis = lang.t(&rec.title_en, &rec.title_th);
        let what_vis = lang.t(&rec.what_en, &rec.what_th);
        let next_vis = lang.t(&rec.next_en, &rec.next_th);

        let _ = write!(
            out,
            "<li class=\"rec s-{status_cls}\" data-rec-id=\"{}\">\
               <div>\
                 <h3><span data-en=\"{}\" data-th=\"{}\">{}</span></h3>\
                 <p><span data-en=\"{}\" data-th=\"{}\">{}</span></p>\
                 <p class=\"next\"><span data-en=\"{}\" data-th=\"{}\">{}</span></p>\
               </div>\
               <div>\
                 <span class=\"chip\" data-en=\"{status_en}\" data-th=\"{status_th}\">{status_vis}</span>\
                 {meter_html}\
                 {model_block}\
               </div>\
             </li>",
            html_escape(&rec.id),
            html_escape(&rec.title_en),
            html_escape(&rec.title_th),
            html_escape(title_vis),
            html_escape(&rec.what_en),
            html_escape(&rec.what_th),
            html_escape(what_vis),
            html_escape(&rec.next_en),
            html_escape(&rec.next_th),
            html_escape(next_vis),
        );
    }

    out
}

fn render_more_sources_html(have: &HashSet<String>, lang: UiLang) -> String {
    let tips: [(&str, &str, &str, &str); 3] = [
        (
            "chatgpt",
            "ChatGPT",
            "Ask for your data export in ChatGPT settings, then run",
            "ขอส่งออกข้อมูลในการตั้งค่า ChatGPT แล้วรัน",
        ),
        (
            "claude-chat",
            "Claude chat",
            "Export your data in Claude settings, then run",
            "ส่งออกข้อมูลในการตั้งค่า Claude แล้วรัน",
        ),
        (
            "grok",
            "Grok, Cowork &amp; MCP",
            "Connect PanyaForge as an MCP server and ask agents to save answers with",
            "เชื่อมต่อ PanyaForge เป็น MCP server แล้วให้เอเจนต์บันทึกคำตอบด้วย",
        ),
    ];
    let cmds = [
        "panyaforge import export.zip",
        "panyaforge import conversations.json",
        "factory_log",
    ];

    let mut out = String::new();
    for ((key, title, en, th), cmd) in tips.iter().zip(cmds.iter()) {
        if !have.contains(*key) {
            let vis = lang.t(en, th);
            let _ = write!(
                out,
                "<li><b>{title}:</b> <span data-en=\"{en}\" data-th=\"{th}\">{vis}</span> <code>{cmd}</code></li>"
            );
        }
    }
    if out.is_empty() {
        let en = "Every agent PanyaForge knows about is already sending conversations in.";
        let th = "เอเจนต์หลักทุกตัวที่ PanyaForge รู้จักกำลังส่งบทสนทนาเข้าสู่ PanyaForge แล้ว";
        let vis = lang.t(en, th);
        let _ = write!(
            out,
            "<li><span data-en=\"{en}\" data-th=\"{th}\">{vis}</span></li>"
        );
    }
    out
}

struct FlattenedAgentNode<'a> {
    node: &'a AgentTreeNode,
    depth: usize,
    parent_idx: Option<usize>,
}

fn flatten_agent_tree<'a>(
    roots: &'a [AgentTreeNode],
    max_nodes: usize,
) -> Vec<FlattenedAgentNode<'a>> {
    fn walk<'a>(
        node: &'a AgentTreeNode,
        depth: usize,
        parent_idx: Option<usize>,
        out: &mut Vec<FlattenedAgentNode<'a>>,
        max_nodes: usize,
    ) {
        if out.len() >= max_nodes {
            return;
        }
        let my_idx = out.len();
        out.push(FlattenedAgentNode {
            node,
            depth,
            parent_idx,
        });
        for child in &node.children {
            walk(child, depth + 1, Some(my_idx), out, max_nodes);
            if out.len() >= max_nodes {
                break;
            }
        }
    }

    let mut out = Vec::new();
    for root in roots {
        walk(root, 0, None, &mut out, max_nodes);
        if out.len() >= max_nodes {
            break;
        }
    }
    out
}

fn memory_kind_color(kind: &str) -> &'static str {
    match kind {
        "decision" => "#f59e0b",
        "procedural" => "#22c55e",
        "bug_fix" => "#f43f5e",
        "preference" => "#ec4899",
        "project_fact" => "#38bdf8",
        "episodic" => "#a78bfa",
        _ => "#818cf8",
    }
}

fn agent_status_color(status: AgentStatus) -> &'static str {
    match status {
        AgentStatus::Active => "#22c55e",
        AgentStatus::Paused => "#f59e0b",
        AgentStatus::Completed => "#38bdf8",
        AgentStatus::Cancelled => "#64748b",
    }
}

/// Pure Rust inline `<svg>` Living Cortex visualizing:
/// 1. Live active memories (nucleus + orbiting typed nodes with pinned/stale indicators)
/// 2. Procedural skill tiers (`Lv.0` Quarantined → `Lv.3` Verified)
/// 3. Multi-agent & nested subagent hierarchy tree with task/temp/conflict badges
///
/// Strictly zero JavaScript and escapes all dynamic labels via `html_escape`.
pub fn render_cortex_svg(paths: &StorePaths, scope: Option<&str>) -> String {
    let scope_opt = scope.map(str::trim).filter(|s| !s.is_empty());
    let scope_vec = scope_opt.map(|s| vec![s.to_string()]);

    let memories = list_active_memories(paths, scope_opt).unwrap_or_default();
    let skills = load_mined_skills(paths, scope_vec.as_deref()).unwrap_or_default();
    let workspace = workspace_overview_scoped(paths, scope_opt, None, None).unwrap_or(
        WorkspaceOverview {
            scope: scope_opt.map(str::to_string),
            conversation_id: None,
            active_agents_count: 0,
            total_agents_count: 0,
            ownership_conflicts: Vec::new(),
            agent_tree: Vec::new(),
            active_tasks: Vec::new(),
            suspended_tasks: Vec::new(),
            live_temp_memories_count: 0,
        },
    );

    let pinned_count = memories.iter().filter(|m| m.pinned).count();
    let stale_count = memories
        .iter()
        .filter(|m| !m.repair_state.is_fresh())
        .count();

    let mut lv0 = 0usize;
    let mut lv1 = 0usize;
    let mut lv2 = 0usize;
    let mut lv3 = 0usize;
    for sk in &skills {
        match sk.level {
            SkillLevel::Lv0Quarantined => lv0 += 1,
            SkillLevel::Lv1Draft => lv1 += 1,
            SkillLevel::Lv2Trusted => lv2 += 1,
            SkillLevel::Lv3Verified => lv3 += 1,
        }
    }
    let max_tier = lv0.max(lv1).max(lv2).max(lv3).max(1);

    let flat_agents = flatten_agent_tree(&workspace.agent_tree, 6);
    let scope_badge = html_escape(scope_opt.unwrap_or("all scopes"));

    let mut svg = String::with_capacity(8192);
    let _ = write!(
        svg,
        "<svg class=\"cortex-svg\" viewBox=\"0 0 960 440\" width=\"100%\" role=\"img\" aria-label=\"PanyaForge Pure Rust Living Cortex\" xmlns=\"http://www.w3.org/2000/svg\">\
         <title>PanyaForge Living Cortex ({scope_badge})</title>\
         <desc>Live Second Brain memories, procedural skill tiers Lv.0-Lv.3, and multi-agent subagent tree rendered in Pure Rust SVG.</desc>\
         <defs>\
           <linearGradient id=\"pf-bg\" x1=\"0\" y1=\"0\" x2=\"1\" y2=\"1\">\
             <stop offset=\"0%\" stop-color=\"#0b1120\"/>\
             <stop offset=\"55%\" stop-color=\"#111827\"/>\
             <stop offset=\"100%\" stop-color=\"#0f172a\"/>\
           </linearGradient>\
           <radialGradient id=\"pf-core\" cx=\"50%\" cy=\"50%\" r=\"50%\">\
             <stop offset=\"0%\" stop-color=\"#a78bfa\" stop-opacity=\"0.95\"/>\
             <stop offset=\"65%\" stop-color=\"#7c3aed\" stop-opacity=\"0.85\"/>\
             <stop offset=\"100%\" stop-color=\"#4c1d95\" stop-opacity=\"0.95\"/>\
           </radialGradient>\
           <pattern id=\"pf-grid\" width=\"24\" height=\"24\" patternUnits=\"userSpaceOnUse\">\
             <circle cx=\"2\" cy=\"2\" r=\"1\" fill=\"#334155\" opacity=\"0.4\"/>\
           </pattern>\
         </defs>\
         <rect x=\"0\" y=\"0\" width=\"960\" height=\"440\" rx=\"16\" fill=\"url(#pf-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
         <rect x=\"0\" y=\"0\" width=\"960\" height=\"440\" rx=\"16\" fill=\"url(#pf-grid)\"/>\
         <g font-family=\"ui-sans-serif,system-ui,-apple-system,sans-serif\">\
           <text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"14\" font-weight=\"700\">LIVING CORTEX · PURE RUST SVG</text>\
           <rect x=\"770\" y=\"13\" width=\"166\" height=\"24\" rx=\"12\" fill=\"#1e1b4b\" stroke=\"#6366f1\" stroke-width=\"1\"/>\
           <text x=\"853\" y=\"29\" text-anchor=\"middle\" fill=\"#c4b5fd\" font-size=\"11\" font-weight=\"600\">scope: {scope_badge}</text>\
         </g>\
         <path d=\"M 316 226 C 334 226, 336 226, 352 226\" fill=\"none\" stroke=\"#6366f1\" stroke-width=\"2\" stroke-dasharray=\"5 4\" opacity=\"0.75\"/>\
         <path d=\"M 624 226 C 640 226, 642 226, 656 226\" fill=\"none\" stroke=\"#06b6d4\" stroke-width=\"2\" stroke-dasharray=\"5 4\" opacity=\"0.75\"/>"
    );

    // Zone 1: Live Memories Cortex
    let _ = write!(
        svg,
        "<g font-family=\"ui-sans-serif,system-ui,-apple-system,sans-serif\">\
           <rect x=\"20\" y=\"48\" width=\"296\" height=\"372\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.72\" stroke=\"#312e81\" stroke-width=\"1.2\"/>\
           <text x=\"34\" y=\"70\" fill=\"#c4b5fd\" font-size=\"12\" font-weight=\"700\">1. LIVE MEMORIES ({})</text>\
           <text x=\"302\" y=\"70\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10.5\">pinned: {} · stale: {}</text>",
        format_num(memories.len()),
        format_num(pinned_count),
        format_num(stale_count)
    );

    let cx = 168.0_f64;
    let cy = 178.0_f64;
    let _ = write!(
        svg,
        "<circle cx=\"{cx:.0}\" cy=\"{cy:.0}\" r=\"76\" fill=\"none\" stroke=\"#4338ca\" stroke-width=\"1\" stroke-dasharray=\"3 4\" opacity=\"0.65\"/>\
         <circle cx=\"{cx:.0}\" cy=\"{cy:.0}\" r=\"36\" fill=\"url(#pf-core)\" stroke=\"#ddd6fe\" stroke-width=\"1.5\"/>\
         <text x=\"{cx:.0}\" y=\"{:.0}\" text-anchor=\"middle\" fill=\"#ffffff\" font-size=\"15\" font-weight=\"800\">{}</text>\
         <text x=\"{cx:.0}\" y=\"{:.0}\" text-anchor=\"middle\" fill=\"#ede9fe\" font-size=\"9.5\">memories</text>",
        cy - 2.0,
        format_num(memories.len()),
        cy + 13.0
    );

    let orbit_items: Vec<&MemoryItem> = memories.iter().take(6).collect();
    if orbit_items.is_empty() {
        svg.push_str(
            "<rect x=\"36\" y=\"276\" width=\"264\" height=\"124\" rx=\"10\" fill=\"#111827\" stroke=\"#334155\" stroke-dasharray=\"4 4\"/>\
             <text x=\"168\" y=\"334\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"11.5\">No memories in this scope yet</text>\
             <text x=\"168\" y=\"354\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"10\">Use the Remember form below to seed the cortex</text>",
        );
    } else {
        let count_f = orbit_items.len() as f64;
        for (idx, mem) in orbit_items.iter().enumerate() {
            let angle = -std::f64::consts::FRAC_PI_2
                + (idx as f64) * (2.0 * std::f64::consts::PI / count_f);
            let nx = cx + 76.0 * angle.cos();
            let ny = cy + 76.0 * angle.sin();
            let color = memory_kind_color(mem.kind.as_str());
            let ring = if !mem.repair_state.is_fresh() {
                "#f59e0b"
            } else if mem.pinned {
                "#fde047"
            } else {
                "#e2e8f0"
            };
            let _ = write!(
                svg,
                "<line x1=\"{cx:.1}\" y1=\"{cy:.1}\" x2=\"{nx:.1}\" y2=\"{ny:.1}\" stroke=\"{color}\" stroke-width=\"1.4\" opacity=\"0.65\"/>\
                 <circle cx=\"{nx:.1}\" cy=\"{ny:.1}\" r=\"10\" fill=\"{color}\" stroke=\"{ring}\" stroke-width=\"1.6\"/>"
            );
        }

        // Compact readable legend cards inside zone 1 bottom
        for (idx, mem) in orbit_items.iter().take(4).enumerate() {
            let y = 276 + idx * 34;
            let color = memory_kind_color(mem.kind.as_str());
            let raw_label = if mem.title.trim().is_empty() {
                &mem.content
            } else {
                &mem.title
            };
            let label = html_escape(&truncate_chars(raw_label.trim(), 28));
            let ns = html_escape(&truncate_chars(&mem.namespace, 12));
            let stale_tag = if !mem.repair_state.is_fresh() {
                " · STALE"
            } else if mem.pinned {
                " · PIN"
            } else {
                ""
            };
            let _ = write!(
                svg,
                "<rect x=\"32\" y=\"{y}\" width=\"272\" height=\"28\" rx=\"6\" fill=\"#111827\" stroke=\"#1e293b\"/>\
                 <circle cx=\"44\" cy=\"{}\" r=\"4.5\" fill=\"{color}\"/>\
                 <text x=\"55\" y=\"{}\" fill=\"#e2e8f0\" font-size=\"10.5\" font-weight=\"600\">{label}</text>\
                 <text x=\"296\" y=\"{}\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"9.5\">{ns}{stale_tag}</text>",
                y + 14,
                y + 17,
                y + 17
            );
        }
    }
    svg.push_str("</g>");

    // Zone 2: Procedural Skill Tiers (Lv.0 - Lv.3)
    let _ = write!(
        svg,
        "<g font-family=\"ui-sans-serif,system-ui,-apple-system,sans-serif\">\
           <rect x=\"352\" y=\"48\" width=\"272\" height=\"372\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.72\" stroke=\"#0e7490\" stroke-width=\"1.2\"/>\
           <text x=\"366\" y=\"70\" fill=\"#67e8f9\" font-size=\"12\" font-weight=\"700\">2. SKILL TIERS · Lv.0–Lv.3 ({})</text>",
        format_num(skills.len())
    );

    let tiers: [(&str, &str, usize, &str); 4] = [
        ("Lv.3", "Verified", lv3, "#22c55e"),
        ("Lv.2", "Trusted", lv2, "#38bdf8"),
        ("Lv.1", "Draft", lv1, "#f59e0b"),
        ("Lv.0", "Quarantined", lv0, "#f43f5e"),
    ];
    for (idx, (lv_code, lv_name, count, color)) in tiers.iter().enumerate() {
        let y = 92 + idx * 46;
        let bar_w = if *count == 0 {
            8.0
        } else {
            (226.0 * (*count as f64 / max_tier as f64)).clamp(16.0, 226.0)
        };
        let _ = write!(
            svg,
            "<text x=\"366\" y=\"{}\" fill=\"#e2e8f0\" font-size=\"11\" font-weight=\"700\">{lv_code} {lv_name}</text>\
             <text x=\"610\" y=\"{}\" text-anchor=\"end\" fill=\"{color}\" font-size=\"11\" font-weight=\"700\">{}</text>\
             <rect x=\"366\" y=\"{}\" width=\"244\" height=\"12\" rx=\"6\" fill=\"#1e293b\"/>\
             <rect x=\"366\" y=\"{}\" width=\"{bar_w:.1}\" height=\"12\" rx=\"6\" fill=\"{color}\"/>",
            y + 10,
            y + 10,
            format_num(*count),
            y + 18,
            y + 18
        );
    }

    // Highlight top mined skills
    svg.push_str(
        "<text x=\"366\" y=\"292\" fill=\"#94a3b8\" font-size=\"10.5\" font-weight=\"700\">TOP PROCEDURAL PLAYBOOKS</text>",
    );
    if skills.is_empty() {
        svg.push_str(
            "<rect x=\"366\" y=\"304\" width=\"244\" height=\"96\" rx=\"10\" fill=\"#111827\" stroke=\"#334155\" stroke-dasharray=\"4 4\"/>\
             <text x=\"488\" y=\"348\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"11\">No compiled skills yet</text>\
             <text x=\"488\" y=\"366\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"9.5\">Run Brain Heal to mine procedural skills</text>",
        );
    } else {
        for (idx, sk) in skills.iter().take(3).enumerate() {
            let y = 304 + idx * 35;
            let lv_color = match sk.level {
                SkillLevel::Lv3Verified => "#22c55e",
                SkillLevel::Lv2Trusted => "#38bdf8",
                SkillLevel::Lv1Draft => "#f59e0b",
                SkillLevel::Lv0Quarantined => "#f43f5e",
            };
            let title = html_escape(&truncate_chars(sk.title.trim(), 24));
            let _ = write!(
                svg,
                "<rect x=\"366\" y=\"{y}\" width=\"244\" height=\"29\" rx=\"6\" fill=\"#111827\" stroke=\"#1e293b\"/>\
                 <rect x=\"372\" y=\"{}\" width=\"32\" height=\"17\" rx=\"4\" fill=\"{lv_color}\" fill-opacity=\"0.22\" stroke=\"{lv_color}\" stroke-width=\"0.8\"/>\
                 <text x=\"388\" y=\"{}\" text-anchor=\"middle\" fill=\"{lv_color}\" font-size=\"9.5\" font-weight=\"700\">Lv.{}</text>\
                 <text x=\"412\" y=\"{}\" fill=\"#e2e8f0\" font-size=\"10.5\">{title}</text>",
                y + 6,
                y + 18,
                sk.level.as_u8(),
                y + 18
            );
        }
    }
    svg.push_str("</g>");

    // Zone 3: Multi-Agent & Subagent Tree
    let conflict_n = workspace.ownership_conflicts.len();
    let _ = write!(
        svg,
        "<g font-family=\"ui-sans-serif,system-ui,-apple-system,sans-serif\">\
           <rect x=\"656\" y=\"48\" width=\"284\" height=\"372\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.72\" stroke=\"#1d4ed8\" stroke-width=\"1.2\"/>\
           <text x=\"670\" y=\"70\" fill=\"#93c5fd\" font-size=\"12\" font-weight=\"700\">3. AGENT TREE ({}/{})</text>\
           <text x=\"926\" y=\"70\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10\">tasks: {} · paused: {}</text>",
        format_num(workspace.active_agents_count),
        format_num(workspace.total_agents_count),
        format_num(workspace.active_tasks.len()),
        format_num(workspace.suspended_tasks.len())
    );

    if conflict_n > 0 {
        let _ = write!(
            svg,
            "<rect x=\"670\" y=\"80\" width=\"256\" height=\"22\" rx=\"6\" fill=\"#4c0519\" stroke=\"#f43f5e\" stroke-width=\"1\"/>\
             <text x=\"798\" y=\"95\" text-anchor=\"middle\" fill=\"#fda4af\" font-size=\"10.5\" font-weight=\"700\">{} ownership conflict(s) detected</text>",
            format_num(conflict_n)
        );
    }

    let start_y = if conflict_n > 0 { 112 } else { 88 };
    if flat_agents.is_empty() {
        let _ = write!(
            svg,
            "<rect x=\"672\" y=\"{start_y}\" width=\"252\" height=\"58\" rx=\"10\" fill=\"#111827\" stroke=\"#38bdf8\" stroke-dasharray=\"4 4\"/>\
             <circle cx=\"690\" cy=\"{}\" r=\"6\" fill=\"#22c55e\"/>\
             <text x=\"704\" y=\"{}\" fill=\"#f8fafc\" font-size=\"11.5\" font-weight=\"700\">main · orchestrator</text>\
             <text x=\"704\" y=\"{}\" fill=\"#94a3b8\" font-size=\"10\">Ready for subagents &amp; interruptible tasks</text>",
            start_y + 24,
            start_y + 24,
            start_y + 42
        );
    } else {
        for (idx, item) in flat_agents.iter().enumerate() {
            let y = start_y + idx * 48;
            let indent = (item.depth.min(4) * 16) as i32;
            let x = 670 + indent;
            let w = 256 - indent;
            if let Some(p_idx) = item.parent_idx {
                let py = start_y + p_idx * 48 + 38;
                let px = 670 + (flat_agents[p_idx].depth.min(4) * 16) as i32 + 8;
                let _ = write!(
                    svg,
                    "<path d=\"M {px} {py} L {px} {} L {x} {}\" fill=\"none\" stroke=\"#475569\" stroke-width=\"1.4\"/>",
                    y + 20,
                    y + 20
                );
            }
            let st_color = agent_status_color(item.node.agent.status);
            let agent_label = html_escape(&truncate_chars(&item.node.agent.agent_id, 18));
            let role_label = html_escape(&truncate_chars(&item.node.agent.role, 14));
            let task_line = match item.node.active_task_title.as_deref() {
                Some(t) if !t.trim().is_empty() => html_escape(&truncate_chars(t.trim(), 24)),
                _ => format!(
                    "temp: {} · paused: {}",
                    item.node.temp_memory_count, item.node.suspended_task_count
                ),
            };
            let _ = write!(
                svg,
                "<rect x=\"{x}\" y=\"{y}\" width=\"{w}\" height=\"40\" rx=\"8\" fill=\"#111827\" stroke=\"#1e293b\"/>\
                 <circle cx=\"{}\" cy=\"{}\" r=\"4.5\" fill=\"{st_color}\"/>\
                 <text x=\"{}\" y=\"{}\" fill=\"#f8fafc\" font-size=\"10.5\" font-weight=\"700\">{agent_label}</text>\
                 <text x=\"{}\" y=\"{}\" text-anchor=\"end\" fill=\"#93c5fd\" font-size=\"9.5\">{role_label}</text>\
                 <text x=\"{}\" y=\"{}\" fill=\"#94a3b8\" font-size=\"9.5\">{task_line}</text>",
                x + 12,
                y + 15,
                x + 22,
                y + 18,
                x + w - 8,
                y + 18,
                x + 22,
                y + 33
            );
        }
    }

    let _ = write!(
        svg,
        "<text x=\"670\" y=\"408\" fill=\"#94a3b8\" font-size=\"10\">live temp scratchpad: {}</text>\
         </g></svg>",
        format_num(workspace.live_temp_memories_count)
    );

    svg
}

fn render_studio_css() -> &'static str {
    r#"
:root{
  --bg:#090d16;
  --surface:#111827;
  --surface-2:#0f172a;
  --border:#1f2937;
  --border-hi:#334155;
  --ink:#e5e7eb;
  --muted:#94a3b8;
  --violet:#8b5cf6;
  --indigo:#6366f1;
  --cyan:#06b6d4;
  --amber:#f59e0b;
  --emerald:#10b981;
  --rose:#f43f5e;
  --wall:#334155;
  --belt:#1e293b;
  --hazard:#f59e0b;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0;background:var(--bg);color:var(--ink);font-family:ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Noto Sans Thai,sans-serif;line-height:1.5}
a{color:#93c5fd;text-decoration:none}
a:hover{text-decoration:underline}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;background:#1e293b;color:#cbd5e1;padding:2px 6px;border-radius:5px;font-size:0.88em}
.wrap{max-width:1280px;margin:0 auto;padding:20px 20px 56px}
.topbar{display:flex;flex-wrap:wrap;gap:14px;align-items:center;justify-content:space-between;background:linear-gradient(135deg,#111827,#0f172a);border:1px solid var(--border);border-radius:16px;padding:16px 20px;margin-bottom:18px}
.brand{display:flex;align-items:center;gap:12px}
.brand-mark{width:40px;height:40px;border-radius:12px;background:linear-gradient(135deg,#7c3aed,#06b6d4);display:flex;align-items:center;justify-content:center;font-weight:900;color:#fff;font-size:18px;letter-spacing:-0.5px}
.brand h1{margin:0;font-size:1.25rem;line-height:1.2;color:#f8fafc}
.brand small{color:var(--muted);font-size:0.82rem;display:block}
.badges{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.pill{display:inline-flex;align-items:center;gap:6px;padding:5px 11px;border-radius:999px;font-size:0.78rem;font-weight:600;border:1px solid var(--border-hi);background:#0f172a;color:#cbd5e1}
.pill.rust{border-color:#7c3aed;color:#ddd6fe;background:#1e1b4b}
.pill.live{border-color:#10b981;color:#a7f3d0;background:#064e3b}
.pill.static{border-color:#f59e0b;color:#fde68a;background:#451a03}
.controls-bar{display:flex;flex-wrap:wrap;gap:10px;align-items:center;justify-content:space-between;margin-bottom:18px}
.tabs,.toggles{display:flex;flex-wrap:wrap;gap:8px;align-items:center}
.tab-link,.toggle-link{display:inline-block;padding:8px 14px;border-radius:10px;border:1px solid var(--border);background:var(--surface);color:var(--ink);font-size:0.88rem;font-weight:600}
.tab-link:hover,.toggle-link:hover{border-color:var(--border-hi);text-decoration:none;background:#1e293b}
.tab-link.active{background:linear-gradient(135deg,#6d28d9,#4f46e5);border-color:#8b5cf6;color:#fff}
.toggle-link.active{background:#0e7490;border-color:#06b6d4;color:#fff}
.scope-form{display:flex;gap:6px;align-items:center}
.scope-form input{width:150px}
.notice{background:#064e3b;border:1px solid #10b981;color:#ecfdf5;padding:12px 16px;border-radius:12px;margin-bottom:16px;font-size:0.92rem}
.static-banner{background:#1e293b;border:1px solid #f59e0b;color:#fef3c7;padding:10px 14px;border-radius:12px;margin-bottom:16px;font-size:0.86rem}
.kpi-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(170px,1fr));gap:12px;margin-bottom:18px}
.kpi{background:var(--surface);border:1px solid var(--border);border-radius:14px;padding:14px 16px}
.kpi .k-label{font-size:0.78rem;color:var(--muted);text-transform:uppercase;letter-spacing:0.04em}
.kpi .k-val{font-size:1.55rem;font-weight:800;color:#f8fafc;margin-top:2px}
.kpi .k-sub{font-size:0.8rem;color:var(--muted);margin-top:2px}
.kpi.good{border-color:#065f46}
.kpi.warn{border-color:#92400e}
.kpi.alert{border-color:#9f1239}
.grid-2{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px;margin-bottom:18px}
.grid-3{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:16px;margin-bottom:18px}
.card{background:var(--surface);border:1px solid var(--border);border-radius:16px;padding:18px;margin-bottom:18px}
.card h2{margin:0 0 6px;font-size:1.08rem;color:#f8fafc}
.card h3{margin:0 0 8px;font-size:0.96rem;color:#e2e8f0}
.card .sub{margin:0 0 14px;color:var(--muted);font-size:0.86rem}
.cortex-svg{display:block;width:100%;height:auto;border-radius:12px}
form.ssr-form{display:grid;gap:10px}
.form-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(140px,1fr));gap:10px}
label.fld{display:flex;flex-direction:column;gap:4px;font-size:0.82rem;color:#cbd5e1;font-weight:600}
input[type="text"],input[type="number"],textarea,select{width:100%;background:#0b1120;color:#f8fafc;border:1px solid var(--border-hi);border-radius:8px;padding:8px 10px;font:inherit;font-size:0.88rem}
textarea{min-height:68px;resize:vertical}
.chk{display:inline-flex;align-items:center;gap:6px;font-size:0.84rem;color:#cbd5e1;cursor:pointer}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:6px;padding:8px 14px;border-radius:9px;border:1px solid var(--border-hi);background:#1e293b;color:#f8fafc;font-weight:600;font-size:0.84rem;cursor:pointer}
.btn:hover{background:#334155}
.btn-primary{background:linear-gradient(135deg,#7c3aed,#4f46e5);border-color:#8b5cf6;color:#fff}
.btn-primary:hover{filter:brightness(1.08)}
.btn-cyan{background:#0e7490;border-color:#06b6d4;color:#fff}
.btn-amber{background:#b45309;border-color:#f59e0b;color:#fff}
.btn-emerald{background:#047857;border-color:#10b981;color:#fff}
.btn-rose{background:#be123c;border-color:#f43f5e;color:#fff}
.btn-hf{background:#451a03;border-color:#ff9d00;color:#ffd21e}
.btn-ft{background:#1e1b4b;border-color:#7c3aed;color:#ddd6fe}
details.drawer{background:var(--surface-2);border:1px solid var(--border);border-radius:12px;padding:12px 14px;margin-bottom:12px}
details.drawer summary{cursor:pointer;font-weight:700;color:#e2e8f0;font-size:0.92rem}
details.drawer[open] summary{margin-bottom:12px}
table{width:100%;border-collapse:collapse;font-size:0.86rem}
th,td{text-align:left;padding:9px 10px;border-bottom:1px solid var(--border);vertical-align:top}
th{color:var(--muted);font-size:0.78rem;text-transform:uppercase;letter-spacing:0.04em}
td.n{text-align:right;font-variant-numeric:tabular-nums}
td.a i{display:inline-block;width:9px;height:9px;border-radius:3px;background:var(--c,#6366f1);margin-right:7px;vertical-align:middle}
td.bar{width:34%}
td.bar i{display:block;height:8px;border-radius:999px;background:var(--c,#6366f1)}
.list-clean{list-style:none;margin:0;padding:0;display:grid;gap:10px}
.item-box{background:#0b1120;border:1px solid var(--border);border-radius:12px;padding:12px 14px}
.item-head{display:flex;flex-wrap:wrap;gap:8px;justify-content:space-between;align-items:center;margin-bottom:4px}
.tag-chip{display:inline-block;padding:2px 8px;border-radius:999px;font-size:0.74rem;font-weight:700;background:#1e293b;color:#cbd5e1;border:1px solid var(--border-hi)}
.tag-chip.ok{background:#064e3b;color:#a7f3d0;border-color:#10b981}
.tag-chip.warn{background:#451a03;color:#fde68a;border-color:#f59e0b}
.tag-chip.err{background:#4c0519;color:#fda4af;border-color:#f43f5e}
.tag-chip.violet{background:#1e1b4b;color:#ddd6fe;border-color:#8b5cf6}
.recs{list-style:none;margin:0;padding:0;display:grid;gap:12px}
.rec{display:grid;grid-template-columns:1.5fr 1fr;gap:14px;background:#0b1120;border:1px solid var(--border);border-radius:14px;padding:14px}
.rec h3{margin:0 0 6px;font-size:0.96rem;color:#f8fafc}
.rec p{margin:0 0 6px;font-size:0.86rem;color:#cbd5e1}
.rec p.next{color:#94a3b8;font-size:0.82rem}
.rec .chip{display:inline-block;padding:3px 9px;border-radius:999px;font-size:0.75rem;font-weight:700;background:#1e293b;color:#e2e8f0;margin-bottom:8px}
.rec.s-ready .chip{background:#064e3b;color:#6ee7b7}
.rec.s-prep .chip{background:#1e3a8a;color:#93c5fd}
.rec.s-more .chip{background:#451a03;color:#fde68a}
.rec.s-missing .chip,.rec.s-no .chip{background:#3f1d2e;color:#fda4af}
.meter{height:8px;border-radius:999px;background:#1e293b;overflow:hidden;margin:6px 0}
.meter i{display:block;height:100%;background:linear-gradient(90deg,#7c3aed,#06b6d4)}
.rec .cnt,.rec .model{font-size:0.8rem;color:var(--muted)}
.rec-actions{display:flex;flex-wrap:wrap;gap:6px;margin-top:8px}
.quant{font-size:0.74rem;padding:2px 6px;border-radius:6px;background:#1e293b;color:#fde68a}
/* 3D Isometric PanyaForge Foundry Stage (100% Pure CSS, zero JS) */
.stage-wrap{overflow:auto;background:radial-gradient(circle at 50% 25%,#1e1b4b 0%,#0b1120 72%);border:1px solid var(--border);border-radius:14px;padding:18px;min-height:360px}
.stage{position:relative;margin:0 auto;perspective:1800px;overflow:visible}
.floor{position:absolute;left:50%;top:50%;transform-style:preserve-3d;transform:translate(-50%,-50%) scale(0.56) rotateX(58deg) rotateZ(40deg);background:repeating-linear-gradient(0deg,rgba(148,163,184,.08) 0 1px,transparent 1px 40px),repeating-linear-gradient(90deg,rgba(148,163,184,.08) 0 1px,transparent 1px 40px),rgba(15,23,42,.88);border:2px solid #334155;border-radius:16px}
.zone{position:absolute;border:2px dashed rgba(148,163,184,.35);border-radius:10px;background:rgba(30,41,59,.35)}
.cube{position:absolute;left:var(--x);top:var(--y);width:var(--w);height:var(--d);transform-style:preserve-3d;transform:translateZ(var(--z))}
.cube i{position:absolute;display:block;background:var(--c)}
.cube .t{inset:0;transform:translateZ(var(--h));filter:brightness(1.14)}
.cube .f{left:0;right:0;bottom:0;height:var(--h);transform-origin:bottom;transform:rotateX(-90deg);filter:brightness(.88)}
.cube .b{left:0;right:0;top:0;height:var(--h);transform-origin:top;transform:rotateX(90deg);filter:brightness(.74)}
.cube .r{top:0;bottom:0;right:0;width:var(--h);transform-origin:right;transform:rotateY(90deg);filter:brightness(.78)}
.cube .l{top:0;bottom:0;left:0;width:var(--h);transform-origin:left;transform:rotateY(-90deg);filter:brightness(.94)}
.tag{position:absolute;left:var(--x);top:var(--y);transform:translate(-50%,-50%) translateZ(var(--z)) rotateZ(-40deg) rotateX(-58deg);background:rgba(15,23,42,.92);border:1.5px solid var(--c,#8b5cf6);color:#f8fafc;padding:4px 9px;border-radius:8px;font-size:11px;white-space:nowrap;box-shadow:0 6px 16px rgba(0,0,0,.45);pointer-events:none}
.tag b{display:block;font-size:12px;color:#fff}
.rider{position:absolute;left:var(--x);top:var(--y);transform-style:preserve-3d;animation:pf-ride var(--t,5s) linear var(--dl,0s) infinite}
@keyframes pf-ride{0%{transform:translateX(0) translateZ(8px);opacity:.2}10%{opacity:1}90%{opacity:1}100%{transform:translateX(var(--len,180px)) translateZ(8px);opacity:.2}}
.puff{position:absolute;left:var(--x);top:var(--y);width:20px;height:20px;border-radius:50%;background:rgba(203,213,225,.42);animation:pf-puff 4s ease-out var(--dl,0s) infinite}
@keyframes pf-puff{0%{transform:translateZ(var(--z)) scale(.6);opacity:.65}100%{transform:translateZ(calc(var(--z) + 75px)) translateX(-18px) scale(2.1);opacity:0}}
.foot{margin-top:24px;padding-top:14px;border-top:1px solid var(--border);display:flex;flex-wrap:wrap;justify-content:space-between;gap:10px;color:var(--muted);font-size:0.8rem}
@media (max-width: 900px){
  .grid-2,.grid-3,.rec{grid-template-columns:1fr}
  .floor{transform:translate(-50%,-50%) scale(0.38) rotateX(58deg) rotateZ(40deg)}
}
"#
}

fn render_brain_forms(ctx: &NavCtx<'_>, query: &SsrStudioQuery, target_tab: UiTab) -> String {
    let lang = ctx.lang;
    let hidden = ctx.hidden_inputs(target_tab);
    let default_ns = html_escape(ctx.scope.unwrap_or("default"));
    let q_val = html_escape(query.q.as_deref().unwrap_or(""));

    format!(
        "<div class=\"grid-2\">\
           <div class=\"card\">\
             <h3>{}</h3>\
             <p class=\"sub\">{}</p>\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/remember\">\
               {hidden}\
               <div class=\"form-row\">\
                 <label class=\"fld\">{}<input type=\"text\" name=\"title\" placeholder=\"{}\" required></label>\
                 <label class=\"fld\">{}<input type=\"text\" name=\"namespace\" value=\"{default_ns}\"></label>\
               </div>\
               <label class=\"fld\">{}<textarea name=\"content\" placeholder=\"{}\" required></textarea></label>\
               <div class=\"form-row\">\
                 <label class=\"fld\">{}<select name=\"kind\">\
                   <option value=\"semantic\">semantic</option>\
                   <option value=\"decision\">decision</option>\
                   <option value=\"preference\">preference</option>\
                   <option value=\"procedural\">procedural</option>\
                   <option value=\"project_fact\">project_fact</option>\
                   <option value=\"bug_fix\">bug_fix</option>\
                   <option value=\"episodic\">episodic</option>\
                   <option value=\"bookmark\">bookmark</option>\
                 </select></label>\
                 <label class=\"fld\">{}<input type=\"text\" name=\"tags\" placeholder=\"rust, architecture\"></label>\
               </div>\
               <div class=\"form-row\">\
                 <label class=\"chk\"><input type=\"checkbox\" name=\"pinned\" value=\"true\"> {}</label>\
                 <button type=\"submit\" class=\"btn btn-primary\">{}</button>\
               </div>\
             </form>\
           </div>\
           <div class=\"card\">\
             <h3>{}</h3>\
             <p class=\"sub\">{}</p>\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/recall\">\
               {hidden}\
               <label class=\"fld\">{}<input type=\"text\" name=\"query\" value=\"{q_val}\" placeholder=\"{}\" required></label>\
               <div class=\"form-row\">\
                 <label class=\"fld\">{}<input type=\"text\" name=\"namespace\" value=\"{default_ns}\"></label>\
                 <label class=\"fld\">Top K<input type=\"number\" name=\"top_k\" value=\"10\" min=\"1\" max=\"50\"></label>\
               </div>\
               <button type=\"submit\" class=\"btn btn-cyan\">{}</button>\
             </form>\
             <hr style=\"border:0;border-top:1px solid var(--border);margin:14px 0\">\
             <div class=\"grid-2\" style=\"margin-bottom:0\">\
               <form class=\"ssr-form\" method=\"POST\" action=\"/ui/heal\">\
                 {hidden}\
                 <label class=\"fld\">{}<select name=\"dry_run\">\
                   <option value=\"true\">{}</option>\
                   <option value=\"false\">{}</option>\
                 </select></label>\
                 <button type=\"submit\" class=\"btn btn-emerald\">{}</button>\
               </form>\
               <form class=\"ssr-form\" method=\"POST\" action=\"/ui/connect-ai\">\
                 {hidden}\
                 <label class=\"fld\">{}<select name=\"client\">\
                   <option value=\"all\">all detected clients</option>\
                   <option value=\"claude_code\">Claude Code</option>\
                   <option value=\"claude_desktop\">Claude Desktop</option>\
                   <option value=\"codex\">Codex</option>\
                   <option value=\"gemini_cli\">Gemini CLI</option>\
                   <option value=\"cursor\">Cursor</option>\
                   <option value=\"windsurf\">Windsurf</option>\
                   <option value=\"zed\">Zed</option>\
                   <option value=\"opencode\">OpenCode</option>\
                   <option value=\"antigravity\">Antigravity</option>\
                 </select></label>\
                 <button type=\"submit\" class=\"btn btn-amber\">{}</button>\
               </form>\
             </div>\
           </div>\
         </div>",
        lang.t("Remember into Second Brain", "บันทึกความจำเข้าสมองที่สอง"),
        lang.t(
            "Zero-JS form posting directly to /ui/remember with automatic secret redaction.",
            "ฟอร์มไร้ JS ส่งตรงเข้า /ui/remember พร้อมปิดบังความลับอัตโนมัติ"
        ),
        lang.t("Title", "หัวข้อ"),
        lang.t("e.g. Deploy checklist", "เช่น เช็กลิสต์ก่อนดีพลอย"),
        lang.t("Namespace / Scope", "ขอบเขต (Scope)"),
        lang.t("Memory content", "รายละเอียดความจำ"),
        lang.t(
            "Write a fact, decision, bug fix, or standing rule...",
            "เขียนข้อเท็จจริง การตัดสินใจ วิธีแก้บั๊ก หรือกฎประจำ..."
        ),
        lang.t("Kind", "ประเภท"),
        lang.t("Tags (comma-separated)", "แท็ก (คั่นด้วยจุลภาค)"),
        lang.t("Pin as standing rule", "ปักหมุดเป็นกฎประจำ"),
        lang.t("Save Memory", "บันทึกความจำ"),
        lang.t("Recall, Self-Heal & Connect AI", "ค้นหา ซ่อมบำรุง และเชื่อมต่อ AI"),
        lang.t(
            "Search memories, run deterministic Brain Heal, or wire local MCP AI clients.",
            "ค้นหาความจำ รันการซ่อมบำรุงสมอง หรือเชื่อมต่อไคลเอนต์ AI MCP"
        ),
        lang.t("Recall query", "คำค้นหาความจำ"),
        lang.t("Search across EN & Thai memories...", "ค้นหาความจำทั้งไทยและอังกฤษ..."),
        lang.t("Scope filter", "กรองตาม Scope"),
        lang.t("Search Brain", "ค้นหาในสมอง"),
        lang.t("Brain Heal mode", "โหมดซ่อมบำรุงสมอง"),
        lang.t("Dry-run diagnostic (safe)", "ตรวจสุขภาพก่อน (ไม่แก้ไฟล์)"),
        lang.t("Heal & compact now", "ซ่อมบำรุงและบีบอัดทันที"),
        lang.t("Run Brain Heal", "รัน Brain Heal"),
        lang.t("MCP AI Client", "ไคลเอนต์ AI MCP"),
        lang.t("Connect AI Client", "เชื่อมต่อ AI"),
    )
}

fn render_workspace_forms(ctx: &NavCtx<'_>, query: &SsrStudioQuery, target_tab: UiTab) -> String {
    let lang = ctx.lang;
    let hidden = ctx.hidden_inputs(target_tab);
    let drift_val = html_escape(query.drift.as_deref().unwrap_or(""));

    format!(
        "<div class=\"grid-3\">\
           <div class=\"card\">\
             <h3>{}</h3>\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/workspace/task-start\">\
               {hidden}\
               <label class=\"fld\">{}<input type=\"text\" name=\"title\" placeholder=\"{}\" required></label>\
               <label class=\"fld\">{}<textarea name=\"goal\" placeholder=\"{}\" required></textarea></label>\
               <div class=\"form-row\">\
                 <label class=\"fld\">Agent ID<input type=\"text\" name=\"agent_id\" value=\"main\"></label>\
                 <label class=\"fld\">{}<select name=\"priority\">\
                   <option value=\"normal\">normal</option>\
                   <option value=\"high\">high</option>\
                   <option value=\"urgent\">urgent</option>\
                 </select></label>\
               </div>\
               <button type=\"submit\" class=\"btn btn-primary\">{}</button>\
             </form>\
           </div>\
           <div class=\"card\">\
             <h3>{}</h3>\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/workspace/task-interrupt\">\
               {hidden}\
               <label class=\"fld\">{}<input type=\"text\" name=\"new_title\" placeholder=\"{}\" required></label>\
               <label class=\"fld\">{}<input type=\"text\" name=\"new_goal\" placeholder=\"{}\" required></label>\
               <label class=\"fld\">{}<input type=\"text\" name=\"checkpoint_summary\" placeholder=\"{}\"></label>\
               <label class=\"fld\">{}<input type=\"text\" name=\"interrupt_reason\" placeholder=\"{}\"></label>\
               <button type=\"submit\" class=\"btn btn-amber\">{}</button>\
             </form>\
             <hr style=\"border:0;border-top:1px solid var(--border);margin:12px 0\">\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/workspace/task-complete\">\
               {hidden}\
               <label class=\"fld\">{}<input type=\"text\" name=\"completion_summary\" placeholder=\"{}\"></label>\
               <div class=\"form-row\">\
                 <label class=\"chk\"><input type=\"checkbox\" name=\"auto_pullback\" value=\"true\" checked> {}</label>\
                 <label class=\"chk\"><input type=\"checkbox\" name=\"clear_task_temp_memory\" value=\"true\"> {}</label>\
               </div>\
               <button type=\"submit\" class=\"btn btn-emerald\">{}</button>\
             </form>\
           </div>\
           <div class=\"card\">\
             <h3>{}</h3>\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/workspace/temp-write\">\
               {hidden}\
               <label class=\"fld\">{}<input type=\"text\" name=\"title\" placeholder=\"{}\" required></label>\
               <label class=\"fld\">{}<textarea name=\"content\" placeholder=\"{}\" required></textarea></label>\
               <div class=\"form-row\">\
                 <label class=\"fld\">{}<select name=\"kind\">\
                   <option value=\"scratch\">scratch</option>\
                   <option value=\"hypothesis\">hypothesis</option>\
                   <option value=\"observation\">observation</option>\
                   <option value=\"constraint\">constraint</option>\
                   <option value=\"checkpoint_note\">checkpoint_note</option>\
                   <option value=\"partial_result\">partial_result</option>\
                 </select></label>\
                 <label class=\"fld\">{}<select name=\"visibility\">\
                   <option value=\"subtree\">subtree</option>\
                   <option value=\"private\">private</option>\
                   <option value=\"shared\">shared</option>\
                 </select></label>\
               </div>\
               <button type=\"submit\" class=\"btn btn-cyan\">{}</button>\
             </form>\
             <hr style=\"border:0;border-top:1px solid var(--border);margin:12px 0\">\
             <form class=\"ssr-form\" method=\"POST\" action=\"/ui/workspace/check-drift\">\
               {hidden}\
               <label class=\"fld\">{}<input type=\"text\" name=\"message\" value=\"{drift_val}\" placeholder=\"{}\" required></label>\
               <button type=\"submit\" class=\"btn btn-rose\">{}</button>\
             </form>\
           </div>\
         </div>",
        lang.t("Start Task Frame", "เริ่มงานหลัก (Task Frame)"),
        lang.t("Task title", "ชื่องาน"),
        lang.t("e.g. Pure Rust SSR migration", "เช่น ย้าย UI เป็น Pure Rust SSR"),
        lang.t("Goal", "เป้าหมาย"),
        lang.t("Describe the main goal & acceptance criteria...", "ระบุเป้าหมายหลักของงาน..."),
        lang.t("Priority", "ความสำคัญ"),
        lang.t("Start Task", "เริ่มงาน"),
        lang.t("Interrupt & Complete Stack", "แทรกงานและปิดงานพร้อมดึงกลับ"),
        lang.t("Side-quest title", "ชื่องานแทรก"),
        lang.t("e.g. Urgent hotfix", "เช่น แก้บั๊กด่วน"),
        lang.t("Side-quest goal", "เป้าหมายงานแทรก"),
        lang.t("Fix blocker then return to main task", "แก้ปัญหาเฉพาะหน้าแล้วกลับงานหลัก"),
        lang.t("Checkpoint note for paused task", "บันทึกจุดค้างของงานเดิม"),
        lang.t("Where we paused...", "ค้างอยู่ที่ขั้นตอนไหน..."),
        lang.t("Interrupt reason", "เหตุผลที่แทรก"),
        lang.t("User asked an off-topic question", "ผู้ใช้ถามเรื่องนอกประเด็น"),
        lang.t("Push Interrupt onto Stack", "พักงานเดิมแล้วทำเรื่องแทรก"),
        lang.t("Completion summary", "สรุปผลการปิดงาน"),
        lang.t("Done, ready to pull back paused goal", "เสร็จแล้ว พร้อมดึงงานเดิมกลับมา"),
        lang.t("Auto pullback paused task", "ดึงงานเดิมกลับมาอัตโนมัติ"),
        lang.t("Clear task temp memory", "ล้างความจำชั่วคราวของงานนี้"),
        lang.t("Complete Active Task", "ปิดงานปัจจุบัน"),
        lang.t("Temp Scratchpad & Drift Guard", "ความจำชั่วคราวและตรวจหลุดประเด็น"),
        lang.t("Scratchpad title", "หัวข้อความจำชั่วคราว"),
        lang.t("e.g. Parser hypothesis", "เช่น สมมติฐานการแก้บั๊ก"),
        lang.t("Ephemeral note (TTL-bounded)", "บันทึกชั่วคราว (หมดอายุอัตโนมัติ)"),
        lang.t("Notes visible to subagents...", "โน้ตชั่วคราวสำหรับซับเอเจนต์..."),
        lang.t("Kind", "ประเภท"),
        lang.t("Visibility", "การมองเห็น"),
        lang.t("Write Temp Memory", "บันทึกความจำชั่วคราว"),
        lang.t("Check off-topic drift", "ตรวจข้อความว่าหลุดประเด็นหรือไม่"),
        lang.t("Paste a message to check against active goal...", "วางข้อความเพื่อตรวจกับงานปัจจุบัน..."),
        lang.t("Check Topic Drift", "ตรวจการหลุดประเด็น"),
    )
}

fn render_task_list(tasks: &[TaskFrame], empty_msg: &str) -> String {
    if tasks.is_empty() {
        return format!("<p class=\"sub\">{}</p>", html_escape(empty_msg));
    }
    let mut out = String::from("<ul class=\"list-clean\">");
    for task in tasks.iter().take(12) {
        let status_cls = match task.status.as_str() {
            "active" => "ok",
            "suspended" => "warn",
            _ => "",
        };
        let cp = task
            .checkpoint_summary
            .as_deref()
            .filter(|s| !s.trim().is_empty())
            .map(|c| {
                format!(
                    "<p style=\"margin:6px 0 0;font-size:0.82rem;color:#fde68a\">Checkpoint: {}</p>",
                    html_escape(c)
                )
            })
            .unwrap_or_default();
        let _ = write!(
            out,
            "<li class=\"item-box\">\
               <div class=\"item-head\">\
                 <strong>{}</strong>\
                 <span><span class=\"tag-chip {status_cls}\">{}</span> <span class=\"tag-chip\">{}</span></span>\
               </div>\
               <p style=\"margin:4px 0 0;font-size:0.84rem;color:#cbd5e1\">{}</p>\
               {cp}\
             </li>",
            html_escape(&task.title),
            html_escape(task.status.as_str()),
            html_escape(&task.agent_id),
            html_escape(&truncate_chars(&task.goal, 220)),
        );
    }
    out.push_str("</ul>");
    out
}

fn render_agent_tree_list(nodes: &[AgentTreeNode], lang: UiLang) -> String {
    if nodes.is_empty() {
        return format!(
            "<p class=\"sub\">{}</p>",
            html_escape(lang.t(
                "No subagents registered in this scope yet.",
                "ยังไม่มีเอเจนต์ลงทะเบียนในขอบเขตนี้"
            ))
        );
    }
    let flat = flatten_agent_tree(nodes, 32);
    let mut out = String::from("<ul class=\"list-clean\">");
    for item in flat {
        let pad = item.depth.min(5) * 18;
        let status_cls = match item.node.agent.status {
            AgentStatus::Active => "ok",
            AgentStatus::Paused => "warn",
            AgentStatus::Completed => "violet",
            AgentStatus::Cancelled => "err",
        };
        let owned = if item.node.agent.owned_paths.is_empty() {
            String::new()
        } else {
            format!(
                "<p style=\"margin:4px 0 0;font-size:0.78rem;color:#94a3b8\">owned: <code>{}</code></p>",
                html_escape(&item.node.agent.owned_paths.join(", "))
            )
        };
        let task_note = item
            .node
            .active_task_title
            .as_deref()
            .map(|t| format!(" · task: {}", html_escape(t)))
            .unwrap_or_default();
        let _ = write!(
            out,
            "<li class=\"item-box\" style=\"margin-left:{pad}px\">\
               <div class=\"item-head\">\
                 <strong>{} <span style=\"color:#94a3b8;font-weight:500\">({})</span></strong>\
                 <span class=\"tag-chip {status_cls}\">{}</span>\
               </div>\
               <p style=\"margin:2px 0 0;font-size:0.8rem;color:#cbd5e1\">scope: <code>{}</code> · temp: {} · paused: {}{task_note}</p>\
               {owned}\
             </li>",
            html_escape(&item.node.agent.agent_id),
            html_escape(&item.node.agent.role),
            html_escape(item.node.agent.status.as_str()),
            html_escape(&item.node.agent.scope),
            item.node.temp_memory_count,
            item.node.suspended_task_count,
        );
    }
    out.push_str("</ul>");
    out
}

fn render_temp_memories_list(items: &[TempMemoryItem], lang: UiLang) -> String {
    if items.is_empty() {
        return format!(
            "<p class=\"sub\">{}</p>",
            html_escape(lang.t(
                "No live ephemeral temp memories in this scope.",
                "ยังไม่มีความจำชั่วคราวที่ยังใช้งานอยู่ในขอบเขตนี้"
            ))
        );
    }
    let mut out = String::from("<ul class=\"list-clean\">");
    for item in items.iter().take(15) {
        let _ = write!(
            out,
            "<li class=\"item-box\">\
               <div class=\"item-head\">\
                 <strong>{}</strong>\
                 <span><span class=\"tag-chip violet\">{}</span> <span class=\"tag-chip\">{}</span></span>\
               </div>\
               <p style=\"margin:4px 0 0;font-size:0.84rem;color:#cbd5e1\">{}</p>\
               <p style=\"margin:4px 0 0;font-size:0.76rem;color:#94a3b8\">agent: <code>{}</code> · expires: {}</p>\
             </li>",
            html_escape(&item.title),
            html_escape(item.kind.as_str()),
            html_escape(item.visibility.as_str()),
            html_escape(&truncate_chars(&item.content, 200)),
            html_escape(&item.agent_id),
            html_escape(&item.expires_at),
        );
    }
    out.push_str("</ul>");
    out
}

fn render_drift_result(assessment: &TopicDriftAssessment, lang: UiLang) -> String {
    let (level_label, badge_cls) = match assessment.drift_level {
        DriftLevel::Aligned => ("aligned", "ok"),
        DriftLevel::SlightTangent => ("slight_tangent", "warn"),
        DriftLevel::OffTopicInterrupt => ("off_topic_interrupt", "err"),
        DriftLevel::ReturnSignal => ("return_signal", "violet"),
    };
    let action_label = match assessment.recommended_action {
        DriftRecommendedAction::ContinueActive => "continue_active",
        DriftRecommendedAction::SuggestInterrupt => "suggest_interrupt",
        DriftRecommendedAction::PullbackToSuspended => "pullback_to_suspended",
        DriftRecommendedAction::None => "none",
    };
    let pullback_html = assessment
        .pullback_prompt
        .as_deref()
        .map(|p| {
            format!(
                "<p style=\"margin:8px 0 0;padding:8px 10px;border-radius:8px;background:#1e1b4b;color:#e0e7ff;font-size:0.84rem\">{}</p>",
                html_escape(p)
            )
        })
        .unwrap_or_default();

    format!(
        "<div class=\"card\" style=\"border-color:var(--cyan)\">\
           <div class=\"item-head\">\
             <h3>{}</h3>\
             <span><span class=\"tag-chip {badge_cls}\">{level_label}</span> <span class=\"tag-chip\">{action_label}</span></span>\
           </div>\
           <p style=\"margin:4px 0 0;font-size:0.88rem\">{} (score: {:.2})</p>\
           {pullback_html}\
         </div>",
        lang.t("Topic Drift Assessment", "ผลตรวจสอบการหลุดประเด็น"),
        html_escape(&assessment.reason),
        assessment.similarity_score
    )
}

fn render_recall_hits(hits: &[MemoryRecallHit], query_text: &str, lang: UiLang) -> String {
    let mut out = format!(
        "<div class=\"card\" style=\"border-color:var(--violet)\">\
           <h3>{} <code>{}</code> ({})</h3>",
        lang.t("Recall Results for", "ผลการค้นหาความจำสำหรับ"),
        html_escape(query_text),
        format_num(hits.len())
    );
    if hits.is_empty() {
        let _ = write!(
            out,
            "<p class=\"sub\">{}</p></div>",
            lang.t("No matching memories found.", "ไม่พบความจำที่ตรงกับคำค้น")
        );
        return out;
    }
    out.push_str("<ul class=\"list-clean\">");
    for hit in hits {
        let title = if hit.item.title.trim().is_empty() {
            truncate_chars(hit.item.content.trim(), 72)
        } else {
            hit.item.title.clone()
        };
        let _ = write!(
            out,
            "<li class=\"item-box\">\
               <div class=\"item-head\">\
                 <strong>{}</strong>\
                 <span><span class=\"tag-chip violet\">{}</span> <span class=\"tag-chip ok\">score {:.2}</span></span>\
               </div>\
               <p style=\"margin:4px 0 0;font-size:0.84rem;color:#cbd5e1\">{}</p>\
               <p style=\"margin:4px 0 0;font-size:0.76rem;color:#94a3b8\">scope: <code>{}</code> · id: <code>{}</code></p>\
             </li>",
            html_escape(&title),
            html_escape(hit.item.kind.as_str()),
            hit.score,
            html_escape(&truncate_chars(&hit.item.content, 260)),
            html_escape(&hit.item.namespace),
            html_escape(&hit.item.id),
        );
    }
    out.push_str("</ul></div>");
    out
}

fn render_skills_panel(skills: &[SkillPlaybook], lang: UiLang) -> String {
    let mut out = format!(
        "<div class=\"card\">\
           <h2>{} ({})</h2>\
           <p class=\"sub\">{}</p>",
        lang.t("Procedural Skill Tiers (Lv.0–Lv.3)", "ระดับทักษะอัตโนมัติ (Lv.0–Lv.3)"),
        format_num(skills.len()),
        lang.t(
            "Compiled offline from recurring workflows and execution outcomes.",
            "สกัดแบบออฟไลน์จากขั้นตอนการทำงานซ้ำและผลลัพธ์การใช้งานจริง"
        )
    );
    if skills.is_empty() {
        let _ = write!(
            out,
            "<p class=\"sub\">{}</p></div>",
            lang.t(
                "No mined skills yet. Run Brain Heal to compile procedural playbooks.",
                "ยังไม่มีทักษะที่สกัดไว้ รัน Brain Heal เพื่อสร้างเพลย์บุ๊กทักษะ"
            )
        );
        return out;
    }
    out.push_str("<ul class=\"list-clean\">");
    for sk in skills.iter().take(16) {
        let tier_cls = match sk.level {
            SkillLevel::Lv3Verified => "ok",
            SkillLevel::Lv2Trusted => "violet",
            SkillLevel::Lv1Draft => "warn",
            SkillLevel::Lv0Quarantined => "err",
        };
        let steps_preview = sk
            .steps
            .iter()
            .take(3)
            .map(|s| format!("<li>{}</li>", html_escape(&truncate_chars(s, 140))))
            .collect::<String>();
        let _ = write!(
            out,
            "<li class=\"item-box\">\
               <div class=\"item-head\">\
                 <strong>{}</strong>\
                 <span><span class=\"tag-chip {tier_cls}\">Lv.{} · {}</span> <span class=\"tag-chip\">{}</span></span>\
               </div>\
               <p style=\"margin:2px 0 6px;font-size:0.78rem;color:#94a3b8\">scope: <code>{}</code> · confidence: {:.0}% · worked: {}</p>\
               <ol style=\"margin:0;padding-left:18px;font-size:0.82rem;color:#cbd5e1\">{steps_preview}</ol>\
             </li>",
            html_escape(&sk.title),
            sk.level.as_u8(),
            html_escape(sk.level.as_str()),
            html_escape(sk.status.as_str()),
            html_escape(&sk.scope),
            sk.confidence * 100.0,
            sk.exec_stats.worked_count,
        );
    }
    out.push_str("</ul></div>");
    out
}

fn render_health_panel(report: &BrainHealthReport, pro: bool, lang: UiLang) -> String {
    let grade_cls = if report.health_score >= 85 {
        "ok"
    } else if report.health_score >= 60 {
        "warn"
    } else {
        "err"
    };
    let mut out = format!(
        "<div class=\"card\">\
           <div class=\"item-head\">\
             <h2>{}</h2>\
             <span class=\"tag-chip {grade_cls}\">{} {} / 100 ({})</span>\
           </div>\
           <p class=\"sub\">{}</p>\
           <div class=\"kpi-grid\">\
             <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div></div>\
             <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div></div>\
             <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div></div>\
             <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div></div>\
           </div>",
        lang.t("Brain Health & Self-Healing (Dry-Run)", "สุขภาพสมองและการซ่อมบำรุง (Dry-Run)"),
        lang.t("Score", "คะแนน"),
        report.health_score,
        html_escape(&report.health_grade),
        lang.t(
            "Zero-LLM deterministic diagnostics: MemShift stale repair briefs, contradictions, and duplicates.",
            "ตรวจสุขภาพแบบไม่ใช้ LLM: ตรวจความจำล้าสมัย ความขัดแย้ง และข้อมูลซ้ำซ้อน"
        ),
        lang.t("Stale Derived", "ความจำล้าสมัย"),
        format_num(report.stale_count),
        lang.t("Contradictions", "ความขัดแย้ง"),
        format_num(report.contradictions.len()),
        lang.t("Duplicate Clusters", "กลุ่มข้อมูลซ้ำ"),
        format_num(report.duplicate_clusters_found),
        lang.t("Standing Rules", "กฎประจำ"),
        format_num(report.standing_rules_count),
    );

    if !report.recommendations.is_empty() {
        out.push_str("<ul class=\"list-clean\" style=\"margin-bottom:12px\">");
        for rec in report.recommendations.iter().take(5) {
            let _ = write!(out, "<li class=\"item-box\">{}</li>", html_escape(rec));
        }
        out.push_str("</ul>");
    }

    if pro && !report.stale_repair_briefs.is_empty() {
        let _ = write!(
            out,
            "<h3>{}</h3><ul class=\"list-clean\">",
            lang.t("MemShift Stale Repair Briefs", "รายการซ่อมความจำล้าสมัย (MemShift)")
        );
        for brief in report.stale_repair_briefs.iter().take(8) {
            let _ = write!(
                out,
                "<li class=\"item-box\">\
                   <div class=\"item-head\"><strong>{}</strong><span class=\"tag-chip warn\">{}</span></div>\
                   <p style=\"margin:4px 0 0;font-size:0.82rem;color:#cbd5e1\">{}</p>\
                 </li>",
                html_escape(&brief.title),
                html_escape(&brief.scope),
                html_escape(&brief.recommended_action),
            );
        }
        out.push_str("</ul>");
    }

    out.push_str("</div>");
    out
}

fn render_active_memories_panel(memories: &[MemoryItem], lang: UiLang) -> String {
    let mut out = format!(
        "<div class=\"card\">\
           <h2>{} ({})</h2>",
        lang.t("Active Second Brain Memories", "ความจำสมองที่สองที่ใช้งานอยู่"),
        format_num(memories.len())
    );
    if memories.is_empty() {
        let _ = write!(
            out,
            "<p class=\"sub\">{}</p></div>",
            lang.t(
                "No memories stored in this scope yet.",
                "ยังไม่มีความจำที่บันทึกไว้ในขอบเขตนี้"
            )
        );
        return out;
    }
    out.push_str("<ul class=\"list-clean\">");
    for mem in memories.iter().take(20) {
        let title = if mem.title.trim().is_empty() {
            truncate_chars(mem.content.trim(), 72)
        } else {
            mem.title.clone()
        };
        let pin_chip = if mem.pinned {
            " <span class=\"tag-chip warn\">pinned</span>"
        } else {
            ""
        };
        let stale_chip = if !mem.repair_state.is_fresh() {
            " <span class=\"tag-chip err\">stale</span>"
        } else {
            ""
        };
        let _ = write!(
            out,
            "<li class=\"item-box\">\
               <div class=\"item-head\">\
                 <strong>{}</strong>\
                 <span><span class=\"tag-chip violet\">{}</span>{pin_chip}{stale_chip}</span>\
               </div>\
               <p style=\"margin:4px 0 0;font-size:0.84rem;color:#cbd5e1\">{}</p>\
               <p style=\"margin:4px 0 0;font-size:0.76rem;color:#94a3b8\">scope: <code>{}</code> · id: <code>{}</code></p>\
             </li>",
            html_escape(&title),
            html_escape(mem.kind.as_str()),
            html_escape(&truncate_chars(&mem.content, 240)),
            html_escape(&mem.namespace),
            html_escape(&mem.id),
        );
    }
    out.push_str("</ul></div>");
    out
}

struct SessionMetrics {
    sessions_count: usize,
    total_messages: usize,
    pairs_n: usize,
    sources_count: usize,
    ocr_line: String,
    scene_html: String,
    gw: usize,
    gd: usize,
    sh: usize,
    recs_html: String,
    more_html: String,
    sources_html: String,
    recent_html: String,
}

fn collect_session_metrics(paths: &StorePaths, lang: UiLang) -> Result<SessionMetrics> {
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
        let en = "Nothing collected yet. Run: panyaforge collect";
        let th = "ยังไม่ได้เก็บข้อมูล รันคำสั่ง: panyaforge collect";
        let vis = lang.t(en, th);
        let _ = write!(
            sources_html,
            "<tr><td colspan=\"4\"><span data-en=\"{en}\" data-th=\"{th}\">{vis}</span></td></tr>"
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
        let en = "No conversations yet.";
        let th = "ยังไม่มีประวัติการสนทนา";
        let vis = lang.t(en, th);
        let _ = write!(
            recent_html,
            "<tr><td colspan=\"3\"><span data-en=\"{en}\" data-th=\"{th}\">{vis}</span></td></tr>"
        );
    }

    let counts = load_or_compute_profile(paths)?;
    let legacy_train_lines = count_non_empty_lines(&paths.root.join("train.jsonl"));
    let pairs_n = legacy_train_lines.max(counts.total_pairs);

    let recs = build_recommendations(&counts);
    let recs_html = render_recommendations_localized(&recs, lang);

    let have_sources: HashSet<String> = per_agent.keys().cloned().collect();
    let more_html = render_more_sources_html(&have_sources, lang);

    let (scene_html, gw, gd) = render_scene(&agents, total_messages, pairs_n);
    let sh = (((gw + gd) as f64) * 0.34 + 140.0).round() as usize;

    let ocr_line = match (counts.ocr_pairs > 0, counts.asr_pairs > 0) {
        (true, true) => {
            let o = format_num(counts.ocr_pairs);
            let a = format_num(counts.asr_pairs);
            let en = format!("Also indexed {o} OCR image pairs and {a} ASR audio clips.");
            let th = format!("รวมถึงภาพเอกสาร OCR {o} คู่ และไฟล์เสียง ASR {a} คู่");
            html_escape(lang.t(&en, &th))
        }
        (true, false) => {
            let o = format_num(counts.ocr_pairs);
            let en = format!("Also indexed {o} OCR image pairs for training.");
            let th = format!("รวมถึงภาพเอกสารพร้อมข้อความเฉลย {o} คู่สำหรับฝึก OCR");
            html_escape(lang.t(&en, &th))
        }
        (false, true) => {
            let a = format_num(counts.asr_pairs);
            let en = format!("Also indexed {a} ASR audio transcripts for training.");
            let th = format!("รวมถึงไฟล์เสียงพร้อมข้อความถอดเสียง {a} คู่สำหรับฝึก ASR");
            html_escape(lang.t(&en, &th))
        }
        (false, false) => String::new(),
    };

    Ok(SessionMetrics {
        sessions_count: files.len(),
        total_messages,
        pairs_n,
        sources_count: per_agent.len(),
        ocr_line,
        scene_html,
        gw,
        gd,
        sh,
        recs_html,
        more_html,
        sources_html,
        recent_html,
    })
}

fn render_foundry_stage_card(metrics: &SessionMetrics, lang: UiLang) -> String {
    format!(
        "<div class=\"card\">\
           <h2>{}</h2>\
           <p class=\"sub\">{}</p>\
           <div class=\"stage-wrap\">\
             <div class=\"stage\" style=\"height:{}px\">\
               <div class=\"floor\" style=\"width:{}px;height:{}px\">{}</div>\
             </div>\
           </div>\
         </div>",
        lang.t(
            "3D Isometric Foundry Floor (Pure CSS · Zero JS)",
            "สายการผลิตโรงงานปัญญา 3 มิติ (Pure CSS · ไร้ JS)"
        ),
        lang.t(
            "Live agent intake belts, PanyaForge foundry core, HF Model Dock, Multi-Platform Serving Bay, and Second Brain MCP Vault.",
            "สายพานรับข้อมูลจากเอเจนต์ โรงหลอมปัญญา แท่นโมเดล HF แท่นเสิร์ฟโมเดล และห้องนิรภัยสมองที่สอง MCP"
        ),
        metrics.sh,
        metrics.gw,
        metrics.gd,
        metrics.scene_html
    )
}

fn render_sources_and_recent_cards(metrics: &SessionMetrics, lang: UiLang) -> String {
    format!(
        "<div class=\"grid-2\">\
           <div class=\"card\">\
             <h2>{}</h2>\
             <table>\
               <thead><tr><th>{}</th><th style=\"text-align:right\">{}</th><th style=\"text-align:right\">{}</th><th>{}</th></tr></thead>\
               <tbody>{}</tbody>\
             </table>\
             <h3 style=\"margin-top:16px\">{}</h3>\
             <ul class=\"list-clean\" style=\"font-size:0.84rem;color:#cbd5e1\">{}</ul>\
           </div>\
           <div class=\"card\">\
             <h2>{}</h2>\
             <table>\
               <thead><tr><th>{}</th><th>{}</th><th>{}</th></tr></thead>\
               <tbody>{}</tbody>\
             </table>\
           </div>\
         </div>",
        lang.t("Connected AI Sources", "แหล่งข้อมูล AI ที่เชื่อมต่อ"),
        lang.t("Agent", "เอเจนต์"),
        lang.t("Sessions", "เซสชัน"),
        lang.t("Messages", "ข้อความ"),
        lang.t("Share", "สัดส่วน"),
        metrics.sources_html,
        lang.t("Connect More Sources", "เชื่อมต่อแหล่งข้อมูลเพิ่ม"),
        metrics.more_html,
        lang.t("Recent Conversations", "บทสนทนาล่าสุด"),
        lang.t("Time", "เวลา"),
        lang.t("Source", "แหล่งที่มา"),
        lang.t("First Prompt", "คำถามแรก"),
        metrics.recent_html,
    )
}

/// Render the 100% Pure Rust Server-Side Rendered (SSR) PanyaForge Studio page:
/// inline CSS + Pure Rust SVG Living Cortex + 3D Pure CSS Foundry + zero-JS HTML forms.
/// Contains ZERO `<script>` tags and ZERO bytes of JavaScript.
pub fn render_ssr_studio(
    paths: &StorePaths,
    query: &SsrStudioQuery,
    live_mode: bool,
) -> Result<String> {
    let lang = UiLang::from_opt(query.lang.as_deref());
    let mode = UiMode::from_opt(query.mode.as_deref());
    let tab = UiTab::from_opt(query.tab.as_deref());
    let scope_opt = query
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let scope_vec = scope_opt.map(|s| vec![s.to_string()]);
    let ctx = NavCtx {
        lang,
        mode,
        scope: scope_opt,
    };

    let metrics = collect_session_metrics(paths, lang)?;

    let brain: BrainOverview = if let Some(ref sc) = scope_vec {
        brain_overview_scoped(paths, Some(sc)).unwrap_or_default()
    } else {
        brain_overview(paths).unwrap_or_default()
    };

    let workspace = workspace_overview_scoped(paths, scope_opt, None, None).unwrap_or(
        WorkspaceOverview {
            scope: scope_opt.map(str::to_string),
            conversation_id: None,
            active_agents_count: 0,
            total_agents_count: 0,
            ownership_conflicts: Vec::new(),
            agent_tree: Vec::new(),
            active_tasks: Vec::new(),
            suspended_tasks: Vec::new(),
            live_temp_memories_count: 0,
        },
    );

    let heal_cfg = BrainHealConfig {
        dry_run: true,
        scope: scope_opt.map(str::to_string),
        ..Default::default()
    };
    let health = run_brain_heal_scoped(paths, &heal_cfg, None).unwrap_or(BrainHealthReport {
        dry_run: true,
        computed_at: Local::now().to_rfc3339(),
        health_score: 100,
        health_grade: "A+".to_string(),
        total_memories: brain.memories_count,
        active_memories: brain.memories_count,
        stale_count: 0,
        falsified_dead_ends_count: 0,
        standing_rules_count: brain.pinned_memories,
        expired_found: 0,
        expired_pruned: 0,
        duplicate_clusters_found: 0,
        duplicates_compacted: 0,
        skills_compiled: 0,
        ram_sessions_evicted: 0,
        stale_repair_briefs: Vec::new(),
        contradictions: Vec::new(),
        duplicate_clusters: Vec::new(),
        recommendations: Vec::new(),
    });

    let skills = load_mined_skills(paths, scope_vec.as_deref()).unwrap_or_default();
    let active_memories = list_active_memories(paths, scope_opt).unwrap_or_default();
    let temp_memories = read_temp_memories_scoped(
        paths,
        &TempMemoryReadQuery {
            scope: scope_opt.map(str::to_string),
            limit: Some(20),
            ..Default::default()
        },
        None,
    )
    .unwrap_or_default();

    let recall_hits = query
        .q
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|q_text| {
            let hits = recall_scoped(
                paths,
                &RecallQuery {
                    query: q_text.to_string(),
                    namespace: scope_opt.map(str::to_string),
                    kind: None,
                    tags: Vec::new(),
                    source_agent: None,
                    pinned_only: false,
                    top_k: 12,
                    include_expired: false,
                    as_of: None,
                },
                None,
            )
            .unwrap_or_default();
            (q_text.to_string(), hits)
        });

    let drift_assessment = query
        .drift
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|msg| {
            check_topic_drift_scoped(
                paths,
                &TopicDriftRequest {
                    scope: scope_opt.map(str::to_string),
                    conversation_id: None,
                    agent_id: None,
                    message: msg.to_string(),
                    lang: Some(lang.code().to_string()),
                },
                None,
            )
            .ok()
        });

    let cortex_svg = render_cortex_svg(paths, scope_opt);
    let now_str = Local::now().format("%Y-%m-%d %H:%M").to_string();
    let store_html = html_escape(&paths.root.display().to_string());
    let version_html = html_escape(VERSION);

    let mut body = String::with_capacity(32_768);

    // Topbar
    let mode_badge = if live_mode {
        format!(
            "<span class=\"pill live\">● {}</span>",
            lang.t("Live Local Server", "เซิร์ฟเวอร์โลคัลสด")
        )
    } else {
        format!(
            "<span class=\"pill static\">◆ {}</span>",
            lang.t("Static Snapshot", "สแนปช็อตออฟไลน์")
        )
    };
    let _ = write!(
        body,
        "<header class=\"topbar\">\
           <div class=\"brand\">\
             <div class=\"brand-mark\">PF</div>\
             <div>\
               <h1>{APP_NAME} Studio <span style=\"color:#a78bfa;font-weight:600;font-size:0.86rem\">v{version_html}</span></h1>\
               <small>{}</small>\
             </div>\
           </div>\
           <div class=\"badges\">\
             <span class=\"pill rust\">100% Pure Rust SSR · Zero JS</span>\
             {mode_badge}\
           </div>\
         </header>",
        lang.t(
            "Local Second Brain · Multi-Agent Workspace · AI Foundry",
            "สมองที่สองแบบโลคัล · พื้นที่ทำงานหลายเอเจนต์ · โรงงานปัญญา"
        )
    );

    // Navigation Tabs + Bilingual / Mode Toggles + Scope Filter
    let nav_items: [(UiTab, &str, &str); 4] = [
        (UiTab::Overview, "Overview", "ภาพรวม"),
        (UiTab::Workspace, "Workspace", "พื้นที่ทำงานเอเจนต์"),
        (UiTab::Brain, "Second Brain", "สมองที่สอง"),
        (UiTab::Telemetry, "Telemetry", "สถิติและข้อมูล"),
    ];
    body.push_str("<nav class=\"controls-bar\" aria-label=\"Studio Navigation\"><div class=\"tabs\">");
    for (t_kind, en, th) in nav_items {
        let active = if tab == t_kind { " active" } else { "" };
        let href = html_escape(&ctx.href(lang, mode, t_kind, scope_opt));
        let _ = write!(
            body,
            "<a class=\"tab-link{active}\" href=\"{href}\">{}</a>",
            lang.t(en, th)
        );
    }
    body.push_str("</div><div class=\"toggles\">");

    let en_href = html_escape(&ctx.href(UiLang::En, mode, tab, scope_opt));
    let th_href = html_escape(&ctx.href(UiLang::Th, mode, tab, scope_opt));
    let simple_href = html_escape(&ctx.href(lang, UiMode::Simple, tab, scope_opt));
    let pro_href = html_escape(&ctx.href(lang, UiMode::Pro, tab, scope_opt));
    let scope_val = html_escape(scope_opt.unwrap_or(""));

    let _ = write!(
        body,
        "<a class=\"toggle-link{}\" href=\"{en_href}\">EN</a>\
         <a class=\"toggle-link{}\" href=\"{th_href}\">ไทย</a>\
         <a class=\"toggle-link{}\" href=\"{simple_href}\">{}</a>\
         <a class=\"toggle-link{}\" href=\"{pro_href}\">{}</a>\
         <form class=\"scope-form\" method=\"GET\" action=\"/\">\
           <input type=\"hidden\" name=\"lang\" value=\"{}\">\
           <input type=\"hidden\" name=\"mode\" value=\"{}\">\
           <input type=\"hidden\" name=\"tab\" value=\"{}\">\
           <input type=\"text\" name=\"scope\" value=\"{scope_val}\" placeholder=\"{}\" aria-label=\"Scope filter\">\
           <button type=\"submit\" class=\"btn\">{}</button>\
         </form>\
         </div></nav>",
        if lang == UiLang::En { " active" } else { "" },
        if lang == UiLang::Th { " active" } else { "" },
        if mode == UiMode::Simple { " active" } else { "" },
        lang.t("Simple", "โหมดง่าย"),
        if mode == UiMode::Pro { " active" } else { "" },
        lang.t("Pro", "โหมดโปร"),
        lang.code(),
        mode.code(),
        tab.code(),
        lang.t("Filter scope...", "กรอง Scope..."),
        lang.t("Apply", "กรอง"),
    );

    if let Some(notice) = query.notice.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        let _ = write!(body, "<div class=\"notice\" role=\"status\">{}</div>", html_escape(notice));
    }

    if !live_mode {
        let _ = write!(
            body,
            "<div class=\"static-banner\">{} <code>panyaforge serve</code></div>",
            lang.t(
                "Viewing static HTML snapshot. For live interactive zero-JS POST controls, run:",
                "กำลังดูหน้าสแนปช็อตออฟไลน์ หากต้องการใช้งานฟอร์ม POST สดแบบไร้ JS ให้รัน:"
            )
        );
    }

    // Hero KPI Strip (always visible)
    let health_cls = if health.health_score >= 85 {
        "good"
    } else if health.health_score >= 60 {
        "warn"
    } else {
        "alert"
    };
    let conflict_cls = if workspace.ownership_conflicts.is_empty() {
        "good"
    } else {
        "alert"
    };
    let sessions_sub = format!(
        "{} {}",
        format_num(metrics.sessions_count),
        lang.t("sessions", "เซสชัน")
    );
    let sources_sub = format!(
        "{} {}",
        format_num(metrics.sources_count),
        lang.t("agents", "เอเจนต์")
    );
    let pairs_sub = if metrics.ocr_line.is_empty() {
        lang.t("Ready for local fine-tuning", "พร้อมสำหรับปรับแต่งโมเดลโลคัล")
            .to_string()
    } else {
        metrics.ocr_line.clone()
    };
    let _ = write!(
        body,
        "<section id=\"brain-telemetry-panel\" class=\"kpi-grid\">\
           <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div><div class=\"k-sub\">{sessions_sub} · {sources_sub}</div></div>\
           <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div><div class=\"k-sub\">pinned: {} · docs: {}</div></div>\
           <div class=\"kpi {health_cls}\"><div class=\"k-label\">{}</div><div class=\"k-val\">{} / 100</div><div class=\"k-sub\">grade {} · skills: {}</div></div>\
           <div class=\"kpi {conflict_cls}\"><div class=\"k-label\">{}</div><div class=\"k-val\">{} / {}</div><div class=\"k-sub\">tasks: {} · paused: {}</div></div>\
           <div class=\"kpi\"><div class=\"k-label\">{}</div><div class=\"k-val\">{}</div><div class=\"k-sub\">{pairs_sub}</div></div>\
         </section>",
        lang.t("Sessions & Messages", "เซสชันและข้อความ"),
        format_num(metrics.total_messages),
        lang.t("Second Brain Memories", "ความจำสมองที่สอง"),
        format_num(brain.memories_count),
        format_num(brain.pinned_memories),
        format_num(brain.documents_count),
        lang.t("Brain Health", "สุขภาพสมอง"),
        health.health_score,
        html_escape(&health.health_grade),
        format_num(skills.len()),
        lang.t("Active Agents", "เอเจนต์ที่ทำงานอยู่"),
        format_num(workspace.active_agents_count),
        format_num(workspace.total_agents_count),
        format_num(workspace.active_tasks.len()),
        format_num(workspace.suspended_tasks.len()),
        lang.t("Training Pairs", "คู่ข้อมูลฝึกโมเดล"),
        format_num(metrics.pairs_n),
    );

    if let Some((ref q_text, ref hits)) = recall_hits {
        body.push_str(&render_recall_hits(hits, q_text, lang));
    }
    if let Some(ref assessment) = drift_assessment {
        body.push_str(&render_drift_result(assessment, lang));
    }

    // Tab Body
    let is_pro = mode == UiMode::Pro;
    match tab {
        UiTab::Overview => {
            let _ = write!(
                body,
                "<section class=\"card\">\
                   <h2>{}</h2>\
                   <p class=\"sub\">{}</p>\
                   {cortex_svg}\
                 </section>",
                lang.t("Living Cortex Visualization", "แผนภาพสมองที่มีชีวิต (Living Cortex)"),
                lang.t(
                    "Live view of active memories, Lv.0–Lv.3 procedural skill tiers, and nested multi-agent trees.",
                    "มุมมองสดของความจำ ทักษะระดับ Lv.0–Lv.3 และโครงสร้างซับเอเจนต์แบบลำดับชั้น"
                )
            );

            body.push_str(&render_brain_forms(&ctx, query, UiTab::Overview));

            // Pure HTML5 <details> drawer exposes Workspace POST controls right from Overview
            let open_attr = if is_pro { " open" } else { "" };
            let _ = write!(
                body,
                "<details class=\"drawer\"{open_attr}>\
                   <summary>{}</summary>\
                   {}\
                 </details>",
                lang.t(
                    "Multi-Agent Workspace Controls (Task Stack · Temp Memory · Drift Guard)",
                    "แผงควบคุมพื้นที่ทำงานหลายเอเจนต์ (คิวงานแทรก · ความจำชั่วคราว · ตรวจหลุดประเด็น)"
                ),
                render_workspace_forms(&ctx, query, UiTab::Workspace)
            );

            body.push_str(&render_foundry_stage_card(&metrics, lang));

            let _ = write!(
                body,
                "<section class=\"card\">\
                   <h2>{}</h2>\
                   <p class=\"sub\">{}</p>\
                   <ul class=\"recs\">{}</ul>\
                 </section>",
                lang.t("Model & Fine-Tuning Recommendations", "คำแนะนำโมเดลและการปรับแต่ง"),
                lang.t(
                    "Tailored to your collected conversations and bilingual Thai/English ratio.",
                    "คำนวณจากประวัติบทสนทนาจริงและสัดส่วนภาษาไทย/อังกฤษของคุณ"
                ),
                metrics.recs_html
            );

            if is_pro {
                body.push_str(&render_health_panel(&health, true, lang));
                body.push_str(&render_sources_and_recent_cards(&metrics, lang));
            }
        }
        UiTab::Workspace => {
            let _ = write!(
                body,
                "<section class=\"card\">\
                   <h2>{}</h2>\
                   {cortex_svg}\
                 </section>",
                lang.t("Multi-Agent & Subagent Topology", "โครงสร้างเอเจนต์และซับเอเจนต์")
            );
            body.push_str(&render_workspace_forms(&ctx, query, UiTab::Workspace));

            let _ = write!(
                body,
                "<div class=\"grid-2\">\
                   <div class=\"card\">\
                     <h2>{} ({})</h2>{}\
                     <h3 style=\"margin-top:16px\">{} ({})</h3>{}\
                   </div>\
                   <div class=\"card\">\
                     <h2>{} ({})</h2>{}\
                     <h3 style=\"margin-top:16px\">{} ({})</h3>{}\
                   </div>\
                 </div>",
                lang.t("Active Tasks", "งานที่กำลังทำอยู่"),
                format_num(workspace.active_tasks.len()),
                render_task_list(
                    &workspace.active_tasks,
                    lang.t("No active tasks.", "ยังไม่มีงานที่กำลังทำอยู่")
                ),
                lang.t("Suspended Stack (Pullback Ready)", "งานที่พักไว้ (พร้อมดึงกลับมา)"),
                format_num(workspace.suspended_tasks.len()),
                render_task_list(
                    &workspace.suspended_tasks,
                    lang.t("No suspended tasks on the stack.", "ยังไม่มีงานที่พักไว้บนสแต็ก")
                ),
                lang.t("Agent / Subagent Tree", "ต้นไม้เอเจนต์และซับเอเจนต์"),
                format_num(workspace.total_agents_count),
                render_agent_tree_list(&workspace.agent_tree, lang),
                lang.t("Live Temp Memory Scratchpad", "ความจำชั่วคราวที่ยังใช้งานอยู่"),
                format_num(temp_memories.len()),
                render_temp_memories_list(&temp_memories, lang),
            );

            if !workspace.ownership_conflicts.is_empty() {
                let mut conf_html = String::from("<ul class=\"list-clean\">");
                for c in &workspace.ownership_conflicts {
                    let _ = write!(
                        conf_html,
                        "<li class=\"item-box\"><code>{}</code>: <strong>{}</strong> ↔ <strong>{}</strong> ({})</li>",
                        html_escape(&c.path),
                        html_escape(&c.owner_agent_id),
                        html_escape(&c.conflicting_agent_id),
                        html_escape(&c.scope),
                    );
                }
                conf_html.push_str("</ul>");
                let _ = write!(
                    body,
                    "<section class=\"card\" style=\"border-color:var(--rose)\"><h2>{}</h2>{conf_html}</section>",
                    lang.t("File Ownership Conflicts", "ไฟล์ที่มีการถือครองซ้ำซ้อน")
                );
            }
        }
        UiTab::Brain => {
            let _ = write!(
                body,
                "<section class=\"card\">\
                   <h2>{}</h2>\
                   {cortex_svg}\
                 </section>",
                lang.t("Second Brain Living Cortex", "สมองที่สองแบบ SVG สด")
            );
            body.push_str(&render_brain_forms(&ctx, query, UiTab::Brain));
            body.push_str(&render_health_panel(&health, is_pro, lang));
            body.push_str(&render_skills_panel(&skills, lang));
            body.push_str(&render_active_memories_panel(&active_memories, lang));
        }
        UiTab::Telemetry => {
            let _ = write!(
                body,
                "<section class=\"kpi-grid\">\
                   <div class=\"kpi\"><div class=\"k-label\">RAG Chunks</div><div class=\"k-val\">{}</div><div class=\"k-sub\">vocab: {} · dim: {}</div></div>\
                   <div class=\"kpi\"><div class=\"k-label\">GraphRAG Entities</div><div class=\"k-val\">{}</div><div class=\"k-sub\">edges: {} · communities: {}</div></div>\
                   <div class=\"kpi\"><div class=\"k-label\">Namespaces</div><div class=\"k-val\">{}</div><div class=\"k-sub\">{}</div></div>\
                   <div class=\"kpi\"><div class=\"k-label\">Embedding Provider</div><div class=\"k-val\" style=\"font-size:1.1rem\">{}</div><div class=\"k-sub\">100% Pure Rust</div></div>\
                 </section>",
                format_num(brain.rag_indexed_chunks),
                format_num(brain.rag_vocab_size),
                format_num(brain.rag_embedding_dim),
                format_num(brain.graph_entities),
                format_num(brain.graph_edges),
                format_num(brain.graph_communities),
                format_num(brain.namespaces.len()),
                html_escape(
                    &brain
                        .namespaces
                        .iter()
                        .take(4)
                        .cloned()
                        .collect::<Vec<_>>()
                        .join(", ")
                ),
                html_escape(if brain.rag_embedding_provider.is_empty() {
                    "local_hash"
                } else {
                    &brain.rag_embedding_provider
                })
            );
            body.push_str(&render_foundry_stage_card(&metrics, lang));
            body.push_str(&render_sources_and_recent_cards(&metrics, lang));
            let _ = write!(
                body,
                "<section class=\"card\">\
                   <h2>{}</h2>\
                   <ul class=\"recs\">{}</ul>\
                 </section>",
                lang.t("Training Recommendations", "คำแนะนำการฝึกโมเดล"),
                metrics.recs_html
            );
        }
    }

    // Footer
    let _ = write!(
        body,
        "<footer class=\"foot\">\
           <span>{APP_NAME} v{version_html} · Pure Rust SSR (Zero JS · Zero Python)</span>\
           <span>Store: <code>{store_html}</code> · Rendered: {now_str}</span>\
         </footer>"
    );

    let css = render_studio_css();
    Ok(format!(
        "<!doctype html>\n\
         <html lang=\"{}\">\n\
         <head>\n\
           <meta charset=\"utf-8\">\n\
           <meta name=\"viewport\" content=\"width=device-width,initial-scale=1\">\n\
           <title>{APP_NAME} Studio v{version_html}</title>\n\
           <style>{css}</style>\n\
         </head>\n\
         <body>\n\
           <main class=\"wrap\">{body}</main>\n\
         </body>\n\
         </html>\n",
        lang.code()
    ))
}

/// Render the complete PanyaForge HTML dashboard / live Studio page.
pub fn render_dashboard_html(paths: &StorePaths, live_mode: bool) -> Result<String> {
    render_ssr_studio(paths, &SsrStudioQuery::default(), live_mode)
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
            eprintln!(
                "warning: could not open browser for {}: {err}",
                page.display()
            );
        }
    }
    Ok(format!("PanyaForge page: {}", page.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::consolidate::{save_mined_skills, SkillPlaybook, SkillProvenance};
    use crate::brain::memory::remember;
    use crate::brain::types::{MemoryKind, RememberRequest};
    use crate::brain::workspace::{
        register_agent, start_task, write_temp_memory, AgentRegisterRequest, TaskStartRequest,
        TempMemoryKind, TempMemoryVisibility, TempMemoryWriteRequest,
    };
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
            assert!(
                gw >= 1000 && gd >= 350,
                "{label}: unexpected floor {gw}x{gd}"
            );
            assert!(
                html.contains("--c:#ff9d00"),
                "{label}: missing HF accent #ff9d00"
            );
            assert!(
                html.contains("HF Model Dock"),
                "{label}: missing HF Model Dock"
            );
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

        assert_no_tag_collisions(&[("claude-code".to_string(), 14, 620)], "1-agent");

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
        assert!(!xss_html.to_ascii_lowercase().contains("<script"));
        assert!(xss_html.contains("&lt;script&gt;alert(1)&lt;/script&gt;"));
        assert!(xss_html.contains("data-hf-download=\"org/&lt;script&gt;\""));
    }

    #[test]
    fn test_pure_rust_ssr_zero_script_tags_and_all_post_forms() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let html = render_dashboard_html(&paths, true).unwrap();
        let lower = html.to_ascii_lowercase();

        // Strictly ZERO <script> tags anywhere in rendered HTML!
        assert!(
            !lower.contains("<script"),
            "Pure Rust SSR UI must contain ZERO <script> tags"
        );
        assert!(
            !lower.contains("</script"),
            "Pure Rust SSR UI must contain ZERO </script> tags"
        );
        assert_eq!(lower.matches("<style").count(), 1);
        assert_eq!(lower.matches("</style").count(), 1);
        assert!(html.contains("<svg class=\"cortex-svg\""));
        assert!(html.contains("HF Model Dock"));
        assert!(html.contains("Serving Bay"));
        assert!(html.contains("Second Brain · MCP"));

        // Bilingual & mode & tab navigation links
        assert!(html.contains("lang=en"));
        assert!(html.contains("lang=th"));
        assert!(html.contains("mode=simple"));
        assert!(html.contains("mode=pro"));
        assert!(html.contains("tab=overview"));
        assert!(html.contains("tab=workspace"));
        assert!(html.contains("tab=brain"));
        assert!(html.contains("tab=telemetry"));

        // All 9 zero-JS POST form endpoints must be present
        for endpoint in [
            "action=\"/ui/remember\"",
            "action=\"/ui/recall\"",
            "action=\"/ui/heal\"",
            "action=\"/ui/connect-ai\"",
            "action=\"/ui/workspace/task-start\"",
            "action=\"/ui/workspace/task-interrupt\"",
            "action=\"/ui/workspace/task-complete\"",
            "action=\"/ui/workspace/temp-write\"",
            "action=\"/ui/workspace/check-drift\"",
        ] {
            assert!(
                html.contains(endpoint),
                "missing zero-JS POST form endpoint: {endpoint}"
            );
        }

        // Static dashboard write & render_live_app also have zero scripts
        let static_path = write_static_dashboard(&paths).unwrap();
        let static_html = fs::read_to_string(static_path).unwrap();
        assert!(!static_html.to_ascii_lowercase().contains("<script"));

        let live_html = render_live_app(&paths);
        assert!(!live_html.to_ascii_lowercase().contains("<script"));
        assert!(live_html.contains("PanyaForge"));

        let msg = show_dashboard(&paths, false).unwrap();
        assert!(msg.starts_with("PanyaForge page: "));
    }

    #[test]
    fn test_bilingual_en_th_and_tabs_and_modes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let en_html = render_ssr_studio(
            &paths,
            &SsrStudioQuery {
                lang: Some("en".to_string()),
                mode: Some("simple".to_string()),
                tab: Some("overview".to_string()),
                notice: Some("Saved memory cleanly".to_string()),
                ..Default::default()
            },
            true,
        )
        .unwrap();
        assert!(en_html.contains("<html lang=\"en\">"));
        assert!(en_html.contains("Saved memory cleanly"));
        assert!(en_html.contains("Living Cortex Visualization"));
        assert!(!en_html.to_ascii_lowercase().contains("<script"));

        let th_html = render_ssr_studio(
            &paths,
            &SsrStudioQuery {
                lang: Some("th".to_string()),
                mode: Some("pro".to_string()),
                tab: Some("brain".to_string()),
                ..Default::default()
            },
            true,
        )
        .unwrap();
        assert!(th_html.contains("<html lang=\"th\">"));
        assert!(th_html.contains("สมองที่สอง"));
        assert!(th_html.contains("บันทึกความจำเข้าสมองที่สอง"));
        assert!(!th_html.to_ascii_lowercase().contains("<script"));

        for tab in ["overview", "workspace", "brain", "telemetry"] {
            let tab_html = render_ssr_studio(
                &paths,
                &SsrStudioQuery {
                    lang: Some("en".to_string()),
                    mode: Some("pro".to_string()),
                    tab: Some(tab.to_string()),
                    ..Default::default()
                },
                true,
            )
            .unwrap();
            assert!(
                !tab_html.to_ascii_lowercase().contains("<script"),
                "tab {tab} must never contain <script>"
            );
        }
    }

    #[test]
    fn test_render_cortex_svg_live_memories_skills_agents_and_xss() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Deploy <script>alert(1)</script>".to_string()),
                content: "Always run cargo test before deploy".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                tags: vec!["deploy".to_string()],
                source_agent: Some("claude-code".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        save_mined_skills(
            &paths,
            &[
                SkillPlaybook {
                    id: "sk-1".to_string(),
                    title: "Rust <img onerror=alert(1)> CI".to_string(),
                    scope: "alpha".to_string(),
                    level: SkillLevel::Lv3Verified,
                    provenance: SkillProvenance::MinedSession,
                    steps: vec!["Run cargo clippy".to_string()],
                    confidence: 0.95,
                    ..Default::default()
                },
                SkillPlaybook {
                    id: "sk-2".to_string(),
                    title: "Draft skill".to_string(),
                    scope: "alpha".to_string(),
                    level: SkillLevel::Lv0Quarantined,
                    ..Default::default()
                },
            ],
        )
        .unwrap();

        register_agent(
            &paths,
            AgentRegisterRequest {
                scope: Some("alpha".to_string()),
                agent_id: "lead-<script>".to_string(),
                role: Some("orchestrator".to_string()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        register_agent(
            &paths,
            AgentRegisterRequest {
                scope: Some("alpha".to_string()),
                agent_id: "worker-ui".to_string(),
                parent_agent_id: Some("lead-<script>".to_string()),
                role: Some("ssr-engineer".to_string()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        start_task(
            &paths,
            TaskStartRequest {
                scope: Some("alpha".to_string()),
                agent_id: Some("worker-ui".to_string()),
                title: "Build Pure Rust SSR".to_string(),
                goal: "Remove all JS".to_string(),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        write_temp_memory(
            &paths,
            TempMemoryWriteRequest {
                scope: Some("alpha".to_string()),
                agent_id: Some("worker-ui".to_string()),
                kind: Some(TempMemoryKind::Observation),
                visibility: Some(TempMemoryVisibility::Subtree),
                title: "Temp note".to_string(),
                content: "Zero JS works cleanly".to_string(),
                ..Default::default()
            },
            None,
        )
        .unwrap();

        let svg = render_cortex_svg(&paths, Some("alpha"));
        let lower = svg.to_ascii_lowercase();
        assert!(svg.starts_with("<svg "));
        assert!(svg.ends_with("</svg>"));
        assert!(!lower.contains("<script"));
        assert!(!lower.contains("<img"));
        assert!(svg.contains("Lv.3 Verified"));
        assert!(svg.contains("Lv.0 Quarantined"));
        assert!(svg.contains("worker-ui"));
        assert!(svg.contains("lead-&lt;script&gt;"));
        assert!(svg.contains("Deploy &lt;script&gt;alert(1)"));
        assert!(svg.contains("Rust &lt;img"));

        let xss_scope_svg = render_cortex_svg(&paths, Some("<script>xss</script>"));
        assert!(!xss_scope_svg.to_ascii_lowercase().contains("<script"));
        assert!(xss_scope_svg.contains("&lt;script&gt;xss&lt;/script&gt;"));

        // Recall & drift queries via SsrStudioQuery render live results without JS
        let studio = render_ssr_studio(
            &paths,
            &SsrStudioQuery {
                lang: Some("en".to_string()),
                mode: Some("pro".to_string()),
                tab: Some("workspace".to_string()),
                scope: Some("alpha".to_string()),
                q: Some("deploy".to_string()),
                drift: Some("Let's talk about pizza recipes instead".to_string()),
                notice: Some("<b>XSS notice</b>".to_string()),
            },
            true,
        )
        .unwrap();
        assert!(!studio.to_ascii_lowercase().contains("<script"));
        assert!(studio.contains("Recall Results for"));
        assert!(studio.contains("Topic Drift Assessment"));
        assert!(studio.contains("&lt;b&gt;XSS notice&lt;/b&gt;"));
    }

    #[test]
    fn test_adversarial_xss_payloads_in_sessions_and_query() {
        let payload_script = "</script><img src=x onerror=alert(1)>";
        let payload_attr = "\" onclick=\"alert(1)";
        let payload_js_uri = "javascript:alert(1)";

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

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

        let html = render_ssr_studio(
            &paths,
            &SsrStudioQuery {
                lang: Some("en".to_string()),
                mode: Some("pro".to_string()),
                tab: Some("telemetry".to_string()),
                scope: Some(payload_attr.to_string()),
                notice: Some(payload_script.to_string()),
                ..Default::default()
            },
            true,
        )
        .unwrap();
        let html_lower = html.to_ascii_lowercase();

        assert!(!html_lower.contains("<script"));
        assert!(!html_lower.contains("</script"));
        assert!(!html_lower.contains("<img"));
        assert!(!html.contains(payload_script));
        assert!(!html.contains(payload_attr));
        assert!(!html_lower.contains("onclick=\""));
        assert!(!html_lower.contains("href=\"javascript:"));
        assert!(html.contains(&html_escape(payload_script)));
        assert!(html.contains(&html_escape(payload_attr)));
    }

    #[test]
    fn test_escape_helpers_preserve_json_and_neutralize_breakouts() {
        let payload = serde_json::json!({
            "line_sep": "before\u{2028}after",
            "para_sep": "before\u{2029}after",
            "breakout": "</script></style><script>alert(1)&x</script>",
        });
        let raw_json = serde_json::to_string(&payload).unwrap();
        let safe_json = escape_json_for_script(&raw_json);
        assert!(!safe_json.contains('<'));
        assert!(!safe_json.contains('>'));
        assert!(!safe_json.contains('&'));
        assert!(!safe_json.contains('\u{2028}'));
        assert!(!safe_json.contains('\u{2029}'));
        let roundtrip: serde_json::Value = serde_json::from_str(&safe_json).unwrap();
        assert_eq!(roundtrip, payload);

        let js_escaped = js_string_escape("x\u{2028}\u{2029}</script></STYLE>");
        assert!(!js_escaped.contains('<'));
        assert!(!js_escaped.contains('>'));
        assert!(!js_escaped.contains('\u{2028}'));
        assert!(!js_escaped.contains('\u{2029}'));
    }
}
