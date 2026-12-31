//! Phase 78: 100% Pure Rust Zero-JS Inline `<svg>` Visualizers.
//!
//! Provides deterministic, XSS-hardened, secret-redacted, bilingual (EN + TH)
//! server-side inline SVG renderers aligned with PanyaForge's Pure Rust SSR Studio:
//!
//! 1. [`render_goal_dag_svg`] — Topological layered Goal DAG with status pills,
//!    directed dependency arrows, and highlighted critical-path edges.
//! 2. [`render_swarm_topology_svg`] — Multi-agent parent->subagent hierarchy tree,
//!    active resource lease badges, and red conflict warning lines (scales to 20+ agents
//!    with bounded, overflow-free coordinates).
//! 3. [`render_slo_histogram_svg`] — Pure Rust SVG latency histogram with dashed SLO
//!    threshold line, `p50`/`p95`/`p99` badges, and NaN/Inf/empty-safe scaling.
//! 4. [`render_merkle_sync_svg`] — Compact binary Merkle root/subtree diff showing
//!    synced (green) vs diverged (amber) leaves and truncated SHA-256 root fingerprint.
//!
//! Security & Determinism Guarantees:
//! - Strictly ZERO `<script>`, ZERO inline event handlers (`onclick`, `onload`, `onerror`, ...),
//!   and ZERO `javascript:` URIs.
//! - Every user-supplied label, ID, owner, resource, namespace, peer name, and hash passes through
//!   [`crate::redact::redact_secrets`], control-character stripping, UTF-8-safe truncation,
//!   XML/HTML escaping (`&`, `<`, `>`, `"`, `'`), and XSS token defanging.
//! - Deterministic `BTreeMap`/`BTreeSet` ordering ensures bit-identical output across runs.

use crate::config::truncate_chars;
use crate::redact::redact_secrets;
use crate::ui::html_escape;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;

const FONT_SANS: &str =
    "ui-sans-serif,system-ui,-apple-system,Segoe UI,Roboto,Noto Sans Thai,sans-serif";
const FONT_MONO: &str = "ui-monospace,SFMono-Regular,Menlo,Consolas,monospace";

/// Bilingual display language for Pure Rust SVG visualizers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
pub enum VisualLang {
    #[default]
    En,
    Th,
}

impl VisualLang {
    /// Parse an optional language code (`"th"`, `"th-TH"`, `"thai"` -> [`Self::Th`]; default [`Self::En`]).
    pub fn from_opt(raw: Option<&str>) -> Self {
        match raw.map(str::trim).map(str::to_ascii_lowercase).as_deref() {
            Some("th") | Some("th-th") | Some("thai") => Self::Th,
            _ => Self::En,
        }
    }

    /// Canonical BCP-47 short code (`"en"` or `"th"`).
    pub fn code(self) -> &'static str {
        match self {
            Self::En => "en",
            Self::Th => "th",
        }
    }

    /// Select bilingual text according to the active language.
    pub fn t<'a>(self, en: &'a str, th: &'a str) -> &'a str {
        match self {
            Self::En => en,
            Self::Th => th,
        }
    }
}

// ============================================================================
// Sanitization, Secret Redaction, & Zero-JS Safety Helpers
// ============================================================================

const DANGEROUS_EVENT_PREFIXES: &[&str] = &[
    "onanimationstart",
    "onpointerdown",
    "onmouseenter",
    "onmouseleave",
    "onmousedown",
    "onmousemove",
    "onmouseover",
    "onmouseout",
    "onactivate",
    "ondblclick",
    "onfocusout",
    "onkeypress",
    "onfocusin",
    "onkeydown",
    "onmouseup",
    "oncontext",
    "onchange",
    "onrepeat",
    "onresize",
    "onscroll",
    "onsubmit",
    "ontoggle",
    "onunload",
    "onabort",
    "onbegin",
    "onclick",
    "onerror",
    "onfocus",
    "oninput",
    "onkeyup",
    "onblur",
    "onload",
    "onend",
];

const DANGEROUS_URI_SCHEMES: &[&str] = &["javascript:", "vbscript:", "data:text/html"];

/// Strip ASCII control characters, redact secrets via [`crate::redact::redact_secrets`],
/// truncate safely on UTF-8 char boundaries, apply strict XML/HTML escaping (`&`, `<`, `>`, `"`, `'`),
/// and defang inline event handler or script-URI tokens so serialized SVG never contains
/// `<script`, `javascript:`, `onerror=`, `onload=`, or `onclick=`.
pub fn sanitize_svg_text(raw: &str, max_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len());
    for ch in raw.chars() {
        if ch.is_control() {
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }
    let trimmed = cleaned.trim();
    let (redacted, _) = redact_secrets(trimmed);
    let truncated = if max_chars == 0 {
        String::new()
    } else if redacted.chars().count() > max_chars {
        truncate_chars(&redacted, max_chars)
    } else {
        redacted
    };
    let escaped = html_escape(&truncated);
    defang_xss_tokens(&escaped)
}

/// Defang dangerous URI schemes (`javascript:`, `vbscript:`, `data:text/html`) and inline
/// HTML/SVG event handler attribute tokens (`onerror=`, `onload=`, `onclick=`, etc.) using
/// standard XML numeric character references (`&#x3A;` for `:`, `&#x3D;` for `=`).
fn defang_xss_tokens(escaped: &str) -> String {
    let lower = escaped.to_ascii_lowercase();
    let bytes = escaped.as_bytes();
    let lower_bytes = lower.as_bytes();
    let len = bytes.len();
    let mut out = String::with_capacity(len);
    let mut i = 0usize;

    while i < len {
        // Check dangerous URI schemes (ASCII-only matches; safe byte slicing on UTF-8 boundaries).
        let mut matched_uri = false;
        for scheme in DANGEROUS_URI_SCHEMES {
            if lower[i..].starts_with(scheme) {
                let scheme_len = scheme.len();
                let seg = &escaped[i..i + scheme_len];
                // Replace ':' inside the matched scheme with '&#x3A;'.
                for ch in seg.chars() {
                    if ch == ':' {
                        out.push_str("&#x3A;");
                    } else {
                        out.push(ch);
                    }
                }
                i += scheme_len;
                matched_uri = true;
                break;
            }
        }
        if matched_uri {
            continue;
        }

        // Check event handler patterns like `onerror=`, `onload =`, `onclick=`.
        let mut matched_evt = false;
        if lower_bytes[i] == b'o' && i + 4 < len && lower_bytes[i + 1] == b'n' {
            for prefix in DANGEROUS_EVENT_PREFIXES {
                let plen = prefix.len();
                if lower[i..].starts_with(prefix) {
                    let mut j = i + plen;
                    while j < len && bytes[j].is_ascii_whitespace() {
                        j += 1;
                    }
                    if j < len && bytes[j] == b'=' {
                        out.push_str(&escaped[i..j]);
                        out.push_str("&#x3D;");
                        i = j + 1;
                        matched_evt = true;
                        break;
                    }
                }
            }
        }
        if matched_evt {
            continue;
        }

        // Advance one valid UTF-8 char.
        if let Some(ch) = escaped[i..].chars().next() {
            out.push(ch);
            i += ch.len_utf8();
        } else {
            break;
        }
    }

    out
}

/// Verify that an emitted inline SVG is structurally well-formed at the outer boundary
/// and contains zero `<script` tags, zero script URI schemes, and zero inline JS event handlers.
pub fn is_safe_zero_js_svg(svg: &str) -> bool {
    let trimmed = svg.trim();
    if !trimmed.starts_with("<svg ") || !trimmed.ends_with("</svg>") {
        return false;
    }
    let lower = trimmed.to_ascii_lowercase();
    if lower.contains("<script") || lower.contains("</script") {
        return false;
    }
    for scheme in DANGEROUS_URI_SCHEMES {
        if lower.contains(scheme) {
            return false;
        }
    }
    for prefix in DANGEROUS_EVENT_PREFIXES {
        let needle = format!("{prefix}=");
        if lower.contains(&needle) {
            return false;
        }
    }
    true
}

fn format_u64(n: u64) -> String {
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

fn format_usize(n: usize) -> String {
    format_u64(n as u64)
}

fn sanitize_non_negative_f64(v: f64) -> Option<f64> {
    if v.is_finite() && v >= 0.0 {
        Some(v)
    } else {
        None
    }
}

fn format_ms_badge(v: Option<f64>, lang: VisualLang) -> String {
    match v {
        Some(ms) if ms >= 1000.0 => format!("{:.2}s", ms / 1000.0),
        Some(ms) if ms >= 100.0 => format!("{ms:.0}ms"),
        Some(ms) => format!("{ms:.1}ms"),
        None => lang.t("n/a", "ไม่มีข้อมูล").to_string(),
    }
}

fn format_fingerprint_sized(raw: &str, head_chars: usize, tail_chars: usize) -> String {
    let cleaned: String = raw
        .chars()
        .map(|c| if c.is_control() { ' ' } else { c })
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return "00000000…".to_string();
    }
    let (redacted, _) = redact_secrets(trimmed);
    let chars: Vec<char> = redacted.chars().collect();
    let max_len = head_chars.saturating_add(tail_chars).saturating_add(2);
    let formatted = if chars.len() > max_len {
        let head: String = chars.iter().take(head_chars).collect();
        let tail: String = chars.iter().skip(chars.len() - tail_chars).collect();
        format!("{head}…{tail}")
    } else {
        redacted
    };
    defang_xss_tokens(&html_escape(&formatted))
}

fn format_fingerprint(raw: &str) -> String {
    format_fingerprint_sized(raw, 8, 6)
}

fn write_svg_backdrop(svg: &mut String, prefix: &str) {
    let _ = write!(
        svg,
        "<defs>\
           <linearGradient id=\"{prefix}-bg\" x1=\"0\" y1=\"0\" x2=\"1\" y2=\"1\">\
             <stop offset=\"0%\" stop-color=\"#0b1120\"/>\
             <stop offset=\"55%\" stop-color=\"#111827\"/>\
             <stop offset=\"100%\" stop-color=\"#0f172a\"/>\
           </linearGradient>\
           <pattern id=\"{prefix}-grid\" width=\"24\" height=\"24\" patternUnits=\"userSpaceOnUse\">\
             <circle cx=\"2\" cy=\"2\" r=\"1\" fill=\"#334155\" opacity=\"0.38\"/>\
           </pattern>"
    );
}

// ============================================================================
// 1. Goal DAG SVG Visualizer
// ============================================================================

/// Execution status of a node in a Goal DAG visualization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum GoalVisualStatus {
    Completed,
    InProgress,
    Ready,
    Blocked,
    Failed,
}

impl GoalVisualStatus {
    fn palette(self) -> (&'static str, &'static str, &'static str) {
        // (stroke/accent, pill_fill, pill_text)
        match self {
            Self::Completed => ("#10b981", "#064e3b", "#a7f3d0"),
            Self::InProgress => ("#38bdf8", "#0c4a6e", "#bae6fd"),
            Self::Ready => ("#8b5cf6", "#2e1065", "#ddd6fe"),
            Self::Blocked => ("#f59e0b", "#451a03", "#fde68a"),
            Self::Failed => ("#f43f5e", "#4c0519", "#fda4af"),
        }
    }

    fn label(self, lang: VisualLang) -> &'static str {
        match self {
            Self::Completed => lang.t("Completed", "เสร็จสิ้น"),
            Self::InProgress => lang.t("In Progress", "กำลังทำ"),
            Self::Ready => lang.t("Ready", "พร้อมทำ"),
            Self::Blocked => lang.t("Blocked", "ติดขัด"),
            Self::Failed => lang.t("Failed", "ล้มเหลว"),
        }
    }
}

/// A single goal node for [`render_goal_dag_svg`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalVisualNode {
    pub id: String,
    pub title: String,
    pub status: GoalVisualStatus,
    pub owner: Option<String>,
    pub progress_pct: Option<u8>,
    pub critical_path: bool,
}

/// A directed dependency edge (`from` -> `to`) for [`render_goal_dag_svg`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GoalVisualEdge {
    pub from: String,
    pub to: String,
    pub critical: bool,
    pub label: Option<String>,
}

/// Render a 100% Pure Rust zero-JS inline `<svg>` topological layered Goal DAG.
///
/// Features:
/// - Deterministic Kahn topological layering with graceful cycle fallback.
/// - Color-coded status pills (`Completed`, `InProgress`, `Ready`, `Blocked`, `Failed`).
/// - Directed dependency arrows with highlighted critical-path edges and nodes.
/// - Secret redaction + strict XML/HTML escaping on all dynamic labels.
pub fn render_goal_dag_svg(
    nodes: &[GoalVisualNode],
    edges: &[GoalVisualEdge],
    lang: VisualLang,
) -> String {
    let title_text = lang.t(
        "GOAL EXECUTION DAG · PURE RUST SVG",
        "กราฟเป้าหมาย DAG · SVG ภาษา Rust แท้",
    );
    let aria_label = lang.t(
        "PanyaForge Goal Execution DAG",
        "กราฟเป้าหมาย PanyaForge DAG",
    );

    // Deduplicate nodes deterministically by ID.
    let mut node_map: BTreeMap<&str, &GoalVisualNode> = BTreeMap::new();
    for node in nodes {
        if !node.id.trim().is_empty() {
            node_map.entry(node.id.as_str()).or_insert(node);
        }
    }

    if node_map.is_empty() {
        let width = 760.0_f64;
        let height = 220.0_f64;
        let mut svg = String::with_capacity(2048);
        let _ = write!(
            svg,
            "<svg class=\"pf-visual-svg pf-goal-dag-svg\" viewBox=\"0 0 {width:.0} {height:.0}\" width=\"100%\" role=\"img\" aria-label=\"{aria_label}\" xmlns=\"http://www.w3.org/2000/svg\">\
             <title>{title_text}</title>"
        );
        write_svg_backdrop(&mut svg, "pf-dag");
        let empty_main = lang.t("No goal nodes in DAG", "ยังไม่มีโหนดเป้าหมายในกราฟ DAG");
        let empty_sub = lang.t(
            "Add goal nodes and dependency edges to inspect the critical path",
            "เพิ่มโหนดเป้าหมายและเส้นพึ่งพาเพื่อตรวจสอบสายงานหลัก",
        );
        let _ = write!(
            svg,
            "</defs>\
             <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" rx=\"16\" fill=\"url(#pf-dag-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
             <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" rx=\"16\" fill=\"url(#pf-dag-grid)\"/>\
             <g font-family=\"{FONT_SANS}\">\
               <text x=\"24\" y=\"32\" fill=\"#f8fafc\" font-size=\"13.5\" font-weight=\"700\">{title_text}</text>\
               <rect x=\"24\" y=\"54\" width=\"712\" height=\"142\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.75\" stroke=\"#334155\" stroke-dasharray=\"5 4\"/>\
               <text x=\"380\" y=\"120\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"13\" font-weight=\"600\">{empty_main}</text>\
               <text x=\"380\" y=\"144\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"11\">{empty_sub}</text>\
             </g></svg>"
        );
        return svg;
    }

    // Build deterministic adjacency and edge table (ignoring self-loops or dangling endpoints).
    let mut adj: BTreeMap<&str, BTreeSet<&str>> = BTreeMap::new();
    let mut in_deg: BTreeMap<&str, usize> = BTreeMap::new();
    for &id in node_map.keys() {
        adj.insert(id, BTreeSet::new());
        in_deg.insert(id, 0);
    }

    let mut dedup_edges: BTreeMap<(&str, &str), (bool, Option<&str>)> = BTreeMap::new();
    for edge in edges {
        let from = edge.from.as_str();
        let to = edge.to.as_str();
        if from == to || !node_map.contains_key(from) || !node_map.contains_key(to) {
            continue;
        }
        let from_cp = node_map.get(from).is_some_and(|n| n.critical_path);
        let to_cp = node_map.get(to).is_some_and(|n| n.critical_path);
        let is_critical = edge.critical || (from_cp && to_cp);
        let entry = dedup_edges
            .entry((from, to))
            .or_insert((is_critical, edge.label.as_deref()));
        entry.0 |= is_critical;
        if entry.1.is_none() {
            entry.1 = edge.label.as_deref();
        }
    }

    for &(from, to) in dedup_edges.keys() {
        if let Some(children) = adj.get_mut(from) {
            if children.insert(to) {
                if let Some(d) = in_deg.get_mut(to) {
                    *d += 1;
                }
            }
        }
    }

    // Kahn's algorithm with deterministic BTreeSet frontier for longest-path layering.
    let mut layer_of: BTreeMap<&str, usize> = BTreeMap::new();
    let mut queue: BTreeSet<&str> = BTreeSet::new();
    for (&id, &deg) in &in_deg {
        if deg == 0 {
            queue.insert(id);
            layer_of.insert(id, 0);
        }
    }

    let mut visited: BTreeSet<&str> = BTreeSet::new();
    while let Some(u) = queue.pop_first() {
        visited.insert(u);
        let u_layer = layer_of.get(u).copied().unwrap_or(0);
        if let Some(neighbors) = adj.get(u) {
            for &v in neighbors {
                let next_layer = u_layer + 1;
                let entry = layer_of.entry(v).or_insert(0);
                if next_layer > *entry {
                    *entry = next_layer;
                }
                if let Some(d) = in_deg.get_mut(v) {
                    *d = d.saturating_sub(1);
                    if *d == 0 {
                        queue.insert(v);
                    }
                }
            }
        }
    }

    // Cycle fallback: place any unvisited nodes deterministically in a trailing layer.
    let max_acyclic_layer = layer_of.values().copied().max().unwrap_or(0);
    let cycle_layer = if visited.is_empty() {
        0
    } else {
        max_acyclic_layer + 1
    };
    for &id in node_map.keys() {
        if !visited.contains(id) {
            layer_of.insert(id, cycle_layer);
        }
    }

    // Group nodes by layer; sort critical-path nodes first, then by ID.
    let mut layers: BTreeMap<usize, Vec<&GoalVisualNode>> = BTreeMap::new();
    for (&id, &node) in &node_map {
        let layer = layer_of.get(id).copied().unwrap_or(0);
        layers.entry(layer).or_default().push(node);
    }
    for group in layers.values_mut() {
        group.sort_by(|a, b| {
            b.critical_path
                .cmp(&a.critical_path)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    // Layout geometry (responsive, bounded, deterministic).
    let num_layers = layers.len().max(1);
    let max_rows = layers.values().map(Vec::len).max().unwrap_or(1);

    let node_w = 208.0_f64;
    let node_h = 74.0_f64;
    let col_gap = 68.0_f64;
    let row_gap = 22.0_f64;
    let pad_x = 28.0_f64;
    let header_h = 84.0_f64;
    let footer_h = 44.0_f64;

    let content_w = (num_layers as f64) * node_w + ((num_layers - 1) as f64) * col_gap;
    let content_h = (max_rows as f64) * node_h + ((max_rows - 1) as f64) * row_gap;
    let width = (pad_x * 2.0 + content_w).max(760.0);
    let height = (header_h + content_h + footer_h).max(260.0);
    let start_x = ((width - content_w) * 0.5).max(pad_x);

    // Compute exact (x, y) for every node.
    let mut coords: BTreeMap<&str, (f64, f64, usize)> = BTreeMap::new();
    for (col_idx, (_layer_key, group)) in layers.iter().enumerate() {
        let col_x = start_x + (col_idx as f64) * (node_w + col_gap);
        let col_h = (group.len() as f64) * node_h + (group.len().saturating_sub(1) as f64) * row_gap;
        let col_y0 = header_h + ((content_h - col_h) * 0.5).max(0.0);
        for (row_idx, node) in group.iter().enumerate() {
            let y = col_y0 + (row_idx as f64) * (node_h + row_gap);
            coords.insert(node.id.as_str(), (col_x, y, col_idx));
        }
    }

    // Status counts for header summary.
    let mut counts: BTreeMap<GoalVisualStatus, usize> = BTreeMap::new();
    for node in node_map.values() {
        *counts.entry(node.status).or_insert(0) += 1;
    }
    let crit_edges_n = dedup_edges.values().filter(|(c, _)| *c).count();

    let mut svg = String::with_capacity(4096 + node_map.len() * 512);
    let _ = write!(
        svg,
        "<svg class=\"pf-visual-svg pf-goal-dag-svg\" viewBox=\"0 0 {width:.0} {height:.0}\" width=\"100%\" role=\"img\" aria-label=\"{aria_label}\" xmlns=\"http://www.w3.org/2000/svg\">\
         <title>{title_text}</title>\
         <desc>{}</desc>",
        lang.t(
            "Topological layered Goal DAG with status pills and critical path.",
            "กราฟเป้าหมาย DAG แบ่งชั้นพร้อมป้ายสถานะและสายงานหลัก"
        )
    );
    write_svg_backdrop(&mut svg, "pf-dag");
    svg.push_str(
        "<marker id=\"pf-dag-arrow\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"7\" markerHeight=\"7\" orient=\"auto-start-reverse\">\
           <path d=\"M 0 1.5 L 9 5 L 0 8.5 z\" fill=\"#64748b\"/>\
         </marker>\
         <marker id=\"pf-dag-arrow-crit\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"7.5\" markerHeight=\"7.5\" orient=\"auto-start-reverse\">\
           <path d=\"M 0 1.5 L 9 5 L 0 8.5 z\" fill=\"#f59e0b\"/>\
         </marker>\
         </defs>",
    );
    let _ = write!(
        svg,
        "<rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" rx=\"16\" fill=\"url(#pf-dag-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
         <rect x=\"0\" y=\"0\" width=\"{width:.0}\" height=\"{height:.0}\" rx=\"16\" fill=\"url(#pf-dag-grid)\"/>"
    );

    // Header & status legend pills
    let summary_text = format!(
        "{}: {} · {}: {} · {}: {}",
        lang.t("nodes", "โหนด"),
        format_usize(node_map.len()),
        lang.t("edges", "เส้นเชื่อม"),
        format_usize(dedup_edges.len()),
        lang.t("critical edges", "เส้นสายหลัก"),
        format_usize(crit_edges_n),
    );
    let _ = write!(
        svg,
        "<g font-family=\"{FONT_SANS}\">\
           <text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"13.5\" font-weight=\"700\">{title_text}</text>\
           <text x=\"{:.0}\" y=\"30\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10.5\">{summary_text}</text>",
        width - 24.0
    );

    let statuses = [
        GoalVisualStatus::Completed,
        GoalVisualStatus::InProgress,
        GoalVisualStatus::Ready,
        GoalVisualStatus::Blocked,
        GoalVisualStatus::Failed,
    ];
    let mut lx = 24.0_f64;
    for st in statuses {
        let (accent, fill, ink) = st.palette();
        let cnt = counts.get(&st).copied().unwrap_or(0);
        let pill_txt = format!("{} ({})", st.label(lang), format_usize(cnt));
        let pill_w = (pill_txt.chars().count() as f64 * 6.8 + 20.0).clamp(74.0, 148.0);
        if lx + pill_w <= width - 24.0 {
            let _ = write!(
                svg,
                "<rect x=\"{lx:.1}\" y=\"42\" width=\"{pill_w:.1}\" height=\"21\" rx=\"10.5\" fill=\"{fill}\" stroke=\"{accent}\" stroke-width=\"1\"/>\
                 <text x=\"{:.1}\" y=\"56\" text-anchor=\"middle\" fill=\"{ink}\" font-size=\"10\" font-weight=\"600\">{pill_txt}</text>",
                lx + pill_w * 0.5
            );
            lx += pill_w + 8.0;
        }
    }
    svg.push_str("</g>");

    // Edges layer (non-critical first, critical on top so critical path stands out cleanly).
    svg.push_str("<g class=\"pf-dag-edges\">");
    for pass_critical in [false, true] {
        for (&(from, to), &(is_critical, edge_label)) in &dedup_edges {
            if is_critical != pass_critical {
                continue;
            }
            let (Some(&(fx, fy, fcol)), Some(&(tx, ty, tcol))) = (coords.get(from), coords.get(to))
            else {
                continue;
            };
            let stroke = if is_critical { "#f59e0b" } else { "#64748b" };
            let stroke_w = if is_critical { "2.4" } else { "1.5" };
            let opacity = if is_critical { "0.95" } else { "0.72" };
            let marker = if is_critical {
                "url(#pf-dag-arrow-crit)"
            } else {
                "url(#pf-dag-arrow)"
            };

            let (path_d, mid_x, mid_y) = if tcol > fcol {
                let x1 = fx + node_w;
                let y1 = fy + node_h * 0.5;
                let x2 = tx - 2.0;
                let y2 = ty + node_h * 0.5;
                let dx = ((x2 - x1) * 0.45).max(24.0);
                (
                    format!(
                        "M {x1:.1} {y1:.1} C {:.1} {y1:.1}, {:.1} {y2:.1}, {x2:.1} {y2:.1}",
                        x1 + dx,
                        x2 - dx
                    ),
                    (x1 + x2) * 0.5,
                    (y1 + y2) * 0.5 - 6.0,
                )
            } else {
                // Back-edge / same-layer fallback arch
                let x1 = fx + node_w * 0.5;
                let y1 = fy;
                let x2 = tx + node_w * 0.5;
                let y2 = ty;
                let arch_y = (y1.min(y2) - 24.0).max(header_h - 14.0);
                (
                    format!("M {x1:.1} {y1:.1} Q {:.1} {arch_y:.1}, {x2:.1} {y2:.1}", (x1 + x2) * 0.5),
                    (x1 + x2) * 0.5,
                    arch_y - 3.0,
                )
            };

            let dash = if is_critical {
                ""
            } else {
                " stroke-dasharray=\"4 3\""
            };
            let _ = write!(
                svg,
                "<path d=\"{path_d}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{stroke_w}\"{dash} opacity=\"{opacity}\" marker-end=\"{marker}\"/>"
            );

            if let Some(lbl) = edge_label.filter(|s| !s.trim().is_empty()) {
                let clean_lbl = sanitize_svg_text(lbl, 16);
                let _ = write!(
                    svg,
                    "<text x=\"{mid_x:.1}\" y=\"{mid_y:.1}\" text-anchor=\"middle\" font-family=\"{FONT_SANS}\" fill=\"{stroke}\" font-size=\"9.5\" font-weight=\"600\">{clean_lbl}</text>"
                );
            }
        }
    }
    svg.push_str("</g>");

    // Nodes layer
    let _ = write!(svg, "<g class=\"pf-dag-nodes\" font-family=\"{FONT_SANS}\">");
    for group in layers.values() {
        for node in group {
            let Some(&(x, y, _)) = coords.get(node.id.as_str()) else {
                continue;
            };
            let (accent, pill_fill, pill_ink) = node.status.palette();
            let card_stroke = if node.critical_path { "#f59e0b" } else { accent };
            let card_sw = if node.critical_path { "2.0" } else { "1.2" };

            let id_txt = sanitize_svg_text(&node.id, 18);
            let title_txt = sanitize_svg_text(&node.title, 25);
            let status_txt = node.status.label(lang);
            let pill_w = (status_txt.chars().count() as f64 * 6.5 + 16.0).clamp(58.0, 92.0);
            let pill_x = x + node_w - pill_w - 8.0;

            let _ = write!(
                svg,
                "<rect x=\"{x:.1}\" y=\"{y:.1}\" width=\"{node_w:.1}\" height=\"{node_h:.1}\" rx=\"10\" fill=\"#0f172a\" stroke=\"{card_stroke}\" stroke-width=\"{card_sw}\"/>\
                 <rect x=\"{:.1}\" y=\"{:.1}\" width=\"4\" height=\"{:.1}\" rx=\"2\" fill=\"{accent}\"/>\
                 <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{FONT_MONO}\" fill=\"#94a3b8\" font-size=\"9.5\">{id_txt}</text>\
                 <rect x=\"{pill_x:.1}\" y=\"{:.1}\" width=\"{pill_w:.1}\" height=\"17\" rx=\"8.5\" fill=\"{pill_fill}\" stroke=\"{accent}\" stroke-width=\"0.8\"/>\
                 <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{pill_ink}\" font-size=\"9\" font-weight=\"700\">{status_txt}</text>\
                 <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#f8fafc\" font-size=\"11.5\" font-weight=\"700\">{title_txt}</text>",
                x + 2.0,
                y + 6.0,
                node_h - 12.0,
                x + 14.0,
                y + 19.0,
                y + 7.0,
                pill_x + pill_w * 0.5,
                y + 18.5,
                x + 14.0,
                y + 40.0,
            );

            // Bottom metadata row: owner + critical badge + optional progress bar
            let meta_y = y + 58.0;
            if let Some(owner) = node.owner.as_deref().filter(|s| !s.trim().is_empty()) {
                let owner_txt = sanitize_svg_text(owner, 16);
                let _ = write!(
                    svg,
                    "<text x=\"{:.1}\" y=\"{meta_y:.1}\" fill=\"#94a3b8\" font-size=\"9.5\">@{owner_txt}</text>",
                    x + 14.0
                );
            }
            if node.critical_path {
                let cp_txt = lang.t("CRITICAL", "สายหลัก");
                let _ = write!(
                    svg,
                    "<text x=\"{:.1}\" y=\"{meta_y:.1}\" text-anchor=\"end\" fill=\"#fbbf24\" font-size=\"9\" font-weight=\"700\">{cp_txt}</text>",
                    x + node_w - 10.0
                );
            }
            if let Some(pct) = node.progress_pct {
                let clamped = pct.min(100);
                let bar_w = node_w - 24.0;
                let fill_w = (bar_w * (clamped as f64 / 100.0)).clamp(0.0, bar_w);
                let bar_y = y + node_h - 8.0;
                let _ = write!(
                    svg,
                    "<rect x=\"{:.1}\" y=\"{bar_y:.1}\" width=\"{bar_w:.1}\" height=\"3.5\" rx=\"1.75\" fill=\"#1e293b\"/>\
                     <rect x=\"{:.1}\" y=\"{bar_y:.1}\" width=\"{fill_w:.1}\" height=\"3.5\" rx=\"1.75\" fill=\"{accent}\"/>",
                    x + 14.0,
                    x + 14.0
                );
            }
        }
    }
    svg.push_str("</g>");

    // Footer legend
    let footer_y = height - 16.0;
    let footer_hint = lang.t(
        "Amber solid arrows highlight the critical dependency path",
        "ลูกศรสีเหลืองอำพันทึบแสดงเส้นทางพึ่งพาสายงานหลัก",
    );
    let _ = write!(
        svg,
        "<text x=\"24\" y=\"{footer_y:.1}\" font-family=\"{FONT_SANS}\" fill=\"#64748b\" font-size=\"10\">{footer_hint}</text>\
         </svg>"
    );

    svg
}

// ============================================================================
// 2. Multi-Agent Swarm Topology SVG Visualizer
// ============================================================================

/// Runtime state of an agent node in [`render_swarm_topology_svg`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum AgentVisualState {
    Active,
    Idle,
    Paused,
    Blocked,
    Error,
}

impl AgentVisualState {
    fn color(self) -> &'static str {
        match self {
            Self::Active => "#10b981",
            Self::Idle => "#38bdf8",
            Self::Paused => "#f59e0b",
            Self::Blocked => "#fb923c",
            Self::Error => "#f43f5e",
        }
    }

    fn label(self, lang: VisualLang) -> &'static str {
        match self {
            Self::Active => lang.t("active", "ทำงาน"),
            Self::Idle => lang.t("idle", "ว่าง"),
            Self::Paused => lang.t("paused", "พักไว้"),
            Self::Blocked => lang.t("blocked", "ติดขัด"),
            Self::Error => lang.t("error", "ผิดพลาด"),
        }
    }
}

/// An agent or nested subagent in [`render_swarm_topology_svg`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AgentVisualNode {
    pub agent_id: String,
    pub parent_id: Option<String>,
    pub role: String,
    pub state: AgentVisualState,
    pub active_task: Option<String>,
}

/// An active resource lease held by an agent in [`render_swarm_topology_svg`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseVisualLink {
    pub agent_id: String,
    pub resource: String,
    pub exclusive: bool,
    pub ttl_secs: Option<u64>,
}

struct FlattenedAgent<'a> {
    node: &'a AgentVisualNode,
    depth: usize,
    parent_row: Option<usize>,
}

/// Render a 100% Pure Rust zero-JS inline `<svg>` Multi-Agent Swarm Topology.
///
/// Features:
/// - Deterministic parent->subagent hierarchy tree (cycle-safe, orphan-safe, depth-bounded).
/// - Active resource lease badges on the right panel connected via smooth curves.
/// - Red conflict warning lines and banner whenever two or more agents contend on the same resource.
/// - Scales cleanly to 20+ agents with bounded `viewBox` dimensions and zero coordinate overflow.
pub fn render_swarm_topology_svg(
    agents: &[AgentVisualNode],
    leases: &[LeaseVisualLink],
    lang: VisualLang,
) -> String {
    let title_text = lang.t(
        "MULTI-AGENT SWARM TOPOLOGY · LEASES & CONFLICTS",
        "โครงสร้างฝูงเอเจนต์ · สิทธิ์ครอบครองและข้อขัดแย้ง",
    );
    let aria_label = lang.t(
        "PanyaForge Multi-Agent Swarm Topology",
        "โครงสร้างฝูงเอเจนต์ PanyaForge",
    );

    const VIEW_W: f64 = 960.0;

    // Deduplicate agents deterministically by agent_id.
    let mut agent_map: BTreeMap<&str, &AgentVisualNode> = BTreeMap::new();
    for ag in agents {
        if !ag.agent_id.trim().is_empty() {
            agent_map.entry(ag.agent_id.as_str()).or_insert(ag);
        }
    }

    if agent_map.is_empty() {
        let height = 220.0_f64;
        let mut svg = String::with_capacity(2048);
        let _ = write!(
            svg,
            "<svg class=\"pf-visual-svg pf-swarm-svg\" viewBox=\"0 0 {VIEW_W:.0} {height:.0}\" width=\"100%\" role=\"img\" aria-label=\"{aria_label}\" xmlns=\"http://www.w3.org/2000/svg\">\
             <title>{title_text}</title>"
        );
        write_svg_backdrop(&mut svg, "pf-swarm");
        let empty_main = lang.t("No active agents registered", "ยังไม่มีเอเจนต์ที่ลงทะเบียน");
        let empty_sub = lang.t(
            "Spawn orchestrator or subagents to view hierarchy and resource leases",
            "สร้างเอเจนต์หลักหรือเอเจนต์ย่อยเพื่อดูลำดับชั้นและสิทธิ์ครอบครองทรัพยากร",
        );
        let _ = write!(
            svg,
            "</defs>\
             <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{height:.0}\" rx=\"16\" fill=\"url(#pf-swarm-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
             <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{height:.0}\" rx=\"16\" fill=\"url(#pf-swarm-grid)\"/>\
             <g font-family=\"{FONT_SANS}\">\
               <text x=\"24\" y=\"32\" fill=\"#f8fafc\" font-size=\"13.5\" font-weight=\"700\">{title_text}</text>\
               <rect x=\"24\" y=\"54\" width=\"912\" height=\"142\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.75\" stroke=\"#334155\" stroke-dasharray=\"5 4\"/>\
               <text x=\"480\" y=\"120\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"13\" font-weight=\"600\">{empty_main}</text>\
               <text x=\"480\" y=\"144\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"11\">{empty_sub}</text>\
             </g></svg>"
        );
        return svg;
    }

    // Build parent -> sorted children tree.
    let mut children_map: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    let mut roots: Vec<&str> = Vec::new();
    for (&id, &ag) in &agent_map {
        match ag.parent_id.as_deref() {
            Some(pid) if pid != id && agent_map.contains_key(pid) => {
                children_map.entry(pid).or_default().push(id);
            }
            _ => roots.push(id),
        }
    }
    roots.sort_unstable();
    for list in children_map.values_mut() {
        list.sort_unstable();
    }

    // DFS flatten with cycle guard so every agent appears exactly once.
    let mut flat: Vec<FlattenedAgent<'_>> = Vec::with_capacity(agent_map.len());
    let mut visited: BTreeSet<&str> = BTreeSet::new();

    fn dfs_flatten<'a>(
        id: &'a str,
        depth: usize,
        parent_row: Option<usize>,
        agent_map: &BTreeMap<&'a str, &'a AgentVisualNode>,
        children_map: &BTreeMap<&'a str, Vec<&'a str>>,
        visited: &mut BTreeSet<&'a str>,
        out: &mut Vec<FlattenedAgent<'a>>,
    ) {
        if !visited.insert(id) {
            return;
        }
        let Some(&node) = agent_map.get(id) else {
            return;
        };
        let my_row = out.len();
        out.push(FlattenedAgent {
            node,
            depth,
            parent_row,
        });
        if let Some(kids) = children_map.get(id) {
            for &kid in kids {
                dfs_flatten(
                    kid,
                    depth + 1,
                    Some(my_row),
                    agent_map,
                    children_map,
                    visited,
                    out,
                );
            }
        }
    }

    for root in roots {
        dfs_flatten(
            root,
            0,
            None,
            &agent_map,
            &children_map,
            &mut visited,
            &mut flat,
        );
    }
    // Cycle fallback: promote any remaining unvisited agents as roots.
    for &id in agent_map.keys() {
        if !visited.contains(id) {
            dfs_flatten(
                id,
                0,
                None,
                &agent_map,
                &children_map,
                &mut visited,
                &mut flat,
            );
        }
    }

    // Group leases by resource deterministically & detect conflicts.
    let mut resource_leases: BTreeMap<&str, Vec<&LeaseVisualLink>> = BTreeMap::new();
    for lease in leases {
        if !lease.resource.trim().is_empty() && agent_map.contains_key(lease.agent_id.as_str()) {
            resource_leases
                .entry(lease.resource.as_str())
                .or_default()
                .push(lease);
        }
    }
    for list in resource_leases.values_mut() {
        list.sort_by(|a, b| {
            a.agent_id
                .cmp(&b.agent_id)
                .then_with(|| b.exclusive.cmp(&a.exclusive))
        });
    }

    // A resource is in conflict if 2+ distinct agents hold leases on it and at least one is exclusive
    // (or multiple distinct agents contend on the same write/exclusive resource).
    let mut conflicted_resources: BTreeSet<&str> = BTreeSet::new();
    let mut conflicted_agents: BTreeSet<&str> = BTreeSet::new();
    for (&res, list) in &resource_leases {
        let holders: BTreeSet<&str> = list.iter().map(|l| l.agent_id.as_str()).collect();
        let has_exclusive = list.iter().any(|l| l.exclusive);
        if holders.len() >= 2 && has_exclusive {
            conflicted_resources.insert(res);
            for h in holders {
                conflicted_agents.insert(h);
            }
        }
    }

    // Adaptive row spacing so 20+ agents render cleanly without coordinate overflow.
    let compact = flat.len() > 14;
    let row_h = if compact { 34.0_f64 } else { 44.0_f64 };
    let row_gap = if compact { 6.0_f64 } else { 8.0_f64 };
    let lease_h = 44.0_f64;
    let lease_gap = 10.0_f64;

    let has_conflicts = !conflicted_resources.is_empty();
    let panel_top = if has_conflicts { 84.0_f64 } else { 54.0_f64 };
    let list_top = panel_top + 34.0;
    let footer_h = 36.0_f64;

    let agents_h = (flat.len() as f64) * row_h + (flat.len().saturating_sub(1) as f64) * row_gap;
    let leases_h = if resource_leases.is_empty() {
        90.0
    } else {
        (resource_leases.len() as f64) * lease_h
            + (resource_leases.len().saturating_sub(1) as f64) * lease_gap
    };
    let panel_inner_h = agents_h.max(leases_h).max(110.0);
    let panel_h = panel_inner_h + 48.0;
    let view_h = panel_top + panel_h + footer_h;

    // Horizontal layout coordinates (strictly inside [0, VIEW_W]).
    let left_panel_x = 20.0_f64;
    let left_panel_w = 540.0_f64;
    let right_panel_x = 636.0_f64;
    let right_panel_w = 304.0_f64;

    let mut agent_anchors: BTreeMap<&str, (f64, f64)> = BTreeMap::new();
    let mut resource_anchors: BTreeMap<&str, (f64, f64)> = BTreeMap::new();

    for (idx, item) in flat.iter().enumerate() {
        let y = list_top + (idx as f64) * (row_h + row_gap);
        agent_anchors.insert(item.node.agent_id.as_str(), (left_panel_x + left_panel_w - 10.0, y + row_h * 0.5));
    }
    for (idx, &res) in resource_leases.keys().enumerate() {
        let y = list_top + (idx as f64) * (lease_h + lease_gap);
        resource_anchors.insert(res, (right_panel_x + 10.0, y + lease_h * 0.5));
    }

    let active_count = flat
        .iter()
        .filter(|i| i.node.state == AgentVisualState::Active)
        .count();

    let mut svg = String::with_capacity(4096 + flat.len() * 420 + resource_leases.len() * 320);
    let _ = write!(
        svg,
        "<svg class=\"pf-visual-svg pf-swarm-svg\" viewBox=\"0 0 {VIEW_W:.0} {view_h:.0}\" width=\"100%\" role=\"img\" aria-label=\"{aria_label}\" xmlns=\"http://www.w3.org/2000/svg\">\
         <title>{title_text}</title>\
         <desc>{}</desc>",
        lang.t(
            "Multi-agent parent-subagent hierarchy tree, active resource leases, and conflict warning lines.",
            "แผนผังลำดับชั้นเอเจนต์ สิทธิ์ครอบครองทรัพยากร และเส้นเตือนข้อขัดแย้ง"
        )
    );
    write_svg_backdrop(&mut svg, "pf-swarm");
    svg.push_str(
        "<marker id=\"pf-swarm-arrow-conflict\" viewBox=\"0 0 10 10\" refX=\"8.5\" refY=\"5\" markerWidth=\"6.5\" markerHeight=\"6.5\" orient=\"auto\">\
           <path d=\"M 0 1.5 L 9 5 L 0 8.5 z\" fill=\"#f43f5e\"/>\
         </marker>\
         </defs>",
    );
    let _ = write!(
        svg,
        "<rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{view_h:.0}\" rx=\"16\" fill=\"url(#pf-swarm-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
         <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{view_h:.0}\" rx=\"16\" fill=\"url(#pf-swarm-grid)\"/>"
    );

    // Header
    let header_stats = format!(
        "{}: {}/{} · {}: {} · {}: {}",
        lang.t("active", "ทำงาน"),
        format_usize(active_count),
        format_usize(flat.len()),
        lang.t("resources", "ทรัพยากร"),
        format_usize(resource_leases.len()),
        lang.t("conflicts", "ขัดแย้ง"),
        format_usize(conflicted_resources.len()),
    );
    let _ = write!(
        svg,
        "<g font-family=\"{FONT_SANS}\">\
           <text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"13.5\" font-weight=\"700\">{title_text}</text>\
           <text x=\"{:.0}\" y=\"30\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10.5\">{header_stats}</text>",
        VIEW_W - 24.0
    );

    if has_conflicts {
        let warn_banner = format!(
            "{} {} {}",
            lang.t("CONFLICT ALERT:", "แจ้งเตือนข้อขัดแย้ง:"),
            format_usize(conflicted_resources.len()),
            lang.t(
                "contended resource(s) detected across concurrent agents",
                "ทรัพยากรมีการแย่งสิทธิ์ครอบครองพร้อมกันระหว่างเอเจนต์"
            )
        );
        let _ = write!(
            svg,
            "<rect x=\"20\" y=\"46\" width=\"{:.0}\" height=\"26\" rx=\"8\" fill=\"#4c0519\" stroke=\"#f43f5e\" stroke-width=\"1.2\"/>\
             <text x=\"480\" y=\"63\" text-anchor=\"middle\" fill=\"#fda4af\" font-size=\"11\" font-weight=\"700\">{warn_banner}</text>",
            VIEW_W - 40.0
        );
    }
    svg.push_str("</g>");

    // Left & Right panel containers
    let left_hdr = format!(
        "{} ({})",
        lang.t("AGENT HIERARCHY", "ลำดับชั้นเอเจนต์"),
        format_usize(flat.len())
    );
    let right_hdr = format!(
        "{} ({})",
        lang.t("RESOURCE LEASES", "สิทธิ์ครอบครองทรัพยากร"),
        format_usize(resource_leases.len())
    );
    let _ = write!(
        svg,
        "<g font-family=\"{FONT_SANS}\">\
           <rect x=\"{left_panel_x:.0}\" y=\"{panel_top:.1}\" width=\"{left_panel_w:.0}\" height=\"{panel_h:.1}\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.74\" stroke=\"#1d4ed8\" stroke-width=\"1.2\"/>\
           <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#93c5fd\" font-size=\"11.5\" font-weight=\"700\">{left_hdr}</text>\
           <rect x=\"{right_panel_x:.0}\" y=\"{panel_top:.1}\" width=\"{right_panel_w:.0}\" height=\"{panel_h:.1}\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.74\" stroke=\"#0e7490\" stroke-width=\"1.2\"/>\
           <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#67e8f9\" font-size=\"11.5\" font-weight=\"700\">{right_hdr}</text>\
         </g>",
        left_panel_x + 14.0,
        panel_top + 22.0,
        right_panel_x + 14.0,
        panel_top + 22.0,
    );

    // Draw lease connection curves between left agents and right resource badges
    svg.push_str("<g class=\"pf-swarm-lease-links\">");
    for (&res, list) in &resource_leases {
        let is_conflict = conflicted_resources.contains(res);
        let Some(&(rx, ry)) = resource_anchors.get(res) else {
            continue;
        };
        for lease in list {
            let Some(&(ax, ay)) = agent_anchors.get(lease.agent_id.as_str()) else {
                continue;
            };
            let cx1 = ax + 34.0;
            let cx2 = rx - 34.0;
            if is_conflict {
                let _ = write!(
                    svg,
                    "<path class=\"pf-conflict-line\" d=\"M {ax:.1} {ay:.1} C {cx1:.1} {ay:.1}, {cx2:.1} {ry:.1}, {rx:.1} {ry:.1}\" fill=\"none\" stroke=\"#ef4444\" stroke-width=\"2.2\" stroke-dasharray=\"6 3\" opacity=\"0.95\" marker-end=\"url(#pf-swarm-arrow-conflict)\"/>"
                );
            } else {
                let color = if lease.exclusive { "#10b981" } else { "#38bdf8" };
                let _ = write!(
                    svg,
                    "<path class=\"pf-lease-line\" d=\"M {ax:.1} {ay:.1} C {cx1:.1} {ay:.1}, {cx2:.1} {ry:.1}, {rx:.1} {ry:.1}\" fill=\"none\" stroke=\"{color}\" stroke-width=\"1.4\" opacity=\"0.68\"/>"
                );
            }
        }
    }
    svg.push_str("</g>");

    // Left panel: hierarchy tree cards & parent-child connectors
    let _ = write!(svg, "<g class=\"pf-swarm-agents\" font-family=\"{FONT_SANS}\">");
    for (idx, item) in flat.iter().enumerate() {
        let y = list_top + (idx as f64) * (row_h + row_gap);
        let clamped_depth = item.depth.min(5);
        let indent = (clamped_depth as f64) * 18.0;
        let card_x = left_panel_x + 12.0 + indent;
        let card_w = (left_panel_w - 24.0 - indent).max(200.0);

        // Parent-to-child orthogonal tree branch
        if let Some(p_row) = item.parent_row {
            let p_depth = flat[p_row].depth.min(5);
            let px = left_panel_x + 12.0 + (p_depth as f64) * 18.0 + 8.0;
            let py = list_top + (p_row as f64) * (row_h + row_gap) + row_h;
            let cy = y + row_h * 0.5;
            let _ = write!(
                svg,
                "<path d=\"M {px:.1} {py:.1} L {px:.1} {cy:.1} L {card_x:.1} {cy:.1}\" fill=\"none\" stroke=\"#475569\" stroke-width=\"1.3\"/>"
            );
        }

        let in_conflict = conflicted_agents.contains(item.node.agent_id.as_str());
        let border = if in_conflict { "#f43f5e" } else { "#1e293b" };
        let sw = if in_conflict { "1.6" } else { "1.0" };
        let dot_color = item.node.state.color();

        let id_txt = sanitize_svg_text(&item.node.agent_id, 20);
        let role_txt = sanitize_svg_text(&item.node.role, 15);
        let state_txt = item.node.state.label(lang);

        let _ = write!(
            svg,
            "<rect x=\"{card_x:.1}\" y=\"{y:.1}\" width=\"{card_w:.1}\" height=\"{row_h:.1}\" rx=\"8\" fill=\"#111827\" stroke=\"{border}\" stroke-width=\"{sw}\"/>\
             <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"4.2\" fill=\"{dot_color}\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#f8fafc\" font-size=\"10.5\" font-weight=\"700\">{id_txt}</text>\
             <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#93c5fd\" font-size=\"9.5\">{role_txt} · {state_txt}</text>",
            card_x + 12.0,
            y + if compact { 13.0 } else { 15.0 },
            card_x + 22.0,
            y + if compact { 16.0 } else { 18.0 },
            card_x + card_w - 10.0,
            y + if compact { 16.0 } else { 18.0 },
        );

        if let Some(task) = item.node.active_task.as_deref().filter(|s| !s.trim().is_empty()) {
            let task_txt = sanitize_svg_text(task, 52);
            let _ = write!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"9\">{task_txt}</text>",
                card_x + 22.0,
                y + if compact { 28.0 } else { 34.0 },
            );
        }
    }
    svg.push_str("</g>");

    // Right panel: resource lease badges
    let _ = write!(svg, "<g class=\"pf-swarm-leases\" font-family=\"{FONT_SANS}\">");
    if resource_leases.is_empty() {
        let none_txt = lang.t("No active resource leases", "ไม่มีสิทธิ์ครอบครองทรัพยากร");
        let _ = write!(
            svg,
            "<rect x=\"{:.1}\" y=\"{list_top:.1}\" width=\"{:.1}\" height=\"64\" rx=\"10\" fill=\"#111827\" stroke=\"#334155\" stroke-dasharray=\"4 4\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#94a3b8\" font-size=\"10.5\">{none_txt}</text>",
            right_panel_x + 12.0,
            right_panel_w - 24.0,
            right_panel_x + right_panel_w * 0.5,
            list_top + 36.0
        );
    } else {
        for (idx, (&res, list)) in resource_leases.iter().enumerate() {
            let y = list_top + (idx as f64) * (lease_h + lease_gap);
            let bx = right_panel_x + 12.0;
            let bw = right_panel_w - 24.0;
            let is_conflict = conflicted_resources.contains(res);
            let any_excl = list.iter().any(|l| l.exclusive);
            let (fill, stroke, tag_fill, tag_ink, tag_txt) = if is_conflict {
                (
                    "#2a0b14",
                    "#ef4444",
                    "#4c0519",
                    "#fda4af",
                    lang.t("CONFLICT", "ขัดแย้ง"),
                )
            } else if any_excl {
                (
                    "#111827",
                    "#10b981",
                    "#064e3b",
                    "#a7f3d0",
                    lang.t("EXCL", "ผูกขาด"),
                )
            } else {
                (
                    "#111827",
                    "#38bdf8",
                    "#0c4a6e",
                    "#bae6fd",
                    lang.t("SHARED", "ร่วมกัน"),
                )
            };

            let res_txt = sanitize_svg_text(res, 28);
            let holders: Vec<String> = list
                .iter()
                .map(|l| sanitize_svg_text(&l.agent_id, 12))
                .collect();
            let holder_summary = if holders.len() > 2 {
                format!("{}, {} +{}", holders[0], holders[1], holders.len() - 2)
            } else {
                holders.join(", ")
            };
            let min_ttl = list.iter().filter_map(|l| l.ttl_secs).min();
            let ttl_suffix = match min_ttl {
                Some(s) => format!(" · {s}s"),
                None => String::new(),
            };

            let _ = write!(
                svg,
                "<rect x=\"{bx:.1}\" y=\"{y:.1}\" width=\"{bw:.1}\" height=\"{lease_h:.1}\" rx=\"8\" fill=\"{fill}\" stroke=\"{stroke}\" stroke-width=\"1.2\"/>\
                 <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{FONT_MONO}\" fill=\"#f8fafc\" font-size=\"10\" font-weight=\"600\">{res_txt}</text>\
                 <rect x=\"{:.1}\" y=\"{:.1}\" width=\"58\" height=\"16\" rx=\"8\" fill=\"{tag_fill}\" stroke=\"{stroke}\" stroke-width=\"0.8\"/>\
                 <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{tag_ink}\" font-size=\"8.5\" font-weight=\"700\">{tag_txt}</text>\
                 <text x=\"{:.1}\" y=\"{:.1}\" fill=\"#94a3b8\" font-size=\"9.2\">{holder_summary}{ttl_suffix}</text>",
                bx + 10.0,
                y + 17.5,
                bx + bw - 66.0,
                y + 6.0,
                bx + bw - 37.0,
                y + 17.0,
                bx + 10.0,
                y + 34.0,
            );
        }
    }
    svg.push_str("</g>");

    let footer_y = view_h - 12.0;
    let footer_hint = lang.t(
        "Solid green = exclusive lease · Cyan = shared lease · Dashed red = multi-agent resource contention",
        "เส้นเขียว = สิทธิ์ผูกขาด · เส้นฟ้า = สิทธิ์ร่วมกัน · เส้นประแดง = ข้อขัดแย้งระหว่างเอเจนต์",
    );
    let _ = write!(
        svg,
        "<text x=\"24\" y=\"{footer_y:.1}\" font-family=\"{FONT_SANS}\" fill=\"#64748b\" font-size=\"9.8\">{footer_hint}</text>\
         </svg>"
    );

    svg
}

// ============================================================================
// 3. SLO Latency Histogram SVG Visualizer
// ============================================================================

/// A single latency histogram bucket for [`render_slo_histogram_svg`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LatencyBucketVisual {
    pub label: String,
    pub upper_bound_ms: f64,
    pub count: u64,
}

/// Render a 100% Pure Rust zero-JS inline `<svg>` latency histogram with dashed SLO
/// threshold line, `p50`/`p95`/`p99` badges, and NaN/Inf/empty-safe scaling.
pub fn render_slo_histogram_svg(
    buckets: &[LatencyBucketVisual],
    p50_ms: f64,
    p95_ms: f64,
    p99_ms: f64,
    slo_target_ms: f64,
    lang: VisualLang,
) -> String {
    let title_text = lang.t(
        "SLO LATENCY HISTOGRAM · PURE RUST SVG",
        "ฮิสโตแกรมความหน่วง SLO · SVG ภาษา Rust แท้",
    );
    let aria_label = lang.t(
        "PanyaForge SLO Latency Histogram",
        "ฮิสโตแกรมความหน่วง SLO PanyaForge",
    );

    let p50 = sanitize_non_negative_f64(p50_ms);
    let p95 = sanitize_non_negative_f64(p95_ms);
    let p99 = sanitize_non_negative_f64(p99_ms);
    let slo = sanitize_non_negative_f64(slo_target_ms).filter(|&v| v > 0.0);

    const VIEW_W: f64 = 880.0;
    const VIEW_H: f64 = 352.0;

    let total_samples: u64 = buckets
        .iter()
        .fold(0u64, |acc, b| acc.saturating_add(b.count));
    let max_count: u64 = buckets.iter().map(|b| b.count).max().unwrap_or(0);

    // SLO compliance status pill
    let (slo_status_txt, slo_accent, slo_fill, slo_ink) = match (slo, p95, p99) {
        (Some(target), Some(v95), Some(v99)) => {
            if v99 <= target {
                (lang.t("PASS", "ผ่านเกณฑ์"), "#10b981", "#064e3b", "#a7f3d0")
            } else if v95 <= target {
                (
                    lang.t("WARN", "เฝ้าระวัง"),
                    "#f59e0b",
                    "#451a03",
                    "#fde68a",
                )
            } else {
                (
                    lang.t("BREACH", "เกินเกณฑ์"),
                    "#f43f5e",
                    "#4c0519",
                    "#fda4af",
                )
            }
        }
        (Some(target), Some(v95), None) => {
            if v95 <= target {
                (lang.t("PASS", "ผ่านเกณฑ์"), "#10b981", "#064e3b", "#a7f3d0")
            } else {
                (
                    lang.t("BREACH", "เกินเกณฑ์"),
                    "#f43f5e",
                    "#4c0519",
                    "#fda4af",
                )
            }
        }
        _ => (lang.t("NO SLO", "ไม่มีเกณฑ์"), "#64748b", "#1e293b", "#cbd5e1"),
    };

    let mut svg = String::with_capacity(4096);
    let _ = write!(
        svg,
        "<svg class=\"pf-visual-svg pf-slo-svg\" viewBox=\"0 0 {VIEW_W:.0} {VIEW_H:.0}\" width=\"100%\" role=\"img\" aria-label=\"{aria_label}\" xmlns=\"http://www.w3.org/2000/svg\">\
         <title>{title_text}</title>\
         <desc>{}</desc>",
        lang.t(
            "Pure Rust SVG latency histogram with p50/p95/p99 badges and dashed SLO threshold.",
            "ฮิสโตแกรมความหน่วงพร้อมค่า p50/p95/p99 และเส้นประเป้าหมาย SLO"
        )
    );
    write_svg_backdrop(&mut svg, "pf-slo");
    let _ = write!(
        svg,
        "</defs>\
         <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{VIEW_H:.0}\" rx=\"16\" fill=\"url(#pf-slo-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
         <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{VIEW_H:.0}\" rx=\"16\" fill=\"url(#pf-slo-grid)\"/>"
    );

    // Header + total samples + status badge
    let samples_lbl = format!(
        "{}: {}",
        lang.t("samples", "ตัวอย่าง"),
        format_u64(total_samples)
    );
    let _ = write!(
        svg,
        "<g font-family=\"{FONT_SANS}\">\
           <text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"13.5\" font-weight=\"700\">{title_text}</text>\
           <text x=\"758\" y=\"30\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10.5\">{samples_lbl}</text>\
           <rect x=\"772\" y=\"14\" width=\"84\" height=\"22\" rx=\"11\" fill=\"{slo_fill}\" stroke=\"{slo_accent}\" stroke-width=\"1\"/>\
           <text x=\"814\" y=\"29\" text-anchor=\"middle\" fill=\"{slo_ink}\" font-size=\"10\" font-weight=\"700\">{slo_status_txt}</text>",
    );

    // Percentile & SLO metric badges strip (p50, p95, p99, SLO target)
    let p50_str = format_ms_badge(p50, lang);
    let p95_str = format_ms_badge(p95, lang);
    let p99_str = format_ms_badge(p99, lang);
    let slo_str = format_ms_badge(slo, lang);

    let p95_color = match (p95, slo) {
        (Some(v), Some(t)) if v > t => "#f43f5e",
        _ => "#f59e0b",
    };
    let p99_color = match (p99, slo) {
        (Some(v), Some(t)) if v > t => "#f43f5e",
        _ => "#a78bfa",
    };

    let badges = [
        ("p50", p50_str.as_str(), "#38bdf8"),
        ("p95", p95_str.as_str(), p95_color),
        ("p99", p99_str.as_str(), p99_color),
        (lang.t("SLO Target", "เป้า SLO"), slo_str.as_str(), "#f43f5e"),
    ];
    for (idx, (k, v, color)) in badges.iter().enumerate() {
        let bx = 24.0 + (idx as f64) * 210.0;
        let _ = write!(
            svg,
            "<rect x=\"{bx:.1}\" y=\"44\" width=\"198\" height=\"36\" rx=\"9\" fill=\"#0f172a\" stroke=\"#1e293b\" stroke-width=\"1.1\"/>\
             <circle cx=\"{:.1}\" cy=\"62\" r=\"4\" fill=\"{color}\"/>\
             <text x=\"{:.1}\" y=\"66\" fill=\"#94a3b8\" font-size=\"10.5\" font-weight=\"600\">{k}</text>\
             <text x=\"{:.1}\" y=\"66\" text-anchor=\"end\" font-family=\"{FONT_MONO}\" fill=\"#f8fafc\" font-size=\"12\" font-weight=\"700\">{v}</text>",
            bx + 14.0,
            bx + 25.0,
            bx + 186.0
        );
    }
    svg.push_str("</g>");

    // Plot box
    let plot_x = 64.0_f64;
    let plot_y = 98.0_f64;
    let plot_w = 792.0_f64;
    let plot_h = 186.0_f64;
    let plot_bottom = plot_y + plot_h;

    let _ = write!(
        svg,
        "<rect x=\"{plot_x:.1}\" y=\"{plot_y:.1}\" width=\"{plot_w:.1}\" height=\"{plot_h:.1}\" rx=\"8\" fill=\"#0b1120\" fill-opacity=\"0.78\" stroke=\"#1e293b\" stroke-width=\"1\"/>"
    );

    if buckets.is_empty() || max_count == 0 {
        let empty_main = lang.t("No latency samples recorded", "ยังไม่มีตัวอย่างความหน่วง");
        let empty_sub = lang.t(
            "Emit timing metrics to populate the SLO latency distribution",
            "ส่งข้อมูลเวลาประมวลผลเพื่อแสดงการกระจายความหน่วง SLO",
        );
        let _ = write!(
            svg,
            "<g font-family=\"{FONT_SANS}\">\
               <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"12.5\" font-weight=\"600\">{empty_main}</text>\
               <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"10.5\">{empty_sub}</text>\
             </g></svg>",
            plot_x + plot_w * 0.5,
            plot_y + plot_h * 0.46,
            plot_x + plot_w * 0.5,
            plot_y + plot_h * 0.60,
        );
        return svg;
    }

    // Horizontal Y-axis gridlines & labels
    let _ = write!(svg, "<g font-family=\"{FONT_MONO}\">");
    for step in 0..=4 {
        let frac = (step as f64) / 4.0;
        let gy = plot_bottom - frac * plot_h;
        let tick_val = ((max_count as f64) * frac).round() as u64;
        let _ = write!(
            svg,
            "<line x1=\"{plot_x:.1}\" y1=\"{gy:.1}\" x2=\"{:.1}\" y2=\"{gy:.1}\" stroke=\"#1e293b\" stroke-width=\"1\" stroke-dasharray=\"3 3\"/>\
             <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#64748b\" font-size=\"9.5\">{}</text>",
            plot_x + plot_w,
            plot_x - 8.0,
            gy + 3.5,
            format_u64(tick_val)
        );
    }
    svg.push_str("</g>");

    // Histogram bars (safe against very large bucket counts by capping step cleanly)
    let visible_count = buckets.len().min(32);
    let visible_buckets = &buckets[..visible_count];
    let inner_pad = 12.0_f64;
    let usable_w = (plot_w - inner_pad * 2.0).max(1.0);
    let slot_w = usable_w / (visible_count as f64);
    let bar_gap = (slot_w * 0.18).clamp(2.0, 12.0);
    let bar_w = (slot_w - bar_gap).max(3.0);

    let _ = write!(svg, "<g class=\"pf-slo-bars\" font-family=\"{FONT_SANS}\">");
    for (idx, bucket) in visible_buckets.iter().enumerate() {
        let bx = plot_x + inner_pad + (idx as f64) * slot_w + bar_gap * 0.5;
        let ratio = (bucket.count as f64) / (max_count.max(1) as f64);
        let raw_h = if ratio.is_finite() && ratio > 0.0 {
            (ratio * (plot_h - 16.0)).clamp(3.0, plot_h - 16.0)
        } else {
            0.0
        };
        let by = plot_bottom - raw_h;

        let upper_finite = sanitize_non_negative_f64(bucket.upper_bound_ms);
        let bar_color = match (upper_finite, slo) {
            (Some(ub), Some(target)) if ub > target * 1.5 => "#f43f5e",
            (Some(ub), Some(target)) if ub > target => "#f59e0b",
            _ => "#10b981",
        };

        if raw_h > 0.0 {
            let _ = write!(
                svg,
                "<rect x=\"{bx:.1}\" y=\"{by:.1}\" width=\"{bar_w:.1}\" height=\"{raw_h:.1}\" rx=\"4\" fill=\"{bar_color}\" fill-opacity=\"0.88\"/>"
            );
            if visible_count <= 16 {
                let _ = write!(
                    svg,
                    "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_MONO}\" fill=\"#cbd5e1\" font-size=\"9\">{}</text>",
                    bx + bar_w * 0.5,
                    (by - 4.0).max(plot_y + 10.0),
                    format_u64(bucket.count)
                );
            }
        }

        // X-axis bucket label (sanitized)
        let show_label = visible_count <= 14 || idx % 2 == 0 || idx == visible_count - 1;
        if show_label {
            let lbl = sanitize_svg_text(&bucket.label, 10);
            let _ = write!(
                svg,
                "<text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_MONO}\" fill=\"#94a3b8\" font-size=\"9\">{lbl}</text>",
                bx + bar_w * 0.5,
                plot_bottom + 16.0
            );
        }
    }
    svg.push_str("</g>");

    // Dashed SLO threshold vertical line
    if let Some(target) = slo {
        let mut slo_x = plot_x + inner_pad + usable_w;
        let mut prev_bound = 0.0_f64;
        for (idx, bucket) in visible_buckets.iter().enumerate() {
            let slot_start = plot_x + inner_pad + (idx as f64) * slot_w;
            if let Some(ub) = sanitize_non_negative_f64(bucket.upper_bound_ms) {
                if target <= ub {
                    let span = (ub - prev_bound).max(f64::EPSILON);
                    let frac = ((target - prev_bound) / span).clamp(0.0, 1.0);
                    slo_x = slot_start + frac * slot_w;
                    break;
                }
                prev_bound = ub;
            }
        }
        slo_x = slo_x.clamp(plot_x + 8.0, plot_x + plot_w - 8.0);
        let slo_pill = format!(
            "{} {}",
            lang.t("SLO", "เป้า SLO"),
            format_ms_badge(Some(target), lang)
        );
        let pill_w = (slo_pill.chars().count() as f64 * 6.5 + 16.0).clamp(64.0, 128.0);
        let pill_x = (slo_x - pill_w * 0.5).clamp(plot_x + 4.0, plot_x + plot_w - pill_w - 4.0);
        let _ = write!(
            svg,
            "<g class=\"pf-slo-threshold\" font-family=\"{FONT_SANS}\">\
               <line x1=\"{slo_x:.1}\" y1=\"{plot_y:.1}\" x2=\"{slo_x:.1}\" y2=\"{plot_bottom:.1}\" stroke=\"#f43f5e\" stroke-width=\"2\" stroke-dasharray=\"6 4\"/>\
               <rect x=\"{pill_x:.1}\" y=\"{:.1}\" width=\"{pill_w:.1}\" height=\"18\" rx=\"9\" fill=\"#4c0519\" stroke=\"#f43f5e\" stroke-width=\"1\"/>\
               <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#fda4af\" font-size=\"9.2\" font-weight=\"700\">{slo_pill}</text>\
             </g>",
            plot_y + 4.0,
            pill_x + pill_w * 0.5,
            plot_y + 16.0,
        );
    }

    // Footer caption
    let footer_txt = lang.t(
        "Green bars = within SLO target · Amber/Rose = exceeds SLO threshold",
        "แท่งเขียว = อยู่ในเกณฑ์ SLO · เหลือง/แดง = เกินเกณฑ์ SLO",
    );
    let _ = write!(
        svg,
        "<text x=\"24\" y=\"{:.1}\" font-family=\"{FONT_SANS}\" fill=\"#64748b\" font-size=\"9.8\">{footer_txt}</text>\
         </svg>",
        VIEW_H - 14.0
    );

    svg
}

// ============================================================================
// 4. Merkle Sync Diff SVG Visualizer
// ============================================================================

/// Sync state of an individual Merkle leaf bucket.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum MerkleLeafState {
    Synced,
    Diverged,
    LocalOnly,
    RemoteOnly,
}

impl MerkleLeafState {
    fn is_synced(self) -> bool {
        matches!(self, Self::Synced)
    }

    fn palette(self) -> (&'static str, &'static str, &'static str) {
        // (accent, fill, text)
        match self {
            Self::Synced => ("#10b981", "#064e3b", "#a7f3d0"),
            Self::Diverged => ("#f59e0b", "#451a03", "#fde68a"),
            Self::LocalOnly => ("#38bdf8", "#0c4a6e", "#bae6fd"),
            Self::RemoteOnly => ("#a78bfa", "#2e1065", "#ddd6fe"),
        }
    }

    fn label(self, lang: VisualLang) -> &'static str {
        match self {
            Self::Synced => lang.t("Synced", "ตรงกัน"),
            Self::Diverged => lang.t("Diverged", "ต่างกัน"),
            Self::LocalOnly => lang.t("Local Only", "เฉพาะเครื่องนี้"),
            Self::RemoteOnly => lang.t("Remote Only", "เฉพาะฝั่งไกล"),
        }
    }
}

/// A leaf bucket inside [`MerkleVisualSummary`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleVisualLeaf {
    pub bucket_id: String,
    pub label: String,
    pub local_hash: String,
    pub remote_hash: Option<String>,
    pub state: MerkleLeafState,
    pub item_count: usize,
}

/// Compact summary of a Merkle tree sync snapshot for [`render_merkle_sync_svg`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MerkleVisualSummary {
    pub namespace: String,
    pub local_root_sha256: String,
    pub remote_root_sha256: Option<String>,
    pub peer_label: Option<String>,
    pub leaves: Vec<MerkleVisualLeaf>,
}

#[derive(Debug, Clone)]
struct TreeNodeGeom {
    x: f64,
    y: f64,
    synced: bool,
    children: Vec<usize>,
}

/// Render a 100% Pure Rust zero-JS inline `<svg>` compact binary Merkle root/subtree diff.
///
/// Features:
/// - Synced (green) vs diverged (amber) subtree and leaf propagation.
/// - Truncated SHA-256 local & remote root fingerprints (redacted + XML-escaped).
/// - Deterministic leaf ordering and overflow-safe layout for large leaf sets.
pub fn render_merkle_sync_svg(summary: &MerkleVisualSummary, lang: VisualLang) -> String {
    let title_text = lang.t(
        "MERKLE CRDT SYNC DIFF · PURE RUST SVG",
        "ความต่างการซิงค์ MERKLE CRDT · SVG ภาษา Rust แท้",
    );
    let aria_label = lang.t(
        "PanyaForge Merkle Sync Diff",
        "ความต่างการซิงค์ Merkle PanyaForge",
    );

    // Deterministic leaf sorting by bucket_id then label.
    let mut sorted_leaves: Vec<&MerkleVisualLeaf> = summary.leaves.iter().collect();
    sorted_leaves.sort_by(|a, b| {
        a.bucket_id
            .cmp(&b.bucket_id)
            .then_with(|| a.label.cmp(&b.label))
    });

    let synced_n = sorted_leaves.iter().filter(|l| l.state.is_synced()).count();
    let diverged_n = sorted_leaves.len().saturating_sub(synced_n);
    let total_items: usize = sorted_leaves
        .iter()
        .fold(0usize, |acc, l| acc.saturating_add(l.item_count));

    let roots_match = match summary.remote_root_sha256.as_deref() {
        Some(rem) if !rem.trim().is_empty() => rem.trim() == summary.local_root_sha256.trim(),
        _ => diverged_n == 0,
    };
    let all_synced = diverged_n == 0 && roots_match;

    let ns_txt = sanitize_svg_text(
        if summary.namespace.trim().is_empty() {
            "default"
        } else {
            &summary.namespace
        },
        24,
    );
    let local_fp = format_fingerprint(&summary.local_root_sha256);
    let remote_fp = summary
        .remote_root_sha256
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(format_fingerprint);
    let peer_txt = summary
        .peer_label
        .as_deref()
        .filter(|s| !s.trim().is_empty())
        .map(|p| sanitize_svg_text(p, 20));

    const VIEW_W: f64 = 880.0;
    const MAX_VISIBLE_LEAVES: usize = 8;

    let visible_leaves: Vec<&MerkleVisualLeaf> =
        sorted_leaves.iter().copied().take(MAX_VISIBLE_LEAVES).collect();
    let hidden_leaves = sorted_leaves.len().saturating_sub(visible_leaves.len());

    let view_h = if visible_leaves.is_empty() {
        260.0_f64
    } else if visible_leaves.len() <= 2 {
        320.0_f64
    } else {
        378.0_f64
    };

    let (status_txt, status_accent, status_fill, status_ink) = if all_synced {
        (
            lang.t("IN SYNC", "ซิงค์ตรงกัน"),
            "#10b981",
            "#064e3b",
            "#a7f3d0",
        )
    } else {
        (
            lang.t("DIFF DETECTED", "พบความต่าง"),
            "#f59e0b",
            "#451a03",
            "#fde68a",
        )
    };

    let mut svg = String::with_capacity(4096);
    let _ = write!(
        svg,
        "<svg class=\"pf-visual-svg pf-merkle-svg\" viewBox=\"0 0 {VIEW_W:.0} {view_h:.0}\" width=\"100%\" role=\"img\" aria-label=\"{aria_label}\" xmlns=\"http://www.w3.org/2000/svg\">\
         <title>{title_text}</title>\
         <desc>{}</desc>",
        lang.t(
            "Binary Merkle root and subtree diff highlighting synced green and diverged amber leaves.",
            "แผนผัง Merkle แบบทวิภาคีแสดงโหนดที่ตรงกันสีเขียวและที่ต่างกันสีเหลืองอำพัน"
        )
    );
    write_svg_backdrop(&mut svg, "pf-merkle");
    let _ = write!(
        svg,
        "</defs>\
         <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{view_h:.0}\" rx=\"16\" fill=\"url(#pf-merkle-bg)\" stroke=\"#1e293b\" stroke-width=\"1.5\"/>\
         <rect x=\"0\" y=\"0\" width=\"{VIEW_W:.0}\" height=\"{view_h:.0}\" rx=\"16\" fill=\"url(#pf-merkle-grid)\"/>"
    );

    // Header bar
    let peer_suffix = match peer_txt {
        Some(p) => format!(" · {}: {p}", lang.t("peer", "คู่ซิงค์")),
        None => String::new(),
    };
    let _ = write!(
        svg,
        "<g font-family=\"{FONT_SANS}\">\
           <text x=\"24\" y=\"30\" fill=\"#f8fafc\" font-size=\"13.5\" font-weight=\"700\">{title_text}</text>\
           <text x=\"728\" y=\"30\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"10.5\">ns: {ns_txt}{peer_suffix}</text>\
           <rect x=\"742\" y=\"14\" width=\"114\" height=\"22\" rx=\"11\" fill=\"{status_fill}\" stroke=\"{status_accent}\" stroke-width=\"1\"/>\
           <text x=\"799\" y=\"29\" text-anchor=\"middle\" fill=\"{status_ink}\" font-size=\"9.8\" font-weight=\"700\">{status_txt}</text>\
         </g>"
    );

    // Root fingerprint card (top center)
    let root_w = 344.0_f64;
    let root_h = 58.0_f64;
    let root_x = (VIEW_W - root_w) * 0.5;
    let root_y = 48.0_f64;
    let root_cx = VIEW_W * 0.5;
    let root_bottom_y = root_y + root_h;

    let remote_line = match remote_fp {
        Some(rfp) => format!("{}: {rfp}", lang.t("remote", "ฝั่งไกล")),
        None => format!(
            "{}: {} · {}: {}",
            lang.t("synced", "ตรงกัน"),
            format_usize(synced_n),
            lang.t("diverged", "ต่างกัน"),
            format_usize(diverged_n)
        ),
    };
    let _ = write!(
        svg,
        "<g class=\"pf-merkle-root\" font-family=\"{FONT_SANS}\">\
           <rect x=\"{root_x:.1}\" y=\"{root_y:.1}\" width=\"{root_w:.1}\" height=\"{root_h:.1}\" rx=\"12\" fill=\"#0f172a\" stroke=\"{status_accent}\" stroke-width=\"1.8\"/>\
           <text x=\"{:.1}\" y=\"{:.1}\" fill=\"{status_ink}\" font-size=\"10\" font-weight=\"700\">SHA-256 MERKLE ROOT</text>\
           <text x=\"{:.1}\" y=\"{:.1}\" text-anchor=\"end\" fill=\"#94a3b8\" font-size=\"9.5\">{}: {}</text>\
           <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{FONT_MONO}\" fill=\"#f8fafc\" font-size=\"11\" font-weight=\"700\">{}: {local_fp}</text>\
           <text x=\"{:.1}\" y=\"{:.1}\" font-family=\"{FONT_MONO}\" fill=\"#94a3b8\" font-size=\"9.5\">{remote_line}</text>\
         </g>",
        root_x + 14.0,
        root_y + 17.0,
        root_x + root_w - 14.0,
        root_y + 17.0,
        lang.t("items", "รายการ"),
        format_usize(total_items),
        root_x + 14.0,
        root_y + 35.0,
        lang.t("local", "เครื่องนี้"),
        root_x + 14.0,
        root_y + 50.0,
    );

    if visible_leaves.is_empty() {
        let empty_main = lang.t(
            "No Merkle leaves in snapshot",
            "ยังไม่มีโหนดใบใน Merkle snapshot",
        );
        let empty_sub = lang.t(
            "Populate namespace buckets to compute binary subtree diffs",
            "เพิ่มข้อมูลในเนมสเปซเพื่อคำนวณความต่างของต้นไม้ Merkle",
        );
        let _ = write!(
            svg,
            "<g font-family=\"{FONT_SANS}\">\
               <rect x=\"44\" y=\"132\" width=\"792\" height=\"92\" rx=\"12\" fill=\"#0f172a\" fill-opacity=\"0.75\" stroke=\"#334155\" stroke-dasharray=\"5 4\"/>\
               <text x=\"440\" y=\"174\" text-anchor=\"middle\" fill=\"#cbd5e1\" font-size=\"12.5\" font-weight=\"600\">{empty_main}</text>\
               <text x=\"440\" y=\"196\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"10.5\">{empty_sub}</text>\
             </g></svg>"
        );
        return svg;
    }

    // Build bottom-up binary tree levels from visible leaves up to children of root.
    let leaf_count = visible_leaves.len();
    let pad_x = 28.0_f64;
    let usable_w = VIEW_W - pad_x * 2.0;
    let slot_w = usable_w / (leaf_count as f64);
    let leaf_card_w = (slot_w - 10.0).clamp(78.0, 160.0);
    let leaf_card_h = 74.0_f64;
    let leaf_y = view_h - 40.0 - leaf_card_h;

    let mut levels: Vec<Vec<TreeNodeGeom>> = Vec::new();
    let mut bottom_level: Vec<TreeNodeGeom> = Vec::with_capacity(leaf_count);
    for (idx, leaf) in visible_leaves.iter().enumerate() {
        let cx = pad_x + (idx as f64 + 0.5) * slot_w;
        bottom_level.push(TreeNodeGeom {
            x: cx,
            y: leaf_y,
            synced: leaf.state.is_synced(),
            children: Vec::new(),
        });
    }
    levels.push(bottom_level);

    // Pairwise collapse until 1 node remains (which aligns with the Root card).
    while levels.last().is_some_and(|lvl| lvl.len() > 1) {
        let prev_len = levels.last().map_or(0, Vec::len);
        let mut next_level: Vec<TreeNodeGeom> = Vec::with_capacity(prev_len.div_ceil(2));
        if let Some(prev) = levels.last() {
            let mut idx = 0usize;
            while idx < prev.len() {
                if idx + 1 < prev.len() {
                    let a = &prev[idx];
                    let b = &prev[idx + 1];
                    next_level.push(TreeNodeGeom {
                        x: (a.x + b.x) * 0.5,
                        y: 0.0,
                        synced: a.synced && b.synced,
                        children: vec![idx, idx + 1],
                    });
                    idx += 2;
                } else {
                    let a = &prev[idx];
                    next_level.push(TreeNodeGeom {
                        x: a.x,
                        y: 0.0,
                        synced: a.synced,
                        children: vec![idx],
                    });
                    idx += 1;
                }
            }
        }
        levels.push(next_level);
    }

    // Assign vertical Y positions evenly between root_bottom_y and leaf_y.
    let total_levels = levels.len();
    if total_levels > 1 {
        let span_y = (leaf_y - root_bottom_y).max(40.0);
        for (lvl_idx, lvl) in levels.iter_mut().enumerate() {
            if lvl_idx == 0 {
                for n in lvl.iter_mut() {
                    n.y = leaf_y;
                }
            } else if lvl_idx == total_levels - 1 {
                for n in lvl.iter_mut() {
                    n.x = root_cx;
                    n.y = root_bottom_y;
                }
            } else {
                let frac = (lvl_idx as f64) / ((total_levels - 1) as f64);
                let y = leaf_y - frac * span_y;
                for n in lvl.iter_mut() {
                    n.y = y;
                }
            }
        }
    } else if let Some(only) = levels.first_mut() {
        // Single leaf directly under root
        let _ = only;
    }

    // Draw tree edges from top down
    svg.push_str("<g class=\"pf-merkle-edges\">");
    if total_levels == 1 {
        if let Some(leaf_node) = levels[0].first() {
            let stroke = if leaf_node.synced { "#10b981" } else { "#f59e0b" };
            let _ = write!(
                svg,
                "<path d=\"M {root_cx:.1} {root_bottom_y:.1} C {root_cx:.1} {:.1}, {:.1} {:.1}, {:.1} {:.1}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"2\"/>",
                (root_bottom_y + leaf_node.y) * 0.5,
                leaf_node.x,
                (root_bottom_y + leaf_node.y) * 0.5,
                leaf_node.x,
                leaf_node.y,
            );
        }
    } else {
        for lvl_idx in (1..total_levels).rev() {
            let parent_lvl = &levels[lvl_idx];
            let child_lvl = &levels[lvl_idx - 1];
            for parent in parent_lvl {
                for &c_idx in &parent.children {
                    if let Some(child) = child_lvl.get(c_idx) {
                        let stroke = if child.synced { "#10b981" } else { "#f59e0b" };
                        let sw = if child.synced { "1.6" } else { "2.2" };
                        let dash = if child.synced {
                            ""
                        } else {
                            " stroke-dasharray=\"5 3\""
                        };
                        let mid_y = (parent.y + child.y) * 0.5;
                        let _ = write!(
                            svg,
                            "<path d=\"M {:.1} {:.1} C {:.1} {mid_y:.1}, {:.1} {mid_y:.1}, {:.1} {:.1}\" fill=\"none\" stroke=\"{stroke}\" stroke-width=\"{sw}\"{dash} opacity=\"0.88\"/>",
                            parent.x,
                            parent.y,
                            parent.x,
                            child.x,
                            child.x,
                            child.y,
                        );
                    }
                }
            }
        }
    }
    svg.push_str("</g>");

    // Draw intermediate subtree digest nodes
    svg.push_str("<g class=\"pf-merkle-subtrees\">");
    if total_levels > 2 {
        for lvl in &levels[1..total_levels - 1] {
            for node in lvl {
                let (accent, fill) = if node.synced {
                    ("#10b981", "#064e3b")
                } else {
                    ("#f59e0b", "#451a03")
                };
                let _ = write!(
                    svg,
                    "<circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"11\" fill=\"{fill}\" stroke=\"{accent}\" stroke-width=\"1.8\"/>\
                     <circle cx=\"{:.1}\" cy=\"{:.1}\" r=\"3.5\" fill=\"{accent}\"/>",
                    node.x, node.y, node.x, node.y
                );
            }
        }
    }
    svg.push_str("</g>");

    // Draw leaf cards
    let _ = write!(svg, "<g class=\"pf-merkle-leaves\" font-family=\"{FONT_SANS}\">");
    for (idx, leaf) in visible_leaves.iter().enumerate() {
        let cx = levels[0][idx].x;
        let lx = (cx - leaf_card_w * 0.5).clamp(16.0, VIEW_W - leaf_card_w - 16.0);
        let (accent, fill, ink) = leaf.state.palette();
        let b_txt = sanitize_svg_text(&leaf.label, 12);
        let h_short = format_fingerprint_sized(&leaf.local_hash, 6, 4);
        let st_lbl = leaf.state.label(lang);

        let _ = write!(
            svg,
            "<rect x=\"{lx:.1}\" y=\"{leaf_y:.1}\" width=\"{leaf_card_w:.1}\" height=\"{leaf_card_h:.1}\" rx=\"9\" fill=\"#0f172a\" stroke=\"{accent}\" stroke-width=\"1.4\"/>\
             <rect x=\"{:.1}\" y=\"{:.1}\" width=\"{:.1}\" height=\"16\" rx=\"7\" fill=\"{fill}\" stroke=\"{accent}\" stroke-width=\"0.7\"/>\
             <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"{ink}\" font-size=\"8.5\" font-weight=\"700\">{st_lbl}</text>\
             <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#f8fafc\" font-size=\"10\" font-weight=\"700\">{b_txt}</text>\
             <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" font-family=\"{FONT_MONO}\" fill=\"#94a3b8\" font-size=\"8.5\">{h_short}</text>\
             <text x=\"{cx:.1}\" y=\"{:.1}\" text-anchor=\"middle\" fill=\"#64748b\" font-size=\"8.5\">{} {}</text>",
            lx + 8.0,
            leaf_y + 6.0,
            leaf_card_w - 16.0,
            leaf_y + 17.0,
            leaf_y + 37.0,
            leaf_y + 52.0,
            leaf_y + 66.0,
            format_usize(leaf.item_count),
            lang.t("items", "รายการ"),
        );
    }
    svg.push_str("</g>");

    // Footer summary
    let overflow_note = if hidden_leaves > 0 {
        format!(
            " · +{} {}",
            format_usize(hidden_leaves),
            lang.t("more leaves", "โหนดใบเพิ่มเติม")
        )
    } else {
        String::new()
    };
    let footer_txt = format!(
        "{}: {} ({}) · {}: {} ({}){overflow_note}",
        lang.t("Synced", "ตรงกัน"),
        format_usize(synced_n),
        lang.t("green", "เขียว"),
        lang.t("Diverged", "ต่างกัน"),
        format_usize(diverged_n),
        lang.t("amber", "เหลืองอำพัน"),
    );
    let _ = write!(
        svg,
        "<text x=\"24\" y=\"{:.1}\" font-family=\"{FONT_SANS}\" fill=\"#94a3b8\" font-size=\"10\">{footer_txt}</text>\
         </svg>",
        view_h - 14.0
    );

    svg
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitize_redacts_secrets_and_defangs_xss() {
        let raw = "key=sk-1234567890abcdefghijklmno <script>alert(1)</script> onerror=alert(2) javascript:evil()";
        let clean = sanitize_svg_text(raw, 200);
        assert!(!clean.contains("sk-1234567890abcdefghijklmno"));
        assert!(clean.contains("[REDACTED]"));
        assert!(!clean.to_ascii_lowercase().contains("<script"));
        assert!(!clean.to_ascii_lowercase().contains("onerror="));
        assert!(!clean.to_ascii_lowercase().contains("javascript:"));
        assert!(clean.contains("&lt;script&gt;"));
    }

    #[test]
    fn sanitize_preserves_normal_equals_and_thai() {
        let raw = "เชื่อมต่อ connection=ok สำหรับงาน PanyaForge";
        let clean = sanitize_svg_text(raw, 100);
        assert!(clean.contains("connection=ok"));
        assert!(clean.contains("เชื่อมต่อ"));
    }

    #[test]
    fn fingerprint_truncates_and_redacts() {
        let fp = format_fingerprint("a1b2c3d4e5f60718293a4b5c6d7e8f90a1b2c3d4e5f60718293a4b5c6d7e8f90");
        assert_eq!(fp, "a1b2c3d4…7e8f90");
        let empty_fp = format_fingerprint("   ");
        assert_eq!(empty_fp, "00000000…");
    }

    #[test]
    fn goal_dag_handles_cycle_without_looping() {
        let nodes = vec![
            GoalVisualNode {
                id: "a".into(),
                title: "Step A".into(),
                status: GoalVisualStatus::InProgress,
                owner: None,
                progress_pct: Some(50),
                critical_path: true,
            },
            GoalVisualNode {
                id: "b".into(),
                title: "Step B".into(),
                status: GoalVisualStatus::Blocked,
                owner: None,
                progress_pct: None,
                critical_path: true,
            },
        ];
        let edges = vec![
            GoalVisualEdge {
                from: "a".into(),
                to: "b".into(),
                critical: true,
                label: None,
            },
            GoalVisualEdge {
                from: "b".into(),
                to: "a".into(),
                critical: false,
                label: Some("cycle".into()),
            },
        ];
        let svg = render_goal_dag_svg(&nodes, &edges, VisualLang::En);
        assert!(is_safe_zero_js_svg(&svg));
        assert!(svg.contains("Step A"));
        assert!(svg.contains("Step B"));
    }

    #[test]
    fn slo_histogram_handles_nan_and_inf_safely() {
        let buckets = vec![
            LatencyBucketVisual {
                label: "10ms".into(),
                upper_bound_ms: f64::NAN,
                count: 5,
            },
            LatencyBucketVisual {
                label: "+Inf".into(),
                upper_bound_ms: f64::INFINITY,
                count: 2,
            },
        ];
        let svg = render_slo_histogram_svg(
            &buckets,
            f64::NAN,
            f64::INFINITY,
            f64::NEG_INFINITY,
            f64::NAN,
            VisualLang::En,
        );
        assert!(is_safe_zero_js_svg(&svg));
        assert!(!svg.contains("NaN"));
        assert!(!svg.contains("inf"));
        assert!(!svg.contains("Infinity"));
    }
}
