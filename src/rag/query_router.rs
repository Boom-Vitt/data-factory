//! Phase 61: Deterministic, Zero-LLM Query Complexity & Latency-Aware Retrieval Router.
//!
//! Analyzes English, Thai, and mixed bilingual queries without invoking an external LLM,
//! extracts structural complexity features (token count, script mix, temporal/as-of cues,
//! causal/multi-hop markers, relational/graph markers, code/symbol tokens, thematic/summary
//! cues), selects the optimal retrieval strategy across 6 concrete pipelines, enforces
//! caller `latency_budget_ms` via deterministic graceful downgrade, and produces
//! bit-identical [`RoutingDecision`] outputs with bilingual EN+TH rationales.

use crate::brain::tokens::narrow_scopes;
use crate::rag::tokenizer::tokenize;
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use regex::Regex;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::sync::OnceLock;
use unicode_normalization::UnicodeNormalization;

/// Maximum accepted raw query length in UTF-8 bytes.
pub const MAX_ROUTER_QUERY_BYTES: usize = 16_384;

/// Concrete retrieval pipeline selected by the Phase 61 router.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalStrategy {
    /// Ultra-fast BM25F lexical search for exact lookups, code symbols, and tiny latency budgets.
    Bm25Fast,
    /// Balanced BM25F + dense vector hybrid fusion for general semantic queries.
    HybridBalanced,
    /// Dual-node HippoRAG knowledge graph traversal for entity-relational queries.
    HippoDualGraph,
    /// Bi-temporal conductance-guided retrieval for as-of, timeline, and historical queries.
    ConductanceTemporal,
    /// Deep Wave-2 multi-hop PPR + iterative evidence bridging for causal/analytical queries.
    Wave2DeepMultiHop,
    /// Hierarchical RAPTOR summary tree retrieval for holistic thematic/architecture overviews.
    RaptorThematic,
}

impl RetrievalStrategy {
    /// Canonical snake_case identifier for deterministic serialization and map keys.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Bm25Fast => "bm25_fast",
            Self::HybridBalanced => "hybrid_balanced",
            Self::HippoDualGraph => "hippo_dual_graph",
            Self::ConductanceTemporal => "conductance_temporal",
            Self::Wave2DeepMultiHop => "wave2_deep_multi_hop",
            Self::RaptorThematic => "raptor_thematic",
        }
    }

    /// Estimated median end-to-end execution latency in milliseconds for budget planning.
    pub fn estimated_latency_ms(self) -> u32 {
        match self {
            Self::Bm25Fast => 5,
            Self::HybridBalanced => 20,
            Self::RaptorThematic => 40,
            Self::HippoDualGraph => 50,
            Self::ConductanceTemporal => 60,
            Self::Wave2DeepMultiHop => 120,
        }
    }

    /// Deterministic graceful downgrade chain starting from `self` down to [`Self::Bm25Fast`].
    pub fn fallback_chain(self) -> Vec<RetrievalStrategy> {
        match self {
            Self::Bm25Fast => vec![Self::Bm25Fast],
            Self::HybridBalanced => vec![Self::HybridBalanced, Self::Bm25Fast],
            Self::HippoDualGraph => {
                vec![Self::HippoDualGraph, Self::HybridBalanced, Self::Bm25Fast]
            }
            Self::ConductanceTemporal => vec![
                Self::ConductanceTemporal,
                Self::HybridBalanced,
                Self::Bm25Fast,
            ],
            Self::RaptorThematic => {
                vec![Self::RaptorThematic, Self::HybridBalanced, Self::Bm25Fast]
            }
            Self::Wave2DeepMultiHop => vec![
                Self::Wave2DeepMultiHop,
                Self::HybridBalanced,
                Self::Bm25Fast,
            ],
        }
    }

    fn display_en(self) -> &'static str {
        match self {
            Self::Bm25Fast => "BM25 Fast Lexical",
            Self::HybridBalanced => "Hybrid Balanced (BM25 + Dense)",
            Self::HippoDualGraph => "HippoRAG Dual-Graph Relational",
            Self::ConductanceTemporal => "Conductance Temporal / As-Of",
            Self::Wave2DeepMultiHop => "Wave-2 Deep Multi-Hop Causal",
            Self::RaptorThematic => "RAPTOR Thematic Summary Tree",
        }
    }

    fn display_th(self) -> &'static str {
        match self {
            Self::Bm25Fast => "ค้นหาคำตรงตัวแบบเร็ว (BM25 Fast)",
            Self::HybridBalanced => "ค้นหาแบบผสมผสานสมดุล (Hybrid Balanced)",
            Self::HippoDualGraph => "ค้นหาเชิงความสัมพันธ์บนกราฟความรู้ (HippoRAG Dual-Graph)",
            Self::ConductanceTemporal => "ค้นหาเชิงเวลาและประวัติย้อนหลัง (Conductance Temporal)",
            Self::Wave2DeepMultiHop => "ค้นหาเชิงสาเหตุหลายขั้นตอนแบบลึก (Wave-2 Deep Multi-Hop)",
            Self::RaptorThematic => "ค้นหาภาพรวมเชิงโครงสร้างสรุปผล (RAPTOR Thematic)",
        }
    }
}

/// Script composition detected across the query text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ScriptMix {
    EnglishOnly,
    ThaiOnly,
    BilingualEnTh,
    OtherOrMixed,
}

impl ScriptMix {
    fn label_en(self) -> &'static str {
        match self {
            Self::EnglishOnly => "English",
            Self::ThaiOnly => "Thai",
            Self::BilingualEnTh => "bilingual EN+TH",
            Self::OtherOrMixed => "symbolic/mixed",
        }
    }

    fn label_th(self) -> &'static str {
        match self {
            Self::EnglishOnly => "ภาษาอังกฤษ",
            Self::ThaiOnly => "ภาษาไทย",
            Self::BilingualEnTh => "สองภาษา (อังกฤษ+ไทย)",
            Self::OtherOrMixed => "สัญลักษณ์/ผสม",
        }
    }
}

/// Explicit structural features extracted deterministically from a user query.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QueryFeatures {
    pub token_count: usize,
    pub raw_word_count: usize,
    pub char_count: usize,
    pub script_mix: ScriptMix,
    pub thai_char_count: usize,
    pub latin_char_count: usize,
    pub thai_ratio: f64,
    pub clause_count: usize,
    pub complexity_score: f64,
    pub temporal_cues: Vec<String>,
    pub causal_multihop_cues: Vec<String>,
    pub relational_graph_cues: Vec<String>,
    pub code_symbol_cues: Vec<String>,
    pub thematic_summary_cues: Vec<String>,
}

/// Request payload for scope-aware and latency-budget-aware query routing.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct RoutingRequest {
    pub query: String,
    #[serde(default)]
    pub latency_budget_ms: Option<u32>,
    #[serde(default)]
    pub namespace: Option<String>,
}

/// Deterministic output of the Phase 61 query router.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RoutingDecision {
    pub selected_strategy: RetrievalStrategy,
    pub ideal_strategy: RetrievalStrategy,
    pub downgraded: bool,
    pub latency_budget_ms: Option<u32>,
    pub estimated_latency_ms: u32,
    pub confidence: f64,
    pub fallback_chain: Vec<RetrievalStrategy>,
    pub strategy_scores: BTreeMap<String, f64>,
    pub features: QueryFeatures,
    pub rationale_en: String,
    pub rationale_th: String,
    pub resolved_scopes: Option<Vec<String>>,
}

const TEMPORAL_EN_CUES: &[&str] = &[
    "yesterday",
    "today",
    "tomorrow",
    "last week",
    "last month",
    "last year",
    "past week",
    "past month",
    "before",
    "after",
    "since",
    "until",
    "as of",
    "as-of",
    "as_of",
    "timeline",
    "chronology",
    "chronological",
    "history",
    "historical",
    "recently",
    "latest",
    "earlier",
    "previously",
    "prior to",
    "when did",
    "what changed",
    "ago",
];

const TEMPORAL_TH_CUES: &[&str] = &[
    "เมื่อวาน",
    "วันนี้",
    "สัปดาห์ที่แล้ว",
    "เดือนที่แล้ว",
    "ปีที่แล้ว",
    "ก่อนหน้า",
    "ก่อนวันที่",
    "หลังจาก",
    "หลังวันที่",
    "ตั้งแต่",
    "จนถึง",
    "ณ วันที่",
    "ไทม์ไลน์",
    "ลำดับเวลา",
    "ประวัติ",
    "ล่าสุด",
    "เมื่อไหร่",
    "ย้อนหลัง",
    "ช่วงเวลา",
];

const CAUSAL_MULTIHOP_EN_CUES: &[&str] = &[
    "why",
    "because",
    "cause",
    "caused",
    "causes",
    "root cause",
    "impact",
    "impacts",
    "impacted",
    "effect",
    "effects",
    "consequence",
    "consequences",
    "lead to",
    "led to",
    "leads to",
    "result in",
    "resulted in",
    "cascade",
    "cascading",
    "propagate",
    "propagates",
    "multi-hop",
    "multihop",
    "dependency chain",
    "tradeoff",
    "trade-off",
    "compare",
    "contrast",
    "versus",
    "affect",
    "affects",
    "affected",
];

const CAUSAL_MULTIHOP_TH_CUES: &[&str] = &[
    "ทำไม",
    "เพราะอะไร",
    "สาเหตุ",
    "ต้นเหตุ",
    "ผลกระทบ",
    "ส่งผล",
    "เชื่อมโยง",
    "ความเชื่อมโยง",
    "ลูกโซ่",
    "ทำให้เกิด",
    "เปรียบเทียบ",
    "ข้อดีข้อเสีย",
    "กระทบ",
];

const RELATIONAL_GRAPH_EN_CUES: &[&str] = &[
    "relationship",
    "relationships",
    "related to",
    "connect",
    "connects",
    "connected",
    "connection",
    "connections",
    "knowledge graph",
    "graph",
    "entity",
    "entities",
    "neighbors",
    "neighbours",
    "upstream",
    "downstream",
    "callers",
    "callees",
    "depends on",
    "dependency",
    "dependencies",
    "who owns",
    "who maintains",
    "which module",
    "which service",
    "associated with",
    "linked to",
    "belongs to",
    "references",
];

const RELATIONAL_GRAPH_TH_CUES: &[&str] = &[
    "ความสัมพันธ์",
    "เกี่ยวข้อง",
    "เชื่อมต่อ",
    "กราฟความรู้",
    "กราฟ",
    "ใครดูแล",
    "โมดูลไหน",
    "บริการไหน",
    "เชื่อมกับ",
    "ต้นน้ำ",
    "ปลายน้ำ",
    "พึ่งพา",
    "อ้างอิง",
];

const THEMATIC_SUMMARY_EN_CUES: &[&str] = &[
    "overview",
    "architecture",
    "architectural",
    "summary",
    "summarize",
    "summarise",
    "high-level",
    "high level",
    "big picture",
    "thematic",
    "themes",
    "roadmap",
    "landscape",
    "synthesis",
    "synthesize",
    "executive summary",
    "main topics",
    "key takeaways",
    "across all",
    "all documents",
    "holistic",
    "system design",
];

const THEMATIC_SUMMARY_TH_CUES: &[&str] = &[
    "สรุปภาพรวม",
    "ภาพรวม",
    "สถาปัตยกรรม",
    "สรุปทั้งหมด",
    "สรุปผล",
    "หัวข้อหลัก",
    "ประเด็นสำคัญ",
    "ภาพใหญ่",
    "โครงสร้างระบบ",
    "สังเคราะห์",
];

const CODE_FILE_EXTENSIONS: &[&str] = &[
    "rs", "toml", "sql", "json", "yaml", "yml", "md", "ts", "tsx", "go", "c", "h", "cpp", "hpp",
    "lock", "sh", "proto",
];

fn iso_date_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?-u:\b)(?:19|20)\d{2}[-/](?:0[1-9]|1[0-2])(?:[-/](?:0[1-9]|[12]\d|3[01]))?(?-u:\b)")
            .ok()
    })
    .as_ref()
}

fn error_code_regex() -> Option<&'static Regex> {
    static RE: OnceLock<Option<Regex>> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?-u:\b)(?:ERR_[A-Z0-9_]+|E\d{4}|HTTP[-_ ]?\d{3})(?-u:\b)").ok()
    })
    .as_ref()
}

#[inline]
fn is_invisible_format_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn sanitize_and_validate_query(query: &str) -> Result<String> {
    if query.contains('\0') {
        bail!("invalid query: must not contain NUL bytes");
    }
    if query.len() > MAX_ROUTER_QUERY_BYTES {
        bail!(
            "invalid query: length {} bytes exceeds maximum {} bytes",
            query.len(),
            MAX_ROUTER_QUERY_BYTES
        );
    }

    let cleaned: String = query
        .chars()
        .filter(|&ch| !is_invisible_format_char(ch) && (!ch.is_control() || ch.is_whitespace()))
        .collect();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        bail!("invalid query: query must not be empty or whitespace-only");
    }

    let normalized: String = trimmed.nfc().collect();
    Ok(normalized)
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    for (start, _) in haystack.match_indices(needle) {
        let end = start + needle.len();
        let left_ok = !haystack[..start]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let right_ok = !haystack[end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn is_snake_case_ident(ident: &str) -> bool {
    if !ident.contains('_') {
        return false;
    }
    let mut parts = 0usize;
    let mut has_alpha = false;
    for part in ident.split('_') {
        if part.is_empty() {
            continue;
        }
        parts += 1;
        if part.bytes().any(|b| b.is_ascii_alphabetic()) {
            has_alpha = true;
        }
    }
    parts >= 2 && has_alpha
}

fn is_camel_or_pascal_ident(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    if bytes.len() < 3 || ident.contains('_') || !ident.is_ascii() {
        return false;
    }
    let has_lower_to_upper = bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase());
    if has_lower_to_upper {
        return true;
    }
    let lower_count = bytes.iter().filter(|b| b.is_ascii_lowercase()).count();
    lower_count >= 2
        && bytes.windows(3).any(|w| {
            (w[0].is_ascii_uppercase() || w[0].is_ascii_digit())
                && w[1].is_ascii_uppercase()
                && w[2].is_ascii_lowercase()
        })
}

fn extract_code_symbol_cues(raw: &str) -> BTreeSet<String> {
    let mut cues = BTreeSet::new();

    if raw.contains("::") {
        cues.insert("op:::".to_string());
    }
    if raw.contains("->") {
        cues.insert("op:->".to_string());
    }
    if raw.contains("=>") {
        cues.insert("op:=>".to_string());
    }

    // Detect backtick-quoted inline code spans.
    let mut rest = raw;
    while let Some(open) = rest.find('`') {
        let after = &rest[open + 1..];
        let Some(close) = after.find('`') else {
            break;
        };
        let inner = after[..close].trim();
        if !inner.is_empty() {
            let (safe, _) = redact_secrets(inner);
            cues.insert(format!("backtick:{safe}"));
        }
        rest = &after[close + 1..];
    }

    // Detect double-quoted exact phrases.
    let mut q_rest = raw;
    while let Some(open) = q_rest.find('"') {
        let after = &q_rest[open + 1..];
        let Some(close) = after.find('"') else {
            break;
        };
        let inner = after[..close].trim();
        if inner.chars().any(char::is_alphanumeric) {
            cues.insert("quoted_exact".to_string());
        }
        q_rest = &after[close + 1..];
    }

    // Detect structured error codes.
    if let Some(re) = error_code_regex() {
        for m in re.find_iter(raw) {
            cues.insert(format!("error_code:{}", m.as_str()));
        }
    }

    // Inspect delimited tokens (also splitting on `:` for `path/file.rs::sym` and `file.rs:42`).
    for token in raw.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                '(' | ')' | '[' | ']' | '{' | '}' | ',' | ';' | ':' | '`' | '"' | '\''
            )
    }) {
        let trimmed = token.trim_matches(|c: char| matches!(c, '.' | '?' | '!' | '<' | '>'));
        if trimmed.len() < 2 {
            continue;
        }
        if let Some((stem, ext)) = trimmed.rsplit_once('.') {
            let ext_lower = ext.to_ascii_lowercase();
            if !stem.is_empty()
                && stem.bytes().all(|b| {
                    b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'/' | b'.')
                })
                && CODE_FILE_EXTENSIONS.contains(&ext_lower.as_str())
            {
                cues.insert(format!("ext:.{ext_lower}"));
            }
        }

        for ident in trimmed
            .split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
            .filter(|part| part.len() >= 3)
        {
            if is_snake_case_ident(ident) {
                let (safe, _) = redact_secrets(ident);
                cues.insert(format!("snake_case:{safe}"));
            } else if is_camel_or_pascal_ident(ident) {
                let (safe, _) = redact_secrets(ident);
                cues.insert(format!("camel_case:{safe}"));
            }
        }
    }

    cues
}

fn estimate_clause_count(raw: &str, lower: &str) -> usize {
    let mut clauses = 1usize;

    for marker in [" and ", " or ", " while ", " whereas ", " then ", " when "] {
        clauses = clauses.saturating_add(lower.matches(marker).count());
    }
    for th_marker in ["และ", "หรือ", "พร้อมกับ", "แล้ว", "ขณะที่"] {
        clauses = clauses.saturating_add(raw.matches(th_marker).count());
    }
    let punctuation_breaks = raw
        .chars()
        .filter(|&c| matches!(c, ';' | '?'))
        .count()
        .saturating_sub(1);
    clauses = clauses.saturating_add(punctuation_breaks);
    clauses.clamp(1, 16)
}

/// Extracts deterministic structural and linguistic features from an EN/TH query.
pub fn extract_query_features(query: &str) -> Result<QueryFeatures> {
    let normalized = sanitize_and_validate_query(query)?;
    let lower = normalized.to_lowercase();

    let tokens = tokenize(&normalized);
    let raw_word_count = normalized.split_whitespace().count();
    let token_count = if tokens.is_empty() {
        raw_word_count
    } else {
        tokens.len()
    };
    let char_count = normalized.chars().count();

    let mut thai_char_count = 0usize;
    let mut latin_char_count = 0usize;
    for ch in normalized.chars() {
        if is_thai_char(ch) {
            thai_char_count += 1;
        } else if ch.is_ascii_alphabetic() {
            latin_char_count += 1;
        }
    }
    let script_total = thai_char_count + latin_char_count;
    let thai_ratio = if script_total == 0 {
        0.0
    } else {
        (thai_char_count as f64 / script_total as f64).clamp(0.0, 1.0)
    };
    let script_mix = match (thai_char_count > 0, latin_char_count > 0) {
        (true, true) => ScriptMix::BilingualEnTh,
        (true, false) => ScriptMix::ThaiOnly,
        (false, true) => ScriptMix::EnglishOnly,
        (false, false) => ScriptMix::OtherOrMixed,
    };

    let mut temporal_set = BTreeSet::new();
    for &cue in TEMPORAL_EN_CUES {
        if contains_ascii_word(&lower, cue) {
            temporal_set.insert(cue.to_string());
        }
    }
    for &cue in TEMPORAL_TH_CUES {
        if normalized.contains(cue) {
            temporal_set.insert(cue.to_string());
        }
    }
    if let Some(re) = iso_date_regex() {
        for m in re.find_iter(&normalized) {
            temporal_set.insert(format!("iso_date:{}", m.as_str()));
        }
    }

    let mut causal_set = BTreeSet::new();
    for &cue in CAUSAL_MULTIHOP_EN_CUES {
        if contains_ascii_word(&lower, cue) {
            causal_set.insert(cue.to_string());
        }
    }
    for &cue in CAUSAL_MULTIHOP_TH_CUES {
        if normalized.contains(cue) {
            causal_set.insert(cue.to_string());
        }
    }

    let mut relational_set = BTreeSet::new();
    for &cue in RELATIONAL_GRAPH_EN_CUES {
        if contains_ascii_word(&lower, cue) {
            relational_set.insert(cue.to_string());
        }
    }
    for &cue in RELATIONAL_GRAPH_TH_CUES {
        if normalized.contains(cue) {
            relational_set.insert(cue.to_string());
        }
    }

    let mut thematic_set = BTreeSet::new();
    for &cue in THEMATIC_SUMMARY_EN_CUES {
        if contains_ascii_word(&lower, cue) {
            thematic_set.insert(cue.to_string());
        }
    }
    for &cue in THEMATIC_SUMMARY_TH_CUES {
        if normalized.contains(cue) {
            thematic_set.insert(cue.to_string());
        }
    }

    let code_set = extract_code_symbol_cues(&normalized);
    let clause_count = estimate_clause_count(&normalized, &lower);

    let length_component = (token_count.min(24) as f64 / 24.0) * 0.25;
    let clause_component = (clause_count.saturating_sub(1).min(4) as f64 / 4.0) * 0.20;
    let causal_component = if causal_set.is_empty() {
        0.0
    } else {
        0.25 + (causal_set.len().min(3) as f64 / 3.0) * 0.10
    };
    let graph_temporal_thematic_kinds = usize::from(!temporal_set.is_empty())
        + usize::from(!relational_set.is_empty())
        + usize::from(!thematic_set.is_empty());
    let signal_diversity_component = (graph_temporal_thematic_kinds.min(3) as f64 / 3.0) * 0.20;
    let complexity_score = (length_component
        + clause_component
        + causal_component
        + signal_diversity_component)
        .clamp(0.0, 1.0);

    Ok(QueryFeatures {
        token_count,
        raw_word_count,
        char_count,
        script_mix,
        thai_char_count,
        latin_char_count,
        thai_ratio,
        clause_count,
        complexity_score,
        temporal_cues: temporal_set.into_iter().collect(),
        causal_multihop_cues: causal_set.into_iter().collect(),
        relational_graph_cues: relational_set.into_iter().collect(),
        code_symbol_cues: code_set.into_iter().collect(),
        thematic_summary_cues: thematic_set.into_iter().collect(),
    })
}

fn score_strategies(features: &QueryFeatures) -> BTreeMap<RetrievalStrategy, f64> {
    let has_temporal = !features.temporal_cues.is_empty();
    let has_causal = !features.causal_multihop_cues.is_empty();
    let has_relational = !features.relational_graph_cues.is_empty();
    let has_code = !features.code_symbol_cues.is_empty();
    let has_thematic = !features.thematic_summary_cues.is_empty();
    let has_iso_date = features
        .temporal_cues
        .iter()
        .any(|cue| cue.starts_with("iso_date:"));
    let has_higher_order_intent = has_temporal || has_causal || has_relational || has_thematic;

    let is_short_exact_lookup = match features.script_mix {
        ScriptMix::ThaiOnly => features.char_count <= 14 && features.raw_word_count <= 2,
        _ => features.token_count <= 2 || (features.raw_word_count <= 2 && features.char_count <= 18),
    };

    // 1. Bm25Fast: exact code symbols, identifiers, error codes, or very short lookups.
    let mut bm25: f64 = 0.15;
    if has_code {
        let strength = features.code_symbol_cues.len().min(3) as f64 / 3.0;
        bm25 += 0.35 + 0.40 * strength;
    }
    if is_short_exact_lookup && !has_higher_order_intent {
        bm25 += 0.48;
    }
    if has_higher_order_intent {
        bm25 -= 0.25;
    }

    // 2. HybridBalanced: strong baseline for general semantic / informational queries.
    let mut hybrid: f64 = 0.52;
    if (3..=20).contains(&features.token_count) {
        hybrid += 0.10;
    }
    if features.script_mix == ScriptMix::BilingualEnTh {
        hybrid += 0.08;
    }
    if has_code && !has_higher_order_intent {
        hybrid -= 0.10;
    }

    // 3. HippoDualGraph: entity-relational / neighborhood / graph queries.
    let mut hippo: f64 = 0.12;
    if has_relational {
        let strength = features.relational_graph_cues.len().min(3) as f64 / 3.0;
        hippo += 0.58 + 0.14 * strength;
        if !has_causal && features.clause_count >= 2 {
            hippo += 0.06;
        }
    }

    // 4. ConductanceTemporal: bi-temporal / as-of / timeline / historical state queries.
    let mut temporal: f64 = 0.10;
    if has_temporal {
        let strength = features.temporal_cues.len().min(3) as f64 / 3.0;
        temporal += 0.64 + 0.14 * strength;
        if has_iso_date {
            temporal += 0.08;
        }
    }

    // 5. RaptorThematic: thematic, architectural, or corpus-wide summarization queries.
    let mut raptor: f64 = 0.10;
    if has_thematic {
        let strength = features.thematic_summary_cues.len().min(3) as f64 / 3.0;
        raptor += 0.64 + 0.14 * strength;
        if features.token_count >= 5 {
            raptor += 0.05;
        }
    }

    // 6. Wave2DeepMultiHop: causal, impact, multi-hop analytical, or deeply compound queries.
    let mut wave2: f64 = 0.10;
    if has_causal {
        let strength = features.causal_multihop_cues.len().min(3) as f64 / 3.0;
        wave2 += 0.66 + 0.14 * strength;
        if has_relational {
            wave2 += 0.08;
        }
        if has_temporal {
            wave2 += 0.06;
        }
        if features.clause_count >= 2 {
            wave2 += 0.06;
        }
        if features.token_count >= 6 {
            wave2 += 0.04;
        }
    } else if features.clause_count >= 3 && features.token_count >= 12 {
        wave2 += 0.58;
    }

    let mut scores = BTreeMap::new();
    scores.insert(RetrievalStrategy::Bm25Fast, bm25.clamp(0.0, 1.0));
    scores.insert(RetrievalStrategy::HybridBalanced, hybrid.clamp(0.0, 1.0));
    scores.insert(RetrievalStrategy::HippoDualGraph, hippo.clamp(0.0, 1.0));
    scores.insert(
        RetrievalStrategy::ConductanceTemporal,
        temporal.clamp(0.0, 1.0),
    );
    scores.insert(RetrievalStrategy::RaptorThematic, raptor.clamp(0.0, 1.0));
    scores.insert(RetrievalStrategy::Wave2DeepMultiHop, wave2.clamp(0.0, 1.0));
    scores
}

fn select_ideal_strategy(scores: &BTreeMap<RetrievalStrategy, f64>) -> (RetrievalStrategy, f64) {
    let mut ranked: Vec<(RetrievalStrategy, f64)> = scores
        .iter()
        .map(|(&strategy, &score)| (strategy, score))
        .collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let (best_strategy, best_score) = ranked
        .first()
        .copied()
        .unwrap_or((RetrievalStrategy::HybridBalanced, 0.5));
    let second_score = ranked.get(1).map_or(0.0, |entry| entry.1);
    let margin = (best_score - second_score).max(0.0);

    // Calibrate confidence into [0.50, 0.99] based on absolute strength and margin over runner-up.
    let confidence = (0.50 + 0.30 * best_score + 0.45 * margin).clamp(0.50, 0.99);
    (best_strategy, confidence)
}

fn apply_latency_budget(
    ideal: RetrievalStrategy,
    latency_budget_ms: Option<u32>,
) -> (RetrievalStrategy, Vec<RetrievalStrategy>, bool) {
    let full_chain = ideal.fallback_chain();
    let Some(budget) = latency_budget_ms else {
        return (ideal, full_chain, false);
    };

    if let Some(pos) = full_chain
        .iter()
        .position(|strategy| strategy.estimated_latency_ms() <= budget)
    {
        let selected = full_chain[pos];
        let remaining = full_chain[pos..].to_vec();
        let downgraded = selected != ideal;
        return (selected, remaining, downgraded);
    }

    // Budget is tighter than even the fastest floor strategy: select Bm25Fast safely.
    let downgraded = ideal != RetrievalStrategy::Bm25Fast;
    (
        RetrievalStrategy::Bm25Fast,
        vec![RetrievalStrategy::Bm25Fast],
        downgraded,
    )
}

fn summarize_detected_signals(features: &QueryFeatures) -> (String, String) {
    let mut en_parts = Vec::new();
    let mut th_parts = Vec::new();

    if !features.causal_multihop_cues.is_empty() {
        en_parts.push(format!(
            "{} causal/multi-hop cue(s)",
            features.causal_multihop_cues.len()
        ));
        th_parts.push(format!(
            "ตัวบ่งชี้เชิงสาเหตุ/หลายขั้นตอน {} รายการ",
            features.causal_multihop_cues.len()
        ));
    }
    if !features.temporal_cues.is_empty() {
        en_parts.push(format!("{} temporal cue(s)", features.temporal_cues.len()));
        th_parts.push(format!(
            "ตัวบ่งชี้เชิงเวลา {} รายการ",
            features.temporal_cues.len()
        ));
    }
    if !features.relational_graph_cues.is_empty() {
        en_parts.push(format!(
            "{} graph-relational cue(s)",
            features.relational_graph_cues.len()
        ));
        th_parts.push(format!(
            "ตัวบ่งชี้ความสัมพันธ์บนกราฟ {} รายการ",
            features.relational_graph_cues.len()
        ));
    }
    if !features.thematic_summary_cues.is_empty() {
        en_parts.push(format!(
            "{} thematic/overview cue(s)",
            features.thematic_summary_cues.len()
        ));
        th_parts.push(format!(
            "ตัวบ่งชี้ภาพรวม/สรุปผล {} รายการ",
            features.thematic_summary_cues.len()
        ));
    }
    if !features.code_symbol_cues.is_empty() {
        en_parts.push(format!(
            "{} code/symbol cue(s)",
            features.code_symbol_cues.len()
        ));
        th_parts.push(format!(
            "สัญลักษณ์โค้ด/ชื่อเฉพาะ {} รายการ",
            features.code_symbol_cues.len()
        ));
    }

    let en = if en_parts.is_empty() {
        "general semantic phrasing".to_string()
    } else {
        en_parts.join(", ")
    };
    let th = if th_parts.is_empty() {
        "คำถามเชิงความหมายทั่วไป".to_string()
    } else {
        th_parts.join(", ")
    };
    (en, th)
}

fn build_bilingual_rationale(
    ideal: RetrievalStrategy,
    selected: RetrievalStrategy,
    downgraded: bool,
    latency_budget_ms: Option<u32>,
    confidence: f64,
    features: &QueryFeatures,
) -> (String, String) {
    let (signals_en, signals_th) = summarize_detected_signals(features);

    let mut rationale_en = format!(
        "Detected {} query ({} tokens, complexity {:.2}) with {}; ideal strategy is {} (~{}ms, confidence {:.2}).",
        features.script_mix.label_en(),
        features.token_count,
        features.complexity_score,
        signals_en,
        ideal.display_en(),
        ideal.estimated_latency_ms(),
        confidence
    );
    let mut rationale_th = format!(
        "ตรวจพบคำถาม{} ({} โทเค็น, ความซับซ้อน {:.2}) โดยมี{}; กลยุทธ์ที่เหมาะสมที่สุดคือ{} (~{} มิลลิวินาที, ความเชื่อมั่น {:.2})",
        features.script_mix.label_th(),
        features.token_count,
        features.complexity_score,
        signals_th,
        ideal.display_th(),
        ideal.estimated_latency_ms(),
        confidence
    );

    if let Some(budget) = latency_budget_ms {
        if downgraded {
            rationale_en.push_str(&format!(
                " Downgraded to {} (~{}ms) to satisfy {}ms latency budget.",
                selected.display_en(),
                selected.estimated_latency_ms(),
                budget
            ));
            rationale_th.push_str(&format!(
                " ลดระดับกลยุทธ์เป็น{} (~{} มิลลิวินาที) เพื่อให้อยู่ภายในงบเวลา {} มิลลิวินาที",
                selected.display_th(),
                selected.estimated_latency_ms(),
                budget
            ));
        } else {
            rationale_en.push_str(&format!(
                " Fits within {}ms latency budget without downgrade.",
                budget
            ));
            rationale_th.push_str(&format!(
                " ทำงานได้ภายในงบเวลา {} มิลลิวินาทีโดยไม่ต้องลดระดับ",
                budget
            ));
        }
    }

    let (safe_en, _) = redact_secrets(&rationale_en);
    let (safe_th, _) = redact_secrets(&rationale_th);
    (safe_en, safe_th)
}

/// Deterministically analyzes `query` and routes it to the optimal retrieval strategy
/// while honoring an optional `latency_budget_ms`.
pub fn route_query(query: &str, latency_budget_ms: Option<u32>) -> Result<RoutingDecision> {
    let features = extract_query_features(query)?;
    let scores_by_enum = score_strategies(&features);
    let (ideal_strategy, confidence) = select_ideal_strategy(&scores_by_enum);
    let (selected_strategy, fallback_chain, downgraded) =
        apply_latency_budget(ideal_strategy, latency_budget_ms);

    let (rationale_en, rationale_th) = build_bilingual_rationale(
        ideal_strategy,
        selected_strategy,
        downgraded,
        latency_budget_ms,
        confidence,
        &features,
    );

    let strategy_scores: BTreeMap<String, f64> = scores_by_enum
        .into_iter()
        .map(|(strategy, score)| (strategy.as_str().to_string(), score))
        .collect();

    Ok(RoutingDecision {
        selected_strategy,
        ideal_strategy,
        downgraded,
        latency_budget_ms,
        estimated_latency_ms: selected_strategy.estimated_latency_ms(),
        confidence,
        fallback_chain,
        strategy_scores,
        features,
        rationale_en,
        rationale_th,
        resolved_scopes: None,
    })
}

/// Scope-enforced variant of [`route_query`] that validates `req.namespace` against
/// `allowed_scopes` fail-closed via [`crate::brain::tokens::narrow_scopes`].
pub fn route_query_scoped(
    req: &RoutingRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<RoutingDecision> {
    let resolved_scopes = narrow_scopes(req.namespace.as_deref(), allowed_scopes)?;
    let mut decision = route_query(&req.query, req.latency_budget_ms)?;
    decision.resolved_scopes = resolved_scopes;
    Ok(decision)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_empty_whitespace_and_nul_queries() {
        assert!(route_query("", None).is_err());
        assert!(route_query("   \t\n  ", None).is_err());
        assert!(route_query("\u{200B}\u{FEFF}", None).is_err());
        assert!(route_query("valid\0injected", None).is_err());
    }

    #[test]
    fn routes_code_symbol_to_bm25_fast() {
        let decision = route_query("crate::rag::retriever::retrieve_hybrid -> RagQueryResponse", None)
            .expect("route code query");
        assert_eq!(decision.selected_strategy, RetrievalStrategy::Bm25Fast);
        assert!(!decision.features.code_symbol_cues.is_empty());
        assert!(!decision.downgraded);
    }

    #[test]
    fn routes_thai_temporal_query_to_conductance_temporal() {
        let decision = route_query("เมื่อวานก่อนหน้าวันที่ 2026-03-15 ระบบมีการเปลี่ยนแปลงอะไรบ้าง", None)
            .expect("route thai temporal query");
        assert_eq!(
            decision.selected_strategy,
            RetrievalStrategy::ConductanceTemporal
        );
        assert_eq!(decision.features.script_mix, ScriptMix::ThaiOnly);
        assert!(!decision.features.temporal_cues.is_empty());
        assert!(decision.rationale_th.contains("Conductance Temporal"));
    }

    #[test]
    fn downgrades_wave2_under_tight_latency_budget() {
        let query = "Why did the schema migration impact latency and cause cascading timeouts?";
        let full = route_query(query, None).expect("unconstrained");
        assert_eq!(full.selected_strategy, RetrievalStrategy::Wave2DeepMultiHop);
        assert!(!full.downgraded);

        let mid = route_query(query, Some(30)).expect("mid budget");
        assert_eq!(mid.ideal_strategy, RetrievalStrategy::Wave2DeepMultiHop);
        assert_eq!(mid.selected_strategy, RetrievalStrategy::HybridBalanced);
        assert!(mid.downgraded);
        assert_eq!(
            mid.fallback_chain,
            vec![RetrievalStrategy::HybridBalanced, RetrievalStrategy::Bm25Fast]
        );

        let tight = route_query(query, Some(8)).expect("tight budget");
        assert_eq!(tight.selected_strategy, RetrievalStrategy::Bm25Fast);
        assert!(tight.downgraded);
        assert_eq!(tight.fallback_chain, vec![RetrievalStrategy::Bm25Fast]);
    }

    #[test]
    fn route_query_scoped_enforces_fail_closed_scopes() {
        let req = RoutingRequest {
            query: "Give me an architecture overview".to_string(),
            latency_budget_ms: Some(100),
            namespace: Some("secret_ns".to_string()),
        };
        let allowed = vec!["public_ns".to_string()];
        assert!(route_query_scoped(&req, Some(&allowed)).is_err());

        let allowed_ok = vec!["secret_ns".to_string()];
        let decision = route_query_scoped(&req, Some(&allowed_ok)).expect("allowed scope");
        assert_eq!(decision.selected_strategy, RetrievalStrategy::RaptorThematic);
        assert_eq!(decision.resolved_scopes, Some(vec!["secret_ns".to_string()]));
    }
}
