//! Phase 69: Graph Hygiene, Entity Canonicalization & Alias Merging.
//!
//! Deterministic, pure-Rust entity deduplication and graph hygiene engine over
//! entity and edge collections (`RawEntity`, `RawEdge`, `CanonicalGraphResult`).
//!
//! Key guarantees:
//! - Merges case/whitespace/punctuation variants (`"PostgreSQL"` / `"postgres_ql"` / `"postgresql"`),
//!   known acronym/alias maps, EN↔TH technical equivalents (`"ฐานข้อมูล"` ↔ `"database"`,
//!   `"ความจำ"` ↔ `"memory"`, `"เซิร์ฟเวอร์"` ↔ `"server"`), and high
//!   character-trigram + normalized-Levenshtein similarity pairs.
//! - Strictly protects distinct numeric identifiers (`v1` vs `v2`, `port 7860` vs `port 8080`,
//!   `node-01` vs `node-02`) from false merges.
//! - Conserves total edge weight when merging parallel edges, eliminates accidental self-loops
//!   with explicit accounting, and maintains bidirectional `alias_to_canonical` &
//!   `canonical_to_aliases` maps.
//! - Enforces fail-closed scope isolation (`scope_allows` + `narrow_scopes`) so entities from
//!   different scopes NEVER merge across isolation boundaries.
//! - Redacts secrets via `crate::redact::redact_secrets` before canonicalization and output.

use crate::brain::tokens::narrow_scopes;
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use unicode_normalization::UnicodeNormalization;

const DEFAULT_SCOPE: &str = "default";
const DEFAULT_FUZZY_THRESHOLD: f64 = 0.82;
const DEFAULT_MIN_FUZZY_CHARS: usize = 4;
const MAX_EDGE_EVIDENCE: usize = 16;
const MAX_SAFE_WEIGHT: f64 = 1.0e12;

fn default_scope() -> String {
    DEFAULT_SCOPE.to_string()
}

fn default_mention_count() -> usize {
    1
}

/// Curated acronym/alias -> canonical concept pairs (all compact lowercase ASCII).
const BUILTIN_ACRONYM_ALIASES: &[(&str, &str)] = &[
    ("pg", "postgresql"),
    ("psql", "postgresql"),
    ("postgres", "postgresql"),
    ("postgresql", "postgresql"),
    ("k8s", "kubernetes"),
    ("kube", "kubernetes"),
    ("kubernetes", "kubernetes"),
    ("js", "javascript"),
    ("javascript", "javascript"),
    ("ts", "typescript"),
    ("typescript", "typescript"),
    ("py", "python"),
    ("python", "python"),
    ("db", "database"),
    ("rdbms", "database"),
    ("database", "database"),
    ("llm", "llm"),
    ("largelanguagemodel", "llm"),
    ("rag", "rag"),
    ("retrievalaugmentedgeneration", "rag"),
    ("graphrag", "graphrag"),
    ("ml", "machinelearning"),
    ("machinelearning", "machinelearning"),
    ("ai", "artificialintelligence"),
    ("artificialintelligence", "artificialintelligence"),
    ("api", "api"),
    ("applicationprogramminginterface", "api"),
    ("mcp", "mcp"),
    ("modelcontextprotocol", "mcp"),
    ("ppr", "personalizedpagerank"),
    ("personalizedpagerank", "personalizedpagerank"),
    ("kv", "keyvalue"),
    ("keyvalue", "keyvalue"),
    ("vm", "virtualmachine"),
    ("virtualmachine", "virtualmachine"),
    ("cicd", "cicd"),
    ("continuousintegrationcontinuousdelivery", "cicd"),
    ("ui", "userinterface"),
    ("userinterface", "userinterface"),
    ("ux", "userexperience"),
    ("userexperience", "userexperience"),
    ("auth", "authentication"),
    ("authn", "authentication"),
    ("authentication", "authentication"),
    ("authz", "authorization"),
    ("authorization", "authorization"),
    ("cfg", "configuration"),
    ("conf", "configuration"),
    ("config", "configuration"),
    ("configuration", "configuration"),
    ("svc", "service"),
    ("service", "service"),
    ("srv", "server"),
    ("server", "server"),
    ("mem", "memory"),
    ("memory", "memory"),
    ("repo", "repository"),
    ("repository", "repository"),
    ("env", "environment"),
    ("environment", "environment"),
    ("docs", "documentation"),
    ("documentation", "documentation"),
    ("gpu", "gpu"),
    ("graphicsprocessingunit", "gpu"),
    ("cpu", "cpu"),
    ("centralprocessingunit", "cpu"),
    ("vram", "vram"),
    ("videoram", "vram"),
    ("pf", "panyaforge"),
    ("panyaforge", "panyaforge"),
];

/// Curated EN↔TH technical equivalents aligned with `crate::rag::crosslingual`.
/// Each entry maps `(thai_surface, canonical_english_concept)`.
const BUILTIN_EN_TH_EQUIVALENTS: &[(&str, &str)] = &[
    ("ฐานข้อมูล", "database"),
    ("ดาต้าเบส", "database"),
    ("ระบบฐานข้อมูล", "database"),
    ("ความจำ", "memory"),
    ("หน่วยความจำ", "memory"),
    ("สมองที่สอง", "memory"),
    ("ความทรงจำ", "memory"),
    ("เซิร์ฟเวอร์", "server"),
    ("เครื่องแม่ข่าย", "server"),
    ("แบ็กเอนด์", "server"),
    ("แคช", "cache"),
    ("หน่วยความจำแคช", "cache"),
    ("การแคช", "cache"),
    ("พื้นที่จัดเก็บ", "storage"),
    ("ที่เก็บข้อมูล", "storage"),
    ("ดิสก์", "storage"),
    ("สำรองข้อมูล", "backup"),
    ("แบ็กอัป", "backup"),
    ("กู้คืนข้อมูล", "backup"),
    ("สแนปช็อต", "snapshot"),
    ("สคีมา", "schema"),
    ("โครงสร้างตาราง", "schema"),
    ("ดัชนี", "index"),
    ("อินเด็กซ์", "index"),
    ("ธุรกรรม", "transaction"),
    ("ทรานแซกชัน", "transaction"),
    ("ยืนยันตัวตน", "authentication"),
    ("การยืนยันตัวตน", "authentication"),
    ("ล็อกอิน", "authentication"),
    ("โทเคน", "token"),
    ("โทเค็น", "token"),
    ("ความปลอดภัย", "security"),
    ("ซีเคียวริตี้", "security"),
    ("รหัสผ่าน", "password"),
    ("พาสเวิร์ด", "password"),
    ("เข้ารหัส", "encryption"),
    ("การเข้ารหัส", "encryption"),
    ("ขอบเขต", "scope"),
    ("เนมสเปซ", "scope"),
    ("ความหน่วง", "latency"),
    ("ดีเลย์", "latency"),
    ("ประสิทธิภาพ", "performance"),
    ("คอขวด", "bottleneck"),
    ("บั๊ก", "bug"),
    ("ข้อผิดพลาด", "bug"),
    ("พอร์ต", "port"),
    ("หมายเลขพอร์ต", "port"),
    ("ตั้งค่า", "configuration"),
    ("คอนฟิก", "configuration"),
    ("การตั้งค่า", "configuration"),
    ("ทดสอบ", "test"),
    ("ชุดทดสอบ", "test"),
    ("คิว", "queue"),
    ("คิวงาน", "queue"),
    ("เวิร์กเกอร์", "worker"),
    ("พร็อกซี", "proxy"),
    ("เกตเวย์", "proxy"),
    ("เอ็นด์พอยต์", "endpoint"),
    ("เส้นทาง", "endpoint"),
    ("เครือข่าย", "network"),
    ("เน็ตเวิร์ก", "network"),
    ("คอนเทนเนอร์", "container"),
    ("ด็อกเกอร์", "docker"),
    ("คูเบอร์เนติส", "kubernetes"),
    ("คลัสเตอร์", "cluster"),
    ("กราฟ", "graph"),
    ("กราฟความรู้", "knowledgegraph"),
    ("โมเดล", "model"),
    ("โมเดลภาษา", "llm"),
    ("เอ็มเบดดิง", "embedding"),
    ("เวกเตอร์", "vector"),
    ("บริบท", "context"),
    ("ปัญญาฟอร์จ", "panyaforge"),
    ("โรงงานปัญญา", "panyaforge"),
];

/// Raw input entity prior to canonicalization and hygiene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawEntity {
    pub id: String,
    pub name: String,
    #[serde(default)]
    pub entity_type: String,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default = "default_scope")]
    pub scope: String,
    #[serde(default = "default_mention_count")]
    pub mention_count: usize,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Raw directed weighted edge prior to canonicalization and parallel-edge merging.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RawEdge {
    pub source_id: String,
    pub target_id: String,
    pub relation: String,
    pub weight: f64,
    #[serde(default)]
    pub evidence: Vec<String>,
    #[serde(default)]
    pub scope: Option<String>,
}

/// Canonical deduplicated entity emitted by the hygiene engine.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalEntity {
    pub id: String,
    pub canonical_name: String,
    pub canonical_key: String,
    pub entity_type: String,
    pub scope: String,
    pub aliases: Vec<String>,
    pub merged_source_ids: Vec<String>,
    pub description: String,
    pub mention_count: usize,
    pub metadata: BTreeMap<String, String>,
}

/// Canonical deduplicated edge with conserved/aggregated weight.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalEdge {
    pub id: String,
    pub source_id: String,
    pub target_id: String,
    pub relation: String,
    pub weight: f64,
    pub merged_edge_count: usize,
    pub evidence: Vec<String>,
    pub scope: String,
}

/// Deterministic aggregation policy when parallel edges collapse into one canonical edge.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeWeightAggregation {
    /// Strictly conserve total weight (`sum`).
    #[default]
    Sum,
    /// Take the maximum weight among collapsed parallel edges.
    Max,
    /// Take the arithmetic mean of collapsed parallel edges.
    Mean,
}

/// Audit reason explaining why two or more raw entities were merged.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MergeReason {
    ExactNormalized,
    AcronymOrAlias,
    CrossLingualEnTh,
    FuzzySimilarity,
}

/// Deterministic audit record of a multi-entity merge cluster.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MergeRecord {
    pub canonical_id: String,
    pub canonical_name: String,
    pub merged_entity_ids: Vec<String>,
    pub merged_names: Vec<String>,
    pub scope: String,
    pub reason: MergeReason,
    pub similarity_score: f64,
}

/// Configuration knobs for `canonicalize_graph`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalizerConfig {
    /// Minimum combined trigram + normalized-Levenshtein score `[0.0, 1.0]` for fuzzy merges.
    pub fuzzy_similarity_threshold: f64,
    /// Relative weight of character-trigram Jaccard similarity.
    pub trigram_weight: f64,
    /// Relative weight of normalized Levenshtein similarity.
    pub levenshtein_weight: f64,
    /// Minimum compact character length required before fuzzy matching is considered.
    pub min_fuzzy_chars: usize,
    /// Weight aggregation rule for collapsed parallel edges (default: `Sum`).
    pub edge_weight_aggregation: EdgeWeightAggregation,
    /// Eliminate self-loops (`source_id == target_id`) after entity remapping (default: `true`).
    pub drop_self_loops: bool,
    /// If `true`, entities with non-empty conflicting `entity_type` values will not merge.
    pub require_matching_entity_type: bool,
    /// Additional acronym/alias -> canonical concept pairs.
    #[serde(default)]
    pub custom_aliases: BTreeMap<String, String>,
    /// Additional `(thai_or_alt_term, english_canonical_term)` pairs.
    #[serde(default)]
    pub custom_en_th_pairs: Vec<(String, String)>,
}

impl Default for CanonicalizerConfig {
    fn default() -> Self {
        Self {
            fuzzy_similarity_threshold: DEFAULT_FUZZY_THRESHOLD,
            trigram_weight: 0.5,
            levenshtein_weight: 0.5,
            min_fuzzy_chars: DEFAULT_MIN_FUZZY_CHARS,
            edge_weight_aggregation: EdgeWeightAggregation::Sum,
            drop_self_loops: true,
            require_matching_entity_type: false,
            custom_aliases: BTreeMap::new(),
            custom_en_th_pairs: Vec::new(),
        }
    }
}

/// Quantitative hygiene and weight-conservation report.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct HygieneStats {
    pub input_entities: usize,
    pub output_entities: usize,
    pub entities_merged: usize,
    pub entities_filtered_by_scope: usize,
    pub input_edges: usize,
    pub output_edges: usize,
    pub parallel_edges_merged: usize,
    pub self_loops_eliminated: usize,
    pub cross_scope_edges_dropped: usize,
    pub dangling_edges_dropped: usize,
    pub input_total_edge_weight: f64,
    pub output_total_edge_weight: f64,
    pub dropped_edge_weight: f64,
    pub secrets_redacted_count: usize,
}

/// Complete output of Phase 69 graph canonicalization and hygiene.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct CanonicalGraphResult {
    pub entities: Vec<CanonicalEntity>,
    pub edges: Vec<CanonicalEdge>,
    /// Maps each surviving input `RawEntity.id` to its `CanonicalEntity.id`.
    pub id_to_canonical: BTreeMap<String, String>,
    /// Bidirectional map: scoped normalized alias key (`"<scope>::<alias>"`) -> `CanonicalEntity.id`.
    pub alias_to_canonical: BTreeMap<String, String>,
    /// Bidirectional inverse map: `CanonicalEntity.id` -> sorted scoped alias keys.
    pub canonical_to_aliases: BTreeMap<String, Vec<String>>,
    pub merge_records: Vec<MergeRecord>,
    pub stats: HygieneStats,
    pub summary_en: String,
    pub summary_th: String,
}

impl CanonicalGraphResult {
    /// Resolve an alias string within a specific `scope` to its canonical entity ID.
    pub fn resolve_alias(&self, scope: &str, alias: &str) -> Option<&str> {
        let key = scoped_alias_key(scope, alias);
        self.alias_to_canonical.get(&key).map(String::as_str)
    }

    /// Return the scoped alias keys associated with `canonical_id`.
    pub fn aliases_for(&self, canonical_id: &str) -> &[String] {
        self.canonical_to_aliases
            .get(canonical_id)
            .map(Vec::as_slice)
            .unwrap_or(&[])
    }
}

fn is_disallowed_scope_char(ch: char) -> bool {
    ch == '\0'
        || ch.is_control()
        || matches!(
            ch,
            '\u{200B}'..='\u{200F}'
                | '\u{202A}'..='\u{202E}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

fn normalize_scope(raw: &str) -> String {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        trimmed.to_ascii_lowercase()
    }
}

/// Fail-closed scope check.
///
/// - When `allowed_scopes` is `None`: unrestricted (rejects only malformed control/BiDi scopes).
/// - When `allowed_scopes` is `Some(scopes)`:
///   - Empty `scopes` -> `false` (fail-closed).
///   - Empty or malformed `scope` -> `false` (fail-closed).
///   - Matches exact scope (case-insensitive) or hierarchical prefix (`scope:` / `scope/`).
pub fn scope_allows(allowed_scopes: Option<&[String]>, scope: &str) -> bool {
    if scope.chars().any(is_disallowed_scope_char) {
        return false;
    }
    let Some(allowed) = allowed_scopes else {
        return true;
    };
    if allowed.is_empty() {
        return false;
    }
    let trimmed = scope.trim();
    if trimmed.is_empty() {
        return false;
    }
    let scope_lower = trimmed.to_ascii_lowercase();
    allowed.iter().any(|raw_allowed| {
        if raw_allowed.chars().any(is_disallowed_scope_char) {
            return false;
        }
        let cand = raw_allowed.trim();
        if cand.is_empty() {
            return false;
        }
        if cand == "*" {
            return true;
        }
        let cand_lower = cand.to_ascii_lowercase();
        scope_lower
            .strip_prefix(&cand_lower)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with(':') || rest.starts_with('/'))
    })
}

fn strip_zero_width_and_nfc(text: &str) -> String {
    text.nfc()
        .filter(|ch| !matches!(ch, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}'))
        .collect()
}

fn thai_digit_to_ascii(ch: char) -> char {
    match ch {
        '๐' => '0',
        '๑' => '1',
        '๒' => '2',
        '๓' => '3',
        '๔' => '4',
        '๕' => '5',
        '๖' => '6',
        '๗' => '7',
        '๘' => '8',
        '๙' => '9',
        other => other,
    }
}

/// Normalize an entity surface name into a compact, case-folded, punctuation-stripped form.
///
/// Examples:
/// - `"PostgreSQL"` -> `"postgresql"`
/// - `"postgres_ql"` -> `"postgresql"`
/// - `"Postgre SQL"` -> `"postgresql"`
/// - `"ฐานข้อมูล"` -> `"ฐานข้อมูล"`
pub fn normalize_entity_surface(name: &str) -> String {
    let cleaned = strip_zero_width_and_nfc(name);
    let mut out = String::with_capacity(cleaned.len());
    for ch in cleaned.chars() {
        let normalized = thai_digit_to_ascii(ch);
        if normalized.is_alphanumeric() || is_thai_combining_mark(normalized) {
            for low in normalized.to_lowercase() {
                out.push(low);
            }
        }
    }
    out
}

fn is_thai_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

/// Produce a deterministic scoped alias key `"<scope>::<normalized_alias>"`.
pub fn scoped_alias_key(scope: &str, alias: &str) -> String {
    let norm_scope = normalize_scope(scope);
    let norm_alias = normalize_entity_surface(alias);
    if norm_alias.is_empty() {
        format!("{norm_scope}::{}", strip_zero_width_and_nfc(alias).trim().to_lowercase())
    } else {
        format!("{norm_scope}::{norm_alias}")
    }
}

/// Extract ordered sequence of numeric tokens (ASCII & Thai digits normalized to ASCII)
/// from `text`. Used to guard against merging distinct numeric IDs (`v1` vs `v2`,
/// `port 7860` vs `port 8080`, `node-01` vs `node-02`).
pub fn extract_numeric_signature(text: &str) -> Vec<String> {
    let cleaned = strip_zero_width_and_nfc(text);
    let mut numbers = Vec::new();
    let mut current = String::new();
    for ch in cleaned.chars() {
        let mapped = thai_digit_to_ascii(ch);
        if mapped.is_ascii_digit() {
            current.push(mapped);
        } else if !current.is_empty() {
            numbers.push(std::mem::take(&mut current));
        }
    }
    if !current.is_empty() {
        numbers.push(current);
    }
    numbers
}

/// Returns `true` when `a` and `b` contain incompatible numeric identifiers
/// (e.g., `v1` vs `v2`, `port 7860` vs `port 8080`, `Redis 7` vs `Redis`).
pub fn has_conflicting_numeric_tokens(a: &str, b: &str) -> bool {
    extract_numeric_signature(a) != extract_numeric_signature(b)
}

/// Character-trigram Jaccard similarity in `[0.0, 1.0]` over normalized surface forms.
pub fn trigram_similarity(a: &str, b: &str) -> f64 {
    let na = normalize_entity_surface(a);
    let nb = normalize_entity_surface(b);
    if na.is_empty() && nb.is_empty() {
        return 1.0;
    }
    if na.is_empty() || nb.is_empty() {
        return 0.0;
    }
    if na == nb {
        return 1.0;
    }
    let tri_a = char_trigrams(&na);
    let tri_b = char_trigrams(&nb);
    if tri_a.is_empty() || tri_b.is_empty() {
        return 0.0;
    }
    let intersection = tri_a.intersection(&tri_b).count();
    let union = tri_a.union(&tri_b).count();
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn char_trigrams(s: &str) -> BTreeSet<[char; 3]> {
    let mut chars = Vec::with_capacity(s.chars().count() + 2);
    chars.push('^');
    chars.extend(s.chars());
    chars.push('$');
    let mut set = BTreeSet::new();
    for win in chars.windows(3) {
        set.insert([win[0], win[1], win[2]]);
    }
    set
}

/// Normalized Levenshtein similarity `1.0 - edit_distance / max_len` in `[0.0, 1.0]`.
pub fn normalized_levenshtein(a: &str, b: &str) -> f64 {
    let na = normalize_entity_surface(a);
    let nb = normalize_entity_surface(b);
    let ca: Vec<char> = na.chars().collect();
    let cb: Vec<char> = nb.chars().collect();
    let max_len = ca.len().max(cb.len());
    if max_len == 0 {
        return 1.0;
    }
    if ca == cb {
        return 1.0;
    }
    let dist = levenshtein_distance(&ca, &cb);
    (1.0 - (dist as f64 / max_len as f64)).clamp(0.0, 1.0)
}

fn levenshtein_distance(a: &[char], b: &[char]) -> usize {
    if a.is_empty() {
        return b.len();
    }
    if b.is_empty() {
        return a.len();
    }
    let (shorter, longer) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let m = shorter.len();
    let mut prev: Vec<usize> = (0..=m).collect();
    let mut curr: Vec<usize> = vec![0; m + 1];

    for (i, &lc) in longer.iter().enumerate() {
        curr[0] = i + 1;
        for (j, &sc) in shorter.iter().enumerate() {
            let cost = usize::from(lc != sc);
            curr[j + 1] = (prev[j + 1] + 1)
                .min(curr[j] + 1)
                .min(prev[j] + cost);
        }
        std::mem::swap(&mut prev, &mut curr);
    }
    prev[m]
}

/// Weighted combination of character-trigram Jaccard and normalized Levenshtein similarity.
pub fn combined_similarity(
    a: &str,
    b: &str,
    trigram_weight: f64,
    levenshtein_weight: f64,
) -> f64 {
    let tw = if trigram_weight.is_finite() && trigram_weight >= 0.0 {
        trigram_weight
    } else {
        0.5
    };
    let lw = if levenshtein_weight.is_finite() && levenshtein_weight >= 0.0 {
        levenshtein_weight
    } else {
        0.5
    };
    let denom = tw + lw;
    if denom <= 0.0 {
        return 0.0;
    }
    let tri = trigram_similarity(a, b);
    let lev = normalized_levenshtein(a, b);
    ((tw * tri) + (lw * lev)) / denom
}

/// Resolve a built-in EN↔TH surface term into its canonical English concept key.
pub fn resolve_en_th_concept(name: &str) -> Option<&'static str> {
    let surf = normalize_entity_surface(name);
    if surf.is_empty() {
        return None;
    }
    for &(th, en) in BUILTIN_EN_TH_EQUIVALENTS {
        if normalize_entity_surface(th) == surf || en == surf {
            return Some(en);
        }
    }
    None
}

struct AliasDictionary {
    acronym_to_canonical: BTreeMap<String, String>,
    en_th_to_canonical: BTreeMap<String, String>,
}

impl AliasDictionary {
    fn from_config(config: &CanonicalizerConfig) -> Self {
        let mut acronym_to_canonical = BTreeMap::new();
        for &(alias, canon) in BUILTIN_ACRONYM_ALIASES {
            acronym_to_canonical.insert(
                normalize_entity_surface(alias),
                normalize_entity_surface(canon),
            );
        }
        for (alias, canon) in &config.custom_aliases {
            let a = normalize_entity_surface(alias);
            let c = normalize_entity_surface(canon);
            if !a.is_empty() && !c.is_empty() {
                acronym_to_canonical.insert(a, c);
            }
        }

        let mut en_th_to_canonical = BTreeMap::new();
        for &(th, en) in BUILTIN_EN_TH_EQUIVALENTS {
            let th_norm = normalize_entity_surface(th);
            let en_norm = normalize_entity_surface(en);
            let en_resolved = acronym_to_canonical
                .get(&en_norm)
                .cloned()
                .unwrap_or(en_norm);
            if !th_norm.is_empty() && !en_resolved.is_empty() {
                en_th_to_canonical.insert(th_norm, en_resolved.clone());
                en_th_to_canonical.insert(en_resolved.clone(), en_resolved);
            }
        }
        for (term_a, term_b) in &config.custom_en_th_pairs {
            let na = normalize_entity_surface(term_a);
            let nb = normalize_entity_surface(term_b);
            if !na.is_empty() && !nb.is_empty() {
                let canon = acronym_to_canonical.get(&nb).cloned().unwrap_or(nb);
                en_th_to_canonical.insert(na, canon.clone());
                en_th_to_canonical.insert(canon.clone(), canon);
            }
        }

        Self {
            acronym_to_canonical,
            en_th_to_canonical,
        }
    }

    /// Resolve a surface form to `(canonical_concept_key, reason_if_mapped)`.
    fn resolve_concept(&self, name: &str) -> (String, Option<MergeReason>) {
        let surf = normalize_entity_surface(name);
        if surf.is_empty() {
            return (String::new(), None);
        }
        if let Some(mapped) = self.en_th_to_canonical.get(&surf) {
            let reason = if mapped != &surf {
                Some(MergeReason::CrossLingualEnTh)
            } else {
                None
            };
            return (mapped.clone(), reason);
        }
        if let Some(mapped) = self.acronym_to_canonical.get(&surf) {
            let reason = if mapped != &surf {
                Some(MergeReason::AcronymOrAlias)
            } else {
                None
            };
            return (mapped.clone(), reason);
        }
        (surf, None)
    }
}

#[derive(Debug, Clone)]
struct SanitizedEntity {
    id: String,
    name: String,
    entity_type: String,
    aliases: Vec<String>,
    description: String,
    mention_count: usize,
    metadata: BTreeMap<String, String>,
    surface_key: String,
    concept_key: String,
    concept_reason: Option<MergeReason>,
    numeric_sig: Vec<String>,
}

struct UnionFind {
    parent: Vec<usize>,
}

impl UnionFind {
    fn new(n: usize) -> Self {
        Self {
            parent: (0..n).collect(),
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            let p = self.parent[x];
            self.parent[x] = self.parent[p];
            x = p;
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) -> bool {
        let ra = self.find(a);
        let rb = self.find(b);
        if ra == rb {
            return false;
        }
        if ra < rb {
            self.parent[rb] = ra;
        } else {
            self.parent[ra] = rb;
        }
        true
    }
}

fn types_compatible(a: &str, b: &str, require_matching: bool) -> bool {
    if !require_matching {
        return true;
    }
    let ta = a.trim();
    let tb = b.trim();
    ta.is_empty() || tb.is_empty() || ta.eq_ignore_ascii_case(tb)
}

fn sanitize_weight(w: f64) -> f64 {
    if !w.is_finite() || w < 0.0 {
        0.0
    } else {
        w.min(MAX_SAFE_WEIGHT)
    }
}

fn sanitize_relation(rel: &str, secrets_redacted: &mut usize) -> String {
    let (redacted, count) = redact_secrets(rel);
    *secrets_redacted += count;
    let cleaned = strip_zero_width_and_nfc(&redacted);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        "related_to".to_string()
    } else {
        trimmed.to_ascii_lowercase().replace(' ', "_")
    }
}

fn deterministic_edge_id(scope: &str, src: &str, dst: &str, relation: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(scope.as_bytes());
    hasher.update(b"|");
    hasher.update(src.as_bytes());
    hasher.update(b"|");
    hasher.update(dst.as_bytes());
    hasher.update(b"|");
    hasher.update(relation.as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("cedge_{}", &digest[..16])
}

fn is_ascii_clean_name(name: &str) -> bool {
    !name.is_empty() && name.is_ascii()
}

fn has_mixed_case(name: &str) -> bool {
    let mut has_upper = false;
    let mut has_lower = false;
    for ch in name.chars() {
        if ch.is_uppercase() {
            has_upper = true;
        } else if ch.is_lowercase() {
            has_lower = true;
        }
    }
    has_upper && has_lower
}

fn has_no_separator_noise(name: &str) -> bool {
    !name.contains('_') && !name.contains("  ")
}

/// Choose the canonical display name deterministically from a cluster of merged entities.
fn select_canonical_display_name(members: &[&SanitizedEntity]) -> String {
    // Aggregate mention counts per exact display surface.
    let mut counts: BTreeMap<&str, usize> = BTreeMap::new();
    for m in members {
        *counts.entry(m.name.as_str()).or_insert(0) += m.mention_count.max(1);
    }

    let best = counts
        .into_iter()
        .max_by(|(name_a, count_a), (name_b, count_b)| {
            // Prefer ASCII/English canonical surface over Thai when both exist,
            // then clean separator-free mixed-case formatting, then mention count,
            // then longer non-acronym name, then reverse lexicographical for determinism.
            let key_a = (
                is_ascii_clean_name(name_a),
                has_no_separator_noise(name_a),
                has_mixed_case(name_a),
                *count_a,
                name_a.chars().count(),
            );
            let key_b = (
                is_ascii_clean_name(name_b),
                has_no_separator_noise(name_b),
                has_mixed_case(name_b),
                *count_b,
                name_b.chars().count(),
            );
            key_a.cmp(&key_b).then_with(|| name_b.cmp(name_a))
        })
        .map(|(name, _)| name.to_string());

    best.unwrap_or_else(|| "unknown".to_string())
}

fn select_entity_type(members: &[&SanitizedEntity]) -> String {
    let mut counts: BTreeMap<String, usize> = BTreeMap::new();
    for m in members {
        let t = m.entity_type.trim().to_ascii_lowercase();
        if !t.is_empty() {
            *counts.entry(t).or_insert(0) += m.mention_count.max(1);
        }
    }
    counts
        .into_iter()
        .max_by(|(ta, ca), (tb, cb)| ca.cmp(cb).then_with(|| tb.cmp(ta)))
        .map(|(t, _)| t)
        .unwrap_or_else(|| "concept".to_string())
}

fn is_numeric_safe_for_direct_concept(a: &SanitizedEntity, b: &SanitizedEntity) -> bool {
    // Explicit dictionary numeronyms like `k8s` <-> `kubernetes` have already mapped both
    // to identical `concept_key == "kubernetes"`. Protect against any mismatch where a
    // distinct numeric ID was NOT absorbed into the exact dictionary key.
    if a.concept_key == b.concept_key {
        let a_exact_dict = a.concept_reason.is_some();
        let b_exact_dict = b.concept_reason.is_some();
        if a_exact_dict || b_exact_dict {
            return true;
        }
    }
    a.numeric_sig == b.numeric_sig
}

/// Canonicalize and clean an entity/edge collection with optional fail-closed scope allowlist.
///
/// Entities from different scopes NEVER merge across isolation boundaries.
pub fn canonicalize_graph(
    entities: &[RawEntity],
    edges: &[RawEdge],
    config: &CanonicalizerConfig,
    allowed_scopes: Option<&[String]>,
) -> Result<CanonicalGraphResult> {
    if !config.fuzzy_similarity_threshold.is_finite()
        || !(0.0..=1.0).contains(&config.fuzzy_similarity_threshold)
    {
        bail!(
            "invalid fuzzy_similarity_threshold {}: must be finite in [0.0, 1.0]",
            config.fuzzy_similarity_threshold
        );
    }

    let dict = AliasDictionary::from_config(config);
    let mut stats = HygieneStats {
        input_entities: entities.len(),
        input_edges: edges.len(),
        ..HygieneStats::default()
    };

    // Step 1: Redact secrets, normalize, filter fail-closed by scope, and partition by scope.
    let mut by_scope: BTreeMap<String, Vec<SanitizedEntity>> = BTreeMap::new();
    for raw in entities {
        let scope = normalize_scope(&raw.scope);
        if !scope_allows(allowed_scopes, &scope) {
            stats.entities_filtered_by_scope += 1;
            continue;
        }

        let (red_name, c1) = redact_secrets(&raw.name);
        let (red_desc, c2) = redact_secrets(&raw.description);
        stats.secrets_redacted_count += c1 + c2;

        let clean_name = strip_zero_width_and_nfc(&red_name).trim().to_string();
        if clean_name.is_empty() {
            continue;
        }

        let mut clean_aliases = Vec::with_capacity(raw.aliases.len());
        for alias in &raw.aliases {
            let (red_alias, ca) = redact_secrets(alias);
            stats.secrets_redacted_count += ca;
            let trimmed = strip_zero_width_and_nfc(&red_alias).trim().to_string();
            if !trimmed.is_empty() {
                clean_aliases.push(trimmed);
            }
        }
        clean_aliases.sort();
        clean_aliases.dedup();

        let mut clean_meta = BTreeMap::new();
        for (k, v) in &raw.metadata {
            let (red_v, cv) = redact_secrets(v);
            stats.secrets_redacted_count += cv;
            clean_meta.insert(k.clone(), red_v);
        }

        let surface_key = normalize_entity_surface(&clean_name);
        let (concept_key, concept_reason) = dict.resolve_concept(&clean_name);
        let numeric_sig = extract_numeric_signature(&clean_name);

        by_scope.entry(scope).or_default().push(SanitizedEntity {
            id: raw.id.trim().to_string(),
            name: clean_name,
            entity_type: raw.entity_type.trim().to_string(),
            aliases: clean_aliases,
            description: strip_zero_width_and_nfc(&red_desc).trim().to_string(),
            mention_count: raw.mention_count.max(1),
            metadata: clean_meta,
            surface_key,
            concept_key,
            concept_reason,
            numeric_sig,
        });
    }

    // Step 2: Cluster entities strictly within each scope partition (NEVER across scopes).
    let mut canonical_entities: Vec<CanonicalEntity> = Vec::new();
    let mut id_to_canonical: BTreeMap<String, String> = BTreeMap::new();
    let mut entity_scope_by_canon_id: BTreeMap<String, String> = BTreeMap::new();
    let mut alias_to_canonical: BTreeMap<String, String> = BTreeMap::new();
    let mut canonical_to_aliases: BTreeMap<String, Vec<String>> = BTreeMap::new();
    let mut merge_records: Vec<MergeRecord> = Vec::new();

    for (scope, mut bucket) in by_scope {
        // Sort deterministically so clustering is 100% invariant to input slice order.
        bucket.sort_by(|a, b| {
            a.concept_key
                .cmp(&b.concept_key)
                .then_with(|| a.surface_key.cmp(&b.surface_key))
                .then_with(|| a.id.cmp(&b.id))
                .then_with(|| a.name.cmp(&b.name))
        });

        let n = bucket.len();
        let mut uf = UnionFind::new(n);
        let mut pair_reason: BTreeMap<(usize, usize), (MergeReason, f64)> = BTreeMap::new();

        // Pass 2A: Exact normalized surface, acronym/alias dictionary, and EN↔TH equivalents.
        for i in 0..n {
            for j in (i + 1)..n {
                if !types_compatible(
                    &bucket[i].entity_type,
                    &bucket[j].entity_type,
                    config.require_matching_entity_type,
                ) {
                    continue;
                }

                // Exact surface match (case/whitespace/punctuation variants).
                if !bucket[i].surface_key.is_empty()
                    && bucket[i].surface_key == bucket[j].surface_key
                    && bucket[i].numeric_sig == bucket[j].numeric_sig
                {
                    uf.union(i, j);
                    pair_reason.insert((i, j), (MergeReason::ExactNormalized, 1.0));
                    continue;
                }

                // Concept match via EN↔TH or Acronym dictionary.
                if !bucket[i].concept_key.is_empty()
                    && bucket[i].concept_key == bucket[j].concept_key
                    && is_numeric_safe_for_direct_concept(&bucket[i], &bucket[j])
                {
                    let reason = if bucket[i].concept_reason == Some(MergeReason::CrossLingualEnTh)
                        || bucket[j].concept_reason == Some(MergeReason::CrossLingualEnTh)
                    {
                        MergeReason::CrossLingualEnTh
                    } else {
                        MergeReason::AcronymOrAlias
                    };
                    uf.union(i, j);
                    pair_reason.insert((i, j), (reason, 1.0));
                    continue;
                }

                // Declared entity aliases overlap (with strict numeric-ID protection).
                if bucket[i].numeric_sig == bucket[j].numeric_sig
                    && declared_alias_matches(&bucket[i], &bucket[j], &dict)
                {
                    uf.union(i, j);
                    pair_reason.insert((i, j), (MergeReason::AcronymOrAlias, 1.0));
                }
            }
        }

        // Pass 2B: Complete-linkage fuzzy similarity (character-trigram + normalized Levenshtein)
        // with strict numeric-ID merge protection and descending-score determinism.
        let mut fuzzy_candidates: Vec<(f64, usize, usize)> = Vec::new();
        for i in 0..n {
            if bucket[i].surface_key.chars().count() < config.min_fuzzy_chars {
                continue;
            }
            for j in (i + 1)..n {
                if uf.find(i) == uf.find(j) {
                    continue;
                }
                if bucket[j].surface_key.chars().count() < config.min_fuzzy_chars {
                    continue;
                }
                if bucket[i].numeric_sig != bucket[j].numeric_sig {
                    continue;
                }
                if !types_compatible(
                    &bucket[i].entity_type,
                    &bucket[j].entity_type,
                    config.require_matching_entity_type,
                ) {
                    continue;
                }
                let score = combined_similarity(
                    &bucket[i].name,
                    &bucket[j].name,
                    config.trigram_weight,
                    config.levenshtein_weight,
                );
                if score >= config.fuzzy_similarity_threshold {
                    fuzzy_candidates.push((score, i, j));
                }
            }
        }
        fuzzy_candidates.sort_by(|a, b| {
            b.0.total_cmp(&a.0)
                .then_with(|| a.1.cmp(&b.1))
                .then_with(|| a.2.cmp(&b.2))
        });

        for (score, i, j) in fuzzy_candidates {
            let ri = uf.find(i);
            let rj = uf.find(j);
            if ri == rj {
                continue;
            }
            // Complete-linkage check: every cross-cluster pair must share numeric signature
            // and compatible entity types to prevent transitive chain drift.
            let cluster_i: Vec<usize> = (0..n).filter(|&k| uf.find(k) == ri).collect();
            let cluster_j: Vec<usize> = (0..n).filter(|&k| uf.find(k) == rj).collect();
            let compatible = cluster_i.iter().all(|&a| {
                cluster_j.iter().all(|&b| {
                    bucket[a].numeric_sig == bucket[b].numeric_sig
                        && types_compatible(
                            &bucket[a].entity_type,
                            &bucket[b].entity_type,
                            config.require_matching_entity_type,
                        )
                        && combined_similarity(
                            &bucket[a].name,
                            &bucket[b].name,
                            config.trigram_weight,
                            config.levenshtein_weight,
                        ) >= config.fuzzy_similarity_threshold
                })
            });
            if compatible {
                uf.union(ri, rj);
                let pair = if i < j { (i, j) } else { (j, i) };
                pair_reason.insert(pair, (MergeReason::FuzzySimilarity, score));
            }
        }

        // Collect clusters deterministically.
        let mut clusters: BTreeMap<usize, Vec<usize>> = BTreeMap::new();
        for idx in 0..n {
            clusters.entry(uf.find(idx)).or_default().push(idx);
        }

        let mut used_canon_ids: BTreeSet<String> = BTreeSet::new();
        for indices in clusters.into_values() {
            let members: Vec<&SanitizedEntity> = indices.iter().map(|&idx| &bucket[idx]).collect();
            let canonical_name = select_canonical_display_name(&members);
            let (concept_key, _) = dict.resolve_concept(&canonical_name);
            let canonical_key = if concept_key.is_empty() {
                normalize_entity_surface(&canonical_name)
            } else {
                concept_key
            };

            let base_id = format!("{scope}::{canonical_key}");
            let canonical_id = if used_canon_ids.insert(base_id.clone()) {
                base_id
            } else {
                let mut h = Sha256::new();
                h.update(base_id.as_bytes());
                for m in &members {
                    h.update(b"|");
                    h.update(m.id.as_bytes());
                }
                let digest = hex::encode(h.finalize());
                let disambiguated = format!("{base_id}#{}", &digest[..8]);
                used_canon_ids.insert(disambiguated.clone());
                disambiguated
            };

            let entity_type = select_entity_type(&members);

            let mut display_aliases: BTreeSet<String> = BTreeSet::new();
            let mut merged_source_ids: Vec<String> = Vec::with_capacity(members.len());
            let mut mention_count = 0usize;
            let mut description = String::new();
            let mut metadata: BTreeMap<String, String> = BTreeMap::new();
            let mut scoped_keys: BTreeSet<String> = BTreeSet::new();

            display_aliases.insert(canonical_name.clone());
            scoped_keys.insert(scoped_alias_key(&scope, &canonical_name));
            if !canonical_key.is_empty() {
                scoped_keys.insert(format!("{scope}::{canonical_key}"));
            }

            for m in &members {
                merged_source_ids.push(m.id.clone());
                id_to_canonical.insert(m.id.clone(), canonical_id.clone());
                mention_count += m.mention_count;
                display_aliases.insert(m.name.clone());
                scoped_keys.insert(scoped_alias_key(&scope, &m.name));
                for al in &m.aliases {
                    display_aliases.insert(al.clone());
                    scoped_keys.insert(scoped_alias_key(&scope, al));
                }
                if m.description.len() > description.len()
                    || (m.description.len() == description.len() && m.description < description)
                {
                    description = m.description.clone();
                }
                for (k, v) in &m.metadata {
                    metadata.entry(k.clone()).or_insert_with(|| v.clone());
                }
            }
            merged_source_ids.sort();
            merged_source_ids.dedup();

            // Record bidirectional alias maps strictly without overwriting an existing canonical ID.
            let mut owned_scoped_keys: Vec<String> = Vec::new();
            for sk in scoped_keys {
                if !alias_to_canonical.contains_key(&sk) {
                    alias_to_canonical.insert(sk.clone(), canonical_id.clone());
                    owned_scoped_keys.push(sk);
                } else if alias_to_canonical.get(&sk).map(String::as_str)
                    == Some(canonical_id.as_str())
                {
                    owned_scoped_keys.push(sk);
                }
            }
            owned_scoped_keys.sort();
            owned_scoped_keys.dedup();
            canonical_to_aliases.insert(canonical_id.clone(), owned_scoped_keys);
            entity_scope_by_canon_id.insert(canonical_id.clone(), scope.clone());

            if members.len() > 1 {
                stats.entities_merged += members.len() - 1;
                let (reason, best_score) = summarize_cluster_reason(&indices, &pair_reason);
                let mut merged_names: Vec<String> =
                    members.iter().map(|m| m.name.clone()).collect();
                merged_names.sort();
                merged_names.dedup();
                merge_records.push(MergeRecord {
                    canonical_id: canonical_id.clone(),
                    canonical_name: canonical_name.clone(),
                    merged_entity_ids: merged_source_ids.clone(),
                    merged_names,
                    scope: scope.clone(),
                    reason,
                    similarity_score: best_score,
                });
            }

            canonical_entities.push(CanonicalEntity {
                id: canonical_id,
                canonical_name,
                canonical_key,
                entity_type,
                scope: scope.clone(),
                aliases: display_aliases.into_iter().collect(),
                merged_source_ids,
                description,
                mention_count,
                metadata,
            });
        }
    }

    canonical_entities.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.id.cmp(&b.id))
            .then_with(|| a.canonical_name.cmp(&b.canonical_name))
    });
    merge_records.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.canonical_id.cmp(&b.canonical_id))
    });

    // Step 3: Remap edges, drop cross-scope/dangling/self-loop edges, and conserve weights.
    struct EdgeAcc {
        weights: Vec<f64>,
        evidence: BTreeSet<String>,
    }
    let mut edge_accs: BTreeMap<(String, String, String, String), EdgeAcc> = BTreeMap::new();

    for raw_edge in edges {
        let weight = sanitize_weight(raw_edge.weight);
        stats.input_total_edge_weight += weight;

        let src_key = raw_edge.source_id.trim();
        let dst_key = raw_edge.target_id.trim();

        let (Some(canon_src), Some(canon_dst)) = (
            id_to_canonical.get(src_key),
            id_to_canonical.get(dst_key),
        ) else {
            stats.dangling_edges_dropped += 1;
            stats.dropped_edge_weight += weight;
            continue;
        };

        let Some(src_scope) = entity_scope_by_canon_id.get(canon_src) else {
            stats.dangling_edges_dropped += 1;
            stats.dropped_edge_weight += weight;
            continue;
        };
        let Some(dst_scope) = entity_scope_by_canon_id.get(canon_dst) else {
            stats.dangling_edges_dropped += 1;
            stats.dropped_edge_weight += weight;
            continue;
        };

        if src_scope != dst_scope {
            stats.cross_scope_edges_dropped += 1;
            stats.dropped_edge_weight += weight;
            continue;
        }

        if let Some(raw_edge_scope) = raw_edge.scope.as_deref() {
            let norm_edge_scope = normalize_scope(raw_edge_scope);
            if !scope_allows(allowed_scopes, &norm_edge_scope) || &norm_edge_scope != src_scope {
                stats.cross_scope_edges_dropped += 1;
                stats.dropped_edge_weight += weight;
                continue;
            }
        }

        if config.drop_self_loops && canon_src == canon_dst {
            stats.self_loops_eliminated += 1;
            stats.dropped_edge_weight += weight;
            continue;
        }

        let relation = sanitize_relation(&raw_edge.relation, &mut stats.secrets_redacted_count);
        let entry = edge_accs
            .entry((
                src_scope.clone(),
                canon_src.clone(),
                canon_dst.clone(),
                relation,
            ))
            .or_insert_with(|| EdgeAcc {
                weights: Vec::new(),
                evidence: BTreeSet::new(),
            });
        entry.weights.push(weight);
        for ev in &raw_edge.evidence {
            let (red_ev, cev) = redact_secrets(ev);
            stats.secrets_redacted_count += cev;
            let trimmed = strip_zero_width_and_nfc(&red_ev).trim().to_string();
            if !trimmed.is_empty() && entry.evidence.len() < MAX_EDGE_EVIDENCE {
                entry.evidence.insert(trimmed);
            }
        }
    }

    let mut canonical_edges: Vec<CanonicalEdge> = Vec::with_capacity(edge_accs.len());
    for ((scope, source_id, target_id, relation), acc) in edge_accs {
        let count = acc.weights.len();
        if count > 1 {
            stats.parallel_edges_merged += count - 1;
        }
        let weight = match config.edge_weight_aggregation {
            EdgeWeightAggregation::Sum => acc.weights.iter().copied().sum(),
            EdgeWeightAggregation::Max => acc
                .weights
                .iter()
                .copied()
                .fold(0.0_f64, |acc_w, w| acc_w.max(w)),
            EdgeWeightAggregation::Mean => {
                if count == 0 {
                    0.0
                } else {
                    acc.weights.iter().copied().sum::<f64>() / count as f64
                }
            }
        };
        stats.output_total_edge_weight += weight;
        let id = deterministic_edge_id(&scope, &source_id, &target_id, &relation);
        canonical_edges.push(CanonicalEdge {
            id,
            source_id,
            target_id,
            relation,
            weight,
            merged_edge_count: count,
            evidence: acc.evidence.into_iter().collect(),
            scope,
        });
    }

    canonical_edges.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.source_id.cmp(&b.source_id))
            .then_with(|| a.target_id.cmp(&b.target_id))
            .then_with(|| a.relation.cmp(&b.relation))
            .then_with(|| a.id.cmp(&b.id))
    });

    stats.output_entities = canonical_entities.len();
    stats.output_edges = canonical_edges.len();

    let summary_en = format!(
        "Canonicalized {} -> {} entities ({} merged, {} scope-filtered) and {} -> {} edges ({} parallel merged, {} self-loops eliminated, {} cross-scope dropped; total weight {:.3} -> {:.3} retained + {:.3} dropped).",
        stats.input_entities,
        stats.output_entities,
        stats.entities_merged,
        stats.entities_filtered_by_scope,
        stats.input_edges,
        stats.output_edges,
        stats.parallel_edges_merged,
        stats.self_loops_eliminated,
        stats.cross_scope_edges_dropped,
        stats.input_total_edge_weight,
        stats.output_total_edge_weight,
        stats.dropped_edge_weight,
    );

    let summary_th = format!(
        "จัดมาตรฐานกราฟสำเร็จ: เอนทิตี {} -> {} รายการ (รวมซ้ำ {}, คัดกรองตามขอบเขต {}), เส้นเชื่อม {} -> {} เส้น (รวมเส้นขนาน {}, ตัดลูปตัวเอง {}, ตัดเส้นข้ามขอบเขต {}; น้ำหนักรวม {:.3} -> คงเหลือ {:.3} + ตัดออก {:.3})",
        stats.input_entities,
        stats.output_entities,
        stats.entities_merged,
        stats.entities_filtered_by_scope,
        stats.input_edges,
        stats.output_edges,
        stats.parallel_edges_merged,
        stats.self_loops_eliminated,
        stats.cross_scope_edges_dropped,
        stats.input_total_edge_weight,
        stats.output_total_edge_weight,
        stats.dropped_edge_weight,
    );

    Ok(CanonicalGraphResult {
        entities: canonical_entities,
        edges: canonical_edges,
        id_to_canonical,
        alias_to_canonical,
        canonical_to_aliases,
        merge_records,
        stats,
        summary_en,
        summary_th,
    })
}

/// Fail-closed scoped wrapper combining `crate::brain::tokens::narrow_scopes` with
/// `canonicalize_graph`. Rejects forbidden or malformed requested scopes with an error.
pub fn canonicalize_graph_scoped(
    entities: &[RawEntity],
    edges: &[RawEdge],
    config: &CanonicalizerConfig,
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<CanonicalGraphResult> {
    let effective = narrow_scopes(requested_scope, allowed_scopes)?;
    canonicalize_graph(entities, edges, config, effective.as_deref())
}

fn declared_alias_matches(a: &SanitizedEntity, b: &SanitizedEntity, dict: &AliasDictionary) -> bool {
    let keys_a = collect_entity_alias_keys(a, dict);
    let keys_b = collect_entity_alias_keys(b, dict);
    keys_a.iter().any(|ka| keys_b.contains(ka))
}

fn collect_entity_alias_keys(entity: &SanitizedEntity, dict: &AliasDictionary) -> BTreeSet<String> {
    let mut keys = BTreeSet::new();
    if !entity.surface_key.is_empty() {
        keys.insert(entity.surface_key.clone());
    }
    if !entity.concept_key.is_empty() {
        keys.insert(entity.concept_key.clone());
    }
    for al in &entity.aliases {
        let surf = normalize_entity_surface(al);
        if !surf.is_empty() {
            keys.insert(surf);
        }
        let (concept, _) = dict.resolve_concept(al);
        if !concept.is_empty() {
            keys.insert(concept);
        }
    }
    keys
}

fn summarize_cluster_reason(
    indices: &[usize],
    pair_reason: &BTreeMap<(usize, usize), (MergeReason, f64)>,
) -> (MergeReason, f64) {
    let mut best_reason = MergeReason::ExactNormalized;
    let mut best_score = 1.0_f64;
    let mut found = false;

    for a_pos in 0..indices.len() {
        for b_pos in (a_pos + 1)..indices.len() {
            let i = indices[a_pos].min(indices[b_pos]);
            let j = indices[a_pos].max(indices[b_pos]);
            if let Some(&(reason, score)) = pair_reason.get(&(i, j)) {
                if !found {
                    best_reason = reason;
                    best_score = score;
                    found = true;
                } else {
                    // Prefer the most informative non-trivial reason for audit visibility.
                    if reason > best_reason {
                        best_reason = reason;
                    }
                    best_score = best_score.min(score);
                }
            }
        }
    }

    (best_reason, best_score)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw_entity(id: &str, name: &str, scope: &str) -> RawEntity {
        RawEntity {
            id: id.to_string(),
            name: name.to_string(),
            entity_type: "concept".to_string(),
            aliases: Vec::new(),
            description: String::new(),
            scope: scope.to_string(),
            mention_count: 1,
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn test_surface_normalization_and_numeric_protection() {
        assert_eq!(normalize_entity_surface("PostgreSQL"), "postgresql");
        assert_eq!(normalize_entity_surface("postgres_ql"), "postgresql");
        assert_eq!(normalize_entity_surface("Postgre SQL"), "postgresql");
        assert!(has_conflicting_numeric_tokens("v1", "v2"));
        assert!(has_conflicting_numeric_tokens("port 7860", "port 8080"));
        assert!(has_conflicting_numeric_tokens("รุ่น ๑", "รุ่น ๒"));
        assert!(!has_conflicting_numeric_tokens("PostgreSQL", "postgres_ql"));
    }

    #[test]
    fn test_trigram_and_levenshtein_similarity() {
        let s_same = combined_similarity("PanyaForge", "panya_forge", 0.5, 0.5);
        assert!((s_same - 1.0).abs() < 1e-9);
        let s_typo = combined_similarity("GraphCanonicalizer", "GraphCanonicaliser", 0.5, 0.5);
        assert!(s_typo > 0.80, "expected high similarity, got {s_typo}");
        let s_diff = combined_similarity("Database", "Kubernetes", 0.5, 0.5);
        assert!(s_diff < 0.35, "expected low similarity, got {s_diff}");
    }

    #[test]
    fn test_scope_allows_fail_closed() {
        assert!(!scope_allows(Some(&[]), "default"));
        assert!(!scope_allows(Some(&["alpha".to_string()]), ""));
        assert!(scope_allows(Some(&["alpha".to_string()]), "alpha"));
        assert!(scope_allows(Some(&["alpha".to_string()]), "alpha:sub"));
        assert!(!scope_allows(Some(&["alpha".to_string()]), "alpha2"));
        assert!(!scope_allows(Some(&["alpha".to_string()]), "beta"));
        assert!(!scope_allows(None, "bad\0scope"));
    }

    #[test]
    fn test_en_th_merge_and_bidirectional_maps() {
        let entities = vec![
            raw_entity("e1", "ฐานข้อมูล", "prod"),
            raw_entity("e2", "Database", "prod"),
            raw_entity("e3", "ความจำ", "prod"),
            raw_entity("e4", "Memory", "prod"),
            raw_entity("e5", "เซิร์ฟเวอร์", "prod"),
            raw_entity("e6", "Server", "prod"),
        ];
        let res = canonicalize_graph(&entities, &[], &CanonicalizerConfig::default(), None)
            .expect("canonicalization succeeds");
        assert_eq!(res.entities.len(), 3);
        assert_eq!(res.stats.entities_merged, 3);

        // Verify strict bidirectional invariant between alias_to_canonical and canonical_to_aliases.
        for (alias_key, canon_id) in &res.alias_to_canonical {
            let inverse = res.canonical_to_aliases.get(canon_id).expect("inverse exists");
            assert!(inverse.contains(alias_key));
        }
        for (canon_id, aliases) in &res.canonical_to_aliases {
            for alias_key in aliases {
                assert_eq!(res.alias_to_canonical.get(alias_key), Some(canon_id));
            }
        }
        assert_eq!(
            res.resolve_alias("prod", "ฐานข้อมูล"),
            res.resolve_alias("prod", "database")
        );
    }

    #[test]
    fn test_deterministic_regardless_of_input_order() {
        let entities_a = vec![
            raw_entity("e1", "PostgreSQL", "work"),
            raw_entity("e2", "postgres_ql", "work"),
            raw_entity("e3", "postgresql", "work"),
            raw_entity("e4", "port 7860", "work"),
            raw_entity("e5", "port 8080", "work"),
        ];
        let mut entities_b = entities_a.clone();
        entities_b.reverse();

        let edges_a = vec![
            RawEdge {
                source_id: "e1".into(),
                target_id: "e4".into(),
                relation: "listens_on".into(),
                weight: 1.5,
                evidence: vec!["ev1".into()],
                scope: None,
            },
            RawEdge {
                source_id: "e2".into(),
                target_id: "e4".into(),
                relation: "listens_on".into(),
                weight: 2.5,
                evidence: vec!["ev2".into()],
                scope: None,
            },
        ];
        let mut edges_b = edges_a.clone();
        edges_b.reverse();

        let res_a =
            canonicalize_graph(&entities_a, &edges_a, &CanonicalizerConfig::default(), None)
                .expect("res_a");
        let res_b =
            canonicalize_graph(&entities_b, &edges_b, &CanonicalizerConfig::default(), None)
                .expect("res_b");
        assert_eq!(res_a, res_b);
        assert_eq!(res_a.edges.len(), 1);
        assert!((res_a.edges[0].weight - 4.0).abs() < 1e-9);
    }
}
