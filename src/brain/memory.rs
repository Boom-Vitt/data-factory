//! Persistent Second Brain Explicit Memory Vault (`<store>/brain/memories.jsonl`).
//!
//! Stores user- and agent-authored explicit memories with secret redaction,
//! SHA-256 content-hash deduplication per namespace, TTL expiry, pinning,
//! supersede metadata, and UTF-8-safe Thai + English recall ranking.

use super::types::{
    BrainDocKind, BrainDocument, ConceptEdge, CorrelatedLeakCandidate, CorrelationForgetReport,
    IdeaStatus, MemoryItem, MemoryKind, MemoryRecallHit, RecallQuery, RememberRequest, RepairState,
    StaleDerivedWarning,
};
use crate::collect::{
    read_bounded_line, read_jsonl_records, BoundedLineRead, MAX_JSONL_LINE_BYTES,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::ffi::OsStr;
use std::fmt::Write as _;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use unicode_normalization::UnicodeNormalization;
use uuid::Uuid;

/// Per-namespace summary statistics for the explicit Second Brain memory vault.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MemoryNamespaceStats {
    pub namespace: String,
    pub total: usize,
    pub active: usize,
    pub pinned: usize,
    pub superseded: usize,
    pub expired: usize,
    pub by_kind: BTreeMap<String, usize>,
}

/// A pair of active memories within the same namespace flagged as near-duplicates
/// or potential contradictions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConflict {
    pub id_a: String,
    pub id_b: String,
    pub namespace: String,
    pub similarity: f64,
    pub reason: String,
}

/// Request payload for in-place partial updates to an existing memory item.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UpdateMemoryRequest {
    pub content: Option<String>,
    pub title: Option<String>,
    pub kind: Option<MemoryKind>,
    pub namespace: Option<String>,
    pub tags: Option<Vec<String>>,
    pub importance: Option<f32>,
    pub pinned: Option<bool>,
    #[serde(default)]
    pub idea_status: Option<IdeaStatus>,
    #[serde(default)]
    pub derived_from: Option<Vec<String>>,
    #[serde(default)]
    pub falsified_reason: Option<String>,
    #[serde(default)]
    pub benchmark_delta: Option<String>,
    #[serde(default)]
    pub concept_edges: Option<Vec<ConceptEdge>>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
}

/// Outcome of Surprise-Gated & Information-Gain memory admission.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SurpriseWriteAction {
    CreatedNew,
    CreatedHighSurprise,
    ReinforcedExisting,
    ExactHashMerged,
}

impl SurpriseWriteAction {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::CreatedNew => "created_new",
            Self::CreatedHighSurprise => "created_high_surprise",
            Self::ReinforcedExisting => "reinforced_existing",
            Self::ExactHashMerged => "exact_hash_merged",
        }
    }
}

/// Configuration for deterministic Pure-Rust Surprise-Gated memory writes.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SurpriseGateConfig {
    /// Whether low-surprise near-duplicates reinforce existing memories instead of writing duplicates.
    pub enabled: bool,
    /// Below this novelty score (`0.0..=1.0`), non-contradictory near-duplicates reinforce existing salience.
    pub low_surprise_threshold: f64,
    /// At or above this novelty score (`0.0..=1.0`), new memories receive elevated initial salience.
    pub high_surprise_threshold: f64,
    /// Importance increment applied when reinforcing an existing memory.
    pub reinforce_importance_step: f32,
    /// Salience boost applied to high-surprise breakthroughs / postmortems / new algorithms.
    pub high_surprise_salience_boost: f32,
}

impl Default for SurpriseGateConfig {
    fn default() -> Self {
        Self {
            enabled: true,
            low_surprise_threshold: 0.26,
            high_surprise_threshold: 0.70,
            reinforce_importance_step: 0.04,
            high_surprise_salience_boost: 0.15,
        }
    }
}

/// Deterministic novelty / information-gain assessment of a candidate memory
/// against its same-namespace active neighborhood.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize, Default)]
pub struct SurpriseAssessment {
    /// Final bounded novelty / surprise score in `[0.0, 1.0]`.
    pub surprise_score: f64,
    /// Highest combined lexical + semantic overlap against the scoped neighborhood.
    pub max_similarity: f64,
    /// ID of the closest existing memory in the same namespace (if any).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub closest_memory_id: Option<String>,
    /// True when the candidate flips polarity against a closely related memory.
    pub is_contradiction: bool,
    /// True when the candidate carries falsification, benchmark delta, postmortem, or breakthrough signals.
    pub is_breakthrough_or_falsification: bool,
    /// Novel entities/concepts introduced by the candidate that were absent in the neighborhood.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub novel_entities: Vec<String>,
    /// Fraction of candidate entities that are novel (`0.0..=1.0`).
    pub novel_entity_ratio: f64,
}

/// Full result returned by [`remember_with_surprise_gate`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SurpriseWriteResult {
    pub memory: MemoryItem,
    pub action: SurpriseWriteAction,
    pub assessment: SurpriseAssessment,
    pub salience_boost_applied: f32,
}

/// Result of verifying a quoted claim against ingested Second Brain documents
/// and collected session transcripts.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct QuoteVerificationResult {
    pub verified: bool,
    pub match_kind: String,
    pub quote: String,
    pub matched_doc_id: Option<String>,
    pub matched_source: Option<String>,
    pub snippet: Option<String>,
    pub warning: Option<String>,
}

/// Aggregated citation-verification audit across active explicit memories
/// carrying a non-empty `metadata["quote"]` value.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct QuoteAuditSummary {
    pub total_checked: usize,
    pub verified_exact: usize,
    pub verified_normalized: usize,
    pub drifted_or_missing: usize,
    pub results: Vec<(String, QuoteVerificationResult)>,
}

const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_SOURCE_AGENT: &str = "user";
const DEFAULT_IMPORTANCE: f32 = 0.7;
const DERIVED_TITLE_MAX_CHARS: usize = 80;
const QUOTE_SNIPPET_MAX_CHARS: usize = 200;
const QUOTE_REDACT_MARGIN_CHARS: usize = 400;
const MAX_QUOTE_AUDIT_ITEMS: usize = 200;
const MAX_SESSION_QUOTE_BYTES: usize = 4 * 1024 * 1024;
const MAX_MEMORY_CONTENT_BYTES: usize = 64 * 1024;
const MAX_TAGS_PER_MEMORY: usize = 64;
const MAX_TAG_CHARS: usize = 128;
const MAX_NAMESPACE_CHARS: usize = 128;
pub(crate) const MAX_REMEMBER_BATCH_SIZE: usize = 500;
/// Maximum explicit memory TTL in days (10 years), preventing `chrono` date overflow panics.
pub const MAX_TTL_DAYS: u32 = 3_650;
const RECENCY_HALF_LIFE_DAYS: f64 = 30.0;
const THAI_NGRAM_MIN_OVERLAP: f64 = 0.35;
const IGNORABLE_ZW_CHARS: [char; 4] = ['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'];
const CONFLICT_MIN_THRESHOLD: f64 = 0.25;
const CONFLICT_MAX_THRESHOLD: f64 = 0.99;
const CONFLICT_DEFAULT_THRESHOLD: f64 = 0.5;
const CONFLICT_MAX_PAIRS: usize = 50;

const EN_NEGATION_PHRASES: [&str; 12] = [
    "don't",
    "do not",
    "doesn't",
    "does not",
    "must not",
    "should not",
    "shouldn't",
    "can't",
    "no longer",
    "stop using",
    "not use",
    "rather than",
];

const EN_NEGATION_TOKENS: [&str; 10] = [
    "never",
    "instead",
    "avoid",
    "dont",
    "cannot",
    "deprecated",
    "forbid",
    "forbidden",
    "prohibit",
    "disable",
];

const TH_NEGATION_CUES: [&str; 10] = [
    "ห้าม",
    "ไม่ใช้",
    "อย่า",
    "ไม่ควร",
    "ไม่ต้อง",
    "งดใช้",
    "เลิกใช้",
    "แทนที่จะ",
    "หลีกเลี่ยง",
    "ยกเลิกการใช้",
];

const MEMORY_KIND_EXPORT_ORDER: [MemoryKind; 8] = [
    MemoryKind::Decision,
    MemoryKind::Preference,
    MemoryKind::ProjectFact,
    MemoryKind::Procedural,
    MemoryKind::BugFix,
    MemoryKind::Semantic,
    MemoryKind::Episodic,
    MemoryKind::Bookmark,
];

/// Canonical JSONL storage path for explicit Second Brain memories.
pub fn memories_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join("memories.jsonl")
}

/// Load all persisted explicit memories from `<store>/brain/memories.jsonl`.
/// Returns an empty list if the vault file does not yet exist.
/// Corrupted, truncated, oversized, or non-UTF-8 JSONL lines are skipped safely
/// so valid records are never lost.
pub fn load_all_memories(paths: &StorePaths) -> Result<Vec<MemoryItem>> {
    let path = memories_file(paths);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open memories vault {}", path.display()));
        }
    };

    let mut reader = BufReader::new(file);
    let mut items = Vec::new();
    let mut buf = Vec::new();
    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES)
            .with_context(|| format!("failed to read {}", path.display()))?
        {
            BoundedLineRead::Eof => break,
            BoundedLineRead::TooLong => continue,
            BoundedLineRead::Line => {
                let Ok(line) = std::str::from_utf8(&buf) else {
                    continue;
                };
                let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(item) = serde_json::from_str::<MemoryItem>(trimmed) {
                    items.push(item);
                }
            }
        }
    }
    Ok(items)
}

const EN_BREAKTHROUGH_CUES: &[&str] = &[
    "falsified",
    "disproven",
    "refuted",
    "postmortem",
    "breakthrough",
    "outperforms",
    "benchmark",
    "regression",
    "dead-end",
    "dead end",
    "novel algorithm",
    "new algorithm",
];

const TH_BREAKTHROUGH_CUES: &[&str] = &[
    "พิสูจน์แล้วว่าผิด",
    "ล้มเหลว",
    "ทางตัน",
    "ผลทดสอบ",
    "แนวคิดใหม่",
    "อัลกอริทึมใหม่",
    "ถดถอย",
    "เหนือกว่า",
];

fn sanitize_derived_from(raw: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    for id in raw {
        let cleaned = crate::redact::redact(id.trim());
        let trimmed = cleaned.trim();
        if !trimmed.is_empty() && !out.iter().any(|existing| existing == trimmed) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn sanitize_concept_edges(raw: &[ConceptEdge]) -> Vec<ConceptEdge> {
    let mut out: Vec<ConceptEdge> = Vec::new();
    for edge in raw {
        let target = crate::redact::redact(edge.target_id.trim());
        let trimmed_target = target.trim();
        if trimmed_target.is_empty() {
            continue;
        }
        let note = edge
            .note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(crate::redact::redact);
        if !out
            .iter()
            .any(|e| e.target_id == trimmed_target && e.kind == edge.kind)
        {
            out.push(ConceptEdge {
                target_id: trimmed_target.to_string(),
                kind: edge.kind,
                note,
            });
        }
    }
    out
}

fn merge_string_vec_unique(target: &mut Vec<String>, incoming: &[String]) {
    for val in incoming {
        if !val.is_empty() && !target.iter().any(|e| e == val) {
            target.push(val.clone());
        }
    }
}

fn merge_concept_edges(target: &mut Vec<ConceptEdge>, incoming: &[ConceptEdge]) {
    for edge in incoming {
        if let Some(existing) = target
            .iter_mut()
            .find(|e| e.target_id == edge.target_id && e.kind == edge.kind)
        {
            if existing.note.is_none() && edge.note.is_some() {
                existing.note = edge.note.clone();
            }
        } else {
            target.push(edge.clone());
        }
    }
}

fn overlap_coefficient(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    let min_len = a.len().min(b.len());
    if min_len == 0 {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let intersection = small.iter().filter(|tok| large.contains(*tok)).count();
    intersection as f64 / min_len as f64
}

fn cosine_similarity_f32(a: &[f32], b: &[f32]) -> f64 {
    if a.len() != b.len() || a.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0_f64;
    let mut norm_a = 0.0_f64;
    let mut norm_b = 0.0_f64;
    for (&x, &y) in a.iter().zip(b.iter()) {
        let xf = f64::from(x);
        let yf = f64::from(y);
        dot += xf * yf;
        norm_a += xf * xf;
        norm_b += yf * yf;
    }
    let denom = norm_a.sqrt() * norm_b.sqrt();
    if denom <= f64::EPSILON || !denom.is_finite() {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

fn extract_salient_entities(raw_text: &str) -> BTreeSet<String> {
    let mut entities = BTreeSet::new();
    for raw_tok in raw_text.split(|c: char| {
        c.is_whitespace() || matches!(c, ',' | ';' | ':' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'')
    }) {
        let tok = raw_tok.trim_matches(|c: char| matches!(c, '`' | '.' | '!' | '?' | '*' | '#'));
        if tok.len() < 2 {
            continue;
        }
        let has_upper = tok.chars().any(|c| c.is_ascii_uppercase());
        let has_lower = tok.chars().any(|c| c.is_ascii_lowercase());
        let is_camel_or_pascal = has_upper && has_lower && tok.chars().skip(1).any(|c| c.is_ascii_uppercase());
        let is_acronym = tok.len() >= 2 && tok.len() <= 10 && tok.chars().all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
        let is_snake_or_kebab = (tok.contains('_') || tok.contains('-'))
            && tok.chars().any(|c| c.is_ascii_alphabetic())
            && tok.len() >= 4;
        let is_backticked = raw_tok.starts_with('`') && raw_tok.ends_with('`');
        let is_thai_term = tok.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c)) && tok.chars().count() >= 4;
        if is_camel_or_pascal || is_acronym || is_snake_or_kebab || is_backticked || is_thai_term {
            entities.insert(tok.to_lowercase());
        }
    }
    entities
}

fn has_breakthrough_or_falsification_cue(norm: &str) -> bool {
    EN_BREAKTHROUGH_CUES.iter().any(|cue| norm.contains(cue))
        || TH_BREAKTHROUGH_CUES.iter().any(|cue| norm.contains(cue))
}

fn round4_surprise(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    (v.clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0
}

/// Computes a deterministic Pure-Rust Novelty / Surprise Score (`0.0..=1.0`) for
/// a candidate [`RememberRequest`] against the active memories strictly inside
/// the candidate's normalized namespace.
///
/// Combines `1 - max(lexical + semantic overlap)` with boosts for polarity
/// contradictions, falsifications/postmortems/benchmark breakthroughs, and
/// newly introduced entities/concepts.
pub fn assess_memory_surprise(
    req: &RememberRequest,
    existing_items: &[MemoryItem],
    now: DateTime<Utc>,
) -> SurpriseAssessment {
    let namespace = normalize_namespace(req.namespace.as_deref());
    let superseded_ids = collect_superseded_ids(existing_items);

    let title_part = req.title.as_deref().map(str::trim).unwrap_or("");
    let combined_raw = if title_part.is_empty() {
        req.content.trim().to_string()
    } else {
        format!("{title_part} {}", req.content.trim())
    };
    let cand_norm = normalize_for_match(&combined_raw);
    let cand_tokens = similarity_token_set(&cand_norm);
    let cand_vec = crate::rag::vector::embed_local_hash(&combined_raw, 256);
    let cand_entities = extract_salient_entities(&combined_raw);
    let cand_negated = has_negation_cue(&cand_norm);

    let is_breakthrough_or_falsification = req.idea_status == Some(IdeaStatus::Falsified)
        || req
            .falsified_reason
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty())
        || req
            .benchmark_delta
            .as_deref()
            .is_some_and(|b| !b.trim().is_empty())
        || matches!(req.kind, Some(MemoryKind::BugFix))
        || has_breakthrough_or_falsification_cue(&cand_norm);

    let mut neighborhood_entities: BTreeSet<String> = BTreeSet::new();
    let mut max_sim = 0.0_f64;
    let mut closest_id: Option<String> = None;
    let mut closest_negated = false;
    let mut has_neighbors = false;

    for item in existing_items {
        if !item.namespace.eq_ignore_ascii_case(&namespace) {
            continue;
        }
        if is_expired(item, now) || superseded_ids.contains(item.id.as_str()) {
            continue;
        }
        has_neighbors = true;
        let item_combined = if item.title.trim().is_empty() {
            item.content.clone()
        } else {
            format!("{} {}", item.title, item.content)
        };
        let item_norm = normalize_for_match(&item_combined);
        let item_tokens = similarity_token_set(&item_norm);
        let item_vec = crate::rag::vector::embed_local_hash(&item_combined, 256);
        let item_negated = has_negation_cue(&item_norm);

        neighborhood_entities.extend(extract_salient_entities(&item_combined));

        let jaccard = jaccard_similarity(&cand_tokens, &item_tokens);
        let overlap = overlap_coefficient(&cand_tokens, &item_tokens);
        let lexical = (0.60 * jaccard + 0.40 * overlap).clamp(0.0, 1.0);
        let semantic = cosine_similarity_f32(&cand_vec, &item_vec).clamp(0.0, 1.0);
        let combined_sim = (0.65 * lexical + 0.35 * semantic).clamp(0.0, 1.0);

        let is_better = combined_sim > max_sim + 1e-9
            || ((combined_sim - max_sim).abs() <= 1e-9
                && closest_id
                    .as_deref()
                    .is_none_or(|prev| item.id.as_str() < prev));
        if is_better {
            max_sim = combined_sim;
            closest_id = Some(item.id.clone());
            closest_negated = item_negated;
        }
    }

    let novel_entities: Vec<String> = cand_entities
        .difference(&neighborhood_entities)
        .take(12)
        .cloned()
        .collect();
    let novel_entity_ratio = if cand_entities.is_empty() {
        0.0
    } else {
        novel_entities.len() as f64 / cand_entities.len() as f64
    };

    if !has_neighbors {
        return SurpriseAssessment {
            surprise_score: 1.0,
            max_similarity: 0.0,
            closest_memory_id: None,
            is_contradiction: false,
            is_breakthrough_or_falsification,
            novel_entities,
            novel_entity_ratio: round4_surprise(novel_entity_ratio),
        };
    }

    let base_novelty = (1.0 - max_sim).clamp(0.0, 1.0);
    let is_contradiction = max_sim >= 0.30 && (cand_negated != closest_negated);
    let contradiction_boost = if is_contradiction { 0.28 } else { 0.0 };
    let breakthrough_boost = if is_breakthrough_or_falsification {
        0.22
    } else {
        0.0
    };
    let entity_boost = 0.16 * novel_entity_ratio;

    let surprise_score =
        round4_surprise(base_novelty + contradiction_boost + breakthrough_boost + entity_boost);

    SurpriseAssessment {
        surprise_score,
        max_similarity: round4_surprise(max_sim),
        closest_memory_id: closest_id,
        is_contradiction,
        is_breakthrough_or_falsification,
        novel_entities,
        novel_entity_ratio: round4_surprise(novel_entity_ratio),
    }
}

/// Persist an explicit memory into the vault with secret redaction, SHA-256
/// deduplication within the same namespace, optional TTL expiry, and atomic write.
/// When `req.surprise_gate` is `true`, delegates to Surprise-Gated admission.
pub fn remember(paths: &StorePaths, req: RememberRequest) -> Result<MemoryItem> {
    if req.surprise_gate {
        return remember_with_surprise_gate(paths, req, &SurpriseGateConfig::default())
            .map(|res| res.memory);
    }
    validate_remember_request(&req)?;

    let mut items = load_all_memories(paths)?;
    let (idx, _, _, _) = apply_remember_request_inner(&mut items, req, Utc::now(), None)?;
    save_all_memories(paths, &items)?;
    Ok(items[idx].clone())
}

/// Persist an explicit memory through the deterministic Pure-Rust Surprise-Gated
/// & Information-Gain memory controller:
/// - Low-surprise near-duplicates in the same namespace reinforce the closest
///   existing memory's salience and retention (`access_count += 1`, gentle
///   importance bump, tag/metadata merge) instead of bloating context.
/// - High-surprise breakthroughs, contradictions, failure postmortems, and new
///   algorithms receive elevated initial salience.
pub fn remember_with_surprise_gate(
    paths: &StorePaths,
    req: RememberRequest,
    cfg: &SurpriseGateConfig,
) -> Result<SurpriseWriteResult> {
    validate_remember_request(&req)?;

    let mut items = load_all_memories(paths)?;
    let (idx, action, assessment, salience_boost_applied) =
        apply_remember_request_inner(&mut items, req, Utc::now(), Some(cfg))?;
    save_all_memories(paths, &items)?;
    Ok(SurpriseWriteResult {
        memory: items[idx].clone(),
        action,
        assessment,
        salience_boost_applied,
    })
}

/// Atomically ingest a batch of explicit memories in a single disk write.
///
/// Validates all requests up front and deduplicates both against existing vault
/// records and earlier entries in the same batch before writing once atomically.
/// If any request fails validation, nothing in the batch is written to disk.
pub fn remember_many(paths: &StorePaths, reqs: Vec<RememberRequest>) -> Result<Vec<MemoryItem>> {
    if reqs.is_empty() {
        return Ok(Vec::new());
    }
    if reqs.len() > MAX_REMEMBER_BATCH_SIZE {
        bail!(
            "remember_many batch size {} exceeds maximum of {MAX_REMEMBER_BATCH_SIZE}",
            reqs.len()
        );
    }
    for (idx, req) in reqs.iter().enumerate() {
        validate_remember_request(req)
            .with_context(|| format!("invalid memory request at batch index {idx}"))?;
    }

    let mut items = load_all_memories(paths)?;
    let now = Utc::now();
    let default_gate = SurpriseGateConfig::default();
    let mut result_indices = Vec::with_capacity(reqs.len());

    for req in reqs {
        let gate_cfg = req.surprise_gate.then_some(&default_gate);
        let (idx, _, _, _) = apply_remember_request_inner(&mut items, req, now, gate_cfg)?;
        result_indices.push(idx);
    }

    save_all_memories(paths, &items)?;
    Ok(result_indices
        .into_iter()
        .map(|idx| items[idx].clone())
        .collect())
}

fn validate_remember_request(req: &RememberRequest) -> Result<()> {
    validate_content(&req.content)?;
    validate_namespace(req.namespace.as_deref())?;
    validate_and_normalize_tags(&req.tags)?;
    if let Some(days) = req.ttl_days {
        if days > MAX_TTL_DAYS {
            bail!("ttl_days must be at most {MAX_TTL_DAYS}, got {days}");
        }
    }
    validate_optional_temporal_timestamp(req.valid_from.as_deref(), "valid_from")?;
    validate_optional_temporal_timestamp(req.valid_until.as_deref(), "valid_until")?;
    Ok(())
}

fn apply_remember_request_inner(
    items: &mut Vec<MemoryItem>,
    req: RememberRequest,
    now: DateTime<Utc>,
    surprise_cfg: Option<&SurpriseGateConfig>,
) -> Result<(usize, SurpriseWriteAction, SurpriseAssessment, f32)> {
    let assessment = if surprise_cfg.is_some() {
        assess_memory_surprise(&req, items, now)
    } else {
        SurpriseAssessment::default()
    };

    let raw_content = validate_content(&req.content)?;
    let content = crate::redact::redact(raw_content);
    let explicit_title = req
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let namespace = validate_namespace(req.namespace.as_deref())?;
    let tags = validate_and_normalize_tags(&req.tags)?;
    let explicit_source_agent = req
        .source_agent
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let source_ref = req
        .source_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let supersedes = req
        .supersedes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let valid_from =
        validate_optional_temporal_timestamp(req.valid_from.as_deref(), "valid_from")?;
    let valid_until =
        validate_optional_temporal_timestamp(req.valid_until.as_deref(), "valid_until")?;
    let importance_opt = req.importance.map(sanitize_importance);
    let mut redacted_metadata: BTreeMap<String, String> = req
        .metadata
        .into_iter()
        .map(|(k, v)| (crate::redact::redact(&k), crate::redact::redact(&v)))
        .collect();
    let falsified_reason = req
        .falsified_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let benchmark_delta = req
        .benchmark_delta
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let derived_from = sanitize_derived_from(&req.derived_from);
    let concept_edges = sanitize_concept_edges(&req.concept_edges);
    let idea_status = req.idea_status.or_else(|| {
        if falsified_reason.is_some() {
            Some(IdeaStatus::Falsified)
        } else {
            None
        }
    });

    let now_str = now.to_rfc3339();
    let expires_at = match req.ttl_days {
        Some(days) => {
            if days > MAX_TTL_DAYS {
                bail!("ttl_days must be at most {MAX_TTL_DAYS}, got {days}");
            }
            let dt = Duration::try_days(i64::from(days))
                .and_then(|d| now.checked_add_signed(d))
                .ok_or_else(|| anyhow::anyhow!("ttl_days {days} overflows timestamp range"))?;
            Some(dt.to_rfc3339())
        }
        None => None,
    };
    let content_hash = sha256_hex(&content);

    // 1. Exact SHA-256 content-hash deduplication within same namespace.
    if let Some((idx, existing)) = items.iter_mut().enumerate().find(|(_, item)| {
        item.namespace.eq_ignore_ascii_case(&namespace) && item.content_hash == content_hash
    }) {
        existing.updated_at = now_str.clone();
        if let Some(title) = explicit_title {
            existing.title = title;
        }
        if let Some(kind) = req.kind {
            existing.kind = kind;
        }
        merge_tags(&mut existing.tags, &tags);
        if let Some(importance) = importance_opt {
            existing.importance = importance;
        }
        if req.pinned {
            existing.pinned = true;
        }
        if let Some(sup) = supersedes {
            existing.supersedes = Some(sup);
        }
        if let Some(exp) = expires_at {
            existing.expires_at = Some(exp);
        }
        if let Some(vf) = valid_from {
            existing.valid_from = Some(vf);
        }
        if let Some(vu) = valid_until {
            existing.valid_until = Some(vu);
            existing.metadata.remove("valid_until_auto_stamped_by");
        }
        if let Some(agent) = explicit_source_agent {
            existing.source_agent = agent;
        }
        if let Some(sref) = source_ref {
            existing.source_ref = Some(sref);
        }
        if let Some(status) = idea_status {
            existing.idea_status = Some(status);
        }
        merge_string_vec_unique(&mut existing.derived_from, &derived_from);
        if let Some(reason) = falsified_reason {
            existing.falsified_reason = Some(reason);
        }
        if let Some(delta) = benchmark_delta {
            existing.benchmark_delta = Some(delta);
        }
        merge_concept_edges(&mut existing.concept_edges, &concept_edges);
        existing.metadata.extend(redacted_metadata);
        if surprise_cfg.is_some() {
            existing.access_count = existing.access_count.saturating_add(1);
            existing.last_accessed_at = Some(now_str);
        }

        return Ok((idx, SurpriseWriteAction::ExactHashMerged, assessment, 0.0));
    }

    // 2. Surprise-Gated low-surprise near-duplicate reinforcement (never collapses contradictions,
    //    falsifications, or explicit concept lifecycle updates).
    if let Some(cfg) = surprise_cfg.filter(|c| c.enabled) {
        let low_thresh = if cfg.low_surprise_threshold.is_finite() {
            cfg.low_surprise_threshold.clamp(0.05, 0.60)
        } else {
            0.26
        };
        let has_explicit_lifecycle = idea_status.is_some()
            || falsified_reason.is_some()
            || benchmark_delta.is_some()
            || !derived_from.is_empty()
            || !concept_edges.is_empty()
            || supersedes.is_some();

        if !assessment.is_contradiction
            && !assessment.is_breakthrough_or_falsification
            && !has_explicit_lifecycle
            && assessment.surprise_score < low_thresh
        {
            if let Some(closest_id) = assessment.closest_memory_id.as_deref() {
                if let Some((idx, existing)) = items
                    .iter_mut()
                    .enumerate()
                    .find(|(_, item)| item.id == closest_id)
                {
                    let step = if cfg.reinforce_importance_step.is_finite() {
                        cfg.reinforce_importance_step.clamp(0.0, 0.25)
                    } else {
                        0.04
                    };
                    let before_imp = sanitize_importance(existing.importance);
                    let after_imp = (before_imp + step).clamp(0.0, 1.0);
                    existing.importance = after_imp;
                    existing.access_count = existing.access_count.saturating_add(1);
                    existing.last_accessed_at = Some(now_str.clone());
                    existing.updated_at = now_str;
                    merge_tags(&mut existing.tags, &tags);
                    if req.pinned {
                        existing.pinned = true;
                    }
                    let reinforcements = existing
                        .metadata
                        .get("surprise_reinforcements")
                        .and_then(|v| v.parse::<u64>().ok())
                        .unwrap_or(0)
                        .saturating_add(1);
                    existing.metadata.insert(
                        "surprise_reinforcements".to_string(),
                        reinforcements.to_string(),
                    );
                    existing.metadata.insert(
                        "last_surprise_score".to_string(),
                        format!("{:.4}", assessment.surprise_score),
                    );
                    existing.metadata.extend(redacted_metadata);

                    return Ok((
                        idx,
                        SurpriseWriteAction::ReinforcedExisting,
                        assessment,
                        (after_imp - before_imp).max(0.0),
                    ));
                }
            }
        }
    }

    // 3. New memory creation with high-surprise salience elevation.
    let base_importance = importance_opt.unwrap_or(DEFAULT_IMPORTANCE);
    let (final_importance, action, salience_boost_applied) = if let Some(cfg) = surprise_cfg {
        let high_thresh = if cfg.high_surprise_threshold.is_finite() {
            cfg.high_surprise_threshold.clamp(0.50, 0.95)
        } else {
            0.70
        };
        redacted_metadata.insert(
            "surprise_score".to_string(),
            format!("{:.4}", assessment.surprise_score),
        );
        if assessment.surprise_score >= high_thresh {
            let boost = if cfg.high_surprise_salience_boost.is_finite() {
                cfg.high_surprise_salience_boost.clamp(0.0, 0.30)
            } else {
                0.15
            };
            let elevated = (base_importance + boost).clamp(0.0, 0.98);
            (
                elevated,
                SurpriseWriteAction::CreatedHighSurprise,
                (elevated - base_importance).max(0.0),
            )
        } else {
            (base_importance, SurpriseWriteAction::CreatedNew, 0.0)
        }
    } else {
        (base_importance, SurpriseWriteAction::CreatedNew, 0.0)
    };

    let short_uuid: String = Uuid::new_v4().simple().to_string().chars().take(12).collect();
    let title = explicit_title.unwrap_or_else(|| derive_title(&content));
    let item = MemoryItem {
        id: format!("mem-{short_uuid}"),
        content,
        title,
        kind: req.kind.unwrap_or_default(),
        namespace,
        tags,
        source_agent: explicit_source_agent.unwrap_or_else(|| DEFAULT_SOURCE_AGENT.to_string()),
        source_ref,
        importance: final_importance,
        pinned: req.pinned,
        created_at: now_str.clone(),
        updated_at: now_str.clone(),
        last_accessed_at: None,
        access_count: 0,
        expires_at,
        supersedes,
        content_hash,
        metadata: redacted_metadata,
        idea_status,
        derived_from,
        falsified_reason,
        benchmark_delta,
        concept_edges,
        dependency_key: None,
        repair_state: RepairState::Fresh,
        stale_reasons: Vec::new(),
        valid_from,
        valid_until,
    };
    let mut item = item;
    if should_track_dependencies(&item) {
        item.dependency_key = Some(compute_dependency_key(&item, items));
    }
    let new_id = item.id.clone();
    let new_ns = item.namespace.clone();
    let is_rule = is_standing_rule_item(&item);
    let superseded_id = item.supersedes.clone();
    let supersede_cutoff = item.valid_from.clone().unwrap_or(now_str);

    items.push(item);
    let idx = items.len() - 1;
    if is_rule {
        cascade_invalidation_for_changed_id(items, &new_id, &new_ns, false, true);
    }
    if let Some(sup_id) = superseded_id.as_deref() {
        for old in items.iter_mut() {
            if old.id == sup_id && old.valid_until.is_none() {
                old.valid_until = Some(supersede_cutoff.clone());
                old.metadata
                    .insert("valid_until_auto_stamped_by".to_string(), new_id.clone());
            }
        }
        cascade_invalidation_for_changed_id(items, sup_id, &new_ns, false, false);
    }
    Ok((idx, action, assessment, salience_boost_applied))
}

/// Recall memories matching `query` with metadata filters, Thai+English lexical
/// scoring, importance & pinned boosts, and 30-day half-life recency decay
/// (pinned memories never decay). Updates `access_count` and `last_accessed_at`
/// for returned hits when persistence succeeds cleanly.
pub fn recall(paths: &StorePaths, query: &RecallQuery) -> Result<Vec<MemoryRecallHit>> {
    recall_inner(paths, query, None)
}

/// Recall memories strictly narrowed to `allowed_scopes`.
///
/// When `allowed_scopes` is `Some`, any explicit `query.namespace` outside the
/// allowed set is rejected with an error, and candidate memories are filtered to
/// `allowed_scopes` before ranking, `top_k` truncation, and access-count updates.
pub fn recall_scoped(
    paths: &StorePaths,
    query: &RecallQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<MemoryRecallHit>> {
    recall_inner(paths, query, allowed_scopes)
}

fn recall_inner(
    paths: &StorePaths,
    query: &RecallQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<MemoryRecallHit>> {
    let ns_filter = query
        .namespace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    if let Some(ns) = ns_filter.filter(|ns| !scope_allows_namespace(allowed_scopes, ns)) {
        bail!("namespace '{ns}' is outside allowed scopes");
    }

    let as_of_dt = match query
        .as_of
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        Some(raw) => Some(
            parse_temporal_timestamp(raw)
                .ok_or_else(|| anyhow::anyhow!("invalid as_of timestamp '{raw}'"))?,
        ),
        None => None,
    };

    let items = load_all_memories(paths)?;
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let now = Utc::now();
    let now_str = now.to_rfc3339();
    let eval_time = as_of_dt.unwrap_or(now);
    let agent_filter = query
        .source_agent
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let required_tags = normalize_tags(&query.tags);

    let normalized_query = normalize_for_match(&query.query);
    let query_phrase = normalized_query.trim();
    let query_tokens = unique_tokens(query_phrase);
    let xl_query_tags = crate::rag::crosslingual::extract_crosslingual_concept_tags(&query.query);
    let has_text_query = !query_tokens.is_empty() || !xl_query_tags.is_empty();
    let superseded_ids = collect_superseded_ids(&items);
    let superseded_at = if as_of_dt.is_some() {
        collect_superseded_cutoffs(&items)
    } else {
        HashMap::new()
    };

    let mut scored: Vec<(usize, f64, Vec<String>)> = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        if !scope_allows_namespace(allowed_scopes, &item.namespace) {
            continue;
        }
        if let Some(as_of) = as_of_dt {
            if !query.include_expired && is_expired(item, as_of) {
                continue;
            }
            if !is_valid_at(item, as_of, &superseded_ids, &superseded_at) {
                continue;
            }
        } else {
            if !query.include_expired && is_expired(item, now) {
                continue;
            }
            if !query.include_expired && is_temporally_ended(item, now) {
                continue;
            }
            if is_temporally_future(item, now) {
                continue;
            }
            if superseded_ids.contains(item.id.as_str()) {
                continue;
            }
        }
        if ns_filter.is_some_and(|ns| !item.namespace.eq_ignore_ascii_case(ns)) {
            continue;
        }
        if query.kind.is_some_and(|kind| item.kind != kind) {
            continue;
        }
        if agent_filter.is_some_and(|agent| !item.source_agent.eq_ignore_ascii_case(agent)) {
            continue;
        }
        if query.pinned_only && !item.pinned {
            continue;
        }
        if !required_tags.is_empty()
            && !required_tags
                .iter()
                .all(|req_tag| item.tags.iter().any(|t| t.eq_ignore_ascii_case(req_tag)))
        {
            continue;
        }

        let importance = f64::from(sanitize_importance(item.importance));
        let decay_multiplier = recency_decay_multiplier(item, eval_time);
        let pinned_bonus = if item.pinned { 2.0 } else { 0.0 };

        if !has_text_query {
            let score = (1.0 + importance) * decay_multiplier + pinned_bonus;
            scored.push((idx, score, Vec::new()));
            continue;
        }

        let (lexical, matched_terms) =
            score_lexical(item, query_phrase, &query_tokens, &xl_query_tags);
        if lexical <= 0.0 {
            continue;
        }

        let importance_multiplier = 0.7 + 0.6 * importance;
        let score = lexical * decay_multiplier * importance_multiplier + pinned_bonus;
        scored.push((idx, score, matched_terms));
    }

    if scored.is_empty() {
        return Ok(Vec::new());
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| items[b.0].updated_at.cmp(&items[a.0].updated_at))
            .then_with(|| items[a.0].id.cmp(&items[b.0].id))
    });
    scored.truncate(query.top_k.max(1));

    let mut updated_items = items.clone();
    for &(idx, _, _) in &scored {
        updated_items[idx].access_count = updated_items[idx].access_count.saturating_add(1);
        updated_items[idx].last_accessed_at = Some(now_str.clone());
    }

    let final_items = if save_all_memories(paths, &updated_items).is_ok() {
        updated_items
    } else {
        items
    };

    let hits = scored
        .into_iter()
        .map(|(idx, score, matched_terms)| MemoryRecallHit {
            item: final_items[idx].clone(),
            score,
            matched_terms,
        })
        .collect();
    Ok(hits)
}

/// Increments `access_count` and updates `last_accessed_at` to `Utc::now()` for
/// the given active memory IDs, reinforcing their Ebbinghaus retention stability.
/// Returns the number of memories updated (no disk write when 0 matched).
pub fn touch_memory_access(paths: &StorePaths, memory_ids: &[String]) -> Result<usize> {
    let target_ids: HashSet<&str> = memory_ids
        .iter()
        .map(|id| id.trim())
        .filter(|id| !id.is_empty())
        .collect();
    if target_ids.is_empty() {
        return Ok(0);
    }

    let mut items = load_all_memories(paths)?;
    if items.is_empty() {
        return Ok(0);
    }

    let now_str = Utc::now().to_rfc3339();
    let mut updated = 0usize;
    for item in &mut items {
        if target_ids.contains(item.id.as_str()) {
            item.access_count = item.access_count.saturating_add(1);
            item.last_accessed_at = Some(now_str.clone());
            updated += 1;
        }
    }

    if updated > 0 {
        save_all_memories(paths, &items)?;
    }

    Ok(updated)
}

/// Remove a memory by ID. Returns `Ok(true)` if an item was deleted.
/// Automatically cascades `StaleUpstreamDeleted` invalidation to derived downstream memories.
pub fn forget(paths: &StorePaths, id: &str) -> Result<bool> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(false);
    }
    let mut items = load_all_memories(paths)?;
    let removed_ns = items
        .iter()
        .find(|item| item.id == target)
        .map(|item| item.namespace.clone());
    let before = items.len();
    items.retain(|item| item.id != target);
    if items.len() == before {
        return Ok(false);
    }
    for item in &mut items {
        if item
            .metadata
            .get("valid_until_auto_stamped_by")
            .is_some_and(|by| by == target)
        {
            item.valid_until = None;
            item.metadata.remove("valid_until_auto_stamped_by");
        }
    }
    if let Some(ns) = removed_ns.as_deref() {
        cascade_invalidation_for_changed_id(&mut items, target, ns, true, false);
    }
    save_all_memories(paths, &items)?;
    crate::rag::budget::evict_memory_ids_from_stratified_sessions(paths, &[target.to_string()]);
    Ok(true)
}

/// Update the pinned flag of a memory by ID, returning the updated item if found.
pub fn set_pinned(paths: &StorePaths, id: &str, pinned: bool) -> Result<Option<MemoryItem>> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let mut items = load_all_memories(paths)?;
    let Some(item) = items.iter_mut().find(|item| item.id == target) else {
        return Ok(None);
    };
    item.pinned = pinned;
    item.updated_at = Utc::now().to_rfc3339();
    let updated = item.clone();
    save_all_memories(paths, &items)?;
    Ok(Some(updated))
}

/// Update fields of an existing memory in place by ID, returning the updated item if found.
///
/// Validates non-empty content when provided, redacts secrets in content and title,
/// recalculates `content_hash`, clamps `importance` to `[0.0, 1.0]`, updates `updated_at`,
/// cascades MemShift dependency invalidation to derived downstream memories,
/// and atomically persists `memories.jsonl`.
pub fn update_memory(
    paths: &StorePaths,
    id: &str,
    patch: UpdateMemoryRequest,
) -> Result<Option<MemoryItem>> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let mut items = load_all_memories(paths)?;
    let Some(pos) = items.iter().position(|item| item.id == target) else {
        return Ok(None);
    };

    let new_content = patch
        .content
        .as_deref()
        .map(|raw| validate_content(raw).map(crate::redact::redact))
        .transpose()?;
    let new_namespace = patch
        .namespace
        .as_deref()
        .map(|raw| validate_namespace(Some(raw)))
        .transpose()?;
    let new_tags = patch
        .tags
        .as_deref()
        .map(validate_and_normalize_tags)
        .transpose()?;
    let new_valid_from = patch
        .valid_from
        .as_deref()
        .map(|raw| validate_optional_temporal_timestamp(Some(raw), "valid_from"))
        .transpose()?;
    let new_valid_until = patch
        .valid_until
        .as_deref()
        .map(|raw| validate_optional_temporal_timestamp(Some(raw), "valid_until"))
        .transpose()?;

    let content_changed = new_content
        .as_deref()
        .is_some_and(|c| c != items[pos].content);
    let status_changed = patch
        .idea_status
        .is_some_and(|s| items[pos].idea_status != Some(s));
    let lineage_changed = patch.derived_from.is_some() || patch.concept_edges.is_some();

    {
        let item = &mut items[pos];
        if let Some(redacted) = new_content {
            item.content_hash = sha256_hex(&redacted);
            item.content = redacted;
        }
        if let Some(raw_title) = patch.title {
            let trimmed = raw_title.trim();
            item.title = if trimmed.is_empty() {
                derive_title(&item.content)
            } else {
                crate::redact::redact(trimmed)
            };
        }
        if let Some(kind) = patch.kind {
            item.kind = kind;
        }
        if let Some(ns) = new_namespace {
            item.namespace = ns;
        }
        if let Some(tags) = new_tags {
            item.tags = tags;
        }
        if let Some(importance) = patch.importance {
            item.importance = sanitize_importance(importance);
        }
        if let Some(pinned) = patch.pinned {
            item.pinned = pinned;
        }
        if let Some(status) = patch.idea_status {
            item.idea_status = Some(status);
        }
        if let Some(derived) = patch.derived_from {
            item.derived_from = sanitize_derived_from(&derived);
        }
        if let Some(raw_reason) = patch.falsified_reason {
            let trimmed = raw_reason.trim();
            item.falsified_reason = if trimmed.is_empty() {
                None
            } else {
                if item.idea_status.is_none() {
                    item.idea_status = Some(IdeaStatus::Falsified);
                }
                Some(crate::redact::redact(trimmed))
            };
        }
        if let Some(raw_delta) = patch.benchmark_delta {
            let trimmed = raw_delta.trim();
            item.benchmark_delta = if trimmed.is_empty() {
                None
            } else {
                Some(crate::redact::redact(trimmed))
            };
        }
        if let Some(edges) = patch.concept_edges {
            item.concept_edges = sanitize_concept_edges(&edges);
        }
        if let Some(vf_opt) = new_valid_from {
            item.valid_from = vf_opt;
        }
        if let Some(vu_opt) = new_valid_until {
            item.valid_until = vu_opt;
            item.metadata.remove("valid_until_auto_stamped_by");
        }

        item.updated_at = Utc::now().to_rfc3339();
        if content_changed {
            // Explicit update of this memory's own derived content acts as a fresh repair for itself.
            item.repair_state = RepairState::Fresh;
            item.stale_reasons.clear();
        }
    }

    let snapshot = items[pos].clone();
    if (content_changed || lineage_changed)
        && snapshot.repair_state.is_fresh()
        && should_track_dependencies(&snapshot)
    {
        let fresh_key = compute_dependency_key(&snapshot, &items);
        items[pos].dependency_key = Some(fresh_key);
    }

    if content_changed || status_changed {
        let changed_ns = items[pos].namespace.clone();
        let is_rule = is_standing_rule_item(&items[pos]);
        cascade_invalidation_for_changed_id(&mut items, target, &changed_ns, false, is_rule);
    }

    let updated = items[pos].clone();
    save_all_memories(paths, &items)?;
    if content_changed || status_changed {
        crate::rag::budget::evict_memory_ids_from_stratified_sessions(
            paths,
            std::slice::from_ref(&updated.id),
        );
    }
    Ok(Some(updated))
}

// ============================================================================
// v0.5 MemShift Detection-vs-Repair Engine & MemLeak Correlation-Aware Forgetting
// ============================================================================

fn is_standing_rule_item(item: &MemoryItem) -> bool {
    item.tags.iter().any(|t| {
        let lower = t.trim().to_ascii_lowercase();
        lower == "standing_rule" || lower == "standing-rule" || lower == "definition"
    })
}

fn should_track_dependencies(item: &MemoryItem) -> bool {
    !item.derived_from.is_empty()
        || !item.concept_edges.is_empty()
        || item.idea_status.is_some()
        || item.source_ref.as_deref().is_some_and(|s| !s.trim().is_empty())
}

/// Computes a deterministic MemShift-style `dependency_key` (SHA-256 hex) over:
/// 1) sorted same-namespace `derived_from` + `concept_edges` upstream target hashes (or `"ABSENT_IN_NS"`),
/// 2) sorted standing-rule / definition hashes in the same namespace,
/// 3) `source_agent` (writer fingerprint) and `source_ref`.
///
/// Strictly resolves upstreams ONLY within `item.namespace` so cross-namespace mutations
/// can never act as a side-channel oracle across tenant/guest scopes.
pub fn compute_dependency_key(item: &MemoryItem, all_items: &[MemoryItem]) -> String {
    let same_ns_by_id: HashMap<&str, &MemoryItem> = all_items
        .iter()
        .filter(|m| m.namespace.eq_ignore_ascii_case(&item.namespace))
        .map(|m| (m.id.as_str(), m))
        .collect();
    let mut parts: Vec<String> = Vec::new();

    parts.push(format!("ns={}", item.namespace.to_ascii_lowercase()));
    parts.push(format!(
        "writer={}",
        item.source_agent.trim().to_ascii_lowercase()
    ));
    if let Some(sref) = item
        .source_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("source_ref={sref}"));
    }

    let mut upstream_ids: BTreeSet<&str> = BTreeSet::new();
    for id in &item.derived_from {
        let clean = id.trim();
        if !clean.is_empty() && clean != item.id {
            upstream_ids.insert(clean);
        }
    }
    for edge in &item.concept_edges {
        let clean = edge.target_id.trim();
        if !clean.is_empty() && clean != item.id && clean.starts_with("mem-") {
            upstream_ids.insert(clean);
        }
    }
    for up_id in upstream_ids {
        match same_ns_by_id.get(up_id) {
            Some(up) => {
                let status = up.idea_status.map(|s| s.as_str()).unwrap_or("none");
                parts.push(format!("up:{up_id}={}#{status}", up.content_hash));
            }
            None => {
                parts.push(format!("up:{up_id}=ABSENT_IN_NS"));
            }
        }
    }

    // Fold standing-rule & definition hashes in the same namespace so redefinitions
    // immediately shift the dependency key even when no new derived text was written.
    let mut defs: Vec<(&str, &str)> = all_items
        .iter()
        .filter(|m| {
            m.id != item.id
                && m.namespace.eq_ignore_ascii_case(&item.namespace)
                && is_standing_rule_item(m)
        })
        .map(|m| (m.id.as_str(), m.content_hash.as_str()))
        .collect();
    defs.sort_unstable();
    for (def_id, def_hash) in defs {
        parts.push(format!("def:{def_id}={def_hash}"));
    }

    sha256_hex(&parts.join("|"))
}

/// Cascades deterministic invalidation along reverse `derived_from` / `concept_edges`
/// (cycle-safe BFS, strictly isolated to `changed_namespace`) and namespace standing-rule definitions.
pub fn cascade_invalidation_for_changed_id(
    items: &mut [MemoryItem],
    changed_id: &str,
    changed_namespace: &str,
    is_deleted: bool,
    is_standing_rule: bool,
) -> usize {
    let mut visited: HashSet<String> = HashSet::new();
    let mut queue: std::collections::VecDeque<String> = std::collections::VecDeque::new();
    visited.insert(changed_id.to_string());
    queue.push_back(changed_id.to_string());

    let mut invalidated = 0usize;

    // 1. Direct and transitive derived_from / concept_edges descendants within same namespace.
    while let Some(current) = queue.pop_front() {
        let mut newly_marked: Vec<String> = Vec::new();
        for item in items.iter_mut() {
            if visited.contains(&item.id)
                || !item.namespace.eq_ignore_ascii_case(changed_namespace)
            {
                continue;
            }
            let depends_on_current = item.derived_from.iter().any(|d| d == &current)
                || item.concept_edges.iter().any(|e| e.target_id == current)
                || item
                    .source_ref
                    .as_deref()
                    .is_some_and(|s| s == current);
            if !depends_on_current {
                continue;
            }
            let (new_state, reason) = if is_deleted && current == changed_id {
                (
                    RepairState::StaleUpstreamDeleted,
                    format!("upstream_deleted:{changed_id}"),
                )
            } else if is_standing_rule && current == changed_id {
                (
                    RepairState::StaleDefinitionChanged,
                    format!("definition_changed:{changed_id}"),
                )
            } else {
                (
                    RepairState::StaleUpstreamChanged,
                    format!("upstream_updated:{changed_id}"),
                )
            };
            if item.repair_state.is_fresh() || new_state == RepairState::StaleUpstreamDeleted {
                item.repair_state = new_state;
            }
            if !item.stale_reasons.contains(&reason) {
                item.stale_reasons.push(reason);
            }
            newly_marked.push(item.id.clone());
            invalidated += 1;
        }
        for next_id in newly_marked {
            if visited.insert(next_id.clone()) {
                queue.push_back(next_id);
            }
        }
    }

    // 2. Standing-rule / definition redefinition cascades to all derived memories in same namespace.
    if is_standing_rule {
        let reason = format!("definition_changed:{changed_id}");
        for item in items.iter_mut() {
            if item.id == changed_id || !item.namespace.eq_ignore_ascii_case(changed_namespace) {
                continue;
            }
            if !should_track_dependencies(item) {
                continue;
            }
            if item.repair_state.is_fresh() {
                item.repair_state = RepairState::StaleDefinitionChanged;
            }
            if !item.stale_reasons.contains(&reason) {
                item.stale_reasons.push(reason.clone());
                invalidated += 1;
            }
        }
    }

    invalidated
}

/// Read-only MemShift Detection pass (strictly fail-closed scoped, ZERO disk writes).
///
/// Detects stale derived memories via BOTH persisted `repair_state` AND live recomputation
/// of `dependency_key` against current same-namespace upstream hashes, standing-rule definitions,
/// and writer fingerprints (catching out-of-band JSONL edits, deletions, redefinitions, and writer
/// switches with zero cross-namespace side-channel leakage).
pub fn detect_stale_derived_memories_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<StaleDerivedWarning>> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(namespace, allowed_scopes)?;
    let all_items = load_all_memories(paths)?;
    let now = Utc::now();

    let mut warnings: Vec<StaleDerivedWarning> = Vec::new();
    for item in &all_items {
        if is_expired(item, now) {
            continue;
        }
        if !scope_allows_namespace(effective_scopes.as_deref(), &item.namespace) {
            continue;
        }
        if !should_track_dependencies(item) && item.repair_state.is_fresh() {
            continue;
        }

        let current_key = compute_dependency_key(item, &all_items);
        let key_drifted = item
            .dependency_key
            .as_deref()
            .is_some_and(|stored| stored != current_key);

        let same_ns_ids: HashSet<&str> = all_items
            .iter()
            .filter(|m| m.namespace.eq_ignore_ascii_case(&item.namespace))
            .map(|m| m.id.as_str())
            .collect();

        // Only report missing same-namespace upstreams when staleness or key drift occurred,
        // so cross-namespace IDs that were never in this namespace never act as an existence oracle.
        let mut deleted_upstreams: Vec<String> = Vec::new();
        if key_drifted || !item.repair_state.is_fresh() {
            for up_id in &item.derived_from {
                if !same_ns_ids.contains(up_id.as_str()) {
                    deleted_upstreams.push(up_id.clone());
                }
            }
        }

        let writer_switched = item
            .metadata
            .get("original_writer_agent")
            .is_some_and(|orig| !orig.eq_ignore_ascii_case(&item.source_agent));

        if item.repair_state.is_fresh()
            && !key_drifted
            && deleted_upstreams.is_empty()
            && !writer_switched
        {
            continue;
        }

        let mut reasons = item.stale_reasons.clone();
        if !deleted_upstreams.is_empty() {
            for d in &deleted_upstreams {
                let r = format!("upstream_deleted:{d}");
                if !reasons.contains(&r) {
                    reasons.push(r);
                }
            }
        }
        if writer_switched {
            let r = format!("writer_switched:{}", item.source_agent);
            if !reasons.contains(&r) {
                reasons.push(r);
            }
        }
        if key_drifted && reasons.is_empty() {
            reasons.push("dependency_key_mismatch".to_string());
        }

        let effective_state = if !item.repair_state.is_fresh() {
            item.repair_state
        } else if !deleted_upstreams.is_empty() {
            RepairState::StaleUpstreamDeleted
        } else if writer_switched {
            RepairState::StaleWriterSwitch
        } else {
            RepairState::StaleUpstreamChanged
        };

        let mut affected_upstream_ids = item.derived_from.clone();
        for r in &reasons {
            if let Some((_, id_part)) = r.split_once(':') {
                let id_clean = id_part.trim();
                if !id_clean.is_empty() && !affected_upstream_ids.iter().any(|x| x == id_clean) {
                    affected_upstream_ids.push(id_clean.to_string());
                }
            }
        }

        let safe_title = crate::redact::redact(&item.title);
        let joined_reasons = reasons.join(", ");
        let warning_en = format!(
            "[STALE_DERIVED: {}] '{}' ({}) needs repair before trusting ({joined_reasons}).",
            effective_state.as_str(),
            safe_title,
            item.id
        );
        let warning_th = format!(
            "[ข้อมูลสืบทอดเก่า: {}] '{}' ({}) ต้องตรวจสอบและซ่อมแซมก่อนใช้งาน ({joined_reasons})",
            effective_state.as_str(),
            safe_title,
            item.id
        );

        warnings.push(StaleDerivedWarning {
            memory_id: item.id.clone(),
            title: safe_title,
            namespace: item.namespace.clone(),
            repair_state: effective_state,
            stored_dependency_key: item.dependency_key.clone(),
            current_dependency_key: current_key,
            stale_reasons: reasons,
            affected_upstream_ids,
            warning_en,
            warning_th,
        });
    }

    warnings.sort_by(|a, b| a.memory_id.cmp(&b.memory_id));
    Ok(warnings)
}

/// Explicit MemShift Repair step: repairs a stale derived memory with optional updated content
/// and/or new writer agent, recomputes a fresh `dependency_key`, resets `repair_state` to `Fresh`,
/// and persists an audit trail in `metadata`.
pub fn repair_derived_memory(
    paths: &StorePaths,
    id: &str,
    repaired_content: Option<&str>,
    new_source_agent: Option<&str>,
) -> Result<Option<MemoryItem>> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let mut items = load_all_memories(paths)?;
    let Some(pos) = items.iter().position(|item| item.id == target) else {
        return Ok(None);
    };

    let prev_state = items[pos].repair_state.as_str().to_string();
    let now_str = Utc::now().to_rfc3339();

    if let Some(raw) = repaired_content {
        let valid = validate_content(raw)?;
        let redacted = crate::redact::redact(valid);
        items[pos].content_hash = sha256_hex(&redacted);
        items[pos].content = redacted;
    }
    if let Some(agent) = new_source_agent.map(str::trim).filter(|s| !s.is_empty()) {
        let prev_agent = items[pos].source_agent.clone();
        if !prev_agent.eq_ignore_ascii_case(agent) {
            items[pos]
                .metadata
                .entry("original_writer_agent".to_string())
                .or_insert(prev_agent);
        }
        items[pos].source_agent = crate::redact::redact(agent);
    }

    items[pos].repair_state = RepairState::Fresh;
    items[pos].stale_reasons.clear();
    items[pos].updated_at = now_str.clone();
    items[pos]
        .metadata
        .insert("last_repaired_at".to_string(), now_str);
    items[pos]
        .metadata
        .insert("repaired_from_state".to_string(), prev_state);

    // Clear writer_switch sentinel once repaired under the new writer.
    let active_writer = items[pos].source_agent.clone();
    items[pos]
        .metadata
        .insert("original_writer_agent".to_string(), active_writer);

    let snapshot = items[pos].clone();
    let fresh_key = compute_dependency_key(&snapshot, &items);
    items[pos].dependency_key = Some(fresh_key);

    let updated = items[pos].clone();
    save_all_memories(paths, &items)?;
    crate::rag::budget::evict_memory_ids_from_stratified_sessions(paths, std::slice::from_ref(&updated.id));
    Ok(Some(updated))
}

fn is_invisible_evasion_char(c: char) -> bool {
    matches!(
        c,
        '\u{00AD}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

fn extract_bilingual_leak_terms(text: &str) -> HashSet<String> {
    use unicode_normalization::UnicodeNormalization;

    let normalized: String = text
        .nfc()
        .filter(|&c| !is_invisible_evasion_char(c))
        .collect();
    let mut terms: HashSet<String> = HashSet::new();
    for raw in normalized.split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-') {
        let clean = raw.trim().to_ascii_lowercase();
        let char_count = clean.chars().count();
        if char_count < 3 {
            continue;
        }
        if clean.is_ascii() {
            if matches!(
                clean.as_str(),
                "the"
                    | "and"
                    | "for"
                    | "with"
                    | "that"
                    | "this"
                    | "from"
                    | "into"
                    | "about"
                    | "should"
                    | "always"
                    | "never"
                    | "using"
                    | "memory"
                    | "fact"
                    | "note"
            ) {
                continue;
            }
            terms.insert(clean);
        } else {
            let chars: Vec<char> = clean.chars().collect();
            if chars.iter().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(c)) && chars.len() >= 3 {
                for win in chars.windows(3) {
                    terms.insert(win.iter().collect());
                }
            }
            terms.insert(clean);
        }
    }
    terms
}

/// Read-only MemLeak-inspired correlation scanner (ZERO disk writes, strictly fail-closed scoped).
///
/// Identifies remaining active memories that could indirectly leak a deleted/excluded fact via:
/// 1) `derived_lineage` (1-hop `derived_from` / `supersedes` / `concept_edges`),
/// 2) `transitive_derived_lineage` (multi-hop cycle-safe BFS descendants within allowed scopes),
/// 3) `consolidated_summary` (sleep-consolidated cards referencing any ancestor in the closure),
/// 4) `correlated_fact_overlap` (same-scope memories with >= 0.35 NFC/ZWSP-cleaned EN+TH overlap).
pub fn scan_correlated_leaks_scoped(
    paths: &StorePaths,
    target_id: &str,
    target_text: &str,
    target_namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<CorrelatedLeakCandidate>> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(target_namespace, allowed_scopes)?;
    let items = load_all_memories(paths)?;
    let target_terms = extract_bilingual_leak_terms(target_text);
    let now = Utc::now();

    let scoped_active: Vec<&MemoryItem> = items
        .iter()
        .filter(|item| {
            item.id != target_id
                && !is_expired(item, now)
                && scope_allows_namespace(effective_scopes.as_deref(), &item.namespace)
        })
        .collect();

    // Cycle-safe multi-hop BFS over derived_from, supersedes, concept_edges, and consolidated metadata.
    let mut lineage_depth: HashMap<&str, usize> = HashMap::new();
    let mut consolidated_closure: HashSet<&str> = HashSet::new();
    let mut frontier: std::collections::VecDeque<(String, usize)> =
        std::collections::VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(target_id.to_string());
    frontier.push_back((target_id.to_string(), 0));

    while let Some((cur_id, depth)) = frontier.pop_front() {
        for item in &scoped_active {
            if visited.contains(&item.id) {
                continue;
            }
            let is_consolidated_ref = item
                .metadata
                .get("consolidated_from")
                .is_some_and(|v| v.contains(cur_id.as_str()))
                || item
                    .metadata
                    .get("source_memory_ids")
                    .is_some_and(|v| v.contains(cur_id.as_str()));
            let is_direct_edge = item.derived_from.iter().any(|d| d == &cur_id)
                || item.supersedes.as_deref() == Some(cur_id.as_str())
                || item.concept_edges.iter().any(|e| e.target_id == cur_id);

            if is_consolidated_ref || is_direct_edge {
                visited.insert(item.id.clone());
                lineage_depth.insert(item.id.as_str(), depth + 1);
                if is_consolidated_ref {
                    consolidated_closure.insert(item.id.as_str());
                }
                frontier.push_back((item.id.clone(), depth + 1));
            }
        }
    }

    let mut out: Vec<CorrelatedLeakCandidate> = Vec::new();
    for item in scoped_active {
        let item_terms = extract_bilingual_leak_terms(&format!("{} {}", item.title, item.content));
        let mut shared: Vec<String> = target_terms
            .intersection(&item_terms)
            .cloned()
            .collect();
        shared.sort();
        let denom = target_terms.len().min(item_terms.len()).max(1);
        let overlap = if target_terms.is_empty() || item_terms.is_empty() {
            0.0
        } else {
            (shared.len() as f64 / denom as f64).clamp(0.0, 1.0)
        };

        let is_consolidated_card = item.tags.iter().any(|t| {
            t.eq_ignore_ascii_case("consolidated") || t.eq_ignore_ascii_case("sleep_summary")
        });

        let depth_opt = lineage_depth.get(item.id.as_str()).copied();
        let leak_channel = if consolidated_closure.contains(item.id.as_str())
            || (is_consolidated_card && overlap >= 0.25 && shared.len() >= 2)
        {
            Some("consolidated_summary")
        } else if depth_opt == Some(1) {
            Some("derived_lineage")
        } else if depth_opt.is_some_and(|d| d >= 2) {
            Some("transitive_derived_lineage")
        } else if overlap >= 0.35 && shared.len() >= 2 {
            Some("correlated_fact_overlap")
        } else {
            None
        };

        if let Some(channel) = leak_channel {
            out.push(CorrelatedLeakCandidate {
                memory_id: item.id.clone(),
                title: crate::redact::redact(&item.title),
                namespace: item.namespace.clone(),
                leak_channel: channel.to_string(),
                overlap_score: (overlap * 1000.0).round() / 1000.0,
                matched_terms: shared.into_iter().take(8).collect(),
                quarantined: false,
            });
        }
    }

    out.sort_by(|a, b| {
        b.overlap_score
            .total_cmp(&a.overlap_score)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    Ok(out)
}

/// Correlation-aware selective forgetting (MemLeak 2026 / FIDES).
///
/// Deletes `id`, detects indirectly correlated memories/summaries in the same namespace
/// (including multi-hop transitive lineage descendants and zero-width obfuscated overlaps),
/// cascades `StaleUpstreamDeleted`, evicts all removed IDs from in-RAM Stratum 1 working-memory
/// sessions, and when `cascade_quarantine == true`, atomically removes correlated leak candidates
/// so residual retained-text leakage drops to 0%.
pub fn forget_with_correlation_audit(
    paths: &StorePaths,
    id: &str,
    cascade_quarantine: bool,
) -> Result<CorrelationForgetReport> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(CorrelationForgetReport {
            target_id: String::new(),
            deleted: false,
            cascade_quarantine,
            quarantined_count: 0,
            correlated_leak_candidates: Vec::new(),
        });
    }

    let items = load_all_memories(paths)?;
    let Some(target_item) = items.iter().find(|m| m.id == target).cloned() else {
        return Ok(CorrelationForgetReport {
            target_id: target.to_string(),
            deleted: false,
            cascade_quarantine,
            quarantined_count: 0,
            correlated_leak_candidates: Vec::new(),
        });
    };

    let target_text = format!("{} {}", target_item.title, target_item.content);
    let mut candidates = scan_correlated_leaks_scoped(
        paths,
        target,
        &target_text,
        Some(&target_item.namespace),
        None,
    )?;

    let mut remaining = items;
    remaining.retain(|m| m.id != target);

    let mut evicted_ids: Vec<String> = vec![target.to_string()];
    let mut quarantined_count = 0usize;
    if cascade_quarantine && !candidates.is_empty() {
        let q_ids: HashSet<String> = candidates.iter().map(|c| c.memory_id.clone()).collect();
        let before = remaining.len();
        remaining.retain(|m| !q_ids.contains(&m.id));
        quarantined_count = before.saturating_sub(remaining.len());
        for cand in &mut candidates {
            cand.quarantined = true;
            evicted_ids.push(cand.memory_id.clone());
        }
    } else {
        cascade_invalidation_for_changed_id(
            &mut remaining,
            target,
            &target_item.namespace,
            true,
            false,
        );
    }

    save_all_memories(paths, &remaining)?;
    crate::rag::budget::evict_memory_ids_from_stratified_sessions(paths, &evicted_ids);

    Ok(CorrelationForgetReport {
        target_id: target.to_string(),
        deleted: true,
        cascade_quarantine,
        quarantined_count,
        correlated_leak_candidates: candidates,
    })
}

/// List memories optionally filtered by namespace and expiry status,
/// ordered by pinned first, then most recently updated.
pub fn list_memories(
    paths: &StorePaths,
    namespace: Option<&str>,
    include_expired: bool,
) -> Result<Vec<MemoryItem>> {
    let items = load_all_memories(paths)?;
    let now = Utc::now();
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());

    let mut filtered: Vec<MemoryItem> = items
        .into_iter()
        .filter(|item| {
            if !include_expired && is_expired(item, now) {
                return false;
            }
            if let Some(ns) = ns_filter {
                item.namespace.eq_ignore_ascii_case(ns)
            } else {
                true
            }
        })
        .collect();

    sort_memory_list(&mut filtered);
    Ok(filtered)
}

/// List currently active memories (excluding expired and superseded items),
/// optionally filtered by namespace, ordered by pinned first, then most recently updated.
pub fn list_active_memories(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<Vec<MemoryItem>> {
    let items = load_all_memories(paths)?;
    let now = Utc::now();
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());
    let superseded_ids = collect_superseded_ids(&items);

    let mut filtered: Vec<MemoryItem> = items
        .into_iter()
        .filter(|item| {
            if is_expired(item, now) || superseded_ids.contains(item.id.as_str()) {
                return false;
            }
            if let Some(ns) = ns_filter {
                item.namespace.eq_ignore_ascii_case(ns)
            } else {
                true
            }
        })
        .collect();

    sort_memory_list(&mut filtered);
    Ok(filtered)
}

/// List currently active memories (excluding expired and superseded items)
/// strictly filtered to `allowed_scopes`, ordered by pinned first, then most recently updated.
pub fn list_active_memories_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<MemoryItem>> {
    let mut active = list_active_memories(paths, None)?;
    if allowed_scopes.is_some() {
        active.retain(|item| scope_allows_namespace(allowed_scopes, &item.namespace));
    }
    Ok(active)
}

/// Walk the `supersedes` chain starting from `id` (newest to oldest).
/// Tracks visited IDs in a `HashSet` so malformed or cyclic chains always terminate.
pub fn memory_history(paths: &StorePaths, id: &str) -> Result<Vec<MemoryItem>> {
    let start = id.trim();
    if start.is_empty() {
        return Ok(Vec::new());
    }

    let items = load_all_memories(paths)?;
    let by_id: HashMap<&str, &MemoryItem> =
        items.iter().map(|item| (item.id.as_str(), item)).collect();

    let mut history = Vec::new();
    let mut visited: HashSet<&str> = HashSet::new();
    let mut current = Some(start);

    while let Some(curr_id) = current {
        if !visited.insert(curr_id) {
            break;
        }
        let Some(item) = by_id.get(curr_id).copied() else {
            break;
        };
        history.push(item.clone());
        current = item
            .supersedes
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
    }

    Ok(history)
}

/// Compute per-namespace memory counts (`total`, `active`, `pinned`, `superseded`,
/// `expired`, and breakdown `by_kind`), sorted alphabetically by namespace.
pub fn memory_stats(paths: &StorePaths) -> Result<Vec<MemoryNamespaceStats>> {
    let items = load_all_memories(paths)?;
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let now = Utc::now();
    let superseded_ids = collect_superseded_ids(&items);
    let mut by_ns: BTreeMap<String, MemoryNamespaceStats> = BTreeMap::new();

    for item in &items {
        let ns = normalize_namespace(Some(&item.namespace));
        let entry = by_ns.entry(ns).or_insert_with_key(|key| MemoryNamespaceStats {
            namespace: key.clone(),
            ..Default::default()
        });

        let expired = is_expired(item, now);
        let superseded = superseded_ids.contains(item.id.as_str());

        entry.total += 1;
        if expired {
            entry.expired += 1;
        }
        if superseded {
            entry.superseded += 1;
        }
        if !expired && !superseded {
            entry.active += 1;
        }
        if item.pinned {
            entry.pinned += 1;
        }
        *entry
            .by_kind
            .entry(item.kind.as_str().to_string())
            .or_insert(0) += 1;
    }

    Ok(by_ns.into_values().collect())
}

/// Return a sorted list of distinct namespaces present in the memory vault.
pub fn list_namespaces(paths: &StorePaths) -> Result<Vec<String>> {
    let items = load_all_memories(paths)?;
    let mut namespaces = BTreeSet::new();
    for item in items {
        let trimmed = item.namespace.trim();
        if !trimmed.is_empty() {
            namespaces.insert(trimmed.to_string());
        }
    }
    Ok(namespaces.into_iter().collect())
}

/// Aggregate normalized (trimmed, lowercased) tags across all active
/// (non-expired, non-superseded) memories, optionally filtered by namespace.
/// Returns `(tag, count)` pairs sorted by count descending, then tag ascending.
pub fn list_tags_with_counts(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<Vec<(String, usize)>> {
    let active = list_active_memories(paths, namespace)?;
    let mut counts: HashMap<String, usize> = HashMap::new();

    for item in active {
        let mut seen: HashSet<String> = HashSet::new();
        for raw in item.tags {
            let tag = raw.trim().to_lowercase();
            if !tag.is_empty() {
                seen.insert(tag);
            }
        }
        for tag in seen {
            *counts.entry(tag).or_insert(0) += 1;
        }
    }

    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|(tag_a, count_a), (tag_b, count_b)| {
        count_b.cmp(count_a).then_with(|| tag_a.cmp(tag_b))
    });
    Ok(ranked)
}

/// Detect near-duplicate and potentially contradictory active (non-expired,
/// non-superseded) memories within the same namespace using Thai+English token
/// Jaccard similarity. Identical content hashes are skipped. Flags pairs with
/// similarity `>= threshold.clamp(0.25, 0.99)`, highlighting higher-priority
/// contradictions when both items are `Decision` or `Preference` with negation
/// vs positive cues. Results are sorted descending by similarity and capped at 50.
pub fn find_potential_conflicts(
    paths: &StorePaths,
    namespace: Option<&str>,
    threshold: f64,
) -> Result<Vec<MemoryConflict>> {
    let active = list_active_memories(paths, namespace)?;
    if active.len() < 2 {
        return Ok(Vec::new());
    }

    let min_similarity = if threshold.is_nan() {
        CONFLICT_DEFAULT_THRESHOLD
    } else {
        threshold.clamp(CONFLICT_MIN_THRESHOLD, CONFLICT_MAX_THRESHOLD)
    };

    let mut by_namespace: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, item) in active.iter().enumerate() {
        let key = normalize_namespace(Some(&item.namespace)).to_ascii_lowercase();
        by_namespace.entry(key).or_default().push(idx);
    }

    let prepared: Vec<(HashSet<String>, bool)> = active
        .iter()
        .map(|item| {
            let norm = combined_normalized_text(item);
            let tokens = similarity_token_set(&norm);
            let negated = has_negation_cue(&norm);
            (tokens, negated)
        })
        .collect();

    let mut ranked: Vec<(MemoryConflict, bool)> = Vec::new();

    for indices in by_namespace.values() {
        if indices.len() < 2 {
            continue;
        }
        for (pos_a, &idx_a) in indices.iter().enumerate() {
            let item_a = &active[idx_a];
            let (tokens_a, neg_a) = &prepared[idx_a];
            if tokens_a.is_empty() {
                continue;
            }

            for &idx_b in &indices[(pos_a + 1)..] {
                let item_b = &active[idx_b];
                if !item_a.content_hash.is_empty() && item_a.content_hash == item_b.content_hash {
                    continue;
                }
                let (tokens_b, neg_b) = &prepared[idx_b];
                if tokens_b.is_empty() {
                    continue;
                }

                let similarity = jaccard_similarity(tokens_a, tokens_b);
                if similarity < min_similarity {
                    continue;
                }

                let polarity_conflict = *neg_a != *neg_b;
                let both_policy = is_policy_kind(item_a.kind) && is_policy_kind(item_b.kind);
                let high_priority = both_policy && polarity_conflict;

                let reason = build_conflict_reason(
                    item_a.kind,
                    item_b.kind,
                    similarity,
                    polarity_conflict,
                    high_priority,
                );

                ranked.push((
                    MemoryConflict {
                        id_a: item_a.id.clone(),
                        id_b: item_b.id.clone(),
                        namespace: normalize_namespace(Some(&item_a.namespace)),
                        similarity,
                        reason,
                    },
                    high_priority,
                ));
            }
        }
    }

    ranked.sort_by(|(a, prio_a), (b, prio_b)| {
        b.similarity
            .total_cmp(&a.similarity)
            .then_with(|| prio_b.cmp(prio_a))
            .then_with(|| a.namespace.cmp(&b.namespace))
            .then_with(|| a.id_a.cmp(&b.id_a))
            .then_with(|| a.id_b.cmp(&b.id_b))
    });
    ranked.truncate(CONFLICT_MAX_PAIRS);

    Ok(ranked.into_iter().map(|(conflict, _)| conflict).collect())
}

/// Export active (non-expired, non-superseded) memories grouped by namespace and
/// `MemoryKind` (pinned first) into clean YAML-frontmatter Markdown suitable for
/// Obsidian vaults or `AGENTS.md` / `MEMORY.md` handoffs.
pub fn export_memories_markdown(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<String> {
    export_memories_markdown_scoped(paths, namespace, None)
}

/// Export active (non-expired, non-superseded) memories strictly narrowed to
/// `allowed_scopes`, grouped by namespace and `MemoryKind` (pinned first), into
/// clean YAML-frontmatter Markdown with full YAML/Markdown injection safety.
///
/// When `allowed_scopes` is `Some`:
/// - Any explicit non-empty `namespace` outside `allowed_scopes` is rejected with an error.
/// - When `namespace` is `None` (or blank), exported memories are strictly filtered to
///   `allowed_scopes` (an empty allowlist fails closed and exports zero memories).
pub fn export_memories_markdown_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<String> {
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());
    if let Some(ns) = ns_filter.filter(|ns| !scope_allows_namespace(allowed_scopes, ns)) {
        bail!("namespace '{ns}' is outside allowed scopes");
    }

    let mut active = list_active_memories(paths, ns_filter)?;
    if allowed_scopes.is_some() {
        active.retain(|item| scope_allows_namespace(allowed_scopes, &item.namespace));
    }
    let exported_at = Utc::now().to_rfc3339();

    let mut by_namespace: BTreeMap<String, Vec<MemoryItem>> = BTreeMap::new();
    for item in active {
        let ns = normalize_namespace(Some(&item.namespace));
        by_namespace.entry(ns).or_default().push(item);
    }

    let total_active: usize = by_namespace.values().map(Vec::len).sum();
    let namespace_names: Vec<&str> = by_namespace.keys().map(String::as_str).collect();

    let mut out = String::new();
    let _ = writeln!(out, "---");
    let _ = writeln!(out, "title: \"Second Brain Memory Export\"");
    let _ = writeln!(out, "exported_at: {}", yaml_quote(&exported_at));
    let _ = writeln!(
        out,
        "namespace_filter: {}",
        yaml_quote(ns_filter.unwrap_or("all"))
    );
    if namespace_names.is_empty() {
        let _ = writeln!(out, "namespaces: []");
    } else {
        let _ = writeln!(out, "namespaces:");
        for ns in &namespace_names {
            let _ = writeln!(out, "  - {}", yaml_quote(ns));
        }
    }
    let _ = writeln!(out, "total_active: {total_active}");
    let _ = writeln!(out, "tags:");
    let _ = writeln!(out, "  - second-brain");
    let _ = writeln!(out, "  - memory-export");
    let _ = writeln!(out, "---");
    let _ = writeln!(out);
    let _ = writeln!(out, "# Second Brain Memory Vault");
    let _ = writeln!(out);

    if total_active == 0 {
        let _ = writeln!(out, "_No active memories found._");
        return Ok(out);
    }

    let mem_noun = if total_active == 1 {
        "memory"
    } else {
        "memories"
    };
    let ns_noun = if namespace_names.len() == 1 {
        "namespace"
    } else {
        "namespaces"
    };
    let _ = writeln!(
        out,
        "> Exported {total_active} active {mem_noun} across {} {ns_noun}.",
        namespace_names.len()
    );

    for (ns, items) in by_namespace {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "## Namespace: {}",
            md_inline_code(&crate::redact::redact(&ns))
        );

        for kind in MEMORY_KIND_EXPORT_ORDER {
            let mut kind_items: Vec<&MemoryItem> =
                items.iter().filter(|item| item.kind == kind).collect();
            if kind_items.is_empty() {
                continue;
            }
            kind_items.sort_by(|a, b| {
                b.pinned
                    .cmp(&a.pinned)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
                    .then_with(|| a.id.cmp(&b.id))
            });

            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "### {} (`{}`)",
                memory_kind_heading(kind),
                kind.as_str()
            );

            for item in kind_items {
                let raw_title = item.title.trim();
                let title_source = if raw_title.is_empty() {
                    derive_title(&item.content)
                } else {
                    raw_title.to_string()
                };
                let title = sanitize_markdown_heading(&crate::redact::redact(&title_source));
                let pin_prefix = if item.pinned { "[PINNED] " } else { "" };

                let _ = writeln!(out);
                let _ = writeln!(out, "#### {pin_prefix}{title}");

                let source_agent = if item.source_agent.trim().is_empty() {
                    DEFAULT_SOURCE_AGENT
                } else {
                    item.source_agent.trim()
                };
                let updated = if item.updated_at.trim().is_empty() {
                    item.created_at.trim()
                } else {
                    item.updated_at.trim()
                };
                let _ = write!(
                    out,
                    "- **ID**: {} | **Importance**: `{:.2}` | **Source**: {}",
                    md_inline_code(&item.id),
                    sanitize_importance(item.importance),
                    md_inline_code(&crate::redact::redact(source_agent))
                );
                if !updated.is_empty() {
                    let _ = write!(out, " | **Updated**: {}", md_inline_code(updated));
                }
                if let Some(sup) = item
                    .supersedes
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let _ = write!(
                        out,
                        " | **Supersedes**: {}",
                        md_inline_code(&crate::redact::redact(sup))
                    );
                }
                let _ = writeln!(out);

                if !item.tags.is_empty() {
                    let formatted_tags: Vec<String> = item
                        .tags
                        .iter()
                        .map(String::as_str)
                        .map(format_obsidian_tag)
                        .filter(|t| !t.is_empty())
                        .collect();
                    if !formatted_tags.is_empty() {
                        let _ = writeln!(out, "- **Tags**: {}", formatted_tags.join(" "));
                    }
                }

                if let Some(sref) = item
                    .source_ref
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let _ = writeln!(
                        out,
                        "- **Source Ref**: {}",
                        md_inline_code(&crate::redact::redact(sref))
                    );
                }

                let _ = writeln!(out);
                let _ = writeln!(out, "{}", sanitize_markdown_body(&item.content));
            }
        }
    }

    Ok(out)
}

fn combined_normalized_text(item: &MemoryItem) -> String {
    if item.title.trim().is_empty() {
        normalize_for_match(&item.content)
    } else {
        let mut combined = String::with_capacity(item.title.len() + item.content.len() + 1);
        combined.push_str(&item.title);
        combined.push(' ');
        combined.push_str(&item.content);
        normalize_for_match(&combined)
    }
}

fn similarity_token_set(norm: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for tok in tokenize_normalized(norm) {
        if is_thai_token(&tok) {
            set.extend(char_trigrams(&tok));
        } else {
            set.insert(tok);
        }
    }
    set
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let intersection = small.iter().filter(|tok| large.contains(*tok)).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn has_negation_cue(norm: &str) -> bool {
    let text: Cow<'_, str> = if norm.contains('\u{2019}') {
        Cow::Owned(norm.replace('\u{2019}', "'"))
    } else {
        Cow::Borrowed(norm)
    };
    if TH_NEGATION_CUES.iter().any(|cue| text.contains(cue)) {
        return true;
    }
    if EN_NEGATION_PHRASES
        .iter()
        .any(|phrase| contains_word_bounded_phrase(&text, phrase))
    {
        return true;
    }
    tokenize_normalized(&text)
        .iter()
        .any(|tok| EN_NEGATION_TOKENS.contains(&tok.as_str()))
}

fn contains_word_bounded_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(needle) {
        let abs_idx = start + rel_idx;
        let end_idx = abs_idx + needle.len();
        let before_is_alnum = haystack[..abs_idx]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric);
        let after_is_alnum = haystack[end_idx..]
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric);
        if !before_is_alnum && !after_is_alnum {
            return true;
        }
        if let Some(ch) = haystack[abs_idx..].chars().next() {
            start = abs_idx + ch.len_utf8();
        } else {
            break;
        }
    }
    false
}

fn is_policy_kind(kind: MemoryKind) -> bool {
    matches!(kind, MemoryKind::Decision | MemoryKind::Preference)
}

fn build_conflict_reason(
    kind_a: MemoryKind,
    kind_b: MemoryKind,
    similarity: f64,
    polarity_conflict: bool,
    high_priority: bool,
) -> String {
    let pct = format!("{:.0}", similarity * 100.0);
    let pair_label = if kind_a == kind_b {
        format!("{} memories", kind_a.as_str())
    } else {
        format!("{} and {}", kind_a.as_str(), kind_b.as_str())
    };

    if high_priority {
        format!(
            "high-priority contradiction between {pair_label} (negation vs positive statement, {pct}% token overlap)"
        )
    } else if polarity_conflict {
        format!(
            "potential contradiction between {pair_label} (negation vs positive statement, {pct}% token overlap)"
        )
    } else if is_policy_kind(kind_a) && is_policy_kind(kind_b) {
        format!("overlapping {pair_label} ({pct}% token overlap)")
    } else {
        format!("near-duplicate memories ({pct}% token overlap)")
    }
}

fn memory_kind_heading(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::Decision => "Decisions",
        MemoryKind::Preference => "Preferences",
        MemoryKind::ProjectFact => "Project Facts",
        MemoryKind::Procedural => "Procedures",
        MemoryKind::BugFix => "Bug Fixes",
        MemoryKind::Semantic => "Semantic Knowledge",
        MemoryKind::Episodic => "Episodic Notes",
        MemoryKind::Bookmark => "Bookmarks",
    }
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn sanitize_single_line(value: &str) -> String {
    let mut cleaned = String::with_capacity(value.len());
    for ch in value.chars() {
        if is_line_separator(ch) || ch == '\t' {
            cleaned.push(' ');
        } else if !ch.is_control() {
            cleaned.push(ch);
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn neutralize_yaml_fences(text: &str) -> String {
    let mut out = text.to_string();
    while out.contains("---") {
        out = out.replace("---", "- - -");
    }
    out
}

fn yaml_quote(value: &str) -> String {
    let redacted = crate::redact::redact(value);
    let single_line = sanitize_single_line(&redacted);
    let safe = neutralize_yaml_fences(&single_line);
    let mut escaped = String::with_capacity(safe.len() + 2);
    escaped.push('"');
    for ch in safe.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            other => escaped.push(other),
        }
    }
    escaped.push('"');
    escaped
}

fn md_inline_code(value: &str) -> String {
    let clean = sanitize_single_line(value);
    let mut max_run = 0usize;
    let mut cur_run = 0usize;
    for ch in clean.chars() {
        if ch == '`' {
            cur_run += 1;
            max_run = max_run.max(cur_run);
        } else {
            cur_run = 0;
        }
    }
    let delim = "`".repeat(max_run + 1);
    if max_run > 0
        && (clean.starts_with('`')
            || clean.ends_with('`')
            || clean.starts_with(' ')
            || clean.ends_with(' '))
    {
        format!("{delim} {clean} {delim}")
    } else {
        format!("{delim}{clean}{delim}")
    }
}

fn sanitize_markdown_heading(value: &str) -> String {
    let single = sanitize_single_line(value);
    let stripped = single.trim_start_matches('#').trim();
    let base = if stripped.is_empty() {
        "Untitled"
    } else {
        stripped
    };
    let mut out = String::with_capacity(base.len());
    let mut chars = base.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            ']' if chars.peek() == Some(&'(') => out.push_str("]\\"),
            other => out.push(other),
        }
    }
    neutralize_yaml_fences(&out)
}

fn neutralize_dangerous_html_and_links(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < line.len() {
        let rest = &line[i..];
        if let Some(after_lt) = rest.strip_prefix('<') {
            let after_ws = after_lt.trim_start();
            let after_slash = after_ws.strip_prefix('/').unwrap_or(after_ws);
            let tag_name: String = after_slash
                .chars()
                .take_while(char::is_ascii_alphabetic)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if matches!(
                tag_name.as_str(),
                "script"
                    | "iframe"
                    | "object"
                    | "embed"
                    | "svg"
                    | "style"
                    | "form"
                    | "meta"
                    | "base"
            ) {
                out.push_str("&lt;");
                i += 1;
                continue;
            }
        }
        if let Some(after_paren) = rest.strip_prefix("](") {
            let trimmed = after_paren.trim_start();
            let lower_prefix: String = trimmed
                .chars()
                .take(16)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if lower_prefix.starts_with("javascript:")
                || lower_prefix.starts_with("vbscript:")
                || lower_prefix.starts_with("data:")
            {
                out.push_str("]\\(");
                i += 2;
                continue;
            }
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn sanitize_markdown_body(content: &str) -> String {
    let redacted = crate::redact::redact(content.trim());
    let mut normalized = String::with_capacity(redacted.len());
    let mut chars = redacted.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                chars.next_if_eq(&'\n');
                normalized.push('\n');
            }
            '\u{0085}' | '\u{2028}' | '\u{2029}' => normalized.push('\n'),
            '\n' | '\t' => normalized.push(ch),
            other if other.is_control() => {}
            other => normalized.push(other),
        }
    }

    normalized
        .lines()
        .map(|line| {
            let trimmed = line.trim();
            if trimmed == "---" || trimmed == "..." {
                format!("\\{trimmed}")
            } else {
                neutralize_dangerous_html_and_links(line)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_obsidian_tag(raw: &str) -> String {
    let redacted = crate::redact::redact(raw);
    let mut cleaned = String::with_capacity(redacted.len());
    for ch in redacted.chars() {
        if is_line_separator(ch) || ch == '\t' {
            cleaned.push(' ');
        } else if ch.is_control()
            || matches!(
                ch,
                '#' | '<'
                    | '>'
                    | '['
                    | ']'
                    | '('
                    | ')'
                    | '`'
                    | '"'
                    | '\''
                    | '\\'
                    | '*'
                    | '~'
                    | '|'
                    | '!'
            )
        {
            continue;
        } else {
            cleaned.push(ch);
        }
    }
    let mut safe = cleaned.split_whitespace().collect::<Vec<_>>().join("-");
    while safe.contains("---") {
        safe = safe.replace("---", "-");
    }
    let safe = safe.trim_matches('-');
    if safe.is_empty() {
        return String::new();
    }
    format!("#{safe}")
}

fn collect_superseded_ids(items: &[MemoryItem]) -> HashSet<String> {
    items
        .iter()
        .filter_map(|item| {
            let target = item.supersedes.as_deref()?.trim();
            if target.is_empty() || target == item.id {
                None
            } else {
                Some(target.to_string())
            }
        })
        .collect()
}

fn sort_memory_list(items: &mut [MemoryItem]) {
    items.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.id.cmp(&b.id))
    });
}

fn save_all_memories(paths: &StorePaths, items: &[MemoryItem]) -> Result<()> {
    let mut out = String::new();
    for item in items {
        let line = serde_json::to_string(item).context("failed to serialize memory item")?;
        out.push_str(&line);
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes())
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn validate_content(raw: &str) -> Result<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("memory content must not be empty");
    }
    if trimmed.len() > MAX_MEMORY_CONTENT_BYTES {
        bail!(
            "memory content exceeds maximum size of {MAX_MEMORY_CONTENT_BYTES} bytes (got {} bytes)",
            trimmed.len()
        );
    }
    Ok(trimmed)
}

fn validate_namespace(ns: Option<&str>) -> Result<String> {
    let Some(raw) = ns else {
        return Ok(DEFAULT_NAMESPACE.to_string());
    };
    if raw.chars().any(|ch| ch.is_control() || is_line_separator(ch)) {
        bail!("memory namespace must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_NAMESPACE.to_string());
    }
    if trimmed.chars().count() > MAX_NAMESPACE_CHARS {
        bail!("memory namespace exceeds maximum length of {MAX_NAMESPACE_CHARS} characters");
    }
    if trimmed == "."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        bail!("memory namespace must not contain path separators or traversal segments");
    }
    Ok(crate::redact::redact(trimmed))
}

fn validate_and_normalize_tags(tags: &[String]) -> Result<Vec<String>> {
    if tags.len() > MAX_TAGS_PER_MEMORY {
        bail!(
            "memory cannot have more than {MAX_TAGS_PER_MEMORY} tags (got {})",
            tags.len()
        );
    }
    let mut out = Vec::new();
    for raw in tags {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().count() > MAX_TAG_CHARS {
            bail!("memory tag exceeds maximum length of {MAX_TAG_CHARS} characters");
        }
        let redacted = crate::redact::redact(trimmed);
        let clean = redacted.trim();
        if clean.is_empty() {
            continue;
        }
        if !out
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(clean))
        {
            out.push(clean.to_string());
        }
    }
    Ok(out)
}

fn normalize_namespace(ns: Option<&str>) -> String {
    ns.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| DEFAULT_NAMESPACE.to_string())
}

fn sanitize_importance(value: f32) -> f32 {
    if value.is_nan() {
        DEFAULT_IMPORTANCE
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn derive_title(content: &str) -> String {
    let first_line = content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(content);
    let collapsed = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, DERIVED_TITLE_MAX_CHARS)
}

fn normalize_tags(tags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    merge_tags(&mut out, tags);
    out
}

fn merge_tags(target: &mut Vec<String>, incoming: &[String]) {
    for raw in incoming {
        if target.len() >= MAX_TAGS_PER_MEMORY {
            break;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !target.iter().any(|existing| existing.eq_ignore_ascii_case(trimmed)) {
            target.push(trimmed.to_string());
        }
    }
}

fn parse_temporal_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%dT%H:%M:%S") {
        return Some(ndt.and_utc());
    }
    if let Ok(ndt) = chrono::NaiveDateTime::parse_from_str(trimmed, "%Y-%m-%d %H:%M:%S") {
        return Some(ndt.and_utc());
    }
    if let Ok(date) = chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return date.and_hms_opt(0, 0, 0).map(|ndt| ndt.and_utc());
    }
    None
}

fn validate_optional_temporal_timestamp(
    raw: Option<&str>,
    field_name: &str,
) -> Result<Option<String>> {
    let Some(value) = raw else {
        return Ok(None);
    };
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if parse_temporal_timestamp(trimmed).is_none() {
        bail!("invalid {field_name} timestamp '{trimmed}': expected RFC-3339 or YYYY-MM-DD");
    }
    Ok(Some(trimmed.to_string()))
}

fn collect_superseded_cutoffs(items: &[MemoryItem]) -> HashMap<&str, Option<DateTime<Utc>>> {
    let mut cutoffs: HashMap<&str, Option<DateTime<Utc>>> = HashMap::new();
    for item in items {
        let Some(target) = item.supersedes.as_deref().map(str::trim) else {
            continue;
        };
        if target.is_empty() || target == item.id {
            continue;
        }
        let replacement_start = item
            .valid_from
            .as_deref()
            .and_then(parse_temporal_timestamp)
            .or_else(|| parse_temporal_timestamp(&item.created_at));
        cutoffs
            .entry(target)
            .and_modify(|existing| match (*existing, replacement_start) {
                (Some(prev), Some(cand)) if cand < prev => *existing = Some(cand),
                (None, Some(cand)) => *existing = Some(cand),
                _ => {}
            })
            .or_insert(replacement_start);
    }
    cutoffs
}

fn is_temporally_ended(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    item.valid_until
        .as_deref()
        .and_then(parse_temporal_timestamp)
        .is_some_and(|until| until <= now)
}

fn is_temporally_future(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    item.valid_from
        .as_deref()
        .and_then(parse_temporal_timestamp)
        .is_some_and(|from| from > now)
}

fn is_valid_at(
    item: &MemoryItem,
    as_of: DateTime<Utc>,
    superseded_ids: &HashSet<String>,
    superseded_at: &HashMap<&str, Option<DateTime<Utc>>>,
) -> bool {
    let effective_start = item
        .valid_from
        .as_deref()
        .and_then(parse_temporal_timestamp)
        .or_else(|| parse_temporal_timestamp(&item.created_at));
    if let Some(start) = effective_start {
        if start > as_of {
            return false;
        }
    }

    let effective_end = item
        .valid_until
        .as_deref()
        .and_then(parse_temporal_timestamp)
        .or_else(|| {
            if superseded_ids.contains(item.id.as_str()) {
                superseded_at
                    .get(item.id.as_str())
                    .copied()
                    .flatten()
                    .or_else(|| parse_temporal_timestamp(&item.updated_at))
            } else {
                None
            }
        });
    if let Some(end) = effective_end {
        if end <= as_of {
            return false;
        }
    }

    true
}

fn is_expired(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    let Some(raw) = item.expires_at.as_deref() else {
        return false;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    DateTime::parse_from_rfc3339(trimmed)
        .map(|dt| dt.with_timezone(&Utc) <= now)
        .unwrap_or(false)
}

fn parse_item_timestamp(item: &MemoryItem) -> Option<DateTime<Utc>> {
    for raw in [item.updated_at.as_str(), item.created_at.as_str()] {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
            return Some(dt.with_timezone(&Utc));
        }
    }
    None
}

/// Exponential recency decay with a 30-day half-life; pinned items never decay.
fn recency_decay_multiplier(item: &MemoryItem, now: DateTime<Utc>) -> f64 {
    if item.pinned {
        return 1.0;
    }
    let recency_factor = match parse_item_timestamp(item) {
        Some(ts) => {
            let age_secs = (now - ts).num_seconds().max(0) as f64;
            let age_days = age_secs / 86_400.0;
            0.5_f64.powf(age_days / RECENCY_HALF_LIFE_DAYS)
        }
        None => 0.5,
    };
    0.25 + 0.75 * recency_factor
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn is_thai_token(tok: &str) -> bool {
    tok.chars().any(is_thai_char)
}

fn normalize_for_match(text: &str) -> String {
    if text.contains(IGNORABLE_ZW_CHARS) {
        let stripped: String = text
            .chars()
            .filter(|ch| !IGNORABLE_ZW_CHARS.contains(ch))
            .collect();
        stripped.to_lowercase()
    } else {
        text.to_lowercase()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Thai,
    Alnum,
    Sep,
}

fn classify_char(ch: char) -> CharClass {
    if is_thai_char(ch) {
        CharClass::Thai
    } else if ch.is_alphanumeric() {
        CharClass::Alnum
    } else {
        CharClass::Sep
    }
}

/// Split normalized text into script-aware tokens, separating Thai runs from
/// ASCII/Latin/numeric words even when written without intervening spaces.
fn tokenize_normalized(norm: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_class = CharClass::Sep;

    for ch in norm.chars() {
        let class = classify_char(ch);
        if class == CharClass::Sep {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            prev_class = CharClass::Sep;
            continue;
        }
        if prev_class != CharClass::Sep && prev_class != class && !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
        current.push(ch);
        prev_class = class;
    }

    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn unique_tokens(norm: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tok in tokenize_normalized(norm) {
        if seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

fn char_trigrams(text: &str) -> HashSet<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = HashSet::new();
    if chars.len() < 3 {
        if !chars.is_empty() {
            out.insert(chars.into_iter().collect());
        }
        return out;
    }
    for window in chars.windows(3) {
        out.insert(window.iter().collect());
    }
    out
}

fn score_lexical(
    item: &MemoryItem,
    query_phrase: &str,
    query_tokens: &[String],
    xl_query_tags: &[String],
) -> (f64, Vec<String>) {
    let title_norm = normalize_for_match(&item.title);
    let content_norm = normalize_for_match(&item.content);
    let tag_norms: Vec<String> = item.tags.iter().map(|t| normalize_for_match(t)).collect();

    let title_tokens: HashSet<String> = tokenize_normalized(&title_norm).into_iter().collect();
    let mut doc_tokens: HashSet<String> = tokenize_normalized(&content_norm).into_iter().collect();
    doc_tokens.extend(title_tokens.iter().cloned());
    for tag in &tag_norms {
        doc_tokens.extend(tokenize_normalized(tag));
    }
    if !item.created_at.trim().is_empty() {
        for (_, iso) in
            crate::brain::chunker::annotate_relative_date_anchors(&item.content, &item.created_at)
        {
            let iso_norm = normalize_for_match(&iso);
            doc_tokens.extend(tokenize_normalized(&iso_norm));
            doc_tokens.insert(iso_norm);
        }
    }

    let mut doc_thai_trigrams: Option<HashSet<String>> = None;
    let mut token_score_sum = 0.0_f64;
    let mut title_hits = 0usize;
    let mut tag_hits = 0usize;
    let mut matched_terms = Vec::new();

    for qtok in query_tokens {
        let mut best_match = 0.0_f64;
        let qtok_is_thai = is_thai_token(qtok);

        if qtok_is_thai {
            if content_norm.contains(qtok.as_str())
                || title_norm.contains(qtok.as_str())
                || tag_norms.iter().any(|t| t.contains(qtok.as_str()))
            {
                best_match = 1.0;
            } else {
                let q_grams = char_trigrams(qtok);
                if !q_grams.is_empty() {
                    let d_grams = doc_thai_trigrams.get_or_insert_with(|| {
                        let mut grams = HashSet::new();
                        for tok in &doc_tokens {
                            if is_thai_token(tok) {
                                grams.extend(char_trigrams(tok));
                            }
                        }
                        grams
                    });
                    if !d_grams.is_empty() {
                        let overlap = q_grams.iter().filter(|g| d_grams.contains(*g)).count();
                        let ratio = overlap as f64 / q_grams.len() as f64;
                        if ratio >= THAI_NGRAM_MIN_OVERLAP {
                            best_match = 0.6 * ratio;
                        }
                    }
                }
            }
        } else if doc_tokens.contains(qtok.as_str()) {
            best_match = 1.0;
        } else if qtok.chars().count() >= 3
            && (content_norm.contains(qtok.as_str())
                || title_norm.contains(qtok.as_str())
                || tag_norms.iter().any(|t| t.contains(qtok.as_str())))
        {
            best_match = 0.65;
        }

        if best_match > 0.0 {
            token_score_sum += best_match;
            matched_terms.push(qtok.clone());

            let matched_title = if qtok_is_thai {
                title_norm.contains(qtok.as_str())
            } else {
                title_tokens.contains(qtok.as_str())
                    || (qtok.chars().count() >= 3 && title_norm.contains(qtok.as_str()))
            };
            if matched_title {
                title_hits += 1;
            }

            if tag_norms.iter().any(|t| t == qtok || t.contains(qtok.as_str())) {
                tag_hits += 1;
            }
        }
    }

    let mut xl_overlap = 0.0_f64;
    let mut xl_title_hit = false;
    let mut xl_matched_tags: Vec<String> = Vec::new();
    if !xl_query_tags.is_empty() {
        let title_xl: HashSet<String> =
            crate::rag::crosslingual::extract_crosslingual_concept_tags(&item.title)
                .into_iter()
                .collect();
        let mut doc_xl: HashSet<String> =
            crate::rag::crosslingual::extract_crosslingual_concept_tags(&item.content)
                .into_iter()
                .collect();
        doc_xl.extend(title_xl.iter().cloned());
        for tag in &item.tags {
            doc_xl.extend(crate::rag::crosslingual::extract_crosslingual_concept_tags(tag));
        }

        if !doc_xl.is_empty() {
            for qtag in xl_query_tags {
                if doc_xl.contains(qtag) {
                    xl_matched_tags.push(qtag.clone());
                    if title_xl.contains(qtag) {
                        xl_title_hit = true;
                    }
                }
            }
            if !xl_matched_tags.is_empty() {
                let shared = xl_matched_tags.len();
                let query_cov = shared as f64 / xl_query_tags.len() as f64;
                let union = xl_query_tags.len() + doc_xl.len() - shared;
                let jaccard = if union == 0 {
                    0.0
                } else {
                    shared as f64 / union as f64
                };
                xl_overlap = (0.75 * query_cov + 0.25 * jaccard).clamp(0.0, 1.0);
            }
        }
    }

    let has_literal_match = !matched_terms.is_empty();
    if !has_literal_match && xl_overlap <= 0.0 {
        return (0.0, matched_terms);
    }

    for tag in xl_matched_tags {
        if !matched_terms.contains(&tag) {
            matched_terms.push(tag);
        }
    }

    let lexical = if has_literal_match && !query_tokens.is_empty() {
        let token_count = query_tokens.len() as f64;
        let token_overlap = token_score_sum / token_count;
        let title_ratio = title_hits as f64 / token_count;
        let tag_ratio = tag_hits as f64 / token_count;

        let exact_in_content = !query_phrase.is_empty() && content_norm.contains(query_phrase);
        let exact_in_title = !query_phrase.is_empty() && title_norm.contains(query_phrase);
        let exact_boost = if exact_in_content || exact_in_title {
            1.5
        } else {
            0.0
        };
        let title_exact_bonus = if exact_in_title { 0.75 } else { 0.0 };

        token_overlap * 4.0
            + exact_boost
            + title_ratio * 1.5
            + title_exact_bonus
            + tag_ratio
            + xl_overlap * 1.2
    } else {
        let title_xl_bonus = if xl_title_hit { 0.75 } else { 0.0 };
        xl_overlap * 3.5 + title_xl_bonus
    };

    (lexical, matched_terms)
}

/// Verify whether `quote` appears verbatim or after normalization (collapsed whitespace,
/// Unicode NFC, Thai Sara Am recomposition, and case-folding) in allowed Second Brain
/// source documents or collected session transcripts.
pub fn verify_quote_in_sources(
    paths: &StorePaths,
    quote: &str,
    source_hint: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<QuoteVerificationResult> {
    let trimmed_quote = quote.trim();
    let norm_quote = normalize_for_quote(trimmed_quote);
    if trimmed_quote.is_empty() || norm_quote.is_empty() {
        return Ok(QuoteVerificationResult {
            verified: false,
            match_kind: "no_quote".to_string(),
            quote: String::new(),
            matched_doc_id: None,
            matched_source: None,
            snippet: None,
            warning: Some("no quote provided for verification".to_string()),
        });
    }

    let redacted_quote = crate::redact::redact(trimmed_quote);
    let hint = source_hint.map(str::trim).filter(|s| !s.is_empty());
    let hint_lower = hint.map(str::to_lowercase);

    let all_docs = crate::brain::ingest::load_documents(paths)?;
    let scoped_docs: Vec<&BrainDocument> = all_docs
        .iter()
        .filter(|doc| {
            doc.kind != BrainDocKind::Memory
                && scope_allows_namespace(allowed_scopes, &doc.namespace)
        })
        .collect();

    let (hinted_docs, other_docs): (Vec<&BrainDocument>, Vec<&BrainDocument>) =
        if let Some(hl) = hint_lower.as_deref() {
            scoped_docs
                .into_iter()
                .partition(|doc| doc_matches_hint(doc, hl))
        } else {
            (Vec::new(), scoped_docs)
        };

    let hint_points_to_session = hint_lower
        .as_deref()
        .is_some_and(session_hint_looks_like_session);

    // 1. Check hinted documents first.
    if let Some(found) = match_quote_in_docs(&hinted_docs, trimmed_quote, &norm_quote) {
        return Ok(found.into_result(redacted_quote, None));
    }

    // 2. If `source_hint` points to a session, check hinted session transcripts
    //    before falling back to unhinted documents.
    let mut cached_sessions: Option<Vec<SessionFileCandidate>> = None;
    if hint_points_to_session {
        let sessions = cached_sessions
            .get_or_insert_with(|| collect_scoped_session_candidates(paths, allowed_scopes));
        if let Some(hl) = hint_lower.as_deref() {
            let hinted_sessions: Vec<&SessionFileCandidate> = sessions
                .iter()
                .filter(|cand| session_file_matches_hint(cand, hl))
                .collect();
            if let Some(found) =
                match_quote_in_sessions(&hinted_sessions, trimmed_quote, &norm_quote)
            {
                return Ok(found.into_result(redacted_quote, None));
            }
        }
    }

    // 3. Check remaining allowed documents.
    if let Some(found) = match_quote_in_docs(&other_docs, trimmed_quote, &norm_quote) {
        let warning = hint.map(|h| {
            format!(
                "quote not found in hinted source '{}', verified in '{}'",
                crate::redact::redact(h),
                found.source
            )
        });
        return Ok(found.into_result(redacted_quote, warning));
    }

    // 4. Fallback to collected session transcripts under `paths.sessions/*/*.jsonl`.
    let sessions = cached_sessions
        .get_or_insert_with(|| collect_scoped_session_candidates(paths, allowed_scopes));
    let (hinted_sessions, other_sessions): (
        Vec<&SessionFileCandidate>,
        Vec<&SessionFileCandidate>,
    ) = if let Some(hl) = hint_lower.as_deref() {
        sessions
            .iter()
            .partition(|cand| session_file_matches_hint(cand, hl))
    } else {
        (Vec::new(), sessions.iter().collect())
    };

    if let Some(found) = (!hint_points_to_session)
        .then(|| match_quote_in_sessions(&hinted_sessions, trimmed_quote, &norm_quote))
        .flatten()
    {
        return Ok(found.into_result(redacted_quote, None));
    }
    if let Some(found) = match_quote_in_sessions(&other_sessions, trimmed_quote, &norm_quote) {
        let warning = hint.map(|h| {
            format!(
                "quote not found in hinted source '{}', verified in '{}'",
                crate::redact::redact(h),
                found.source
            )
        });
        return Ok(found.into_result(redacted_quote, warning));
    }

    Ok(QuoteVerificationResult {
        verified: false,
        match_kind: "not_found".to_string(),
        quote: redacted_quote,
        matched_doc_id: None,
        matched_source: None,
        snippet: None,
        warning: Some(match hint {
            Some(h) => format!(
                "quote not found in hinted source '{}' or any allowed source documents/sessions",
                crate::redact::redact(h)
            ),
            None => "quote not found in any allowed source documents or sessions".to_string(),
        }),
    })
}

/// Verify a stored memory's citation against allowed Second Brain sources.
///
/// Looks up `memory_id` (enforcing `allowed_scopes`), pulls `metadata["quote"]`
/// when present or falls back to the first sentence of `memory.content`, and
/// verifies it via `verify_quote_in_sources` using `memory.source_ref`.
pub fn verify_memory_quote(
    paths: &StorePaths,
    memory_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<QuoteVerificationResult> {
    let target = memory_id.trim();
    if target.is_empty() {
        bail!("memory_id must not be empty");
    }

    let items = load_all_memories(paths)?;
    let Some(item) = items.into_iter().find(|m| m.id == target) else {
        bail!("memory '{target}' not found");
    };

    if !scope_allows_namespace(allowed_scopes, &item.namespace) {
        bail!(
            "memory '{target}' in namespace '{}' is outside allowed scopes",
            item.namespace
        );
    }

    let quote = item
        .metadata
        .get("quote")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| extract_first_sentence(&item.content));

    verify_quote_in_sources(paths, quote, item.source_ref.as_deref(), allowed_scopes)
}

/// Audit citations across active memories within `allowed_scopes` that carry a
/// non-empty `metadata["quote"]` value (capped at 200 items).
///
/// Each candidate quote is verified via [`verify_quote_in_sources`] under the
/// same `allowed_scopes` and aggregated into exact, normalized, and
/// drifted/missing totals.
pub fn audit_all_memory_quotes(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<QuoteAuditSummary> {
    let active = list_active_memories_scoped(paths, allowed_scopes)?;
    let mut summary = QuoteAuditSummary::default();

    for item in active {
        let Some(quote) = item
            .metadata
            .get("quote")
            .map(String::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
        else {
            continue;
        };

        if summary.total_checked >= MAX_QUOTE_AUDIT_ITEMS {
            break;
        }

        let result = verify_quote_in_sources(
            paths,
            quote,
            item.source_ref.as_deref(),
            allowed_scopes,
        )?;

        summary.total_checked += 1;
        if result.verified {
            match result.match_kind.as_str() {
                "exact" => summary.verified_exact += 1,
                "normalized" => summary.verified_normalized += 1,
                _ => summary.drifted_or_missing += 1,
            }
        } else {
            summary.drifted_or_missing += 1;
        }

        summary.results.push((item.id, result));
    }

    Ok(summary)
}

fn scope_allows_namespace(allowed_scopes: Option<&[String]>, namespace: &str) -> bool {
    let Some(scopes) = allowed_scopes else {
        return true;
    };
    let ns = namespace.trim();
    scopes.iter().any(|scope| {
        let trimmed = scope.trim();
        !trimmed.is_empty() && trimmed.eq_ignore_ascii_case(ns)
    })
}

#[inline]
fn is_thai_tone_mark(ch: char) -> bool {
    matches!(ch, '\u{0E48}' | '\u{0E49}' | '\u{0E4A}' | '\u{0E4B}')
}

/// Compose Thai decomposed Sara Am sequences (`\u{0E4D}\u{0E32}` -> `\u{0E33}`,
/// and `\u{0E4D}<tone>\u{0E32}` -> `<tone>\u{0E33}`) since Unicode NFC treats
/// Sara Am decomposition as compatibility-only.
fn normalize_thai_sara_am(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut chars = input.chars();

    while let Some(ch) = chars.next() {
        if ch == '\u{0E4D}' {
            let rest = chars.as_str();
            if let Some(after_aa) = rest.strip_prefix('\u{0E32}') {
                out.push('\u{0E33}');
                chars = after_aa.chars();
                continue;
            }
            let mut look = rest.chars();
            match (look.next(), look.next()) {
                (Some(tone), Some('\u{0E32}')) if is_thai_tone_mark(tone) => {
                    out.push(tone);
                    out.push('\u{0E33}');
                    chars = look;
                    continue;
                }
                _ => {}
            }
        }
        out.push(ch);
    }

    out
}

/// Canonicalize text for quote matching while preserving original letter casing:
/// strips ignorable zero-width chars, applies Unicode NFC, recomposes Thai Sara Am,
/// and collapses whitespace runs into single ASCII spaces.
fn canonicalize_quote_text(text: &str) -> String {
    let stripped: Cow<'_, str> = if text.contains(IGNORABLE_ZW_CHARS) {
        Cow::Owned(
            text.chars()
                .filter(|ch| !IGNORABLE_ZW_CHARS.contains(ch))
                .collect(),
        )
    } else {
        Cow::Borrowed(text)
    };
    let nfc: String = stripped.nfc().collect();
    let composed = if nfc.contains('\u{0E4D}') {
        normalize_thai_sara_am(&nfc)
    } else {
        nfc
    };

    let mut out = String::with_capacity(composed.len());
    let mut prev_ws = true;
    for ch in composed.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

fn normalize_for_quote(text: &str) -> String {
    canonicalize_quote_text(text).to_lowercase()
}

fn fold_case_with_byte_map(canonical: &str) -> (String, Vec<usize>) {
    let mut folded = String::with_capacity(canonical.len());
    let mut map = Vec::with_capacity(canonical.len());
    for (orig_byte, ch) in canonical.char_indices() {
        for lc in ch.to_lowercase() {
            let start = folded.len();
            folded.push(lc);
            let added = folded.len() - start;
            map.resize(map.len() + added, orig_byte);
        }
    }
    (folded, map)
}

fn floor_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx > 0 && !s.is_char_boundary(idx) {
        idx -= 1;
    }
    idx
}

fn ceil_char_boundary(s: &str, mut idx: usize) -> usize {
    idx = idx.min(s.len());
    while idx < s.len() && !s.is_char_boundary(idx) {
        idx += 1;
    }
    idx
}

fn step_back_chars(s: &str, byte_pos: usize, count: usize) -> (usize, usize) {
    if count == 0 || byte_pos == 0 {
        return (byte_pos, 0);
    }
    let mut taken = 0usize;
    let mut start = byte_pos;
    for (idx, _) in s[..byte_pos].char_indices().rev() {
        start = idx;
        taken += 1;
        if taken >= count {
            break;
        }
    }
    (start, taken)
}

fn step_forward_chars(s: &str, byte_pos: usize, count: usize) -> (usize, usize) {
    if count == 0 || byte_pos >= s.len() {
        return (byte_pos, 0);
    }
    let mut taken = 0usize;
    let mut end = byte_pos;
    for (rel_idx, ch) in s[byte_pos..].char_indices() {
        end = byte_pos + rel_idx + ch.len_utf8();
        taken += 1;
        if taken >= count {
            break;
        }
    }
    (end, taken)
}

fn extract_window_snippet(
    text: &str,
    match_start: usize,
    match_end: usize,
    max_chars: usize,
) -> String {
    let start = floor_char_boundary(text, match_start);
    let end = ceil_char_boundary(text, match_end.max(start));
    let budget = max_chars.max(1);

    let match_chars = text[start..end].chars().count();
    let (win_start, win_end) = if match_chars >= budget {
        let (capped_end, _) = step_forward_chars(text, start, budget);
        (start, capped_end)
    } else {
        let remaining = budget - match_chars;
        let before_budget = remaining / 2;
        let after_budget = remaining - before_budget;

        let (mut ws, before_taken) = step_back_chars(text, start, before_budget);
        let extra_after = before_budget.saturating_sub(before_taken);
        let (we, after_taken) = step_forward_chars(text, end, after_budget + extra_after);
        let extra_before = (after_budget + extra_after).saturating_sub(after_taken);
        if extra_before > 0 && ws > 0 {
            let (shifted, _) = step_back_chars(text, ws, extra_before);
            ws = shifted;
        }
        (ws, we)
    };

    let raw = sanitize_single_line(&text[win_start..win_end]);
    let redacted = crate::redact::redact(&raw);
    let mut snippet = String::with_capacity(redacted.len() + 6);
    if win_start > 0 {
        snippet.push_str("...");
    }
    snippet.push_str(&redacted);
    if win_end < text.len() {
        snippet.push_str("...");
    }
    snippet
}

fn extract_redacted_exact_snippet(
    text: &str,
    match_start: usize,
    match_end: usize,
    exact_quote: &str,
) -> String {
    // Redact a wider margin first so secrets touching the ~200-char boundary are never half-sliced.
    let (wide_start, _) = step_back_chars(text, match_start, QUOTE_REDACT_MARGIN_CHARS);
    let (wide_end, _) = step_forward_chars(text, match_end, QUOTE_REDACT_MARGIN_CHARS);
    let wide_redacted = crate::redact::redact(&text[wide_start..wide_end]);
    let snippet = if let Some(rel_start) = wide_redacted.find(exact_quote) {
        extract_window_snippet(
            &wide_redacted,
            rel_start,
            rel_start + exact_quote.len(),
            QUOTE_SNIPPET_MAX_CHARS,
        )
    } else {
        extract_window_snippet(text, match_start, match_end, QUOTE_SNIPPET_MAX_CHARS)
    };

    let mut out = String::with_capacity(snippet.len() + 6);
    if wide_start > 0 && !snippet.starts_with("...") {
        out.push_str("...");
    }
    out.push_str(&snippet);
    if wide_end < text.len() && !snippet.ends_with("...") {
        out.push_str("...");
    }
    out
}

fn find_normalized_span_in_canonical(canonical: &str, norm_quote: &str) -> Option<(usize, usize)> {
    let (folded, byte_map) = fold_case_with_byte_map(canonical);
    let folded_start = folded.find(norm_quote)?;
    let folded_end = folded_start + norm_quote.len();
    if folded_end <= folded_start || folded_end > byte_map.len() {
        return None;
    }
    let orig_start = byte_map[folded_start];
    let last_char_start = byte_map[folded_end - 1];
    let orig_end = canonical[last_char_start..]
        .chars()
        .next()
        .map_or(last_char_start, |ch| last_char_start + ch.len_utf8());
    Some((orig_start, orig_end))
}

fn extract_redacted_normalized_snippet(text: &str, norm_quote: &str) -> String {
    let canonical = canonicalize_quote_text(text);
    let redacted_canon = crate::redact::redact(&canonical);
    if let Some((start, end)) = find_normalized_span_in_canonical(&redacted_canon, norm_quote) {
        return extract_window_snippet(&redacted_canon, start, end, QUOTE_SNIPPET_MAX_CHARS);
    }
    if let Some((start, end)) = find_normalized_span_in_canonical(&canonical, norm_quote) {
        return extract_window_snippet(&canonical, start, end, QUOTE_SNIPPET_MAX_CHARS);
    }
    extract_window_snippet(&redacted_canon, 0, 0, QUOTE_SNIPPET_MAX_CHARS)
}

fn extract_first_sentence(content: &str) -> &str {
    let trimmed = content.trim();
    if trimmed.is_empty() {
        return "";
    }
    let mut iter = trimmed.char_indices().peekable();
    while let Some((idx, ch)) = iter.next() {
        if ch == '\n' || ch == '\r' {
            return trimmed[..idx].trim();
        }
        if matches!(ch, '。' | '！' | '？') {
            return trimmed[..idx + ch.len_utf8()].trim();
        }
        if matches!(ch, '.' | '!' | '?') {
            let at_boundary = match iter.peek() {
                None => true,
                Some(&(_, next_ch)) => next_ch.is_whitespace(),
            };
            if at_boundary {
                return trimmed[..idx + ch.len_utf8()].trim();
            }
        }
    }
    trimmed
}

struct QuoteSourceMatch {
    match_kind: &'static str,
    doc_id: String,
    source: String,
    snippet: String,
}

impl QuoteSourceMatch {
    fn into_result(self, quote: String, warning: Option<String>) -> QuoteVerificationResult {
        QuoteVerificationResult {
            verified: true,
            match_kind: self.match_kind.to_string(),
            quote,
            matched_doc_id: Some(self.doc_id),
            matched_source: Some(self.source),
            snippet: Some(self.snippet),
            warning,
        }
    }
}

struct SessionFileCandidate {
    source_name: String,
    stem: String,
    rel_display: String,
    path: PathBuf,
}

fn doc_matches_hint(doc: &BrainDocument, hint_lower: &str) -> bool {
    doc.id.to_lowercase().contains(hint_lower)
        || doc.source.to_lowercase().contains(hint_lower)
        || doc
            .source_path
            .as_deref()
            .is_some_and(|p| p.to_lowercase().contains(hint_lower))
        || doc.title.to_lowercase().contains(hint_lower)
}

fn doc_source_label(doc: &BrainDocument) -> String {
    let raw = doc
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .or_else(|| {
            let src = doc.source.trim();
            (!src.is_empty()).then_some(src)
        })
        .or_else(|| {
            let title = doc.title.trim();
            (!title.is_empty()).then_some(title)
        })
        .unwrap_or(doc.id.as_str());
    crate::redact::redact(raw)
}

fn session_hint_looks_like_session(hint_lower: &str) -> bool {
    hint_lower.contains("session")
        || hint_lower.ends_with(".jsonl")
        || hint_lower.contains("/sessions/")
}

fn session_file_matches_hint(cand: &SessionFileCandidate, hint_lower: &str) -> bool {
    let doc_id_lower = format!("session:{}/{}", cand.source_name, cand.stem).to_lowercase();
    let rel_lower = cand.rel_display.to_lowercase();
    let stem_lower = cand.stem.to_lowercase();
    let source_lower = cand.source_name.to_lowercase();
    doc_id_lower.contains(hint_lower)
        || hint_lower.contains(&doc_id_lower)
        || rel_lower.contains(hint_lower)
        || hint_lower.contains(&rel_lower)
        || stem_lower == hint_lower
        || source_lower == hint_lower
}

fn read_sorted_dir_entries(dir: &Path) -> std::io::Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = std::fs::read_dir(dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .collect();
    paths.sort();
    Ok(paths)
}

fn collect_scoped_session_candidates(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Vec<SessionFileCandidate> {
    if !paths.sessions.is_dir() {
        return Vec::new();
    }
    let Ok(source_entries) = read_sorted_dir_entries(&paths.sessions) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    for source_dir in source_entries {
        let Ok(meta) = std::fs::symlink_metadata(&source_dir) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        let Some(source_name) = source_dir.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if source_name.starts_with('.') {
            continue;
        }
        if !scope_allows_namespace(allowed_scopes, DEFAULT_NAMESPACE)
            && !scope_allows_namespace(allowed_scopes, source_name)
        {
            continue;
        }

        let Ok(file_entries) = read_sorted_dir_entries(&source_dir) else {
            continue;
        };
        for file_path in file_entries {
            let Ok(fmeta) = std::fs::symlink_metadata(&file_path) else {
                continue;
            };
            if fmeta.file_type().is_symlink() || !fmeta.is_file() {
                continue;
            }
            let is_jsonl = file_path
                .extension()
                .and_then(OsStr::to_str)
                .is_some_and(|ext| ext.eq_ignore_ascii_case("jsonl"));
            let is_hidden = file_path
                .file_name()
                .and_then(OsStr::to_str)
                .is_some_and(|name| name.starts_with('.'));
            if !is_jsonl || is_hidden {
                continue;
            }
            let Some(stem) = file_path.file_stem().and_then(OsStr::to_str) else {
                continue;
            };
            let rel_display = format!("{source_name}/{stem}.jsonl");
            out.push(SessionFileCandidate {
                source_name: source_name.to_string(),
                stem: stem.to_string(),
                rel_display,
                path: file_path,
            });
        }
    }
    out
}

fn load_session_transcript_text(path: &Path) -> String {
    let records = read_jsonl_records(path);
    let mut joined = String::new();
    for rec in records {
        let trimmed = rec.text.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !joined.is_empty() {
            joined.push('\n');
        }
        let remaining = MAX_SESSION_QUOTE_BYTES.saturating_sub(joined.len());
        if remaining == 0 {
            break;
        }
        if trimmed.len() <= remaining {
            joined.push_str(trimmed);
        } else {
            let boundary = floor_char_boundary(trimmed, remaining);
            joined.push_str(&trimmed[..boundary]);
            break;
        }
    }
    joined
}

fn match_quote_in_docs(
    docs: &[&BrainDocument],
    exact_quote: &str,
    norm_quote: &str,
) -> Option<QuoteSourceMatch> {
    for doc in docs {
        if let Some(byte_start) = doc.content.find(exact_quote) {
            let snippet = extract_redacted_exact_snippet(
                &doc.content,
                byte_start,
                byte_start + exact_quote.len(),
                exact_quote,
            );
            return Some(QuoteSourceMatch {
                match_kind: "exact",
                doc_id: doc.id.clone(),
                source: doc_source_label(doc),
                snippet,
            });
        }
    }

    for doc in docs {
        let norm_content = normalize_for_quote(&doc.content);
        if norm_content.contains(norm_quote) {
            let snippet = extract_redacted_normalized_snippet(&doc.content, norm_quote);
            return Some(QuoteSourceMatch {
                match_kind: "normalized",
                doc_id: doc.id.clone(),
                source: doc_source_label(doc),
                snippet,
            });
        }
    }

    None
}

fn match_quote_in_sessions(
    candidates: &[&SessionFileCandidate],
    exact_quote: &str,
    norm_quote: &str,
) -> Option<QuoteSourceMatch> {
    let mut first_normalized: Option<QuoteSourceMatch> = None;

    for &cand in candidates {
        let text = load_session_transcript_text(&cand.path);
        if text.is_empty() {
            continue;
        }
        if let Some(byte_start) = text.find(exact_quote) {
            let snippet = extract_redacted_exact_snippet(
                &text,
                byte_start,
                byte_start + exact_quote.len(),
                exact_quote,
            );
            return Some(QuoteSourceMatch {
                match_kind: "exact",
                doc_id: format!("session:{}/{}", cand.source_name, cand.stem),
                source: crate::redact::redact(&format!("sessions/{}", cand.rel_display)),
                snippet,
            });
        }
        if first_normalized.is_none() && normalize_for_quote(&text).contains(norm_quote) {
            let snippet = extract_redacted_normalized_snippet(&text, norm_quote);
            first_normalized = Some(QuoteSourceMatch {
                match_kind: "normalized",
                doc_id: format!("session:{}/{}", cand.source_name, cand.stem),
                source: crate::redact::redact(&format!("sessions/{}", cand.rel_display)),
                snippet,
            });
        }
    }

    first_normalized
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    fn test_paths() -> (tempfile::TempDir, StorePaths) {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        (dir, paths)
    }

    #[test]
    fn test_remember_validation_persistence_and_dedup_per_namespace() {
        let (_dir, paths) = test_paths();

        // Reject empty / whitespace-only content.
        assert!(remember(
            &paths,
            RememberRequest {
                content: "   \n\t ".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        // First insert creates a new item with mem-* id, SHA-256 hash, derived title.
        let first = remember(
            &paths,
            RememberRequest {
                content: "Use SQLite WAL mode for local indexing.\nSecond line detail.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("engineering".to_string()),
                tags: vec!["sqlite".to_string(), "Perf".to_string()],
                source_agent: Some("claude".to_string()),
                importance: Some(0.6),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(first.id.starts_with("mem-"));
        assert_eq!(first.namespace, "engineering");
        assert_eq!(first.title, "Use SQLite WAL mode for local indexing.");
        assert_eq!(first.content_hash.len(), 64);
        assert_eq!(first.access_count, 0);
        assert!(!first.pinned);
        assert!(memories_file(&paths).is_file());

        // Exact duplicate in same namespace updates metadata instead of creating duplicate.
        let dup = remember(
            &paths,
            RememberRequest {
                content: "  Use SQLite WAL mode for local indexing.\nSecond line detail.  "
                    .to_string(),
                namespace: Some("engineering".to_string()),
                tags: vec!["perf".to_string(), "storage".to_string()],
                importance: Some(0.95),
                pinned: true,
                supersedes: Some("mem-old123".to_string()),
                ttl_days: Some(30),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(dup.id, first.id);
        assert_eq!(dup.created_at, first.created_at);
        assert_eq!(dup.tags, vec!["sqlite", "Perf", "storage"]);
        assert!((dup.importance - 0.95).abs() < f32::EPSILON);
        assert!(dup.pinned);
        assert_eq!(dup.supersedes.as_deref(), Some("mem-old123"));
        assert!(dup.expires_at.is_some());

        // Same content in a different namespace creates a separate item.
        let other_ns = remember(
            &paths,
            RememberRequest {
                content: "Use SQLite WAL mode for local indexing.\nSecond line detail.".to_string(),
                namespace: Some("personal".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        assert_ne!(other_ns.id, first.id);
        assert_eq!(load_all_memories(&paths).unwrap().len(), 2);
        assert_eq!(
            list_namespaces(&paths).unwrap(),
            vec!["engineering".to_string(), "personal".to_string()]
        );
    }

    #[test]
    fn test_remember_redacts_secrets_and_preserves_thai_text() {
        let (_dir, paths) = test_paths();

        let saved = remember(
            &paths,
            RememberRequest {
                title: Some(concat!("คีย์ผลิต sk-", "proj-abcdefghijklmnopqrstuvwxyz123456").to_string()),
                content: concat!(
                    "ตั้งค่าฐานข้อมูล postgres", "://app_admin:SuperSecret99!@db.local:5432/panya ",
                    "และโทเคน ghp", "_1234567890abcdefghijklmnopqrstuvwxyz กับ AWS AK", "IAIOSFODNN7EXAMPLE"
                )
                .to_string(),
                metadata: BTreeMap::from([(
                    "token_note".to_string(),
                    "Bearer abcdefghij0123456789._~+/-".to_string(),
                )]),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(saved.title, "คีย์ผลิต [REDACTED]");
        assert!(saved.content.contains("ตั้งค่าฐานข้อมูล"));
        assert!(saved
            .content
            .contains("postgres://app_admin:[REDACTED]@db.local:5432/panya"));
        assert!(!saved.content.contains("SuperSecret99!"));
        assert!(!saved.content.contains("ghp_1234567890"));
        assert!(!saved.content.contains(concat!("AK", "IAIOSFODNN7EXAMPLE")));
        assert_eq!(
            saved.metadata.get("token_note").map(String::as_str),
            Some("Bearer [REDACTED]")
        );

        let raw_file = fs::read_to_string(memories_file(&paths)).unwrap();
        assert!(!raw_file.contains("SuperSecret99!"));
        assert!(!raw_file.contains(concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456")));
        assert!(!raw_file.contains(concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz")));
    }

    #[test]
    fn test_recall_thai_english_ranking_filters_and_access_tracking() {
        let (_dir, paths) = test_paths();

        // Title + exact substring match in mixed Thai/English (even without spaces around English).
        let best = remember(
            &paths,
            RememberRequest {
                title: Some("ฐานข้อมูล PostgreSQL สำหรับโรงงานปัญญา".to_string()),
                content: "ระบบหลักใช้PostgreSQLกับRustสำหรับจัดเก็บข้อมูลลูกค้าและค้นหาภาษาไทย"
                    .to_string(),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("panya".to_string()),
                tags: vec!["database".to_string(), "ภาษาไทย".to_string()],
                source_agent: Some("codex".to_string()),
                importance: Some(0.7),
                ..Default::default()
            },
        )
        .unwrap();

        // Partial match only (no title match, only one token).
        let partial = remember(
            &paths,
            RememberRequest {
                title: Some("บันทึกทั่วไป".to_string()),
                content: "ทดลองเชื่อม PostgreSQL ในเครื่องทดสอบ".to_string(),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("panya".to_string()),
                tags: vec!["database".to_string()],
                source_agent: Some("codex".to_string()),
                importance: Some(0.7),
                ..Default::default()
            },
        )
        .unwrap();

        // Unrelated memory in another namespace.
        let _other = remember(
            &paths,
            RememberRequest {
                title: Some("สูตรกาแฟดริป".to_string()),
                content: "ใช้น้ำอุณหภูมิ 92 องศาเซลเซียส".to_string(),
                namespace: Some("life".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Query with invisible Thai ZWSP + mixed Thai/EN tokens.
        let hits = recall(
            &paths,
            &RecallQuery {
                query: "ฐาน\u{200B}ข้อมูล PostgreSQL".to_string(),
                namespace: Some("panya".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                tags: vec!["database".to_string()],
                source_agent: Some("codex".to_string()),
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].item.id, best.id);
        assert_eq!(hits[1].item.id, partial.id);
        assert!(hits[0].score > hits[1].score);
        assert_eq!(hits[0].item.access_count, 1);
        assert!(hits[0].item.last_accessed_at.is_some());

        // Compound Thai query matching via Thai char trigrams even when not a verbatim substring.
        let thai_ngram_hits = recall(
            &paths,
            &RecallQuery {
                query: "ข้อมูลลูกค้าภาษาไทย".to_string(),
                namespace: Some("panya".to_string()),
                top_k: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!thai_ngram_hits.is_empty());
        assert_eq!(thai_ngram_hits[0].item.id, best.id);

        // Verify persisted access_count incremented across both recalls.
        let reloaded = load_all_memories(&paths).unwrap();
        let best_reloaded = reloaded.iter().find(|m| m.id == best.id).unwrap();
        assert_eq!(best_reloaded.access_count, 2);
        assert!(best_reloaded.last_accessed_at.is_some());
    }

    #[test]
    fn test_recall_pinned_importance_and_recency_decay() {
        let (_dir, paths) = test_paths();

        let now = Utc::now();
        let make_item = |id: &str, importance: f32, pinned: bool, age_days: i64| MemoryItem {
            id: id.to_string(),
            content: "Rust hybrid RAG ranking pipeline architecture".to_string(),
            title: "RAG ranking".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "bench".to_string(),
            tags: vec!["rag".to_string()],
            source_agent: "user".to_string(),
            source_ref: None,
            importance,
            pinned,
            created_at: (now - Duration::days(age_days)).to_rfc3339(),
            updated_at: (now - Duration::days(age_days)).to_rfc3339(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex(&format!("hash-{id}")),
            metadata: BTreeMap::new(),
            ..Default::default()
        };

        let items = vec![
            make_item("mem-old-low", 0.2, false, 90),
            make_item("mem-fresh-low", 0.2, false, 0),
            make_item("mem-fresh-high", 0.95, false, 0),
            make_item("mem-old-pinned", 0.7, true, 180),
        ];
        save_all_memories(&paths, &items).unwrap();

        let hits = recall(
            &paths,
            &RecallQuery {
                query: "RAG ranking".to_string(),
                namespace: Some("bench".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();

        let ids: Vec<&str> = hits.iter().map(|h| h.item.id.as_str()).collect();
        // Old pinned never decays and gets pinned boost -> #1;
        // Fresh high importance -> #2; Fresh low importance -> #3; Old low importance -> #4.
        assert_eq!(
            ids,
            vec![
                "mem-old-pinned",
                "mem-fresh-high",
                "mem-fresh-low",
                "mem-old-low"
            ]
        );

        // Verify pinned_only filter and set_pinned toggle.
        let pinned_hits = recall(
            &paths,
            &RecallQuery {
                query: "RAG".to_string(),
                namespace: Some("bench".to_string()),
                pinned_only: true,
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(pinned_hits.len(), 1);
        assert_eq!(pinned_hits[0].item.id, "mem-old-pinned");

        let unpinned = set_pinned(&paths, "mem-old-pinned", false)
            .unwrap()
            .unwrap();
        assert!(!unpinned.pinned);
        assert!(set_pinned(&paths, "mem-does-not-exist", true)
            .unwrap()
            .is_none());
    }

    #[test]
    fn test_ttl_expiry_and_include_expired_flag() {
        let (_dir, paths) = test_paths();

        let active = remember(
            &paths,
            RememberRequest {
                content: "Active deployment checklist for Q4 release".to_string(),
                namespace: Some("ops".to_string()),
                ttl_days: Some(14),
                ..Default::default()
            },
        )
        .unwrap();

        let mut expired = remember(
            &paths,
            RememberRequest {
                content: "Expired deployment checklist for Q3 release".to_string(),
                namespace: Some("ops".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        // Ensure strictly in the past even on fast clocks.
        let mut all = load_all_memories(&paths).unwrap();
        for item in &mut all {
            if item.id == expired.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(5)).to_rfc3339());
                expired = item.clone();
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let visible_list = list_memories(&paths, Some("ops"), false).unwrap();
        assert_eq!(visible_list.len(), 1);
        assert_eq!(visible_list[0].id, active.id);

        let full_list = list_memories(&paths, Some("ops"), true).unwrap();
        assert_eq!(full_list.len(), 2);

        let hits_active = recall(
            &paths,
            &RecallQuery {
                query: "deployment checklist".to_string(),
                namespace: Some("ops".to_string()),
                include_expired: false,
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits_active.len(), 1);
        assert_eq!(hits_active[0].item.id, active.id);

        let hits_all = recall(
            &paths,
            &RecallQuery {
                query: "deployment checklist".to_string(),
                namespace: Some("ops".to_string()),
                include_expired: true,
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits_all.len(), 2);
        assert!(hits_all.iter().any(|h| h.item.id == expired.id));
    }

    #[test]
    fn test_supersedes_metadata_and_forget() {
        let (_dir, paths) = test_paths();

        let v1 = remember(
            &paths,
            RememberRequest {
                title: Some("Embedding dim v1".to_string()),
                content: "Default local hash embedding dimension is 128".to_string(),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let v2 = remember(
            &paths,
            RememberRequest {
                title: Some("Embedding dim v2".to_string()),
                content: "Default local hash embedding dimension is 256".to_string(),
                namespace: Some("arch".to_string()),
                supersedes: Some(v1.id.clone()),
                metadata: BTreeMap::from([
                    ("adr".to_string(), "ADR-011".to_string()),
                    ("author".to_string(), "team".to_string()),
                ]),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(v2.supersedes.as_deref(), Some(v1.id.as_str()));
        assert_eq!(v2.metadata.get("adr").map(String::as_str), Some("ADR-011"));

        assert!(forget(&paths, &v1.id).unwrap());
        assert!(!forget(&paths, &v1.id).unwrap());
        assert!(!forget(&paths, "   ").unwrap());

        let remaining = list_memories(&paths, Some("arch"), true).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, v2.id);
        assert_eq!(remaining[0].supersedes.as_deref(), Some(v1.id.as_str()));
    }

    #[test]
    fn test_supersede_hiding_in_recall_and_list_active() {
        let (_dir, paths) = test_paths();

        let v1 = remember(
            &paths,
            RememberRequest {
                title: Some("Primary database choice v1".to_string()),
                content: "Primary database engine is MySQL 8".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.95),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2 = remember(
            &paths,
            RememberRequest {
                title: Some("Primary database choice v2".to_string()),
                content: "Primary database engine is PostgreSQL 16".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.8),
                supersedes: Some(v1.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let v3 = remember(
            &paths,
            RememberRequest {
                title: Some("Primary database choice v3".to_string()),
                content: "Primary database engine is PostgreSQL 17 with pgvector".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.75),
                supersedes: Some(v2.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let other = remember(
            &paths,
            RememberRequest {
                title: Some("CI policy".to_string()),
                content: "Run clippy and unit tests on every pull request".to_string(),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Both v1 (even though pinned!) and v2 are hidden from active list and recall.
        let active = list_active_memories(&paths, Some("arch")).unwrap();
        let active_ids: Vec<&str> = active.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(active_ids.len(), 2);
        assert!(active_ids.contains(&v3.id.as_str()));
        assert!(active_ids.contains(&other.id.as_str()));
        assert!(!active_ids.contains(&v1.id.as_str()));
        assert!(!active_ids.contains(&v2.id.as_str()));

        // Existing list_memories still shows all non-expired memories for history inspection.
        assert_eq!(list_memories(&paths, Some("arch"), false).unwrap().len(), 4);

        let hits = recall(
            &paths,
            &RecallQuery {
                query: "Primary database engine".to_string(),
                namespace: Some("arch".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].item.id, v3.id);

        // Empty-query recall also excludes superseded memories.
        let browse_hits = recall(
            &paths,
            &RecallQuery {
                query: String::new(),
                namespace: Some("arch".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(browse_hits.len(), 2);
        assert!(browse_hits.iter().all(|h| h.item.id != v1.id && h.item.id != v2.id));

        // Forgetting v3 restores v2 as the active decision (v1 remains superseded by v2).
        assert!(forget(&paths, &v3.id).unwrap());
        let after_forget = recall(
            &paths,
            &RecallQuery {
                query: "Primary database engine".to_string(),
                namespace: Some("arch".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(after_forget.len(), 1);
        assert_eq!(after_forget[0].item.id, v2.id);
    }

    #[test]
    fn test_memory_history_chain_and_cycle_safety() {
        let (_dir, paths) = test_paths();

        let v1 = remember(
            &paths,
            RememberRequest {
                content: "Decision v1".to_string(),
                namespace: Some("history".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let v2 = remember(
            &paths,
            RememberRequest {
                content: "Decision v2".to_string(),
                namespace: Some("history".to_string()),
                supersedes: Some(v1.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let v3 = remember(
            &paths,
            RememberRequest {
                content: "Decision v3".to_string(),
                namespace: Some("history".to_string()),
                supersedes: Some(v2.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let full_chain = memory_history(&paths, &v3.id).unwrap();
        let chain_ids: Vec<&str> = full_chain.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(chain_ids, vec![v3.id.as_str(), v2.id.as_str(), v1.id.as_str()]);

        assert!(memory_history(&paths, "   ").unwrap().is_empty());
        assert!(memory_history(&paths, "mem-missing").unwrap().is_empty());

        // Broken link terminates cleanly after forgetting v1.
        assert!(forget(&paths, &v1.id).unwrap());
        let partial_chain = memory_history(&paths, &v3.id).unwrap();
        let partial_ids: Vec<&str> = partial_chain.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(partial_ids, vec![v3.id.as_str(), v2.id.as_str()]);

        // Malformed cyclic chains (self-cycle, 2-node cycle, lasso) must never loop infinitely.
        let now = Utc::now().to_rfc3339();
        let make_node = |id: &str, sup: Option<&str>| MemoryItem {
            id: id.to_string(),
            content: format!("node {id}"),
            title: format!("node {id}"),
            kind: MemoryKind::Semantic,
            namespace: "cycle".to_string(),
            tags: Vec::new(),
            source_agent: "user".to_string(),
            source_ref: None,
            importance: 0.7,
            pinned: false,
            created_at: now.clone(),
            updated_at: now.clone(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: sup.map(str::to_string),
            content_hash: sha256_hex(id),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        save_all_memories(
            &paths,
            &[
                make_node("mem-self", Some("mem-self")),
                make_node("mem-a", Some("mem-b")),
                make_node("mem-b", Some("mem-a")),
                make_node("mem-entry", Some("mem-a")),
            ],
        )
        .unwrap();

        let self_hist: Vec<String> = memory_history(&paths, "mem-self")
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(self_hist, vec!["mem-self"]);

        let two_cycle: Vec<String> = memory_history(&paths, "mem-a")
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(two_cycle, vec!["mem-a", "mem-b"]);

        let lasso: Vec<String> = memory_history(&paths, "mem-entry")
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(lasso, vec!["mem-entry", "mem-a", "mem-b"]);
    }

    #[test]
    fn test_remember_many_atomicity_and_dedup() {
        let (_dir, paths) = test_paths();

        // Empty batch is a no-op and does not create the vault file.
        assert!(remember_many(&paths, Vec::new()).unwrap().is_empty());
        assert!(!memories_file(&paths).exists());

        let existing = remember(
            &paths,
            RememberRequest {
                content: "Use Rust 2021 edition".to_string(),
                namespace: Some("eng".to_string()),
                tags: vec!["rust".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        // Failing batch (contains empty content) must write nothing to disk.
        let bad_batch = remember_many(
            &paths,
            vec![
                RememberRequest {
                    content: "Should not be persisted".to_string(),
                    namespace: Some("eng".to_string()),
                    ..Default::default()
                },
                RememberRequest {
                    content: "   \t\n ".to_string(),
                    namespace: Some("eng".to_string()),
                    ..Default::default()
                },
            ],
        );
        assert!(bad_batch.is_err());
        let after_fail = load_all_memories(&paths).unwrap();
        assert_eq!(after_fail.len(), 1);
        assert_eq!(after_fail[0].id, existing.id);

        // Valid batch deduplicates against both persisted records and earlier batch items,
        // separates different namespaces, and redacts secrets.
        let saved = remember_many(
            &paths,
            vec![
                RememberRequest {
                    content: "  Use Rust 2021 edition  ".to_string(),
                    namespace: Some("eng".to_string()),
                    tags: vec!["toolchain".to_string()],
                    pinned: true,
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch fact alpha".to_string(),
                    namespace: Some("eng".to_string()),
                    tags: vec!["alpha".to_string()],
                    importance: Some(0.6),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch fact alpha".to_string(),
                    namespace: Some("eng".to_string()),
                    tags: vec!["beta".to_string()],
                    importance: Some(0.9),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch fact alpha".to_string(),
                    namespace: Some("ops".to_string()),
                    ..Default::default()
                },
                RememberRequest {
                    content: concat!("Prod key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456").to_string(),
                    namespace: Some("ops".to_string()),
                    ..Default::default()
                },
            ],
        )
        .unwrap();

        assert_eq!(saved.len(), 5);
        assert_eq!(saved[0].id, existing.id);
        assert!(saved[0].pinned);
        assert_eq!(saved[0].tags, vec!["rust", "toolchain"]);

        assert_eq!(saved[1].id, saved[2].id);
        assert_eq!(saved[1].tags, vec!["alpha", "beta"]);
        assert!((saved[2].importance - 0.9).abs() < f32::EPSILON);

        assert_ne!(saved[3].id, saved[1].id);
        assert_eq!(saved[3].namespace, "ops");
        assert_eq!(saved[4].content, "Prod key [REDACTED]");

        assert_eq!(load_all_memories(&paths).unwrap().len(), 4);
    }

    #[test]
    fn test_memory_stats_per_namespace() {
        let (_dir, paths) = test_paths();
        assert!(memory_stats(&paths).unwrap().is_empty());

        let v1 = remember(
            &paths,
            RememberRequest {
                content: "Old deployment strategy".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let _v2 = remember(
            &paths,
            RememberRequest {
                content: "New blue-green deployment strategy".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                supersedes: Some(v1.id),
                ..Default::default()
            },
        )
        .unwrap();

        let _bug = remember(
            &paths,
            RememberRequest {
                content: "Fix UTF-8 char boundary panic in Thai snippet".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("work".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let exp = remember(
            &paths,
            RememberRequest {
                content: "Temporary Q3 release freeze".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        let _pref = remember(
            &paths,
            RememberRequest {
                content: "Prefer concise Thai explanations".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("personal".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Force `exp` strictly into the past.
        let mut all = load_all_memories(&paths).unwrap();
        for item in &mut all {
            if item.id == exp.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let stats = memory_stats(&paths).unwrap();
        assert_eq!(stats.len(), 2);

        assert_eq!(stats[0].namespace, "personal");
        assert_eq!(stats[0].total, 1);
        assert_eq!(stats[0].active, 1);
        assert_eq!(stats[0].pinned, 0);
        assert_eq!(stats[0].superseded, 0);
        assert_eq!(stats[0].expired, 0);
        assert_eq!(stats[0].by_kind.get("preference"), Some(&1));

        assert_eq!(stats[1].namespace, "work");
        assert_eq!(stats[1].total, 4);
        assert_eq!(stats[1].active, 2);
        assert_eq!(stats[1].pinned, 2);
        assert_eq!(stats[1].superseded, 1);
        assert_eq!(stats[1].expired, 1);
        assert_eq!(stats[1].by_kind.get("decision"), Some(&2));
        assert_eq!(stats[1].by_kind.get("bug_fix"), Some(&1));
        assert_eq!(stats[1].by_kind.get("semantic"), Some(&1));
    }

    #[test]
    fn test_find_potential_conflicts_near_duplicates_and_thai_en_contradictions() {
        let (_dir, paths) = test_paths();

        // Empty vault has no conflicts.
        assert!(find_potential_conflicts(&paths, None, 0.5)
            .unwrap()
            .is_empty());

        // English Decision contradiction (positive vs "never").
        let en_pos = remember(
            &paths,
            RememberRequest {
                content: "Always use PostgreSQL for primary application storage".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let en_neg = remember(
            &paths,
            RememberRequest {
                content: "Never use PostgreSQL for primary application storage".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Semantic near-duplicate pair in the same namespace.
        let dup_a = remember(
            &paths,
            RememberRequest {
                content: "Rust hybrid search combines BM25 and vector similarity".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let dup_b = remember(
            &paths,
            RememberRequest {
                content: "Rust hybrid search combines BM25 and dense vector similarity".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Thai Decision/Preference contradiction ("ใช้..." vs "ห้ามใช้...").
        let th_pos = remember(
            &paths,
            RememberRequest {
                content: "ใช้ฐานข้อมูลหลักแบบรวมศูนย์สำหรับการเก็บข้อมูลลูกค้า".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("thai_ops".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let th_neg = remember(
            &paths,
            RememberRequest {
                content: "ห้ามใช้ฐานข้อมูลหลักแบบรวมศูนย์สำหรับการเก็บข้อมูลลูกค้า".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("thai_ops".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Cross-namespace copy should NOT conflict with "arch".
        let isolated_item = remember(
            &paths,
            RememberRequest {
                content: "Never use PostgreSQL for primary application storage".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("isolated".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Superseded memory should be ignored.
        let old_v1 = remember(
            &paths,
            RememberRequest {
                content: "Don't enable automatic schema migration on server startup".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let _new_v2 = remember(
            &paths,
            RememberRequest {
                content: "Enable automatic schema migration on server startup".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                supersedes: Some(old_v1.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Expired memory should also be ignored.
        let exp = remember(
            &paths,
            RememberRequest {
                content: "Always use PostgreSQL for primary application storage daily".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        // Inject an identical content_hash clone in "isolated" to verify identical hashes are skipped.
        let mut all = load_all_memories(&paths).unwrap();
        let mut same_hash_clone = isolated_item.clone();
        same_hash_clone.id = "mem-samehash001".to_string();
        all.push(same_hash_clone);
        for item in &mut all {
            if item.id == exp.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            }
        }
        save_all_memories(&paths, &all).unwrap();

        assert!(has_negation_cue("don't use legacy parser"));
        assert!(has_negation_cue("use sqlx instead of diesel"));
        assert!(has_negation_cue("ไม่ใช้แคชแบบเก่าในระบบ"));
        assert!(!has_negation_cue("use postgresql for storage"));

        let conflicts = find_potential_conflicts(&paths, None, 0.5).unwrap();
        assert_eq!(conflicts.len(), 3);

        // Strictly sorted descending by similarity.
        assert!(conflicts.windows(2).all(|w| w[0].similarity >= w[1].similarity));

        let matches_pair = |c: &MemoryConflict, a: &str, b: &str| {
            (c.id_a == a && c.id_b == b) || (c.id_a == b && c.id_b == a)
        };

        let th_conflict = conflicts
            .iter()
            .find(|c| matches_pair(c, &th_pos.id, &th_neg.id))
            .expect("expected Thai contradiction conflict");
        assert_eq!(th_conflict.namespace, "thai_ops");
        assert!(th_conflict.reason.contains("high-priority contradiction"));

        let en_conflict = conflicts
            .iter()
            .find(|c| matches_pair(c, &en_pos.id, &en_neg.id))
            .expect("expected English contradiction conflict");
        assert_eq!(en_conflict.namespace, "arch");
        assert!(en_conflict.reason.contains("high-priority contradiction"));

        let dup_conflict = conflicts
            .iter()
            .find(|c| matches_pair(c, &dup_a.id, &dup_b.id))
            .expect("expected near-duplicate conflict");
        assert_eq!(dup_conflict.namespace, "arch");
        assert!(dup_conflict.reason.contains("near-duplicate"));

        // Identical hash clone, expired item, and superseded item must not appear.
        assert!(conflicts
            .iter()
            .all(|c| c.id_a != "mem-samehash001" && c.id_b != "mem-samehash001"));
        assert!(conflicts
            .iter()
            .all(|c| c.id_a != exp.id && c.id_b != exp.id));
        assert!(conflicts
            .iter()
            .all(|c| c.id_a != old_v1.id && c.id_b != old_v1.id));

        // Namespace filter restricts results to the requested namespace.
        let arch_only = find_potential_conflicts(&paths, Some("arch"), 0.5).unwrap();
        assert_eq!(arch_only.len(), 2);
        assert!(arch_only.iter().all(|c| c.namespace == "arch"));

        // Threshold clamping at 0.99 filters out all partial overlaps.
        assert!(find_potential_conflicts(&paths, None, 2.0)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_find_potential_conflicts_caps_at_50_pairs() {
        let (_dir, paths) = test_paths();

        // 12 overlapping memories yield C(12, 2) = 66 candidate pairs, capped at 50.
        let reqs: Vec<RememberRequest> = (0..12)
            .map(|i| RememberRequest {
                content: format!(
                    "Standardize Rust workspace clippy lints and unit test policy variant{i}"
                ),
                kind: Some(MemoryKind::Decision),
                namespace: Some("cap_test".to_string()),
                ..Default::default()
            })
            .collect();
        remember_many(&paths, reqs).unwrap();

        let conflicts = find_potential_conflicts(&paths, Some("cap_test"), 0.1).unwrap();
        assert_eq!(conflicts.len(), 50);
        assert!(conflicts.windows(2).all(|w| w[0].similarity >= w[1].similarity));
    }

    #[test]
    fn test_export_memories_markdown_grouping_frontmatter_and_filters() {
        let (_dir, paths) = test_paths();

        // Empty vault still renders clean YAML-frontmatter Markdown.
        let empty_md = export_memories_markdown(&paths, None).unwrap();
        assert!(empty_md.starts_with("---\n"));
        assert!(empty_md.contains("total_active: 0"));
        assert!(empty_md.contains("namespaces: []"));
        assert!(empty_md.contains("_No active memories found._"));

        // Populate multiple namespaces, kinds, pinned vs unpinned, superseded, and expired items.
        let old_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Legacy DB choice".to_string()),
                content: "Use MySQL 5.7 for analytics".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let pinned_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Primary DB choice".to_string()),
                content: "Use PostgreSQL 17 with WAL enabled.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                tags: vec!["postgres".to_string(), "core db".to_string()],
                source_agent: Some("claude".to_string()),
                source_ref: Some("docs/adr/001.md".to_string()),
                importance: Some(0.95),
                pinned: true,
                supersedes: Some(old_dec.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let unpinned_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Secondary cache choice".to_string()),
                content: "Use local LRU cache for hot queries.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.7),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        let _bug = remember(
            &paths,
            RememberRequest {
                title: Some("Fix Thai char boundary slicing".to_string()),
                content: "Always use truncate_chars instead of byte slicing.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("arch".to_string()),
                tags: vec!["utf8".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        let _thai_pref = remember(
            &paths,
            RememberRequest {
                title: Some("แนวทางการตอบภาษาไทย".to_string()),
                content: "ตอบเป็นภาษาไทยแบบกระชับพร้อมยกตัวอย่างคำสั่งจริง".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("thai_notes".to_string()),
                tags: vec!["ภาษาไทย".to_string()],
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let exp = remember(
            &paths,
            RememberRequest {
                title: Some("Expired freeze".to_string()),
                content: "Temporary freeze note that expired".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("arch".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        // Force `exp` into the past and ensure `unpinned_dec` has a strictly newer timestamp
        // than `pinned_dec` so pinned-first ordering is explicitly verified.
        let mut all = load_all_memories(&paths).unwrap();
        let now = Utc::now();
        for item in &mut all {
            if item.id == exp.id {
                item.expires_at = Some((now - Duration::minutes(15)).to_rfc3339());
            } else if item.id == pinned_dec.id {
                item.updated_at = (now - Duration::days(5)).to_rfc3339();
            } else if item.id == unpinned_dec.id {
                item.updated_at = now.to_rfc3339();
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let md = export_memories_markdown(&paths, None).unwrap();
        assert!(md.starts_with("---\n"));
        assert!(md.contains("namespace_filter: \"all\""));
        assert!(md.contains("total_active: 4"));
        assert!(md.contains("  - \"arch\""));
        assert!(md.contains("  - \"thai_notes\""));
        assert!(md.contains("## Namespace: `arch`"));
        assert!(md.contains("## Namespace: `thai_notes`"));
        assert!(md.contains("### Decisions (`decision`)"));
        assert!(md.contains("### Bug Fixes (`bug_fix`)"));
        assert!(md.contains("### Preferences (`preference`)"));
        assert!(md.contains("#### [PINNED] Primary DB choice"));
        assert!(md.contains("#postgres #core-db"));
        assert!(md.contains("#ภาษาไทย"));
        assert!(md.contains("- **Source Ref**: `docs/adr/001.md`"));
        assert!(md.contains(&format!("**Supersedes**: `{}`", old_dec.id)));
        assert!(md.contains("ตอบเป็นภาษาไทยแบบกระชับพร้อมยกตัวอย่างคำสั่งจริง"));

        // Superseded and expired memories must be omitted from the export.
        assert!(!md.contains("Use MySQL 5.7 for analytics"));
        assert!(!md.contains("Temporary freeze note that expired"));

        // Namespaces sorted alphabetically and pinned items precede unpinned items.
        let arch_pos = md.find("## Namespace: `arch`").unwrap();
        let thai_pos = md.find("## Namespace: `thai_notes`").unwrap();
        assert!(arch_pos < thai_pos);

        let pinned_pos = md.find(&pinned_dec.id).unwrap();
        let unpinned_pos = md.find(&unpinned_dec.id).unwrap();
        assert!(pinned_pos < unpinned_pos);

        // Namespace filter exports only that namespace.
        let filtered = export_memories_markdown(&paths, Some("thai_notes")).unwrap();
        assert!(filtered.contains("namespace_filter: \"thai_notes\""));
        assert!(filtered.contains("total_active: 1"));
        assert!(filtered.contains("## Namespace: `thai_notes`"));
        assert!(!filtered.contains("## Namespace: `arch`"));
    }

    #[test]
    fn test_update_memory_partial_updates_and_persistence() {
        let (_dir, paths) = test_paths();

        let initial = remember(
            &paths,
            RememberRequest {
                title: Some("Original title".to_string()),
                content: "Initial architecture note".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                tags: vec!["rust".to_string(), "cli".to_string()],
                importance: Some(0.5),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        // Backdate updated_at so we can deterministically verify it advances.
        let old_updated_at = (Utc::now() - Duration::minutes(5)).to_rfc3339();
        let mut all = load_all_memories(&paths).unwrap();
        all[0].updated_at = old_updated_at.clone();
        save_all_memories(&paths, &all).unwrap();

        // Partial update #1: title, importance (clamped to 1.0), and pinned only.
        let updated = update_memory(
            &paths,
            &initial.id,
            UpdateMemoryRequest {
                title: Some("  Updated title  ".to_string()),
                importance: Some(1.75),
                pinned: Some(true),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected existing memory to be updated");

        assert_eq!(updated.id, initial.id);
        assert_eq!(updated.created_at, initial.created_at);
        assert_eq!(updated.content, initial.content);
        assert_eq!(updated.content_hash, initial.content_hash);
        assert_eq!(updated.title, "Updated title");
        assert_eq!(updated.kind, MemoryKind::Semantic);
        assert_eq!(updated.namespace, "work");
        assert_eq!(updated.tags, vec!["rust", "cli"]);
        assert!((updated.importance - 1.0).abs() < f32::EPSILON);
        assert!(updated.pinned);
        assert_ne!(updated.updated_at, old_updated_at);

        // Partial update #2: kind, namespace, normalized tags, importance (clamped to 0.0), pinned.
        let updated2 = update_memory(
            &paths,
            &initial.id,
            UpdateMemoryRequest {
                kind: Some(MemoryKind::Decision),
                namespace: Some("  arch  ".to_string()),
                tags: Some(vec![
                    " brain ".to_string(),
                    "BRAIN".to_string(),
                    "edit".to_string(),
                    "   ".to_string(),
                ]),
                importance: Some(-0.4),
                pinned: Some(false),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected existing memory to be updated");

        assert_eq!(updated2.title, "Updated title");
        assert_eq!(updated2.content, initial.content);
        assert_eq!(updated2.kind, MemoryKind::Decision);
        assert_eq!(updated2.namespace, "arch");
        assert_eq!(updated2.tags, vec!["brain", "edit"]);
        assert!(updated2.importance.abs() < f32::EPSILON);
        assert!(!updated2.pinned);

        // Reload from disk to verify atomic persistence.
        let reloaded = load_all_memories(&paths).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].id, initial.id);
        assert_eq!(reloaded[0].title, "Updated title");
        assert_eq!(reloaded[0].kind, MemoryKind::Decision);
        assert_eq!(reloaded[0].namespace, "arch");
        assert_eq!(reloaded[0].tags, vec!["brain", "edit"]);
        assert!(reloaded[0].importance.abs() < f32::EPSILON);
        assert!(!reloaded[0].pinned);
    }

    #[test]
    fn test_update_memory_redacts_secrets_and_recalculates_hash() {
        let (_dir, paths) = test_paths();

        let initial = remember(
            &paths,
            RememberRequest {
                title: Some("Deploy config".to_string()),
                content: "Initial note about deployment".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let original_hash = initial.content_hash.clone();

        let updated = update_memory(
            &paths,
            &initial.id,
            UpdateMemoryRequest {
                title: Some(
                    concat!("Production key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456").to_string(),
                ),
                content: Some(concat!(
                    "Connect to postgres", "://app_admin:SuperSecret99!@db.local:5432/panya ",
                    "with ghp", "_1234567890abcdefghijklmnopqrstuvwxyz"
                )
                .to_string()),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected existing memory to be updated");

        assert_eq!(updated.title, "Production key [REDACTED]");
        assert!(updated
            .content
            .contains("postgres://app_admin:[REDACTED]@db.local:5432/panya"));
        assert!(!updated.content.contains("SuperSecret99!"));
        assert!(!updated.content.contains("ghp_1234567890"));
        assert_ne!(updated.content_hash, original_hash);
        assert_eq!(updated.content_hash, sha256_hex(&updated.content));

        let raw_file = fs::read_to_string(memories_file(&paths)).unwrap();
        assert!(!raw_file.contains("SuperSecret99!"));
        assert!(!raw_file.contains(concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456")));
        assert!(!raw_file.contains(concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz")));
    }

    #[test]
    fn test_update_memory_missing_id_and_empty_content_rejected() {
        let (_dir, paths) = test_paths();

        assert!(update_memory(&paths, "mem-doesnotexist", UpdateMemoryRequest::default())
            .unwrap()
            .is_none());
        assert!(update_memory(&paths, "   ", UpdateMemoryRequest::default())
            .unwrap()
            .is_none());

        let saved = remember(
            &paths,
            RememberRequest {
                content: "Keep this intact".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        assert!(update_memory(&paths, "mem-missing123", UpdateMemoryRequest::default())
            .unwrap()
            .is_none());

        assert!(update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                content: Some(String::new()),
                ..Default::default()
            },
        )
        .is_err());

        assert!(update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                content: Some("  \n\t ".to_string()),
                ..Default::default()
            },
        )
        .is_err());

        let reloaded = load_all_memories(&paths).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].content, saved.content);
        assert_eq!(reloaded[0].content_hash, saved.content_hash);
        assert_eq!(reloaded[0].updated_at, saved.updated_at);
    }

    #[test]
    fn test_list_tags_with_counts_empty_store() {
        let (_dir, paths) = test_paths();

        assert!(list_tags_with_counts(&paths, None).unwrap().is_empty());
        assert!(list_tags_with_counts(&paths, Some("work"))
            .unwrap()
            .is_empty());

        remember(
            &paths,
            RememberRequest {
                content: "Untagged active note".to_string(),
                namespace: Some("work".to_string()),
                tags: vec!["   ".to_string(), String::new()],
                ..Default::default()
            },
        )
        .unwrap();

        assert!(list_tags_with_counts(&paths, None).unwrap().is_empty());
        assert!(list_tags_with_counts(&paths, Some("work"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_list_tags_with_counts_namespaces_and_exclusions() {
        let (_dir, paths) = test_paths();

        remember(
            &paths,
            RememberRequest {
                content: "Work CLI design note".to_string(),
                namespace: Some("work".to_string()),
                tags: vec![
                    "Rust".to_string(),
                    "  CLI  ".to_string(),
                    "zeta".to_string(),
                    "   ".to_string(),
                ],
                ..Default::default()
            },
        )
        .unwrap();

        let superseded = remember(
            &paths,
            RememberRequest {
                content: "Old architecture decision".to_string(),
                namespace: Some("work".to_string()),
                tags: vec!["rust".to_string(), "superseded-only".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        let replacement = remember(
            &paths,
            RememberRequest {
                content: "New architecture decision".to_string(),
                namespace: Some("work".to_string()),
                tags: vec!["RUST".to_string(), "alpha".to_string()],
                supersedes: Some(superseded.id),
                ..Default::default()
            },
        )
        .unwrap();

        let expired = remember(
            &paths,
            RememberRequest {
                content: "Temporary sprint reminder".to_string(),
                namespace: Some("work".to_string()),
                tags: vec![
                    "rust".to_string(),
                    "cli".to_string(),
                    "expired-only".to_string(),
                ],
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        remember(
            &paths,
            RememberRequest {
                content: "Personal Thai Rust notes".to_string(),
                namespace: Some("personal".to_string()),
                tags: vec![
                    "rust".to_string(),
                    "cli".to_string(),
                    "ภาษาไทย".to_string(),
                ],
                ..Default::default()
            },
        )
        .unwrap();

        // Force `expired` strictly into the past and inject unnormalized duplicate
        // tags on `replacement` to verify per-memory deduplication during aggregation.
        let mut all = load_all_memories(&paths).unwrap();
        for item in &mut all {
            if item.id == expired.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            } else if item.id == replacement.id {
                item.tags = vec![
                    " RUST ".to_string(),
                    "rust".to_string(),
                    "Alpha".to_string(),
                    "ALPHA".to_string(),
                    "  ".to_string(),
                ];
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let expected_all = vec![
            ("rust".to_string(), 3),
            ("cli".to_string(), 2),
            ("alpha".to_string(), 1),
            ("zeta".to_string(), 1),
            ("ภาษาไทย".to_string(), 1),
        ];
        assert_eq!(list_tags_with_counts(&paths, None).unwrap(), expected_all);
        assert_eq!(
            list_tags_with_counts(&paths, Some("   ")).unwrap(),
            expected_all
        );

        let expected_work = vec![
            ("rust".to_string(), 2),
            ("alpha".to_string(), 1),
            ("cli".to_string(), 1),
            ("zeta".to_string(), 1),
        ];
        assert_eq!(
            list_tags_with_counts(&paths, Some("work")).unwrap(),
            expected_work
        );
        assert_eq!(
            list_tags_with_counts(&paths, Some("WORK")).unwrap(),
            expected_work
        );

        assert_eq!(
            list_tags_with_counts(&paths, Some("personal")).unwrap(),
            vec![
                ("cli".to_string(), 1),
                ("rust".to_string(), 1),
                ("ภาษาไทย".to_string(), 1),
            ]
        );

        assert!(list_tags_with_counts(&paths, Some("nonexistent"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_secret_redaction_in_tags_source_agent_source_ref_and_metadata() {
        let (_dir, paths) = test_paths();

        let openai_key = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let gh_token = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
        let aws_key = concat!("AK", "IAIOSFODNN7EXAMPLE");
        let bearer = "Bearer abcdefghij0123456789._~+/-";
        let db_url = concat!("postgres", "://app_admin:SuperSecret99!@db.local:5432/panya");

        let saved = remember(
            &paths,
            RememberRequest {
                content: "Routine architecture decision".to_string(),
                namespace: Some(format!("proj-{openai_key}")),
                tags: vec![
                    "security".to_string(),
                    gh_token.to_string(),
                    format!("key:{openai_key}"),
                ],
                source_agent: Some(format!("agent-{aws_key}")),
                source_ref: Some(db_url.to_string()),
                metadata: BTreeMap::from([
                    ("project".to_string(), bearer.to_string()),
                    ("token".to_string(), gh_token.to_string()),
                    (format!("k-{aws_key}"), "value".to_string()),
                ]),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(saved.namespace, "proj-[REDACTED]");
        assert_eq!(
            saved.tags,
            vec!["security", "[REDACTED]", "key:[REDACTED]"]
        );
        assert_eq!(saved.source_agent, "agent-[REDACTED]");
        assert_eq!(
            saved.source_ref.as_deref(),
            Some("postgres://app_admin:[REDACTED]@db.local:5432/panya")
        );
        assert_eq!(
            saved.metadata.get("project").map(String::as_str),
            Some("Bearer [REDACTED]")
        );
        assert_eq!(
            saved.metadata.get("token").map(String::as_str),
            Some("[REDACTED]")
        );
        assert_eq!(
            saved.metadata.get("k-[REDACTED]").map(String::as_str),
            Some("value")
        );

        let updated = update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                namespace: Some(format!("ns-{aws_key}")),
                tags: Some(vec![format!("secret-{gh_token}")]),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected memory to update");

        assert_eq!(updated.namespace, "ns-[REDACTED]");
        assert_eq!(updated.tags, vec!["secret-[REDACTED]"]);

        let raw_file = fs::read_to_string(memories_file(&paths)).unwrap();
        for leaked in [openai_key, gh_token, aws_key, "SuperSecret99!", "abcdefghij0123456789"] {
            assert!(
                !raw_file.contains(leaked),
                "raw vault file leaked secret fragment: {leaked}"
            );
        }
    }

    #[test]
    fn test_namespace_validation_rejects_traversal_control_and_oversized() {
        let (_dir, paths) = test_paths();

        let base = remember(
            &paths,
            RememberRequest {
                content: "Valid baseline memory".to_string(),
                namespace: Some("work space".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(base.namespace, "work space");

        // Thai and exact max-length namespaces are allowed.
        let thai_ns = remember(
            &paths,
            RememberRequest {
                content: "Thai namespace memory".to_string(),
                namespace: Some("โปรเจกต์-ไทย".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(thai_ns.namespace, "โปรเจกต์-ไทย");

        let max_ns = "n".repeat(MAX_NAMESPACE_CHARS);
        let max_ns_item = remember(
            &paths,
            RememberRequest {
                content: "Exact max namespace length".to_string(),
                namespace: Some(max_ns.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(max_ns_item.namespace, max_ns);

        let oversized_ns = "x".repeat(MAX_NAMESPACE_CHARS + 1);
        let invalid_namespaces = [
            "../etc/passwd",
            "..\\windows",
            "team/sub",
            "team\\sub",
            "..",
            ".",
            "team\0prod",
            "team\n---\nevil: true",
            "team\r\nprod",
            "team\u{2028}prod",
            "team\x1b[31m",
            oversized_ns.as_str(),
        ];

        for bad_ns in invalid_namespaces {
            assert!(
                remember(
                    &paths,
                    RememberRequest {
                        content: "Should be rejected".to_string(),
                        namespace: Some(bad_ns.to_string()),
                        ..Default::default()
                    },
                )
                .is_err(),
                "remember should reject namespace {bad_ns:?}"
            );

            assert!(
                update_memory(
                    &paths,
                    &base.id,
                    UpdateMemoryRequest {
                        namespace: Some(bad_ns.to_string()),
                        ..Default::default()
                    },
                )
                .is_err(),
                "update_memory should reject namespace {bad_ns:?}"
            );
        }

        // Batch containing a traversal namespace writes nothing.
        let count_before = load_all_memories(&paths).unwrap().len();
        assert!(remember_many(
            &paths,
            vec![
                RememberRequest {
                    content: "Batch valid item".to_string(),
                    namespace: Some("clean".to_string()),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch bad namespace item".to_string(),
                    namespace: Some("../escape".to_string()),
                    ..Default::default()
                },
            ],
        )
        .is_err());
        assert_eq!(load_all_memories(&paths).unwrap().len(), count_before);
    }

    #[test]
    fn test_oversized_content_tags_and_batch_bounds() {
        let (_dir, paths) = test_paths();

        // Exact 64 KiB content succeeds; 64 KiB + 1 byte is rejected.
        let exact_content = "a".repeat(MAX_MEMORY_CONTENT_BYTES);
        let saved = remember(
            &paths,
            RememberRequest {
                content: exact_content,
                namespace: Some("bounds".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let oversized_content = "a".repeat(MAX_MEMORY_CONTENT_BYTES + 1);
        assert!(remember(
            &paths,
            RememberRequest {
                content: oversized_content.clone(),
                namespace: Some("bounds".to_string()),
                ..Default::default()
            },
        )
        .is_err());
        assert!(update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                content: Some(oversized_content),
                ..Default::default()
            },
        )
        .is_err());

        // Exact 64 tags of 128 chars succeed; 65 tags or a 129-char tag fail.
        let exact_tags: Vec<String> = (0..MAX_TAGS_PER_MEMORY)
            .map(|i| format!("tag-{i}"))
            .collect();
        let tagged = remember(
            &paths,
            RememberRequest {
                content: "Max tags boundary check".to_string(),
                namespace: Some("bounds".to_string()),
                tags: exact_tags,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tagged.tags.len(), MAX_TAGS_PER_MEMORY);

        let too_many_tags: Vec<String> = (0..=MAX_TAGS_PER_MEMORY)
            .map(|i| format!("tag-{i}"))
            .collect();
        assert!(remember(
            &paths,
            RememberRequest {
                content: "Too many tags".to_string(),
                tags: too_many_tags.clone(),
                ..Default::default()
            },
        )
        .is_err());
        assert!(update_memory(
            &paths,
            &tagged.id,
            UpdateMemoryRequest {
                tags: Some(too_many_tags),
                ..Default::default()
            },
        )
        .is_err());

        let exact_len_tag = "t".repeat(MAX_TAG_CHARS);
        assert!(remember(
            &paths,
            RememberRequest {
                content: "Exact max tag length".to_string(),
                tags: vec![exact_len_tag],
                ..Default::default()
            },
        )
        .is_ok());
        assert!(remember(
            &paths,
            RememberRequest {
                content: "Oversized tag".to_string(),
                tags: vec!["t".repeat(MAX_TAG_CHARS + 1)],
                ..Default::default()
            },
        )
        .is_err());

        // remember_many batch > 500 items is rejected without modifying disk.
        let before_batch = load_all_memories(&paths).unwrap().len();
        let oversized_batch: Vec<RememberRequest> = (0..=MAX_REMEMBER_BATCH_SIZE)
            .map(|i| RememberRequest {
                content: format!("Batch item {i}"),
                namespace: Some("batch".to_string()),
                ..Default::default()
            })
            .collect();
        assert!(remember_many(&paths, oversized_batch).is_err());
        assert_eq!(load_all_memories(&paths).unwrap().len(), before_batch);
    }

    #[test]
    fn test_export_memories_markdown_frontmatter_and_injection_safety() {
        let (_dir, paths) = test_paths();

        let now = Utc::now().to_rfc3339();
        let gh_token = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz");
        // Simulate a legacy/tampered JSONL record containing frontmatter and Markdown payloads.
        let crafted = MemoryItem {
            id: "mem-inject`1\n## Fake".to_string(),
            content: concat!(
                "Safe intro line\n",
                "---\n",
                "<script>alert(1)</script>\n",
                "[click](javascript:alert(1))\n",
                "Keep Rust Vec<String> intact."
            )
            .to_string(),
            title: "# Fake H1\n---\nTitle <script>x</script> [link](javascript:alert(1))"
                .to_string(),
            kind: MemoryKind::Decision,
            namespace: "evil\"\n---\nadmin: true".to_string(),
            tags: vec![
                "safe-tag".to_string(),
                "bad\n---\n# Injected".to_string(),
                "[evil](javascript:alert(1))".to_string(),
                "<script>bad</script>".to_string(),
                gh_token.to_string(),
            ],
            source_agent: "bot` [x](javascript:alert(1))".to_string(),
            source_ref: Some("ref`\n## Injected".to_string()),
            importance: 0.9,
            pinned: true,
            created_at: now.clone(),
            updated_at: now,
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("crafted"),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        save_all_memories(&paths, &[crafted]).unwrap();

        let md = export_memories_markdown(&paths, None).unwrap();
        assert!(md.starts_with("---\n"));

        // Frontmatter must close cleanly at the first `\n---\n` with no injected YAML keys or `---`.
        let rest = md.strip_prefix("---\n").unwrap();
        let (frontmatter, body) = rest
            .split_once("\n---\n")
            .expect("expected single YAML frontmatter block");
        assert!(!frontmatter.contains("---"));
        assert!(!frontmatter.lines().any(|line| line.trim_start().starts_with("admin:")));
        assert!(frontmatter.contains("  - \"evil\\\" - - - admin: true\""));

        // Body must neutralize raw HTML scripts, javascript: links, bare `---` lines, and secrets.
        assert!(!md.contains("<script>"));
        assert!(!md.contains("</script>"));
        assert!(!body.contains("[link](javascript:"));
        assert!(!body.contains("[click](javascript:"));
        assert!(!body.contains("[evil](javascript:"));
        assert!(body.contains("[link]\\(javascript:alert(1))"));
        assert!(body.contains("[click]\\(javascript:alert(1))"));
        assert!(body.contains("``bot` [x](javascript:alert(1))``"));
        assert!(body.contains("``ref` ## Injected``"));
        assert!(!md.contains(gh_token));
        assert!(!body.lines().any(|line| line.trim() == "---"));
        assert!(body.contains("\\---"));
        assert!(body.contains("Keep Rust Vec<String> intact."));
        assert!(body.contains("#safe-tag"));
        assert!(!body.lines().any(|line| line == "## Injected" || line == "## Fake"));

        // Malicious namespace filter parameter must also be safely escaped in YAML frontmatter.
        let filtered =
            export_memories_markdown(&paths, Some("filt\"\n---\nevil: true")).unwrap();
        let filtered_rest = filtered.strip_prefix("---\n").unwrap();
        let (filtered_fm, _) = filtered_rest
            .split_once("\n---\n")
            .expect("expected frontmatter in filtered export");
        assert!(!filtered_fm.contains("---"));
        assert!(!filtered_fm.lines().any(|line| line.trim_start().starts_with("evil:")));
        assert!(filtered_fm.contains("namespace_filter: \"filt\\\" - - - evil: true\""));
    }

    #[test]
    fn test_corrupted_jsonl_recovery_across_read_update_and_forget() {
        let (_dir, paths) = test_paths();

        let m1 = remember(
            &paths,
            RememberRequest {
                title: Some("First valid memory".to_string()),
                content: "Keep first valid memory safe during JSONL recovery".to_string(),
                namespace: Some("recovery".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let m2 = remember(
            &paths,
            RememberRequest {
                title: Some("Second valid memory".to_string()),
                content: "Keep second valid memory safe during JSONL recovery".to_string(),
                namespace: Some("recovery".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let valid_lines: Vec<String> = fs::read_to_string(memories_file(&paths))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(valid_lines.len(), 2);

        // Interleave truncated JSON, garbage text, invalid UTF-8 bytes, and blank lines.
        let mut corrupted: Vec<u8> = Vec::new();
        corrupted.extend_from_slice(b"{\"id\":\"mem-truncated\",\"content\":\"cut off mid-write\n");
        corrupted.extend_from_slice(valid_lines[0].as_bytes());
        corrupted.push(b'\n');
        corrupted.extend_from_slice(b"not-json-at-all\n");
        corrupted.extend_from_slice(b"\xff\xfe{\"id\":\"mem-bad-utf8\",\"content\":\"bad\"}\n");
        corrupted.extend_from_slice(b"   \n");
        corrupted.extend_from_slice(valid_lines[1].as_bytes());
        corrupted.extend_from_slice(b"\n{\"truncated_eof\":");
        fs::write(memories_file(&paths), &corrupted).unwrap();

        // Read paths skip corrupted lines and recover both valid records.
        let loaded = load_all_memories(&paths).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].id, m1.id);
        assert_eq!(loaded[1].id, m2.id);

        let hits = recall(
            &paths,
            &RecallQuery {
                query: "valid memory".to_string(),
                namespace: Some("recovery".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits.len(), 2);

        // Re-corrupt before update_memory to verify update preserves valid records.
        fs::write(memories_file(&paths), &corrupted).unwrap();
        let updated = update_memory(
            &paths,
            &m1.id,
            UpdateMemoryRequest {
                title: Some("First updated safely".to_string()),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected m1 to be updated");
        assert_eq!(updated.title, "First updated safely");

        let after_update = load_all_memories(&paths).unwrap();
        assert_eq!(after_update.len(), 2);
        assert!(after_update.iter().any(|item| item.id == m2.id));

        // Re-corrupt before forget to verify forget removes only m1 and keeps m2 intact.
        let mut corrupted_again = fs::read(memories_file(&paths)).unwrap();
        corrupted_again.extend_from_slice(b"{\"corrupted_tail\":\n");
        fs::write(memories_file(&paths), &corrupted_again).unwrap();

        assert!(forget(&paths, &m1.id).unwrap());
        let after_forget = load_all_memories(&paths).unwrap();
        assert_eq!(after_forget.len(), 1);
        assert_eq!(after_forget[0].id, m2.id);
        assert_eq!(after_forget[0].content, m2.content);
    }

    fn write_test_documents(paths: &StorePaths, docs: &[BrainDocument]) {
        fs::create_dir_all(&paths.brain).unwrap();
        let mut out = String::new();
        for doc in docs {
            out.push_str(&serde_json::to_string(doc).unwrap());
            out.push('\n');
        }
        fs::write(crate::brain::ingest::documents_file(paths), out).unwrap();
    }

    fn sample_doc(
        id: &str,
        title: &str,
        content: &str,
        kind: BrainDocKind,
        namespace: &str,
        source_path: Option<&str>,
    ) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind,
            namespace: namespace.to_string(),
            source: kind.as_str().to_string(),
            source_path: source_path.map(str::to_string),
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: Utc::now().to_rfc3339(),
            updated_at: Utc::now().to_rfc3339(),
            content_hash: sha256_hex(content),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn test_verify_quote_exact_match_in_documents_and_snippet_redaction() {
        let (_dir, paths) = test_paths();
        let secret = concat!("sk-", "testSecretToken1234567890abcdef");
        let docs = vec![
            sample_doc(
                "doc-primary",
                "Architecture Spec",
                &format!(
                    "Header notes with api_key={secret} before the rule. \
                     Always use atomic writes for JSONL vault durability. \
                     Trailing notes after the rule."
                ),
                BrainDocKind::Markdown,
                "eng",
                Some("docs/architecture.md"),
            ),
            sample_doc(
                "doc-secondary",
                "Runbook",
                "Runbook note: Always use atomic writes for JSONL vault durability.",
                BrainDocKind::Markdown,
                "eng",
                Some("docs/runbook.md"),
            ),
        ];
        write_test_documents(&paths, &docs);

        let res = verify_quote_in_sources(
            &paths,
            "Always use atomic writes for JSONL vault durability.",
            Some("docs/runbook.md"),
            None,
        )
        .unwrap();
        assert!(res.verified);
        assert_eq!(res.match_kind, "exact");
        assert_eq!(res.matched_doc_id.as_deref(), Some("doc-secondary"));
        assert_eq!(res.matched_source.as_deref(), Some("docs/runbook.md"));
        assert!(res.warning.is_none());
        assert!(res
            .snippet
            .as_deref()
            .is_some_and(|s| s.contains("atomic writes")));

        // Verify adjacent secret in doc-primary is redacted in the extracted snippet.
        let res_primary = verify_quote_in_sources(
            &paths,
            "Always use atomic writes for JSONL vault durability.",
            Some("docs/architecture.md"),
            None,
        )
        .unwrap();
        assert!(res_primary.verified);
        assert_eq!(res_primary.match_kind, "exact");
        assert_eq!(res_primary.matched_doc_id.as_deref(), Some("doc-primary"));
        let snippet = res_primary.snippet.as_deref().unwrap();
        assert!(snippet.contains("atomic writes"));
        assert!(!snippet.contains(secret));
        assert!(snippet.contains("[REDACTED]"));

        // Hinted source mismatch falls back to another allowed doc with a warning.
        let res_fallback = verify_quote_in_sources(
            &paths,
            "Trailing notes after the rule.",
            Some("docs/runbook.md"),
            None,
        )
        .unwrap();
        assert!(res_fallback.verified);
        assert_eq!(res_fallback.match_kind, "exact");
        assert_eq!(res_fallback.matched_doc_id.as_deref(), Some("doc-primary"));
        assert!(res_fallback
            .warning
            .as_deref()
            .is_some_and(|w| w.contains("docs/runbook.md")));
    }

    #[test]
    fn test_verify_quote_normalized_whitespace_nfc_and_thai_sara_am() {
        let (_dir, paths) = test_paths();
        // Document uses decomposed Thai Sara Am (`\u{0E4D}\u{0E32}` and `\u{0E4D}\u{0E49}\u{0E32}`),
        // NFD Latin (`Cafe\u{0301}`), mixed case, and irregular whitespace/newlines.
        let doc_text = "บันทึกโครงการ:\n\n  ระบบความจ\u{0E4D}\u{0E32}  และ  น\u{0E4D}\u{0E49}\u{0E32}หนัก\tของโมเดล\n\
                        CAFE\u{0301}   Pipeline\tDesign   for  Local AI";
        let docs = vec![sample_doc(
            "doc-thai-nfc",
            "Thai Normalization Note",
            doc_text,
            BrainDocKind::ObsidianNote,
            "thai",
            Some("notes/thai-spec.md"),
        )];
        write_test_documents(&paths, &docs);

        // Canonical composed Thai quote matches decomposed Sara Am + collapsed whitespace.
        let thai_res = verify_quote_in_sources(
            &paths,
            "ระบบความจำ และ น้ำหนัก ของโมเดล",
            None,
            None,
        )
        .unwrap();
        assert!(thai_res.verified);
        assert_eq!(thai_res.match_kind, "normalized");
        assert_eq!(thai_res.matched_doc_id.as_deref(), Some("doc-thai-nfc"));
        let thai_snippet = thai_res.snippet.as_deref().unwrap();
        assert!(thai_snippet.contains("ระบบความจำ"));
        assert!(thai_snippet.contains("น้ำหนัก"));

        // NFD/NFC + case-folded + collapsed-whitespace Latin quote.
        let nfc_res = verify_quote_in_sources(
            &paths,
            "café pipeline design for local ai",
            None,
            None,
        )
        .unwrap();
        assert!(nfc_res.verified);
        assert_eq!(nfc_res.match_kind, "normalized");
        assert_eq!(nfc_res.matched_doc_id.as_deref(), Some("doc-thai-nfc"));
        assert!(nfc_res
            .snippet
            .as_deref()
            .is_some_and(|s| s.contains("Pipeline Design")));
    }

    #[test]
    fn test_verify_quote_missing_hallucinated_and_no_quote() {
        let (_dir, paths) = test_paths();
        let docs = vec![
            sample_doc(
                "doc-real",
                "Real Spec",
                "Production runs on Rust 1.80 with Axum 0.7.",
                BrainDocKind::Markdown,
                "eng",
                Some("docs/real.md"),
            ),
            // Memory mirror docs must not allow circular self-verification of hallucinated claims.
            sample_doc(
                "memdoc:mem-hallucinated",
                "Hallucinated Mirror",
                "Production runs on Quantum COBOL 99.",
                BrainDocKind::Memory,
                "eng",
                None,
            ),
        ];
        write_test_documents(&paths, &docs);

        for empty in ["", "   \n\t  ", "\u{200B}\u{FEFF} "] {
            let res = verify_quote_in_sources(&paths, empty, None, None).unwrap();
            assert!(!res.verified);
            assert_eq!(res.match_kind, "no_quote");
            assert!(res.matched_doc_id.is_none());
            assert!(res.snippet.is_none());
            assert!(res.warning.is_some());
        }

        let hallucinated = verify_quote_in_sources(
            &paths,
            "Production runs on Quantum COBOL 99.",
            Some("docs/real.md"),
            None,
        )
        .unwrap();
        assert!(!hallucinated.verified);
        assert_eq!(hallucinated.match_kind, "not_found");
        assert!(hallucinated.matched_doc_id.is_none());
        assert!(hallucinated.matched_source.is_none());
        assert!(hallucinated.snippet.is_none());
        assert!(hallucinated.warning.is_some());
    }

    #[test]
    fn test_verify_quote_session_fallback_and_verify_memory_quote() {
        let (_dir, paths) = test_paths();
        let session_dir = paths.sessions.join("claude");
        fs::create_dir_all(&session_dir).unwrap();
        let rec = crate::types::MessageRecord {
            source: "claude".to_string(),
            session: "conv-42".to_string(),
            role: "assistant".to_string(),
            text: "Agreed: pin WAL checkpoints to 64MB on NVMe nodes.".to_string(),
            ts: Some(Utc::now().to_rfc3339()),
            model: Some("claude-sonnet".to_string()),
            cwd: None,
            tool_calls: Vec::new(),
        };
        fs::write(
            session_dir.join("conv-42.jsonl"),
            format!("{}\n", serde_json::to_string(&rec).unwrap()),
        )
        .unwrap();

        let docs = vec![sample_doc(
            "doc-fallback",
            "Storage Policy",
            "Always redact API tokens before writing memories. Follow-up details here.",
            BrainDocKind::Markdown,
            "ops",
            Some("docs/storage.md"),
        )];
        write_test_documents(&paths, &docs);

        // Memory with explicit metadata["quote"] pointing to a session transcript.
        let mut meta = BTreeMap::new();
        meta.insert(
            "quote".to_string(),
            "pin WAL checkpoints to 64MB on NVMe nodes.".to_string(),
        );
        let mem_session = remember(
            &paths,
            RememberRequest {
                content: "NVMe WAL checkpoint setting".to_string(),
                namespace: Some("default".to_string()),
                source_ref: Some("claude/conv-42.jsonl".to_string()),
                metadata: meta,
                ..Default::default()
            },
        )
        .unwrap();

        let v_session = verify_memory_quote(&paths, &mem_session.id, None).unwrap();
        assert!(v_session.verified);
        assert_eq!(v_session.match_kind, "exact");
        assert_eq!(
            v_session.matched_doc_id.as_deref(),
            Some("session:claude/conv-42")
        );
        assert_eq!(
            v_session.matched_source.as_deref(),
            Some("sessions/claude/conv-42.jsonl")
        );

        // Memory without explicit metadata["quote"] falls back to first sentence of content.
        let mem_sentence = remember(
            &paths,
            RememberRequest {
                content: "Always redact API tokens before writing memories. Extra unquoted commentary."
                    .to_string(),
                namespace: Some("ops".to_string()),
                source_ref: Some("docs/storage.md".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let ops_scope = vec!["ops".to_string()];
        let v_sentence = verify_memory_quote(&paths, &mem_sentence.id, Some(&ops_scope)).unwrap();
        assert!(v_sentence.verified);
        assert_eq!(v_sentence.match_kind, "exact");
        assert_eq!(v_sentence.matched_doc_id.as_deref(), Some("doc-fallback"));

        // Scope enforcement rejects verifying a memory outside allowed_scopes.
        let other_scope = vec!["other".to_string()];
        assert!(verify_memory_quote(&paths, &mem_sentence.id, Some(&other_scope)).is_err());
        assert!(verify_memory_quote(&paths, "nonexistent-id", None).is_err());
        assert!(verify_memory_quote(&paths, "   ", None).is_err());
    }

    #[test]
    fn test_recall_scoped_and_list_active_memories_scoped_isolation() {
        let (_dir, paths) = test_paths();

        // Seed a high-scoring pinned memory in `secret` that shares keywords with `alpha` and `beta`.
        let secret_mem = remember(
            &paths,
            RememberRequest {
                title: Some("Deployment token rotation".to_string()),
                content: "Deployment token rotation policy for production cluster".to_string(),
                namespace: Some("secret".to_string()),
                importance: Some(1.0),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();
        let alpha_mem = remember(
            &paths,
            RememberRequest {
                title: Some("Deployment checklist".to_string()),
                content: "Deployment token rotation checklist for alpha service".to_string(),
                namespace: Some("alpha".to_string()),
                importance: Some(0.5),
                ..Default::default()
            },
        )
        .unwrap();
        let beta_mem = remember(
            &paths,
            RememberRequest {
                title: Some("Beta deployment".to_string()),
                content: "Deployment token rotation steps for beta service".to_string(),
                namespace: Some("beta".to_string()),
                importance: Some(0.6),
                ..Default::default()
            },
        )
        .unwrap();

        // Supersede an older alpha item so we also verify list_active_memories_scoped excludes it.
        let old_alpha = remember(
            &paths,
            RememberRequest {
                content: "Deprecated alpha note".to_string(),
                namespace: Some("alpha".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let new_alpha = remember(
            &paths,
            RememberRequest {
                content: "Current alpha note".to_string(),
                namespace: Some("alpha".to_string()),
                supersedes: Some(old_alpha.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let alpha_only = vec!["alpha".to_string()];
        let alpha_beta = vec!["alpha".to_string(), "beta".to_string()];

        // 1. top_k=1 with namespace=None must filter BEFORE truncating so pinned `secret` cannot
        //    leak or displace `alpha_mem`.
        let hits = recall_scoped(
            &paths,
            &RecallQuery {
                query: "Deployment token rotation".to_string(),
                namespace: None,
                top_k: 1,
                ..Default::default()
            },
            Some(&alpha_only),
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].item.id, alpha_mem.id);
        assert_eq!(hits[0].item.namespace, "alpha");

        // Ensure out-of-scope secret memory did not get its access_count incremented.
        let stored_secret = load_all_memories(&paths)
            .unwrap()
            .into_iter()
            .find(|m| m.id == secret_mem.id)
            .unwrap();
        assert_eq!(stored_secret.access_count, 0);

        // 2. Explicitly requesting a namespace outside allowed_scopes is rejected.
        let err = recall_scoped(
            &paths,
            &RecallQuery {
                query: "Deployment".to_string(),
                namespace: Some("secret".to_string()),
                top_k: 5,
                ..Default::default()
            },
            Some(&alpha_beta),
        );
        assert!(err.is_err());

        // 3. Empty allowlist fails closed.
        let empty_scopes: Vec<String> = Vec::new();
        let empty_hits = recall_scoped(
            &paths,
            &RecallQuery {
                query: "Deployment".to_string(),
                namespace: None,
                top_k: 5,
                ..Default::default()
            },
            Some(&empty_scopes),
        )
        .unwrap();
        assert!(empty_hits.is_empty());
        assert!(recall_scoped(
            &paths,
            &RecallQuery {
                query: "Deployment".to_string(),
                namespace: Some("alpha".to_string()),
                top_k: 5,
                ..Default::default()
            },
            Some(&empty_scopes),
        )
        .is_err());

        // 4. list_active_memories_scoped enforces allowed_scopes and excludes superseded items.
        let active_alpha = list_active_memories_scoped(&paths, Some(&alpha_only)).unwrap();
        let active_alpha_ids: HashSet<&str> =
            active_alpha.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(active_alpha.len(), 2);
        assert!(active_alpha_ids.contains(alpha_mem.id.as_str()));
        assert!(active_alpha_ids.contains(new_alpha.id.as_str()));
        assert!(!active_alpha_ids.contains(old_alpha.id.as_str()));
        assert!(!active_alpha_ids.contains(secret_mem.id.as_str()));
        assert!(!active_alpha_ids.contains(beta_mem.id.as_str()));

        let active_ab = list_active_memories_scoped(&paths, Some(&alpha_beta)).unwrap();
        assert_eq!(active_ab.len(), 3);
        assert!(active_ab.iter().all(|m| m.namespace != "secret"));

        assert!(list_active_memories_scoped(&paths, Some(&empty_scopes))
            .unwrap()
            .is_empty());
        assert_eq!(list_active_memories_scoped(&paths, None).unwrap().len(), 4);

        // 5. verify_quote_in_sources also enforces allowed_scopes across documents.
        let docs = vec![sample_doc(
            "doc-secret",
            "Classified",
            "Top secret launch code alpha-99.",
            BrainDocKind::Markdown,
            "secret",
            Some("docs/secret.md"),
        )];
        write_test_documents(&paths, &docs);
        let blocked_quote = verify_quote_in_sources(
            &paths,
            "Top secret launch code alpha-99.",
            None,
            Some(&alpha_only),
        )
        .unwrap();
        assert!(!blocked_quote.verified);
        assert_eq!(blocked_quote.match_kind, "not_found");

        let allowed_secret = vec!["secret".to_string()];
        let verified_quote = verify_quote_in_sources(
            &paths,
            "Top secret launch code alpha-99.",
            None,
            Some(&allowed_secret),
        )
        .unwrap();
        assert!(verified_quote.verified);
        assert_eq!(verified_quote.match_kind, "exact");
    }

    #[test]
    fn test_audit_all_memory_quotes_verified_drifted_and_scoped() {
        let (_dir, paths) = test_paths();

        let docs = vec![
            sample_doc(
                "doc-alpha",
                "Alpha Spec",
                "Exact citation for alpha pipeline. Normalized   spacing  check for alpha.",
                BrainDocKind::Markdown,
                "alpha",
                Some("docs/alpha.md"),
            ),
            sample_doc(
                "doc-secret",
                "Secret Spec",
                "Classified secret quote omega-77.",
                BrainDocKind::Markdown,
                "secret",
                Some("docs/secret.md"),
            ),
        ];
        write_test_documents(&paths, &docs);

        let with_quote = |q: &str| {
            let mut m = BTreeMap::new();
            m.insert("quote".to_string(), q.to_string());
            m
        };

        // 1. Exact match in alpha.
        let mem_exact = remember(
            &paths,
            RememberRequest {
                content: "Alpha exact citation note".to_string(),
                namespace: Some("alpha".to_string()),
                source_ref: Some("docs/alpha.md".to_string()),
                metadata: with_quote("Exact citation for alpha pipeline."),
                ..Default::default()
            },
        )
        .unwrap();

        // 2. Normalized match in alpha (case + collapsed whitespace).
        let mem_norm = remember(
            &paths,
            RememberRequest {
                content: "Alpha normalized citation note".to_string(),
                namespace: Some("alpha".to_string()),
                source_ref: Some("docs/alpha.md".to_string()),
                metadata: with_quote("normalized spacing check for alpha."),
                ..Default::default()
            },
        )
        .unwrap();

        // 3. Drifted / hallucinated quote in alpha.
        let mem_drifted = remember(
            &paths,
            RememberRequest {
                content: "Alpha drifted citation note".to_string(),
                namespace: Some("alpha".to_string()),
                source_ref: Some("docs/alpha.md".to_string()),
                metadata: with_quote("This claim was never written in any source."),
                ..Default::default()
            },
        )
        .unwrap();

        // 4. Cross-scope citation in alpha referencing a secret-namespace doc.
        let mem_cross_scope = remember(
            &paths,
            RememberRequest {
                content: "Alpha cross-scope citation attempt".to_string(),
                namespace: Some("alpha".to_string()),
                source_ref: Some("docs/secret.md".to_string()),
                metadata: with_quote("Classified secret quote omega-77."),
                ..Default::default()
            },
        )
        .unwrap();

        // 5. Memories that must be skipped (no quote, blank quote, superseded).
        remember(
            &paths,
            RememberRequest {
                content: "Alpha note without quote metadata".to_string(),
                namespace: Some("alpha".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                content: "Alpha note with blank quote metadata".to_string(),
                namespace: Some("alpha".to_string()),
                metadata: with_quote("   \t\n "),
                ..Default::default()
            },
        )
        .unwrap();
        let old_quoted = remember(
            &paths,
            RememberRequest {
                content: "Superseded alpha quoted note".to_string(),
                namespace: Some("alpha".to_string()),
                metadata: with_quote("Exact citation for alpha pipeline."),
                ..Default::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                content: "Replacement alpha note without quote".to_string(),
                namespace: Some("alpha".to_string()),
                supersedes: Some(old_quoted.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // 6. Out-of-scope secret memory with a valid quote in secret doc.
        let mem_secret = remember(
            &paths,
            RememberRequest {
                content: "Secret launch note".to_string(),
                namespace: Some("secret".to_string()),
                source_ref: Some("docs/secret.md".to_string()),
                metadata: with_quote("Classified secret quote omega-77."),
                ..Default::default()
            },
        )
        .unwrap();

        // Scoped to ["alpha"]: secret memory excluded AND secret doc unreachable.
        let alpha_scope = vec!["alpha".to_string()];
        let scoped = audit_all_memory_quotes(&paths, Some(&alpha_scope)).unwrap();
        assert_eq!(scoped.total_checked, 4);
        assert_eq!(scoped.verified_exact, 1);
        assert_eq!(scoped.verified_normalized, 1);
        assert_eq!(scoped.drifted_or_missing, 2);
        assert_eq!(scoped.results.len(), 4);

        let by_id: HashMap<&str, &QuoteVerificationResult> = scoped
            .results
            .iter()
            .map(|(id, res)| (id.as_str(), res))
            .collect();
        assert_eq!(by_id.get(mem_exact.id.as_str()).unwrap().match_kind, "exact");
        assert_eq!(
            by_id.get(mem_norm.id.as_str()).unwrap().match_kind,
            "normalized"
        );
        assert!(!by_id.get(mem_drifted.id.as_str()).unwrap().verified);
        assert!(!by_id.get(mem_cross_scope.id.as_str()).unwrap().verified);
        assert!(!by_id.contains_key(mem_secret.id.as_str()));
        assert!(!by_id.contains_key(old_quoted.id.as_str()));

        // Verify serde round-trip of QuoteAuditSummary.
        let encoded = serde_json::to_string(&scoped).unwrap();
        let decoded: QuoteAuditSummary = serde_json::from_str(&encoded).unwrap();
        assert_eq!(decoded.total_checked, scoped.total_checked);
        assert_eq!(decoded.verified_exact, scoped.verified_exact);
        assert_eq!(decoded.verified_normalized, scoped.verified_normalized);
        assert_eq!(decoded.drifted_or_missing, scoped.drifted_or_missing);
        assert_eq!(decoded.results.len(), scoped.results.len());

        // Unscoped (None): all 5 active quoted memories checked and secret doc visible.
        let unscoped = audit_all_memory_quotes(&paths, None).unwrap();
        assert_eq!(unscoped.total_checked, 5);
        assert_eq!(unscoped.verified_exact, 3);
        assert_eq!(unscoped.verified_normalized, 1);
        assert_eq!(unscoped.drifted_or_missing, 1);
        assert_eq!(unscoped.results.len(), 5);

        // Empty allowlist fails closed.
        let empty_scopes: Vec<String> = Vec::new();
        let empty = audit_all_memory_quotes(&paths, Some(&empty_scopes)).unwrap();
        assert_eq!(empty.total_checked, 0);
        assert_eq!(empty.verified_exact, 0);
        assert_eq!(empty.verified_normalized, 0);
        assert_eq!(empty.drifted_or_missing, 0);
        assert!(empty.results.is_empty());
    }

    #[test]
    fn test_export_memories_markdown_scoped_isolation_and_rejection() {
        let (_dir, paths) = test_paths();

        let old_alpha = remember(
            &paths,
            RememberRequest {
                title: Some("Old alpha record".to_string()),
                content: "Superseded alpha body should not export".to_string(),
                namespace: Some("alpha".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some("Alpha\n---\nevil: true".to_string()),
                content: "Active alpha memory body".to_string(),
                namespace: Some("alpha".to_string()),
                supersedes: Some(old_alpha.id),
                ..Default::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some("Beta guide".to_string()),
                content: "Active beta memory body".to_string(),
                namespace: Some("beta".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some("Secret vault key".to_string()),
                content: "Top secret payload DO_NOT_LEAK".to_string(),
                namespace: Some("secret".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let alpha_only = vec!["alpha".to_string()];
        let alpha_beta = vec!["alpha".to_string(), "beta".to_string()];
        let empty_scopes: Vec<String> = Vec::new();

        // 1. Cross-scope explicit namespace request is rejected.
        let err =
            export_memories_markdown_scoped(&paths, Some("secret"), Some(&alpha_beta)).unwrap_err();
        assert!(err.to_string().contains("outside allowed scopes"));
        assert!(export_memories_markdown_scoped(&paths, Some("alpha"), Some(&empty_scopes))
            .is_err());

        // 2. Empty allowlist with namespace=None fails closed (exports zero memories).
        let empty_md = export_memories_markdown_scoped(&paths, None, Some(&empty_scopes)).unwrap();
        assert!(empty_md.contains("total_active: 0"));
        assert!(empty_md.contains("_No active memories found._"));
        assert!(!empty_md.contains("Active alpha memory body"));
        assert!(!empty_md.contains("DO_NOT_LEAK"));

        // 3. Isolated export with namespace=None strictly filters to allowed_scopes
        //    and preserves YAML/Markdown injection safety.
        let alpha_md = export_memories_markdown_scoped(&paths, None, Some(&alpha_only)).unwrap();
        assert!(alpha_md.contains("total_active: 1"));
        assert!(alpha_md.contains("namespaces:\n  - \"alpha\"\n"));
        assert!(alpha_md.contains("Active alpha memory body"));
        assert!(!alpha_md.contains("Superseded alpha body"));
        assert!(!alpha_md.contains("Active beta memory body"));
        assert!(!alpha_md.contains("DO_NOT_LEAK"));
        assert!(!alpha_md.contains("## Namespace: `secret`"));
        assert!(!alpha_md.contains("\n---\nevil: true"));

        // 4. Explicit allowed namespace (case-insensitive) exports only that namespace.
        let beta_md =
            export_memories_markdown_scoped(&paths, Some("BETA"), Some(&alpha_beta)).unwrap();
        assert!(beta_md.contains("total_active: 1"));
        assert!(beta_md.contains("Active beta memory body"));
        assert!(!beta_md.contains("Active alpha memory body"));
        assert!(!beta_md.contains("DO_NOT_LEAK"));

        // 5. Unscoped export (None) includes all active namespaces.
        let all_md = export_memories_markdown_scoped(&paths, None, None).unwrap();
        assert!(all_md.contains("total_active: 3"));
        assert!(all_md.contains("Active alpha memory body"));
        assert!(all_md.contains("Active beta memory body"));
        assert!(all_md.contains("DO_NOT_LEAK"));
    }

    #[test]
    fn test_touch_memory_access_increments_count_and_updates_timestamp() {
        let (_dir, paths) = test_paths();

        let m1 = remember(
            &paths,
            RememberRequest {
                title: Some("Alpha memory".to_string()),
                content: "Remember alpha Ebbinghaus reinforcement".to_string(),
                namespace: Some("engineering".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let m2 = remember(
            &paths,
            RememberRequest {
                title: Some("Beta memory".to_string()),
                content: "Remember beta Ebbinghaus reinforcement".to_string(),
                namespace: Some("engineering".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(m1.access_count, 0);
        assert!(m1.last_accessed_at.is_none());
        assert_eq!(m2.access_count, 0);
        assert!(m2.last_accessed_at.is_none());

        // Duplicate, whitespace-padded, and empty IDs are deduplicated/ignored so m1 increments once.
        let updated = touch_memory_access(
            &paths,
            &[
                m1.id.clone(),
                m1.id.clone(),
                format!("  {}  ", m1.id),
                String::new(),
                "   ".to_string(),
            ],
        )
        .unwrap();
        assert_eq!(updated, 1);

        let reloaded = load_all_memories(&paths).unwrap();
        let reloaded_m1 = reloaded.iter().find(|item| item.id == m1.id).unwrap();
        let reloaded_m2 = reloaded.iter().find(|item| item.id == m2.id).unwrap();
        assert_eq!(reloaded_m1.access_count, 1);
        let first_ts = reloaded_m1
            .last_accessed_at
            .as_deref()
            .expect("last_accessed_at should be set");
        assert!(DateTime::parse_from_rfc3339(first_ts).is_ok());
        assert_eq!(reloaded_m2.access_count, 0);
        assert!(reloaded_m2.last_accessed_at.is_none());

        // Touching both increments m1 to 2 and m2 to 1.
        let updated_both = touch_memory_access(&paths, &[m1.id.clone(), m2.id.clone()]).unwrap();
        assert_eq!(updated_both, 2);

        let reloaded_after = load_all_memories(&paths).unwrap();
        let final_m1 = reloaded_after.iter().find(|item| item.id == m1.id).unwrap();
        let final_m2 = reloaded_after.iter().find(|item| item.id == m2.id).unwrap();
        assert_eq!(final_m1.access_count, 2);
        assert!(final_m1
            .last_accessed_at
            .as_deref()
            .and_then(|ts| DateTime::parse_from_rfc3339(ts).ok())
            .is_some());
        assert_eq!(final_m2.access_count, 1);
        assert!(final_m2
            .last_accessed_at
            .as_deref()
            .and_then(|ts| DateTime::parse_from_rfc3339(ts).ok())
            .is_some());
    }

    #[test]
    fn test_touch_memory_access_noop_on_unknown_or_empty_ids() {
        let (_dir, paths) = test_paths();

        // On an empty store, empty/blank/unknown IDs return 0 and never create memories.jsonl.
        assert_eq!(touch_memory_access(&paths, &[]).unwrap(), 0);
        assert_eq!(
            touch_memory_access(&paths, &[String::new(), "   ".to_string()]).unwrap(),
            0
        );
        assert_eq!(
            touch_memory_access(&paths, &["mem-nonexistent".to_string()]).unwrap(),
            0
        );
        assert!(!memories_file(&paths).exists());

        // Empty/blank IDs return Ok(0) with zero disk I/O (even if memories.jsonl is unreadable).
        let (_bad_dir, bad_paths) = test_paths();
        fs::create_dir_all(memories_file(&bad_paths)).unwrap();
        assert_eq!(touch_memory_access(&bad_paths, &[]).unwrap(), 0);
        assert_eq!(
            touch_memory_access(&bad_paths, &[String::new(), "\t ".to_string()]).unwrap(),
            0
        );

        // On a populated store, unknown or empty IDs leave memories.jsonl untouched.
        let m1 = remember(
            &paths,
            RememberRequest {
                title: Some("Untouched memory".to_string()),
                content: "Should remain unchanged when unknown IDs are touched".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let before_bytes = fs::read(memories_file(&paths)).unwrap();

        assert_eq!(touch_memory_access(&paths, &[]).unwrap(), 0);
        assert_eq!(
            touch_memory_access(&paths, &[String::new(), "   ".to_string()]).unwrap(),
            0
        );
        assert_eq!(
            touch_memory_access(
                &paths,
                &["mem-unknown-1".to_string(), "mem-unknown-2".to_string()],
            )
            .unwrap(),
            0
        );

        let after_bytes = fs::read(memories_file(&paths)).unwrap();
        assert_eq!(before_bytes, after_bytes);

        let reloaded = load_all_memories(&paths).unwrap();
        let stored = reloaded.iter().find(|item| item.id == m1.id).unwrap();
        assert_eq!(stored.access_count, 0);
        assert!(stored.last_accessed_at.is_none());
    }
}
