//! Phase 58: Semantic Contradiction Matrix & Non-Destructive Resolution Playbooks.
//!
//! Pure-Rust, deterministic EN↔TH pairwise contradiction analyzer over [`MemoryItem`]
//! and [`BeliefRecord`] slices:
//! - Detects 4 concrete conflict classes:
//!   1. [`ConflictClass::NumericMismatch`] — conflicting ports, timeouts, limits, versions,
//!      sizes, or counts (with EN↔TH attribute alignment and unit normalization, e.g. `30s` vs `2m`).
//!   2. [`ConflictClass::PolarityFlip`] — opposing EN (`must`/`never`/`enable`/`disable`) and
//!      TH (`ต้อง`/`ห้าม`/`เปิด`/`ปิด`) directives across same-language or EN↔TH cross-lingual pairs.
//!   3. [`ConflictClass::TemporalOverlap`] — conflicting active valid-time windows
//!      (`[valid_from, valid_until)`) while suppressing false positives on disjoint historical periods.
//!   4. [`ConflictClass::PolicyConflict`] — standing rule / pinned policy vs ordinary fact
//!      (or conflicting standing rules).
//! - Emits deterministically ranked [`ContradictionEntry`] cards with severity
//!   (`Low | Medium | High | Critical`), bilingual EN+TH explanations, and non-destructive
//!   [`ResolutionPlaybook`] recommendations that preserve `Falsified` dead-end warnings.
//! - Enforces fail-closed guest scope isolation via [`crate::brain::tokens::narrow_scopes`]
//!   and secret redaction via [`crate::redact::redact_secrets`].

use crate::brain::belief_revision::{load_beliefs, BeliefRecord, BeliefStatus};
use crate::brain::memory::load_all_memories;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{ConceptEdgeKind, IdeaStatus, MemoryItem, MemoryKind};
use crate::config::{truncate_chars, StorePaths};
use crate::redact::redact_secrets;
use anyhow::Result;
use chrono::{DateTime, NaiveDate, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::sync::OnceLock;

const DEFAULT_SCOPE: &str = "default";
const SNIPPET_MAX_CHARS: usize = 200;
const TOPIC_OVERLAP_MIN: f64 = 0.30;
const BARE_NUMERIC_OVERLAP_MIN: f64 = 0.50;
const MAX_ENTRIES_DEFAULT: usize = 250;
const IGNORABLE_ZW_CHARS: [char; 4] = ['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'];

/// Concrete contradiction category detected by the Phase 58 semantic matrix.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ConflictClass {
    NumericMismatch,
    PolarityFlip,
    TemporalOverlap,
    PolicyConflict,
}

impl ConflictClass {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::NumericMismatch => "numeric_mismatch",
            Self::PolarityFlip => "polarity_flip",
            Self::TemporalOverlap => "temporal_overlap",
            Self::PolicyConflict => "policy_conflict",
        }
    }
}

/// Severity tier assigned to a detected contradiction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ContradictionSeverity {
    Low = 1,
    Medium = 2,
    High = 3,
    Critical = 4,
}

impl ContradictionSeverity {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Medium => "medium",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }
}

/// Origin store of a claim participating in a contradiction pair.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ClaimSourceKind {
    Memory,
    Belief,
}

impl ClaimSourceKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Belief => "belief",
        }
    }
}

/// Non-destructive action recommended by a [`ResolutionPlaybook`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ResolutionActionKind {
    KeepPinnedStandingRule,
    MarkOlderSuperseded,
    SplitTemporalWindows,
    ReviseBeliefTopic,
    MarkDisputedPendingVerification,
}

/// Actionable, non-destructive bilingual resolution playbook for a contradiction card.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ResolutionPlaybook {
    pub playbook_id: String,
    pub primary_action: ResolutionActionKind,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_keeper_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub recommended_supersede_id: Option<String>,
    /// Always `true`: playbooks never recommend hard-deleting knowledge records.
    pub non_destructive: bool,
    /// Always `true`: `Falsified` dead-end warning records are strictly preserved.
    pub preserves_falsified_records: bool,
    pub summary_en: String,
    pub summary_th: String,
    pub steps_en: Vec<String>,
    pub steps_th: Vec<String>,
}

/// Ranked contradiction card emitted by [`analyze_contradictions_scoped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContradictionEntry {
    pub id: String,
    pub scope: String,
    pub conflict_class: ConflictClass,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub secondary_classes: Vec<ConflictClass>,
    pub severity: ContradictionSeverity,
    pub conflict_score: f64,
    pub claim_a_id: String,
    pub claim_a_source: ClaimSourceKind,
    pub claim_a_snippet: String,
    pub claim_b_id: String,
    pub claim_b_source: ClaimSourceKind,
    pub claim_b_snippet: String,
    pub shared_topic_or_key: String,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_details: Vec<String>,
    pub explanation_en: String,
    pub explanation_th: String,
    pub playbook: ResolutionPlaybook,
}

/// Deterministic contradiction matrix report covering memories and/or beliefs.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ContradictionMatrixReport {
    pub computed_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scopes_analyzed: Option<Vec<String>>,
    pub total_claims_evaluated: usize,
    pub memories_evaluated: usize,
    pub beliefs_evaluated: usize,
    /// In-scope `Falsified` records explicitly preserved as dead-end warnings (never deleted).
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub preserved_falsified_ids: Vec<String>,
    pub total_contradictions: usize,
    pub counts_by_class: BTreeMap<String, usize>,
    pub counts_by_severity: BTreeMap<String, usize>,
    pub entries: Vec<ContradictionEntry>,
    pub summary_en: String,
    pub summary_th: String,
}

/// Analyze pairwise EN↔TH contradictions across slices of [`MemoryItem`] and
/// [`BeliefRecord`], strictly enforcing fail-closed scope isolation and secret redaction.
pub fn analyze_contradictions_scoped(
    memories: &[MemoryItem],
    beliefs: &[BeliefRecord],
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<ContradictionMatrixReport> {
    let effective_scopes = narrow_scopes(requested_scope, allowed_scopes)?;
    let now = Utc::now();

    // Collect superseded memory IDs strictly inside allowed scopes.
    let superseded_memory_ids: HashSet<String> = memories
        .iter()
        .filter(|m| scope_allows(effective_scopes.as_deref(), &m.namespace))
        .filter_map(|m| {
            let target = m.supersedes.as_deref()?.trim();
            if target.is_empty() || target == m.id {
                None
            } else {
                Some(target.to_string())
            }
        })
        .collect();

    let mut preserved_falsified_set: BTreeSet<String> = BTreeSet::new();
    let mut active_claims: Vec<NormalizedClaim> = Vec::new();
    let mut memories_evaluated = 0usize;
    let mut beliefs_evaluated = 0usize;

    for mem in memories {
        if !scope_allows(effective_scopes.as_deref(), &mem.namespace) {
            continue;
        }
        if is_memory_expired(mem, now) || superseded_memory_ids.contains(&mem.id) {
            continue;
        }
        if is_memory_falsified(mem) {
            preserved_falsified_set.insert(mem.id.clone());
            continue;
        }
        memories_evaluated += 1;
        active_claims.push(NormalizedClaim::from_memory(mem));
    }

    for bel in beliefs {
        if !scope_allows(effective_scopes.as_deref(), &bel.scope) {
            continue;
        }
        match bel.status {
            BeliefStatus::Falsified => {
                preserved_falsified_set.insert(bel.id.clone());
                continue;
            }
            BeliefStatus::Superseded => continue,
            BeliefStatus::Active | BeliefStatus::Disputed => {}
        }
        beliefs_evaluated += 1;
        active_claims.push(NormalizedClaim::from_belief(bel));
    }

    // Group strictly by lowercased scope and sort deterministically by (source_kind, id).
    let mut by_scope: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, claim) in active_claims.iter().enumerate() {
        by_scope
            .entry(claim.scope.to_ascii_lowercase())
            .or_default()
            .push(idx);
    }

    let mut entries: Vec<ContradictionEntry> = Vec::new();

    for mut indices in by_scope.into_values() {
        if indices.len() < 2 {
            continue;
        }
        indices.sort_by(|&a, &b| {
            active_claims[a]
                .id
                .cmp(&active_claims[b].id)
                .then_with(|| active_claims[a].source_kind.cmp(&active_claims[b].source_kind))
        });

        for (pos_a, &idx_a) in indices.iter().enumerate() {
            let claim_a = &active_claims[idx_a];
            for &idx_b in &indices[(pos_a + 1)..] {
                let claim_b = &active_claims[idx_b];
                if let Some(entry) = evaluate_claim_pair(claim_a, claim_b) {
                    entries.push(entry);
                }
            }
        }
    }

    entries.sort_by(compare_entries_deterministic);
    entries.truncate(MAX_ENTRIES_DEFAULT);

    let mut counts_by_class: BTreeMap<String, usize> = BTreeMap::new();
    let mut counts_by_severity: BTreeMap<String, usize> = BTreeMap::new();
    for e in &entries {
        *counts_by_class
            .entry(e.conflict_class.as_str().to_string())
            .or_insert(0) += 1;
        *counts_by_severity
            .entry(e.severity.as_str().to_string())
            .or_insert(0) += 1;
    }

    let preserved_falsified_ids: Vec<String> = preserved_falsified_set.into_iter().collect();
    let total_claims_evaluated = memories_evaluated + beliefs_evaluated;
    let total_contradictions = entries.len();

    let (summary_en, summary_th) = if total_contradictions == 0 {
        (
            format!(
                "Evaluated {total_claims_evaluated} active claim(s) ({memories_evaluated} memories, {beliefs_evaluated} beliefs); no contradictions detected. Preserved {} falsified dead-end warning(s).",
                preserved_falsified_ids.len()
            ),
            format!(
                "ตรวจสอบข้อเท็จจริงและความเชื่อที่ใช้งานอยู่ {total_claims_evaluated} รายการ (ความจำ {memories_evaluated} ความเชื่อ {beliefs_evaluated}) ไม่พบความขัดแย้ง และคงคำเตือนที่พิสูจน์ว่าผิดไว้ {} รายการ",
                preserved_falsified_ids.len()
            ),
        )
    } else {
        let critical = counts_by_severity
            .get(ContradictionSeverity::Critical.as_str())
            .copied()
            .unwrap_or(0);
        let high = counts_by_severity
            .get(ContradictionSeverity::High.as_str())
            .copied()
            .unwrap_or(0);
        (
            format!(
                "Detected {total_contradictions} contradiction(s) across {total_claims_evaluated} active claim(s) ({critical} critical, {high} high). All playbooks are non-destructive and preserve {} falsified warning(s).",
                preserved_falsified_ids.len()
            ),
            format!(
                "ตรวจพบความขัดแย้ง {total_contradictions} รายการ จากข้อมูลที่ใช้งานอยู่ {total_claims_evaluated} รายการ (วิกฤต {critical}, สูง {high}) ทุกแนวทางแก้ไขเป็นแบบไม่ทำลายข้อมูลและคงคำเตือนที่พิสูจน์ว่าผิดไว้ {} รายการ",
                preserved_falsified_ids.len()
            ),
        )
    };

    Ok(ContradictionMatrixReport {
        computed_at: now.to_rfc3339(),
        scopes_analyzed: effective_scopes,
        total_claims_evaluated,
        memories_evaluated,
        beliefs_evaluated,
        preserved_falsified_ids,
        total_contradictions,
        counts_by_class,
        counts_by_severity,
        entries,
        summary_en,
        summary_th,
    })
}

/// Convenience wrapper analyzing contradictions over [`MemoryItem`] slices only.
pub fn analyze_memory_contradictions_scoped(
    memories: &[MemoryItem],
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<ContradictionMatrixReport> {
    analyze_contradictions_scoped(memories, &[], requested_scope, allowed_scopes)
}

/// Convenience wrapper analyzing contradictions over [`BeliefRecord`] slices only.
pub fn analyze_belief_contradictions_scoped(
    beliefs: &[BeliefRecord],
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<ContradictionMatrixReport> {
    analyze_contradictions_scoped(&[], beliefs, requested_scope, allowed_scopes)
}

/// Load both memories and beliefs from `paths` and run [`analyze_contradictions_scoped`].
pub fn analyze_store_contradictions_scoped(
    paths: &StorePaths,
    requested_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<ContradictionMatrixReport> {
    // Enforce fail-closed scope validation before touching disk.
    let _ = narrow_scopes(requested_scope, allowed_scopes)?;
    let memories = load_all_memories(paths)?;
    let beliefs = load_beliefs(paths)?;
    analyze_contradictions_scoped(&memories, &beliefs, requested_scope, allowed_scopes)
}

// ============================================================================
// Normalized Claim Representation & Bilingual Feature Extraction
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Polarity {
    Positive,
    Negative,
    Neutral,
}

#[derive(Debug, Clone, PartialEq)]
struct NumericAssertion {
    attribute: String,
    canonical_value: String,
    raw_display: String,
}

struct NormalizedClaim {
    id: String,
    source_kind: ClaimSourceKind,
    scope: String,
    topic_key: Option<String>,
    snippet: String,
    norm_text: String,
    canonical_topics: BTreeSet<String>,
    thai_trigrams: HashSet<String>,
    named_numbers: BTreeMap<String, NumericAssertion>,
    bare_numbers: BTreeSet<String>,
    polarity: Polarity,
    polarity_cues: Vec<String>,
    is_standing_rule: bool,
    is_pinned: bool,
    confidence: f64,
    effective_ts: Option<DateTime<Utc>>,
    valid_start: Option<DateTime<Utc>>,
    valid_end: Option<DateTime<Utc>>,
    has_explicit_temporal_window: bool,
    content_hash: String,
    falsifies_targets: BTreeSet<String>,
}

impl NormalizedClaim {
    fn from_memory(mem: &MemoryItem) -> Self {
        let scope = normalize_scope(&mem.namespace);
        let raw_combined = if mem.title.trim().is_empty() {
            mem.content.clone()
        } else {
            format!("{}: {}", mem.title.trim(), mem.content.trim())
        };
        let redacted_combined = redact_secrets(&raw_combined).0;
        let snippet = make_snippet(&redacted_combined, SNIPPET_MAX_CHARS);
        let norm_text = normalize_for_match(&redacted_combined);

        let topic_key = mem
            .metadata
            .get("topic_key")
            .or(mem.dependency_key.as_ref())
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let (polarity, polarity_cues) = detect_polarity(&norm_text);
        let canonical_topics = extract_canonical_topics(&norm_text, topic_key.as_deref());
        let thai_trigrams = extract_thai_trigrams(&norm_text);
        let named_numbers = extract_named_numeric_assertions(&norm_text);
        let bare_numbers = extract_bare_numbers(&norm_text);

        let effective_ts = parse_flexible_ts(&mem.updated_at)
            .or_else(|| parse_flexible_ts(&mem.created_at));
        let valid_from_parsed = mem.valid_from.as_deref().and_then(parse_flexible_ts);
        let valid_until_parsed = mem.valid_until.as_deref().and_then(parse_flexible_ts);
        let has_explicit_temporal_window =
            valid_from_parsed.is_some() || valid_until_parsed.is_some();
        let valid_start = valid_from_parsed.or(effective_ts);

        let falsifies_targets = mem
            .concept_edges
            .iter()
            .filter(|e| e.kind == ConceptEdgeKind::Falsifies)
            .map(|e| e.target_id.clone())
            .collect();

        let confidence = if mem.importance.is_finite() {
            f64::from(mem.importance.clamp(0.0, 1.0))
        } else {
            0.7
        };

        Self {
            id: mem.id.clone(),
            source_kind: ClaimSourceKind::Memory,
            scope,
            topic_key,
            snippet,
            norm_text,
            canonical_topics,
            thai_trigrams,
            named_numbers,
            bare_numbers,
            polarity,
            polarity_cues,
            is_standing_rule: is_memory_standing_rule(mem),
            is_pinned: mem.pinned,
            confidence,
            effective_ts,
            valid_start,
            valid_end: valid_until_parsed,
            has_explicit_temporal_window,
            content_hash: if mem.content_hash.trim().is_empty() {
                sha256_hex(&redacted_combined)
            } else {
                mem.content_hash.clone()
            },
            falsifies_targets,
        }
    }

    fn from_belief(bel: &BeliefRecord) -> Self {
        let scope = normalize_scope(&bel.scope);
        let redacted_stmt = redact_secrets(&bel.statement).0;
        let snippet = make_snippet(&redacted_stmt, SNIPPET_MAX_CHARS);
        let norm_text = normalize_for_match(&redacted_stmt);
        let topic_key = Some(bel.topic_key.trim().to_string()).filter(|s| !s.is_empty());

        let (polarity, polarity_cues) = detect_polarity(&norm_text);
        let canonical_topics = extract_canonical_topics(&norm_text, topic_key.as_deref());
        let thai_trigrams = extract_thai_trigrams(&norm_text);
        let named_numbers = extract_named_numeric_assertions(&norm_text);
        let bare_numbers = extract_bare_numbers(&norm_text);

        let effective_ts = parse_flexible_ts(&bel.updated_at)
            .or_else(|| parse_flexible_ts(&bel.created_at));
        let valid_from_parsed = bel.valid_from.as_deref().and_then(parse_flexible_ts);
        let valid_until_parsed = bel.valid_until.as_deref().and_then(parse_flexible_ts);
        let has_explicit_temporal_window =
            valid_from_parsed.is_some() || valid_until_parsed.is_some();
        let valid_start = valid_from_parsed.or(effective_ts);

        let is_standing_rule = bel.pinned
            || bel.tags.iter().any(|t| {
                let lower = t.trim().to_ascii_lowercase();
                matches!(
                    lower.as_str(),
                    "standing_rule" | "standing-rule" | "rule" | "policy" | "definition"
                )
            });

        let confidence = if bel.confidence.is_finite() {
            bel.confidence.clamp(0.0, 1.0)
        } else {
            0.7
        };

        Self {
            id: bel.id.clone(),
            source_kind: ClaimSourceKind::Belief,
            scope,
            topic_key,
            snippet,
            norm_text,
            canonical_topics,
            thai_trigrams,
            named_numbers,
            bare_numbers,
            polarity,
            polarity_cues,
            is_standing_rule,
            is_pinned: bel.pinned,
            confidence,
            effective_ts,
            valid_start,
            valid_end: valid_until_parsed,
            has_explicit_temporal_window,
            content_hash: sha256_hex(&redacted_stmt),
            falsifies_targets: BTreeSet::new(),
        }
    }
}

// ============================================================================
// Pairwise Contradiction Detection Engine
// ============================================================================

fn evaluate_claim_pair(a: &NormalizedClaim, b: &NormalizedClaim) -> Option<ContradictionEntry> {
    if a.id == b.id && a.source_kind == b.source_kind {
        return None;
    }
    if a.norm_text == b.norm_text || (!a.content_hash.is_empty() && a.content_hash == b.content_hash)
    {
        return None;
    }
    // Explicit Falsifies edges between memories represent already-recorded refutations.
    if a.falsifies_targets.contains(&b.id) || b.falsifies_targets.contains(&a.id) {
        return None;
    }

    // 1. Temporal window check: disjoint explicit valid-time windows do NOT contradict!
    let temporal_overlap_window = if a.has_explicit_temporal_window && b.has_explicit_temporal_window
    {
        Some(compute_temporal_overlap(
            a.valid_start,
            a.valid_end,
            b.valid_start,
            b.valid_end,
        )?)
    } else {
        None
    };

    // 2. Shared topic key or bilingual canonical topical overlap.
    let same_topic_key = match (a.topic_key.as_deref(), b.topic_key.as_deref()) {
        (Some(ka), Some(kb)) if ka.eq_ignore_ascii_case(kb) => Some(ka.to_string()),
        _ => None,
    };

    let shared_canonical: Vec<String> = a
        .canonical_topics
        .intersection(&b.canonical_topics)
        .cloned()
        .collect();
    let canonical_jaccard = btree_jaccard(&a.canonical_topics, &b.canonical_topics);
    let thai_jaccard = hashset_jaccard(&a.thai_trigrams, &b.thai_trigrams);
    let overlap_score = canonical_jaccard.max(thai_jaccard);

    // Check shared named numeric attributes (e.g. both specify "port" or "timeout").
    let mut shared_named_attr_count = 0usize;
    let mut numeric_mismatches: Vec<(String, String, String)> = Vec::new();
    for (attr, val_a) in &a.named_numbers {
        if let Some(val_b) = b.named_numbers.get(attr) {
            shared_named_attr_count += 1;
            if val_a.canonical_value != val_b.canonical_value {
                numeric_mismatches.push((
                    attr.clone(),
                    val_a.raw_display.clone(),
                    val_b.raw_display.clone(),
                ));
            }
        }
    }

    let topic_related = same_topic_key.is_some()
        || !numeric_mismatches.is_empty()
        || (!shared_canonical.is_empty() && overlap_score >= TOPIC_OVERLAP_MIN)
        || shared_canonical.len() >= 2
        || thai_jaccard >= 0.45;

    if !topic_related {
        return None;
    }

    // Fallback bare numeric mismatch only when no shared named attribute already reconciled the values.
    let bare_numeric_mismatch = if shared_named_attr_count == 0
        && numeric_mismatches.is_empty()
        && !a.bare_numbers.is_empty()
        && !b.bare_numbers.is_empty()
        && a.bare_numbers != b.bare_numbers
        && (same_topic_key.is_some()
            || (overlap_score >= BARE_NUMERIC_OVERLAP_MIN && shared_canonical.len() >= 2))
    {
        let va: Vec<&str> = a.bare_numbers.iter().map(String::as_str).collect();
        let vb: Vec<&str> = b.bare_numbers.iter().map(String::as_str).collect();
        Some((va.join(", "), vb.join(", ")))
    } else {
        None
    };

    let has_numeric_mismatch = !numeric_mismatches.is_empty() || bare_numeric_mismatch.is_some();

    // 3. Polarity flip check (EN + TH + EN↔TH), using clause-focused polarity when
    //    multi-clause claims mention the shared topic in a specific clause.
    let (pol_a, cues_a_vec) = focused_polarity(a, &shared_canonical);
    let (pol_b, cues_b_vec) = focused_polarity(b, &shared_canonical);
    let has_polarity_flip = matches!(
        (pol_a, pol_b),
        (Polarity::Positive, Polarity::Negative) | (Polarity::Negative, Polarity::Positive)
    );

    // 4. Temporal overlap conflict check.
    let has_temporal_overlap_conflict = temporal_overlap_window.is_some()
        && (same_topic_key.is_some()
            || has_numeric_mismatch
            || has_polarity_flip
            || shared_canonical.len() >= 2
            || overlap_score >= TOPIC_OVERLAP_MIN);

    // 5. Policy conflict check (standing rule vs ordinary fact, or two conflicting standing rules).
    let involves_policy = a.is_standing_rule || b.is_standing_rule;
    let has_policy_conflict = involves_policy
        && (has_polarity_flip
            || has_numeric_mismatch
            || (same_topic_key.is_some() && a.norm_text != b.norm_text));

    // Must trigger at least one concrete conflict class.
    if !has_numeric_mismatch
        && !has_polarity_flip
        && !has_temporal_overlap_conflict
        && !has_policy_conflict
    {
        return None;
    }

    // Determine primary & secondary classes deterministically.
    let mut detected_classes: Vec<ConflictClass> = Vec::new();
    if has_policy_conflict {
        detected_classes.push(ConflictClass::PolicyConflict);
    }
    if has_temporal_overlap_conflict {
        detected_classes.push(ConflictClass::TemporalOverlap);
    }
    if has_polarity_flip {
        detected_classes.push(ConflictClass::PolarityFlip);
    }
    if has_numeric_mismatch {
        detected_classes.push(ConflictClass::NumericMismatch);
    }

    let conflict_class = detected_classes[0];
    let secondary_classes: Vec<ConflictClass> = detected_classes.into_iter().skip(1).collect();

    // Build deterministic evidence details (redacted).
    let mut evidence_details: Vec<String> = Vec::new();
    for (attr, ra, rb) in &numeric_mismatches {
        evidence_details.push(redact_secrets(&format!("numeric:{attr} ({ra} vs {rb})")).0);
    }
    if let Some((ref va, ref vb)) = bare_numeric_mismatch {
        evidence_details.push(redact_secrets(&format!("numeric:values ([{va}] vs [{vb}])")).0);
    }
    if has_polarity_flip {
        let cues_a = if cues_a_vec.is_empty() {
            polarity_label(pol_a).to_string()
        } else {
            cues_a_vec.join("/")
        };
        let cues_b = if cues_b_vec.is_empty() {
            polarity_label(pol_b).to_string()
        } else {
            cues_b_vec.join("/")
        };
        evidence_details.push(format!(
            "polarity:{} [{}] vs {} [{}]",
            polarity_label(pol_a),
            cues_a,
            polarity_label(pol_b),
            cues_b
        ));
    }
    if let Some(ref win) = temporal_overlap_window {
        evidence_details.push(format!("temporal_overlap:{win}"));
    }
    if has_policy_conflict {
        let role_a = if a.is_standing_rule {
            "standing_rule"
        } else {
            "ordinary_fact"
        };
        let role_b = if b.is_standing_rule {
            "standing_rule"
        } else {
            "ordinary_fact"
        };
        evidence_details.push(format!("policy:{role_a} ({}) vs {role_b} ({})", a.id, b.id));
    }

    let shared_topic_or_key = if let Some(key) = same_topic_key {
        key
    } else if !numeric_mismatches.is_empty() {
        let mut attrs: Vec<&str> = numeric_mismatches
            .iter()
            .map(|(attr, _, _)| attr.as_str())
            .collect();
        attrs.extend(shared_canonical.iter().take(3).map(String::as_str));
        let mut dedup = BTreeSet::new();
        for tok in attrs {
            dedup.insert(tok);
        }
        dedup.into_iter().collect::<Vec<_>>().join(", ")
    } else if !shared_canonical.is_empty() {
        shared_canonical
            .iter()
            .take(5)
            .cloned()
            .collect::<Vec<_>>()
            .join(", ")
    } else {
        a.scope.clone()
    };

    let (severity, conflict_score) = score_contradiction(
        conflict_class,
        a,
        b,
        overlap_score,
        &shared_canonical,
        &numeric_mismatches,
        has_polarity_flip,
    );

    let (explanation_en, explanation_th) = build_bilingual_explanation(&ExplanationContext {
        class: conflict_class,
        a,
        b,
        pol_a,
        pol_b,
        topic: &shared_topic_or_key,
        numeric_mismatches: &numeric_mismatches,
        bare_numeric: bare_numeric_mismatch.as_ref(),
        temporal_overlap: temporal_overlap_window.as_deref(),
    });

    let entry_id = deterministic_contradiction_id(&a.scope, &a.id, &b.id, conflict_class);
    let playbook = build_resolution_playbook(
        &entry_id,
        conflict_class,
        a,
        b,
        &shared_topic_or_key,
        temporal_overlap_window.as_deref(),
    );

    Some(ContradictionEntry {
        id: entry_id,
        scope: a.scope.clone(),
        conflict_class,
        secondary_classes,
        severity,
        conflict_score,
        claim_a_id: a.id.clone(),
        claim_a_source: a.source_kind,
        claim_a_snippet: a.snippet.clone(),
        claim_b_id: b.id.clone(),
        claim_b_source: b.source_kind,
        claim_b_snippet: b.snippet.clone(),
        shared_topic_or_key: redact_secrets(&shared_topic_or_key).0,
        evidence_details,
        explanation_en: redact_secrets(&explanation_en).0,
        explanation_th: redact_secrets(&explanation_th).0,
        playbook,
    })
}

fn score_contradiction(
    class: ConflictClass,
    a: &NormalizedClaim,
    b: &NormalizedClaim,
    overlap_score: f64,
    shared_topics: &[String],
    numeric_mismatches: &[(String, String, String)],
    has_polarity_flip: bool,
) -> (ContradictionSeverity, f64) {
    let max_conf = a.confidence.max(b.confidence);
    let avg_conf = (a.confidence + b.confidence) / 2.0;

    let security_sensitive = shared_topics.iter().any(|t| {
        matches!(
            t.as_str(),
            "auth"
                | "tls"
                | "ssl"
                | "secret"
                | "token"
                | "firewall"
                | "encryption"
                | "password"
                | "production"
                | "permission"
                | "scope"
        )
    });

    let infra_critical_numeric = numeric_mismatches.iter().any(|(attr, _, _)| {
        matches!(
            attr.as_str(),
            "port" | "timeout" | "ttl" | "limit" | "memory" | "rate"
        )
    });

    let severity = match class {
        ConflictClass::PolicyConflict => {
            if (a.is_standing_rule && b.is_standing_rule)
                || ((a.is_pinned || b.is_pinned) && (has_polarity_flip || max_conf >= 0.80))
                || security_sensitive
            {
                ContradictionSeverity::Critical
            } else {
                ContradictionSeverity::High
            }
        }
        ConflictClass::PolarityFlip => {
            if security_sensitive && max_conf >= 0.70 {
                ContradictionSeverity::Critical
            } else if max_conf < 0.45 {
                ContradictionSeverity::Low
            } else if max_conf >= 0.60 || a.topic_key.is_some() {
                ContradictionSeverity::High
            } else {
                ContradictionSeverity::Medium
            }
        }
        ConflictClass::NumericMismatch => {
            if max_conf < 0.45 {
                ContradictionSeverity::Low
            } else if infra_critical_numeric && (max_conf >= 0.70 || a.topic_key.is_some()) {
                ContradictionSeverity::High
            } else {
                ContradictionSeverity::Medium
            }
        }
        ConflictClass::TemporalOverlap => {
            if (a.is_pinned || b.is_pinned) && has_polarity_flip {
                ContradictionSeverity::High
            } else if max_conf < 0.45 {
                ContradictionSeverity::Low
            } else {
                ContradictionSeverity::Medium
            }
        }
    };

    let base = match severity {
        ContradictionSeverity::Critical => 0.90,
        ContradictionSeverity::High => 0.75,
        ContradictionSeverity::Medium => 0.55,
        ContradictionSeverity::Low => 0.35,
    };
    let bonus = 0.05 * avg_conf + 0.05 * overlap_score.clamp(0.0, 1.0);
    let score = ((base + bonus).clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0;
    (severity, score)
}

struct ExplanationContext<'a> {
    class: ConflictClass,
    a: &'a NormalizedClaim,
    b: &'a NormalizedClaim,
    pol_a: Polarity,
    pol_b: Polarity,
    topic: &'a str,
    numeric_mismatches: &'a [(String, String, String)],
    bare_numeric: Option<&'a (String, String)>,
    temporal_overlap: Option<&'a str>,
}

fn build_bilingual_explanation(ctx: &ExplanationContext<'_>) -> (String, String) {
    let ExplanationContext {
        class,
        a,
        b,
        pol_a,
        pol_b,
        topic,
        numeric_mismatches,
        bare_numeric,
        temporal_overlap,
    } = *ctx;
    match class {
        ConflictClass::NumericMismatch => {
            let detail = if let Some((attr, ra, rb)) = numeric_mismatches.first() {
                format!("{attr}: {ra} vs {rb}")
            } else if let Some((va, vb)) = bare_numeric {
                format!("[{va}] vs [{vb}]")
            } else {
                "conflicting numeric parameters".to_string()
            };
            (
                format!(
                    "Numeric mismatch on '{topic}' between {} ({}) and {} ({}): {detail}.",
                    a.id,
                    a.source_kind.as_str(),
                    b.id,
                    b.source_kind.as_str()
                ),
                format!(
                    "พบค่าตัวเลขขัดแย้งกันในหัวข้อ '{topic}' ระหว่าง {} ({}) และ {} ({}): {detail}",
                    a.id,
                    a.source_kind.as_str(),
                    b.id,
                    b.source_kind.as_str()
                ),
            )
        }
        ConflictClass::PolarityFlip => (
            format!(
                "Polarity flip on '{topic}': {} asserts {} directive while {} asserts {} directive.",
                a.id,
                polarity_label(pol_a),
                b.id,
                polarity_label(pol_b)
            ),
            format!(
                "พบทิศทางคำสั่งขัดแย้งกันในหัวข้อ '{topic}': {} ระบุเชิง{} แต่ {} ระบุเชิง{}",
                a.id,
                polarity_label_th(pol_a),
                b.id,
                polarity_label_th(pol_b)
            ),
        ),
        ConflictClass::TemporalOverlap => {
            let window = temporal_overlap.unwrap_or("overlapping active period");
            (
                format!(
                    "Temporal overlap on '{topic}': {} and {} have conflicting assertions simultaneously active during {window}.",
                    a.id, b.id
                ),
                format!(
                    "พบช่วงเวลาที่มีผลบังคับใช้ทับซ้อนกันในหัวข้อ '{topic}': {} และ {} ให้ข้อมูลขัดแย้งกันในช่วงเวลา {window}",
                    a.id, b.id
                ),
            )
        }
        ConflictClass::PolicyConflict => {
            let (rule_id, other_id) = if a.is_standing_rule && !b.is_standing_rule {
                (&a.id, &b.id)
            } else if b.is_standing_rule && !a.is_standing_rule {
                (&b.id, &a.id)
            } else {
                (&a.id, &b.id)
            };
            (
                format!(
                    "Policy conflict on '{topic}': standing rule/policy '{rule_id}' conflicts with claim '{other_id}'."
                ),
                format!(
                    "พบความขัดแย้งกับกฎหลักในหัวข้อ '{topic}': กฎหลัก '{rule_id}' ขัดแย้งกับข้อมูล '{other_id}'"
                ),
            )
        }
    }
}

fn build_resolution_playbook(
    entry_id: &str,
    class: ConflictClass,
    a: &NormalizedClaim,
    b: &NormalizedClaim,
    topic: &str,
    temporal_overlap: Option<&str>,
) -> ResolutionPlaybook {
    let playbook_id = format!("pb-{}", entry_id.trim_start_matches("ctr-"));

    // Determine preferred keeper vs supersede candidate non-destructively.
    let (keeper, supersede) = select_preferred_keeper(a, b);

    match class {
        ConflictClass::PolicyConflict => {
            let keep_id = keeper.id.clone();
            let sup_id = supersede.id.clone();
            ResolutionPlaybook {
                playbook_id,
                primary_action: ResolutionActionKind::KeepPinnedStandingRule,
                recommended_keeper_id: Some(keep_id.clone()),
                recommended_supersede_id: Some(sup_id.clone()),
                non_destructive: true,
                preserves_falsified_records: true,
                summary_en: format!(
                    "Keep standing rule '{keep_id}' as authoritative for '{topic}' and mark '{sup_id}' as Superseded (never delete Falsified warnings)."
                ),
                summary_th: format!(
                    "คงกฎหลัก '{keep_id}' เป็นเกณฑ์อ้างอิงสำหรับ '{topic}' และทำเครื่องหมาย '{sup_id}' เป็น Superseded (ห้ามลบคำเตือนสถานะ Falsified)"
                ),
                steps_en: vec![
                    format!("Verify standing rule '{keep_id}' is still the active team policy for '{topic}'."),
                    format!("Mark conflicting ordinary claim '{sup_id}' as Superseded via non-destructive revision (or amend the rule explicitly via revise_belief)."),
                    "Preserve all Falsified dead-end warnings and audit trail entries intact.".to_string(),
                ],
                steps_th: vec![
                    format!("ยืนยันว่ากฎหลัก '{keep_id}' ยังเป็นนโยบายที่ใช้งานอยู่สำหรับ '{topic}'"),
                    format!("ทำเครื่องหมายข้อมูลที่ขัดแย้ง '{sup_id}' เป็น Superseded แบบไม่ทำลายข้อมูล (หรือแก้ไขกฎอย่างเป็นทางการผ่าน revise_belief)"),
                    "คงคำเตือนสถานะ Falsified และประวัติการแก้ไขทั้งหมดไว้ครบถ้วน".to_string(),
                ],
            }
        }
        ConflictClass::TemporalOverlap => {
            let keep_id = keeper.id.clone();
            let sup_id = supersede.id.clone();
            let win = temporal_overlap.unwrap_or("the overlapping valid-time window");
            ResolutionPlaybook {
                playbook_id,
                primary_action: ResolutionActionKind::SplitTemporalWindows,
                recommended_keeper_id: Some(keep_id.clone()),
                recommended_supersede_id: Some(sup_id.clone()),
                non_destructive: true,
                preserves_falsified_records: true,
                summary_en: format!(
                    "Resolve overlapping valid-time window ({win}) by bounding '{sup_id}' valid_until before '{keep_id}' takes effect, or mark '{sup_id}' Superseded."
                ),
                summary_th: format!(
                    "แก้ช่วงเวลาที่ทับซ้อน ({win}) โดยกำหนด valid_until ของ '{sup_id}' ให้สิ้นสุดก่อน '{keep_id}' เริ่มมีผล หรือทำเครื่องหมาย '{sup_id}' เป็น Superseded"
                ),
                steps_en: vec![
                    format!("Inspect valid_from/valid_until bounds for '{sup_id}' and '{keep_id}' over {win}."),
                    format!("Trim '{sup_id}' valid_until to eliminate overlap (or supersede '{sup_id}' if '{keep_id}' replaces it completely)."),
                    "Keep historical records and any Falsified warnings intact for time-travel auditability.".to_string(),
                ],
                steps_th: vec![
                    format!("ตรวจสอบช่วงเวลา valid_from/valid_until ของ '{sup_id}' และ '{keep_id}' ในช่วง {win}"),
                    format!("ปรับค่า valid_until ของ '{sup_id}' เพื่อไม่ให้ทับซ้อน (หรือเปลี่ยนสถานะ '{sup_id}' เป็น Superseded หาก '{keep_id}' แทนที่ทั้งหมด)"),
                    "เก็บประวัติเดิมและคำเตือนสถานะ Falsified ไว้ครบถ้วนเพื่อรองรับการตรวจสอบย้อนหลัง".to_string(),
                ],
            }
        }
        ConflictClass::NumericMismatch | ConflictClass::PolarityFlip => {
            let has_clear_winner = keeper.is_pinned != supersede.is_pinned
                || keeper.effective_ts != supersede.effective_ts
                || (keeper.confidence - supersede.confidence).abs() >= 0.05;

            if has_clear_winner {
                let keep_id = keeper.id.clone();
                let sup_id = supersede.id.clone();
                ResolutionPlaybook {
                    playbook_id,
                    primary_action: ResolutionActionKind::MarkOlderSuperseded,
                    recommended_keeper_id: Some(keep_id.clone()),
                    recommended_supersede_id: Some(sup_id.clone()),
                    non_destructive: true,
                    preserves_falsified_records: true,
                    summary_en: format!(
                        "Keep newer/higher-priority claim '{keep_id}' for '{topic}' and mark older claim '{sup_id}' as Superseded without deleting Falsified warnings."
                    ),
                    summary_th: format!(
                        "คงข้อมูลที่ใหม่กว่าหรือสำคัญกว่า '{keep_id}' สำหรับ '{topic}' และทำเครื่องหมาย '{sup_id}' เป็น Superseded โดยไม่ลบคำเตือนสถานะ Falsified"
                    ),
                    steps_en: vec![
                        format!("Confirm '{keep_id}' matches the current authoritative configuration for '{topic}'."),
                        format!("Mark '{sup_id}' as Superseded (or call revise_belief) so future recall prefers '{keep_id}'."),
                        "Never hard-delete Falsified dead-end warnings; retain full lineage audit trail.".to_string(),
                    ],
                    steps_th: vec![
                        format!("ตรวจสอบว่า '{keep_id}' ตรงกับค่าที่ใช้งานจริงในปัจจุบันสำหรับ '{topic}'"),
                        format!("ทำเครื่องหมาย '{sup_id}' เป็น Superseded (หรือเรียก revise_belief) เพื่อให้การค้นคืนเลือก '{keep_id}'"),
                        "ห้ามลบคำเตือนสถานะ Falsified และคงประวัติสายความเชื่อมโยงทั้งหมดไว้".to_string(),
                    ],
                }
            } else {
                ResolutionPlaybook {
                    playbook_id,
                    primary_action: ResolutionActionKind::MarkDisputedPendingVerification,
                    recommended_keeper_id: None,
                    recommended_supersede_id: None,
                    non_destructive: true,
                    preserves_falsified_records: true,
                    summary_en: format!(
                        "Both '{}' and '{}' have equal precedence on '{}'; mark Disputed until verified against source of truth, then revise non-destructively.",
                        a.id, b.id, topic
                    ),
                    summary_th: format!(
                        "ทั้ง '{}' และ '{}' มีลำดับความสำคัญเท่ากันในหัวข้อ '{}' ให้ระบุสถานะ Disputed รอตรวจสอบกับแหล่งข้อมูลจริงแล้วปรับปรุงแบบไม่ทำลายข้อมูล",
                        a.id, b.id, topic
                    ),
                    steps_en: vec![
                        format!("Cross-check '{}' vs '{}' against live runtime config or authoritative documentation.", a.id, b.id),
                        format!("Call revise_belief on '{}' with verified evidence_ids to supersede the outdated entry.", topic),
                        "Preserve all Falsified dead-end warnings and audit logs.".to_string(),
                    ],
                    steps_th: vec![
                        format!("ตรวจสอบ '{}' เทียบกับ '{}' กับการตั้งค่าจริงหรือเอกสารอ้างอิงหลัก", a.id, b.id),
                        format!("เรียก revise_belief ในหัวข้อ '{}' พร้อม evidence_ids เพื่อแทนที่ข้อมูลเก่าอย่างเป็นระบบ", topic),
                        "คงคำเตือนสถานะ Falsified และบันทึกตรวจสอบทั้งหมดไว้".to_string(),
                    ],
                }
            }
        }
    }
}

fn select_preferred_keeper<'a>(
    a: &'a NormalizedClaim,
    b: &'a NormalizedClaim,
) -> (&'a NormalizedClaim, &'a NormalizedClaim) {
    // 1. Standing rule beats ordinary fact.
    if a.is_standing_rule != b.is_standing_rule {
        return if a.is_standing_rule { (a, b) } else { (b, a) };
    }
    // 2. Pinned beats unpinned.
    if a.is_pinned != b.is_pinned {
        return if a.is_pinned { (a, b) } else { (b, a) };
    }
    // 3. Newer timestamp beats older timestamp.
    match (a.effective_ts, b.effective_ts) {
        (Some(ta), Some(tb)) if ta != tb => {
            return if ta > tb { (a, b) } else { (b, a) };
        }
        (Some(_), None) => return (a, b),
        (None, Some(_)) => return (b, a),
        _ => {}
    }
    // 4. Higher confidence beats lower confidence.
    match a.confidence.total_cmp(&b.confidence) {
        Ordering::Greater => (a, b),
        Ordering::Less => (b, a),
        Ordering::Equal => {
            if a.id <= b.id {
                (a, b)
            } else {
                (b, a)
            }
        }
    }
}

// ============================================================================
// Bilingual EN+TH NLP Helpers (Deterministic, Zero-LLM)
// ============================================================================

const EN_POSITIVE_PHRASES: [&str; 6] = [
    "turn on",
    "turned on",
    "opt in",
    "must use",
    "always use",
    "is enabled",
];

const EN_POSITIVE_TOKENS: [&str; 13] = [
    "must",
    "always",
    "enable",
    "enabled",
    "allow",
    "allowed",
    "require",
    "required",
    "mandatory",
    "enforce",
    "enforced",
    "true",
    "prefer",
];

const EN_NEGATIVE_PHRASES: [&str; 14] = [
    "must not",
    "mustn't",
    "do not",
    "don't",
    "does not",
    "doesn't",
    "should not",
    "shouldn't",
    "turn off",
    "turned off",
    "stop using",
    "no longer",
    "opt out",
    "not allowed",
];

const EN_NEGATIVE_TOKENS: [&str; 17] = [
    "never",
    "disable",
    "disabled",
    "forbid",
    "forbidden",
    "prohibit",
    "prohibited",
    "deny",
    "denied",
    "avoid",
    "block",
    "blocked",
    "disallow",
    "disallowed",
    "deprecated",
    "false",
    "off",
];

const EN_DOUBLE_NEGATION_PHRASES: [&str; 6] = [
    "never disable",
    "do not disable",
    "don't disable",
    "must not disable",
    "never turn off",
    "do not turn off",
];

const TH_DOUBLE_NEGATION_CUES: [&str; 3] = ["ห้ามปิด", "อย่าปิด", "ไม่ควรปิด"];

const TH_NEGATIVE_CUES: [&str; 13] = [
    "ห้าม",
    "ปิดการใช้งาน",
    "ปิดใช้งาน",
    "ปิด",
    "ไม่อนุญาต",
    "ไม่ต้อง",
    "ไม่ใช้",
    "ไม่ควร",
    "อย่า",
    "งดใช้",
    "เลิกใช้",
    "หลีกเลี่ยง",
    "ยกเลิกการใช้",
];

const TH_POSITIVE_CUES: [&str; 9] = [
    "ต้อง",
    "เปิดการใช้งาน",
    "เปิดใช้งาน",
    "เปิด",
    "อนุญาต",
    "บังคับ",
    "จำเป็นต้อง",
    "ให้ใช้",
    "เสมอ",
];

/// Cross-lingual Thai -> canonical English topic mapping so EN↔TH contradictions align.
const TH_TO_CANONICAL_TOPIC: [(&str, &str); 32] = [
    ("พอร์ต", "port"),
    ("ไทม์เอาต์", "timeout"),
    ("หมดเวลา", "timeout"),
    ("แคช", "cache"),
    ("เทเลเมทรี", "telemetry"),
    ("เซิร์ฟเวอร์", "server"),
    ("เกตเวย์", "gateway"),
    ("ฐานข้อมูล", "database"),
    ("การยืนยันตัวตน", "auth"),
    ("ยืนยันตัวตน", "auth"),
    ("โทเคน", "token"),
    ("รหัสผ่าน", "password"),
    ("การเข้ารหัส", "encryption"),
    ("ไฟร์วอลล์", "firewall"),
    ("พร็อกซี", "proxy"),
    ("โปรดักชัน", "production"),
    ("การผลิต", "production"),
    ("สำรองข้อมูล", "backup"),
    ("ดีบัก", "debug"),
    ("บันทึก", "log"),
    ("หน่วยความจำ", "memory"),
    ("เวิร์กเกอร์", "workers"),
    ("เครือข่าย", "network"),
    ("เซสชัน", "session"),
    ("เว็บฮุก", "webhook"),
    ("คิว", "queue"),
    ("แบตช์", "batch_size"),
    ("ลองใหม่", "retries"),
    ("เวอร์ชัน", "version"),
    ("อัตรา", "rate"),
    ("จำกัด", "limit"),
    ("นโยบาย", "policy"),
];

const EN_STOPWORDS: [&str; 55] = [
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
    "have", "in", "into", "is", "it", "its", "of", "on", "or", "our", "should", "that", "the",
    "their", "this", "to", "we", "will", "with", "use", "using", "set", "value", "must", "never",
    "always", "enable", "enabled", "disable", "disabled", "allow", "allowed", "forbid",
    "forbidden", "not", "true", "false", "only", "redacted", "bearer", "standing",
];

fn focused_polarity(claim: &NormalizedClaim, shared_topics: &[String]) -> (Polarity, Vec<String>) {
    if shared_topics.is_empty()
        || (!claim.norm_text.contains(';') && !claim.norm_text.contains('\n'))
    {
        return (claim.polarity, claim.polarity_cues.clone());
    }
    let shared_set: BTreeSet<&str> = shared_topics.iter().map(String::as_str).collect();
    let matching_clauses: Vec<&str> = claim
        .norm_text
        .split([';', '\n'])
        .map(str::trim)
        .filter(|clause| {
            !clause.is_empty()
                && extract_canonical_topics(clause, None)
                    .iter()
                    .any(|tok| shared_set.contains(tok.as_str()))
        })
        .collect();
    if matching_clauses.is_empty() {
        return (claim.polarity, claim.polarity_cues.clone());
    }
    let focused = matching_clauses.join(" ; ");
    detect_polarity(&focused)
}

fn detect_polarity(norm: &str) -> (Polarity, Vec<String>) {
    let text: Cow<'_, str> = if norm.contains('\u{2019}') {
        Cow::Owned(norm.replace('\u{2019}', "'"))
    } else {
        Cow::Borrowed(norm)
    };
    let tokens: HashSet<String> = tokenize_ascii_alnum(&text).into_iter().collect();

    // Check explicit double negation first (e.g. "never disable", "ห้ามปิด" => Positive).
    let mut double_neg_cues: Vec<String> = Vec::new();
    for phrase in EN_DOUBLE_NEGATION_PHRASES {
        if contains_word_bounded_phrase(&text, phrase) {
            double_neg_cues.push(phrase.to_string());
        }
    }
    for cue in TH_DOUBLE_NEGATION_CUES {
        if text.contains(cue) {
            double_neg_cues.push(cue.to_string());
        }
    }
    if !double_neg_cues.is_empty() {
        double_neg_cues.sort();
        double_neg_cues.dedup();
        return (Polarity::Positive, double_neg_cues);
    }

    let mut neg_cues: Vec<String> = Vec::new();
    for phrase in EN_NEGATIVE_PHRASES {
        if contains_word_bounded_phrase(&text, phrase) {
            neg_cues.push(phrase.to_string());
        }
    }
    for tok in EN_NEGATIVE_TOKENS {
        if tokens.contains(tok) {
            neg_cues.push(tok.to_string());
        }
    }
    for cue in TH_NEGATIVE_CUES {
        if contains_thai_cue(&text, cue) {
            neg_cues.push(cue.to_string());
        }
    }

    if !neg_cues.is_empty() {
        neg_cues.sort();
        neg_cues.dedup();
        return (Polarity::Negative, neg_cues);
    }

    let mut pos_cues: Vec<String> = Vec::new();
    for phrase in EN_POSITIVE_PHRASES {
        if contains_word_bounded_phrase(&text, phrase) {
            pos_cues.push(phrase.to_string());
        }
    }
    for tok in EN_POSITIVE_TOKENS {
        if tokens.contains(tok) {
            pos_cues.push(tok.to_string());
        }
    }
    for cue in TH_POSITIVE_CUES {
        if contains_thai_cue(&text, cue) {
            pos_cues.push(cue.to_string());
        }
    }

    if !pos_cues.is_empty() {
        pos_cues.sort();
        pos_cues.dedup();
        return (Polarity::Positive, pos_cues);
    }

    (Polarity::Neutral, Vec::new())
}

fn polarity_label(p: Polarity) -> &'static str {
    match p {
        Polarity::Positive => "affirmative",
        Polarity::Negative => "prohibitive/negative",
        Polarity::Neutral => "neutral",
    }
}

fn polarity_label_th(p: Polarity) -> &'static str {
    match p {
        Polarity::Positive => "บังคับ/เปิดใช้งาน",
        Polarity::Negative => "ห้าม/ปิดใช้งาน",
        Polarity::Neutral => "กลาง",
    }
}

fn extract_canonical_topics(norm: &str, topic_key: Option<&str>) -> BTreeSet<String> {
    let mut topics = BTreeSet::new();

    if let Some(key) = topic_key {
        for seg in key
            .to_ascii_lowercase()
            .split(|c: char| !c.is_ascii_alphanumeric())
            .filter(|s| s.len() >= 2 && !EN_STOPWORDS.contains(s))
        {
            topics.insert(normalize_en_stem(seg));
        }
    }

    for tok in tokenize_ascii_alnum(norm) {
        if tok.len() >= 2
            && !is_pure_number(&tok)
            && !EN_STOPWORDS.contains(&tok.as_str())
            && !EN_NEGATIVE_TOKENS.contains(&tok.as_str())
            && !EN_POSITIVE_TOKENS.contains(&tok.as_str())
        {
            topics.insert(normalize_en_stem(&tok));
        }
    }

    for (th, en_canon) in TH_TO_CANONICAL_TOPIC {
        if norm.contains(th) {
            topics.insert(en_canon.to_string());
        }
    }

    topics
}

fn normalize_en_stem(tok: &str) -> String {
    match tok {
        "ports" => "port".to_string(),
        "timeouts" => "timeout".to_string(),
        "caches" | "caching" => "cache".to_string(),
        "servers" => "server".to_string(),
        "databases" | "db" => "database".to_string(),
        "authentication" | "authn" => "auth".to_string(),
        "tokens" => "token".to_string(),
        "passwords" => "password".to_string(),
        "logs" | "logging" => "log".to_string(),
        "backups" => "backup".to_string(),
        "debugging" => "debug".to_string(),
        "prod" => "production".to_string(),
        "retry" | "max_retries" => "retries".to_string(),
        "worker" | "threads" | "concurrency" => "workers".to_string(),
        "limits" | "quota" => "limit".to_string(),
        "mem" | "ram" | "vram" => "memory".to_string(),
        "policies" | "rules" | "rule" => "policy".to_string(),
        other => other.to_string(),
    }
}

fn extract_thai_trigrams(norm: &str) -> HashSet<String> {
    let mut out = HashSet::new();
    let mut run = String::new();
    for ch in norm.chars() {
        if is_thai_char(ch) {
            run.push(ch);
        } else if !run.is_empty() {
            push_trigrams(&run, &mut out);
            run.clear();
        }
    }
    if !run.is_empty() {
        push_trigrams(&run, &mut out);
    }
    out
}

fn push_trigrams(run: &str, out: &mut HashSet<String>) {
    let chars: Vec<char> = run.chars().collect();
    if chars.len() < 3 {
        if chars.len() >= 2 {
            out.insert(chars.into_iter().collect());
        }
        return;
    }
    for win in chars.windows(3) {
        out.insert(win.iter().collect());
    }
}

fn named_numeric_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(\b(?:port|timeout|max_retries|retries|retry|workers|threads|concurrency|limit|quota|budget|ttl|expire|batch_size|batch|memory|ram|vram|version|rate|rps|qps|rpm|interval|delay)\b|พอร์ต|ไทม์เอาต์|หมดเวลา|ลองใหม่|เวิร์กเกอร์|จำกัด|แบตช์|หน่วยความจำ|เวอร์ชัน|อัตรา)(?:[^0-9\n;,.]{0,36}?)(?:\s*(?:is|at|to|=|:|คือ|เป็น|เท่ากับ)\s*|\s+)v?([0-9]+(?:\.[0-9]+)*)\s*(ms|milliseconds?|secs?|seconds?|s|mins?|minutes?|m|hrs?|hours?|h|days?|d|kb|mb|gb|tb|วินาที|นาที|ชั่วโมง|วัน|%)?",
        )
        .expect("valid named numeric regex")
    })
}

fn host_port_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)(?:localhost|127\.0\.0\.1|0\.0\.0\.0|[a-z0-9.-]+\.[a-z]{2,}):([0-9]{2,5})\b")
            .expect("valid host:port regex")
    })
}

fn iso_date_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\b[0-9]{4}-[0-9]{2}-[0-9]{2}(?:[tT ][0-9]{2}:[0-9]{2}(?::[0-9]{2})?(?:z|[+-][0-9]{2}:?[0-9]{2})?)?\b")
            .expect("valid iso date regex")
    })
}

fn extract_named_numeric_assertions(norm: &str) -> BTreeMap<String, NumericAssertion> {
    let mut map = BTreeMap::new();

    for caps in named_numeric_regex().captures_iter(norm) {
        let Some(attr_m) = caps.get(1) else {
            continue;
        };
        let Some(num_m) = caps.get(2) else {
            continue;
        };
        let unit = caps.get(3).map(|u| u.as_str()).unwrap_or("");
        let canonical_attr = canonicalize_numeric_attr(attr_m.as_str());
        let raw_num = num_m.as_str();
        let (canonical_val, display) = normalize_numeric_value(raw_num, unit);

        map.entry(canonical_attr.clone()).or_insert(NumericAssertion {
            attribute: canonical_attr,
            canonical_value: canonical_val,
            raw_display: display,
        });
    }

    if !map.contains_key("port") {
        if let Some(caps) = host_port_regex().captures(norm) {
            if let Some(port_m) = caps.get(1) {
                let port_str = port_m.as_str().to_string();
                map.insert(
                    "port".to_string(),
                    NumericAssertion {
                        attribute: "port".to_string(),
                        canonical_value: port_str.clone(),
                        raw_display: port_str,
                    },
                );
            }
        }
    }

    map
}

fn canonicalize_numeric_attr(raw: &str) -> String {
    match raw.to_ascii_lowercase().as_str() {
        "port" | "พอร์ต" => "port".to_string(),
        "timeout" | "ไทม์เอาต์" | "หมดเวลา" => "timeout".to_string(),
        "retry" | "retries" | "max_retries" | "ลองใหม่" => "retries".to_string(),
        "workers" | "threads" | "concurrency" | "เวิร์กเกอร์" => "workers".to_string(),
        "limit" | "quota" | "budget" | "จำกัด" => "limit".to_string(),
        "ttl" | "expire" => "ttl".to_string(),
        "batch" | "batch_size" | "แบตช์" => "batch_size".to_string(),
        "memory" | "ram" | "vram" | "หน่วยความจำ" => "memory".to_string(),
        "version" | "เวอร์ชัน" => "version".to_string(),
        "rate" | "rps" | "qps" | "rpm" | "อัตรา" => "rate".to_string(),
        "interval" | "delay" => "interval".to_string(),
        other => other.to_string(),
    }
}

fn normalize_numeric_value(raw_num: &str, unit: &str) -> (String, String) {
    let unit_lower = unit.trim().to_ascii_lowercase();
    let display = if unit_lower.is_empty() {
        raw_num.to_string()
    } else {
        format!("{raw_num}{unit_lower}")
    };

    // Multi-dot semantic versions stay verbatim (e.g. "2.1.0").
    if raw_num.matches('.').count() > 1 {
        return (format!("ver:{raw_num}"), format!("v{raw_num}"));
    }

    let Ok(val) = raw_num.parse::<f64>() else {
        return (display.clone(), display);
    };

    // Normalize duration units to canonical milliseconds.
    let duration_ms = match unit_lower.as_str() {
        "ms" | "millisecond" | "milliseconds" => Some(val),
        "s" | "sec" | "secs" | "second" | "seconds" | "วินาที" => Some(val * 1_000.0),
        "m" | "min" | "mins" | "minute" | "minutes" | "นาที" => Some(val * 60_000.0),
        "h" | "hr" | "hrs" | "hour" | "hours" | "ชั่วโมง" => Some(val * 3_600_000.0),
        "d" | "day" | "days" | "วัน" => Some(val * 86_400_000.0),
        _ => None,
    };
    if let Some(ms) = duration_ms {
        let canon = format!("dur_ms:{}", ms.round() as i64);
        return (canon, display);
    }

    // Normalize byte sizes to canonical KiB.
    let size_kb = match unit_lower.as_str() {
        "kb" => Some(val),
        "mb" => Some(val * 1024.0),
        "gb" => Some(val * 1024.0 * 1024.0),
        "tb" => Some(val * 1024.0 * 1024.0 * 1024.0),
        _ => None,
    };
    if let Some(kb) = size_kb {
        let canon = format!("size_kb:{}", kb.round() as i64);
        return (canon, display);
    }

    // Plain numeric value normalized without trailing .0 noise.
    if (val - val.round()).abs() < 1e-9 {
        (format!("num:{}{}", val.round() as i64, unit_lower), display)
    } else {
        (format!("num:{val:.4}{unit_lower}"), display)
    }
}

fn extract_bare_numbers(norm: &str) -> BTreeSet<String> {
    let without_dates = iso_date_regex().replace_all(norm, " ");
    let mut nums = BTreeSet::new();
    for raw in without_dates.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '/' | '\\'
            )
    }) {
        let trimmed = raw
            .trim_matches(|c: char| matches!(c, '.' | ':' | '!' | '?' | '`' | '*' | '#' | '='))
            .trim();
        if trimmed.is_empty() {
            continue;
        }
        let candidate = trimmed
            .rsplit_once(':')
            .map(|(_, rhs)| rhs)
            .or_else(|| trimmed.rsplit_once('=').map(|(_, rhs)| rhs))
            .unwrap_or(trimmed);
        if is_pure_number(candidate) {
            nums.insert(candidate.to_string());
        }
    }
    nums
}

fn is_pure_number(tok: &str) -> bool {
    let stripped = tok.strip_prefix('v').unwrap_or(tok);
    !stripped.is_empty()
        && stripped.chars().any(|c| c.is_ascii_digit())
        && stripped.chars().all(|c| {
            c.is_ascii_digit()
                || matches!(c, '.' | 'k' | 'm' | 'g' | 'b' | 's' | 'h' | 'd' | '%')
        })
}

fn compute_temporal_overlap(
    start_a: Option<DateTime<Utc>>,
    end_a: Option<DateTime<Utc>>,
    start_b: Option<DateTime<Utc>>,
    end_b: Option<DateTime<Utc>>,
) -> Option<String> {
    // Half-open intervals [start, end): overlap iff start_a < end_b && start_b < end_a.
    if let (Some(sa), Some(eb)) = (start_a, end_b) {
        if sa >= eb {
            return None;
        }
    }
    if let (Some(sb), Some(ea)) = (start_b, end_a) {
        if sb >= ea {
            return None;
        }
    }

    let overlap_start = match (start_a, start_b) {
        (Some(sa), Some(sb)) => Some(sa.max(sb)),
        (Some(sa), None) => Some(sa),
        (None, Some(sb)) => Some(sb),
        (None, None) => None,
    };
    let overlap_end = match (end_a, end_b) {
        (Some(ea), Some(eb)) => Some(ea.min(eb)),
        (Some(ea), None) => Some(ea),
        (None, Some(eb)) => Some(eb),
        (None, None) => None,
    };

    let start_str = overlap_start
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string())
        .unwrap_or_else(|| "-inf".to_string());
    let end_str = overlap_end
        .map(|dt| dt.format("%Y-%m-%dT%H:%M:%SZ").to_string())
        .unwrap_or_else(|| "+inf".to_string());
    Some(format!("{start_str}..{end_str}"))
}

// ============================================================================
// Utility & Determinism Helpers
// ============================================================================

fn compare_entries_deterministic(a: &ContradictionEntry, b: &ContradictionEntry) -> Ordering {
    b.severity
        .cmp(&a.severity)
        .then_with(|| b.conflict_score.total_cmp(&a.conflict_score))
        .then_with(|| a.scope.to_ascii_lowercase().cmp(&b.scope.to_ascii_lowercase()))
        .then_with(|| a.claim_a_id.cmp(&b.claim_a_id))
        .then_with(|| a.claim_b_id.cmp(&b.claim_b_id))
        .then_with(|| a.id.cmp(&b.id))
}

fn deterministic_contradiction_id(
    scope: &str,
    a_id: &str,
    b_id: &str,
    class: ConflictClass,
) -> String {
    let (first, second) = if a_id <= b_id {
        (a_id, b_id)
    } else {
        (b_id, a_id)
    };
    let mut hasher = Sha256::new();
    hasher.update(scope.to_ascii_lowercase().as_bytes());
    hasher.update(b"\0");
    hasher.update(first.as_bytes());
    hasher.update(b"\0");
    hasher.update(second.as_bytes());
    hasher.update(b"\0");
    hasher.update(class.as_str().as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("ctr-{}", &digest[..12])
}

fn sha256_hex(input: &str) -> String {
    hex::encode(Sha256::digest(input.as_bytes()))
}

fn normalize_scope(scope: &str) -> String {
    let trimmed = scope.trim();
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn scope_allows(effective_scopes: Option<&[String]>, scope: &str) -> bool {
    let Some(allowed) = effective_scopes else {
        return true;
    };
    let norm = normalize_scope(scope);
    allowed.iter().any(|s| s.eq_ignore_ascii_case(&norm))
}

fn is_memory_expired(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    item.expires_at
        .as_deref()
        .and_then(parse_flexible_ts)
        .is_some_and(|dt| dt <= now)
}

fn is_memory_falsified(item: &MemoryItem) -> bool {
    item.idea_status == Some(IdeaStatus::Falsified)
        || item
            .falsified_reason
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty())
}

fn is_memory_standing_rule(item: &MemoryItem) -> bool {
    item.tags.iter().any(|t| {
        let lower = t.trim().to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "standing_rule" | "standing-rule" | "rule" | "policy" | "definition"
        )
    }) || (item.pinned
        && matches!(
            item.kind,
            MemoryKind::Decision | MemoryKind::Preference | MemoryKind::Procedural
        ))
}

fn parse_flexible_ts(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return date
            .and_hms_opt(0, 0, 0)
            .map(|ndt| DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc));
    }
    None
}

fn make_snippet(text: &str, max_chars: usize) -> String {
    let single_line = text.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&single_line, max_chars)
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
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

fn tokenize_ascii_alnum(norm: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut cur = String::new();
    for ch in norm.chars() {
        if ch.is_ascii_alphanumeric() || ch == '_' {
            cur.push(ch);
        } else if !cur.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        out.push(cur);
    }
    out
}

fn contains_word_bounded_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(needle) {
        let abs_idx = start + rel_idx;
        let end_idx = abs_idx + needle.len();
        let before_alnum = haystack[..abs_idx]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric);
        let after_alnum = haystack[end_idx..]
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric);
        if !before_alnum && !after_alnum {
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

fn contains_thai_cue(haystack: &str, cue: &str) -> bool {
    if cue.is_empty() {
        return false;
    }
    let starts_with_po_pla = cue.starts_with('ป');
    let guard_mai_prefix = matches!(cue, "อนุญาต" | "ต้อง" | "เปิด" | "เปิดใช้งาน" | "เปิดการใช้งาน");
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(cue) {
        let abs_idx = start + rel_idx;
        // Prevent "ปิด" from matching inside "เปิด" (preceded by sara e 'เ').
        let preceded_by_sara_e = starts_with_po_pla
            && haystack[..abs_idx]
                .chars()
                .next_back()
                .is_some_and(|ch| ch == 'เ');
        // Prevent positive Thai verbs ("ต้อง", "อนุญาต", "เปิด") from matching when negated by "ไม่".
        let preceded_by_mai = guard_mai_prefix && haystack[..abs_idx].ends_with("ไม่");
        if !preceded_by_sara_e && !preceded_by_mai {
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

fn btree_jaccard(a: &BTreeSet<String>, b: &BTreeSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let inter = a.intersection(b).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

fn hashset_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = small.iter().filter(|tok| large.contains(*tok)).count();
    let union = a.len() + b.len() - inter;
    if union == 0 {
        0.0
    } else {
        inter as f64 / union as f64
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_mem(id: &str, scope: &str, content: &str) -> MemoryItem {
        MemoryItem {
            id: id.to_string(),
            content: content.to_string(),
            namespace: scope.to_string(),
            importance: 0.8,
            created_at: "2026-04-01T00:00:00Z".to_string(),
            updated_at: "2026-04-01T00:00:00Z".to_string(),
            ..Default::default()
        }
    }

    #[test]
    fn detects_cross_lingual_en_th_numeric_and_polarity_conflicts() {
        let m1 = mk_mem("mem-1", "ops", "API gateway port is 7860");
        let m2 = mk_mem("mem-2", "ops", "พอร์ตของ API gateway คือ 8080");
        let report = analyze_memory_contradictions_scoped(&[m1, m2], Some("ops"), None)
            .expect("numeric analysis");
        assert_eq!(report.total_contradictions, 1);
        assert_eq!(
            report.entries[0].conflict_class,
            ConflictClass::NumericMismatch
        );
        assert!(report.entries[0].playbook.non_destructive);
        assert!(report.entries[0].playbook.preserves_falsified_records);

        // Equivalent duration units must NOT false-positive (120s == 2m).
        let eq1 = mk_mem("mem-eq1", "ops", "Worker timeout is 120s");
        let eq2 = mk_mem("mem-eq2", "ops", "ไทม์เอาต์เวิร์กเกอร์คือ 2 นาที");
        let eq_report = analyze_memory_contradictions_scoped(&[eq1, eq2], Some("ops"), None)
            .expect("equal unit check");
        assert_eq!(eq_report.total_contradictions, 0);

        // EN↔TH polarity flip: must enable vs ห้ามเปิด.
        let p1 = mk_mem("mem-p1", "ops", "Telemetry cache must be enabled in production");
        let p2 = mk_mem("mem-p2", "ops", "ห้ามเปิดแคชเทเลเมทรีในโปรดักชัน");
        let p_report = analyze_memory_contradictions_scoped(&[p1, p2], Some("ops"), None)
            .expect("polarity analysis");
        assert_eq!(p_report.total_contradictions, 1);
        assert_eq!(
            p_report.entries[0].conflict_class,
            ConflictClass::PolarityFlip
        );
        assert!(!p_report.entries[0].explanation_en.is_empty());
        assert!(!p_report.entries[0].explanation_th.is_empty());
    }

    #[test]
    fn distinguishes_overlapping_vs_disjoint_temporal_windows() {
        let mut t1 = mk_mem("mem-t1", "deploy", "Primary region is ap-southeast-1");
        t1.metadata
            .insert("topic_key".to_string(), "deploy.primary_region".to_string());
        t1.valid_from = Some("2026-01-01".to_string());
        t1.valid_until = Some("2026-07-01".to_string());

        let mut t2 = mk_mem("mem-t2", "deploy", "Primary region is us-east-1");
        t2.metadata
            .insert("topic_key".to_string(), "deploy.primary_region".to_string());
        t2.valid_from = Some("2026-04-01".to_string());
        t2.valid_until = Some("2026-10-01".to_string());

        let overlap = analyze_memory_contradictions_scoped(&[t1.clone(), t2], Some("deploy"), None)
            .expect("overlap");
        assert_eq!(overlap.total_contradictions, 1);
        assert_eq!(
            overlap.entries[0].conflict_class,
            ConflictClass::TemporalOverlap
        );
        assert_eq!(
            overlap.entries[0].playbook.primary_action,
            ResolutionActionKind::SplitTemporalWindows
        );

        // Disjoint window [2026-07-01, 2026-12-31) must NOT trigger a contradiction.
        let mut t3 = mk_mem("mem-t3", "deploy", "Primary region is eu-central-1");
        t3.metadata
            .insert("topic_key".to_string(), "deploy.primary_region".to_string());
        t3.valid_from = Some("2026-07-01".to_string());
        t3.valid_until = Some("2026-12-31".to_string());

        let disjoint = analyze_memory_contradictions_scoped(&[t1, t3], Some("deploy"), None)
            .expect("disjoint");
        assert_eq!(disjoint.total_contradictions, 0);
    }

    #[test]
    fn detects_policy_conflict_and_preserves_falsified_records() {
        let mut rule = mk_mem("mem-rule", "sec", "Standing rule: TLS encryption must be enabled");
        rule.pinned = true;
        rule.kind = MemoryKind::Decision;
        rule.tags = vec!["standing_rule".to_string()];

        let fact = mk_mem("mem-fact", "sec", "TLS encryption is disabled for staging gateway");

        let mut dead_end = mk_mem("mem-dead", "sec", "Old TLS v1.0 bypass idea");
        dead_end.idea_status = Some(IdeaStatus::Falsified);
        dead_end.falsified_reason = Some("Failed security audit".to_string());

        let report =
            analyze_memory_contradictions_scoped(&[rule, fact, dead_end], Some("sec"), None)
                .expect("policy conflict");
        assert_eq!(report.total_contradictions, 1);
        assert_eq!(
            report.entries[0].conflict_class,
            ConflictClass::PolicyConflict
        );
        assert_eq!(
            report.entries[0].severity,
            ContradictionSeverity::Critical
        );
        assert_eq!(
            report.entries[0].playbook.primary_action,
            ResolutionActionKind::KeepPinnedStandingRule
        );
        assert_eq!(
            report.entries[0].playbook.recommended_keeper_id.as_deref(),
            Some("mem-rule")
        );
        assert_eq!(
            report.entries[0].playbook.recommended_supersede_id.as_deref(),
            Some("mem-fact")
        );
        assert_eq!(report.preserved_falsified_ids, vec!["mem-dead".to_string()]);
    }
}
