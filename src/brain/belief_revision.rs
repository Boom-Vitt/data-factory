//! Phase 57: AGM-Inspired Belief Revision & Epistemic Confidence Propagation.
//!
//! Pure-Rust, deterministic belief ledger persisted atomically at
//! `<store>/brain/beliefs.json`:
//! - Tracks [`BeliefRecord`] entries with topic keys, bounded confidence (`0.0..=1.0`),
//!   source reliability, lifecycle status (`Active | Superseded | Falsified | Disputed`),
//!   upstream lineage (`derived_from`), evidence IDs, and bilingual EN+TH audit trails.
//! - Implements AGM-style belief operations:
//!   - [`assert_belief_scoped`]: register a new belief with secret redaction and scope check.
//!   - [`reinforce_belief_scoped`]: noisy-OR / Bayesian confidence reinforcement with
//!     duplicate-evidence idempotency.
//!   - [`revise_belief_scoped`]: supersede prior `Active`/`Disputed` beliefs on the same
//!     `topic_key` while preserving the full audit trail and never erasing `Falsified` warnings.
//!   - [`falsify_belief_scoped`]: mark a belief `Falsified` (`confidence = 0.0`) and
//!     transitively propagate staleness and confidence decay downstream across `derived_from`
//!     DAG edges within the same scope, guarded against arbitrary directed cycles.
//! - Provides deterministic, fail-closed scoped snapshots via [`query_beliefs_scoped`].

use crate::brain::tokens::narrow_scopes;
use crate::config::{atomic_write, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use uuid::Uuid;

const BELIEFS_FILE_NAME: &str = "beliefs.json";
const BELIEF_LEDGER_VERSION: u32 = 1;
const DEFAULT_SCOPE: &str = "default";
const DEFAULT_SOURCE_AGENT: &str = "agent";
const DEFAULT_CONFIDENCE: f64 = 0.70;
const DEFAULT_SOURCE_RELIABILITY: f64 = 0.80;
const DEFAULT_DOWNSTREAM_PENALTY: f64 = 0.50;
const HOP_PENALTY_ATTENUATION: f64 = 0.75;
const MIN_HOP_PENALTY: f64 = 0.10;
const MAX_HOP_PENALTY: f64 = 0.95;
const DISPUTED_CONFIDENCE_THRESHOLD: f64 = 0.50;
const RECOVERY_CONFIDENCE_THRESHOLD: f64 = 0.65;
const MAX_BELIEFS_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_TOPIC_KEY_CHARS: usize = 160;
const MAX_STATEMENT_CHARS: usize = 8_192;
const MAX_AUDIT_ENTRIES_PER_BELIEF: usize = 128;

static BELIEF_STORE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn lock_belief_store() -> MutexGuard<'static, ()> {
    BELIEF_STORE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Lifecycle state of an epistemic belief in the AGM belief revision ledger.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum BeliefStatus {
    #[default]
    Active,
    Superseded,
    Falsified,
    Disputed,
}

impl BeliefStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Superseded => "superseded",
            Self::Falsified => "falsified",
            Self::Disputed => "disputed",
        }
    }

    pub fn is_active(&self) -> bool {
        matches!(self, Self::Active)
    }

    fn sort_rank(&self) -> u8 {
        match self {
            Self::Active => 0,
            Self::Disputed => 1,
            Self::Falsified => 2,
            Self::Superseded => 3,
        }
    }
}

/// Audit event category recorded on every belief state transition.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BeliefRevisionEventKind {
    Asserted,
    Reinforced,
    Revised,
    Superseded,
    Falsified,
    DownstreamPenalized,
    Disputed,
}

/// Bilingual audit trail entry capturing a single AGM belief revision transition.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefRevisionAuditEntry {
    pub timestamp: String,
    pub kind: BeliefRevisionEventKind,
    pub actor: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub previous_confidence: Option<f64>,
    pub new_confidence: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub related_belief_id: Option<String>,
    pub note_en: String,
    pub note_th: String,
}

/// An epistemic belief tracked inside `<store>/brain/beliefs.json`.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefRecord {
    pub id: String,
    pub topic_key: String,
    pub statement: String,
    /// Epistemic confidence bounded strictly in `[0.0, 1.0]`.
    pub confidence: f64,
    /// Reliability of the originating source in `[0.0, 1.0]`.
    pub source_reliability: f64,
    #[serde(default)]
    pub status: BeliefStatus,
    /// Upstream belief IDs from which this belief was derived.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub derived_from: Vec<String>,
    /// Corroborating or refuting evidence identifiers.
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub evidence_ids: Vec<String>,
    /// Namespace / scope isolation boundary.
    #[serde(default = "default_scope")]
    pub scope: String,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default = "default_source_agent")]
    pub source_agent: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub supersedes: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub superseded_by: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub falsified_reason: Option<String>,
    #[serde(default)]
    pub stale_downstream: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub staleness_reasons: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_from: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub audit_trail: Vec<BeliefRevisionAuditEntry>,
}

fn default_scope() -> String {
    DEFAULT_SCOPE.to_string()
}

fn default_source_agent() -> String {
    DEFAULT_SOURCE_AGENT.to_string()
}

/// Persisted container written atomically to `<store>/brain/beliefs.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BeliefLedger {
    pub version: u32,
    pub updated_at: String,
    pub beliefs: Vec<BeliefRecord>,
}

impl Default for BeliefLedger {
    fn default() -> Self {
        Self {
            version: BELIEF_LEDGER_VERSION,
            updated_at: Utc::now().to_rfc3339(),
            beliefs: Vec::new(),
        }
    }
}

/// Request payload for [`assert_belief`] / [`assert_belief_scoped`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AssertBeliefRequest {
    pub topic_key: String,
    pub statement: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub source_reliability: Option<f64>,
    #[serde(default)]
    pub derived_from: Vec<String>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub source_agent: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Request payload for [`reinforce_belief`] / [`reinforce_belief_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReinforceBeliefRequest {
    pub belief_id: String,
    #[serde(default)]
    pub evidence_id: Option<String>,
    /// Strength of the corroborating observation in `[0.0, 1.0]`.
    pub evidence_confidence: f64,
    /// Reliability of the corroborating source in `[0.0, 1.0]` (defaults to `0.80`).
    #[serde(default)]
    pub source_reliability: Option<f64>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

/// Outcome of reinforcing a belief via noisy-OR / Bayesian confidence update.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReinforceBeliefResult {
    pub belief: BeliefRecord,
    pub previous_confidence: f64,
    pub new_confidence: f64,
    pub evidence_already_recorded: bool,
    pub explanation_en: String,
    pub explanation_th: String,
}

/// Request payload for [`revise_belief`] / [`revise_belief_scoped`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ReviseBeliefRequest {
    pub topic_key: String,
    pub new_statement: String,
    #[serde(default)]
    pub confidence: Option<f64>,
    #[serde(default)]
    pub source_reliability: Option<f64>,
    #[serde(default)]
    pub derived_from: Vec<String>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub valid_from: Option<String>,
    #[serde(default)]
    pub valid_until: Option<String>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Outcome of revising a belief topic while preserving audit trail & `Falsified` warnings.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ReviseBeliefResult {
    pub new_belief: BeliefRecord,
    pub superseded_belief_ids: Vec<String>,
    pub preserved_falsified_ids: Vec<String>,
    pub explanation_en: String,
    pub explanation_th: String,
}

/// Request payload for [`falsify_belief`] / [`falsify_belief_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FalsifyBeliefRequest {
    pub belief_id: String,
    pub reason: String,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub evidence_ids: Vec<String>,
    /// Base fractional confidence penalty applied at hop 1 (`0.05..=0.95`, default `0.50`).
    #[serde(default)]
    pub downstream_penalty: Option<f64>,
}

/// Downstream staleness & confidence decay impact propagated from a falsified ancestor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DownstreamImpact {
    pub belief_id: String,
    pub topic_key: String,
    pub hop_distance: usize,
    pub previous_confidence: f64,
    pub new_confidence: f64,
    pub previous_status: BeliefStatus,
    pub new_status: BeliefStatus,
    pub marked_stale: bool,
}

/// Outcome of falsifying a belief and cascading staleness through `derived_from` DAG edges.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FalsifyBeliefResult {
    pub falsified_belief: BeliefRecord,
    pub downstream_impacts: Vec<DownstreamImpact>,
    pub cycles_detected: usize,
    pub explanation_en: String,
    pub explanation_th: String,
}

/// Query filter for deterministic scoped belief snapshots.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BeliefQuery {
    #[serde(default)]
    pub scope: Option<String>,
    /// Optional topic key filter (case-insensitive exact or dot-prefix match).
    #[serde(default)]
    pub topic_key: Option<String>,
    #[serde(default)]
    pub status: Option<BeliefStatus>,
    #[serde(default)]
    pub min_confidence: Option<f64>,
    /// When `false` (default) and `status` is `None`, returns `Active` beliefs only.
    /// When `true` and `status` is `None`, returns beliefs of all statuses.
    #[serde(default)]
    pub include_inactive: bool,
    #[serde(default)]
    pub stale_only: bool,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Deterministic belief snapshot returned by [`query_beliefs_scoped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct BeliefSnapshot {
    pub computed_at: String,
    pub scopes_queried: Option<Vec<String>>,
    pub total_matched: usize,
    pub active_count: usize,
    pub disputed_count: usize,
    pub superseded_count: usize,
    pub falsified_count: usize,
    pub stale_downstream_count: usize,
    pub beliefs: Vec<BeliefRecord>,
}

/// Canonical ledger path (`<store>/brain/beliefs.json`).
pub fn beliefs_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join(BELIEFS_FILE_NAME)
}

/// Pure noisy-OR / Bayesian confidence reinforcement formula:
/// `p_new = 1 - (1 - p) * (1 - e * r)`, clamped strictly to `[0.0, 1.0]`.
pub fn noisy_or_update(prior: f64, evidence_confidence: f64, source_reliability: f64) -> f64 {
    let p = sanitize_unit_interval(prior, DEFAULT_CONFIDENCE);
    let e = sanitize_unit_interval(evidence_confidence, 0.0);
    let r = sanitize_unit_interval(source_reliability, DEFAULT_SOURCE_RELIABILITY);
    let effective_evidence = (e * r).clamp(0.0, 1.0);
    let updated = 1.0 - (1.0 - p) * (1.0 - effective_evidence);
    round_confidence(updated.clamp(0.0, 1.0))
}

/// Load all persisted beliefs from `<store>/brain/beliefs.json` (returns empty vec if absent).
pub fn load_beliefs(paths: &StorePaths) -> Result<Vec<BeliefRecord>> {
    let _guard = lock_belief_store();
    let ledger = load_ledger_unlocked(paths)?;
    Ok(ledger
        .beliefs
        .into_iter()
        .map(redact_belief_record)
        .collect())
}

/// Assert a new belief without guest scope restriction (local/master admin).
pub fn assert_belief(paths: &StorePaths, req: AssertBeliefRequest) -> Result<BeliefRecord> {
    assert_belief_scoped(paths, req, None)
}

/// Assert a new belief into `<store>/brain/beliefs.json`, enforcing fail-closed scope
/// isolation and secret redaction.
pub fn assert_belief_scoped(
    paths: &StorePaths,
    req: AssertBeliefRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<BeliefRecord> {
    let scope = resolve_write_scope(req.scope.as_deref(), allowed_scopes)?;
    let topic_key = validate_topic_key(&req.topic_key)?;
    let statement = validate_and_redact_statement(&req.statement)?;
    let source_reliability = validate_unit_f64(
        req.source_reliability.unwrap_or(DEFAULT_SOURCE_RELIABILITY),
        "source_reliability",
    )?;
    let confidence = validate_unit_f64(
        req.confidence.unwrap_or(source_reliability.min(DEFAULT_CONFIDENCE)),
        "confidence",
    )?;
    let actor = normalize_actor(req.source_agent.as_deref());
    let valid_from = normalize_optional_timestamp(req.valid_from.as_deref(), "valid_from")?;
    let valid_until = normalize_optional_timestamp(req.valid_until.as_deref(), "valid_until")?;
    validate_temporal_bounds(valid_from.as_deref(), valid_until.as_deref())?;

    let _guard = lock_belief_store();
    let mut ledger = load_ledger_unlocked(paths)?;
    let now = Utc::now().to_rfc3339();
    let id = generate_belief_id(&ledger.beliefs, &scope, &topic_key, &statement);

    let derived_from = clean_id_list(&req.derived_from, Some(&id));
    let evidence_ids = clean_redacted_list(&req.evidence_ids);
    let tags = clean_redacted_list(&req.tags);

    let audit = BeliefRevisionAuditEntry {
        timestamp: now.clone(),
        kind: BeliefRevisionEventKind::Asserted,
        actor: actor.clone(),
        previous_confidence: None,
        new_confidence: round_confidence(confidence),
        related_belief_id: None,
        note_en: format!(
            "Asserted belief on topic '{topic_key}' with confidence {:.3} (reliability {:.3}).",
            confidence, source_reliability
        ),
        note_th: format!(
            "บันทึกความเชื่อใหม่ในหัวข้อ '{topic_key}' ด้วยความมั่นใจ {:.3} (ความน่าเชื่อถือแหล่งข้อมูล {:.3})",
            confidence, source_reliability
        ),
    };

    let record = BeliefRecord {
        id,
        topic_key,
        statement,
        confidence: round_confidence(confidence),
        source_reliability: round_confidence(source_reliability),
        status: BeliefStatus::Active,
        derived_from,
        evidence_ids,
        scope,
        created_at: now.clone(),
        updated_at: now.clone(),
        source_agent: actor,
        supersedes: None,
        superseded_by: None,
        falsified_reason: None,
        stale_downstream: false,
        staleness_reasons: Vec::new(),
        valid_from,
        valid_until,
        pinned: req.pinned,
        tags,
        audit_trail: vec![audit],
    };

    ledger.beliefs.push(record.clone());
    ledger.updated_at = now;
    save_ledger_unlocked(paths, &ledger)?;

    Ok(record)
}

/// Reinforce an existing belief without guest scope restriction.
pub fn reinforce_belief(
    paths: &StorePaths,
    req: ReinforceBeliefRequest,
) -> Result<ReinforceBeliefResult> {
    reinforce_belief_scoped(paths, req, None)
}

/// Reinforce an existing `Active` or `Disputed` belief via noisy-OR confidence update,
/// enforcing fail-closed scope isolation and duplicate-evidence idempotency.
pub fn reinforce_belief_scoped(
    paths: &StorePaths,
    req: ReinforceBeliefRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<ReinforceBeliefResult> {
    let belief_id = req.belief_id.trim();
    if belief_id.is_empty() {
        bail!("belief_id must not be empty");
    }
    let evidence_confidence = validate_unit_f64(req.evidence_confidence, "evidence_confidence")?;
    let source_reliability = validate_unit_f64(
        req.source_reliability.unwrap_or(DEFAULT_SOURCE_RELIABILITY),
        "source_reliability",
    )?;
    let actor = normalize_actor(req.actor.as_deref());
    let evidence_id = req
        .evidence_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| redact_secrets(s).0);
    let custom_note = req
        .note
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| redact_secrets(s).0);

    // Pre-validate allowed scopes even before disk read (fail-closed on empty guest allowlist).
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;

    let _guard = lock_belief_store();
    let mut ledger = load_ledger_unlocked(paths)?;

    let Some(idx) = ledger.beliefs.iter().position(|b| b.id == belief_id) else {
        bail!("belief {belief_id:?} not found");
    };

    if !scope_allows(effective_scopes.as_deref(), &ledger.beliefs[idx].scope) {
        bail!(
            "forbidden scope: belief {belief_id:?} is outside caller's allowed scopes"
        );
    }

    let status = ledger.beliefs[idx].status;
    if matches!(status, BeliefStatus::Falsified | BeliefStatus::Superseded) {
        bail!(
            "cannot reinforce belief {belief_id:?} because its status is {}",
            status.as_str()
        );
    }

    let previous_confidence = ledger.beliefs[idx].confidence;
    let already_recorded = evidence_id.as_deref().is_some_and(|eid| {
        ledger.beliefs[idx]
            .evidence_ids
            .iter()
            .any(|existing| existing == eid)
    });

    let now = Utc::now().to_rfc3339();
    let new_confidence = if already_recorded {
        previous_confidence
    } else {
        if let Some(eid) = evidence_id.clone() {
            ledger.beliefs[idx].evidence_ids.push(eid);
            ledger.beliefs[idx].evidence_ids.sort();
            ledger.beliefs[idx].evidence_ids.dedup();
        }
        noisy_or_update(previous_confidence, evidence_confidence, source_reliability)
    };

    let (explanation_en, explanation_th) = if already_recorded {
        (
            format!(
                "Evidence '{}' was already recorded for belief '{}'; confidence remains {:.3} (idempotent, no double-counting).",
                evidence_id.as_deref().unwrap_or(""),
                belief_id,
                previous_confidence
            ),
            format!(
                "หลักฐาน '{}' ถูกบันทึกไว้ในความเชื่อ '{}' แล้ว ความมั่นใจยังคงเดิมที่ {:.3} (ป้องกันการนับซ้ำ)",
                evidence_id.as_deref().unwrap_or(""),
                belief_id,
                previous_confidence
            ),
        )
    } else {
        let note_suffix_en = custom_note
            .as_deref()
            .map(|n| format!(" Note: {n}"))
            .unwrap_or_default();
        let note_suffix_th = custom_note
            .as_deref()
            .map(|n| format!(" หมายเหตุ: {n}"))
            .unwrap_or_default();
        (
            format!(
                "Reinforced belief '{}' via noisy-OR update: confidence {:.3} -> {:.3} (evidence {:.3} * reliability {:.3}).{}",
                belief_id,
                previous_confidence,
                new_confidence,
                evidence_confidence,
                source_reliability,
                note_suffix_en
            ),
            format!(
                "เสริมความมั่นใจความเชื่อ '{}' ด้วยสูตร Noisy-OR: ความมั่นใจ {:.3} -> {:.3} (หลักฐาน {:.3} * ความน่าเชื่อถือ {:.3}){}",
                belief_id,
                previous_confidence,
                new_confidence,
                evidence_confidence,
                source_reliability,
                note_suffix_th
            ),
        )
    };

    if !already_recorded {
        let record = &mut ledger.beliefs[idx];
        record.confidence = new_confidence;
        // A non-stale Disputed belief can recover to Active once corroborated past threshold.
        if record.status == BeliefStatus::Disputed
            && !record.stale_downstream
            && new_confidence >= RECOVERY_CONFIDENCE_THRESHOLD
        {
            record.status = BeliefStatus::Active;
        }
        record.updated_at = now.clone();
        push_audit_entry(
            &mut record.audit_trail,
            BeliefRevisionAuditEntry {
                timestamp: now.clone(),
                kind: BeliefRevisionEventKind::Reinforced,
                actor,
                previous_confidence: Some(previous_confidence),
                new_confidence,
                related_belief_id: None,
                note_en: explanation_en.clone(),
                note_th: explanation_th.clone(),
            },
        );
        ledger.updated_at = now;
        save_ledger_unlocked(paths, &ledger)?;
    }

    let updated_belief = redact_belief_record(ledger.beliefs[idx].clone());
    Ok(ReinforceBeliefResult {
        belief: updated_belief,
        previous_confidence,
        new_confidence,
        evidence_already_recorded: already_recorded,
        explanation_en,
        explanation_th,
    })
}

/// Revise a belief on `topic_key` without guest scope restriction.
pub fn revise_belief(paths: &StorePaths, req: ReviseBeliefRequest) -> Result<ReviseBeliefResult> {
    revise_belief_scoped(paths, req, None)
}

/// AGM belief revision (`K * phi`): asserts a revised belief on `topic_key` and marks prior
/// `Active` / `Disputed` beliefs on the same `(scope, topic_key)` as `Superseded` while
/// preserving full audit trails and keeping any `Falsified` warnings untouched.
pub fn revise_belief_scoped(
    paths: &StorePaths,
    req: ReviseBeliefRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<ReviseBeliefResult> {
    let scope = resolve_write_scope(req.scope.as_deref(), allowed_scopes)?;
    let topic_key = validate_topic_key(&req.topic_key)?;
    let statement = validate_and_redact_statement(&req.new_statement)?;
    let source_reliability = validate_unit_f64(
        req.source_reliability.unwrap_or(DEFAULT_SOURCE_RELIABILITY),
        "source_reliability",
    )?;
    let confidence = validate_unit_f64(
        req.confidence.unwrap_or(source_reliability),
        "confidence",
    )?;
    let actor = normalize_actor(req.actor.as_deref());
    let reason = req
        .reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| redact_secrets(s).0);
    let valid_from = normalize_optional_timestamp(req.valid_from.as_deref(), "valid_from")?;
    let valid_until = normalize_optional_timestamp(req.valid_until.as_deref(), "valid_until")?;
    validate_temporal_bounds(valid_from.as_deref(), valid_until.as_deref())?;

    let _guard = lock_belief_store();
    let mut ledger = load_ledger_unlocked(paths)?;
    let now = Utc::now().to_rfc3339();
    let new_id = generate_belief_id(&ledger.beliefs, &scope, &topic_key, &statement);

    let mut superseded_belief_ids: Vec<String> = Vec::new();
    let mut preserved_falsified_ids: Vec<String> = Vec::new();
    let mut latest_superseded_id: Option<String> = None;

    // Collect indices deterministically sorted by id so supersession ordering is stable.
    let mut matching_indices: Vec<usize> = ledger
        .beliefs
        .iter()
        .enumerate()
        .filter(|(_, b)| {
            b.scope.eq_ignore_ascii_case(&scope) && b.topic_key.eq_ignore_ascii_case(&topic_key)
        })
        .map(|(i, _)| i)
        .collect();
    matching_indices.sort_by(|&a, &b| {
        ledger.beliefs[a]
            .updated_at
            .cmp(&ledger.beliefs[b].updated_at)
            .then_with(|| ledger.beliefs[a].id.cmp(&ledger.beliefs[b].id))
    });

    for idx in matching_indices {
        match ledger.beliefs[idx].status {
            BeliefStatus::Active | BeliefStatus::Disputed => {
                let prior = &mut ledger.beliefs[idx];
                let prev_conf = prior.confidence;
                prior.status = BeliefStatus::Superseded;
                prior.superseded_by = Some(new_id.clone());
                prior.updated_at = now.clone();
                let reason_en = reason
                    .as_deref()
                    .map(|r| format!(" Reason: {r}"))
                    .unwrap_or_default();
                let reason_th = reason
                    .as_deref()
                    .map(|r| format!(" เหตุผล: {r}"))
                    .unwrap_or_default();
                push_audit_entry(
                    &mut prior.audit_trail,
                    BeliefRevisionAuditEntry {
                        timestamp: now.clone(),
                        kind: BeliefRevisionEventKind::Superseded,
                        actor: actor.clone(),
                        previous_confidence: Some(prev_conf),
                        new_confidence: prev_conf,
                        related_belief_id: Some(new_id.clone()),
                        note_en: format!(
                            "Superseded by revised belief '{new_id}' on topic '{topic_key}'.{reason_en}"
                        ),
                        note_th: format!(
                            "ถูกแทนที่ด้วยความเชื่อฉบับปรับปรุง '{new_id}' ในหัวข้อ '{topic_key}'{reason_th}"
                        ),
                    },
                );
                latest_superseded_id = Some(prior.id.clone());
                superseded_belief_ids.push(prior.id.clone());
            }
            BeliefStatus::Falsified => {
                // Never delete or overwrite Falsified warnings during revision.
                preserved_falsified_ids.push(ledger.beliefs[idx].id.clone());
            }
            BeliefStatus::Superseded => {}
        }
    }

    superseded_belief_ids.sort();
    preserved_falsified_ids.sort();

    let derived_from = clean_id_list(&req.derived_from, Some(&new_id));
    let evidence_ids = clean_redacted_list(&req.evidence_ids);
    let tags = clean_redacted_list(&req.tags);

    let explanation_en = format!(
        "Revised topic '{topic_key}' with new belief '{new_id}' (confidence {:.3}); superseded {} prior belief(s) and preserved {} falsified warning(s).",
        confidence,
        superseded_belief_ids.len(),
        preserved_falsified_ids.len()
    );
    let explanation_th = format!(
        "ปรับปรุงความเชื่อในหัวข้อ '{topic_key}' เป็น '{new_id}' (ความมั่นใจ {:.3}) แทนที่ความเชื่อเดิม {} รายการ และคงคำเตือนที่พิสูจน์ว่าผิดไว้ {} รายการ",
        confidence,
        superseded_belief_ids.len(),
        preserved_falsified_ids.len()
    );

    let new_belief = BeliefRecord {
        id: new_id.clone(),
        topic_key,
        statement,
        confidence: round_confidence(confidence),
        source_reliability: round_confidence(source_reliability),
        status: BeliefStatus::Active,
        derived_from,
        evidence_ids,
        scope,
        created_at: now.clone(),
        updated_at: now.clone(),
        source_agent: actor.clone(),
        supersedes: latest_superseded_id.clone(),
        superseded_by: None,
        falsified_reason: None,
        stale_downstream: false,
        staleness_reasons: Vec::new(),
        valid_from,
        valid_until,
        pinned: req.pinned,
        tags,
        audit_trail: vec![BeliefRevisionAuditEntry {
            timestamp: now.clone(),
            kind: BeliefRevisionEventKind::Revised,
            actor,
            previous_confidence: None,
            new_confidence: round_confidence(confidence),
            related_belief_id: latest_superseded_id,
            note_en: explanation_en.clone(),
            note_th: explanation_th.clone(),
        }],
    };

    ledger.beliefs.push(new_belief.clone());
    ledger.updated_at = now;
    save_ledger_unlocked(paths, &ledger)?;

    Ok(ReviseBeliefResult {
        new_belief,
        superseded_belief_ids,
        preserved_falsified_ids,
        explanation_en,
        explanation_th,
    })
}

/// Falsify a belief and propagate staleness/confidence penalty downstream without guest scope restriction.
pub fn falsify_belief(paths: &StorePaths, req: FalsifyBeliefRequest) -> Result<FalsifyBeliefResult> {
    falsify_belief_scoped(paths, req, None)
}

/// Mark a belief `Falsified` (`confidence = 0.0`) and automatically propagate staleness
/// and confidence decay transitively downstream through `derived_from` DAG edges within
/// the same scope, with cycle protection guaranteeing termination and single penalization
/// per downstream belief.
pub fn falsify_belief_scoped(
    paths: &StorePaths,
    req: FalsifyBeliefRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<FalsifyBeliefResult> {
    let target_id = req.belief_id.trim().to_string();
    if target_id.is_empty() {
        bail!("belief_id must not be empty");
    }
    let raw_reason = req.reason.trim();
    if raw_reason.is_empty() {
        bail!("falsification reason must not be empty");
    }
    let reason = redact_secrets(raw_reason).0;
    let base_penalty = req
        .downstream_penalty
        .map(|p| validate_unit_f64(p, "downstream_penalty"))
        .transpose()?
        .unwrap_or(DEFAULT_DOWNSTREAM_PENALTY)
        .clamp(MIN_HOP_PENALTY, MAX_HOP_PENALTY);
    let actor = normalize_actor(req.actor.as_deref());
    let extra_evidence = clean_redacted_list(&req.evidence_ids);

    let effective_scopes = narrow_scopes(None, allowed_scopes)?;

    let _guard = lock_belief_store();
    let mut ledger = load_ledger_unlocked(paths)?;

    let Some(root_idx) = ledger.beliefs.iter().position(|b| b.id == target_id) else {
        bail!("belief {target_id:?} not found");
    };

    let root_scope = ledger.beliefs[root_idx].scope.clone();
    if !scope_allows(effective_scopes.as_deref(), &root_scope) {
        bail!(
            "forbidden scope: belief {target_id:?} is outside caller's allowed scopes"
        );
    }

    let now = Utc::now().to_rfc3339();

    // 1. Mark target belief as Falsified with confidence = 0.0.
    {
        let root = &mut ledger.beliefs[root_idx];
        let prev_conf = root.confidence;
        root.status = BeliefStatus::Falsified;
        root.confidence = 0.0;
        root.falsified_reason = Some(reason.clone());
        for eid in &extra_evidence {
            if !root.evidence_ids.iter().any(|existing| existing == eid) {
                root.evidence_ids.push(eid.clone());
            }
        }
        root.evidence_ids.sort();
        root.evidence_ids.dedup();
        root.updated_at = now.clone();
        push_audit_entry(
            &mut root.audit_trail,
            BeliefRevisionAuditEntry {
                timestamp: now.clone(),
                kind: BeliefRevisionEventKind::Falsified,
                actor: actor.clone(),
                previous_confidence: Some(prev_conf),
                new_confidence: 0.0,
                related_belief_id: None,
                note_en: format!("Belief falsified: {reason}"),
                note_th: format!("ความเชื่อถูกพิสูจน์ว่าผิดพลาด: {reason}"),
            },
        );
    }

    // 2. Build deterministic forward adjacency list (parent -> derived children) strictly inside `root_scope`.
    let mut id_to_idx: HashMap<String, usize> = HashMap::new();
    let mut forward_edges: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for (idx, b) in ledger.beliefs.iter().enumerate() {
        if !b.scope.eq_ignore_ascii_case(&root_scope) {
            continue;
        }
        id_to_idx.insert(b.id.clone(), idx);
        for parent in &b.derived_from {
            let clean_parent = parent.trim();
            if !clean_parent.is_empty() {
                forward_edges
                    .entry(clean_parent.to_string())
                    .or_default()
                    .insert(b.id.clone());
            }
        }
    }

    // 3. Cycle-safe BFS downstream cascade over `derived_from` DAG edges.
    let mut queue: VecDeque<(String, usize)> = VecDeque::new();
    let mut visited: HashSet<String> = HashSet::new();
    let mut ancestors: HashMap<String, HashSet<String>> = HashMap::new();
    let mut cycles_detected = 0usize;
    let mut downstream_order: Vec<(String, usize)> = Vec::new();

    visited.insert(target_id.clone());
    let mut root_anc = HashSet::new();
    root_anc.insert(target_id.clone());
    ancestors.insert(target_id.clone(), root_anc);
    queue.push_back((target_id.clone(), 0));

    while let Some((current_id, dist)) = queue.pop_front() {
        let Some(children) = forward_edges.get(&current_id) else {
            continue;
        };
        let current_ancestors = ancestors.get(&current_id).cloned().unwrap_or_default();

        for child_id in children {
            if !id_to_idx.contains_key(child_id) {
                continue;
            }
            if visited.contains(child_id) {
                // Only count genuine directed cycles (back-edges to an ancestor of `current_id`),
                // not harmless DAG diamond convergences.
                if current_ancestors.contains(child_id) {
                    cycles_detected += 1;
                }
                continue;
            }
            visited.insert(child_id.clone());
            let mut child_ancestors = current_ancestors.clone();
            child_ancestors.insert(child_id.clone());
            ancestors.insert(child_id.clone(), child_ancestors);

            let next_dist = dist + 1;
            downstream_order.push((child_id.clone(), next_dist));
            queue.push_back((child_id.clone(), next_dist));
        }
    }

    // Sort downstream impacts deterministically by (hop_distance, belief_id).
    downstream_order.sort_by(|a, b| a.1.cmp(&b.1).then_with(|| a.0.cmp(&b.0)));

    let mut downstream_impacts: Vec<DownstreamImpact> = Vec::new();
    for (child_id, hop_distance) in downstream_order {
        let Some(&child_idx) = id_to_idx.get(&child_id) else {
            continue;
        };
        let child = &mut ledger.beliefs[child_idx];
        // Terminal statuses (`Falsified` / `Superseded`) are preserved as-is; only live beliefs decay.
        if matches!(child.status, BeliefStatus::Falsified | BeliefStatus::Superseded) {
            continue;
        }

        let prev_conf = child.confidence;
        let prev_status = child.status;
        let exponent = i32::try_from(hop_distance.saturating_sub(1)).unwrap_or(i32::MAX);
        let hop_penalty = (base_penalty * HOP_PENALTY_ATTENUATION.powi(exponent))
            .clamp(MIN_HOP_PENALTY, MAX_HOP_PENALTY);
        let new_conf = round_confidence((prev_conf * (1.0 - hop_penalty)).clamp(0.0, 1.0));

        child.confidence = new_conf;
        child.stale_downstream = true;
        let stale_tag = format!("upstream_falsified:{target_id}:hop={hop_distance}");
        if !child.staleness_reasons.contains(&stale_tag) {
            child.staleness_reasons.push(stale_tag);
            child.staleness_reasons.sort();
        }
        if child.status == BeliefStatus::Active && new_conf < DISPUTED_CONFIDENCE_THRESHOLD {
            child.status = BeliefStatus::Disputed;
        }
        child.updated_at = now.clone();
        push_audit_entry(
            &mut child.audit_trail,
            BeliefRevisionAuditEntry {
                timestamp: now.clone(),
                kind: BeliefRevisionEventKind::DownstreamPenalized,
                actor: actor.clone(),
                previous_confidence: Some(prev_conf),
                new_confidence: new_conf,
                related_belief_id: Some(target_id.clone()),
                note_en: format!(
                    "Upstream belief '{target_id}' falsified (hop {hop_distance}); confidence penalized {:.3} -> {:.3} and marked stale.",
                    prev_conf, new_conf
                ),
                note_th: format!(
                    "ความเชื่อต้นทาง '{target_id}' ถูกพิสูจน์ว่าผิด (ระยะ {hop_distance} ขั้น) ลดความมั่นใจจาก {:.3} -> {:.3} และทำเครื่องหมายว่าล้าสมัย",
                    prev_conf, new_conf
                ),
            },
        );

        downstream_impacts.push(DownstreamImpact {
            belief_id: child.id.clone(),
            topic_key: child.topic_key.clone(),
            hop_distance,
            previous_confidence: prev_conf,
            new_confidence: new_conf,
            previous_status: prev_status,
            new_status: child.status,
            marked_stale: true,
        });
    }

    ledger.updated_at = now;
    save_ledger_unlocked(paths, &ledger)?;

    let falsified_belief = redact_belief_record(ledger.beliefs[root_idx].clone());
    let explanation_en = format!(
        "Falsified belief '{target_id}' (confidence -> 0.000). Propagated staleness/confidence penalty to {} downstream belief(s) ({} cycle edge(s) guarded).",
        downstream_impacts.len(),
        cycles_detected
    );
    let explanation_th = format!(
        "ทำเครื่องหมายความเชื่อ '{target_id}' ว่าผิดพลาด (ความมั่นใจ -> 0.000) และส่งต่อสถานะล้าสมัยพร้อมลดความมั่นใจไปยังความเชื่อปลายทาง {} รายการ (ป้องกันวงจรวนซ้ำ {} เส้น)",
        downstream_impacts.len(),
        cycles_detected
    );

    Ok(FalsifyBeliefResult {
        falsified_belief,
        downstream_impacts,
        cycles_detected,
        explanation_en,
        explanation_th,
    })
}

/// Query deterministic belief snapshots without guest scope restriction.
pub fn query_beliefs(paths: &StorePaths, query: &BeliefQuery) -> Result<BeliefSnapshot> {
    query_beliefs_scoped(paths, query, None)
}

/// Query deterministic belief snapshots from `<store>/brain/beliefs.json` with
/// fail-closed guest scope isolation and secret redaction.
pub fn query_beliefs_scoped(
    paths: &StorePaths,
    query: &BeliefQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<BeliefSnapshot> {
    let effective_scopes = narrow_scopes(query.scope.as_deref(), allowed_scopes)?;
    let topic_filter = query
        .topic_key
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let min_confidence = query
        .min_confidence
        .map(|v| validate_unit_f64(v, "min_confidence"))
        .transpose()?;

    let _guard = lock_belief_store();
    let ledger = load_ledger_unlocked(paths)?;

    let mut active_count = 0usize;
    let mut disputed_count = 0usize;
    let mut superseded_count = 0usize;
    let mut falsified_count = 0usize;
    let mut stale_downstream_count = 0usize;

    let mut matched: Vec<BeliefRecord> = Vec::new();
    for raw in ledger.beliefs {
        if !scope_allows(effective_scopes.as_deref(), &raw.scope) {
            continue;
        }
        let rec = redact_belief_record(raw);

        match rec.status {
            BeliefStatus::Active => active_count += 1,
            BeliefStatus::Disputed => disputed_count += 1,
            BeliefStatus::Superseded => superseded_count += 1,
            BeliefStatus::Falsified => falsified_count += 1,
        }
        if rec.stale_downstream {
            stale_downstream_count += 1;
        }

        if let Some(expected_status) = query.status {
            if rec.status != expected_status {
                continue;
            }
        } else if !query.include_inactive && rec.status != BeliefStatus::Active {
            continue;
        }

        if let Some(ref tf) = topic_filter {
            let key_lower = rec.topic_key.to_ascii_lowercase();
            let prefix = format!("{tf}.");
            if key_lower != *tf && !key_lower.starts_with(&prefix) {
                continue;
            }
        }

        if let Some(min_c) = min_confidence {
            if rec.confidence < min_c {
                continue;
            }
        }

        if query.stale_only && !rec.stale_downstream {
            continue;
        }

        matched.push(rec);
    }

    matched.sort_by(compare_beliefs_deterministic);
    let total_matched = matched.len();
    if let Some(limit) = query.limit {
        matched.truncate(limit);
    }

    Ok(BeliefSnapshot {
        computed_at: Utc::now().to_rfc3339(),
        scopes_queried: effective_scopes,
        total_matched,
        active_count,
        disputed_count,
        superseded_count,
        falsified_count,
        stale_downstream_count,
        beliefs: matched,
    })
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn compare_beliefs_deterministic(a: &BeliefRecord, b: &BeliefRecord) -> Ordering {
    a.status
        .sort_rank()
        .cmp(&b.status.sort_rank())
        .then_with(|| b.confidence.total_cmp(&a.confidence))
        .then_with(|| {
            a.topic_key
                .to_ascii_lowercase()
                .cmp(&b.topic_key.to_ascii_lowercase())
        })
        .then_with(|| a.scope.to_ascii_lowercase().cmp(&b.scope.to_ascii_lowercase()))
        .then_with(|| a.id.cmp(&b.id))
}

fn scope_allows(effective_scopes: Option<&[String]>, scope: &str) -> bool {
    let Some(allowed) = effective_scopes else {
        return true;
    };
    let norm = normalize_scope(scope);
    allowed.iter().any(|s| s.eq_ignore_ascii_case(&norm))
}

fn normalize_scope(scope: &str) -> String {
    let trimmed = scope.trim();
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn resolve_write_scope(
    requested: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<String> {
    let narrowed = narrow_scopes(requested, allowed_scopes)?;
    match narrowed {
        None => Ok(DEFAULT_SCOPE.to_string()),
        Some(scopes) => {
            if let Some(first) = scopes.into_iter().next() {
                Ok(first)
            } else {
                bail!("forbidden scope: no allowed scope available for write")
            }
        }
    }
}

fn validate_topic_key(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("topic_key must not be empty");
    }
    if trimmed.chars().any(|ch| ch.is_control()) {
        bail!("topic_key must not contain control characters");
    }
    if trimmed.chars().count() > MAX_TOPIC_KEY_CHARS {
        bail!("topic_key exceeds maximum length of {MAX_TOPIC_KEY_CHARS} characters");
    }
    let redacted = redact_secrets(trimmed).0;
    Ok(redacted)
}

fn validate_and_redact_statement(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("belief statement must not be empty");
    }
    if trimmed.chars().count() > MAX_STATEMENT_CHARS {
        bail!("belief statement exceeds maximum length of {MAX_STATEMENT_CHARS} characters");
    }
    Ok(redact_secrets(trimmed).0)
}

fn validate_unit_f64(val: f64, field: &str) -> Result<f64> {
    if !val.is_finite() {
        bail!("{field} must be a finite number");
    }
    if !(0.0..=1.0).contains(&val) {
        bail!("{field} must be within 0.0..=1.0, got {val}");
    }
    Ok(val)
}

fn sanitize_unit_interval(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        fallback.clamp(0.0, 1.0)
    }
}

fn round_confidence(val: f64) -> f64 {
    ((val.clamp(0.0, 1.0)) * 1_000_000.0).round() / 1_000_000.0
}

fn normalize_actor(actor: Option<&str>) -> String {
    match actor.map(str::trim).filter(|s| !s.is_empty()) {
        Some(a) => redact_secrets(a).0,
        None => DEFAULT_SOURCE_AGENT.to_string(),
    }
}

fn clean_id_list(ids: &[String], exclude_self: Option<&str>) -> Vec<String> {
    let mut set = BTreeSet::new();
    for raw in ids {
        let trimmed = raw.trim();
        if trimmed.is_empty() || exclude_self.is_some_and(|s| s == trimmed) {
            continue;
        }
        set.insert(redact_secrets(trimmed).0);
    }
    set.into_iter().collect()
}

fn clean_redacted_list(items: &[String]) -> Vec<String> {
    let mut set = BTreeSet::new();
    for raw in items {
        let trimmed = raw.trim();
        if !trimmed.is_empty() {
            set.insert(redact_secrets(trimmed).0);
        }
    }
    set.into_iter().collect()
}

fn parse_flexible_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if let Ok(date) = chrono::NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        return date
            .and_hms_opt(0, 0, 0)
            .map(|ndt| DateTime::<Utc>::from_naive_utc_and_offset(ndt, Utc));
    }
    None
}

fn normalize_optional_timestamp(raw: Option<&str>, field: &str) -> Result<Option<String>> {
    let Some(s) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    let parsed = parse_flexible_timestamp(s)
        .ok_or_else(|| anyhow!("{field} must be a valid RFC-3339 timestamp or YYYY-MM-DD date"))?;
    Ok(Some(parsed.to_rfc3339()))
}

fn validate_temporal_bounds(valid_from: Option<&str>, valid_until: Option<&str>) -> Result<()> {
    if let (Some(from_s), Some(until_s)) = (valid_from, valid_until) {
        if let (Some(from_dt), Some(until_dt)) = (
            parse_flexible_timestamp(from_s),
            parse_flexible_timestamp(until_s),
        ) {
            if until_dt <= from_dt {
                bail!("valid_until ({until_s}) must be strictly after valid_from ({from_s})");
            }
        }
    }
    Ok(())
}

fn generate_belief_id(
    existing: &[BeliefRecord],
    scope: &str,
    topic_key: &str,
    statement: &str,
) -> String {
    for _ in 0..8 {
        let mut hasher = Sha256::new();
        hasher.update(scope.as_bytes());
        hasher.update(b"\0");
        hasher.update(topic_key.as_bytes());
        hasher.update(b"\0");
        hasher.update(statement.as_bytes());
        hasher.update(b"\0");
        hasher.update(Uuid::new_v4().as_bytes());
        let digest = hex::encode(hasher.finalize());
        let candidate = format!("bel-{}", &digest[..12]);
        if !existing.iter().any(|b| b.id == candidate) {
            return candidate;
        }
    }
    format!("bel-{}", Uuid::new_v4().simple())
}

fn push_audit_entry(trail: &mut Vec<BeliefRevisionAuditEntry>, entry: BeliefRevisionAuditEntry) {
    trail.push(entry);
    if trail.len() > MAX_AUDIT_ENTRIES_PER_BELIEF {
        let drop_count = trail.len() - MAX_AUDIT_ENTRIES_PER_BELIEF;
        trail.drain(0..drop_count);
    }
}

fn redact_belief_record(mut rec: BeliefRecord) -> BeliefRecord {
    rec.topic_key = redact_secrets(&rec.topic_key).0;
    rec.statement = redact_secrets(&rec.statement).0;
    rec.scope = redact_secrets(&rec.scope).0;
    rec.source_agent = redact_secrets(&rec.source_agent).0;
    rec.falsified_reason = rec.falsified_reason.as_deref().map(|r| redact_secrets(r).0);
    rec.evidence_ids = rec
        .evidence_ids
        .into_iter()
        .map(|e| redact_secrets(&e).0)
        .collect();
    rec.tags = rec.tags.into_iter().map(|t| redact_secrets(&t).0).collect();
    rec.staleness_reasons = rec
        .staleness_reasons
        .into_iter()
        .map(|r| redact_secrets(&r).0)
        .collect();
    rec.audit_trail = rec
        .audit_trail
        .into_iter()
        .map(|mut entry| {
            entry.actor = redact_secrets(&entry.actor).0;
            entry.note_en = redact_secrets(&entry.note_en).0;
            entry.note_th = redact_secrets(&entry.note_th).0;
            entry
        })
        .collect();
    rec
}

fn load_ledger_unlocked(paths: &StorePaths) -> Result<BeliefLedger> {
    let path = beliefs_file(paths);
    if !path.exists() {
        return Ok(BeliefLedger::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to inspect belief ledger {}", path.display()))?;
    if meta.len() > MAX_BELIEFS_FILE_BYTES {
        bail!(
            "belief ledger {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_BELIEFS_FILE_BYTES
        );
    }
    let file = File::open(&path)
        .with_context(|| format!("failed to open belief ledger {}", path.display()))?;
    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_BELIEFS_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read belief ledger {}", path.display()))?;
    if bytes.len() as u64 > MAX_BELIEFS_FILE_BYTES {
        bail!(
            "belief ledger {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_BELIEFS_FILE_BYTES
        );
    }
    if bytes.is_empty() {
        return Ok(BeliefLedger::default());
    }
    let ledger: BeliefLedger = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse belief ledger {}", path.display()))?;
    Ok(ledger)
}

fn save_ledger_unlocked(paths: &StorePaths, ledger: &BeliefLedger) -> Result<()> {
    paths.ensure_dirs()?;
    let mut canonical = ledger.clone();
    canonical.beliefs.sort_by(|a, b| a.id.cmp(&b.id));
    let json = serde_json::to_string_pretty(&canonical)
        .context("failed to serialize belief ledger")?;
    atomic_write(&beliefs_file(paths), json.as_bytes())
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn noisy_or_update_is_monotonic_commutative_and_bounded() {
        let p0 = 0.5;
        let p1 = noisy_or_update(p0, 0.8, 0.75);
        // 1 - 0.5 * (1 - 0.6) = 1 - 0.2 = 0.8
        assert!((p1 - 0.8).abs() < 1e-6);

        // Order independence of two corroborations.
        let ab = noisy_or_update(noisy_or_update(0.4, 0.7, 0.8), 0.6, 0.9);
        let ba = noisy_or_update(noisy_or_update(0.4, 0.6, 0.9), 0.7, 0.8);
        assert!((ab - ba).abs() < 1e-6);

        // Bounded at 1.0.
        assert!((noisy_or_update(1.0, 1.0, 1.0) - 1.0).abs() < 1e-9);
        assert!((noisy_or_update(0.0, 0.0, 0.0) - 0.0).abs() < 1e-9);
    }

    #[test]
    fn assert_reinforce_and_idempotent_evidence_work_end_to_end() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let b = assert_belief(
            &paths,
            AssertBeliefRequest {
                topic_key: "service.port".to_string(),
                statement: "Gateway listens on port 7860".to_string(),
                confidence: Some(0.60),
                source_reliability: Some(0.85),
                evidence_ids: vec!["ev-01".to_string()],
                scope: Some("infra".to_string()),
                ..Default::default()
            },
        )
        .expect("assert belief");

        assert_eq!(b.status, BeliefStatus::Active);
        assert!((b.confidence - 0.60).abs() < 1e-6);

        // Reinforce with new evidence.
        let r1 = reinforce_belief(
            &paths,
            ReinforceBeliefRequest {
                belief_id: b.id.clone(),
                evidence_id: Some("ev-02".to_string()),
                evidence_confidence: 0.75,
                source_reliability: Some(0.80),
                actor: Some("verifier".to_string()),
                note: None,
            },
        )
        .expect("reinforce");
        assert!(!r1.evidence_already_recorded);
        // 1 - 0.4 * (1 - 0.6) = 0.84
        assert!((r1.new_confidence - 0.84).abs() < 1e-6);

        // Replaying the same evidence ID must be idempotent.
        let r2 = reinforce_belief(
            &paths,
            ReinforceBeliefRequest {
                belief_id: b.id.clone(),
                evidence_id: Some("ev-02".to_string()),
                evidence_confidence: 0.99,
                source_reliability: Some(1.0),
                actor: Some("verifier".to_string()),
                note: None,
            },
        )
        .expect("idempotent reinforce");
        assert!(r2.evidence_already_recorded);
        assert!((r2.new_confidence - r1.new_confidence).abs() < 1e-6);
    }

    #[test]
    fn falsification_cascade_handles_cycles_without_infinite_loop() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let a = assert_belief(
            &paths,
            AssertBeliefRequest {
                topic_key: "dag.a".to_string(),
                statement: "Base assumption A".to_string(),
                confidence: Some(0.90),
                scope: Some("lab".to_string()),
                ..Default::default()
            },
        )
        .expect("a");
        let b = assert_belief(
            &paths,
            AssertBeliefRequest {
                topic_key: "dag.b".to_string(),
                statement: "Derived B from A".to_string(),
                confidence: Some(0.80),
                derived_from: vec![a.id.clone()],
                scope: Some("lab".to_string()),
                ..Default::default()
            },
        )
        .expect("b");
        let c = assert_belief(
            &paths,
            AssertBeliefRequest {
                topic_key: "dag.c".to_string(),
                statement: "Derived C from B".to_string(),
                confidence: Some(0.80),
                derived_from: vec![b.id.clone()],
                scope: Some("lab".to_string()),
                ..Default::default()
            },
        )
        .expect("c");

        // Inject a cycle A <- C into the persisted ledger to simulate corrupted/cyclic DAG input.
        {
            let _guard = lock_belief_store();
            let mut ledger = load_ledger_unlocked(&paths).expect("load");
            if let Some(rec_a) = ledger.beliefs.iter_mut().find(|x| x.id == a.id) {
                rec_a.derived_from.push(c.id.clone());
            }
            save_ledger_unlocked(&paths, &ledger).expect("save cycle");
        }

        let res = falsify_belief(
            &paths,
            FalsifyBeliefRequest {
                belief_id: a.id.clone(),
                reason: "Benchmark disproved assumption A".to_string(),
                actor: Some("evaluator".to_string()),
                evidence_ids: vec!["bench-99".to_string()],
                downstream_penalty: Some(0.50),
            },
        )
        .expect("falsify with cycle guard");

        assert_eq!(res.falsified_belief.status, BeliefStatus::Falsified);
        assert_eq!(res.falsified_belief.confidence, 0.0);
        assert_eq!(res.downstream_impacts.len(), 2);
        assert_eq!(res.cycles_detected, 1);

        let impact_b = res
            .downstream_impacts
            .iter()
            .find(|i| i.belief_id == b.id)
            .expect("impact b");
        assert_eq!(impact_b.hop_distance, 1);
        assert!((impact_b.new_confidence - 0.40).abs() < 1e-6);
        assert_eq!(impact_b.new_status, BeliefStatus::Disputed);

        let impact_c = res
            .downstream_impacts
            .iter()
            .find(|i| i.belief_id == c.id)
            .expect("impact c");
        assert_eq!(impact_c.hop_distance, 2);
        // Hop 2 penalty = 0.50 * 0.75 = 0.375 => 0.80 * 0.625 = 0.50
        assert!((impact_c.new_confidence - 0.50).abs() < 1e-6);
        assert!(impact_c.marked_stale);
    }

    #[test]
    fn redacts_secrets_and_enforces_fail_closed_scopes() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let secret_stmt = concat!(
            "Connect using token sk-",
            "proj-abcdefghijklmnopqrstuvwxyz123456 on prod"
        );
        let rec = assert_belief_scoped(
            &paths,
            AssertBeliefRequest {
                topic_key: "prod.token".to_string(),
                statement: secret_stmt.to_string(),
                scope: Some("prod".to_string()),
                ..Default::default()
            },
            Some(&["prod".to_string()]),
        )
        .expect("allowed write");
        assert!(rec.statement.contains("[REDACTED]"));
        assert!(!rec.statement.contains("abcdefghijklmnopqrstuvwxyz"));

        // Guest scoped to "public" cannot query or falsify "prod".
        let public_only = vec!["public".to_string()];
        let snap = query_beliefs_scoped(&paths, &BeliefQuery::default(), Some(&public_only))
            .expect("public query");
        assert_eq!(snap.total_matched, 0);

        let err = query_beliefs_scoped(
            &paths,
            &BeliefQuery {
                scope: Some("prod".to_string()),
                ..Default::default()
            },
            Some(&public_only),
        )
        .expect_err("must reject forbidden scope");
        assert!(err.to_string().contains("forbidden scope"));

        let falsify_err = falsify_belief_scoped(
            &paths,
            FalsifyBeliefRequest {
                belief_id: rec.id.clone(),
                reason: "unauthorized attempt".to_string(),
                actor: None,
                evidence_ids: Vec::new(),
                downstream_penalty: None,
            },
            Some(&public_only),
        )
        .expect_err("must reject cross-scope falsification");
        assert!(falsify_err.to_string().contains("forbidden scope"));
    }
}
