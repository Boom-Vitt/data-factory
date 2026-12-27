//! Closed-Loop Self-Improving Fine-Tune & Hard-Negative Feedback Flywheel.
//!
//! Captures retrieval misses, wrong citations, user corrections, and positive signals
//! in a bounded, secret-redacted JSONL store (`paths.evals/retrieval_feedback.jsonl`),
//! mines scope-isolated hard-negative embedding triplets, correction DPO pairs, and
//! grounded retrieval SFT samples (`paths.exports/flywheel_*.jsonl`), and runs an
//! A/B regression gate comparing baseline Hybrid RAG against Agentic MaxSim-reranked
//! retrieval with an append-only cycle ledger (`paths.evals/flywheel_ledger.jsonl`).

use crate::brain::ingest::load_chunks;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{BrainChunk, RagEvalCase, RagEvalReport, RagQueryRequest, RetrievalMode};
use crate::bridge::eval::{
    evaluate_agentic_reranked_mode, evaluate_rag_cases_scoped, generate_self_eval_cases,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::rag::query_rag_scoped;
use crate::rag::retriever::chunk_allowed_in_scopes;
use crate::rag::tokenizer::tokenize;
use crate::rag::verifier::ClaimStatus;
use crate::redact::redact_secrets;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use uuid::Uuid;

const FEEDBACK_FILE_NAME: &str = "retrieval_feedback.jsonl";
const LEDGER_FILE_NAME: &str = "flywheel_ledger.jsonl";
const HARD_NEGATIVES_EXPORT_FILE: &str = "flywheel_hard_negatives.jsonl";
const CORRECTION_DPO_EXPORT_FILE: &str = "flywheel_correction_dpo.jsonl";
const RETRIEVAL_SFT_EXPORT_FILE: &str = "flywheel_retrieval_sft.jsonl";

const DEFAULT_NAMESPACE: &str = "default";
const MAX_NAMESPACE_CHARS: usize = 128;
const MAX_FEEDBACK_EVENTS: usize = 2_000;
const MAX_LEDGER_ENTRIES: usize = 200;
const MAX_FLYWHEEL_EVAL_CASES: usize = 64;
const FLYWHEEL_EVAL_TOP_K: usize = 5;
const MINING_RAG_TOP_K: usize = 5;
const REFERENCE_SNIPPET_CHARS: usize = 240;
const ID_HEX_CHARS: usize = 12;
const MAX_VERIFICATION_FEEDBACK_CLAIMS: usize = 5;
const VERIFIER_AGENT_ID: &str = "citation_verifier";

/// Category of retrieval feedback recorded by a user or connected agent.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum FeedbackKind {
    #[serde(rename = "low_confidence_miss")]
    LowConfidenceMiss,
    #[serde(rename = "user_correction")]
    UserCorrection,
    #[serde(rename = "wrong_citation")]
    WrongCitation,
    #[serde(rename = "positive_signal")]
    PositiveSignal,
}

impl FeedbackKind {
    /// Returns the canonical `snake_case` representation of this feedback kind.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::LowConfidenceMiss => "low_confidence_miss",
            Self::UserCorrection => "user_correction",
            Self::WrongCitation => "wrong_citation",
            Self::PositiveSignal => "positive_signal",
        }
    }

    /// Parses a feedback kind string (accepts `snake_case`, `kebab-case`, and case-insensitive input).
    pub fn parse_kind(raw: &str) -> Result<Self> {
        let normalized = raw.trim().to_ascii_lowercase().replace(['-', ' '], "_");
        match normalized.as_str() {
            "low_confidence_miss" => Ok(Self::LowConfidenceMiss),
            "user_correction" => Ok(Self::UserCorrection),
            "wrong_citation" => Ok(Self::WrongCitation),
            "positive_signal" => Ok(Self::PositiveSignal),
            _ => bail!("unknown feedback kind: {raw:?}"),
        }
    }
}

/// Persisted retrieval feedback event stored in `paths.evals/retrieval_feedback.jsonl`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalFeedbackEvent {
    pub id: String,
    pub timestamp: String,
    pub kind: FeedbackKind,
    pub query: String,
    pub namespace: String,
    #[serde(default)]
    pub expected_answer: Option<String>,
    #[serde(default)]
    pub correct_chunk_ids: Vec<String>,
    #[serde(default)]
    pub wrong_chunk_ids: Vec<String>,
    #[serde(default)]
    pub bad_answer: Option<String>,
    #[serde(default)]
    pub top_score: Option<f64>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

/// Request payload for logging a new retrieval feedback event.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LogFeedbackRequest {
    pub kind: FeedbackKind,
    pub query: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub expected_answer: Option<String>,
    #[serde(default)]
    pub correct_chunk_ids: Vec<String>,
    #[serde(default)]
    pub wrong_chunk_ids: Vec<String>,
    #[serde(default)]
    pub bad_answer: Option<String>,
    #[serde(default)]
    pub top_score: Option<f64>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
}

/// Mined contrastive embedding triplet (`anchor`, `positive`, `hard_negative`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HardNegativeTriplet {
    pub feedback_id: String,
    pub namespace: String,
    pub anchor: String,
    pub positive: String,
    pub hard_negative: String,
    pub positive_chunk_id: Option<String>,
    pub hard_negative_chunk_id: Option<String>,
    pub source_kind: FeedbackKind,
}

/// Mined DPO preference pair (`prompt`, `chosen`, `rejected`) derived from retrieval corrections.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CorrectionDpoPair {
    pub feedback_id: String,
    pub namespace: String,
    pub prompt: String,
    pub chosen: String,
    pub rejected: String,
    pub source_kind: FeedbackKind,
}

/// Mined grounded retrieval SFT training example.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetrievalSftSample {
    pub feedback_id: String,
    pub namespace: String,
    pub instruction: String,
    pub context: String,
    pub response: String,
    pub source_kind: FeedbackKind,
}

/// Aggregated output of hard-negative and preference mining over feedback events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MinedFlywheelData {
    pub feedback_scanned: usize,
    pub triplets: Vec<HardNegativeTriplet>,
    pub dpo_pairs: Vec<CorrectionDpoPair>,
    pub sft_samples: Vec<RetrievalSftSample>,
    pub written_files: Vec<String>,
}

/// Configuration for running an end-to-end flywheel mining and A/B regression gate cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlywheelRunConfig {
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default = "default_flywheel_eval_cases")]
    pub max_eval_cases: usize,
    #[serde(default = "default_min_gain_threshold")]
    pub min_gain_threshold: f64,
    #[serde(default = "default_true_flywheel")]
    pub write_datasets: bool,
    #[serde(default)]
    pub dry_run: bool,
}

fn default_flywheel_eval_cases() -> usize {
    16
}

fn default_min_gain_threshold() -> f64 {
    -0.02
}

fn default_true_flywheel() -> bool {
    true
}

impl Default for FlywheelRunConfig {
    fn default() -> Self {
        Self {
            namespace: None,
            max_eval_cases: default_flywheel_eval_cases(),
            min_gain_threshold: default_min_gain_threshold(),
            write_datasets: default_true_flywheel(),
            dry_run: false,
        }
    }
}

/// Persisted summary of a single flywheel evaluation and dataset-mining cycle.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlywheelLedgerEntry {
    pub cycle_id: String,
    pub timestamp: String,
    pub namespace: Option<String>,
    pub feedback_count: usize,
    pub triplets_mined: usize,
    pub dpo_pairs_mined: usize,
    pub sft_samples_mined: usize,
    pub baseline_mode: String,
    pub candidate_mode: String,
    pub baseline_overall_score: f64,
    pub candidate_overall_score: f64,
    pub score_delta: f64,
    pub regression_gate_passed: bool,
    pub recommended_action: String,
    pub dataset_files: Vec<String>,
    pub dry_run: bool,
}

/// Full report returned by [`run_flywheel_cycle`], pairing the ledger entry with mined
/// datasets and baseline/candidate [`RagEvalReport`] snapshots.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FlywheelCycleReport {
    pub entry: FlywheelLedgerEntry,
    pub mined: MinedFlywheelData,
    pub baseline_eval: RagEvalReport,
    pub candidate_eval: RagEvalReport,
}

fn feedback_file(paths: &StorePaths) -> PathBuf {
    paths.evals.join(FEEDBACK_FILE_NAME)
}

fn ledger_file(paths: &StorePaths) -> PathBuf {
    paths.evals.join(LEDGER_FILE_NAME)
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\u{2028}' | '\u{2029}')
}

#[inline]
fn clamp_unit(v: f64) -> f64 {
    if v.is_finite() {
        let clamped = v.clamp(0.0, 1.0);
        if clamped == 0.0 {
            0.0
        } else {
            clamped
        }
    } else {
        0.0
    }
}

#[inline]
fn normalize_zero(v: f64) -> f64 {
    if v == 0.0 || !v.is_finite() {
        0.0
    } else {
        v
    }
}

fn redact_text(raw: &str) -> String {
    redact_secrets(raw).0
}

fn validate_namespace(raw: Option<&str>) -> Result<String> {
    let Some(s) = raw else {
        return Ok(DEFAULT_NAMESPACE.to_string());
    };
    if s.chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("feedback namespace must not contain NUL or control characters");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_NAMESPACE.to_string());
    }
    if trimmed.chars().count() > MAX_NAMESPACE_CHARS {
        bail!("feedback namespace exceeds maximum length of {MAX_NAMESPACE_CHARS} characters");
    }
    if trimmed == "." || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        bail!("feedback namespace must not contain path separators or traversal segments");
    }
    Ok(trimmed.to_ascii_lowercase())
}

fn validate_optional_namespace_filter(raw: Option<&str>) -> Result<Option<String>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    if s.chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("namespace filter must not contain NUL or control characters");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(validate_namespace(Some(trimmed))?))
}

fn validate_and_redact_query(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        bail!("feedback query must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("feedback query must not be empty");
    }
    Ok(redact_text(trimmed))
}

fn clean_optional_redacted_text(raw: Option<String>, field_name: &str) -> Result<Option<String>> {
    let Some(text) = raw else {
        return Ok(None);
    };
    if text.contains('\0') {
        bail!("feedback {field_name} must not contain NUL bytes");
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(redact_text(trimmed)))
}

fn clean_optional_agent_id(raw: Option<String>) -> Result<Option<String>> {
    let Some(text) = raw else {
        return Ok(None);
    };
    if text
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("feedback agent_id must not contain NUL or control characters");
    }
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    Ok(Some(redact_text(trimmed)))
}

fn clean_chunk_ids(ids: Vec<String>, field_name: &str) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(ids.len());
    let mut seen = HashSet::with_capacity(ids.len());
    for raw in ids {
        if raw
            .chars()
            .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
        {
            bail!("feedback {field_name} must not contain NUL or control characters");
        }
        let trimmed = raw.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            out.push(trimmed.to_string());
        }
    }
    Ok(out)
}

fn generate_prefixed_id(prefix: &str) -> String {
    let hex = Uuid::new_v4().simple().to_string();
    let short = &hex[..ID_HEX_CHARS];
    format!("{prefix}-{short}")
}

fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn parse_jsonl_line<T: DeserializeOwned>(raw_line: &[u8]) -> Option<T> {
    let line = std::str::from_utf8(raw_line).ok()?;
    let trimmed = line.trim().trim_start_matches('\u{FEFF}').trim();
    if trimmed.is_empty() {
        return None;
    }
    serde_json::from_str::<T>(trimmed).ok()
}

fn load_jsonl_lossy<T: DeserializeOwned>(path: &Path) -> Vec<T> {
    let Ok(raw) = fs::read(path) else {
        return Vec::new();
    };
    raw.split(|&b| b == b'\n')
        .filter_map(parse_jsonl_line::<T>)
        .collect()
}

fn write_jsonl_atomic<T: Serialize>(path: &Path, items: &[T]) -> Result<()> {
    let mut payload = String::new();
    for item in items {
        let encoded = serde_json::to_string(item)
            .with_context(|| format!("failed to serialize JSONL record for {}", path.display()))?;
        payload.push_str(&encoded);
        payload.push('\n');
    }
    atomic_write(path, payload.as_bytes())
        .with_context(|| format!("failed to write JSONL store {}", path.display()))
}

fn append_jsonl_capped<T: Serialize + DeserializeOwned>(
    path: &Path,
    entry: &T,
    cap: usize,
) -> Result<()> {
    let existing: Vec<T> = load_jsonl_lossy(path);
    let mut encoded_lines: Vec<String> = existing
        .into_iter()
        .filter_map(|item| serde_json::to_string(&item).ok())
        .collect();

    let new_line = serde_json::to_string(entry)
        .with_context(|| format!("failed to serialize new entry for {}", path.display()))?;
    encoded_lines.push(new_line);

    if encoded_lines.len() > cap {
        let excess = encoded_lines.len() - cap;
        encoded_lines.drain(..excess);
    }

    let mut payload = encoded_lines.join("\n");
    if !payload.is_empty() {
        payload.push('\n');
    }
    atomic_write(path, payload.as_bytes())
        .with_context(|| format!("failed to persist JSONL store {}", path.display()))
}

fn newest_first_cmp(ts_a: &str, idx_a: usize, ts_b: &str, idx_b: usize) -> Ordering {
    parse_timestamp(ts_b)
        .cmp(&parse_timestamp(ts_a))
        .then_with(|| idx_b.cmp(&idx_a))
}

fn texts_equivalent(a: &str, b: &str) -> bool {
    a.trim().eq_ignore_ascii_case(b.trim())
}

/// Logs a retrieval feedback event into `paths.evals/retrieval_feedback.jsonl` with secret
/// redaction and bounded FIFO retention ([`MAX_FEEDBACK_EVENTS`] = 2000).
pub fn log_retrieval_feedback(
    paths: &StorePaths,
    req: LogFeedbackRequest,
) -> Result<RetrievalFeedbackEvent> {
    log_retrieval_feedback_scoped(paths, req, None)
}

/// Logs a retrieval feedback event with fail-closed namespace scope enforcement, secret
/// redaction, atomic JSONL persistence, and bounded retention (`MAX_FEEDBACK_EVENTS = 2000`).
pub fn log_retrieval_feedback_scoped(
    paths: &StorePaths,
    req: LogFeedbackRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<RetrievalFeedbackEvent> {
    let query = validate_and_redact_query(&req.query)?;
    let namespace = validate_namespace(req.namespace.as_deref())?;

    // Fail-closed scope check: rejects empty `allowed_scopes` and namespaces outside allowlist.
    let _ = narrow_scopes(Some(&namespace), allowed_scopes)?;

    let expected_answer = clean_optional_redacted_text(req.expected_answer, "expected_answer")?;
    let bad_answer = clean_optional_redacted_text(req.bad_answer, "bad_answer")?;
    let note = clean_optional_redacted_text(req.note, "note")?;
    let agent_id = clean_optional_agent_id(req.agent_id)?;
    let correct_chunk_ids = clean_chunk_ids(req.correct_chunk_ids, "correct_chunk_ids")?;
    let wrong_chunk_ids = clean_chunk_ids(req.wrong_chunk_ids, "wrong_chunk_ids")?;
    let top_score = req.top_score.filter(|s| s.is_finite());

    let event = RetrievalFeedbackEvent {
        id: generate_prefixed_id("fb"),
        timestamp: Utc::now().to_rfc3339(),
        kind: req.kind,
        query,
        namespace,
        expected_answer,
        correct_chunk_ids,
        wrong_chunk_ids,
        bad_answer,
        top_score,
        agent_id,
        note,
    };

    append_jsonl_capped(&feedback_file(paths), &event, MAX_FEEDBACK_EVENTS)?;
    Ok(event)
}

/// Logs flagged claim-level verification failures back into the retrieval feedback flywheel
/// with fail-closed namespace scoping and secret redaction.
///
/// Logs at most 5 actionable flagged claims per call (`MisattributedCitation`, `ContradictsRule`,
/// `Unsupported`), skipping `Supported` and `PartiallySupported` claims.
pub fn log_verification_failures_as_feedback(
    paths: &StorePaths,
    query: &str,
    answer: &str,
    report: &crate::rag::verifier::VerificationReport,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<usize> {
    let _ = validate_and_redact_query(query)?;
    let normalized_ns = validate_namespace(namespace)?;
    let _ = narrow_scopes(Some(&normalized_ns), allowed_scopes)?;

    let note = format!(
        "verdict:{} groundedness:{:.3}",
        report.verdict,
        clamp_unit(report.groundedness_score)
    );
    let mut logged_count = 0;

    for flagged in &report.flagged_claims {
        if logged_count >= MAX_VERIFICATION_FEEDBACK_CLAIMS {
            break;
        }
        let kind = match flagged.status {
            ClaimStatus::MisattributedCitation => FeedbackKind::WrongCitation,
            ClaimStatus::ContradictsRule => FeedbackKind::UserCorrection,
            ClaimStatus::Unsupported => FeedbackKind::LowConfidenceMiss,
            ClaimStatus::Supported | ClaimStatus::PartiallySupported => continue,
        };

        let bad_answer = if flagged.claim.trim().is_empty() {
            (!answer.trim().is_empty()).then(|| answer.to_string())
        } else {
            Some(flagged.claim.clone())
        };
        let expected_answer = flagged
            .suggested_fix
            .clone()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                flagged
                    .contradiction_detail
                    .clone()
                    .filter(|s| !s.trim().is_empty())
            });

        log_retrieval_feedback_scoped(
            paths,
            LogFeedbackRequest {
                kind,
                query: query.to_string(),
                namespace: Some(normalized_ns.clone()),
                expected_answer,
                correct_chunk_ids: Vec::new(),
                wrong_chunk_ids: Vec::new(),
                bad_answer,
                top_score: None,
                agent_id: Some(VERIFIER_AGENT_ID.to_string()),
                note: Some(note.clone()),
            },
            allowed_scopes,
        )?;
        logged_count += 1;
    }

    Ok(logged_count)
}

/// Lists logged retrieval feedback events newest-first, optionally filtered by `namespace`
/// and `kind`.
pub fn list_retrieval_feedback(
    paths: &StorePaths,
    namespace: Option<&str>,
    kind: Option<FeedbackKind>,
    limit: usize,
) -> Result<Vec<RetrievalFeedbackEvent>> {
    list_retrieval_feedback_scoped(paths, namespace, kind, limit, None)
}

/// Lists logged retrieval feedback events newest-first with fail-closed scope enforcement.
///
/// Rejects empty `allowed_scopes` or out-of-scope `namespace` requests and safely skips
/// corrupt JSONL lines.
pub fn list_retrieval_feedback_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    kind: Option<FeedbackKind>,
    limit: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<RetrievalFeedbackEvent>> {
    let normalized_ns = validate_optional_namespace_filter(namespace)?;
    let effective_scopes = narrow_scopes(normalized_ns.as_deref(), allowed_scopes)?;
    if limit == 0 {
        return Ok(Vec::new());
    }

    let events: Vec<RetrievalFeedbackEvent> = load_jsonl_lossy(&feedback_file(paths));
    if events.is_empty() {
        return Ok(Vec::new());
    }

    let mut indexed: Vec<(usize, RetrievalFeedbackEvent)> = events
        .into_iter()
        .enumerate()
        .filter(|(_, ev)| {
            if kind.is_some_and(|wanted| ev.kind != wanted) {
                return false;
            }
            effective_scopes.as_deref().is_none_or(|scopes| {
                scopes
                    .iter()
                    .any(|allowed| ev.namespace.eq_ignore_ascii_case(allowed))
            })
        })
        .collect();

    indexed.sort_by(|(idx_a, a), (idx_b, b)| {
        newest_first_cmp(&a.timestamp, *idx_a, &b.timestamp, *idx_b)
    });

    Ok(indexed.into_iter().take(limit).map(|(_, ev)| ev).collect())
}

/// Mines hard-negative triplets, correction DPO pairs, and grounded retrieval SFT samples
/// from logged feedback events, optionally exporting JSONL datasets under `paths.exports`.
pub fn mine_hard_negatives_from_feedback(
    paths: &StorePaths,
    namespace: Option<&str>,
    write_datasets: bool,
) -> Result<MinedFlywheelData> {
    mine_hard_negatives_scoped(paths, namespace, write_datasets, None)
}

/// Mines hard-negative triplets, correction DPO pairs, and grounded retrieval SFT samples
/// with strict fail-closed namespace scope enforcement and secret redaction on every
/// exported string.
pub fn mine_hard_negatives_scoped(
    paths: &StorePaths,
    namespace: Option<&str>,
    write_datasets: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<MinedFlywheelData> {
    let normalized_ns = validate_optional_namespace_filter(namespace)?;
    let effective_scopes = narrow_scopes(normalized_ns.as_deref(), allowed_scopes)?;

    let all_events: Vec<RetrievalFeedbackEvent> = load_jsonl_lossy(&feedback_file(paths));
    let scoped_events: Vec<RetrievalFeedbackEvent> = all_events
        .into_iter()
        .filter(|ev| {
            effective_scopes.as_deref().is_none_or(|scopes| {
                scopes
                    .iter()
                    .any(|allowed| ev.namespace.eq_ignore_ascii_case(allowed))
            })
        })
        .collect();

    let all_chunks = load_chunks(paths).context("failed to load brain chunks for flywheel mining")?;
    let permitted_chunks: HashMap<&str, &BrainChunk> = all_chunks
        .iter()
        .filter(|chunk| {
            let allowed_ok =
                allowed_scopes.is_none_or(|scopes| chunk_allowed_in_scopes(chunk, scopes));
            let effective_ok = effective_scopes
                .as_deref()
                .is_none_or(|scopes| chunk_allowed_in_scopes(chunk, scopes));
            allowed_ok && effective_ok
        })
        .map(|chunk| (chunk.id.as_str(), chunk))
        .collect();

    let mut triplets = Vec::new();
    let mut dpo_pairs = Vec::new();
    let mut sft_samples = Vec::new();

    for ev in &scoped_events {
        let anchor = redact_text(ev.query.trim());
        if anchor.is_empty() {
            continue;
        }

        let correct_id_set: HashSet<&str> =
            ev.correct_chunk_ids.iter().map(String::as_str).collect();

        // 1. Positive text from permitted `correct_chunk_ids`, falling back to `expected_answer`.
        let mut positive_chunk_parts: Vec<String> = Vec::new();
        let mut positive_chunk_id: Option<String> = None;
        for cid in &ev.correct_chunk_ids {
            if let Some(chunk) = permitted_chunks
                .get(cid.as_str())
                .filter(|c| c.namespace.eq_ignore_ascii_case(&ev.namespace))
            {
                let cleaned = redact_text(chunk.text.trim());
                if !cleaned.is_empty() {
                    if positive_chunk_id.is_none() {
                        positive_chunk_id = Some(chunk.id.clone());
                    }
                    positive_chunk_parts.push(cleaned);
                }
            }
        }
        let positive_chunk_text = if positive_chunk_parts.is_empty() {
            None
        } else {
            Some(positive_chunk_parts.join("\n\n"))
        };
        let expected_answer_clean = ev
            .expected_answer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(redact_text);
        let positive_text = positive_chunk_text
            .clone()
            .or_else(|| expected_answer_clean.clone());

        // 2. Hard-negative text from permitted `wrong_chunk_ids`, else scoped Hybrid RAG distractor,
        //    else `bad_answer`.
        let mut wrong_chunk_parts: Vec<String> = Vec::new();
        let mut hard_negative_chunk_id: Option<String> = None;
        for cid in &ev.wrong_chunk_ids {
            if let Some(chunk) = permitted_chunks
                .get(cid.as_str())
                .filter(|c| c.namespace.eq_ignore_ascii_case(&ev.namespace))
            {
                let cleaned = redact_text(chunk.text.trim());
                if !cleaned.is_empty()
                    && positive_text
                        .as_deref()
                        .is_none_or(|pos| !texts_equivalent(pos, &cleaned))
                {
                    if hard_negative_chunk_id.is_none() {
                        hard_negative_chunk_id = Some(chunk.id.clone());
                    }
                    wrong_chunk_parts.push(cleaned);
                }
            }
        }
        let mut hard_negative_text = if wrong_chunk_parts.is_empty() {
            None
        } else {
            Some(wrong_chunk_parts.join("\n\n"))
        };

        let mut cached_rag_hits: Option<Vec<crate::brain::types::RagHit>> = None;
        let run_scoped_rag = |cache: &mut Option<Vec<crate::brain::types::RagHit>>| {
            if cache.is_none() && !permitted_chunks.is_empty() {
                let req = RagQueryRequest {
                    query: ev.query.clone(),
                    mode: RetrievalMode::Hybrid,
                    top_k: MINING_RAG_TOP_K,
                    namespace: Some(ev.namespace.clone()),
                    ..RagQueryRequest::default()
                };
                let hits = query_rag_scoped(paths, &req, allowed_scopes)
                    .map_or_else(|_| Vec::new(), |resp| resp.hits);
                *cache = Some(hits);
            }
        };

        if hard_negative_text.is_none() {
            run_scoped_rag(&mut cached_rag_hits);
            if let Some(hits) = cached_rag_hits.as_deref() {
                for hit in hits {
                    if correct_id_set.contains(hit.chunk.id.as_str()) {
                        continue;
                    }
                    let candidate = redact_text(hit.chunk.text.trim());
                    if candidate.is_empty() {
                        continue;
                    }
                    if positive_text
                        .as_deref()
                        .is_some_and(|pos| texts_equivalent(pos, &candidate))
                    {
                        continue;
                    }
                    hard_negative_chunk_id = Some(hit.chunk.id.clone());
                    hard_negative_text = Some(candidate);
                    break;
                }
            }
        }

        let bad_answer_clean = ev
            .bad_answer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(redact_text);

        if hard_negative_text.is_none() {
            hard_negative_text = bad_answer_clean
                .as_ref()
                .filter(|bad| {
                    positive_text
                        .as_deref()
                        .is_none_or(|pos| !texts_equivalent(pos, bad))
                })
                .cloned();
        }

        // 3. Emit HardNegativeTriplet when positive & hard_negative are non-empty and distinct.
        if let (Some(pos), Some(neg)) = (positive_text.as_ref(), hard_negative_text.as_ref()) {
            if !pos.is_empty() && !neg.is_empty() && !texts_equivalent(pos, neg) {
                triplets.push(HardNegativeTriplet {
                    feedback_id: ev.id.clone(),
                    namespace: ev.namespace.clone(),
                    anchor: anchor.clone(),
                    positive: pos.clone(),
                    hard_negative: neg.clone(),
                    positive_chunk_id: positive_chunk_id.clone(),
                    hard_negative_chunk_id: hard_negative_chunk_id.clone(),
                    source_kind: ev.kind,
                });
            }
        }

        // 4. Emit CorrectionDpoPair when chosen & rejected are non-empty and distinct.
        let chosen = expected_answer_clean
            .clone()
            .or_else(|| positive_text.clone());
        let rejected = bad_answer_clean
            .clone()
            .or_else(|| hard_negative_text.clone());
        let emit_dpo = ev.kind != FeedbackKind::PositiveSignal || bad_answer_clean.is_some();
        if emit_dpo {
            if let (Some(ch), Some(rej)) = (chosen.as_ref(), rejected.as_ref()) {
                if !ch.is_empty() && !rej.is_empty() && !texts_equivalent(ch, rej) {
                    dpo_pairs.push(CorrectionDpoPair {
                        feedback_id: ev.id.clone(),
                        namespace: ev.namespace.clone(),
                        prompt: anchor.clone(),
                        chosen: ch.clone(),
                        rejected: rej.clone(),
                        source_kind: ev.kind,
                    });
                }
            }
        }

        // 5. Emit RetrievalSftSample when positive / expected_answer is non-empty.
        let response = expected_answer_clean.or(positive_text);
        if let Some(resp_text) = response.filter(|s| !s.is_empty()) {
            let context = if let Some(pos_ctx) = positive_chunk_text {
                pos_ctx
            } else {
                run_scoped_rag(&mut cached_rag_hits);
                cached_rag_hits
                    .as_deref()
                    .and_then(|hits| hits.first())
                    .map_or_else(String::new, |hit| redact_text(hit.chunk.text.trim()))
            };
            sft_samples.push(RetrievalSftSample {
                feedback_id: ev.id.clone(),
                namespace: ev.namespace.clone(),
                instruction: anchor,
                context,
                response: resp_text,
                source_kind: ev.kind,
            });
        }
    }

    let mut written_files = Vec::new();
    if write_datasets {
        let triplets_path = paths.exports.join(HARD_NEGATIVES_EXPORT_FILE);
        let dpo_path = paths.exports.join(CORRECTION_DPO_EXPORT_FILE);
        let sft_path = paths.exports.join(RETRIEVAL_SFT_EXPORT_FILE);

        write_jsonl_atomic(&triplets_path, &triplets)?;
        write_jsonl_atomic(&dpo_path, &dpo_pairs)?;
        write_jsonl_atomic(&sft_path, &sft_samples)?;

        written_files.push(triplets_path.display().to_string());
        written_files.push(dpo_path.display().to_string());
        written_files.push(sft_path.display().to_string());
    }

    Ok(MinedFlywheelData {
        feedback_scanned: scoped_events.len(),
        triplets,
        dpo_pairs,
        sft_samples,
        written_files,
    })
}

fn build_flywheel_eval_cases(
    paths: &StorePaths,
    namespace: Option<&str>,
    max_cases: usize,
) -> Result<Vec<RagEvalCase>> {
    let capped = max_cases.clamp(1, MAX_FLYWHEEL_EVAL_CASES);
    let chunks = load_chunks(paths).context("failed to load chunks for flywheel evaluation")?;
    let chunk_by_id: HashMap<&str, &BrainChunk> = chunks
        .iter()
        .filter(|chunk| namespace.is_none_or(|ns| chunk.namespace.eq_ignore_ascii_case(ns)))
        .map(|chunk| (chunk.id.as_str(), chunk))
        .collect();
    let ns_doc_ids: HashSet<&str> = chunk_by_id
        .values()
        .map(|chunk| chunk.doc_id.as_str())
        .collect();

    let feedback_events = list_retrieval_feedback(paths, namespace, None, MAX_FEEDBACK_EVENTS)?;
    let mut cases: Vec<RagEvalCase> = Vec::with_capacity(capped);
    let mut seen_queries: HashSet<String> = HashSet::new();

    for ev in &feedback_events {
        if cases.len() >= capped {
            break;
        }
        let q = ev.query.trim();
        if q.is_empty() {
            continue;
        }
        let q_key = q.to_ascii_lowercase();
        if !seen_queries.insert(q_key) {
            continue;
        }

        let mut expected_doc_ids = Vec::new();
        let mut seen_docs = HashSet::new();
        let mut chunk_snippets = Vec::new();
        for cid in &ev.correct_chunk_ids {
            if let Some(chunk) = chunk_by_id.get(cid.as_str()) {
                if seen_docs.insert(chunk.doc_id.clone()) {
                    expected_doc_ids.push(chunk.doc_id.clone());
                }
                if !chunk.text.trim().is_empty() {
                    chunk_snippets.push(chunk.text.trim());
                }
            }
        }

        let mut expected_keywords = Vec::new();
        if expected_doc_ids.is_empty() {
            let source_text = ev.expected_answer.as_deref().unwrap_or(q);
            let mut seen_kw = HashSet::new();
            for tok in tokenize(source_text) {
                if tok.chars().count() >= 2 && seen_kw.insert(tok.clone()) {
                    expected_keywords.push(tok);
                    if expected_keywords.len() >= 5 {
                        break;
                    }
                }
            }
        }

        let reference_answer = ev
            .expected_answer
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| truncate_chars(s, REFERENCE_SNIPPET_CHARS))
            .or_else(|| {
                if chunk_snippets.is_empty() {
                    None
                } else {
                    Some(truncate_chars(
                        &chunk_snippets.join(" "),
                        REFERENCE_SNIPPET_CHARS,
                    ))
                }
            });

        cases.push(RagEvalCase {
            query: q.to_string(),
            expected_doc_ids,
            expected_keywords,
            reference_answer,
            candidate_answer: None,
        });
    }

    if cases.len() < capped {
        let fetch_limit = capped.saturating_mul(2).min(MAX_FLYWHEEL_EVAL_CASES);
        let self_cases = generate_self_eval_cases(paths, fetch_limit)?;
        for case in self_cases {
            if cases.len() >= capped {
                break;
            }
            if namespace.is_some()
                && !case
                    .expected_doc_ids
                    .iter()
                    .any(|doc_id| ns_doc_ids.contains(doc_id.as_str()))
            {
                continue;
            }
            let q_key = case.query.trim().to_ascii_lowercase();
            if q_key.is_empty() || !seen_queries.insert(q_key) {
                continue;
            }
            cases.push(case);
        }
    }

    Ok(cases)
}

fn compute_overall_score(report: &RagEvalReport) -> f64 {
    let metrics = [
        clamp_unit(report.mean_recall_at_k),
        clamp_unit(report.mean_mrr),
        clamp_unit(report.mean_ndcg_at_k),
        clamp_unit(report.mean_faithfulness),
        clamp_unit(report.mean_answer_relevance),
        clamp_unit(report.mean_citation_accuracy),
    ];
    let sum: f64 = metrics.iter().sum();
    clamp_unit(sum / metrics.len() as f64)
}

/// Executes a full closed-loop flywheel cycle:
/// 1. Mines hard-negative triplets, DPO pairs, and SFT samples from feedback.
/// 2. Builds deduplicated evaluation cases from feedback + corpus self-eval cases.
/// 3. Runs A/B evaluation comparing baseline `Hybrid` RAG vs `agentic_reranked` RAG.
/// 4. Applies the regression gate (`score_delta >= min_gain_threshold`) and emits a
///    recommended action (`promote_and_finetune`, `collect_more_feedback`, or `hold_regression`).
/// 5. Persists the cycle summary to `paths.evals/flywheel_ledger.jsonl` unless `cfg.dry_run`.
pub fn run_flywheel_cycle(
    paths: &StorePaths,
    cfg: FlywheelRunConfig,
) -> Result<FlywheelCycleReport> {
    let normalized_ns = validate_optional_namespace_filter(cfg.namespace.as_deref())?;
    let scope_vec = normalized_ns.as_ref().map(|ns| vec![ns.clone()]);
    let scope_slice = scope_vec.as_deref();

    let mined = mine_hard_negatives_from_feedback(
        paths,
        normalized_ns.as_deref(),
        cfg.write_datasets && !cfg.dry_run,
    )?;

    let eval_cases = build_flywheel_eval_cases(
        paths,
        normalized_ns.as_deref(),
        cfg.max_eval_cases.clamp(1, MAX_FLYWHEEL_EVAL_CASES),
    )?;

    let baseline_eval = evaluate_rag_cases_scoped(
        paths,
        &eval_cases,
        RetrievalMode::Hybrid,
        FLYWHEEL_EVAL_TOP_K,
        scope_slice,
    )?;
    let candidate_eval =
        evaluate_agentic_reranked_mode(paths, &eval_cases, FLYWHEEL_EVAL_TOP_K, scope_slice)?;

    let baseline_overall_score = compute_overall_score(&baseline_eval);
    let candidate_overall_score = compute_overall_score(&candidate_eval);
    let score_delta = normalize_zero(candidate_overall_score - baseline_overall_score);

    let threshold = if cfg.min_gain_threshold.is_finite() {
        cfg.min_gain_threshold
    } else {
        default_min_gain_threshold()
    };
    let regression_gate_passed = eval_cases.is_empty() || score_delta >= threshold;

    let mined_total = mined.triplets.len() + mined.dpo_pairs.len() + mined.sft_samples.len();
    let recommended_action = if !regression_gate_passed {
        "hold_regression".to_string()
    } else if mined_total > 0 {
        "promote_and_finetune".to_string()
    } else {
        "collect_more_feedback".to_string()
    };

    let entry = FlywheelLedgerEntry {
        cycle_id: generate_prefixed_id("fw"),
        timestamp: Utc::now().to_rfc3339(),
        namespace: normalized_ns,
        feedback_count: mined.feedback_scanned,
        triplets_mined: mined.triplets.len(),
        dpo_pairs_mined: mined.dpo_pairs.len(),
        sft_samples_mined: mined.sft_samples.len(),
        baseline_mode: RetrievalMode::Hybrid.as_str().to_string(),
        candidate_mode: "agentic_reranked".to_string(),
        baseline_overall_score,
        candidate_overall_score,
        score_delta,
        regression_gate_passed,
        recommended_action,
        dataset_files: mined.written_files.clone(),
        dry_run: cfg.dry_run,
    };

    if !cfg.dry_run {
        append_jsonl_capped(&ledger_file(paths), &entry, MAX_LEDGER_ENTRIES)?;
    }

    Ok(FlywheelCycleReport {
        entry,
        mined,
        baseline_eval,
        candidate_eval,
    })
}

/// Lists flywheel cycle ledger entries newest-first.
pub fn list_flywheel_ledger(
    paths: &StorePaths,
    limit: usize,
) -> Result<Vec<FlywheelLedgerEntry>> {
    list_flywheel_ledger_scoped(paths, limit, None)
}

/// Lists flywheel cycle ledger entries newest-first with strict fail-closed guest scoping.
///
/// When `allowed_scopes` is `Some(scopes)`, rejects empty `scopes` and keeps ONLY entries
/// whose `entry.namespace` is `Some(ns)` matching `scopes` case-insensitively — global
/// `namespace: None` entries are never exposed to scoped guests.
pub fn list_flywheel_ledger_scoped(
    paths: &StorePaths,
    limit: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<FlywheelLedgerEntry>> {
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    if limit == 0 {
        return Ok(Vec::new());
    }

    let entries: Vec<FlywheelLedgerEntry> = load_jsonl_lossy(&ledger_file(paths));
    if entries.is_empty() {
        return Ok(Vec::new());
    }

    let mut indexed: Vec<(usize, FlywheelLedgerEntry)> = entries
        .into_iter()
        .enumerate()
        .filter(|(_, entry)| {
            effective_scopes.as_deref().is_none_or(|scopes| {
                entry.namespace.as_deref().is_some_and(|ns| {
                    scopes
                        .iter()
                        .any(|allowed| ns.eq_ignore_ascii_case(allowed))
                })
            })
        })
        .collect();

    indexed.sort_by(|(idx_a, a), (idx_b, b)| {
        newest_first_cmp(&a.timestamp, *idx_a, &b.timestamp, *idx_b)
    });

    Ok(indexed
        .into_iter()
        .take(limit)
        .map(|(_, entry)| entry)
        .collect())
}

/// Returns `(feedback_count, ledger_count)` from persisted JSONL stores, returning `(0, 0)`
/// when files are missing or corrupt.
pub fn flywheel_counts(paths: &StorePaths) -> (usize, usize) {
    let feedback_count = load_jsonl_lossy::<RetrievalFeedbackEvent>(&feedback_file(paths)).len();
    let ledger_count = load_jsonl_lossy::<FlywheelLedgerEntry>(&ledger_file(paths)).len();
    (feedback_count, ledger_count)
}

/// Bridges persisted flywheel retrieval feedback into the Hebbian Synaptic Plasticity engine,
/// applying bounded LTP/LTD updates (or homeostatic decay when `decay_only` is true) and
/// persisting `<store>/graph/synaptic_weights.json`.
pub fn sync_flywheel_feedback_to_plasticity(
    paths: &StorePaths,
    namespace: Option<&str>,
    decay_only: bool,
) -> Result<crate::graphrag::hippo::PlasticityUpdateSummary> {
    let namespace = validate_optional_namespace_filter(namespace)?;
    let req = crate::graphrag::hippo::PlasticityTrainRequest {
        namespace,
        decay_only,
        signals: Vec::new(),
        config: None,
    };
    crate::graphrag::hippo::train_plasticity_from_store(paths, &req)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::chunks_file;
    use crate::brain::types::BrainDocKind;
    use tempfile::tempdir;

    fn test_paths(dir: &tempfile::TempDir) -> StorePaths {
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        paths
    }

    fn make_chunk(id: &str, doc_id: &str, namespace: &str, title: &str, text: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "notes".to_string(),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: text.split_whitespace().count(),
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    fn write_test_chunks(paths: &StorePaths, chunks: &[BrainChunk]) {
        write_jsonl_atomic(&chunks_file(paths), chunks).unwrap();
    }

    #[test]
    fn test_feedback_kind_roundtrip_and_parse_kind() {
        let pairs = [
            (FeedbackKind::LowConfidenceMiss, "low_confidence_miss"),
            (FeedbackKind::UserCorrection, "user_correction"),
            (FeedbackKind::WrongCitation, "wrong_citation"),
            (FeedbackKind::PositiveSignal, "positive_signal"),
        ];

        for (kind, expected) in pairs {
            assert_eq!(kind.as_str(), expected);
            let serialized = serde_json::to_string(&kind).unwrap();
            assert_eq!(serialized, format!("\"{expected}\""));
            let parsed: FeedbackKind = serde_json::from_str(&serialized).unwrap();
            assert_eq!(parsed, kind);
            assert_eq!(FeedbackKind::parse_kind(expected).unwrap(), kind);
        }

        assert_eq!(
            FeedbackKind::parse_kind("LOW-CONFIDENCE-MISS").unwrap(),
            FeedbackKind::LowConfidenceMiss
        );
        assert_eq!(
            FeedbackKind::parse_kind("  User-Correction ").unwrap(),
            FeedbackKind::UserCorrection
        );
        assert_eq!(
            FeedbackKind::parse_kind("Wrong_Citation").unwrap(),
            FeedbackKind::WrongCitation
        );
        assert_eq!(
            FeedbackKind::parse_kind("positive-signal").unwrap(),
            FeedbackKind::PositiveSignal
        );
        assert!(FeedbackKind::parse_kind("unknown_signal").is_err());
    }

    #[test]
    fn test_log_feedback_validation_and_secret_redaction() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        // Empty / whitespace / NUL queries must fail closed.
        for bad_query in ["", "   \t\n ", "hello\0world"] {
            let err = log_retrieval_feedback(
                &paths,
                LogFeedbackRequest {
                    kind: FeedbackKind::LowConfidenceMiss,
                    query: bad_query.to_string(),
                    namespace: None,
                    expected_answer: None,
                    correct_chunk_ids: Vec::new(),
                    wrong_chunk_ids: Vec::new(),
                    bad_answer: None,
                    top_score: None,
                    agent_id: None,
                    note: None,
                },
            );
            assert!(err.is_err(), "expected invalid query {bad_query:?} to fail");
        }

        // Traversal / path-separator / NUL namespaces must fail closed.
        for bad_ns in ["../secret", "a/b", "a\\b", "ns\0bad"] {
            let err = log_retrieval_feedback(
                &paths,
                LogFeedbackRequest {
                    kind: FeedbackKind::UserCorrection,
                    query: "valid query".to_string(),
                    namespace: Some(bad_ns.to_string()),
                    expected_answer: None,
                    correct_chunk_ids: Vec::new(),
                    wrong_chunk_ids: Vec::new(),
                    bad_answer: None,
                    top_score: None,
                    agent_id: None,
                    note: None,
                },
            );
            assert!(err.is_err(), "expected invalid namespace {bad_ns:?} to fail");
        }

        let leaked_openai = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let leaked_gh = concat!("ghp", "_abcdefghijklmnopqrstuvwxyz1234567890");
        let leaked_db = concat!("postgres", "://admin:supersecretpw@db.internal:5432/app");

        let ev = log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::UserCorrection,
                query: format!("How to rotate {leaked_openai} safely?"),
                namespace: Some("  WorkSpace ".to_string()),
                expected_answer: Some(format!("Revoke {leaked_gh} immediately.")),
                correct_chunk_ids: vec!["c-1".to_string(), "c-1".to_string()],
                wrong_chunk_ids: vec!["c-bad".to_string()],
                bad_answer: Some(format!("Keep using {leaked_db}")),
                top_score: Some(0.42),
                agent_id: Some("claude-code".to_string()),
                note: Some(format!("Observed leak {leaked_openai}")),
            },
        )
        .unwrap();

        assert_eq!(ev.namespace, "workspace");
        assert_eq!(ev.correct_chunk_ids, vec!["c-1".to_string()]);
        assert!(!ev.query.contains(leaked_openai));
        assert!(ev.query.contains("[REDACTED]"));
        assert!(!ev.expected_answer.as_deref().unwrap().contains(leaked_gh));
        assert!(!ev.bad_answer.as_deref().unwrap().contains("supersecretpw"));
        assert!(!ev.note.as_deref().unwrap().contains(leaked_openai));

        let raw_disk = fs::read_to_string(feedback_file(&paths)).unwrap();
        assert!(!raw_disk.contains(leaked_openai));
        assert!(!raw_disk.contains(leaked_gh));
        assert!(!raw_disk.contains("supersecretpw"));
    }

    #[test]
    fn test_fail_closed_scoping_for_feedback_mining_and_ledger() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let chunks = vec![
            make_chunk(
                "work#c0",
                "doc-work",
                "work",
                "Work Runbook",
                "Rotate staging keys every 30 days using vault CLI.",
            ),
            make_chunk(
                "secret#c0",
                "doc-secret",
                "secret",
                "Private Vault",
                "Top secret personal payroll password policy.",
            ),
        ];
        write_test_chunks(&paths, &chunks);

        let empty_scopes: Vec<String> = Vec::new();
        let work_scopes = vec!["work".to_string()];

        // Empty scopes fail closed on log, list, mine, and ledger.
        assert!(log_retrieval_feedback_scoped(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::PositiveSignal,
                query: "rotate keys".to_string(),
                namespace: Some("work".to_string()),
                expected_answer: None,
                correct_chunk_ids: Vec::new(),
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: None,
                agent_id: None,
                note: None,
            },
            Some(&empty_scopes),
        )
        .is_err());
        assert!(list_retrieval_feedback_scoped(&paths, None, None, 10, Some(&empty_scopes)).is_err());
        assert!(mine_hard_negatives_scoped(&paths, None, false, Some(&empty_scopes)).is_err());
        assert!(list_flywheel_ledger_scoped(&paths, 10, Some(&empty_scopes)).is_err());

        // Cross-scope logging is rejected.
        assert!(log_retrieval_feedback_scoped(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::WrongCitation,
                query: "payroll policy".to_string(),
                namespace: Some("secret".to_string()),
                expected_answer: Some("restricted".to_string()),
                correct_chunk_ids: vec!["secret#c0".to_string()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: None,
                agent_id: None,
                note: None,
            },
            Some(&work_scopes),
        )
        .is_err());

        // Log one feedback in `work` (attempting to reference a `secret#c0` wrong chunk ID)
        // and one feedback in `secret` (as unrestricted admin).
        log_retrieval_feedback_scoped(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::WrongCitation,
                query: "How often should staging keys rotate?".to_string(),
                namespace: Some("WORK".to_string()),
                expected_answer: Some("Rotate staging keys every 30 days.".to_string()),
                correct_chunk_ids: vec!["work#c0".to_string()],
                wrong_chunk_ids: vec!["secret#c0".to_string()],
                bad_answer: Some("Never rotate keys.".to_string()),
                top_score: Some(0.55),
                agent_id: Some("guest-agent".to_string()),
                note: None,
            },
            Some(&work_scopes),
        )
        .unwrap();

        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::UserCorrection,
                query: "What is the payroll policy?".to_string(),
                namespace: Some("secret".to_string()),
                expected_answer: Some("Confidential payroll rule.".to_string()),
                correct_chunk_ids: vec!["secret#c0".to_string()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: Some("Public payroll rule.".to_string()),
                top_score: Some(0.2),
                agent_id: None,
                note: None,
            },
        )
        .unwrap();

        // Scoped list only sees `work` and rejects `secret`.
        let listed = list_retrieval_feedback_scoped(&paths, None, None, 10, Some(&work_scopes))
            .unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].namespace, "work");
        assert!(list_retrieval_feedback_scoped(
            &paths,
            Some("secret"),
            None,
            10,
            Some(&work_scopes)
        )
        .is_err());

        // Scoped mining must NOT resolve `secret#c0` chunk text even though its ID was listed.
        let mined = mine_hard_negatives_scoped(&paths, None, false, Some(&work_scopes)).unwrap();
        assert_eq!(mined.feedback_scanned, 1);
        assert_eq!(mined.triplets.len(), 1);
        assert!(!mined.triplets[0].hard_negative.contains("payroll"));
        assert_eq!(mined.triplets[0].hard_negative, "Never rotate keys.");

        // Ledger scoping must never leak global (`namespace: None`) entries to scoped guests.
        let global_report = run_flywheel_cycle(
            &paths,
            FlywheelRunConfig {
                namespace: None,
                max_eval_cases: 4,
                min_gain_threshold: -1.0,
                write_datasets: false,
                dry_run: false,
            },
        )
        .unwrap();
        assert!(global_report.entry.namespace.is_none());

        let work_report = run_flywheel_cycle(
            &paths,
            FlywheelRunConfig {
                namespace: Some("work".to_string()),
                max_eval_cases: 4,
                min_gain_threshold: -1.0,
                write_datasets: false,
                dry_run: false,
            },
        )
        .unwrap();
        assert_eq!(work_report.entry.namespace.as_deref(), Some("work"));

        let all_ledger = list_flywheel_ledger(&paths, 10).unwrap();
        assert_eq!(all_ledger.len(), 2);

        let scoped_ledger = list_flywheel_ledger_scoped(&paths, 10, Some(&work_scopes)).unwrap();
        assert_eq!(scoped_ledger.len(), 1);
        assert_eq!(scoped_ledger[0].namespace.as_deref(), Some("work"));
    }

    #[test]
    fn test_hard_negative_mining_rag_fallback_and_dataset_export() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let chunks = vec![
            make_chunk(
                "rust#c0",
                "doc-rust",
                "engineering",
                "Rust Borrow Checker",
                "Rust ownership guarantees memory safety without garbage collection.",
            ),
            make_chunk(
                "rust#c1",
                "doc-rust-distractor",
                "engineering",
                "Rust Async Runtime",
                "Rust Tokio runtime schedules async futures across worker threads for memory throughput.",
            ),
        ];
        write_test_chunks(&paths, &chunks);

        // Log feedback WITHOUT wrong_chunk_ids so mining pulls the hard negative from Hybrid RAG.
        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::LowConfidenceMiss,
                query: "How does Rust guarantee memory safety?".to_string(),
                namespace: Some("engineering".to_string()),
                expected_answer: Some(
                    "Rust enforces ownership and borrowing rules at compile time.".to_string(),
                ),
                correct_chunk_ids: vec!["rust#c0".to_string()],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.35),
                agent_id: Some("codex".to_string()),
                note: None,
            },
        )
        .unwrap();

        let mined =
            mine_hard_negatives_from_feedback(&paths, Some("engineering"), true).unwrap();
        assert_eq!(mined.feedback_scanned, 1);
        assert_eq!(mined.triplets.len(), 1);
        assert_eq!(
            mined.triplets[0].positive_chunk_id.as_deref(),
            Some("rust#c0")
        );
        assert_eq!(
            mined.triplets[0].hard_negative_chunk_id.as_deref(),
            Some("rust#c1")
        );
        assert!(mined.triplets[0].hard_negative.contains("Tokio"));
        assert_eq!(mined.dpo_pairs.len(), 1);
        assert_eq!(mined.sft_samples.len(), 1);
        assert!(mined.sft_samples[0].context.contains("ownership"));
        assert_eq!(mined.written_files.len(), 3);

        for file_path in &mined.written_files {
            assert!(
                Path::new(file_path).is_file(),
                "expected exported dataset file to exist: {file_path}"
            );
        }
    }

    #[test]
    fn test_flywheel_cycle_dry_run_vs_commit_and_regression_gate() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let chunks = vec![
            make_chunk(
                "db#c0",
                "doc-sqlite",
                "default",
                "SQLite WAL Mode",
                "SQLite WAL mode allows concurrent readers with a single writer.",
            ),
            make_chunk(
                "db#c1",
                "doc-postgres",
                "default",
                "Postgres Vacuum",
                "Postgres autovacuum reclaims dead tuples and prevents transaction wraparound.",
            ),
        ];
        write_test_chunks(&paths, &chunks);

        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::UserCorrection,
                query: "How does SQLite WAL handle concurrency?".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: Some(
                    "SQLite WAL supports concurrent readers alongside one writer.".to_string(),
                ),
                correct_chunk_ids: vec!["db#c0".to_string()],
                wrong_chunk_ids: vec!["db#c1".to_string()],
                bad_answer: Some("SQLite locks out all readers during writes.".to_string()),
                top_score: Some(0.41),
                agent_id: None,
                note: None,
            },
        )
        .unwrap();

        // 1. dry_run = true must NOT write datasets or append ledger.
        let dry_report = run_flywheel_cycle(
            &paths,
            FlywheelRunConfig {
                namespace: Some("default".to_string()),
                max_eval_cases: 8,
                min_gain_threshold: -1.0,
                write_datasets: true,
                dry_run: true,
            },
        )
        .unwrap();
        assert!(dry_report.entry.dry_run);
        assert!(dry_report.mined.written_files.is_empty());
        assert!(dry_report.entry.dataset_files.is_empty());
        assert_eq!(flywheel_counts(&paths), (1, 0));
        assert!(!paths.exports.join(HARD_NEGATIVES_EXPORT_FILE).exists());

        // 2. dry_run = false with strict impossible threshold -> hold_regression, writes ledger & datasets.
        let held_report = run_flywheel_cycle(
            &paths,
            FlywheelRunConfig {
                namespace: Some("default".to_string()),
                max_eval_cases: 8,
                min_gain_threshold: 1.5,
                write_datasets: true,
                dry_run: false,
            },
        )
        .unwrap();
        assert!(!held_report.entry.dry_run);
        assert!(!held_report.entry.regression_gate_passed);
        assert_eq!(held_report.entry.recommended_action, "hold_regression");
        assert_eq!(held_report.entry.dataset_files.len(), 3);
        assert_eq!(flywheel_counts(&paths), (1, 1));

        // 3. dry_run = false with passing threshold & mined samples -> promote_and_finetune.
        let promoted_report = run_flywheel_cycle(
            &paths,
            FlywheelRunConfig {
                namespace: Some("default".to_string()),
                max_eval_cases: 8,
                min_gain_threshold: -1.0,
                write_datasets: true,
                dry_run: false,
            },
        )
        .unwrap();
        assert!(promoted_report.entry.regression_gate_passed);
        assert_eq!(
            promoted_report.entry.recommended_action,
            "promote_and_finetune"
        );
        assert_eq!(flywheel_counts(&paths), (1, 2));
    }

    #[test]
    fn test_corrupt_and_missing_files_resilience() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        // Missing files return (0, 0) and empty lists cleanly.
        assert_eq!(flywheel_counts(&paths), (0, 0));
        assert!(list_retrieval_feedback(&paths, None, None, 10)
            .unwrap()
            .is_empty());
        assert!(list_flywheel_ledger(&paths, 10).unwrap().is_empty());

        // Inject corrupt & non-UTF-8 bytes alongside one valid record in both JSONL stores.
        let valid_ev = RetrievalFeedbackEvent {
            id: "fb-valid0000001".to_string(),
            timestamp: "2026-06-01T12:00:00Z".to_string(),
            kind: FeedbackKind::PositiveSignal,
            query: "valid query".to_string(),
            namespace: "default".to_string(),
            expected_answer: None,
            correct_chunk_ids: Vec::new(),
            wrong_chunk_ids: Vec::new(),
            bad_answer: None,
            top_score: Some(0.9),
            agent_id: None,
            note: None,
        };
        let mut fb_bytes = b"{not valid json\n\xff\xfe\n".to_vec();
        fb_bytes.extend_from_slice(serde_json::to_string(&valid_ev).unwrap().as_bytes());
        fb_bytes.extend_from_slice(b"\n{\"truncated\": true\n");
        fs::write(feedback_file(&paths), fb_bytes).unwrap();

        fs::write(ledger_file(&paths), b"corrupt line 1\n{}\n\xff\n").unwrap();

        assert_eq!(flywheel_counts(&paths), (1, 0));
        let listed = list_retrieval_feedback(&paths, None, None, 10).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].id, "fb-valid0000001");
        assert!(list_flywheel_ledger(&paths, 10).unwrap().is_empty());
    }

    #[test]
    fn test_log_verification_failures_as_feedback_closes_flywheel_loop() {
        use crate::rag::verifier::{ClaimVerification, VerificationReport};

        fn make_claim(
            claim_index: usize,
            claim: &str,
            status: ClaimStatus,
            contradiction_detail: Option<&str>,
            suggested_fix: Option<&str>,
        ) -> ClaimVerification {
            ClaimVerification {
                claim_index,
                claim: claim.to_string(),
                cited_indices: vec![1],
                status,
                support_score: 0.2,
                best_passage_index: Some(1),
                mismatched_numbers_or_symbols: Vec::new(),
                contradiction_detail: contradiction_detail.map(str::to_string),
                suggested_fix: suggested_fix.map(str::to_string),
            }
        }

        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let leaked_openai = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let leaked_gh = concat!("ghp", "_abcdefghijklmnopqrstuvwxyz1234567890");

        let flagged_claims = vec![
            make_claim(
                0,
                "Supported claim should be skipped.",
                ClaimStatus::Supported,
                None,
                None,
            ),
            make_claim(
                1,
                "Partially supported claim should be skipped.",
                ClaimStatus::PartiallySupported,
                None,
                None,
            ),
            make_claim(
                2,
                &format!("Rotate {leaked_openai} every 90 days [2]."),
                ClaimStatus::MisattributedCitation,
                Some("Passage [2] is about billing, not rotation."),
                Some("Cite passage [1]: rotate keys every 30 days."),
            ),
            make_claim(
                3,
                "Production secrets may be committed to git [1].",
                ClaimStatus::ContradictsRule,
                Some(&format!("Never commit {leaked_gh} or any secret to git.")),
                None,
            ),
            make_claim(
                4,
                "Vault tokens auto-renew indefinitely without MFA.",
                ClaimStatus::Unsupported,
                None,
                None,
            ),
            make_claim(
                5,
                "Staging backups run weekly [3].",
                ClaimStatus::MisattributedCitation,
                None,
                Some("Cite passage [1]: staging backups run daily."),
            ),
            make_claim(
                6,
                "Disable TLS verification in staging.",
                ClaimStatus::ContradictsRule,
                Some("TLS verification must remain enabled in all environments."),
                None,
            ),
            make_claim(
                7,
                "Sixth actionable claim exceeds the per-call cap of five.",
                ClaimStatus::Unsupported,
                None,
                None,
            ),
        ];

        let report = VerificationReport {
            groundedness_score: 0.25,
            citation_precision: 0.333,
            verdict: "ungrounded".to_string(),
            total_claims: flagged_claims.len(),
            supported_claims: 1,
            partially_supported_claims: 1,
            unsupported_claims: 2,
            misattributed_claims: 2,
            contradicted_claims: 2,
            passages_used: 2,
            claims: flagged_claims.clone(),
            flagged_claims,
            latency_ms: 3.5,
        };

        let empty_scopes: Vec<String> = Vec::new();
        let work_scopes = vec!["work".to_string()];
        let query = format!("How should we rotate {leaked_openai} in staging?");
        let answer = "Full synthesized answer text.";

        // Fail-closed scoping must reject empty allowlist and out-of-scope namespaces.
        assert!(log_verification_failures_as_feedback(
            &paths,
            &query,
            answer,
            &report,
            Some("work"),
            Some(&empty_scopes),
        )
        .is_err());
        assert!(log_verification_failures_as_feedback(
            &paths,
            &query,
            answer,
            &report,
            Some("secret"),
            Some(&work_scopes),
        )
        .is_err());

        let logged = log_verification_failures_as_feedback(
            &paths,
            &query,
            answer,
            &report,
            Some("WORK"),
            Some(&work_scopes),
        )
        .unwrap();
        assert_eq!(logged, 5);

        let events =
            list_retrieval_feedback_scoped(&paths, Some("work"), None, 10, Some(&work_scopes))
                .unwrap();
        assert_eq!(events.len(), 5);

        // Oldest-to-newest order matches flagged_claims[2..=6].
        let ordered: Vec<&RetrievalFeedbackEvent> = events.iter().rev().collect();
        assert_eq!(ordered[0].kind, FeedbackKind::WrongCitation);
        assert_eq!(
            ordered[0].expected_answer.as_deref(),
            Some("Cite passage [1]: rotate keys every 30 days.")
        );
        assert!(!ordered[0]
            .bad_answer
            .as_deref()
            .unwrap()
            .contains(leaked_openai));
        assert!(ordered[0]
            .bad_answer
            .as_deref()
            .unwrap()
            .contains("[REDACTED]"));

        assert_eq!(ordered[1].kind, FeedbackKind::UserCorrection);
        assert!(!ordered[1]
            .expected_answer
            .as_deref()
            .unwrap()
            .contains(leaked_gh));
        assert!(ordered[1]
            .expected_answer
            .as_deref()
            .unwrap()
            .contains("[REDACTED]"));

        assert_eq!(ordered[2].kind, FeedbackKind::LowConfidenceMiss);
        assert_eq!(ordered[2].expected_answer, None);
        assert_eq!(ordered[3].kind, FeedbackKind::WrongCitation);
        assert_eq!(ordered[4].kind, FeedbackKind::UserCorrection);

        for ev in &events {
            assert_eq!(ev.namespace, "work");
            assert_eq!(ev.agent_id.as_deref(), Some("citation_verifier"));
            assert_eq!(
                ev.note.as_deref(),
                Some("verdict:ungrounded groundedness:0.250")
            );
            assert!(!ev.query.contains(leaked_openai));
        }

        let raw_disk = fs::read_to_string(feedback_file(&paths)).unwrap();
        assert!(!raw_disk.contains(leaked_openai));
        assert!(!raw_disk.contains(leaked_gh));

        // Verify logged failures feed directly into hard-negative / DPO / SFT flywheel mining.
        let mined = mine_hard_negatives_scoped(&paths, Some("work"), false, Some(&work_scopes))
            .unwrap();
        assert_eq!(mined.feedback_scanned, 5);
        assert!(mined.dpo_pairs.len() >= 4);
        assert!(mined.sft_samples.len() >= 4);
    }

    #[test]
    fn test_flywheel_bounded_caps_and_large_batch_mining_deterministic() {
        let batch_size: usize = 100;

        // 1. Bounded cap trimming: small cap + MAX_FEEDBACK_EVENTS + MAX_LEDGER_ENTRIES.
        let cap_dir = tempdir().unwrap();
        let cap_paths = test_paths(&cap_dir);
        let cap_scopes = ["work".to_string()];

        // 1a. Small bounded test batch trims oldest entries cleanly via append_jsonl_capped.
        let small_cap_path = cap_paths.evals.join("bounded_cap_test.jsonl");
        for i in 0..12usize {
            let ev = RetrievalFeedbackEvent {
                id: format!("fb-cap-{i:02}"),
                timestamp: format!("2026-01-01T00:00:{i:02}Z"),
                kind: FeedbackKind::LowConfidenceMiss,
                query: format!("bounded query {i}"),
                namespace: "work".to_string(),
                expected_answer: None,
                correct_chunk_ids: Vec::new(),
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.5),
                agent_id: None,
                note: None,
            };
            append_jsonl_capped(&small_cap_path, &ev, 5).unwrap();
        }
        let retained_small: Vec<RetrievalFeedbackEvent> = load_jsonl_lossy(&small_cap_path);
        let retained_small_ids: Vec<&str> = retained_small.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(
            retained_small_ids,
            ["fb-cap-07", "fb-cap-08", "fb-cap-09", "fb-cap-10", "fb-cap-11"]
        );

        // 1b. Logging beyond MAX_FEEDBACK_EVENTS trims oldest events cleanly.
        let seeded_feedback: Vec<RetrievalFeedbackEvent> = (0..MAX_FEEDBACK_EVENTS)
            .map(|i| {
                let total_mins = i / 60;
                let hours = total_mins / 60;
                let mins = total_mins % 60;
                let secs = i % 60;
                RetrievalFeedbackEvent {
                    id: format!("fb-seed-{i:04}"),
                    timestamp: format!("2026-01-01T{hours:02}:{mins:02}:{secs:02}Z"),
                    kind: FeedbackKind::PositiveSignal,
                    query: format!("seeded feedback query {i}"),
                    namespace: "work".to_string(),
                    expected_answer: None,
                    correct_chunk_ids: Vec::new(),
                    wrong_chunk_ids: Vec::new(),
                    bad_answer: None,
                    top_score: Some(0.8),
                    agent_id: None,
                    note: None,
                }
            })
            .collect();
        write_jsonl_atomic(&feedback_file(&cap_paths), &seeded_feedback).unwrap();

        let mut appended_ids = Vec::new();
        for i in 0..4usize {
            let ev = log_retrieval_feedback_scoped(
                &cap_paths,
                LogFeedbackRequest {
                    kind: FeedbackKind::UserCorrection,
                    query: format!("overflow feedback query {i}"),
                    namespace: Some("work".to_string()),
                    expected_answer: Some(format!("corrected answer {i}")),
                    correct_chunk_ids: Vec::new(),
                    wrong_chunk_ids: Vec::new(),
                    bad_answer: Some(format!("bad answer {i}")),
                    top_score: Some(0.4),
                    agent_id: Some("cap-test".to_string()),
                    note: None,
                },
                Some(&cap_scopes),
            )
            .unwrap();
            appended_ids.push(ev.id);
        }

        let stored_feedback: Vec<RetrievalFeedbackEvent> =
            load_jsonl_lossy(&feedback_file(&cap_paths));
        assert_eq!(stored_feedback.len(), MAX_FEEDBACK_EVENTS);
        assert_eq!(flywheel_counts(&cap_paths).0, MAX_FEEDBACK_EVENTS);
        assert_eq!(stored_feedback[0].id, "fb-seed-0004");
        assert!(stored_feedback.iter().all(|ev| !matches!(
            ev.id.as_str(),
            "fb-seed-0000" | "fb-seed-0001" | "fb-seed-0002" | "fb-seed-0003"
        )));
        let tail_ids: Vec<&str> = stored_feedback[MAX_FEEDBACK_EVENTS - 4..]
            .iter()
            .map(|ev| ev.id.as_str())
            .collect();
        let expected_tail_ids: Vec<&str> = appended_ids.iter().map(String::as_str).collect();
        assert_eq!(tail_ids, expected_tail_ids);

        // 1c. Appending beyond MAX_LEDGER_ENTRIES trims oldest ledger entries cleanly.
        let seeded_ledger: Vec<FlywheelLedgerEntry> = (0..MAX_LEDGER_ENTRIES)
            .map(|i| {
                let mins = i / 60;
                let secs = i % 60;
                FlywheelLedgerEntry {
                    cycle_id: format!("fw-seed-{i:03}"),
                    timestamp: format!("2026-01-01T00:{mins:02}:{secs:02}Z"),
                    namespace: Some("work".to_string()),
                    feedback_count: 1,
                    triplets_mined: 1,
                    dpo_pairs_mined: 1,
                    sft_samples_mined: 1,
                    baseline_mode: RetrievalMode::Hybrid.as_str().to_string(),
                    candidate_mode: "agentic_reranked".to_string(),
                    baseline_overall_score: 0.7,
                    candidate_overall_score: 0.75,
                    score_delta: 0.05,
                    regression_gate_passed: true,
                    recommended_action: "promote_and_finetune".to_string(),
                    dataset_files: Vec::new(),
                    dry_run: false,
                }
            })
            .collect();
        write_jsonl_atomic(&ledger_file(&cap_paths), &seeded_ledger).unwrap();

        for i in 0..3usize {
            let entry = FlywheelLedgerEntry {
                cycle_id: format!("fw-extra-{i:03}"),
                timestamp: format!("2026-02-01T00:00:{i:02}Z"),
                namespace: Some("work".to_string()),
                feedback_count: 2,
                triplets_mined: 2,
                dpo_pairs_mined: 2,
                sft_samples_mined: 2,
                baseline_mode: RetrievalMode::Hybrid.as_str().to_string(),
                candidate_mode: "agentic_reranked".to_string(),
                baseline_overall_score: 0.72,
                candidate_overall_score: 0.78,
                score_delta: 0.06,
                regression_gate_passed: true,
                recommended_action: "promote_and_finetune".to_string(),
                dataset_files: Vec::new(),
                dry_run: false,
            };
            append_jsonl_capped(&ledger_file(&cap_paths), &entry, MAX_LEDGER_ENTRIES).unwrap();
        }

        let stored_ledger: Vec<FlywheelLedgerEntry> = load_jsonl_lossy(&ledger_file(&cap_paths));
        assert_eq!(stored_ledger.len(), MAX_LEDGER_ENTRIES);
        assert_eq!(flywheel_counts(&cap_paths).1, MAX_LEDGER_ENTRIES);
        assert_eq!(stored_ledger[0].cycle_id, "fw-seed-003");
        let ledger_tail: Vec<&str> = stored_ledger[MAX_LEDGER_ENTRIES - 3..]
            .iter()
            .map(|e| e.cycle_id.as_str())
            .collect();
        assert_eq!(
            ledger_tail,
            ["fw-extra-000", "fw-extra-001", "fw-extra-002"]
        );

        let newest_ledger =
            list_flywheel_ledger_scoped(&cap_paths, 4, Some(&cap_scopes)).unwrap();
        let newest_ledger_ids: Vec<&str> =
            newest_ledger.iter().map(|e| e.cycle_id.as_str()).collect();
        assert_eq!(
            newest_ledger_ids,
            ["fw-extra-002", "fw-extra-001", "fw-extra-000", "fw-seed-199"]
        );

        // 2. Large-batch mining: 100 feedback events, bounded output, deterministic exports,
        //    100% valid JSONL lines, and zero leaked secrets.
        let batch_dir = tempdir().unwrap();
        let batch_paths = test_paths(&batch_dir);
        let eng_scopes = ["engineering".to_string()];

        let leaked_openai = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let leaked_gh = concat!("ghp", "_abcdefghijklmnopqrstuvwxyz1234567890");
        let leaked_db = concat!("postgres", "://admin:supersecretpw@db.internal:5432/app");

        let chunks = [
            make_chunk(
                "eng#c0",
                "doc-rotation",
                "engineering",
                "Key Rotation Runbook",
                &format!(
                    "Rotate staging credentials every 30 days using vault CLI and never store {leaked_openai}."
                ),
            ),
            make_chunk(
                "eng#c1",
                "doc-wal",
                "engineering",
                "SQLite WAL Mode",
                &format!(
                    "SQLite WAL mode supports concurrent readers with one writer and revokes {leaked_gh}."
                ),
            ),
            make_chunk(
                "eng#c2",
                "doc-tokio",
                "engineering",
                "Tokio Scheduler",
                "Tokio worker threads multiplex async tasks with bounded channels.",
            ),
            make_chunk(
                "secret#c0",
                "doc-secret",
                "secret",
                "Confidential Payroll",
                &format!("Confidential payroll DSN {leaked_db}."),
            ),
        ];
        write_test_chunks(&batch_paths, &chunks);

        for i in 0..batch_size {
            let req = match i % 4 {
                0 => LogFeedbackRequest {
                    kind: FeedbackKind::LowConfidenceMiss,
                    query: format!("Batch {i}: how often to rotate {leaked_openai} in staging?"),
                    namespace: Some("engineering".to_string()),
                    expected_answer: Some(format!(
                        "Batch {i}: rotate staging credentials every 30 days via vault CLI."
                    )),
                    correct_chunk_ids: vec!["eng#c0".to_string()],
                    wrong_chunk_ids: vec!["eng#c2".to_string()],
                    bad_answer: Some(format!("Batch {i}: keep static credentials indefinitely.")),
                    top_score: Some(0.45),
                    agent_id: Some("batch-agent".to_string()),
                    note: Some(format!("Batch {i}: observed {leaked_openai}")),
                },
                1 => LogFeedbackRequest {
                    kind: FeedbackKind::UserCorrection,
                    query: format!("Batch {i}: how does SQLite WAL handle concurrent readers?"),
                    namespace: Some("engineering".to_string()),
                    expected_answer: Some(format!(
                        "Batch {i}: SQLite WAL supports concurrent readers and revoke {leaked_gh}."
                    )),
                    correct_chunk_ids: vec!["eng#c1".to_string()],
                    wrong_chunk_ids: vec!["secret#c0".to_string(), "eng#c2".to_string()],
                    bad_answer: Some(format!(
                        "Batch {i}: SQLite blocks all readers on {leaked_db}."
                    )),
                    top_score: Some(0.45),
                    agent_id: Some("batch-agent".to_string()),
                    note: Some(format!("Batch {i}: correction note {leaked_db}")),
                },
                2 => LogFeedbackRequest {
                    kind: FeedbackKind::WrongCitation,
                    query: format!("Batch {i}: which runbook documents staging credential rotation?"),
                    namespace: Some("engineering".to_string()),
                    expected_answer: Some(format!(
                        "Batch {i}: cite the Key Rotation Runbook for 30-day rotation."
                    )),
                    correct_chunk_ids: vec!["eng#c0".to_string()],
                    wrong_chunk_ids: vec!["eng#c1".to_string()],
                    bad_answer: Some(format!("Batch {i}: cite the SQLite WAL page instead.")),
                    top_score: Some(0.45),
                    agent_id: Some("batch-agent".to_string()),
                    note: None,
                },
                _ => LogFeedbackRequest {
                    kind: FeedbackKind::PositiveSignal,
                    query: format!("Batch {i}: verify SQLite WAL concurrent reader behavior."),
                    namespace: Some("engineering".to_string()),
                    expected_answer: Some(format!(
                        "Batch {i}: verified SQLite WAL allows concurrent readers."
                    )),
                    correct_chunk_ids: vec!["eng#c1".to_string()],
                    wrong_chunk_ids: Vec::new(),
                    bad_answer: None,
                    top_score: Some(0.45),
                    agent_id: Some("batch-agent".to_string()),
                    note: None,
                },
            };

            log_retrieval_feedback_scoped(&batch_paths, req, Some(&eng_scopes)).unwrap();
        }

        assert_eq!(flywheel_counts(&batch_paths).0, batch_size);

        let mined_first = mine_hard_negatives_scoped(
            &batch_paths,
            Some("engineering"),
            true,
            Some(&eng_scopes),
        )
        .unwrap();
        assert_eq!(mined_first.feedback_scanned, batch_size);
        assert!((75..=batch_size).contains(&mined_first.triplets.len()));
        assert_eq!(mined_first.dpo_pairs.len(), 75);
        assert_eq!(mined_first.sft_samples.len(), batch_size);
        assert_eq!(mined_first.written_files.len(), 3);

        let read_exports = |files: &[String]| -> Vec<String> {
            files
                .iter()
                .map(|path| fs::read_to_string(path).unwrap())
                .collect()
        };
        let first_exports = read_exports(&mined_first.written_files);

        let mined_second = mine_hard_negatives_scoped(
            &batch_paths,
            Some("engineering"),
            true,
            Some(&eng_scopes),
        )
        .unwrap();
        assert_eq!(mined_second.feedback_scanned, mined_first.feedback_scanned);
        assert_eq!(mined_second.triplets.len(), mined_first.triplets.len());
        assert_eq!(mined_second.dpo_pairs.len(), mined_first.dpo_pairs.len());
        assert_eq!(
            mined_second.sft_samples.len(),
            mined_first.sft_samples.len()
        );
        assert_eq!(mined_second.written_files, mined_first.written_files);

        let second_exports = read_exports(&mined_second.written_files);
        assert_eq!(first_exports, second_exports);

        let expected_counts = [
            mined_first.triplets.len(),
            mined_first.dpo_pairs.len(),
            mined_first.sft_samples.len(),
        ];
        for (idx, (raw_export, expected_len)) in
            first_exports.iter().zip(expected_counts).enumerate()
        {
            assert!(
                !raw_export.contains(leaked_openai)
                    && !raw_export.contains(leaked_gh)
                    && !raw_export.contains(leaked_db)
                    && !raw_export.contains("supersecretpw")
                    && !raw_export.contains("payroll"),
                "secret or out-of-scope content leaked in export #{idx}"
            );

            let lines: Vec<&str> = raw_export.lines().collect();
            assert_eq!(lines.len(), expected_len);
            for line in lines {
                let value: serde_json::Value = serde_json::from_str(line).unwrap();
                assert!(value.is_object());
                match idx {
                    0 => {
                        let parsed: HardNegativeTriplet = serde_json::from_str(line).unwrap();
                        assert_eq!(parsed.namespace, "engineering");
                    }
                    1 => {
                        let parsed: CorrectionDpoPair = serde_json::from_str(line).unwrap();
                        assert_eq!(parsed.namespace, "engineering");
                    }
                    _ => {
                        let parsed: RetrievalSftSample = serde_json::from_str(line).unwrap();
                        assert_eq!(parsed.namespace, "engineering");
                    }
                }
            }
        }

        // Also confirm the persisted feedback JSONL itself is 100% valid JSON with zero secrets.
        let raw_feedback = fs::read_to_string(feedback_file(&batch_paths)).unwrap();
        assert!(!raw_feedback.contains(leaked_openai));
        assert!(!raw_feedback.contains(leaked_gh));
        assert!(!raw_feedback.contains(leaked_db));
        assert!(!raw_feedback.contains("supersecretpw"));
        let feedback_lines: Vec<&str> = raw_feedback.lines().collect();
        assert_eq!(feedback_lines.len(), batch_size);
        for line in feedback_lines {
            let parsed: RetrievalFeedbackEvent = serde_json::from_str(line).unwrap();
            assert_eq!(parsed.namespace, "engineering");
        }
    }

    #[test]
    fn test_mine_hard_negatives_never_attaches_cross_namespace_chunks_to_event() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let chunks = vec![
            make_chunk(
                "work#c0",
                "doc-work",
                "work",
                "Work Runbook",
                "Rotate staging keys every 30 days using vault CLI.",
            ),
            make_chunk(
                "secret#c0",
                "doc-secret",
                "secret",
                "Private Vault",
                "Confidential payroll vault password policy.",
            ),
        ];
        write_test_chunks(&paths, &chunks);

        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::WrongCitation,
                query: "How often should staging keys rotate?".to_string(),
                namespace: Some("work".to_string()),
                expected_answer: Some("Rotate staging keys every 30 days.".to_string()),
                correct_chunk_ids: vec!["secret#c0".to_string(), "work#c0".to_string()],
                wrong_chunk_ids: vec!["secret#c0".to_string()],
                bad_answer: Some("Never rotate keys.".to_string()),
                top_score: Some(0.45),
                agent_id: Some("test-agent".to_string()),
                note: None,
            },
        )
        .unwrap();

        let multi_scopes = vec!["work".to_string(), "secret".to_string()];
        let mined =
            mine_hard_negatives_scoped(&paths, None, false, Some(&multi_scopes)).unwrap();
        assert_eq!(mined.feedback_scanned, 1);
        assert_eq!(mined.triplets.len(), 1);
        assert_eq!(mined.triplets[0].namespace, "work");
        assert_eq!(
            mined.triplets[0].positive_chunk_id.as_deref(),
            Some("work#c0")
        );
        assert!(!mined.triplets[0].positive.contains("payroll"));
        assert!(!mined.triplets[0].hard_negative.contains("payroll"));
        assert_eq!(mined.triplets[0].hard_negative, "Never rotate keys.");
        assert!(mined
            .sft_samples
            .iter()
            .all(|s| !s.context.contains("payroll")));
    }

    #[test]
    fn test_phase45_sync_flywheel_feedback_to_plasticity() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("aurora_gateway.md"),
            "# AuroraGateway Architecture\n\n\
             AuroraGateway connects directly to RedisCluster for low-latency session caching \
             and validates requests through RequestVerifier before forwarding to PostgresLedger.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("legacy_proxy.md"),
            "# LegacyProxy Runbook\n\n\
             LegacyProxy routes deprecated requests to ArchiveCache and relies on OldSessionStore \
             for historical audit logs unrelated to AuroraGateway caching.\n",
        )
        .unwrap();

        crate::brain::ingest::ingest_single_path(&paths, &notes_dir, "default", false).unwrap();

        let chunks = load_chunks(&paths).unwrap();
        let good_chunk_id = chunks
            .iter()
            .find(|c| c.text.contains("RedisCluster"))
            .expect("ingested aurora gateway chunk")
            .id
            .clone();
        let wrong_chunk_id = chunks
            .iter()
            .find(|c| c.text.contains("ArchiveCache"))
            .expect("ingested legacy proxy chunk")
            .id
            .clone();

        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::PositiveSignal,
                query: "How does AuroraGateway use RedisCluster?".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: Some(
                    "AuroraGateway connects directly to RedisCluster for session caching."
                        .to_string(),
                ),
                correct_chunk_ids: vec![good_chunk_id],
                wrong_chunk_ids: Vec::new(),
                bad_answer: None,
                top_score: Some(0.92),
                agent_id: Some("phase45-test".to_string()),
                note: Some("verified helpful citation".to_string()),
            },
        )
        .unwrap();

        log_retrieval_feedback(
            &paths,
            LogFeedbackRequest {
                kind: FeedbackKind::WrongCitation,
                query: "How does AuroraGateway use RedisCluster?".to_string(),
                namespace: Some("default".to_string()),
                expected_answer: None,
                correct_chunk_ids: Vec::new(),
                wrong_chunk_ids: vec![wrong_chunk_id],
                bad_answer: Some(
                    "LegacyProxy serves AuroraGateway caching via ArchiveCache.".to_string(),
                ),
                top_score: Some(0.35),
                agent_id: Some("phase45-test".to_string()),
                note: Some("wrong citation pointing to legacy proxy".to_string()),
            },
        )
        .unwrap();

        let summary = sync_flywheel_feedback_to_plasticity(&paths, Some("default"), false).unwrap();
        assert!(summary.signals_applied >= 2);
        assert!(summary.ltp_updates >= 1);
        assert!(summary.ltd_updates >= 1);
        assert!(summary.total_tracked_edges >= 2);
        assert!(summary.persisted);

        let weights_path = paths.graph.join("synaptic_weights.json");
        assert!(weights_path.exists());
        let raw_weights = fs::read_to_string(&weights_path).unwrap();
        let store: crate::graphrag::hippo::SynapticWeightStore =
            serde_json::from_str(&raw_weights).unwrap();
        assert_eq!(
            store.version,
            crate::graphrag::hippo::SYNAPTIC_WEIGHT_STORE_VERSION
        );
        assert!(store.total_ltp_events >= 1);
        assert!(store.total_ltd_events >= 1);
        assert!(store
            .edges
            .values()
            .any(|edge| edge.multiplier > 1.0 && edge.ltp_count >= 1));
        assert!(store
            .edges
            .values()
            .any(|edge| edge.multiplier < 1.0 && edge.ltd_count >= 1));
        assert!(store.edges.values().all(|edge| edge.namespace == "default"));
    }
}
