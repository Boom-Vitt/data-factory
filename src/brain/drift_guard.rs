//! Phase 56: Adaptive Topic-Anchor & Multi-Turn Drift Guard v2
//! (`<store>/brain/drift_guard.json`).
//!
//! Pure-Rust, zero-LLM bilingual (EN↔TH) multi-turn topic-drift guard engine:
//! 1. **TopicAnchor Tracking:** Captures primary goal title, summary, anchor keywords,
//!    allowed subtopic keywords, optional next-step hint, scope, normalized EN/TH stems,
//!    and canonical 140+ cross-lingual concept tags (`crate::rag::crosslingual`).
//! 2. **Sliding-Window Multi-Turn Scoring:** Maintains a bounded sliding window of
//!    `TurnSample` entries, computing per-turn lexical/cross-lingual/subtopic alignment,
//!    consecutive tangent streak, rolling mean alignment, and signed `drift_velocity`.
//! 3. **False-Positive Suppression for Legitimate Sub-Questions:** Recognizes legitimate
//!    engineering/workflow sub-questions (tests, compiler/runtime errors, dependencies,
//!    debugging, lints, configs, benchmarks, and short contextual follow-ups) without
//!    triggering spurious off-topic alarms, while still catching genuine off-topic tangents.
//! 4. **Tiered Bilingual Pullback Directives:** Escalates deterministically across
//!    `OnTrack` -> `SoftNudge` -> `FirmRedirect` -> `CheckpointAndReturn` with concrete
//!    English + Thai pullback messages and actionable next steps to resume the primary goal.
//! 5. **Security & Persistence:** Atomic file-locked persistence in `<store>/brain/drift_guard.json`,
//!    fail-closed scope isolation (`narrow_scopes`), and secret redaction (`redact_secrets`).

use crate::brain::tokens::narrow_scopes;
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::rag::crosslingual::{
    crosslingual_overlap_score, extract_crosslingual_concept_tags, has_thai_script,
};
use crate::rag::tokenizer::tokenize;
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use unicode_normalization::UnicodeNormalization;

const DRIFT_GUARD_FILE_NAME: &str = "drift_guard.json";
const DRIFT_GUARD_LOCK_FILE_NAME: &str = "drift_guard.lock";
const DRIFT_GUARD_SCHEMA_VERSION: u32 = 1;
const DRIFT_GUARD_LOCK_RETRY_MS: u64 = 10;
const DRIFT_GUARD_LOCK_TIMEOUT_MS: u64 = 5_000;
const DRIFT_GUARD_LOCK_STALE_SECS: u64 = 30;
const MAX_DRIFT_GUARD_FILE_BYTES: u64 = 16 * 1024 * 1024;

const DEFAULT_SCOPE: &str = "default";
const DEFAULT_WINDOW_SIZE: usize = 8;
const MIN_WINDOW_SIZE: usize = 2;
const MAX_WINDOW_SIZE: usize = 64;
const MAX_SESSIONS: usize = 512;
const MAX_ID_CHARS: usize = 128;
const MAX_SCOPE_CHARS: usize = 128;
const MAX_TITLE_CHARS: usize = 240;
const MAX_TEXT_BYTES: usize = 16 * 1024;
const MAX_KEYWORDS: usize = 64;
const MAX_KEYWORD_CHARS: usize = 128;

static DRIFT_GUARD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct DriftGuardWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for DriftGuardWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ============================================================================
// Data Models
// ============================================================================

/// Speaker role for a conversation turn sample.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum TurnRole {
    #[default]
    User,
    Assistant,
    Agent,
}

/// Escalating pullback directive emitted by the multi-turn drift guard.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum PullbackTier {
    #[default]
    OnTrack,
    SoftNudge,
    FirmRedirect,
    CheckpointAndReturn,
}

impl PullbackTier {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::OnTrack => "on_track",
            Self::SoftNudge => "soft_nudge",
            Self::FirmRedirect => "firm_redirect",
            Self::CheckpointAndReturn => "checkpoint_and_return",
        }
    }
}

/// Configurable thresholds and window bounds for the adaptive drift guard.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DriftGuardConfig {
    /// Sliding window capacity of recent turns kept for velocity and rolling-mean tracking.
    pub window_size: usize,
    /// Alignment score below this value counts as an off-topic tangent.
    pub tangent_threshold: f64,
    /// Alignment score at or above this value cleanly resets the tangent streak.
    pub recovery_threshold: f64,
    /// Consecutive tangent streak needed for `SoftNudge` (default 1).
    pub soft_nudge_streak: usize,
    /// Consecutive tangent streak needed for `FirmRedirect` (default 2).
    pub firm_redirect_streak: usize,
    /// Consecutive tangent streak needed for `CheckpointAndReturn` (default 3).
    pub checkpoint_return_streak: usize,
    /// Signed drift velocity below or equal to this value marks a steep alignment drop.
    pub steep_velocity_threshold: f64,
}

impl Default for DriftGuardConfig {
    fn default() -> Self {
        Self {
            window_size: DEFAULT_WINDOW_SIZE,
            tangent_threshold: 0.25,
            recovery_threshold: 0.35,
            soft_nudge_streak: 1,
            firm_redirect_streak: 2,
            checkpoint_return_streak: 3,
            steep_velocity_threshold: -0.45,
        }
    }
}

impl DriftGuardConfig {
    pub fn validated(mut self) -> Self {
        self.window_size = self.window_size.clamp(MIN_WINDOW_SIZE, MAX_WINDOW_SIZE);
        if !self.tangent_threshold.is_finite() {
            self.tangent_threshold = 0.25;
        }
        self.tangent_threshold = self.tangent_threshold.clamp(0.05, 0.85);
        if !self.recovery_threshold.is_finite() {
            self.recovery_threshold = 0.35;
        }
        self.recovery_threshold = self
            .recovery_threshold
            .clamp(self.tangent_threshold, 0.95);
        self.soft_nudge_streak = self.soft_nudge_streak.max(1);
        self.firm_redirect_streak = self
            .firm_redirect_streak
            .max(self.soft_nudge_streak.saturating_add(1));
        self.checkpoint_return_streak = self
            .checkpoint_return_streak
            .max(self.firm_redirect_streak.saturating_add(1));
        if !self.steep_velocity_threshold.is_finite() {
            self.steep_velocity_threshold = -0.45;
        }
        self.steep_velocity_threshold = self.steep_velocity_threshold.clamp(-1.0, -0.10);
        self
    }
}

/// Primary goal anchor with normalized bilingual EN+TH terms and allowed subtopic keywords.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TopicAnchor {
    pub anchor_id: String,
    pub scope: String,
    pub goal_title: String,
    #[serde(default)]
    pub goal_summary: String,
    #[serde(default)]
    pub anchor_keywords: Vec<String>,
    #[serde(default)]
    pub allowed_subtopic_keywords: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub next_step_hint: Option<String>,
    #[serde(default)]
    pub concept_tags: Vec<String>,
    #[serde(default)]
    pub anchor_stems: Vec<String>,
    #[serde(default)]
    pub subtopic_stems: Vec<String>,
    #[serde(default)]
    pub subtopic_concepts: Vec<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Request payload to create or update a topic anchor for a drift-guard session.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TopicAnchorRequest {
    pub session_id: String,
    #[serde(default)]
    pub anchor_id: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    pub goal_title: String,
    #[serde(default)]
    pub goal_summary: Option<String>,
    #[serde(default)]
    pub anchor_keywords: Vec<String>,
    #[serde(default)]
    pub allowed_subtopic_keywords: Vec<String>,
    #[serde(default)]
    pub next_step_hint: Option<String>,
    #[serde(default)]
    pub config: Option<DriftGuardConfig>,
}

/// One recorded turn inside the sliding window of a `DriftSession`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct TurnSample {
    pub turn_index: usize,
    pub role: TurnRole,
    pub text: String,
    pub timestamp: String,
    pub alignment_score: f64,
    pub raw_alignment_score: f64,
    pub is_tangent: bool,
    pub subquestion_suppressed: bool,
    #[serde(default)]
    pub matched_concepts: Vec<String>,
    #[serde(default)]
    pub matched_stems: Vec<String>,
    pub tier: PullbackTier,
}

/// Detailed result of evaluating a conversation turn against the session's `TopicAnchor`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DriftEvaluation {
    pub session_id: String,
    pub anchor_id: String,
    pub scope: String,
    pub turn_index: usize,
    pub alignment_score: f64,
    pub raw_alignment_score: f64,
    pub lexical_overlap: f64,
    pub crosslingual_overlap: f64,
    pub subtopic_overlap: f64,
    pub drift_velocity: f64,
    pub rolling_mean_alignment: f64,
    pub consecutive_tangent_streak: usize,
    pub subquestion_suppressed: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suppression_reason: Option<String>,
    pub explicit_tangent_cue: bool,
    pub explicit_return_cue: bool,
    pub matched_concepts: Vec<String>,
    pub matched_stems: Vec<String>,
    pub tier: PullbackTier,
    pub pullback_message_en: String,
    pub pullback_message_th: String,
    pub suggested_next_step_en: String,
    pub suggested_next_step_th: String,
    pub suggested_next_step: String,
}

/// Multi-turn drift guard state for one conversation session.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DriftSession {
    pub session_id: String,
    pub scope: String,
    pub anchor: TopicAnchor,
    pub config: DriftGuardConfig,
    pub total_turns: usize,
    pub consecutive_tangent_streak: usize,
    #[serde(default)]
    pub window: Vec<TurnSample>,
    pub updated_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct DriftGuardStore {
    version: u32,
    #[serde(default)]
    sessions: BTreeMap<String, DriftSession>,
}

impl Default for DriftGuardStore {
    fn default() -> Self {
        Self {
            version: DRIFT_GUARD_SCHEMA_VERSION,
            sessions: BTreeMap::new(),
        }
    }
}

// ============================================================================
// Pure / In-Memory Drift Engine
// ============================================================================

/// Canonical JSON storage path for persisted drift guard sessions
/// (`<store>/brain/drift_guard.json`).
pub fn drift_guard_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(DRIFT_GUARD_FILE_NAME)
}

impl TopicAnchor {
    /// Build a secret-redacted, normalized bilingual `TopicAnchor` from raw fields.
    pub fn build(
        anchor_id: &str,
        scope: &str,
        goal_title: &str,
        goal_summary: Option<&str>,
        anchor_keywords: &[String],
        allowed_subtopic_keywords: &[String],
        next_step_hint: Option<&str>,
    ) -> Result<Self> {
        let clean_anchor_id = validate_required_ident(anchor_id, "anchor_id")?;
        let clean_scope = validate_scope(Some(scope))?;
        let clean_title = truncate_chars(
            &validate_and_redact_text(goal_title, "goal_title", MAX_TITLE_CHARS * 4)?,
            MAX_TITLE_CHARS,
        );
        let clean_summary = match goal_summary {
            Some(raw) if !raw.trim().is_empty() => {
                validate_and_redact_text(raw, "goal_summary", MAX_TEXT_BYTES)?
            }
            _ => String::new(),
        };
        let clean_anchor_kw = validate_keywords(anchor_keywords, "anchor_keywords")?;
        let clean_subtopic_kw =
            validate_keywords(allowed_subtopic_keywords, "allowed_subtopic_keywords")?;
        let clean_next_step = match next_step_hint {
            Some(raw) if !raw.trim().is_empty() => Some(truncate_chars(
                &validate_and_redact_text(raw, "next_step_hint", MAX_TITLE_CHARS * 4)?,
                MAX_TITLE_CHARS,
            )),
            _ => None,
        };

        let anchor_corpus = build_anchor_corpus(&clean_title, &clean_summary, &clean_anchor_kw);
        let concept_tags = extract_crosslingual_concept_tags(&anchor_corpus);
        let anchor_stems = extract_normalized_stems(&anchor_corpus);

        let subtopic_corpus = clean_subtopic_kw.join(" ");
        let subtopic_stems = extract_normalized_stems(&subtopic_corpus);
        let subtopic_concepts = extract_crosslingual_concept_tags(&subtopic_corpus);

        let now = Utc::now().to_rfc3339();
        Ok(Self {
            anchor_id: clean_anchor_id,
            scope: clean_scope,
            goal_title: clean_title,
            goal_summary: clean_summary,
            anchor_keywords: clean_anchor_kw,
            allowed_subtopic_keywords: clean_subtopic_kw,
            next_step_hint: clean_next_step,
            concept_tags,
            anchor_stems,
            subtopic_stems,
            subtopic_concepts,
            created_at: now.clone(),
            updated_at: now,
        })
    }
}

impl DriftSession {
    /// Construct an in-memory multi-turn drift session bound to `anchor`.
    pub fn new(session_id: &str, anchor: TopicAnchor, config: DriftGuardConfig) -> Result<Self> {
        let clean_session = validate_required_ident(session_id, "session_id")?;
        let now = Utc::now().to_rfc3339();
        Ok(Self {
            session_id: clean_session,
            scope: anchor.scope.clone(),
            anchor,
            config: config.validated(),
            total_turns: 0,
            consecutive_tangent_streak: 0,
            window: Vec::new(),
            updated_at: now,
        })
    }

    /// Evaluate a single conversation turn against this session's `TopicAnchor`, update the
    /// sliding window, consecutive tangent streak, and drift velocity, and emit a tiered
    /// bilingual EN+TH pullback directive.
    pub fn evaluate_turn(&mut self, role: TurnRole, raw_text: &str) -> Result<DriftEvaluation> {
        let text = validate_and_redact_text(raw_text, "turn_text", MAX_TEXT_BYTES)?;
        let now = Utc::now().to_rfc3339();
        let turn_index = self.total_turns;

        let norm_turn = normalize_text(&text);
        let turn_stems: BTreeSet<String> = extract_normalized_stems(&text).into_iter().collect();
        let turn_concepts: BTreeSet<String> =
            extract_crosslingual_concept_tags(&text).into_iter().collect();

        let anchor_stem_set: BTreeSet<&str> =
            self.anchor.anchor_stems.iter().map(String::as_str).collect();
        let anchor_concept_set: BTreeSet<&str> =
            self.anchor.concept_tags.iter().map(String::as_str).collect();
        let subtopic_stem_set: BTreeSet<&str> = self
            .anchor
            .subtopic_stems
            .iter()
            .map(String::as_str)
            .collect();
        let subtopic_concept_set: BTreeSet<&str> = self
            .anchor
            .subtopic_concepts
            .iter()
            .map(String::as_str)
            .collect();

        // 1. Lexical stem overlap + Thai keyword substring hits against anchor.
        let mut matched_stems: BTreeSet<String> = turn_stems
            .iter()
            .filter(|s| anchor_stem_set.contains(s.as_str()))
            .cloned()
            .collect();

        let mut direct_kw_hits = 0usize;
        for kw in &self.anchor.anchor_keywords {
            let norm_kw = normalize_text(kw);
            if !norm_kw.is_empty() && contains_keyword_match(&norm_turn, &turn_stems, &norm_kw) {
                direct_kw_hits += 1;
                matched_stems.insert(norm_kw);
            }
        }

        let lex_denom = turn_stems
            .len()
            .min(anchor_stem_set.len().max(1))
            .clamp(1, 6);
        let stem_ratio = (matched_stems.len() as f64) / (lex_denom as f64);
        let kw_boost = if direct_kw_hits > 0 {
            (0.45 + 0.18 * (direct_kw_hits as f64)).min(1.0)
        } else {
            0.0
        };
        let lexical_overlap = stem_ratio.max(kw_boost).clamp(0.0, 1.0);

        // 2. Cross-lingual EN↔TH concept overlap via `crate::rag::crosslingual`.
        let matched_concepts: BTreeSet<String> = turn_concepts
            .iter()
            .filter(|c| anchor_concept_set.contains(c.as_str()))
            .cloned()
            .collect();

        let anchor_corpus = build_anchor_corpus(
            &self.anchor.goal_title,
            &self.anchor.goal_summary,
            &self.anchor.anchor_keywords,
        );
        let bridge_score = crosslingual_overlap_score(&text, &anchor_corpus);
        let concept_ratio = if !turn_concepts.is_empty() && !anchor_concept_set.is_empty() {
            let denom = turn_concepts.len().min(anchor_concept_set.len()).max(1);
            (matched_concepts.len() as f64) / (denom as f64)
        } else {
            0.0
        };
        let crosslingual_overlap = bridge_score.max(concept_ratio * 0.95).clamp(0.0, 1.0);

        // 3. Allowed subtopic overlap (stems + cross-lingual concepts + Thai phrases).
        let sub_stem_hits = turn_stems
            .iter()
            .filter(|s| subtopic_stem_set.contains(s.as_str()))
            .count();
        let sub_concept_hits = turn_concepts
            .iter()
            .filter(|c| subtopic_concept_set.contains(c.as_str()))
            .count();
        let mut sub_kw_hits = 0usize;
        for kw in &self.anchor.allowed_subtopic_keywords {
            let norm_kw = normalize_text(kw);
            if !norm_kw.is_empty() && contains_keyword_match(&norm_turn, &turn_stems, &norm_kw) {
                sub_kw_hits += 1;
            }
        }
        let subtopic_overlap = if sub_kw_hits > 0 {
            (0.55 + 0.15 * (sub_kw_hits as f64)).min(1.0)
        } else if sub_concept_hits > 0 {
            let denom = subtopic_concept_set.len().min(turn_concepts.len()).max(1);
            ((sub_concept_hits as f64) / (denom as f64) * 0.90).clamp(0.0, 1.0)
        } else if sub_stem_hits > 0 {
            let denom = subtopic_stem_set.len().min(turn_stems.len()).clamp(1, 4);
            ((sub_stem_hits as f64) / (denom as f64) * 0.85).clamp(0.0, 1.0)
        } else {
            0.0
        };

        let raw_alignment_score = lexical_overlap
            .max(crosslingual_overlap)
            .max(subtopic_overlap * 0.95)
            .clamp(0.0, 1.0);

        // 4. Explicit tangent / return cues.
        let explicit_tangent_cue = contains_explicit_tangent_cue(&text);
        let explicit_return_cue = contains_explicit_return_cue(&text);

        // 5. False-positive suppression for legitimate engineering / contextual sub-questions.
        let (subquestion_suppressed, suppression_reason) = self.check_subquestion_suppression(
            &text,
            &norm_turn,
            &turn_stems,
            &turn_concepts,
            raw_alignment_score,
            subtopic_overlap,
            explicit_tangent_cue,
        );

        let alignment_score = if subquestion_suppressed
            || (explicit_return_cue && !explicit_tangent_cue && raw_alignment_score >= 0.15)
        {
            raw_alignment_score.max(self.config.recovery_threshold)
        } else {
            raw_alignment_score
        };

        // 6. Compute drift velocity against recent sliding window prior to this turn.
        let drift_velocity = if self.window.is_empty() {
            0.0
        } else {
            let recent_count = self.window.len().min(3);
            let prior_sum: f64 = self
                .window
                .iter()
                .rev()
                .take(recent_count)
                .map(|s| s.alignment_score)
                .sum();
            let prior_mean = prior_sum / (recent_count as f64);
            (alignment_score - prior_mean).clamp(-1.0, 1.0)
        };

        // 7. Update consecutive tangent streak cleanly and deterministically.
        let is_tangent = if subquestion_suppressed
            || (explicit_return_cue
                && !explicit_tangent_cue
                && alignment_score >= self.config.tangent_threshold)
        {
            false
        } else {
            alignment_score < self.config.tangent_threshold
                || (explicit_tangent_cue && alignment_score < self.config.recovery_threshold)
        };

        if is_tangent {
            self.consecutive_tangent_streak = self.consecutive_tangent_streak.saturating_add(1);
        } else if subquestion_suppressed {
            // Legitimate sub-question holds streak steady without escalating.
        } else if alignment_score >= self.config.recovery_threshold
            || (explicit_return_cue && !explicit_tangent_cue)
        {
            self.consecutive_tangent_streak = 0;
        }

        // 8. Determine tiered pullback directive.
        let tier = self.compute_pullback_tier(
            self.consecutive_tangent_streak,
            drift_velocity,
            explicit_tangent_cue,
            is_tangent,
        );

        // 9. Update sliding window & rolling mean alignment.
        let matched_concepts_vec: Vec<String> = matched_concepts.into_iter().collect();
        let matched_stems_vec: Vec<String> = matched_stems.into_iter().collect();

        let sample = TurnSample {
            turn_index,
            role,
            text: text.clone(),
            timestamp: now.clone(),
            alignment_score: round_score(alignment_score),
            raw_alignment_score: round_score(raw_alignment_score),
            is_tangent,
            subquestion_suppressed,
            matched_concepts: matched_concepts_vec.clone(),
            matched_stems: matched_stems_vec.clone(),
            tier,
        };
        self.window.push(sample);
        if self.window.len() > self.config.window_size {
            let excess = self.window.len() - self.config.window_size;
            self.window.drain(0..excess);
        }
        self.total_turns = self.total_turns.saturating_add(1);
        self.updated_at = now;

        let rolling_mean_alignment = if self.window.is_empty() {
            alignment_score
        } else {
            self.window.iter().map(|s| s.alignment_score).sum::<f64>() / (self.window.len() as f64)
        };

        // 10. Synthesize concrete bilingual EN+TH pullback directives & next steps.
        let (suggested_next_step_en, suggested_next_step_th) =
            build_suggested_next_steps(&self.anchor);
        let (pullback_message_en, pullback_message_th) = build_bilingual_pullback_messages(
            tier,
            &self.anchor,
            alignment_score,
            self.consecutive_tangent_streak,
            &suggested_next_step_en,
            &suggested_next_step_th,
        );
        let suggested_next_step = if has_thai_script(&text) {
            suggested_next_step_th.clone()
        } else {
            suggested_next_step_en.clone()
        };

        Ok(DriftEvaluation {
            session_id: self.session_id.clone(),
            anchor_id: self.anchor.anchor_id.clone(),
            scope: self.scope.clone(),
            turn_index,
            alignment_score: round_score(alignment_score),
            raw_alignment_score: round_score(raw_alignment_score),
            lexical_overlap: round_score(lexical_overlap),
            crosslingual_overlap: round_score(crosslingual_overlap),
            subtopic_overlap: round_score(subtopic_overlap),
            drift_velocity: round_score(drift_velocity),
            rolling_mean_alignment: round_score(rolling_mean_alignment),
            consecutive_tangent_streak: self.consecutive_tangent_streak,
            subquestion_suppressed,
            suppression_reason,
            explicit_tangent_cue,
            explicit_return_cue,
            matched_concepts: matched_concepts_vec,
            matched_stems: matched_stems_vec,
            tier,
            pullback_message_en,
            pullback_message_th,
            suggested_next_step_en,
            suggested_next_step_th,
            suggested_next_step,
        })
    }

    #[allow(clippy::too_many_arguments)]
    fn check_subquestion_suppression(
        &self,
        raw_text: &str,
        norm_text: &str,
        turn_stems: &BTreeSet<String>,
        turn_concepts: &BTreeSet<String>,
        raw_alignment_score: f64,
        subtopic_overlap: f64,
        explicit_tangent_cue: bool,
    ) -> (bool, Option<String>) {
        // Already clearly aligned without needing suppression.
        if raw_alignment_score >= self.config.recovery_threshold {
            return (false, None);
        }

        // Explicit off-topic cues ("off-topic", "นอกเรื่อง", "different topic") bypass suppression.
        if explicit_tangent_cue {
            return (false, None);
        }

        // Allowed subtopic match suppresses false positive even if lexical score against title is low.
        if subtopic_overlap >= 0.25 {
            return (
                true,
                Some("matched allowed subtopic keywords for active topic anchor".to_string()),
            );
        }

        // Do not suppress if the conversation has already drifted into an extended off-topic streak.
        if self.consecutive_tangent_streak >= self.config.firm_redirect_streak {
            return (false, None);
        }

        // Legitimate engineering / workflow support sub-question (tests, errors, dependencies,
        // compiler/build failures, lints, debugging, config, mocks).
        let support_hit = detect_engineering_subquestion_signal(raw_text, norm_text, turn_stems, turn_concepts);
        if let Some(category) = support_hit {
            let anchor_is_technical = !self.anchor.concept_tags.is_empty()
                || self
                    .anchor
                    .anchor_stems
                    .iter()
                    .any(|s| is_technical_stem(s));
            let prev_on_topic = self
                .window
                .last()
                .is_some_and(|last| !last.is_tangent);
            if anchor_is_technical || prev_on_topic {
                return (
                    true,
                    Some(format!(
                        "suppressed false positive: legitimate {category} sub-question related to active work"
                    )),
                );
            }
        }

        // Short contextual follow-up / clarifier immediately after an on-topic turn.
        let prev_on_topic = self
            .window
            .last()
            .is_some_and(|last| !last.is_tangent && last.alignment_score >= self.config.recovery_threshold);
        if prev_on_topic
            && self.consecutive_tangent_streak == 0
            && is_short_contextual_followup(raw_text, norm_text, turn_stems)
        {
            return (
                true,
                Some("suppressed false positive: short contextual follow-up to previous on-topic turn".to_string()),
            );
        }

        (false, None)
    }

    fn compute_pullback_tier(
        &self,
        streak: usize,
        drift_velocity: f64,
        explicit_tangent_cue: bool,
        is_tangent: bool,
    ) -> PullbackTier {
        if streak == 0 {
            return PullbackTier::OnTrack;
        }
        if streak >= self.config.checkpoint_return_streak {
            return PullbackTier::CheckpointAndReturn;
        }
        if streak >= self.config.firm_redirect_streak {
            // Steep negative velocity combined with explicit off-topic cue on a multi-turn streak
            // escalates immediately to CheckpointAndReturn.
            if is_tangent
                && explicit_tangent_cue
                && drift_velocity <= self.config.steep_velocity_threshold
            {
                return PullbackTier::CheckpointAndReturn;
            }
            return PullbackTier::FirmRedirect;
        }
        if streak >= self.config.soft_nudge_streak {
            return PullbackTier::SoftNudge;
        }
        PullbackTier::OnTrack
    }
}

// ============================================================================
// Persisted Store-Backed APIs (Fail-Closed Scoped + Secret-Redacted)
// ============================================================================

/// Register or replace a `TopicAnchor` for a drift-guard session in
/// `<store>/brain/drift_guard.json`, enforcing fail-closed scope isolation and secret redaction.
pub fn register_topic_anchor(
    paths: &StorePaths,
    req: TopicAnchorRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<DriftSession> {
    let session_id = validate_required_ident(&req.session_id, "session_id")?;
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;

    let anchor_id = match req.anchor_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => validate_required_ident(raw, "anchor_id")?,
        None => format!("anc-{session_id}"),
    };

    let anchor = TopicAnchor::build(
        &anchor_id,
        &scope,
        &req.goal_title,
        req.goal_summary.as_deref(),
        &req.anchor_keywords,
        &req.allowed_subtopic_keywords,
        req.next_step_hint.as_deref(),
    )?;
    let config = req.config.unwrap_or_default().validated();

    let _guard = acquire_drift_guard_lock(paths)?;
    let mut store = load_store(paths)?;

    if let Some(existing) = store.sessions.get(&session_id) {
        ensure_scope_allowed(&existing.scope, allowed_scopes)?;
        if !existing.scope.eq_ignore_ascii_case(&scope) {
            bail!(
                "drift session '{}' belongs to scope '{}' and cannot be overwritten from scope '{}'",
                session_id,
                existing.scope,
                scope
            );
        }
    } else if store.sessions.len() >= MAX_SESSIONS {
        evict_oldest_session(&mut store);
    }

    let session = DriftSession::new(&session_id, anchor, config)?;
    store.sessions.insert(session_id.clone(), session.clone());
    save_store(paths, &store)?;

    Ok(session)
}

/// Evaluate a conversation turn against a persisted drift session, persist updated sliding
/// window & streak atomically, and return the tiered bilingual `DriftEvaluation`.
pub fn evaluate_turn_scoped(
    paths: &StorePaths,
    session_id: &str,
    role: TurnRole,
    turn_text: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<DriftEvaluation> {
    let clean_session = validate_required_ident(session_id, "session_id")?;

    let _guard = acquire_drift_guard_lock(paths)?;
    let mut store = load_store(paths)?;

    let session = store
        .sessions
        .get_mut(&clean_session)
        .ok_or_else(|| anyhow!("drift session '{clean_session}' not found"))?;
    ensure_scope_allowed(&session.scope, allowed_scopes)?;

    let eval = session.evaluate_turn(role, turn_text)?;
    save_store(paths, &store)?;
    Ok(eval)
}

/// Read-only fail-closed scoped lookup of a persisted `DriftSession`.
pub fn get_drift_session_scoped(
    paths: &StorePaths,
    session_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<DriftSession>> {
    let clean_session = validate_required_ident(session_id, "session_id")?;
    let store = load_store(paths)?;
    let Some(session) = store.sessions.get(&clean_session) else {
        return Ok(None);
    };
    ensure_scope_allowed(&session.scope, allowed_scopes)?;
    Ok(Some(session.clone()))
}

/// Read-only fail-closed scoped listing of all drift sessions in deterministic sorted order.
pub fn list_drift_sessions_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<DriftSession>> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;
    let sessions = store
        .sessions
        .into_values()
        .filter(|s| {
            effective_scopes
                .as_deref()
                .is_none_or(|allowed| allowed.iter().any(|sc| s.scope.eq_ignore_ascii_case(sc)))
        })
        .collect();
    Ok(sessions)
}

/// Reset the sliding window and consecutive tangent streak on a persisted drift session while
/// keeping its `TopicAnchor` intact (e.g. after completing a checkpoint & return).
pub fn reset_drift_session_scoped(
    paths: &StorePaths,
    session_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<DriftSession> {
    let clean_session = validate_required_ident(session_id, "session_id")?;

    let _guard = acquire_drift_guard_lock(paths)?;
    let mut store = load_store(paths)?;
    let session = store
        .sessions
        .get_mut(&clean_session)
        .ok_or_else(|| anyhow!("drift session '{clean_session}' not found"))?;
    ensure_scope_allowed(&session.scope, allowed_scopes)?;

    session.consecutive_tangent_streak = 0;
    session.window.clear();
    session.updated_at = Utc::now().to_rfc3339();
    let cloned = session.clone();
    save_store(paths, &store)?;
    Ok(cloned)
}

// ============================================================================
// Bilingual Normalization, Sub-Question Suppression & Directives
// ============================================================================

fn build_anchor_corpus(title: &str, summary: &str, keywords: &[String]) -> String {
    let mut corpus = String::with_capacity(title.len() + summary.len() + keywords.len() * 16 + 16);
    corpus.push_str(title);
    if !summary.is_empty() {
        corpus.push(' ');
        corpus.push_str(summary);
    }
    for kw in keywords {
        corpus.push(' ');
        corpus.push_str(kw);
    }
    corpus
}

fn normalize_text(raw: &str) -> String {
    raw.trim()
        .chars()
        .filter(|ch| !matches!(ch, '\u{200B}'..='\u{200D}' | '\u{FEFF}'))
        .collect::<String>()
        .nfc()
        .collect::<String>()
        .to_lowercase()
}

/// Deterministic EN+TH token/stem extraction filtering English stopwords and applying
/// lightweight suffix stemming so inflections (`migrating`/`migration`, `queries`/`query`) match.
pub fn extract_normalized_stems(text: &str) -> Vec<String> {
    let norm = normalize_text(text);
    let mut stems = BTreeSet::new();
    for tok in tokenize(&norm) {
        if tok.chars().count() < 2 {
            continue;
        }
        if is_en_stopword(&tok) {
            continue;
        }
        let stem = light_en_stem(&tok);
        if stem.chars().count() >= 2 && !is_en_stopword(&stem) {
            stems.insert(stem);
        }
    }
    stems.into_iter().collect()
}

fn light_en_stem(tok: &str) -> String {
    if !tok.is_ascii() || tok.len() < 4 {
        return tok.to_string();
    }
    if let Some(base) = tok.strip_suffix("ies") {
        if base.len() >= 3 {
            return format!("{base}y");
        }
    }
    for suffix in ["ation", "tions", "ments", "ment", "tion", "ing", "ied", "ed", "es", "ly", "s"] {
        if let Some(base) = tok.strip_suffix(suffix) {
            if base.len() >= 4 {
                return base.to_string();
            }
        }
    }
    tok.to_string()
}

fn is_en_stopword(tok: &str) -> bool {
    matches!(
        tok,
        "the"
            | "and"
            | "for"
            | "with"
            | "from"
            | "that"
            | "this"
            | "into"
            | "onto"
            | "about"
            | "what"
            | "when"
            | "where"
            | "which"
            | "who"
            | "how"
            | "why"
            | "can"
            | "could"
            | "would"
            | "should"
            | "will"
            | "shall"
            | "have"
            | "has"
            | "had"
            | "are"
            | "was"
            | "were"
            | "been"
            | "being"
            | "you"
            | "your"
            | "our"
            | "their"
            | "they"
            | "them"
            | "also"
            | "just"
            | "very"
            | "more"
            | "some"
            | "any"
            | "please"
            | "thanks"
            | "okay"
            | "let"
            | "lets"
    )
}

fn contains_keyword_match(norm_text: &str, turn_stems: &BTreeSet<String>, norm_kw: &str) -> bool {
    if has_thai_script(norm_kw) {
        return norm_text.contains(norm_kw);
    }
    if norm_kw.contains(' ') {
        if norm_text.contains(norm_kw) {
            return true;
        }
        let parts: Vec<String> = extract_normalized_stems(norm_kw);
        return !parts.is_empty() && parts.iter().all(|p| turn_stems.contains(p));
    }
    let stem = light_en_stem(norm_kw);
    turn_stems.contains(&stem) || turn_stems.contains(norm_kw)
}

fn contains_explicit_tangent_cue(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const EN_CUES: [&str; 12] = [
        "by the way",
        "btw",
        "off topic",
        "off-topic",
        "side question",
        "unrelated",
        "different topic",
        "completely different",
        "changing the subject",
        "change the subject",
        "quick tangent",
        "random question",
    ];
    const TH_CUES: [&str; 9] = [
        "นอกเรื่อง",
        "ขอถามเรื่องอื่น",
        "คนละเรื่อง",
        "อีกเรื่องนึง",
        "อีกเรื่องหนึ่ง",
        "เปลี่ยนเรื่อง",
        "พักเรื่องนี้ก่อน",
        "ถามเรื่องอื่นหน่อย",
        "เรื่องอื่นแป๊บ",
    ];
    EN_CUES.iter().any(|c| lower.contains(c)) || TH_CUES.iter().any(|c| message.contains(c))
}

fn contains_explicit_return_cue(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const EN_CUES: [&str; 10] = [
        "back to",
        "return to",
        "resume",
        "pullback",
        "pull back",
        "continue where",
        "main goal",
        "original goal",
        "where were we",
        "go back to",
    ];
    const TH_CUES: [&str; 8] = [
        "กลับไปเรื่องเดิม",
        "กลับมาทำต่อ",
        "ทำต่อจากเดิม",
        "สานต่อ",
        "กลับไปงานหลัก",
        "กลับไปเป้าหมายหลัก",
        "เมื่อกี้ถึงไหน",
        "กลับมาเรื่อง",
    ];
    EN_CUES.iter().any(|c| lower.contains(c)) || TH_CUES.iter().any(|c| message.contains(c))
}

fn detect_engineering_subquestion_signal(
    raw_text: &str,
    norm_text: &str,
    turn_stems: &BTreeSet<String>,
    turn_concepts: &BTreeSet<String>,
) -> Option<&'static str> {
    // Canonical cross-lingual concepts strongly tied to legitimate engineering sub-questions.
    for (concept, label) in [
        ("xl:test", "testing"),
        ("xl:bug", "debugging/error"),
        ("xl:build", "build/compile"),
        ("xl:dependency", "dependency"),
        ("xl:quality", "lint/review"),
        ("xl:crash", "crash/failure"),
        ("xl:timeout", "timeout/error"),
        ("xl:config", "configuration"),
    ] {
        if turn_concepts.contains(concept) {
            return Some(label);
        }
    }

    const EN_SUBQUESTION_STEMS: [(&str, &str); 19] = [
        ("test", "testing"),
        ("assert", "testing"),
        ("mock", "testing"),
        ("fixture", "testing"),
        ("error", "debugging/error"),
        ("fail", "debugging/error"),
        ("panic", "debugging/error"),
        ("traceback", "debugging/error"),
        ("stacktrace", "debugging/error"),
        ("borrow", "compiler/error"),
        ("lifetime", "compiler/error"),
        ("compil", "build/compile"),
        ("cargo", "build/compile"),
        ("clippy", "lint/review"),
        ("warning", "lint/review"),
        ("dependenc", "dependency"),
        ("crate", "dependency"),
        ("import", "dependency"),
        ("stderr", "debugging/error"),
    ];
    for (needle, label) in EN_SUBQUESTION_STEMS {
        if turn_stems.iter().any(|s| s == needle || s.starts_with(needle)) {
            return Some(label);
        }
    }

    const TH_SUBQUESTION_PHRASES: [(&str, &str); 10] = [
        ("รันไม่ผ่าน", "testing/build"),
        ("ติด error", "debugging/error"),
        ("เออเรอร์", "debugging/error"),
        ("พัง", "debugging/error"),
        ("คอมไพล์ไม่ผ่าน", "build/compile"),
        ("ชุดทดสอบ", "testing"),
        ("ไลบรารี", "dependency"),
        ("แพ็กเกจ", "dependency"),
        ("ต้องแก้ตรงไหน", "debugging/error"),
        ("เช็กโค้ด", "lint/review"),
    ];
    for (phrase, label) in TH_SUBQUESTION_PHRASES {
        if norm_text.contains(phrase) || raw_text.contains(phrase) {
            return Some(label);
        }
    }

    None
}

fn is_technical_stem(stem: &str) -> bool {
    const TECH_HINTS: [&str; 24] = [
        "rust", "code", "api", "sql", "db", "databas", "cach", "auth", "token", "server",
        "client", "graph", "rag", "bm25", "vector", "migrat", "schema", "deploy", "test",
        "build", "latenc", "perform", "async", "lock",
    ];
    TECH_HINTS.iter().any(|h| stem.starts_with(h))
}

fn is_short_contextual_followup(
    raw_text: &str,
    norm_text: &str,
    turn_stems: &BTreeSet<String>,
) -> bool {
    let char_len = raw_text.trim().chars().count();
    if char_len > 90 || turn_stems.len() > 6 {
        return false;
    }
    const EN_FOLLOWUPS: [&str; 12] = [
        "why?",
        "how?",
        "which file",
        "which line",
        "what about that",
        "show me",
        "can you explain",
        "what does that mean",
        "example?",
        "same error",
        "that one",
        "next step",
    ];
    const TH_FOLLOWUPS: [&str; 9] = [
        "ทำไม",
        "ยังไง",
        "ไฟล์ไหน",
        "บรรทัดไหน",
        "ขอดูตัวอย่าง",
        "อธิบายเพิ่ม",
        "หมายความว่าไง",
        "ขั้นต่อไป",
        "อันนี้",
    ];
    EN_FOLLOWUPS.iter().any(|p| norm_text.contains(p))
        || TH_FOLLOWUPS.iter().any(|p| raw_text.contains(p))
}

fn build_suggested_next_steps(anchor: &TopicAnchor) -> (String, String) {
    if let Some(hint) = anchor.next_step_hint.as_deref() {
        let en = format!("Resume '{}': {hint}", anchor.goal_title);
        let th = format!("กลับมาสานต่อ '{}': {hint}", anchor.goal_title);
        return (en, th);
    }

    let focus_terms: Vec<&str> = anchor
        .anchor_keywords
        .iter()
        .take(3)
        .map(String::as_str)
        .collect();
    if focus_terms.is_empty() {
        (
            format!("Return to primary goal '{}' and complete the next pending step.", anchor.goal_title),
            format!("กลับไปที่เป้าหมายหลัก '{}' และทำขั้นตอนที่ค้างอยู่ต่อ", anchor.goal_title),
        )
    } else {
        let joined = focus_terms.join(", ");
        (
            format!(
                "Return to primary goal '{}' focusing on [{joined}].",
                anchor.goal_title
            ),
            format!(
                "กลับไปที่เป้าหมายหลัก '{}' โดยโฟกัสที่ [{joined}]",
                anchor.goal_title
            ),
        )
    }
}

fn build_bilingual_pullback_messages(
    tier: PullbackTier,
    anchor: &TopicAnchor,
    alignment_score: f64,
    streak: usize,
    next_step_en: &str,
    next_step_th: &str,
) -> (String, String) {
    let pct = (alignment_score * 100.0).round();
    match tier {
        PullbackTier::OnTrack => (
            format!(
                "On track with primary goal '{}' (alignment={pct:.0}%). Continue current focus.",
                anchor.goal_title
            ),
            format!(
                "ยังอยู่ในเป้าหมายหลัก '{}' (ความสอดคล้อง {pct:.0}%) สามารถดำเนินการต่อได้",
                anchor.goal_title
            ),
        ),
        PullbackTier::SoftNudge => (
            format!(
                "[Soft Nudge] Slight drift detected from '{}' (alignment={pct:.0}%, tangent streak={streak}). Once this brief point is resolved, {next_step_en}",
                anchor.goal_title
            ),
            format!(
                "[เตือนเบาๆ] เริ่มออกนอกประเด็นจากเป้าหมายหลัก '{}' (ความสอดคล้อง {pct:.0}%, ออกนอกเรื่องต่อเนื่อง {streak} รอบ) เมื่อจบประเด็นย่อยนี้แล้ว แนะนำให้{next_step_th}",
                anchor.goal_title
            ),
        ),
        PullbackTier::FirmRedirect => (
            format!(
                "[Firm Redirect] Sustained drift away from '{}' (alignment={pct:.0}%, tangent streak={streak}). Wrap up this tangent now and redirect: {next_step_en}",
                anchor.goal_title
            ),
            format!(
                "[ดึงกลับอย่างชัดเจน] ออกนอกประเด็นจาก '{}' ต่อเนื่อง {streak} รอบแล้ว (ความสอดคล้อง {pct:.0}%) ควรสรุปประเด็นแทรกและกลับมาทันที: {next_step_th}",
                anchor.goal_title
            ),
        ),
        PullbackTier::CheckpointAndReturn => (
            format!(
                "[Checkpoint & Return] Extended off-topic drift from '{}' (alignment={pct:.0}%, tangent streak={streak}). Checkpoint or spin off this side-topic into a separate task and immediately return: {next_step_en}",
                anchor.goal_title
            ),
            format!(
                "[บันทึกจุดพักและดึงกลับทันที] ออกนอกประเด็นจาก '{}' ต่อเนื่อง {streak} รอบแล้ว (ความสอดคล้อง {pct:.0}%) กรุณาบันทึก checkpoint หรือแยกหัวข้อแทรกนี้เป็นงานใหม่ แล้วกลับมาสานต่อทันที: {next_step_th}",
                anchor.goal_title
            ),
        ),
    }
}

// ============================================================================
// Validation, Locking & Atomic Persistence
// ============================================================================

fn round_score(val: f64) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    (val * 10_000.0).round() / 10_000.0
}

fn ensure_scope_allowed(scope: &str, allowed_scopes: Option<&[String]>) -> Result<()> {
    if let Some(allowed) = allowed_scopes {
        narrow_scopes(Some(scope), Some(allowed))?;
    }
    Ok(())
}

fn validate_scope(raw: Option<&str>) -> Result<String> {
    let s = raw.map(str::trim).unwrap_or("");
    if s.is_empty() {
        return Ok(DEFAULT_SCOPE.to_string());
    }
    if s.contains('\0') {
        bail!("scope must not contain NUL bytes");
    }
    if s.chars().count() > MAX_SCOPE_CHARS {
        bail!("scope exceeds maximum length of {MAX_SCOPE_CHARS} characters");
    }
    Ok(redact_secrets(s).0)
}

fn validate_required_ident(raw: &str, field: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("{field} must not be empty");
    }
    if s.contains('\0') {
        bail!("{field} must not contain NUL bytes");
    }
    if s.chars().count() > MAX_ID_CHARS {
        bail!("{field} exceeds maximum length of {MAX_ID_CHARS} characters");
    }
    Ok(redact_secrets(s).0)
}

fn validate_and_redact_text(raw: &str, field: &str, max_bytes: usize) -> Result<String> {
    if raw.contains('\0') {
        bail!("{field} must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("{field} must not be empty");
    }
    if trimmed.len() > max_bytes {
        bail!("{field} exceeds maximum size of {max_bytes} bytes");
    }
    Ok(redact_secrets(trimmed).0)
}

fn validate_keywords(raw_list: &[String], field: &str) -> Result<Vec<String>> {
    if raw_list.len() > MAX_KEYWORDS {
        bail!("{field} exceeds maximum of {MAX_KEYWORDS} entries");
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in raw_list {
        if raw.contains('\0') {
            bail!("{field} entry must not contain NUL bytes");
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cleaned = truncate_chars(&redact_secrets(trimmed).0, MAX_KEYWORD_CHARS);
        let key = normalize_text(&cleaned);
        if !key.is_empty() && seen.insert(key) {
            out.push(cleaned);
        }
    }
    out.sort();
    Ok(out)
}

fn evict_oldest_session(store: &mut DriftGuardStore) {
    if let Some(oldest_key) = store
        .sessions
        .iter()
        .min_by(|(_, a), (_, b)| {
            a.updated_at
                .cmp(&b.updated_at)
                .then_with(|| a.session_id.cmp(&b.session_id))
        })
        .map(|(k, _)| k.clone())
    {
        store.sessions.remove(&oldest_key);
    }
}

fn acquire_drift_guard_lock(paths: &StorePaths) -> Result<DriftGuardWriteGuard> {
    let in_process = DRIFT_GUARD_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain)
        .with_context(|| format!("failed to create brain dir {}", paths.brain.display()))?;
    let lock_path = paths.brain.join(DRIFT_GUARD_LOCK_FILE_NAME);
    let start = Instant::now();

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let _ = writeln!(f, "pid={}", std::process::id());
                return Ok(DriftGuardWriteGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_stale(&lock_path) {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() >= StdDuration::from_millis(DRIFT_GUARD_LOCK_TIMEOUT_MS) {
                    bail!(
                        "timed out waiting for drift guard lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(DRIFT_GUARD_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire drift guard lock {}", lock_path.display())
                });
            }
        }
    }
}

fn is_lock_stale(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(modified)
        .map(|age| age.as_secs() >= DRIFT_GUARD_LOCK_STALE_SECS)
        .unwrap_or(false)
}

fn load_store(paths: &StorePaths) -> Result<DriftGuardStore> {
    let path = drift_guard_path(paths);
    if !path.is_file() {
        return Ok(DriftGuardStore::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat drift guard store {}", path.display()))?;
    if meta.len() > MAX_DRIFT_GUARD_FILE_BYTES {
        bail!(
            "drift guard store {} exceeds safety ceiling of {} bytes",
            path.display(),
            MAX_DRIFT_GUARD_FILE_BYTES
        );
    }
    let mut raw = String::new();
    File::open(&path)
        .with_context(|| format!("failed to open drift guard store {}", path.display()))?
        .take(MAX_DRIFT_GUARD_FILE_BYTES + 1)
        .read_to_string(&mut raw)
        .with_context(|| format!("failed to read drift guard store {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(DriftGuardStore::default());
    }
    let store: DriftGuardStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse drift guard store {}", path.display()))?;
    Ok(store)
}

fn save_store(paths: &StorePaths, store: &DriftGuardStore) -> Result<()> {
    let path = drift_guard_path(paths);
    let json = serde_json::to_string_pretty(store)
        .context("failed to serialize drift guard store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist drift guard store {}", path.display()))?;
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    fn sample_anchor() -> TopicAnchor {
        TopicAnchor::build(
            "anc-db-latency",
            "eng",
            "Optimize PostgreSQL database query latency",
            Some("Reduce p95 response time via connection pooling and SQL index tuning"),
            &[
                "postgres".into(),
                "database".into(),
                "latency".into(),
                "connection pool".into(),
            ],
            &["pgbouncer".into(), "benchmark".into(), "timeout".into()],
            Some("Run p95 SQL benchmark with updated pool size"),
        )
        .expect("anchor")
    }

    #[test]
    fn unit_crosslingual_en_th_turn_stays_on_track() {
        let mut session = DriftSession::new("sess-xl", sample_anchor(), DriftGuardConfig::default())
            .expect("session");

        let th_turn = session
            .evaluate_turn(
                TurnRole::User,
                "เราควรปรับพูลการเชื่อมต่อของฐานข้อมูลเพื่อลดความหน่วงยังไงดีครับ",
            )
            .expect("eval");

        assert_eq!(th_turn.tier, PullbackTier::OnTrack);
        assert_eq!(th_turn.consecutive_tangent_streak, 0);
        assert!(
            th_turn.crosslingual_overlap >= 0.60,
            "expected strong EN<->TH overlap, got {}",
            th_turn.crosslingual_overlap
        );
        assert!(th_turn.matched_concepts.contains(&"xl:database".to_string()));
        assert!(th_turn.matched_concepts.contains(&"xl:latency".to_string()));
        assert!(th_turn.suggested_next_step.contains("กลับมาสานต่อ"));
    }

    #[test]
    fn unit_multi_turn_tangent_escalates_through_all_four_tiers() {
        let mut session = DriftSession::new("sess-esc", sample_anchor(), DriftGuardConfig::default())
            .expect("session");

        let t0 = session
            .evaluate_turn(
                TurnRole::User,
                "Let's inspect the PostgreSQL database query latency metrics first.",
            )
            .unwrap();
        assert_eq!(t0.tier, PullbackTier::OnTrack);
        assert_eq!(t0.consecutive_tangent_streak, 0);

        let t1 = session
            .evaluate_turn(
                TurnRole::User,
                "What should I cook for dinner tonight? Maybe spicy basil pork?",
            )
            .unwrap();
        assert_eq!(t1.tier, PullbackTier::SoftNudge);
        assert_eq!(t1.consecutive_tangent_streak, 1);
        assert!(t1.drift_velocity < 0.0, "expected negative velocity on drift");
        assert!(t1.pullback_message_en.contains("Soft Nudge"));
        assert!(t1.pullback_message_th.contains("เตือนเบาๆ"));

        let t2 = session
            .evaluate_turn(
                TurnRole::User,
                "Also recommend a quiet beach resort in Krabi for next weekend.",
            )
            .unwrap();
        assert_eq!(t2.tier, PullbackTier::FirmRedirect);
        assert_eq!(t2.consecutive_tangent_streak, 2);
        assert!(t2.pullback_message_en.contains("Firm Redirect"));
        assert!(t2.pullback_message_th.contains("ดึงกลับอย่างชัดเจน"));

        let t3 = session
            .evaluate_turn(
                TurnRole::User,
                "Which comedy movie won the audience award last summer?",
            )
            .unwrap();
        assert_eq!(t3.tier, PullbackTier::CheckpointAndReturn);
        assert_eq!(t3.consecutive_tangent_streak, 3);
        assert!(t3.pullback_message_en.contains("Checkpoint & Return"));
        assert!(t3.pullback_message_th.contains("บันทึกจุดพักและดึงกลับทันที"));

        let t4 = session
            .evaluate_turn(
                TurnRole::User,
                "Okay, back to the database latency optimization — let's tune the connection pool.",
            )
            .unwrap();
        assert_eq!(t4.tier, PullbackTier::OnTrack);
        assert_eq!(t4.consecutive_tangent_streak, 0);
        assert!(t4.drift_velocity > 0.0, "expected positive velocity on return");
    }

    #[test]
    fn unit_legitimate_subquestion_suppressed_without_false_alarm() {
        let mut session = DriftSession::new("sess-sub", sample_anchor(), DriftGuardConfig::default())
            .expect("session");

        let t0 = session
            .evaluate_turn(
                TurnRole::User,
                "Checking postgres connection pool behavior under load.",
            )
            .unwrap();
        assert_eq!(t0.tier, PullbackTier::OnTrack);

        // Asking about a failing test / dependency error has zero literal overlap with "postgres"
        // but is a legitimate engineering sub-question.
        let t1 = session
            .evaluate_turn(
                TurnRole::User,
                "Wait, why did cargo test fail with a missing crate dependency error?",
            )
            .unwrap();
        assert_eq!(t1.tier, PullbackTier::OnTrack);
        assert!(t1.subquestion_suppressed);
        assert_eq!(t1.consecutive_tangent_streak, 0);

        // Thai legitimate sub-question as well.
        let t2 = session
            .evaluate_turn(
                TurnRole::User,
                "รันชุดทดสอบแล้วติดข้อผิดพลาดเรื่องไลบรารี ต้องแก้ตรงไหนครับ",
            )
            .unwrap();
        assert_eq!(t2.tier, PullbackTier::OnTrack);
        assert!(t2.subquestion_suppressed);
        assert_eq!(t2.consecutive_tangent_streak, 0);
    }
}
