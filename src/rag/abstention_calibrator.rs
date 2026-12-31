//! Phase 66: Pure-Rust Calibrated Abstention & Uncertainty Quantification.
//!
//! Deterministically computes retrieval confidence (`0.0..=1.0`) and emits a
//! calibrated [`AbstentionDecision`] (`Answer`, `PartialWithCaveat`, or `Abstain`)
//! from six orthogonal signals:
//! 1. Top-1 retrieval score
//! 2. Top-1 / Top-2 rank margin
//! 3. Normalized Shannon entropy of top-K scores
//! 4. Query facet coverage ratio
//! 5. Optional Phase 65 claim grounding ratio ([`GroundingScorecard::grounded_ratio`])
//! 6. Active unresolved contradiction count penalty
//!
//! Completely safe against empty hits, `NaN`/`Inf`/negative scores, and zero-division,
//! with secret redaction via [`crate::redact::redact_secrets`], fail-closed scope
//! enforcement via [`crate::brain::tokens::narrow_scopes`], and bilingual EN+TH
//! explanations and recommended next retrieval actions.

use crate::brain::tokens::narrow_scopes;
use crate::rag::claim_grounder::GroundingScorecard;
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};

/// Default minimum confidence required to emit [`AbstentionDecision::Answer`].
pub const DEFAULT_ANSWER_THRESHOLD: f64 = 0.70;

/// Default minimum confidence required to emit [`AbstentionDecision::PartialWithCaveat`].
pub const DEFAULT_PARTIAL_THRESHOLD: f64 = 0.40;

/// Default minimum top-1 score required for an uncaveated `Answer`.
pub const DEFAULT_MIN_TOP1_FOR_ANSWER: f64 = 0.50;

/// Default minimum facet coverage ratio required for an uncaveated `Answer`.
pub const DEFAULT_MIN_FACET_FOR_ANSWER: f64 = 0.55;

/// Default minimum Phase 65 grounding ratio required for an uncaveated `Answer`.
pub const DEFAULT_MIN_GROUNDING_FOR_ANSWER: f64 = 0.75;

/// Hard grounding floor below which an answer must abstain to prevent hallucination.
pub const DEFAULT_MIN_GROUNDING_FLOOR: f64 = 0.35;

/// Default active contradiction count that forces immediate abstention.
pub const DEFAULT_SEVERE_CONTRADICTION_THRESHOLD: usize = 3;

/// Default confidence penalty applied per active contradiction.
pub const DEFAULT_CONTRADICTION_PENALTY_PER_ITEM: f64 = 0.15;

/// Default cap on total contradiction confidence penalty.
pub const DEFAULT_MAX_CONTRADICTION_PENALTY: f64 = 0.55;

/// Calibrated decision emitted by the Phase 66 abstention gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AbstentionDecision {
    /// Evidence is strong, focused, and consistent enough to answer directly.
    Answer,
    /// Evidence is partial or moderately uncertain; answer with explicit caveats.
    PartialWithCaveat,
    /// Evidence is insufficient, ambiguous, ungrounded, or severely contradicted; abstain.
    Abstain,
}

/// Deterministic next retrieval/verification action recommended for the agent loop.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NextRetrievalAction {
    /// Evidence is sufficient; proceed with direct grounded synthesis.
    ProceedWithAnswer,
    /// Synthesize covered facets while explicitly stating uncertainty caveats.
    AnswerWithCaveat,
    /// Broaden query terms (bilingual synonyms / missing facets) and re-retrieve.
    ExpandQueryAndRetry,
    /// Surface and resolve active belief/evidence contradictions before answering.
    ResolveContradictions,
    /// Re-verify or re-ground candidate claims against narrower evidence spans.
    VerifyAndRegroundClaims,
    /// Ask the caller/user for clarification or narrower scope constraints.
    RequestClarification,
}

/// Input signals for deterministic multi-factor abstention calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbstentionInput {
    /// Optional query string (redacted if referenced in diagnostics).
    #[serde(default)]
    pub query: Option<String>,
    /// Top-K retrieval scores (unsanitized; `NaN`, `Inf`, negative, or unsorted safely handled).
    #[serde(default)]
    pub hit_scores: Vec<f64>,
    /// Query facet coverage ratio in `0.0..=1.0`.
    pub facet_coverage_ratio: f64,
    /// Optional Phase 65 grounding ratio in `0.0..=1.0`.
    #[serde(default)]
    pub grounding_ratio: Option<f64>,
    /// Count of active unresolved contradictions detected across retrieved evidence/beliefs.
    #[serde(default)]
    pub active_contradiction_count: usize,
    /// Optional requested scope checked fail-closed by [`calibrate_abstention_scoped`].
    #[serde(default)]
    pub requested_scope: Option<String>,
}

impl Default for AbstentionInput {
    fn default() -> Self {
        Self {
            query: None,
            hit_scores: Vec::new(),
            facet_coverage_ratio: 0.0,
            grounding_ratio: None,
            active_contradiction_count: 0,
            requested_scope: None,
        }
    }
}

impl AbstentionInput {
    /// Constructs an [`AbstentionInput`] with safely computed facet coverage from
    /// integer counts (`covered_facets / total_facets`, returning `0.0` if `total_facets == 0`).
    pub fn from_facet_counts(
        hit_scores: Vec<f64>,
        covered_facets: usize,
        total_facets: usize,
    ) -> Self {
        let ratio = if total_facets == 0 {
            0.0
        } else {
            (covered_facets.min(total_facets) as f64 / total_facets as f64).clamp(0.0, 1.0)
        };
        Self {
            hit_scores,
            facet_coverage_ratio: ratio,
            ..Self::default()
        }
    }

    /// Attaches a Phase 65 [`GroundingScorecard`] ratio to this calibration input.
    pub fn with_grounding_scorecard(mut self, scorecard: &GroundingScorecard) -> Self {
        self.grounding_ratio = Some(scorecard.grounded_ratio);
        self
    }

    /// Sets the active contradiction count on this input.
    pub fn with_contradictions(mut self, count: usize) -> Self {
        self.active_contradiction_count = count;
        self
    }

    /// Sets an optional query string on this input.
    pub fn with_query(mut self, query: impl Into<String>) -> Self {
        self.query = Some(query.into());
        self
    }
}

/// Configurable thresholds and penalties for Phase 66 calibration.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbstentionCalibrationConfig {
    pub answer_threshold: f64,
    pub partial_threshold: f64,
    pub min_top1_for_answer: f64,
    pub min_facet_for_answer: f64,
    pub min_grounding_for_answer: f64,
    pub min_grounding_floor: f64,
    pub max_contradictions_for_answer: usize,
    pub severe_contradiction_threshold: usize,
    pub contradiction_penalty_per_item: f64,
    pub max_contradiction_penalty: f64,
}

impl Default for AbstentionCalibrationConfig {
    fn default() -> Self {
        Self {
            answer_threshold: DEFAULT_ANSWER_THRESHOLD,
            partial_threshold: DEFAULT_PARTIAL_THRESHOLD,
            min_top1_for_answer: DEFAULT_MIN_TOP1_FOR_ANSWER,
            min_facet_for_answer: DEFAULT_MIN_FACET_FOR_ANSWER,
            min_grounding_for_answer: DEFAULT_MIN_GROUNDING_FOR_ANSWER,
            min_grounding_floor: DEFAULT_MIN_GROUNDING_FLOOR,
            max_contradictions_for_answer: 0,
            severe_contradiction_threshold: DEFAULT_SEVERE_CONTRADICTION_THRESHOLD,
            contradiction_penalty_per_item: DEFAULT_CONTRADICTION_PENALTY_PER_ITEM,
            max_contradiction_penalty: DEFAULT_MAX_CONTRADICTION_PENALTY,
        }
    }
}

impl AbstentionCalibrationConfig {
    fn sanitized(&self) -> Self {
        let partial = sanitize_unit_or(self.partial_threshold, DEFAULT_PARTIAL_THRESHOLD);
        let answer = sanitize_unit_or(self.answer_threshold, DEFAULT_ANSWER_THRESHOLD).max(partial);
        let min_top1 = sanitize_unit_or(self.min_top1_for_answer, DEFAULT_MIN_TOP1_FOR_ANSWER);
        let min_facet = sanitize_unit_or(self.min_facet_for_answer, DEFAULT_MIN_FACET_FOR_ANSWER);
        let min_ground_floor =
            sanitize_unit_or(self.min_grounding_floor, DEFAULT_MIN_GROUNDING_FLOOR);
        let min_ground_ans = sanitize_unit_or(
            self.min_grounding_for_answer,
            DEFAULT_MIN_GROUNDING_FOR_ANSWER,
        )
        .max(min_ground_floor);
        let penalty_per_item = sanitize_unit_or(
            self.contradiction_penalty_per_item,
            DEFAULT_CONTRADICTION_PENALTY_PER_ITEM,
        );
        let max_penalty = sanitize_unit_or(
            self.max_contradiction_penalty,
            DEFAULT_MAX_CONTRADICTION_PENALTY,
        );
        let severe = self
            .severe_contradiction_threshold
            .max(self.max_contradictions_for_answer.saturating_add(1));

        Self {
            answer_threshold: answer,
            partial_threshold: partial,
            min_top1_for_answer: min_top1,
            min_facet_for_answer: min_facet,
            min_grounding_for_answer: min_ground_ans,
            min_grounding_floor: min_ground_floor,
            max_contradictions_for_answer: self.max_contradictions_for_answer,
            severe_contradiction_threshold: severe,
            contradiction_penalty_per_item: penalty_per_item,
            max_contradiction_penalty: max_penalty,
        }
    }
}

/// Detailed factor-by-factor uncertainty and confidence breakdown.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct UncertaintyBreakdown {
    /// Sanitized top-1 retrieval score in `0.0..=1.0`.
    pub top1_score: f64,
    /// Sanitized top-2 retrieval score in `0.0..=1.0` (`0.0` when fewer than 2 valid hits).
    pub top2_score: f64,
    /// Non-negative rank margin `max(top1_score - top2_score, 0.0)` in `0.0..=1.0`.
    pub top1_top2_margin: f64,
    /// Normalized Shannon entropy of top-K scores in `0.0..=1.0` (`0.0` = sharp, `1.0` = flat/empty).
    pub normalized_entropy: f64,
    /// Entropy-derived focus certainty (`1.0 - normalized_entropy`) in `0.0..=1.0`.
    pub entropy_certainty: f64,
    /// Sanitized query facet coverage ratio in `0.0..=1.0`.
    pub facet_coverage_ratio: f64,
    /// Optional sanitized Phase 65 grounding ratio in `0.0..=1.0`.
    pub grounding_ratio: Option<f64>,
    /// Active unresolved contradiction count.
    pub active_contradiction_count: usize,
    /// Confidence penalty applied due to contradictions in `0.0..=max_contradiction_penalty`.
    pub contradiction_penalty: f64,
    /// Number of valid finite scores retained after filtering non-finite inputs.
    pub valid_hit_count: usize,
    /// Number of `NaN`/`Inf` scores safely ignored during sanitization.
    pub sanitized_non_finite_count: usize,
    /// Pre-penalty weighted confidence score in `0.0..=1.0`.
    pub base_confidence: f64,
}

/// Deterministic calibrated abstention report emitted by Phase 66.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct AbstentionReport {
    pub decision: AbstentionDecision,
    /// Overall calibrated confidence in `0.0..=1.0`.
    pub confidence: f64,
    pub uncertainty_breakdown: UncertaintyBreakdown,
    pub recommended_action: NextRetrievalAction,
    pub explanation_en: String,
    pub explanation_th: String,
    pub recommended_action_en: String,
    pub recommended_action_th: String,
    pub redacted_secret_count: usize,
}

// ============================================================================
// Public Entrypoints
// ============================================================================

/// Deterministically calibrates retrieval confidence and abstention decision
/// using default [`AbstentionCalibrationConfig`].
pub fn calibrate_abstention(input: &AbstentionInput) -> AbstentionReport {
    calibrate_abstention_with_config(input, &AbstentionCalibrationConfig::default())
}

/// Deterministically calibrates retrieval confidence and abstention decision
/// using custom [`AbstentionCalibrationConfig`].
pub fn calibrate_abstention_with_config(
    input: &AbstentionInput,
    config: &AbstentionCalibrationConfig,
) -> AbstentionReport {
    let cfg = config.sanitized();

    // Redact any secret that might appear inside the optional query field.
    let redacted_secret_count = input
        .query
        .as_deref()
        .map_or(0, |q| redact_secrets(q).1);

    let facet = sanitize_unit_or(input.facet_coverage_ratio, 0.0);
    let grounding = input
        .grounding_ratio
        .map(|g| sanitize_unit_or(g, 0.0));

    // Filter out NaN / Inf and clamp negative finite values to 0.0.
    let mut finite_scores: Vec<f64> = Vec::with_capacity(input.hit_scores.len());
    let mut sanitized_non_finite_count = 0usize;
    for &raw in &input.hit_scores {
        if raw.is_finite() {
            finite_scores.push(raw.max(0.0));
        } else {
            sanitized_non_finite_count += 1;
        }
    }

    // Deterministic descending sort (`total_cmp` handles -0.0 / +0.0 identically).
    finite_scores.sort_by(|a, b| b.total_cmp(a));

    let valid_hit_count = finite_scores.len();
    let max_raw = finite_scores.first().copied().unwrap_or(0.0);

    // If caller passes unnormalized positive scores > 1.0 (e.g. raw BM25),
    // scale proportionally by max_raw so relative margins and entropy stay exact.
    let norm_scores: Vec<f64> = if max_raw > 1.0 {
        finite_scores
            .iter()
            .map(|&s| (s / max_raw).clamp(0.0, 1.0))
            .collect()
    } else {
        finite_scores
            .iter()
            .map(|&s| s.clamp(0.0, 1.0))
            .collect()
    };

    let top1 = norm_scores.first().copied().unwrap_or(0.0);
    let top2 = norm_scores.get(1).copied().unwrap_or(0.0);
    let margin = (top1 - top2).clamp(0.0, 1.0);
    let normalized_entropy = compute_normalized_shannon_entropy(&norm_scores);
    let entropy_certainty = (1.0 - normalized_entropy).clamp(0.0, 1.0);

    let contradiction_penalty = ((input.active_contradiction_count as f64)
        * cfg.contradiction_penalty_per_item)
        .clamp(0.0, cfg.max_contradiction_penalty);

    // Empty or all-zero hits immediately abstain with zero confidence.
    if valid_hit_count == 0 || top1 <= 0.0 {
        let breakdown = UncertaintyBreakdown {
            top1_score: 0.0,
            top2_score: 0.0,
            top1_top2_margin: 0.0,
            normalized_entropy: 1.0,
            entropy_certainty: 0.0,
            facet_coverage_ratio: round4(facet),
            grounding_ratio: grounding.map(round4),
            active_contradiction_count: input.active_contradiction_count,
            contradiction_penalty: round4(contradiction_penalty),
            valid_hit_count,
            sanitized_non_finite_count,
            base_confidence: 0.0,
        };
        let action = if input.active_contradiction_count > 0 {
            NextRetrievalAction::ResolveContradictions
        } else {
            NextRetrievalAction::ExpandQueryAndRetry
        };
        let (explanation_en, explanation_th) =
            build_explanations(AbstentionDecision::Abstain, 0.0, &breakdown, &cfg);
        let (recommended_action_en, recommended_action_th) = describe_next_action(action);
        return AbstentionReport {
            decision: AbstentionDecision::Abstain,
            confidence: 0.0,
            uncertainty_breakdown: breakdown,
            recommended_action: action,
            explanation_en,
            explanation_th,
            recommended_action_en,
            recommended_action_th,
            redacted_secret_count,
        };
    }

    // Scale rank margin and entropy certainty by top-1 strength so weak single
    // hits cannot manufacture false confidence from zero entropy alone.
    let margin_signal = (margin * 2.0).min(1.0) * top1;
    let entropy_signal = entropy_certainty * top1;

    let base_confidence = match grounding {
        Some(g) => (0.26 * top1
            + 0.24 * facet
            + 0.26 * g
            + 0.13 * margin_signal
            + 0.11 * entropy_signal)
            .clamp(0.0, 1.0),
        None => (0.36 * top1 + 0.34 * facet + 0.16 * margin_signal + 0.14 * entropy_signal)
            .clamp(0.0, 1.0),
    };

    let mut calibrated = (base_confidence - contradiction_penalty).clamp(0.0, 1.0);

    // Apply hard safety caps when grounding is severely broken or contradictions are severe.
    if let Some(g) = grounding {
        if g < cfg.min_grounding_floor {
            calibrated = calibrated.min(cfg.min_grounding_floor);
        }
    }
    if input.active_contradiction_count >= cfg.severe_contradiction_threshold {
        calibrated = calibrated.min((cfg.partial_threshold - 0.05).max(0.0));
    }

    let confidence = round4(calibrated);

    let decision = if input.active_contradiction_count >= cfg.severe_contradiction_threshold
        || grounding.is_some_and(|g| g < cfg.min_grounding_floor)
    {
        AbstentionDecision::Abstain
    } else if confidence >= cfg.answer_threshold
        && top1 >= cfg.min_top1_for_answer
        && facet >= cfg.min_facet_for_answer
        && grounding.is_none_or(|g| g >= cfg.min_grounding_for_answer)
        && input.active_contradiction_count <= cfg.max_contradictions_for_answer
    {
        AbstentionDecision::Answer
    } else if confidence >= cfg.partial_threshold {
        AbstentionDecision::PartialWithCaveat
    } else {
        AbstentionDecision::Abstain
    };

    let breakdown = UncertaintyBreakdown {
        top1_score: round4(top1),
        top2_score: round4(top2),
        top1_top2_margin: round4(margin),
        normalized_entropy: round4(normalized_entropy),
        entropy_certainty: round4(entropy_certainty),
        facet_coverage_ratio: round4(facet),
        grounding_ratio: grounding.map(round4),
        active_contradiction_count: input.active_contradiction_count,
        contradiction_penalty: round4(contradiction_penalty),
        valid_hit_count,
        sanitized_non_finite_count,
        base_confidence: round4(base_confidence),
    };

    let recommended_action = choose_next_action(decision, &breakdown, &cfg);
    let (explanation_en, explanation_th) =
        build_explanations(decision, confidence, &breakdown, &cfg);
    let (recommended_action_en, recommended_action_th) = describe_next_action(recommended_action);

    AbstentionReport {
        decision,
        confidence,
        uncertainty_breakdown: breakdown,
        recommended_action,
        explanation_en,
        explanation_th,
        recommended_action_en,
        recommended_action_th,
        redacted_secret_count,
    }
}

/// Fail-closed scoped variant of [`calibrate_abstention_with_config`].
///
/// Validates `input.query` against NUL bytes and checks `input.requested_scope`
/// against `allowed_scopes` using [`narrow_scopes`] before running calibration.
pub fn calibrate_abstention_scoped(
    input: &AbstentionInput,
    allowed_scopes: Option<&[String]>,
    config: Option<&AbstentionCalibrationConfig>,
) -> Result<AbstentionReport> {
    if let Some(q) = input.query.as_deref() {
        if q.contains('\0') {
            bail!("query must not contain NUL bytes");
        }
    }
    let _ = narrow_scopes(input.requested_scope.as_deref(), allowed_scopes)?;
    let cfg = config.cloned().unwrap_or_default();
    Ok(calibrate_abstention_with_config(input, &cfg))
}

// ============================================================================
// Entropy & Action Selection Helpers
// ============================================================================

/// Computes the normalized Shannon entropy `H(p) / ln(K)` in `0.0..=1.0` over
/// non-negative finite scores.
///
/// - Empty or all-zero distributions return `1.0` (maximum uncertainty).
/// - Single positive hit returns `0.0` (no competition among hits).
/// - Identical positive hits return `1.0` (maximum ambiguity across hits).
pub fn compute_normalized_shannon_entropy(scores: &[f64]) -> f64 {
    let clean: Vec<f64> = scores
        .iter()
        .copied()
        .filter(|s| s.is_finite() && *s >= 0.0)
        .collect();
    if clean.is_empty() {
        return 1.0;
    }

    let sum: f64 = clean.iter().sum();
    if !sum.is_finite() || sum <= 0.0 {
        return 1.0;
    }
    if clean.len() == 1 {
        return 0.0;
    }

    let max_entropy = (clean.len() as f64).ln();
    if !max_entropy.is_finite() || max_entropy <= 0.0 {
        return 0.0;
    }

    let mut entropy = 0.0f64;
    for &s in &clean {
        if s > 0.0 {
            let p = s / sum;
            if p > 0.0 && p.is_finite() {
                entropy -= p * p.ln();
            }
        }
    }

    if !entropy.is_finite() {
        return 1.0;
    }
    (entropy / max_entropy).clamp(0.0, 1.0)
}

fn choose_next_action(
    decision: AbstentionDecision,
    b: &UncertaintyBreakdown,
    cfg: &AbstentionCalibrationConfig,
) -> NextRetrievalAction {
    if decision == AbstentionDecision::Answer {
        return NextRetrievalAction::ProceedWithAnswer;
    }
    if b.active_contradiction_count > 0 {
        return NextRetrievalAction::ResolveContradictions;
    }
    if b.grounding_ratio
        .is_some_and(|g| g < cfg.min_grounding_for_answer)
    {
        return NextRetrievalAction::VerifyAndRegroundClaims;
    }
    if b.valid_hit_count == 0
        || b.facet_coverage_ratio < cfg.min_facet_for_answer
        || b.normalized_entropy >= 0.85
    {
        return NextRetrievalAction::ExpandQueryAndRetry;
    }
    if decision == AbstentionDecision::PartialWithCaveat {
        return NextRetrievalAction::AnswerWithCaveat;
    }
    NextRetrievalAction::RequestClarification
}

fn build_explanations(
    decision: AbstentionDecision,
    confidence: f64,
    b: &UncertaintyBreakdown,
    cfg: &AbstentionCalibrationConfig,
) -> (String, String) {
    let grounding_en = match b.grounding_ratio {
        Some(g) => format!(", grounding={g:.2}"),
        None => String::new(),
    };
    let grounding_th = match b.grounding_ratio {
        Some(g) => format!(", การยืนยันข้อกล่าวอ้าง={g:.2}"),
        None => String::new(),
    };

    let mut reasons_en = Vec::new();
    let mut reasons_th = Vec::new();

    if b.valid_hit_count == 0 || b.top1_score <= 0.0 {
        reasons_en.push("no valid supporting retrieval hits");
        reasons_th.push("ไม่พบผลลัพธ์การสืบค้นที่ใช้งานได้");
    } else {
        if b.top1_score < cfg.min_top1_for_answer {
            reasons_en.push("weak top-1 relevance");
            reasons_th.push("คะแนนอันดับ 1 ต่ำ");
        }
        if b.normalized_entropy >= 0.85 && b.valid_hit_count >= 2 {
            reasons_en.push("high score ambiguity across top-K hits");
            reasons_th.push("ความกำกวมของคะแนนในกลุ่ม top-K สูง");
        }
        if b.facet_coverage_ratio < cfg.min_facet_for_answer {
            reasons_en.push("incomplete query facet coverage");
            reasons_th.push("ความครอบคลุมประเด็นคำถามยังไม่ครบถ้วน");
        }
        if b.grounding_ratio
            .is_some_and(|g| g < cfg.min_grounding_for_answer)
        {
            reasons_en.push("insufficient claim-level span grounding");
            reasons_th.push("สัดส่วนข้อกล่าวอ้างที่ยืนยันได้จากหลักฐานต่ำเกินไป");
        }
        if b.active_contradiction_count > 0 {
            reasons_en.push("active unresolved contradictions detected");
            reasons_th.push("พบข้อขัดแย้งที่ยังไม่ได้รับการแก้ไขในหลักฐาน");
        }
    }

    let detail_en = if reasons_en.is_empty() {
        "strong top-1 match, focused ranking, and consistent evidence".to_string()
    } else {
        reasons_en.join("; ")
    };
    let detail_th = if reasons_th.is_empty() {
        "ผลอันดับ 1 ชัดเจน การจัดอันดับไม่กำกวม และหลักฐานสอดคล้องกัน".to_string()
    } else {
        reasons_th.join(" และ")
    };

    let (label_en, label_th) = match decision {
        AbstentionDecision::Answer => ("ANSWER", "ตอบได้ตรง"),
        AbstentionDecision::PartialWithCaveat => ("PARTIAL_WITH_CAVEAT", "ตอบบางส่วนพร้อมคำเตือน"),
        AbstentionDecision::Abstain => ("ABSTAIN", "งดตอบเพื่อป้องกันการแต่งข้อมูล"),
    };

    let explanation_en = format!(
        "Decision {label_en} (confidence={confidence:.2}; top1={:.2}, margin={:.2}, entropy={:.2}, facets={:.2}{grounding_en}, contradictions={}): {detail_en}.",
        b.top1_score,
        b.top1_top2_margin,
        b.normalized_entropy,
        b.facet_coverage_ratio,
        b.active_contradiction_count,
    );

    let explanation_th = format!(
        "ผลการตัดสินใจ: {label_th} (ความมั่นใจ={confidence:.2}; อันดับ1={:.2}, ส่วนต่าง={:.2}, เอนโทรปี={:.2}, ความครอบคลุมประเด็น={:.2}{grounding_th}, ข้อขัดแย้ง={}): {detail_th}",
        b.top1_score,
        b.top1_top2_margin,
        b.normalized_entropy,
        b.facet_coverage_ratio,
        b.active_contradiction_count,
    );

    (explanation_en, explanation_th)
}

fn describe_next_action(action: NextRetrievalAction) -> (String, String) {
    match action {
        NextRetrievalAction::ProceedWithAnswer => (
            "Proceed with direct grounded answer citing verified spans.".to_string(),
            "ดำเนินการสรุปคำตอบโดยตรงพร้อมอ้างอิงตำแหน่งหลักฐานที่ยืนยันแล้ว".to_string(),
        ),
        NextRetrievalAction::AnswerWithCaveat => (
            "Provide a partial answer for covered facets and explicitly state remaining uncertainty caveats.".to_string(),
            "ตอบเฉพาะประเด็นที่มีหลักฐานรองรับพร้อมระบุข้อจำกัดและความไม่แน่นอนอย่างชัดเจน".to_string(),
        ),
        NextRetrievalAction::ExpandQueryAndRetry => (
            "Expand the query with bilingual synonyms or missing facet terms and run a wider hybrid retrieval pass.".to_string(),
            "ขยายคำค้นด้วยคำพ้องความหมายสองภาษาหรือประเด็นที่ขาดหายแล้วสืบค้นซ้ำในวงกว้างขึ้น".to_string(),
        ),
        NextRetrievalAction::ResolveContradictions => (
            "Inspect conflicting memories/chunks and resolve active contradictions before synthesizing a definitive answer.".to_string(),
            "ตรวจสอบความทรงจำหรือหลักฐานที่ขัดแย้งกันและแก้ไขข้อขัดแย้งก่อนสรุปคำตอบสุดท้าย".to_string(),
        ),
        NextRetrievalAction::VerifyAndRegroundClaims => (
            "Re-check ungrounded numbers, versions, or file paths against exact source spans before responding.".to_string(),
            "ตรวจสอบตัวเลข เวอร์ชัน หรือพาธไฟล์ที่ยังไม่ผ่านการยืนยันกับช่วงหลักฐานต้นฉบับก่อนตอบ".to_string(),
        ),
        NextRetrievalAction::RequestClarification => (
            "Abstain and ask the user for clarification, missing context, or a narrower scope.".to_string(),
            "งดตอบและขอข้อมูลเพิ่มเติมหรือขอบเขตที่ชัดเจนขึ้นจากผู้ใช้".to_string(),
        ),
    }
}

#[inline]
fn sanitize_unit_or(value: f64, fallback: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        fallback.clamp(0.0, 1.0)
    }
}

#[inline]
fn round4(val: f64) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    (val * 10_000.0).round() / 10_000.0
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn strong_focused_retrieval_emits_answer() {
        let input = AbstentionInput {
            query: Some("What port does PanyaForge API listen on?".into()),
            hit_scores: vec![0.92, 0.30, 0.15, 0.10],
            facet_coverage_ratio: 1.0,
            grounding_ratio: Some(1.0),
            active_contradiction_count: 0,
            requested_scope: None,
        };
        let report = calibrate_abstention(&input);
        assert_eq!(report.decision, AbstentionDecision::Answer);
        assert!(report.confidence >= 0.80);
        assert_eq!(report.recommended_action, NextRetrievalAction::ProceedWithAnswer);
        assert!(report.explanation_en.contains("ANSWER"));
        assert!(report.explanation_th.contains("ตอบได้ตรง"));
    }

    #[test]
    fn partial_coverage_emits_partial_with_caveat() {
        let input = AbstentionInput {
            query: Some("How is caching and rate limiting configured?".into()),
            hit_scores: vec![0.76, 0.42, 0.25],
            facet_coverage_ratio: 0.50,
            grounding_ratio: Some(0.65),
            active_contradiction_count: 0,
            requested_scope: None,
        };
        let report = calibrate_abstention(&input);
        assert_eq!(report.decision, AbstentionDecision::PartialWithCaveat);
        assert!((0.40..0.75).contains(&report.confidence));
        assert!(report.explanation_en.contains("PARTIAL_WITH_CAVEAT"));
        assert!(report.explanation_th.contains("ตอบบางส่วนพร้อมคำเตือน"));
    }

    #[test]
    fn empty_and_non_finite_scores_abstain_safely() {
        let empty = calibrate_abstention(&AbstentionInput::default());
        assert_eq!(empty.decision, AbstentionDecision::Abstain);
        assert_eq!(empty.confidence, 0.0);
        assert_eq!(empty.uncertainty_breakdown.normalized_entropy, 1.0);
        assert_eq!(empty.uncertainty_breakdown.valid_hit_count, 0);

        let nan_inf = AbstentionInput {
            hit_scores: vec![f64::NAN, f64::INFINITY, f64::NEG_INFINITY, -3.5],
            facet_coverage_ratio: f64::NAN,
            grounding_ratio: Some(f64::INFINITY),
            active_contradiction_count: 0,
            ..AbstentionInput::default()
        };
        let report = calibrate_abstention(&nan_inf);
        assert_eq!(report.decision, AbstentionDecision::Abstain);
        assert!(report.confidence.is_finite());
        assert_eq!(report.confidence, 0.0);
        assert_eq!(report.uncertainty_breakdown.sanitized_non_finite_count, 3);
        assert_eq!(report.uncertainty_breakdown.valid_hit_count, 1);
    }

    #[test]
    fn contradictions_penalize_and_force_abstention_when_severe() {
        let base = AbstentionInput {
            hit_scores: vec![0.90, 0.35, 0.15],
            facet_coverage_ratio: 0.95,
            grounding_ratio: Some(0.95),
            active_contradiction_count: 0,
            ..AbstentionInput::default()
        };
        let r0 = calibrate_abstention(&base);
        assert_eq!(r0.decision, AbstentionDecision::Answer);

        let mut one = base.clone();
        one.active_contradiction_count = 1;
        let r1 = calibrate_abstention(&one);
        assert_eq!(r1.decision, AbstentionDecision::PartialWithCaveat);
        assert!(r1.confidence < r0.confidence);
        assert_eq!(r1.recommended_action, NextRetrievalAction::ResolveContradictions);

        let mut severe = base;
        severe.active_contradiction_count = 3;
        let r3 = calibrate_abstention(&severe);
        assert_eq!(r3.decision, AbstentionDecision::Abstain);
        assert!(r3.confidence < r1.confidence);
        assert_eq!(r3.recommended_action, NextRetrievalAction::ResolveContradictions);
    }

    #[test]
    fn shannon_entropy_matches_uniform_and_singleton_bounds() {
        let uniform = compute_normalized_shannon_entropy(&[0.5, 0.5, 0.5, 0.5]);
        assert!((uniform - 1.0).abs() < 1e-9);

        let singleton = compute_normalized_shannon_entropy(&[0.85]);
        assert_eq!(singleton, 0.0);

        let sharp = compute_normalized_shannon_entropy(&[0.95, 0.05, 0.0, 0.0]);
        assert!(sharp < 0.25);

        let empty = compute_normalized_shannon_entropy(&[]);
        assert_eq!(empty, 1.0);
    }

    #[test]
    fn scoped_calibration_fails_closed_on_forbidden_scope() {
        let input = AbstentionInput {
            hit_scores: vec![0.9, 0.2],
            facet_coverage_ratio: 1.0,
            requested_scope: Some("secret-team".into()),
            ..AbstentionInput::default()
        };
        let allowed = vec!["public".to_string()];
        let err = calibrate_abstention_scoped(&input, Some(&allowed), None);
        assert!(err.is_err());

        let ok = calibrate_abstention_scoped(&input, Some(&["secret-team".into()]), None)
            .expect("allowed scope should pass");
        assert_eq!(ok.decision, AbstentionDecision::Answer);
    }
}
