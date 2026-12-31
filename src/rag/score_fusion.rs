//! Phase 62: Calibrated Multi-Signal Score Fusion & EN+TH Diversity MMR Engine.
//!
//! Combines heterogeneous retrieval channels (BM25, dense vector, HippoRAG graph,
//! RAPTOR summary tree, temporal conductance) using calibrated rank/score fusion:
//! - [`FusionMethod::ReciprocalRankFusion`] (weighted RRF with configurable `k`)
//! - [`FusionMethod::CombMnz`] (min-max normalized CombSUM multiplied by supporting source count)
//! - [`FusionMethod::ZScoreWeighted`] (per-list z-score standardization + sigmoid calibration + weighted sum)
//!
//! Also provides [`apply_mmr_diversification`] using token + character trigram Jaccard
//! similarity over English and Thai text, strict deterministic tie-breaking by
//! `(doc_id, chunk_id)`, NaN/Inf input guards, fail-closed scope filtering, and
//! per-source provenance attribution (`contributing_sources`).

use crate::brain::tokens::narrow_scopes;
use crate::rag::tokenizer::tokenize;
use crate::redact::redact_secrets;
use anyhow::{bail, Result};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use unicode_normalization::UnicodeNormalization;

const FLOAT_EPSILON: f64 = 1e-12;
const SIGMOID_Z_CLAMP: f64 = 30.0;
const DEFAULT_MMR_LAMBDA: f64 = 0.70;
const MAX_TRIGRAM_CHARS: usize = 2_048;

/// Single candidate hit emitted by an individual retrieval channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionCandidate {
    pub doc_id: String,
    pub chunk_id: String,
    pub score: f64,
    #[serde(default)]
    pub text: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Heterogeneous ranked result list from a named retrieval channel.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct RankedList {
    pub source_name: String,
    pub weight: f64,
    pub candidates: Vec<FusionCandidate>,
}

/// Multi-signal fusion algorithm applied across input [`RankedList`] channels.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "method", rename_all = "snake_case")]
pub enum FusionMethod {
    /// Weighted Reciprocal Rank Fusion: `sum_l (weight_l / (k + rank_l))`.
    ReciprocalRankFusion { k: f64 },
    /// CombMNZ over per-list min-max normalized scores times supporting source count.
    CombMnz,
    /// Per-list z-score standardization + sigmoid calibration + normalized weighted sum.
    ZScoreWeighted,
}

impl FusionMethod {
    fn label_en(self) -> String {
        match self {
            Self::ReciprocalRankFusion { k } => format!("Reciprocal Rank Fusion (k={k:.1})"),
            Self::CombMnz => "CombMNZ (Min-Max Normalized × Supporting Count)".to_string(),
            Self::ZScoreWeighted => "Z-Score Sigmoid Calibrated Weighted Fusion".to_string(),
        }
    }

    fn label_th(self) -> String {
        match self {
            Self::ReciprocalRankFusion { k } => {
                format!("การรวมอันดับแบบส่วนกลับ (RRF, k={k:.1})")
            }
            Self::CombMnz => {
                "การรวมคะแนนแบบ CombMNZ (ปรับสเกล Min-Max คูณจำนวนแหล่งที่สนับสนุน)".to_string()
            }
            Self::ZScoreWeighted => {
                "การรวมคะแนนแบบปรับมาตรฐาน Z-Score + Sigmoid ถ่วงน้ำหนัก".to_string()
            }
        }
    }
}

/// Single fused retrieval candidate with full provenance attribution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusedItem {
    pub rank: usize,
    pub doc_id: String,
    pub chunk_id: String,
    pub fused_score: f64,
    pub text: String,
    pub namespace: Option<String>,
    pub metadata: BTreeMap<String, String>,
    pub supporting_sources: usize,
    /// Deterministic per-source contribution breakdown (sorted by source name).
    pub contributing_sources: BTreeMap<String, f64>,
    /// 1-based rank within each contributing retrieval list.
    pub source_ranks: BTreeMap<String, usize>,
}

/// Complete deterministic output of a multi-signal score fusion run.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct FusionReport {
    pub method: FusionMethod,
    pub input_list_count: usize,
    pub unique_candidate_count: usize,
    pub sanitized_non_finite_count: usize,
    pub items: Vec<FusedItem>,
    pub summary_en: String,
    pub summary_th: String,
}

#[derive(Debug, Clone)]
struct PreparedCandidate {
    key: (String, String),
    score: f64,
    text: String,
    namespace: Option<String>,
    metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone)]
struct PreparedList {
    canonical_source: String,
    weight: f64,
    candidates: Vec<PreparedCandidate>,
}

#[derive(Debug, Clone)]
struct CandidateAccumulator {
    doc_id: String,
    chunk_id: String,
    text: String,
    namespace: Option<String>,
    metadata: BTreeMap<String, String>,
    contributing_sources: BTreeMap<String, f64>,
    source_ranks: BTreeMap<String, usize>,
}

#[inline]
fn sanitize_finite_score(score: f64, non_finite_counter: &mut usize) -> f64 {
    if score.is_finite() {
        score
    } else {
        *non_finite_counter += 1;
        0.0
    }
}

#[inline]
fn sigmoid(z: f64) -> f64 {
    let clamped = z.clamp(-SIGMOID_Z_CLAMP, SIGMOID_Z_CLAMP);
    1.0 / (1.0 + (-clamped).exp())
}

fn scope_matches_allowed(candidate_ns: Option<&str>, allowed_scopes: &[String]) -> bool {
    let Some(ns) = candidate_ns else {
        return false;
    };
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        return false;
    }
    allowed_scopes
        .iter()
        .any(|allowed| allowed.eq_ignore_ascii_case(trimmed))
}

fn prepare_lists(
    lists: &[RankedList],
    resolved_scopes: Option<&[String]>,
    sanitized_non_finite_count: &mut usize,
) -> Vec<PreparedList> {
    // First stabilize canonical source names in deterministic sorted order.
    let mut indexed: Vec<(usize, &RankedList)> = lists.iter().enumerate().collect();
    indexed.sort_by(|(idx_a, a), (idx_b, b)| {
        a.source_name
            .cmp(&b.source_name)
            .then_with(|| idx_a.cmp(idx_b))
    });

    let mut used_names: BTreeMap<String, usize> = BTreeMap::new();
    let mut prepared = Vec::with_capacity(indexed.len());

    for (orig_idx, list) in indexed {
        let weight = if !list.weight.is_finite() {
            *sanitized_non_finite_count += 1;
            0.0
        } else if list.weight <= 0.0 {
            0.0
        } else {
            list.weight
        };

        let base_name = if list.source_name.trim().is_empty() {
            format!("source_{orig_idx}")
        } else {
            list.source_name.trim().to_string()
        };
        let count = used_names.entry(base_name.clone()).or_insert(0);
        *count += 1;
        let canonical_source = if *count == 1 {
            base_name
        } else {
            format!("{base_name}#{count}")
        };

        if weight <= 0.0 {
            // Still sanitize candidate non-finite telemetry if any are present.
            for c in &list.candidates {
                if !c.score.is_finite() {
                    *sanitized_non_finite_count += 1;
                }
            }
            continue;
        }

        // Deduplicate per list by (doc_id, chunk_id), keeping highest finite score.
        let mut deduped: BTreeMap<(String, String), PreparedCandidate> = BTreeMap::new();
        for c in &list.candidates {
            if let Some(scopes) = resolved_scopes {
                if !scope_matches_allowed(c.namespace.as_deref(), scopes) {
                    continue;
                }
            }
            let score = sanitize_finite_score(c.score, sanitized_non_finite_count);
            let key = (c.doc_id.clone(), c.chunk_id.clone());
            match deduped.get_mut(&key) {
                Some(existing) => {
                    if score > existing.score {
                        existing.score = score;
                    }
                    if existing.text.is_empty() && !c.text.is_empty() {
                        existing.text = c.text.clone();
                    }
                    if existing.namespace.is_none() && c.namespace.is_some() {
                        existing.namespace = c.namespace.clone();
                    }
                    for (k, v) in &c.metadata {
                        existing
                            .metadata
                            .entry(k.clone())
                            .or_insert_with(|| v.clone());
                    }
                }
                None => {
                    deduped.insert(
                        key.clone(),
                        PreparedCandidate {
                            key,
                            score,
                            text: c.text.clone(),
                            namespace: c.namespace.clone(),
                            metadata: c.metadata.clone(),
                        },
                    );
                }
            }
        }

        if deduped.is_empty() {
            continue;
        }

        let mut candidates: Vec<PreparedCandidate> = deduped.into_values().collect();
        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| a.key.0.cmp(&b.key.0))
                .then_with(|| a.key.1.cmp(&b.key.1))
        });

        prepared.push(PreparedList {
            canonical_source,
            weight,
            candidates,
        });
    }

    prepared
}

fn upsert_accumulator<'a>(
    map: &'a mut BTreeMap<(String, String), CandidateAccumulator>,
    cand: &PreparedCandidate,
) -> &'a mut CandidateAccumulator {
    let entry = map
        .entry(cand.key.clone())
        .or_insert_with(|| CandidateAccumulator {
            doc_id: cand.key.0.clone(),
            chunk_id: cand.key.1.clone(),
            text: cand.text.clone(),
            namespace: cand.namespace.clone(),
            metadata: cand.metadata.clone(),
            contributing_sources: BTreeMap::new(),
            source_ranks: BTreeMap::new(),
        });

    if entry.text.is_empty() && !cand.text.is_empty() {
        entry.text = cand.text.clone();
    }
    if entry.namespace.is_none() && cand.namespace.is_some() {
        entry.namespace = cand.namespace.clone();
    }
    for (k, v) in &cand.metadata {
        entry.metadata.entry(k.clone()).or_insert_with(|| v.clone());
    }
    entry
}

fn validate_fusion_method(method: FusionMethod) -> Result<()> {
    if let FusionMethod::ReciprocalRankFusion { k } = method {
        if !k.is_finite() || k <= 0.0 {
            bail!("invalid RRF parameter k={k}: must be finite and strictly positive");
        }
    }
    Ok(())
}

/// Fuses heterogeneous ranked candidate lists using the requested [`FusionMethod`].
///
/// Guarantees:
/// - Strict NaN/Inf sanitization (non-finite scores are replaced with `0.0` and counted).
/// - Deterministic tie-breaking by `(fused_score DESC, doc_id ASC, chunk_id ASC)`.
/// - Order-independence across input list permutations.
/// - Per-source provenance in `contributing_sources` whose values sum to `fused_score`.
pub fn fuse_ranked_lists(lists: &[RankedList], method: FusionMethod) -> Result<FusionReport> {
    fuse_ranked_lists_internal(lists, method, None)
}

/// Fail-closed scope-aware variant of [`fuse_ranked_lists`].
///
/// Validates `requested_namespace` against `allowed_scopes` via
/// [`crate::brain::tokens::narrow_scopes`] and filters out any candidate whose
/// namespace is missing or outside the resolved scopes.
pub fn fuse_ranked_lists_scoped(
    lists: &[RankedList],
    method: FusionMethod,
    requested_namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<FusionReport> {
    let resolved_scopes = narrow_scopes(requested_namespace, allowed_scopes)?;
    fuse_ranked_lists_internal(lists, method, resolved_scopes.as_deref())
}

fn fuse_ranked_lists_internal(
    lists: &[RankedList],
    method: FusionMethod,
    resolved_scopes: Option<&[String]>,
) -> Result<FusionReport> {
    validate_fusion_method(method)?;

    let mut sanitized_non_finite_count = 0usize;
    let prepared = prepare_lists(lists, resolved_scopes, &mut sanitized_non_finite_count);

    let mut accumulators: BTreeMap<(String, String), CandidateAccumulator> = BTreeMap::new();

    match method {
        FusionMethod::ReciprocalRankFusion { k } => {
            for list in &prepared {
                for (idx, cand) in list.candidates.iter().enumerate() {
                    let rank = idx + 1;
                    let contrib = list.weight / (k + rank as f64);
                    let acc = upsert_accumulator(&mut accumulators, cand);
                    acc.contributing_sources
                        .insert(list.canonical_source.clone(), contrib);
                    acc.source_ranks.insert(list.canonical_source.clone(), rank);
                }
            }
        }
        FusionMethod::CombMnz => {
            for list in &prepared {
                let min_score = list
                    .candidates
                    .iter()
                    .map(|c| c.score)
                    .fold(f64::INFINITY, f64::min);
                let max_score = list
                    .candidates
                    .iter()
                    .map(|c| c.score)
                    .fold(f64::NEG_INFINITY, f64::max);
                let span = max_score - min_score;

                for (idx, cand) in list.candidates.iter().enumerate() {
                    let rank = idx + 1;
                    let norm = if span > FLOAT_EPSILON {
                        ((cand.score - min_score) / span).clamp(0.0, 1.0)
                    } else if cand.score > 0.0 {
                        1.0
                    } else if cand.score < 0.0 {
                        0.5
                    } else {
                        0.0
                    };
                    let weighted_norm = list.weight * norm;
                    let acc = upsert_accumulator(&mut accumulators, cand);
                    acc.contributing_sources
                        .insert(list.canonical_source.clone(), weighted_norm);
                    acc.source_ranks.insert(list.canonical_source.clone(), rank);
                }
            }

            // Multiply each candidate's per-source normalized contributions by its supporting source count.
            for acc in accumulators.values_mut() {
                let support = acc.contributing_sources.len() as f64;
                for val in acc.contributing_sources.values_mut() {
                    *val *= support;
                }
            }
        }
        FusionMethod::ZScoreWeighted => {
            let total_weight: f64 = prepared.iter().map(|l| l.weight).sum();
            let weight_divisor = if total_weight > FLOAT_EPSILON {
                total_weight
            } else {
                1.0
            };

            for list in &prepared {
                let n = list.candidates.len() as f64;
                let mean = list.candidates.iter().map(|c| c.score).sum::<f64>() / n;
                let variance = list
                    .candidates
                    .iter()
                    .map(|c| {
                        let diff = c.score - mean;
                        diff * diff
                    })
                    .sum::<f64>()
                    / n;
                let stddev = variance.sqrt();
                let norm_weight = list.weight / weight_divisor;

                for (idx, cand) in list.candidates.iter().enumerate() {
                    let rank = idx + 1;
                    let z = if stddev > FLOAT_EPSILON {
                        (cand.score - mean) / stddev
                    } else {
                        0.0
                    };
                    let calibrated = sigmoid(z);
                    let contrib = norm_weight * calibrated;
                    let acc = upsert_accumulator(&mut accumulators, cand);
                    acc.contributing_sources
                        .insert(list.canonical_source.clone(), contrib);
                    acc.source_ranks.insert(list.canonical_source.clone(), rank);
                }
            }
        }
    }

    let mut fused: Vec<FusedItem> = accumulators
        .into_values()
        .map(|acc| {
            let raw_sum: f64 = acc.contributing_sources.values().copied().sum();
            let fused_score = if raw_sum.is_finite() { raw_sum } else { 0.0 };
            let supporting_sources = acc.contributing_sources.len();
            FusedItem {
                rank: 0,
                doc_id: acc.doc_id,
                chunk_id: acc.chunk_id,
                fused_score,
                text: acc.text,
                namespace: acc.namespace,
                metadata: acc.metadata,
                supporting_sources,
                contributing_sources: acc.contributing_sources,
                source_ranks: acc.source_ranks,
            }
        })
        .collect();

    fused.sort_by(|a, b| {
        b.fused_score
            .total_cmp(&a.fused_score)
            .then_with(|| a.doc_id.cmp(&b.doc_id))
            .then_with(|| a.chunk_id.cmp(&b.chunk_id))
    });

    for (idx, item) in fused.iter_mut().enumerate() {
        item.rank = idx + 1;
    }

    let unique_candidate_count = fused.len();
    let raw_summary_en = format!(
        "Fused {} unique candidate(s) from {} ranked list(s) using {} (sanitized {} non-finite value(s)).",
        unique_candidate_count,
        lists.len(),
        method.label_en(),
        sanitized_non_finite_count
    );
    let raw_summary_th = format!(
        "รวมผู้สมัคร {} รายการจาก {} แหล่งค้นหาด้วย{} (ทำความสะอาดค่าผิดปกติ {} ค่า)",
        unique_candidate_count,
        lists.len(),
        method.label_th(),
        sanitized_non_finite_count
    );
    let (summary_en, _) = redact_secrets(&raw_summary_en);
    let (summary_th, _) = redact_secrets(&raw_summary_th);

    Ok(FusionReport {
        method,
        input_list_count: lists.len(),
        unique_candidate_count,
        sanitized_non_finite_count,
        items: fused,
        summary_en,
        summary_th,
    })
}

struct SimilarityFeatures {
    tokens: BTreeSet<String>,
    trigrams: BTreeSet<[char; 3]>,
}

impl SimilarityFeatures {
    fn from_text(text: &str) -> Self {
        let tokens: BTreeSet<String> = tokenize(text).into_iter().collect();

        let normalized: Vec<char> = text
            .nfc()
            .flat_map(char::to_lowercase)
            .filter(|ch| ch.is_alphanumeric() || ('\u{0E00}'..='\u{0E7F}').contains(ch))
            .take(MAX_TRIGRAM_CHARS)
            .collect();

        let mut trigrams = BTreeSet::new();
        if normalized.len() >= 3 {
            for win in normalized.windows(3) {
                trigrams.insert([win[0], win[1], win[2]]);
            }
        }

        Self { tokens, trigrams }
    }
}

fn btreeset_jaccard<T: Ord>(a: &BTreeSet<T>, b: &BTreeSet<T>) -> f64 {
    if a.is_empty() && b.is_empty() {
        return 0.0;
    }
    let intersection = a.intersection(b).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        (intersection as f64 / union as f64).clamp(0.0, 1.0)
    }
}

fn feature_jaccard_similarity(a: &SimilarityFeatures, b: &SimilarityFeatures) -> f64 {
    let has_tokens = !a.tokens.is_empty() || !b.tokens.is_empty();
    let has_trigrams = !a.trigrams.is_empty() || !b.trigrams.is_empty();

    match (has_tokens, has_trigrams) {
        (true, true) => {
            let tok_sim = btreeset_jaccard(&a.tokens, &b.tokens);
            let tri_sim = btreeset_jaccard(&a.trigrams, &b.trigrams);
            (0.5 * tok_sim + 0.5 * tri_sim).clamp(0.0, 1.0)
        }
        (true, false) => btreeset_jaccard(&a.tokens, &b.tokens),
        (false, true) => btreeset_jaccard(&a.trigrams, &b.trigrams),
        (false, false) => 0.0,
    }
}

/// Computes deterministic token + character-trigram Jaccard similarity in `[0.0, 1.0]`
/// over English, Thai, or bilingual text.
pub fn text_jaccard_similarity(a: &str, b: &str) -> f64 {
    let fa = SimilarityFeatures::from_text(a);
    let fb = SimilarityFeatures::from_text(b);
    feature_jaccard_similarity(&fa, &fb)
}

/// Applies Maximal Marginal Relevance (MMR) diversification over fused retrieval items
/// using EN+TH token/trigram Jaccard similarity.
///
/// - `lambda` in `[0.0, 1.0]` trades off relevance (`1.0` = pure relevance) vs diversity (`0.0` = maximum novelty).
///   Non-finite `lambda` defaults to `0.70`, and out-of-range values are clamped to `[0.0, 1.0]`.
/// - Relevance scores are min-max/max normalized to `[0.0, 1.0]` internally so MMR behaves
///   consistently across RRF, CombMNZ, and ZScoreWeighted score scales while preserving
///   original `fused_score` values on returned items.
/// - Tie-breaking is strictly deterministic by `(mmr_score DESC, fused_score DESC, doc_id ASC, chunk_id ASC)`.
pub fn apply_mmr_diversification(
    items: &[FusedItem],
    lambda: f64,
    top_k: usize,
) -> Vec<FusedItem> {
    if items.is_empty() || top_k == 0 {
        return Vec::new();
    }

    let eff_lambda = if lambda.is_finite() {
        lambda.clamp(0.0, 1.0)
    } else {
        DEFAULT_MMR_LAMBDA
    };
    let limit = top_k.min(items.len());

    let finite_scores: Vec<f64> = items
        .iter()
        .map(|item| {
            if item.fused_score.is_finite() {
                item.fused_score
            } else {
                0.0
            }
        })
        .collect();

    let min_s = finite_scores
        .iter()
        .copied()
        .fold(f64::INFINITY, f64::min);
    let max_s = finite_scores
        .iter()
        .copied()
        .fold(f64::NEG_INFINITY, f64::max);
    let rel_scores: Vec<f64> = if max_s > 0.0 && min_s >= 0.0 {
        finite_scores
            .iter()
            .map(|&s| (s / max_s).clamp(0.0, 1.0))
            .collect()
    } else if (max_s - min_s) > FLOAT_EPSILON {
        finite_scores
            .iter()
            .map(|&s| ((s - min_s) / (max_s - min_s)).clamp(0.0, 1.0))
            .collect()
    } else {
        vec![1.0; items.len()]
    };

    let features: Vec<SimilarityFeatures> = items
        .iter()
        .map(|item| SimilarityFeatures::from_text(&item.text))
        .collect();

    let mut remaining: Vec<usize> = (0..items.len()).collect();
    let mut max_sim_to_selected = vec![0.0f64; items.len()];
    let mut selected_indices: Vec<usize> = Vec::with_capacity(limit);

    for step in 0..limit {
        let mut best_pos: Option<usize> = None;
        let mut best_mmr = f64::NEG_INFINITY;

        for (pos, &cand_idx) in remaining.iter().enumerate() {
            let mmr = if step == 0 {
                rel_scores[cand_idx]
            } else {
                eff_lambda * rel_scores[cand_idx] - (1.0 - eff_lambda) * max_sim_to_selected[cand_idx]
            };

            let is_better = match best_pos {
                None => true,
                Some(prev_pos) => {
                    let prev_idx = remaining[prev_pos];
                    let score_cmp = mmr.total_cmp(&best_mmr);
                    match score_cmp {
                        std::cmp::Ordering::Greater => true,
                        std::cmp::Ordering::Less => false,
                        std::cmp::Ordering::Equal => finite_scores[cand_idx]
                            .total_cmp(&finite_scores[prev_idx])
                            .then_with(|| items[prev_idx].doc_id.cmp(&items[cand_idx].doc_id))
                            .then_with(|| items[prev_idx].chunk_id.cmp(&items[cand_idx].chunk_id))
                            .is_gt(),
                    }
                }
            };

            if is_better {
                best_pos = Some(pos);
                best_mmr = mmr;
            }
        }

        let Some(chosen_pos) = best_pos else {
            break;
        };
        let chosen_idx = remaining.swap_remove(chosen_pos);
        selected_indices.push(chosen_idx);

        // Update maximum similarity to selected set incrementally in O(N).
        for &cand_idx in &remaining {
            let sim = feature_jaccard_similarity(&features[cand_idx], &features[chosen_idx]);
            if sim > max_sim_to_selected[cand_idx] {
                max_sim_to_selected[cand_idx] = sim;
            }
        }
    }

    selected_indices
        .into_iter()
        .enumerate()
        .map(|(idx, orig_idx)| {
            let mut item = items[orig_idx].clone();
            item.rank = idx + 1;
            if !item.fused_score.is_finite() {
                item.fused_score = 0.0;
            }
            item
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cand(doc_id: &str, chunk_id: &str, score: f64, text: &str) -> FusionCandidate {
        FusionCandidate {
            doc_id: doc_id.to_string(),
            chunk_id: chunk_id.to_string(),
            score,
            text: text.to_string(),
            namespace: Some("default".to_string()),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn rrf_rejects_invalid_k() {
        assert!(fuse_ranked_lists(&[], FusionMethod::ReciprocalRankFusion { k: 0.0 }).is_err());
        assert!(fuse_ranked_lists(&[], FusionMethod::ReciprocalRankFusion { k: -5.0 }).is_err());
        assert!(
            fuse_ranked_lists(&[], FusionMethod::ReciprocalRankFusion { k: f64::NAN }).is_err()
        );
    }

    #[test]
    fn rrf_rewards_multi_source_consensus_and_records_provenance() {
        let lists = vec![
            RankedList {
                source_name: "bm25".to_string(),
                weight: 1.0,
                candidates: vec![
                    cand("doc_a", "c1", 10.0, "alpha"),
                    cand("doc_b", "c1", 8.0, "beta"),
                ],
            },
            RankedList {
                source_name: "vector".to_string(),
                weight: 1.0,
                candidates: vec![
                    cand("doc_b", "c1", 0.95, "beta"),
                    cand("doc_c", "c1", 0.80, "gamma"),
                ],
            },
        ];

        let report = fuse_ranked_lists(&lists, FusionMethod::ReciprocalRankFusion { k: 60.0 })
            .expect("rrf fusion");
        assert_eq!(report.items[0].doc_id, "doc_b");
        assert_eq!(report.items[0].supporting_sources, 2);
        let contrib_sum: f64 = report.items[0].contributing_sources.values().sum();
        assert!((contrib_sum - report.items[0].fused_score).abs() < 1e-12);
    }

    #[test]
    fn nan_and_inf_scores_are_sanitized_cleanly() {
        let lists = vec![RankedList {
            source_name: "noisy".to_string(),
            weight: 1.0,
            candidates: vec![
                cand("doc_nan", "c1", f64::NAN, "nan text"),
                cand("doc_inf", "c1", f64::INFINITY, "inf text"),
                cand("doc_ok", "c1", 0.75, "valid text"),
            ],
        }];

        for method in [
            FusionMethod::ReciprocalRankFusion { k: 60.0 },
            FusionMethod::CombMnz,
            FusionMethod::ZScoreWeighted,
        ] {
            let report = fuse_ranked_lists(&lists, method).expect("fusion succeeds");
            assert_eq!(report.sanitized_non_finite_count, 2);
            assert_eq!(report.items[0].doc_id, "doc_ok");
            for item in &report.items {
                assert!(item.fused_score.is_finite());
            }
        }
    }

    #[test]
    fn mmr_suppresses_near_duplicates_in_en_and_th() {
        let items = vec![
            FusedItem {
                rank: 1,
                doc_id: "d1".to_string(),
                chunk_id: "c1".to_string(),
                fused_score: 0.95,
                text: "ระบบค้นหาภาษาไทยใช้การรวมคะแนนแบบหลายสัญญาณเพื่อเพิ่มความแม่นยำ".to_string(),
                namespace: None,
                metadata: BTreeMap::new(),
                supporting_sources: 2,
                contributing_sources: BTreeMap::new(),
                source_ranks: BTreeMap::new(),
            },
            FusedItem {
                rank: 2,
                doc_id: "d2".to_string(),
                chunk_id: "c1".to_string(),
                fused_score: 0.94,
                text: "ระบบค้นหาภาษาไทยใช้การรวมคะแนนแบบหลายสัญญาณเพื่อเพิ่มประสิทธิภาพ".to_string(),
                namespace: None,
                metadata: BTreeMap::new(),
                supporting_sources: 2,
                contributing_sources: BTreeMap::new(),
                source_ranks: BTreeMap::new(),
            },
            FusedItem {
                rank: 3,
                doc_id: "d3".to_string(),
                chunk_id: "c1".to_string(),
                fused_score: 0.85,
                text: "การตั้งค่าใบรับรองความปลอดภัยและการสำรองฐานข้อมูลบนเซิร์ฟเวอร์".to_string(),
                namespace: None,
                metadata: BTreeMap::new(),
                supporting_sources: 1,
                contributing_sources: BTreeMap::new(),
                source_ranks: BTreeMap::new(),
            },
        ];

        let diversified = apply_mmr_diversification(&items, 0.5, 2);
        assert_eq!(diversified.len(), 2);
        assert_eq!(diversified[0].doc_id, "d1");
        assert_eq!(diversified[1].doc_id, "d3");
    }
}
