//! Phase 46: Wave-2 Inhibitory Re-Seeded Personalized PageRank (PPR) over
//! PanyaForge's Neuro-Hippocampal Dual-Graph.
//!
//! Orchestrates an adaptive two-wave dual-graph retrieval pipeline:
//! 1. Attaches Phase 44 multi-resolution community supernodes and CA3 latent
//!    bridges once in memory via [`attach_multiresolution_overlay`].
//! 2. Executes Wave-1 via Phase 43/45 relation-typed bi-temporal conductance,
//!    Dentate-Gyrus pattern separation, and Hebbian synaptic plasticity
//!    ([`query_hippo_with_conductance_and_plasticity`]).
//! 3. Inspects Wave-1 evidence sufficiency via [`assess_evidence_sufficiency`].
//!    When Wave-1 already covers the query cleanly, returns immediately on the
//!    fast path with zero Wave-2 overhead.
//! 4. When evidence is insufficient (uncovered facets, high PPR entropy, low
//!    hit count, or temporal conflict), constructs an in-memory inhibitory
//!    clone of the augmented graph that attenuates edges incident to saturated
//!    Wave-1 top passages, re-seeds Wave-2 on uncovered facets + missing bridge
//!    terms, and fuses Wave-1 + Wave-2 hits with weighted Reciprocal Rank
//!    Fusion plus a decisive facet-discovery bonus.

use anyhow::Result;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crate::config::StorePaths;
use crate::graphrag::hippo::completion_types::{PatternCompletionConfig, SupernodeConfig};
use crate::graphrag::hippo::conductance::query_hippo_with_conductance_and_plasticity;
use crate::graphrag::hippo::explain::{format_multiresolution_trace, format_wave2_trace};
use crate::graphrag::hippo::multires::attach_multiresolution_overlay;
use crate::graphrag::hippo::persistence::load_or_build_hippo_dual_graph_with_persist;
use crate::graphrag::hippo::phrase_index::canonicalize_phrase;
use crate::graphrag::hippo::plasticity_store::load_synaptic_store;
use crate::graphrag::hippo::plasticity_types::SynapticWeightStore;
use crate::graphrag::hippo::query_types::HippoRetrievalHit;
use crate::graphrag::hippo::scoping::filter_hippo_dual_graph_by_scopes;
use crate::graphrag::hippo::types::{HippoDualGraph, HippoPassageNode, HippoPhraseNode};
use crate::rag::prospective_types::{
    EvidenceSufficiencyReport, Wave2PprConfig, Wave2PprRequest, Wave2PprResponse,
    MAX_PROSPECTIVE_QUERY_BYTES, MAX_PROSPECTIVE_TOP_K,
};
use crate::rag::sufficiency::assess_evidence_sufficiency;
use crate::rag::tokenizer::{is_stopword, tokenize_normalized};
use crate::redact::redact_secrets;

/// Maximum top Wave-1 passages inhibited when constructing the Wave-2 graph.
const SATURATED_WAVE1_INHIBIT_TOP_N: usize = 3;
/// Minimum positive weight retained on inhibited edges so transitions remain well-conditioned.
const MIN_INHIBITED_EDGE_WEIGHT: f64 = 1e-6;
/// Reciprocal Rank Fusion denominator offset (`1 / (20 + rank)`).
const WAVE2_RRF_K: f64 = 20.0;
/// Decisive score bonus per previously uncovered facet newly covered by a Wave-2 hit.
const FACET_DISCOVERY_BONUS_PER_FACET: f64 = 0.18;
/// Wave-1 top rank cutoff used to identify passages promoted from outside top-3 by Wave-2.
const WAVE1_TOP_BASELINE_K: usize = 3;
/// Maximum merged `matched_triples` / `matched_phrases` retained per fused hit.
const MAX_MERGED_METADATA_PER_HIT: usize = 8;

#[inline]
fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

fn sanitize_wave2_config(cfg: &Wave2PprConfig) -> Wave2PprConfig {
    let defaults = Wave2PprConfig::default();
    let min_facet_coverage = if cfg.min_facet_coverage.is_finite() {
        cfg.min_facet_coverage.clamp(0.10, 1.0)
    } else {
        defaults.min_facet_coverage
    };
    let max_ppr_entropy = if cfg.max_ppr_entropy.is_finite() {
        cfg.max_ppr_entropy.clamp(0.20, 1.0)
    } else {
        defaults.max_ppr_entropy
    };
    let inhibition_factor = if cfg.inhibition_factor.is_finite() {
        cfg.inhibition_factor.clamp(0.05, 0.75)
    } else {
        defaults.inhibition_factor
    };
    let wave2_fusion_weight = if cfg.wave2_fusion_weight.is_finite() {
        cfg.wave2_fusion_weight.clamp(0.10, 1.50)
    } else {
        defaults.wave2_fusion_weight
    };

    Wave2PprConfig {
        enabled: cfg.enabled,
        min_facet_coverage,
        max_ppr_entropy,
        min_hits: cfg.min_hits.clamp(1, 10),
        inhibition_factor,
        wave2_fusion_weight,
        max_bridge_terms: cfg.max_bridge_terms.clamp(1, 16),
    }
}

fn sanitize_wave2_request(req: &Wave2PprRequest) -> Result<Wave2PprRequest> {
    if req.conductance.base.query.len() > MAX_PROSPECTIVE_QUERY_BYTES {
        anyhow::bail!(
            "wave2 query exceeds maximum length of {} bytes (got {})",
            MAX_PROSPECTIVE_QUERY_BYTES,
            req.conductance.base.query.len()
        );
    }
    let mut conductance = req.conductance.sanitized()?;
    conductance.base.top_k = conductance.base.top_k.clamp(1, MAX_PROSPECTIVE_TOP_K);
    let wave2_config = sanitize_wave2_config(&req.wave2_config);
    Ok(Wave2PprRequest {
        conductance,
        wave2_config,
    })
}

fn append_trace(dst: &mut String, extra: &str) {
    let trimmed = extra.trim();
    if trimmed.is_empty() {
        return;
    }
    if !dst.is_empty() {
        dst.push('\n');
    }
    dst.push_str(trimmed);
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = 0usize;
    for (idx, ch) in s.char_indices() {
        let next = idx + ch.len_utf8();
        if next > max_bytes {
            break;
        }
        end = next;
    }
    &s[..end]
}

/// Clones `augmented` in memory (zero disk mutation) and attenuates both
/// outgoing and incoming adjacency edges touching `inhibited_passages` by
/// `inhibition_factor`, recomputing `out_weight_sum` cleanly for all touched
/// nodes so Wave-2 PPR mass escapes saturated Wave-1 local basins.
fn build_wave2_inhibited_graph(
    augmented: &HippoDualGraph,
    inhibited_passages: &HashSet<&str>,
    inhibition_factor: f64,
) -> HippoDualGraph {
    let mut inhibited = augmented.clone();
    if inhibited_passages.is_empty() {
        return inhibited;
    }

    let factor = if inhibition_factor.is_finite() {
        inhibition_factor.clamp(0.05, 0.75)
    } else {
        Wave2PprConfig::default().inhibition_factor
    };

    let mut touched: BTreeSet<String> = BTreeSet::new();
    for (src_id, entries) in &mut inhibited.adjacency.neighbors {
        let src_inhibited = inhibited_passages.contains(src_id.as_str());
        let mut modified = false;
        for entry in entries.iter_mut() {
            if (src_inhibited || inhibited_passages.contains(entry.target_id.as_str()))
                && entry.weight.is_finite()
                && entry.weight > 0.0
            {
                entry.weight = round6((entry.weight * factor).max(MIN_INHIBITED_EDGE_WEIGHT));
                modified = true;
            }
        }
        if modified {
            touched.insert(src_id.clone());
        }
    }

    for node_id in &touched {
        let sum = match inhibited.adjacency.neighbors.get(node_id) {
            Some(entries) => {
                let total: f64 = entries
                    .iter()
                    .filter(|e| e.weight.is_finite() && e.weight > 0.0)
                    .map(|e| e.weight)
                    .sum();
                if total.is_finite() {
                    round6(total)
                } else {
                    0.0
                }
            }
            None => 0.0,
        };
        inhibited.adjacency.out_weight_sum.insert(node_id.clone(), sum);
    }

    inhibited
}

/// Builds a focused Wave-2 re-seed query from uncovered facets and missing
/// bridge terms, falling back to the original query plus top bridge terms if
/// both are empty, and capping cleanly to `<= MAX_PROSPECTIVE_QUERY_BYTES`.
fn build_wave2_reseed_query(
    original_query: &str,
    sufficiency: &EvidenceSufficiencyReport,
    max_bridge_terms: usize,
) -> String {
    let mut terms: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();

    fn push_term(terms: &mut Vec<String>, seen: &mut HashSet<String>, raw: &str) {
        let cleaned = raw.replace('\0', " ");
        let trimmed = cleaned.trim();
        if trimmed.is_empty() {
            return;
        }
        let key = trimmed.to_lowercase();
        if seen.insert(key) {
            terms.push(trimmed.to_string());
        }
    }

    for facet in &sufficiency.uncovered_facets {
        push_term(&mut terms, &mut seen, facet);
    }
    for bridge in sufficiency
        .missing_bridge_terms
        .iter()
        .take(max_bridge_terms)
    {
        push_term(&mut terms, &mut seen, bridge);
    }

    if terms.is_empty() {
        push_term(&mut terms, &mut seen, original_query);
        for bridge in sufficiency
            .missing_bridge_terms
            .iter()
            .take(max_bridge_terms)
        {
            push_term(&mut terms, &mut seen, bridge);
        }
    }

    let mut out = String::new();
    for term in &terms {
        let sep_len = usize::from(!out.is_empty());
        if out.len() + sep_len + term.len() > MAX_PROSPECTIVE_QUERY_BYTES {
            if out.is_empty() {
                let slice = truncate_utf8_bytes(term, MAX_PROSPECTIVE_QUERY_BYTES).trim();
                out.push_str(slice);
            }
            break;
        }
        if !out.is_empty() {
            out.push(' ');
        }
        out.push_str(term);
    }

    if out.trim().is_empty() {
        truncate_utf8_bytes(original_query.trim(), MAX_PROSPECTIVE_QUERY_BYTES)
            .trim()
            .to_string()
    } else {
        out
    }
}

fn extract_facet_tokens(text: &str) -> Vec<String> {
    let all = tokenize_normalized(text);
    let filtered: Vec<String> = all
        .iter()
        .filter(|tok| !is_stopword(tok) && tok.chars().count() >= 2)
        .cloned()
        .collect();
    if filtered.is_empty() {
        all
    } else {
        filtered
    }
}

fn count_covered_uncovered_facets(
    hit: &HippoRetrievalHit,
    passage: Option<&HippoPassageNode>,
    phrases_by_id: &HashMap<&str, &HippoPhraseNode>,
    uncovered_facets: &[String],
) -> usize {
    if uncovered_facets.is_empty() {
        return 0;
    }

    let mut combined_lower = String::with_capacity(
        hit.doc_title.len() + hit.preview.len() + 64,
    );
    combined_lower.push_str(&hit.doc_title.to_lowercase());
    combined_lower.push(' ');
    combined_lower.push_str(&hit.preview.to_lowercase());
    for phrase in &hit.matched_phrases {
        combined_lower.push(' ');
        combined_lower.push_str(&phrase.to_lowercase());
    }
    for triple in &hit.matched_triples {
        combined_lower.push(' ');
        combined_lower.push_str(&triple.to_lowercase());
    }

    let mut token_set: HashSet<String> = HashSet::new();
    let mut phrase_set: HashSet<String> = HashSet::new();

    for tok in tokenize_normalized(&hit.doc_title) {
        token_set.insert(tok);
    }
    for tok in tokenize_normalized(&hit.preview) {
        token_set.insert(tok);
    }
    for phrase in &hit.matched_phrases {
        let canon = canonicalize_phrase(phrase);
        if !canon.is_empty() {
            phrase_set.insert(canon);
        }
        for tok in tokenize_normalized(phrase) {
            token_set.insert(tok);
        }
    }

    if let Some(p) = passage {
        for tok in &p.tokens {
            let lower = tok.to_lowercase();
            if !lower.is_empty() {
                token_set.insert(lower);
            }
        }
        for pid in &p.phrase_ids {
            if let Some(stripped) = pid.strip_prefix("phrase:") {
                phrase_set.insert(stripped.to_lowercase());
                for tok in tokenize_normalized(stripped) {
                    token_set.insert(tok);
                }
            }
            if let Some(node) = phrases_by_id.get(pid.as_str()) {
                if !node.canonical.is_empty() {
                    phrase_set.insert(node.canonical.to_lowercase());
                }
                let surface_lower = node.surface.to_lowercase();
                if !surface_lower.is_empty() {
                    combined_lower.push(' ');
                    combined_lower.push_str(&surface_lower);
                }
                for tok in tokenize_normalized(&node.surface) {
                    token_set.insert(tok);
                }
            }
        }
    }

    uncovered_facets
        .iter()
        .filter(|facet| {
            let trimmed = facet.trim();
            if trimmed.is_empty() {
                return false;
            }
            let facet_lower = trimmed.to_lowercase();
            if combined_lower.contains(&facet_lower) {
                return true;
            }
            let facet_canon = canonicalize_phrase(trimmed);
            if !facet_canon.is_empty()
                && (phrase_set.contains(&facet_canon) || token_set.contains(&facet_canon))
            {
                return true;
            }
            let facet_tokens = extract_facet_tokens(trimmed);
            !facet_tokens.is_empty() && facet_tokens.iter().all(|tok| token_set.contains(tok))
        })
        .count()
}

fn merge_unique_strings(dst: &mut Vec<String>, src: &[String], cap: usize) {
    let mut seen: HashSet<String> = dst.iter().map(|s| s.to_lowercase()).collect();
    for item in src {
        if dst.len() >= cap {
            break;
        }
        if seen.insert(item.to_lowercase()) {
            dst.push(item.clone());
        }
    }
}

struct FusionCandidate {
    hit: HippoRetrievalHit,
    rank_w1: Option<usize>,
    rank_w2: Option<usize>,
    best_wave_score: f64,
    fused_score: f64,
}

fn fuse_wave1_and_wave2_hits(
    wave1_hits: &[HippoRetrievalHit],
    wave2_hits: &[HippoRetrievalHit],
    augmented: &HippoDualGraph,
    uncovered_facets: &[String],
    wave2_fusion_weight: f64,
    top_k: usize,
) -> (Vec<HippoRetrievalHit>, Vec<String>) {
    let mut candidates: HashMap<String, FusionCandidate> =
        HashMap::with_capacity(wave1_hits.len() + wave2_hits.len());

    for (idx, hit) in wave1_hits.iter().enumerate() {
        let rank = if hit.rank > 0 { hit.rank } else { idx + 1 };
        let clean_score = if hit.score.is_finite() { hit.score } else { 0.0 };
        candidates
            .entry(hit.passage_id.clone())
            .and_modify(|entry| {
                entry.rank_w1 = Some(entry.rank_w1.map_or(rank, |prev| prev.min(rank)));
                entry.best_wave_score = entry.best_wave_score.max(clean_score);
            })
            .or_insert_with(|| FusionCandidate {
                hit: hit.clone(),
                rank_w1: Some(rank),
                rank_w2: None,
                best_wave_score: clean_score,
                fused_score: 0.0,
            });
    }

    for (idx, hit) in wave2_hits.iter().enumerate() {
        let rank = if hit.rank > 0 { hit.rank } else { idx + 1 };
        let clean_score = if hit.score.is_finite() { hit.score } else { 0.0 };
        candidates
            .entry(hit.passage_id.clone())
            .and_modify(|entry| {
                entry.rank_w2 = Some(entry.rank_w2.map_or(rank, |prev| prev.min(rank)));
                entry.best_wave_score = entry.best_wave_score.max(clean_score);
                entry.hit.ppr_score = entry.hit.ppr_score.max(hit.ppr_score);
                entry.hit.direct_passage_score =
                    entry.hit.direct_passage_score.max(hit.direct_passage_score);
                entry.hit.phrase_bridge_score =
                    entry.hit.phrase_bridge_score.max(hit.phrase_bridge_score);
                merge_unique_strings(
                    &mut entry.hit.matched_triples,
                    &hit.matched_triples,
                    MAX_MERGED_METADATA_PER_HIT,
                );
                merge_unique_strings(
                    &mut entry.hit.matched_phrases,
                    &hit.matched_phrases,
                    MAX_MERGED_METADATA_PER_HIT,
                );
            })
            .or_insert_with(|| FusionCandidate {
                hit: hit.clone(),
                rank_w1: None,
                rank_w2: Some(rank),
                best_wave_score: clean_score,
                fused_score: 0.0,
            });
    }

    let passages_by_id: HashMap<&str, &HippoPassageNode> = augmented
        .passages
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();
    let phrases_by_id: HashMap<&str, &HippoPhraseNode> = augmented
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    let mut ranked: Vec<FusionCandidate> = candidates
        .into_values()
        .map(|mut cand| {
            let rrf_w1 = cand
                .rank_w1
                .map_or(0.0, |r| 1.0 / (WAVE2_RRF_K + r as f64));
            let rrf_w2 = cand
                .rank_w2
                .map_or(0.0, |r| wave2_fusion_weight / (WAVE2_RRF_K + r as f64));
            let facet_bonus = if cand.rank_w2.is_some() {
                let covered = count_covered_uncovered_facets(
                    &cand.hit,
                    passages_by_id.get(cand.hit.passage_id.as_str()).copied(),
                    &phrases_by_id,
                    uncovered_facets,
                );
                covered as f64 * FACET_DISCOVERY_BONUS_PER_FACET
            } else {
                0.0
            };
            let bridge_bonus = if cand.rank_w1.is_none_or(|r| r > 3) {
                match cand.rank_w2 {
                    Some(1) => 0.048,
                    Some(2) => 0.032,
                    _ => 0.0,
                }
            } else {
                0.0
            };
            let total = rrf_w1 + rrf_w2 + facet_bonus + bridge_bonus;
            cand.fused_score = if total.is_finite() { round6(total) } else { 0.0 };
            cand
        })
        .collect();

    ranked.sort_by(|a, b| {
        b.fused_score
            .total_cmp(&a.fused_score)
            .then_with(|| b.best_wave_score.total_cmp(&a.best_wave_score))
            .then_with(|| a.hit.passage_id.cmp(&b.hit.passage_id))
    });
    ranked.truncate(top_k);

    let mut fused_hits = Vec::with_capacity(ranked.len());
    let mut newly_discovered = Vec::new();
    for (idx, mut cand) in ranked.into_iter().enumerate() {
        let fused_rank = idx + 1;
        let is_new_discovery = match cand.rank_w1 {
            None => true,
            Some(w1_rank) => {
                w1_rank > WAVE1_TOP_BASELINE_K
                    && cand.rank_w2.is_some()
                    && fused_rank < w1_rank
            }
        };
        if is_new_discovery {
            newly_discovered.push(cand.hit.passage_id.clone());
        }
        cand.hit.rank = fused_rank;
        cand.hit.score = cand.fused_score;
        fused_hits.push(cand.hit);
    }

    (fused_hits, newly_discovered)
}

fn redact_sufficiency_report(mut report: EvidenceSufficiencyReport) -> EvidenceSufficiencyReport {
    report.covered_facets = report
        .covered_facets
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    report.uncovered_facets = report
        .uncovered_facets
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    report.missing_bridge_terms = report
        .missing_bridge_terms
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    report.trigger_reasons = report
        .trigger_reasons
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    report
}

/// Executes Phase 46 Wave-2 Inhibitory Re-Seeded PPR over an in-memory
/// [`HippoDualGraph`].
///
/// Builds the Phase 44 multi-resolution overlay once, executes Wave-1 with
/// relation-typed conductance + Dentate-Gyrus pattern separation + optional
/// Hebbian plasticity + bi-temporal `as_of`, evaluates evidence sufficiency,
/// and triggers an in-memory inhibitory Wave-2 re-seeded PPR pass whenever
/// Wave-1 evidence is insufficient.
pub fn query_wave2_hippo(
    graph: &HippoDualGraph,
    req: &Wave2PprRequest,
    synaptic_store: Option<&SynapticWeightStore>,
    allowed_scopes: Option<&[String]>,
) -> Result<Wave2PprResponse> {
    let started = Instant::now();
    let clean = sanitize_wave2_request(req)?;

    let (effective_scopes, scoped_owned) =
        if allowed_scopes.is_some() || clean.conductance.base.namespace.is_some() {
            let scopes = crate::brain::tokens::narrow_scopes(
                clean.conductance.base.namespace.as_deref(),
                allowed_scopes,
            )?;
            let filtered = filter_hippo_dual_graph_by_scopes(graph, scopes.as_deref())?;
            (scopes, Some(filtered))
        } else {
            (None, None)
        };
    let scoped_graph = scoped_owned.as_ref().unwrap_or(graph);

    let (augmented, overlay) = attach_multiresolution_overlay(
        scoped_graph,
        &SupernodeConfig::default(),
        &PatternCompletionConfig::default(),
    );
    let supernodes_used = overlay.supernodes.len();
    let latent_bridges_used = overlay.latent_bridges.len();

    let wave1 = query_hippo_with_conductance_and_plasticity(
        &augmented,
        &clean.conductance,
        synaptic_store,
        effective_scopes.as_deref(),
    )?;
    let wave1_hits_count = wave1.response.hits.len();

    let sufficiency_before = assess_evidence_sufficiency(
        &clean.conductance.base.query,
        &wave1.response,
        Some(&augmented),
        &clean.wave2_config,
    );

    let (mr_en, mr_th) = format_multiresolution_trace(&overlay);

    if !clean.wave2_config.enabled || !sufficiency_before.needs_wave2 {
        let sufficiency_before = redact_sufficiency_report(sufficiency_before);
        let (safe_query, _) = redact_secrets(&clean.conductance.base.query);
        let (w2_en, w2_th) =
            format_wave2_trace(&sufficiency_before, &sufficiency_before, false, 0);
        let mut trace_en = wave1.response.trace_en;
        let mut trace_th = wave1.response.trace_th;
        append_trace(&mut trace_en, &mr_en);
        append_trace(&mut trace_en, &w2_en);
        append_trace(&mut trace_th, &mr_th);
        append_trace(&mut trace_th, &w2_th);
        let (trace_en, _) = redact_secrets(&trace_en);
        let (trace_th, _) = redact_secrets(&trace_th);

        return Ok(Wave2PprResponse {
            query: safe_query,
            detected_intent: wave1.detected_intent,
            wave1_hits_count,
            wave2_triggered: false,
            newly_discovered_passages: Vec::new(),
            sufficiency_after: sufficiency_before.clone(),
            sufficiency_before,
            supernodes_used,
            latent_bridges_used,
            hits: wave1.response.hits,
            trace_en,
            trace_th,
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    let saturated_passages: HashSet<&str> = wave1
        .response
        .hits
        .iter()
        .take(SATURATED_WAVE1_INHIBIT_TOP_N)
        .map(|h| h.passage_id.as_str())
        .collect();

    let inhibited_graph = build_wave2_inhibited_graph(
        &augmented,
        &saturated_passages,
        clean.wave2_config.inhibition_factor,
    );

    let wave2_query = build_wave2_reseed_query(
        &clean.conductance.base.query,
        &sufficiency_before,
        clean.wave2_config.max_bridge_terms,
    );

    let mut wave2_cond_req = clean.conductance.clone();
    wave2_cond_req.base.query = wave2_query;
    wave2_cond_req.base.top_k = clean
        .conductance
        .base
        .top_k
        .saturating_mul(2)
        .clamp(1, MAX_PROSPECTIVE_TOP_K);
    wave2_cond_req.pattern_separation.enabled = true;

    let wave2 = query_hippo_with_conductance_and_plasticity(
        &inhibited_graph,
        &wave2_cond_req,
        synaptic_store,
        effective_scopes.as_deref(),
    )?;

    let (fused_hits, newly_discovered_passages) = fuse_wave1_and_wave2_hits(
        &wave1.response.hits,
        &wave2.response.hits,
        &augmented,
        &sufficiency_before.uncovered_facets,
        clean.wave2_config.wave2_fusion_weight,
        clean.conductance.base.top_k,
    );

    let mut fused_resp = wave1.response.clone();
    fused_resp.hits = fused_hits.clone();
    if !wave2.response.hits.is_empty()
        && wave2.response.ppr_entropy.is_finite()
        && wave2.response.ppr_entropy > 0.0
    {
        fused_resp.ppr_entropy = if fused_resp.ppr_entropy.is_finite() && fused_resp.ppr_entropy > 0.0
        {
            fused_resp.ppr_entropy.min(wave2.response.ppr_entropy)
        } else {
            wave2.response.ppr_entropy
        };
    }

    let sufficiency_after = assess_evidence_sufficiency(
        &clean.conductance.base.query,
        &fused_resp,
        Some(&augmented),
        &clean.wave2_config,
    );

    let sufficiency_before = redact_sufficiency_report(sufficiency_before);
    let sufficiency_after = redact_sufficiency_report(sufficiency_after);
    let (safe_query, _) = redact_secrets(&clean.conductance.base.query);

    let (w2_en, w2_th) = format_wave2_trace(
        &sufficiency_before,
        &sufficiency_after,
        true,
        newly_discovered_passages.len(),
    );

    let mut trace_en = wave1.response.trace_en;
    let mut trace_th = wave1.response.trace_th;
    append_trace(&mut trace_en, &mr_en);
    append_trace(&mut trace_en, &w2_en);
    append_trace(&mut trace_th, &mr_th);
    append_trace(&mut trace_th, &w2_th);
    let (trace_en, _) = redact_secrets(&trace_en);
    let (trace_th, _) = redact_secrets(&trace_th);

    Ok(Wave2PprResponse {
        query: safe_query,
        detected_intent: wave1.detected_intent,
        wave1_hits_count,
        wave2_triggered: true,
        newly_discovered_passages,
        sufficiency_before,
        sufficiency_after,
        supernodes_used,
        latent_bridges_used,
        hits: fused_hits,
        trace_en,
        trace_th,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

/// Fail-closed scoped entry point for Phase 46 Wave-2 Inhibitory Re-Seeded PPR
/// with **zero disk writes**.
///
/// Validates request parameters, enforces fail-closed namespace narrowing via
/// [`crate::brain::tokens::narrow_scopes`], loads the dual-graph and optional
/// Hebbian synaptic weights read-only (`persist = false`), and delegates
/// scope filtering + retrieval to [`query_wave2_hippo`].
pub fn query_wave2_hippo_scoped(
    paths: &StorePaths,
    req: &Wave2PprRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<Wave2PprResponse> {
    let clean = sanitize_wave2_request(req)?;
    let effective_scopes = crate::brain::tokens::narrow_scopes(
        clean.conductance.base.namespace.as_deref(),
        allowed_scopes,
    )?;

    let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
    let synaptic_store = load_synaptic_store(paths).ok().flatten();

    query_wave2_hippo(
        &graph,
        &clean,
        synaptic_store.as_ref(),
        effective_scopes.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument};
    use crate::graphrag::hippo::adjacency::build_hippo_adjacency;
    use crate::graphrag::hippo::builder::compute_dual_graph_stats;
    use crate::graphrag::hippo::conductance_types::{ConductanceQueryRequest, HippoQueryIntent};
    use crate::graphrag::hippo::persistence::hippo_dual_graph_path;
    use crate::graphrag::hippo::query_types::HippoQueryRequest;
    use crate::graphrag::hippo::types::{
        HippoContainmentEdge, HippoDualGraphStats, HippoTriple, HIPPO_DUAL_GRAPH_VERSION,
    };

    fn make_phrase(
        id: &str,
        surface: &str,
        namespace: &str,
        passage_ids: &[&str],
    ) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: surface.to_lowercase(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: passage_ids.len().max(1),
            idf_weight: 2.2,
            namespaces: vec![namespace.to_string()],
            passage_ids: passage_ids.iter().map(|s| (*s).to_string()).collect(),
            degree: 0,
        }
    }

    fn make_passage(
        id: &str,
        doc_id: &str,
        title: &str,
        namespace: &str,
        preview: &str,
        tokens: &[&str],
        phrase_ids: &[&str],
    ) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: format!("chunk:{id}"),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            source_path: None,
            namespace: namespace.to_string(),
            preview: preview.to_string(),
            tokens: tokens.iter().map(|s| (*s).to_string()).collect(),
            token_count: tokens.len(),
            timestamp: Some("2026-12-27T00:00:00Z".to_string()),
            phrase_ids: phrase_ids.iter().map(|s| (*s).to_string()).collect(),
            is_superseded: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_triple(
        id: &str,
        subject_id: &str,
        subject: &str,
        predicate: &str,
        object_id: &str,
        object: &str,
        passage_id: &str,
        namespace: &str,
    ) -> HippoTriple {
        HippoTriple {
            id: id.to_string(),
            subject_id: subject_id.to_string(),
            subject: subject.to_string(),
            predicate: predicate.to_string(),
            object_id: object_id.to_string(),
            object: object.to_string(),
            passage_id: passage_id.to_string(),
            chunk_id: format!("chunk:{passage_id}"),
            doc_id: format!("doc:{passage_id}"),
            namespace: namespace.to_string(),
            confidence: 0.92,
            relation_family: "factual".to_string(),
            temporal_status: "active".to_string(),
            valid_from: None,
            valid_until: None,
        }
    }

    fn finalize_graph(
        mut phrases: Vec<HippoPhraseNode>,
        passages: Vec<HippoPassageNode>,
        triples: Vec<HippoTriple>,
        containment_edges: Vec<HippoContainmentEdge>,
    ) -> HippoDualGraph {
        let adjacency = build_hippo_adjacency(
            &mut phrases,
            &passages,
            &triples,
            &[],
            &containment_edges,
        );
        let mut graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges: Vec::new(),
            containment_edges,
            adjacency,
            stats: HippoDualGraphStats::default(),
        };
        graph.stats = compute_dual_graph_stats(&graph, 0);
        graph
    }

    /// Builds a 2-hop graph where `KraitVault` (Hop-2) is hidden behind
    /// `NagaGateway` (Hop-1) via bridge entities `RelayBridge` and `ViperProxy`.
    fn build_multihop_naga_krait_graph() -> HippoDualGraph {
        let ns = "work";
        let phrases = vec![
            make_phrase(
                "phrase:nagagateway",
                "NagaGateway",
                ns,
                &["passage:hop1_a", "passage:hop1_b"],
            ),
            make_phrase(
                "phrase:ingress",
                "Ingress",
                ns,
                &["passage:hop1_a", "passage:hop1_b"],
            ),
            make_phrase(
                "phrase:routing",
                "Routing",
                ns,
                &["passage:hop1_a", "passage:hop1_b"],
            ),
            make_phrase(
                "phrase:telemetry",
                "Telemetry",
                ns,
                &["passage:hop1_a", "passage:hop1_b"],
            ),
            make_phrase(
                "phrase:relaybridge",
                "RelayBridge",
                ns,
                &["passage:hop1_a", "passage:hop2_vault"],
            ),
            make_phrase(
                "phrase:viperproxy",
                "ViperProxy",
                ns,
                &["passage:hop1_b", "passage:hop2_vault"],
            ),
            make_phrase(
                "phrase:kraitvault",
                "KraitVault",
                ns,
                &["passage:hop2_vault"],
            ),
            make_phrase(
                "phrase:cipherenclave",
                "CipherEnclave",
                ns,
                &["passage:hop2_vault"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:hop1_a",
                "doc-hop1-a",
                "NagaGateway Ingress Routing Telemetry",
                ns,
                "NagaGateway ingress routing telemetry forwards traffic through RelayBridge across canary mesh shards.",
                &[
                    "nagagateway",
                    "ingress",
                    "routing",
                    "telemetry",
                    "relaybridge",
                    "canary",
                    "mesh",
                    "shards",
                    "failover",
                ],
                &[
                    "phrase:nagagateway",
                    "phrase:ingress",
                    "phrase:routing",
                    "phrase:telemetry",
                    "phrase:relaybridge",
                ],
            ),
            make_passage(
                "passage:hop1_b",
                "doc-hop1-b",
                "NagaGateway Ingress Routing Telemetry Pools",
                ns,
                "NagaGateway ingress routing telemetry tunes ViperProxy backoff pools and circuit breaker quorum.",
                &[
                    "nagagateway",
                    "ingress",
                    "routing",
                    "telemetry",
                    "viperproxy",
                    "backoff",
                    "circuit",
                    "breaker",
                    "quorum",
                ],
                &[
                    "phrase:nagagateway",
                    "phrase:ingress",
                    "phrase:routing",
                    "phrase:telemetry",
                    "phrase:viperproxy",
                ],
            ),
            make_passage(
                "passage:hop2_vault",
                "doc-hop2-vault",
                "KraitVault CipherEnclave Storage",
                ns,
                "KraitVault seals secrets inside CipherEnclave behind RelayBridge and ViperProxy attestation.",
                &[
                    "kraitvault",
                    "cipherenclave",
                    "relaybridge",
                    "viperproxy",
                    "seals",
                    "attestation",
                    "enclave",
                ],
                &[
                    "phrase:kraitvault",
                    "phrase:cipherenclave",
                    "phrase:relaybridge",
                    "phrase:viperproxy",
                ],
            ),
        ];

        let triples = vec![
            make_triple(
                "triple:naga_relay",
                "phrase:nagagateway",
                "NagaGateway",
                "ROUTES_VIA",
                "phrase:relaybridge",
                "RelayBridge",
                "passage:hop1_a",
                ns,
            ),
            make_triple(
                "triple:naga_viper",
                "phrase:nagagateway",
                "NagaGateway",
                "PROXIES_TO",
                "phrase:viperproxy",
                "ViperProxy",
                "passage:hop1_b",
                ns,
            ),
            make_triple(
                "triple:relay_krait",
                "phrase:relaybridge",
                "RelayBridge",
                "CONNECTS_TO",
                "phrase:kraitvault",
                "KraitVault",
                "passage:hop2_vault",
                ns,
            ),
            make_triple(
                "triple:viper_krait",
                "phrase:viperproxy",
                "ViperProxy",
                "STORES_IN",
                "phrase:kraitvault",
                "KraitVault",
                "passage:hop2_vault",
                ns,
            ),
            make_triple(
                "triple:krait_cipher",
                "phrase:kraitvault",
                "KraitVault",
                "SEALS_WITH",
                "phrase:cipherenclave",
                "CipherEnclave",
                "passage:hop2_vault",
                ns,
            ),
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:nagagateway".to_string(),
                passage_id: "passage:hop1_a".to_string(),
                weight: 2.5,
                mentions: 3,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:ingress".to_string(),
                passage_id: "passage:hop1_a".to_string(),
                weight: 1.8,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:routing".to_string(),
                passage_id: "passage:hop1_a".to_string(),
                weight: 1.8,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:telemetry".to_string(),
                passage_id: "passage:hop1_a".to_string(),
                weight: 1.8,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:relaybridge".to_string(),
                passage_id: "passage:hop1_a".to_string(),
                weight: 1.2,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:nagagateway".to_string(),
                passage_id: "passage:hop1_b".to_string(),
                weight: 2.4,
                mentions: 3,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:ingress".to_string(),
                passage_id: "passage:hop1_b".to_string(),
                weight: 1.8,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:routing".to_string(),
                passage_id: "passage:hop1_b".to_string(),
                weight: 1.8,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:telemetry".to_string(),
                passage_id: "passage:hop1_b".to_string(),
                weight: 1.8,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:viperproxy".to_string(),
                passage_id: "passage:hop1_b".to_string(),
                weight: 1.2,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:kraitvault".to_string(),
                passage_id: "passage:hop2_vault".to_string(),
                weight: 2.0,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:relaybridge".to_string(),
                passage_id: "passage:hop2_vault".to_string(),
                weight: 1.4,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:viperproxy".to_string(),
                passage_id: "passage:hop2_vault".to_string(),
                weight: 1.4,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:cipherenclave".to_string(),
                passage_id: "passage:hop2_vault".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
        ];

        finalize_graph(phrases, passages, triples, containment_edges)
    }

    fn build_single_facet_sufficient_graph() -> HippoDualGraph {
        let ns = "work";
        let phrases = vec![
            make_phrase(
                "phrase:solariskernel",
                "SolarisKernel",
                ns,
                &["passage:primary", "passage:secondary"],
            ),
            make_phrase(
                "phrase:scheduler",
                "Scheduler",
                ns,
                &["passage:primary"],
            ),
            make_phrase(
                "phrase:unrelated_alpha",
                "UnrelatedAlpha",
                ns,
                &["passage:noise1"],
            ),
            make_phrase(
                "phrase:unrelated_beta",
                "UnrelatedBeta",
                ns,
                &["passage:noise2"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:primary",
                "doc-primary",
                "SolarisKernel Core Architecture",
                ns,
                "SolarisKernel SolarisKernel scheduler isolates real-time tick budgets with deterministic dispatch.",
                &[
                    "solariskernel",
                    "scheduler",
                    "realtime",
                    "budgets",
                    "dispatch",
                ],
                &["phrase:solariskernel", "phrase:scheduler"],
            ),
            make_passage(
                "passage:secondary",
                "doc-secondary",
                "SolarisKernel Release Notes",
                ns,
                "SolarisKernel release changelog notes minor diagnostics adjustments.",
                &["solariskernel", "changelog", "diagnostics", "notes"],
                &["phrase:solariskernel"],
            ),
            make_passage(
                "passage:noise1",
                "doc-noise1",
                "UnrelatedAlpha Report",
                ns,
                "UnrelatedAlpha quarterly inventory spreadsheet summary.",
                &["unrelatedalpha", "inventory", "spreadsheet"],
                &["phrase:unrelated_alpha"],
            ),
            make_passage(
                "passage:noise2",
                "doc-noise2",
                "UnrelatedBeta Memo",
                ns,
                "UnrelatedBeta cafeteria schedule update.",
                &["unrelatedbeta", "cafeteria", "schedule"],
                &["phrase:unrelated_beta"],
            ),
        ];

        let triples = vec![make_triple(
            "triple:solaris_sched",
            "phrase:solariskernel",
            "SolarisKernel",
            "RUNS",
            "phrase:scheduler",
            "Scheduler",
            "passage:primary",
            ns,
        )];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:solariskernel".to_string(),
                passage_id: "passage:primary".to_string(),
                weight: 6.5,
                mentions: 5,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:scheduler".to_string(),
                passage_id: "passage:primary".to_string(),
                weight: 2.0,
                mentions: 2,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:solariskernel".to_string(),
                passage_id: "passage:secondary".to_string(),
                weight: 0.4,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:unrelated_alpha".to_string(),
                passage_id: "passage:noise1".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:unrelated_beta".to_string(),
                passage_id: "passage:noise2".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: true,
            },
        ];

        finalize_graph(phrases, passages, triples, containment_edges)
    }

    fn sample_doc(id: &str, title: &str, namespace: &str, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-27T00:00:00Z".to_string(),
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            content_hash: format!("doc-hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn sample_chunk(
        id: &str,
        doc_id: &str,
        doc_title: &str,
        namespace: &str,
        text: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            section: "overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 16,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-12-27T00:00:00Z".to_string(),
            content_hash: format!("chunk-hash-{id}"),
        }
    }

    #[test]
    fn wave2_triggers_on_multihop_and_discovers_hidden_kraitvault_hop2() {
        let graph = build_multihop_naga_krait_graph();
        let req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "NagaGateway ingress routing telemetry KraitVault".to_string(),
                    top_k: 2,
                    ..HippoQueryRequest::default()
                },
                intent_override: Some(HippoQueryIntent::MultiHop),
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };

        let resp = query_wave2_hippo(&graph, &req, None, None).expect("wave2 multihop query");

        assert!(resp.wave2_triggered, "Wave-2 must trigger when Hop-2 KraitVault is missing from Wave-1 top-2");
        assert!(
            resp.hits.iter().any(|h| h.passage_id == "passage:hop2_vault"),
            "Wave-2 must bring hidden Hop-2 KraitVault passage into final top-k; hits={:?}",
            resp.hits.iter().map(|h| &h.passage_id).collect::<Vec<_>>()
        );
        assert!(
            resp.newly_discovered_passages
                .iter()
                .any(|id| id == "passage:hop2_vault"),
            "newly_discovered_passages must record passage:hop2_vault"
        );
        assert!(
            resp.sufficiency_after.facet_coverage_ratio
                >= resp.sufficiency_before.facet_coverage_ratio,
            "facet coverage must not decrease after Wave-2 ({} -> {})",
            resp.sufficiency_before.facet_coverage_ratio,
            resp.sufficiency_after.facet_coverage_ratio
        );
        assert_eq!(resp.hits.len(), 2);
        assert_eq!(resp.hits[0].rank, 1);
        assert_eq!(resp.hits[1].rank, 2);
        assert!(resp.trace_en.contains("Wave-2 Inhibitory PPR:"));
        assert!(resp.trace_th.contains("Wave-2 Inhibitory PPR:"));
    }

    #[test]
    fn wave2_stays_skipped_on_sufficient_single_facet_fast_path() {
        let graph = build_single_facet_sufficient_graph();
        let req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "SolarisKernel".to_string(),
                    top_k: 4,
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };

        let resp = query_wave2_hippo(&graph, &req, None, None).expect("wave2 fast-path query");

        assert!(
            !resp.wave2_triggered,
            "Wave-2 must stay skipped on sufficient single-facet query; reasons={:?}",
            resp.sufficiency_before.trigger_reasons
        );
        assert!(resp.newly_discovered_passages.is_empty());
        assert_eq!(resp.sufficiency_before, resp.sufficiency_after);
        assert!(resp.hits.len() >= 2);
        assert!(resp.trace_en.contains("Wave-2 skipped"));
        assert!(resp.trace_th.contains("ข้าม Wave-2"));
    }

    #[test]
    fn query_wave2_hippo_scoped_enforces_fail_closed_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let docs = [
            sample_doc(
                "doc-w1",
                "Work NagaGateway Router",
                "work",
                "NagaGateway routes traffic through RelayBridge in namespace work.",
            ),
            sample_doc(
                "doc-w2",
                "Work KraitVault Store",
                "work",
                "KraitVault connects through RelayBridge for encrypted work backups.",
            ),
            sample_doc(
                "doc-s1",
                "Secret Vault Alpha",
                "secret",
                "ClassifiedToken999 protects SecretKraitVault keys in namespace secret.",
            ),
        ];
        let chunks = [
            sample_chunk(
                "chunk-w1",
                "doc-w1",
                "Work NagaGateway Router",
                "work",
                "NagaGateway routes traffic through RelayBridge in namespace work.",
            ),
            sample_chunk(
                "chunk-w2",
                "doc-w2",
                "Work KraitVault Store",
                "work",
                "KraitVault connects through RelayBridge for encrypted work backups.",
            ),
            sample_chunk(
                "chunk-s1",
                "doc-s1",
                "Secret Vault Alpha",
                "secret",
                "ClassifiedToken999 protects SecretKraitVault keys in namespace secret.",
            ),
        ];

        let doc_lines: String = docs
            .iter()
            .map(|d| format!("{}\n", serde_json::to_string(d).unwrap()))
            .collect();
        let chunk_lines: String = chunks
            .iter()
            .map(|c| format!("{}\n", serde_json::to_string(c).unwrap()))
            .collect();
        std::fs::write(documents_file(&paths), doc_lines).unwrap();
        std::fs::write(chunks_file(&paths), chunk_lines).unwrap();

        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        let work_scope = ["work".to_string()];
        let req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "NagaGateway KraitVault".to_string(),
                    top_k: 4,
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };

        let resp = query_wave2_hippo_scoped(&paths, &req, Some(&work_scope))
            .expect("scoped wave2 query");
        assert!(!resp.hits.is_empty());
        assert!(resp.hits.iter().all(|h| h.namespace == "work"));
        assert!(!resp.trace_en.contains("ClassifiedToken999"));
        assert!(!resp.trace_th.contains("ClassifiedToken999"));
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Cross-namespace request must fail closed with zero disk writes.
        let cross_req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "ClassifiedToken999".to_string(),
                    namespace: Some("secret".to_string()),
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };
        assert!(query_wave2_hippo_scoped(&paths, &cross_req, Some(&work_scope)).is_err());
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Empty allowed scopes must fail closed with zero disk writes.
        let empty_scopes: [String; 0] = [];
        assert!(query_wave2_hippo_scoped(&paths, &req, Some(&empty_scopes)).is_err());
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Invalid NUL-byte query fails validation before disk access.
        let bad_req = Wave2PprRequest {
            conductance: ConductanceQueryRequest {
                base: HippoQueryRequest {
                    query: "bad\0query".to_string(),
                    ..HippoQueryRequest::default()
                },
                ..ConductanceQueryRequest::default()
            },
            wave2_config: Wave2PprConfig::default(),
        };
        assert!(query_wave2_hippo_scoped(&paths, &bad_req, Some(&work_scope)).is_err());
    }

    #[test]
    fn inhibited_graph_attenuates_incident_edges_and_recomputes_out_weight_sum() {
        let base = build_multihop_naga_krait_graph();
        let orig_hop1_sum = base
            .adjacency
            .out_weight_sum
            .get("passage:hop1_a")
            .copied()
            .unwrap_or(0.0);
        assert!(orig_hop1_sum > 0.0);

        let inhibited_set: HashSet<&str> = ["passage:hop1_a"].into_iter().collect();
        let inhibited = build_wave2_inhibited_graph(&base, &inhibited_set, 0.15);

        let new_hop1_sum = inhibited
            .adjacency
            .out_weight_sum
            .get("passage:hop1_a")
            .copied()
            .unwrap_or(0.0);
        assert!(new_hop1_sum < orig_hop1_sum * 0.25);

        // Original graph must remain completely untouched.
        assert_eq!(
            base.adjacency.out_weight_sum.get("passage:hop1_a").copied(),
            Some(orig_hop1_sum)
        );
    }
}
