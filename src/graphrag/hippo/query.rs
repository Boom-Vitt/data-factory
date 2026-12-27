//! Main query orchestrator for PanyaForge's Neuro-Hippocampal Dual-Graph
//! (Phase 42: HippoRAG v2 Faithful + PanyaForge Enhanced retrieval).
//!
//! Coordinates Recognition Memory triple pruning, dual phrase+passage seeding
//! (including 1-hop synonymy bridging), Dual-Seeded Personalized PageRank,
//! bi-temporal supersession demotion, bilingual reasoning traces, and
//! fail-closed zero-write namespace scoping.

use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crate::config::StorePaths;
use crate::rag::tokenizer::{expand_query_tokens, is_stopword, tokenize_normalized};

use super::explain::format_hippo_trace;
use super::passage_seeder::score_passages_for_query;
use super::persistence::load_or_build_hippo_dual_graph_with_persist;
use super::phrase_index::canonicalize_phrase;
use super::ppr::run_dual_seeded_ppr;
use super::query_types::{
    HippoPprConfig, HippoQueryRequest, HippoQueryResponse, HippoRetrievalHit, HippoRetrievalMode,
    HippoSynonymBridge, MAX_HIPPO_QUERY_BYTES,
};
use super::recognition::filter_recognition_memory;
use super::scoping::filter_hippo_dual_graph_by_scopes;
use super::types::{HippoDualGraph, HippoPhraseNode};

/// Discount applied when propagating direct phrase seeds across 1-hop synonymy edges.
const SYNONYM_SEED_DISCOUNT: f64 = 0.75;
/// PPR transition demotion factor for superseded edges in `PanyaForgeEnhanced` mode.
const ENHANCED_SUPERSEDED_EDGE_FACTOR: f64 = 0.25;
/// Passage freshness multiplier applied to superseded passages in `PanyaForgeEnhanced` mode.
const ENHANCED_SUPERSEDED_PASSAGE_FACTOR: f64 = 0.45;
/// Maximum `top_phrases` entries included in a `HippoQueryResponse`.
const MAX_TOP_PHRASES: usize = 10;
/// Maximum `matched_triples` attached per passage hit.
const MAX_MATCHED_TRIPLES_PER_HIT: usize = 8;
/// Maximum `matched_phrases` attached per passage hit.
const MAX_MATCHED_PHRASES_PER_HIT: usize = 8;
/// Maximum total synonym bridges recorded in `recognition.synonym_bridges_used`.
const MAX_RECORDED_SYNONYM_BRIDGES: usize = 16;

/// Blend weights combining normalized PPR, direct lexical passage, and phrase-bridge signals.
const WEIGHT_PPR: f64 = 0.52;
const WEIGHT_DIRECT_PASSAGE: f64 = 0.33;
const WEIGHT_PHRASE_BRIDGE: f64 = 0.15;

#[inline]
fn sanitize_non_neg(value: f64) -> f64 {
    if value.is_finite() && value > 0.0 {
        value
    } else {
        0.0
    }
}

#[inline]
fn contains_non_spacing_script(s: &str) -> bool {
    s.chars().any(|ch| {
        ('\u{0E00}'..='\u{0E7F}').contains(&ch)
            || ('\u{3040}'..='\u{30FF}').contains(&ch)
            || ('\u{4E00}'..='\u{9FFF}').contains(&ch)
    })
}

fn empty_response(query: String, mode: HippoRetrievalMode, started: Instant) -> HippoQueryResponse {
    let mut resp = HippoQueryResponse {
        query,
        mode,
        elapsed_ms: started.elapsed().as_millis() as u64,
        ..HippoQueryResponse::default()
    };
    let (trace_en, trace_th) = format_hippo_trace(&resp);
    resp.trace_en = trace_en;
    resp.trace_th = trace_th;
    resp
}

fn phrase_specificity_weight(
    graph: &HippoDualGraph,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    phrase_id: &str,
) -> (f64, usize) {
    let adj_deg = graph
        .adjacency
        .neighbors
        .get(phrase_id)
        .map_or(0, Vec::len);
    match phrase_by_id.get(phrase_id) {
        Some(node) => {
            let idf = if node.idf_weight.is_finite() && node.idf_weight > 0.0 {
                node.idf_weight
            } else {
                1.0
            };
            let deg = node.degree.max(adj_deg);
            (idf, deg)
        }
        None => (1.0, adj_deg),
    }
}

fn extract_content_tokens(text: &str) -> Vec<String> {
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

fn phrase_query_match_strength(
    phrase: &HippoPhraseNode,
    query_lower: &str,
    query_canon: &str,
    raw_query_tokens: &BTreeSet<String>,
    expanded_query_tokens: &BTreeSet<String>,
) -> f64 {
    let mut best = 0.0_f64;

    let mut forms: Vec<String> = Vec::with_capacity(1 + phrase.aliases.len());
    if !phrase.canonical.is_empty() {
        forms.push(phrase.canonical.clone());
    } else {
        let canon = canonicalize_phrase(&phrase.surface);
        if !canon.is_empty() {
            forms.push(canon);
        }
    }
    for alias in &phrase.aliases {
        let canon = canonicalize_phrase(alias);
        if !canon.is_empty() && !forms.iter().any(|existing| existing == &canon) {
            forms.push(canon);
        }
    }

    for form in &forms {
        if form == query_canon {
            best = best.max(1.5);
            continue;
        }

        if contains_non_spacing_script(form)
            && form.chars().count() >= 2
            && (query_lower.contains(form.as_str()) || query_canon.contains(form.as_str()))
        {
            best = best.max(1.25);
        }

        let form_tokens = extract_content_tokens(form);
        if form_tokens.is_empty() {
            continue;
        }

        let raw_hits = form_tokens
            .iter()
            .filter(|tok| raw_query_tokens.contains(tok.as_str()))
            .count();
        if raw_hits == form_tokens.len() {
            best = best.max(1.2);
            continue;
        }
        if raw_hits > 0 {
            let ratio = raw_hits as f64 / form_tokens.len() as f64;
            let score = if ratio >= 0.5 {
                0.85 * ratio
            } else if form_tokens.len() >= 4 && raw_hits == 1 {
                0.20 * ratio
            } else {
                0.45 * ratio
            };
            best = best.max(score);
            continue;
        }

        let exp_hits = form_tokens
            .iter()
            .filter(|tok| expanded_query_tokens.contains(tok.as_str()))
            .count();
        if exp_hits == form_tokens.len() {
            best = best.max(0.95);
        } else if exp_hits > 0 {
            let ratio = exp_hits as f64 / form_tokens.len() as f64;
            best = best.max(0.50 * ratio);
        }
    }

    best
}

fn phrase_display_label(
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    phrase_id: &str,
) -> String {
    match phrase_by_id.get(phrase_id) {
        Some(node) if !node.surface.trim().is_empty() => node.surface.clone(),
        Some(node) if !node.canonical.trim().is_empty() => node.canonical.clone(),
        _ => phrase_id.to_string(),
    }
}

/// Executes Dual-Graph Recognition Memory + Dual-Seeded PPR retrieval over an
/// already-loaded (and optionally pre-scoped) [`HippoDualGraph`].
pub fn query_hippo_dual_graph(
    graph: &HippoDualGraph,
    req: &HippoQueryRequest,
) -> HippoQueryResponse {
    let started = Instant::now();

    let clean_req = match req.sanitized() {
        Ok(valid) => valid,
        Err(_) => {
            let safe_query = if req.query.contains('\0') || req.query.len() > MAX_HIPPO_QUERY_BYTES
            {
                String::new()
            } else {
                req.query.trim().to_string()
            };
            return empty_response(safe_query, req.mode, started);
        }
    };

    let scoped_graph = if let Some(ref ns) = clean_req.namespace {
        match filter_hippo_dual_graph_by_scopes(graph, Some(std::slice::from_ref(ns))) {
            Ok(filtered) => Some(filtered),
            Err(_) => return empty_response(clean_req.query, clean_req.mode, started),
        }
    } else {
        None
    };
    let graph: &HippoDualGraph = scoped_graph.as_ref().unwrap_or(graph);

    if graph.passages.is_empty() {
        return empty_response(clean_req.query, clean_req.mode, started);
    }

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    // 1. Recognition Memory triple filter.
    let mut recognition =
        filter_recognition_memory(graph, &clean_req.query, clean_req.max_recognition_triples);

    // 2. Build phrase seeds from kept triples + direct query-matched phrases + 1-hop synonyms.
    let mut phrase_seeds: BTreeMap<String, f64> = BTreeMap::new();

    for triple in &recognition.kept_triples {
        let t_score = sanitize_non_neg(triple.score);
        if t_score <= 0.0 {
            continue;
        }
        for endpoint in [&triple.subject_id, &triple.object_id] {
            if endpoint.is_empty() {
                continue;
            }
            if !phrase_by_id.contains_key(endpoint.as_str())
                && !graph.adjacency.node_kinds.contains_key(endpoint.as_str())
            {
                continue;
            }
            let (idf, deg) = phrase_specificity_weight(graph, &phrase_by_id, endpoint);
            let contrib = t_score * idf / (1.0 + (deg as f64).ln_1p());
            if contrib.is_finite() && contrib > 0.0 {
                *phrase_seeds.entry(endpoint.clone()).or_insert(0.0) += contrib;
            }
        }
    }

    let query_lower = clean_req.query.to_lowercase();
    let query_canon = canonicalize_phrase(&clean_req.query);
    let raw_query_tokens: BTreeSet<String> =
        extract_content_tokens(&clean_req.query).into_iter().collect();
    let expanded_query_tokens: BTreeSet<String> = expand_query_tokens(&clean_req.query)
        .into_iter()
        .filter(|tok| !is_stopword(tok) && tok.chars().count() >= 2)
        .collect();

    let mut direct_phrase_seeds: BTreeMap<String, f64> = BTreeMap::new();
    for phrase in &graph.phrases {
        if phrase.id.is_empty() {
            continue;
        }
        let strength = phrase_query_match_strength(
            phrase,
            &query_lower,
            &query_canon,
            &raw_query_tokens,
            &expanded_query_tokens,
        );
        if strength <= 0.0 {
            continue;
        }
        let (idf, deg) = phrase_specificity_weight(graph, &phrase_by_id, &phrase.id);
        let contrib = strength * idf / (1.0 + (deg as f64).ln_1p());
        if contrib.is_finite() && contrib > 0.0 {
            *direct_phrase_seeds.entry(phrase.id.clone()).or_insert(0.0) += contrib;
            *phrase_seeds.entry(phrase.id.clone()).or_insert(0.0) += contrib;
        }
    }

    // 1-hop synonym expansion discounted by `0.75 * sim`.
    if !direct_phrase_seeds.is_empty() && !graph.synonym_edges.is_empty() {
        let mut synonym_adj: HashMap<&str, Vec<(&str, f64, &str)>> = HashMap::new();
        for edge in &graph.synonym_edges {
            let sim = sanitize_non_neg(edge.similarity).min(1.0);
            if sim <= 0.0 || edge.phrase_a.is_empty() || edge.phrase_b.is_empty() {
                continue;
            }
            synonym_adj
                .entry(edge.phrase_a.as_str())
                .or_default()
                .push((edge.phrase_b.as_str(), sim, edge.reason.as_str()));
            synonym_adj
                .entry(edge.phrase_b.as_str())
                .or_default()
                .push((edge.phrase_a.as_str(), sim, edge.reason.as_str()));
        }

        let mut seen_bridges: HashSet<(String, String)> = recognition
            .synonym_bridges_used
            .iter()
            .map(|b| {
                let a = b.from_phrase.to_lowercase();
                let c = b.to_phrase.to_lowercase();
                if a <= c {
                    (a, c)
                } else {
                    (c, a)
                }
            })
            .collect();

        for (src_id, base_seed) in &direct_phrase_seeds {
            let Some(neighbors) = synonym_adj.get(src_id.as_str()) else {
                continue;
            };
            let src_label = phrase_display_label(&phrase_by_id, src_id);
            for &(dst_id, sim, reason) in neighbors {
                if !phrase_by_id.contains_key(dst_id)
                    && !graph.adjacency.node_kinds.contains_key(dst_id)
                {
                    continue;
                }
                let discounted = base_seed * SYNONYM_SEED_DISCOUNT * sim;
                if discounted.is_finite() && discounted > 0.0 {
                    *phrase_seeds.entry(dst_id.to_string()).or_insert(0.0) += discounted;
                    if recognition.synonym_bridges_used.len() < MAX_RECORDED_SYNONYM_BRIDGES {
                        let dst_label = phrase_display_label(&phrase_by_id, dst_id);
                        let key_a = src_label.to_lowercase();
                        let key_b = dst_label.to_lowercase();
                        let pair = if key_a <= key_b {
                            (key_a, key_b)
                        } else {
                            (key_b, key_a)
                        };
                        if seen_bridges.insert(pair) {
                            recognition.synonym_bridges_used.push(HippoSynonymBridge {
                                from_phrase: src_label.clone(),
                                to_phrase: dst_label,
                                similarity: sim,
                                reason: reason.to_string(),
                            });
                        }
                    }
                }
            }
        }
    }

    // 3. Direct lexical passage seeds.
    let passage_seeds = score_passages_for_query(graph, &clean_req.query);

    // 4. Configure and run Dual-Seeded PPR.
    let superseded_edge_factor = match clean_req.mode {
        HippoRetrievalMode::HippoV2Faithful => 1.0,
        HippoRetrievalMode::PanyaForgeEnhanced => ENHANCED_SUPERSEDED_EDGE_FACTOR,
    };

    let ppr_cfg = HippoPprConfig {
        alpha: clean_req.damping_alpha,
        max_iterations: clean_req.ppr_iterations,
        tolerance: 1e-6,
        passage_node_weight: clean_req.passage_node_weight,
        superseded_edge_factor,
    };
    let ppr = run_dual_seeded_ppr(graph, &phrase_seeds, &passage_seeds, &ppr_cfg);

    // 5. Pre-index incident phrases and kept triples per passage.
    let mut incident_phrases_by_passage: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(graph.passages.len());
    for passage in &graph.passages {
        let entry = incident_phrases_by_passage
            .entry(passage.id.as_str())
            .or_default();
        for pid in &passage.phrase_ids {
            if !pid.is_empty() {
                entry.insert(pid.as_str());
            }
        }
    }
    for edge in &graph.containment_edges {
        if !edge.passage_id.is_empty() && !edge.phrase_id.is_empty() {
            incident_phrases_by_passage
                .entry(edge.passage_id.as_str())
                .or_default()
                .insert(edge.phrase_id.as_str());
        }
    }
    for triple in &recognition.kept_triples {
        if !triple.passage_id.is_empty() {
            let entry = incident_phrases_by_passage
                .entry(triple.passage_id.as_str())
                .or_default();
            if !triple.subject_id.is_empty() {
                entry.insert(triple.subject_id.as_str());
            }
            if !triple.object_id.is_empty() {
                entry.insert(triple.object_id.as_str());
            }
        }
    }

    let mut triples_by_passage: HashMap<&str, Vec<String>> = HashMap::new();
    for triple in &recognition.kept_triples {
        if triple.passage_id.is_empty() {
            continue;
        }
        let formatted = format!(
            "{} -[{}]-> {}",
            triple.subject, triple.predicate, triple.object
        );
        let list = triples_by_passage
            .entry(triple.passage_id.as_str())
            .or_default();
        if list.len() < MAX_MATCHED_TRIPLES_PER_HIT && !list.contains(&formatted) {
            list.push(formatted);
        }
    }

    // 6. Compute raw signal components per passage, then combine and rank.
    struct RawPassageSignals<'a> {
        passage: &'a super::types::HippoPassageNode,
        ppr_score: f64,
        direct_passage_score: f64,
        phrase_bridge_score: f64,
    }

    let mut raw_signals: Vec<RawPassageSignals<'_>> = Vec::with_capacity(graph.passages.len());
    let mut max_ppr = 0.0_f64;
    let mut max_direct = 0.0_f64;
    let mut max_bridge = 0.0_f64;

    for passage in &graph.passages {
        let ppr_score = sanitize_non_neg(
            ppr.passage_scores
                .get(&passage.id)
                .copied()
                .unwrap_or(0.0),
        );
        let direct_passage_score = sanitize_non_neg(
            passage_seeds
                .get(&passage.id)
                .copied()
                .unwrap_or(0.0),
        );
        let phrase_bridge_score = match incident_phrases_by_passage.get(passage.id.as_str()) {
            Some(pids) if !pids.is_empty() => {
                let sum: f64 = pids
                    .iter()
                    .map(|pid| {
                        sanitize_non_neg(ppr.phrase_scores.get(*pid).copied().unwrap_or(0.0))
                    })
                    .sum();
                sum / (pids.len() as f64).sqrt()
            }
            _ => 0.0,
        };

        max_ppr = max_ppr.max(ppr_score);
        max_direct = max_direct.max(direct_passage_score);
        max_bridge = max_bridge.max(phrase_bridge_score);

        raw_signals.push(RawPassageSignals {
            passage,
            ppr_score,
            direct_passage_score,
            phrase_bridge_score,
        });
    }

    // Pre-compute synonym-expanded query facet groups per whitespace segment so each
    // Thai word and each English identifier count as 1 balanced query facet.
    let mut query_facet_groups: Vec<BTreeSet<String>> = Vec::new();
    for seg in clean_req.query.split_whitespace() {
        let seg_canon = canonicalize_phrase(seg);
        let seg_toks = extract_content_tokens(seg);
        if seg_canon.is_empty() && seg_toks.is_empty() {
            continue;
        }
        let mut group: BTreeSet<String> = BTreeSet::new();
        if !seg_canon.is_empty() {
            group.insert(seg_canon.clone());
        }
        for tok in seg_toks {
            group.insert(tok);
        }
        let seed_keys: Vec<String> = group.iter().cloned().collect();
        for key in seed_keys {
            let key_pid = format!("phrase:{key}");
            for edge in &graph.synonym_edges {
                if edge.phrase_a == key_pid {
                    if let Some(other) = edge.phrase_b.strip_prefix("phrase:") {
                        group.insert(other.to_string());
                        for t in extract_content_tokens(other) {
                            group.insert(t);
                        }
                    }
                } else if edge.phrase_b == key_pid {
                    if let Some(other) = edge.phrase_a.strip_prefix("phrase:") {
                        group.insert(other.to_string());
                        for t in extract_content_tokens(other) {
                            group.insert(t);
                        }
                    }
                }
            }
        }
        if !group.is_empty() {
            query_facet_groups.push(group);
        }
    }

    let mut hits: Vec<HippoRetrievalHit> = Vec::new();
    for sig in raw_signals {
        if sig.ppr_score <= 0.0
            && sig.direct_passage_score <= 0.0
            && sig.phrase_bridge_score <= 0.0
        {
            continue;
        }

        let ppr_norm = if max_ppr > 1e-12 {
            sig.ppr_score / max_ppr
        } else {
            0.0
        };
        let direct_norm = if max_direct > 1e-12 {
            sig.direct_passage_score / max_direct.max(1.0)
        } else {
            0.0
        };
        let bridge_norm = if max_bridge > 1e-12 {
            sig.phrase_bridge_score / max_bridge
        } else {
            0.0
        };

        let mut score = WEIGHT_PPR * ppr_norm
            + WEIGHT_DIRECT_PASSAGE * direct_norm
            + WEIGHT_PHRASE_BRIDGE * bridge_norm;

        // Multi-facet query coherence: reward passages covering more distinct query facets
        // (including 1-hop synonym matches) instead of letting one over-segmented phrase dominate.
        if query_facet_groups.len() >= 2 {
            let p_toks: HashSet<&str> = sig.passage.tokens.iter().map(String::as_str).collect();
            let p_phrases: HashSet<&str> = sig
                .passage
                .phrase_ids
                .iter()
                .filter_map(|pid| pid.strip_prefix("phrase:"))
                .collect();
            let title_lower = sig.passage.doc_title.to_lowercase();
            let matched_facets = query_facet_groups
                .iter()
                .filter(|group| {
                    group.iter().any(|cand| {
                        p_toks.contains(cand.as_str())
                            || p_phrases.contains(cand.as_str())
                            || title_lower.contains(cand.as_str())
                    })
                })
                .count();
            let facet_coverage = matched_facets as f64 / query_facet_groups.len() as f64;
            score *= 0.65 + 0.35 * facet_coverage;
        }

        if clean_req.mode == HippoRetrievalMode::PanyaForgeEnhanced && sig.passage.is_superseded {
            score *= ENHANCED_SUPERSEDED_PASSAGE_FACTOR;
        }

        if !score.is_finite() || score <= 0.0 {
            continue;
        }

        let matched_triples = triples_by_passage
            .get(sig.passage.id.as_str())
            .cloned()
            .unwrap_or_default();

        let matched_phrases = match incident_phrases_by_passage.get(sig.passage.id.as_str()) {
            Some(pids) => {
                let mut scored_phrases: Vec<(String, f64, f64)> = pids
                    .iter()
                    .filter_map(|pid| {
                        let p_score =
                            sanitize_non_neg(ppr.phrase_scores.get(*pid).copied().unwrap_or(0.0));
                        let s_score =
                            sanitize_non_neg(phrase_seeds.get(*pid).copied().unwrap_or(0.0));
                        if p_score > 0.0 || s_score > 0.0 {
                            Some((phrase_display_label(&phrase_by_id, pid), p_score, s_score))
                        } else {
                            None
                        }
                    })
                    .collect();
                scored_phrases.sort_by(|a, b| {
                    b.1.total_cmp(&a.1)
                        .then_with(|| b.2.total_cmp(&a.2))
                        .then_with(|| a.0.cmp(&b.0))
                });
                let mut seen_labels: HashSet<String> = HashSet::new();
                let mut out: Vec<String> = Vec::new();
                for (label, _, _) in scored_phrases {
                    if seen_labels.insert(label.to_lowercase()) {
                        out.push(label);
                        if out.len() >= MAX_MATCHED_PHRASES_PER_HIT {
                            break;
                        }
                    }
                }
                out
            }
            None => Vec::new(),
        };

        hits.push(HippoRetrievalHit {
            rank: 0,
            passage_id: sig.passage.id.clone(),
            chunk_id: sig.passage.chunk_id.clone(),
            doc_id: sig.passage.doc_id.clone(),
            doc_title: sig.passage.doc_title.clone(),
            namespace: sig.passage.namespace.clone(),
            preview: sig.passage.preview.clone(),
            score,
            ppr_score: sig.ppr_score,
            direct_passage_score: sig.direct_passage_score,
            phrase_bridge_score: sig.phrase_bridge_score,
            is_superseded: sig.passage.is_superseded,
            matched_triples,
            matched_phrases,
        });
    }

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.passage_id.cmp(&b.passage_id))
    });
    hits.truncate(clean_req.top_k);
    for (idx, hit) in hits.iter_mut().enumerate() {
        hit.rank = idx + 1;
    }

    // 7. Top 10 phrases by PPR score.
    let mut top_phrases: Vec<(String, f64)> = ppr
        .phrase_scores
        .iter()
        .filter_map(|(pid, &score)| {
            let clean = sanitize_non_neg(score);
            if clean > 0.0 {
                Some((phrase_display_label(&phrase_by_id, pid), clean))
            } else {
                None
            }
        })
        .collect();
    top_phrases.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_phrases.truncate(MAX_TOP_PHRASES);

    let mut resp = HippoQueryResponse {
        query: clean_req.query,
        mode: clean_req.mode,
        hits,
        recognition,
        top_phrases,
        ppr_iterations: ppr.iterations_run,
        ppr_entropy: ppr.passage_entropy,
        phrase_seed_count: ppr.phrase_seed_count,
        passage_seed_count: ppr.passage_seed_count,
        trace_en: String::new(),
        trace_th: String::new(),
        elapsed_ms: started.elapsed().as_millis() as u64,
    };

    let (trace_en, trace_th) = format_hippo_trace(&resp);
    resp.trace_en = trace_en;
    resp.trace_th = trace_th;
    resp
}

/// Fail-closed scoped entry point for dual-graph retrieval.
///
/// Validates request parameters, narrows requested/allowed scopes fail-closed
/// via [`crate::brain::tokens::narrow_scopes`], loads or builds the dual-graph
/// in read-only mode (**zero disk writes**), applies namespace scoping, and
/// executes [`query_hippo_dual_graph`].
pub fn query_hippo_scoped(
    paths: &StorePaths,
    req: &HippoQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<HippoQueryResponse> {
    let mut clean_req = req.sanitized()?;
    let effective_scopes =
        crate::brain::tokens::narrow_scopes(clean_req.namespace.as_deref(), allowed_scopes)?;

    // Read-only queries never persist on cache miss (guaranteeing zero disk writes).
    let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
    let scoped_graph = filter_hippo_dual_graph_by_scopes(&graph, effective_scopes.as_deref())?;
    clean_req.namespace = None;

    Ok(query_hippo_dual_graph(&scoped_graph, &clean_req))
}

/// Convenience facade for Phase 43 conductance + pattern-separation retrieval
/// against an in-memory [`HippoDualGraph`].
///
/// Builds a default [`super::conductance_types::ConductanceQueryRequest`] with
/// relation-typed conductance and Dentate-Gyrus Pattern Separation enabled and
/// delegates to [`super::conductance::query_hippo_with_conductance`].
pub fn query_hippo_v3_fast(
    graph: &HippoDualGraph,
    query: &str,
    top_k: usize,
) -> Result<super::conductance_types::ConductanceQueryResponse> {
    let req = super::conductance_types::ConductanceQueryRequest {
        base: HippoQueryRequest {
            query: query.to_string(),
            top_k,
            ..HippoQueryRequest::default()
        },
        enable_typed_conductance: true,
        pattern_separation: super::conductance_types::PatternSeparationConfig::default(),
        ..super::conductance_types::ConductanceQueryRequest::default()
    };
    super::conductance::query_hippo_with_conductance(graph, &req)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument};
    use crate::graphrag::hippo::adjacency::build_hippo_adjacency;
    use crate::graphrag::hippo::persistence::hippo_dual_graph_path;
    use crate::graphrag::hippo::types::{
        HippoContainmentEdge, HippoDualGraphStats, HippoPassageNode, HippoSynonymEdge, HippoTriple,
        HIPPO_DUAL_GRAPH_VERSION,
    };
    use tempfile::tempdir;

    fn make_phrase(
        id: &str,
        surface: &str,
        canonical: &str,
        idf_weight: f64,
        passage_ids: Vec<&str>,
    ) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: canonical.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: passage_ids.len().max(1),
            idf_weight,
            namespaces: vec!["default".to_string()],
            passage_ids: passage_ids.into_iter().map(str::to_string).collect(),
            degree: 0,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_passage(
        id: &str,
        chunk_id: &str,
        doc_id: &str,
        title: &str,
        preview: &str,
        tokens: Vec<&str>,
        phrase_ids: Vec<&str>,
        is_superseded: bool,
    ) -> HippoPassageNode {
        let token_count = tokens.len();
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: chunk_id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            source_path: None,
            namespace: "default".to_string(),
            preview: preview.to_string(),
            tokens: tokens.into_iter().map(str::to_string).collect(),
            token_count,
            timestamp: Some("2026-12-27T00:00:00Z".to_string()),
            phrase_ids: phrase_ids.into_iter().map(str::to_string).collect(),
            is_superseded,
        }
    }

    fn assemble_graph(
        mut phrases: Vec<HippoPhraseNode>,
        passages: Vec<HippoPassageNode>,
        triples: Vec<HippoTriple>,
        synonym_edges: Vec<HippoSynonymEdge>,
        containment_edges: Vec<HippoContainmentEdge>,
    ) -> HippoDualGraph {
        let adjacency = build_hippo_adjacency(
            &mut phrases,
            &passages,
            &triples,
            &synonym_edges,
            &containment_edges,
        );
        let stats = HippoDualGraphStats {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            phrase_count: phrases.len(),
            passage_count: passages.len(),
            triple_count: triples.len(),
            synonym_edge_count: synonym_edges.len(),
            containment_edge_count: containment_edges.len(),
            total_directed_edges: adjacency.neighbors.values().map(Vec::len).sum(),
            avg_node_degree: 0.0,
            max_hub_degree: phrases.iter().map(|p| p.degree).max().unwrap_or(0),
            max_hub_phrase: None,
            namespaces: vec!["default".to_string()],
            elapsed_ms: 0,
        };
        HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges,
            containment_edges,
            adjacency,
            stats,
        }
    }

    #[test]
    fn faithful_vs_enhanced_demotes_superseded_passages() {
        let phrases = vec![
            make_phrase(
                "phrase:panyaforge",
                "PanyaForge",
                "panyaforge",
                1.8,
                vec!["passage:c-old", "passage:c-new"],
            ),
            make_phrase(
                "phrase:legacystore",
                "LegacyStore",
                "legacystore",
                2.0,
                vec!["passage:c-old"],
            ),
            make_phrase(
                "phrase:modernstore",
                "ModernStore",
                "modernstore",
                2.0,
                vec!["passage:c-new"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:c-old",
                "c-old",
                "doc-old",
                "Legacy Storage Note",
                "PanyaForge uses LegacyStore as primary storage engine.",
                vec![
                    "panyaforge",
                    "uses",
                    "legacystore",
                    "primary",
                    "storage",
                    "engine",
                ],
                vec!["phrase:panyaforge", "phrase:legacystore"],
                true,
            ),
            make_passage(
                "passage:c-new",
                "c-new",
                "doc-new",
                "Current Storage Note",
                "PanyaForge uses ModernStore as primary storage engine.",
                vec![
                    "panyaforge",
                    "uses",
                    "modernstore",
                    "primary",
                    "storage",
                    "engine",
                ],
                vec!["phrase:panyaforge", "phrase:modernstore"],
                false,
            ),
        ];

        let triples = vec![
            HippoTriple {
                id: "triple:old".to_string(),
                subject_id: "phrase:panyaforge".to_string(),
                subject: "PanyaForge".to_string(),
                predicate: "USES".to_string(),
                object_id: "phrase:legacystore".to_string(),
                object: "LegacyStore".to_string(),
                passage_id: "passage:c-old".to_string(),
                chunk_id: "c-old".to_string(),
                doc_id: "doc-old".to_string(),
                namespace: "default".to_string(),
                confidence: 0.95,
                relation_family: "runtime_stack".to_string(),
                temporal_status: "superseded".to_string(),
                valid_from: None,
                valid_until: None,
            },
            HippoTriple {
                id: "triple:new".to_string(),
                subject_id: "phrase:panyaforge".to_string(),
                subject: "PanyaForge".to_string(),
                predicate: "USES".to_string(),
                object_id: "phrase:modernstore".to_string(),
                object: "ModernStore".to_string(),
                passage_id: "passage:c-new".to_string(),
                chunk_id: "c-new".to_string(),
                doc_id: "doc-new".to_string(),
                namespace: "default".to_string(),
                confidence: 0.95,
                relation_family: "runtime_stack".to_string(),
                temporal_status: "active".to_string(),
                valid_from: None,
                valid_until: None,
            },
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:panyaforge".to_string(),
                passage_id: "passage:c-old".to_string(),
                weight: 2.2,
                mentions: 2,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:legacystore".to_string(),
                passage_id: "passage:c-old".to_string(),
                weight: 2.2,
                mentions: 2,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:panyaforge".to_string(),
                passage_id: "passage:c-new".to_string(),
                weight: 2.0,
                mentions: 2,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:modernstore".to_string(),
                passage_id: "passage:c-new".to_string(),
                weight: 2.0,
                mentions: 2,
                in_title: false,
            },
        ];

        let graph = assemble_graph(phrases, passages, triples, Vec::new(), containment_edges);

        let faithful_req = HippoQueryRequest {
            query: "PanyaForge primary storage engine".to_string(),
            mode: HippoRetrievalMode::HippoV2Faithful,
            ..HippoQueryRequest::default()
        };
        let enhanced_req = HippoQueryRequest {
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            ..faithful_req.clone()
        };

        let faithful = query_hippo_dual_graph(&graph, &faithful_req);
        let enhanced = query_hippo_dual_graph(&graph, &enhanced_req);

        assert_eq!(faithful.hits.len(), 2);
        assert_eq!(enhanced.hits.len(), 2);
        assert_eq!(enhanced.hits[0].passage_id, "passage:c-new");
        assert_eq!(enhanced.hits[0].rank, 1);
        assert_eq!(enhanced.hits[1].passage_id, "passage:c-old");
        assert_eq!(enhanced.hits[1].rank, 2);

        let faithful_old = faithful
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:c-old")
            .unwrap();
        let enhanced_old = enhanced
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:c-old")
            .unwrap();

        assert!(faithful_old.is_superseded);
        assert!(enhanced_old.score < faithful_old.score * 0.6);
        assert!(enhanced_old.ppr_score <= faithful_old.ppr_score);
        assert!(!enhanced.trace_en.is_empty());
        assert!(!enhanced.trace_th.is_empty());
    }

    #[test]
    fn synonym_multi_hop_bridges_query_without_triples() {
        let phrases = vec![
            make_phrase("phrase:ฐานข้อมูล", "ฐานข้อมูล", "ฐานข้อมูล", 2.1, vec![]),
            make_phrase(
                "phrase:database",
                "database",
                "database",
                2.1,
                vec!["passage:c-en"],
            ),
            make_phrase(
                "phrase:weather",
                "weather",
                "weather",
                2.1,
                vec!["passage:c-unrelated"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:c-en",
                "c-en",
                "doc-en",
                "Database Architecture",
                "Primary database indexing and replication notes.",
                vec!["primary", "database", "indexing", "replication", "notes"],
                vec!["phrase:database"],
                false,
            ),
            make_passage(
                "passage:c-unrelated",
                "c-unrelated",
                "doc-weather",
                "Weather Note",
                "Local weather forecast for tomorrow.",
                vec!["local", "weather", "forecast", "tomorrow"],
                vec!["phrase:weather"],
                false,
            ),
        ];

        let synonym_edges = vec![HippoSynonymEdge {
            phrase_a: "phrase:ฐานข้อมูล".to_string(),
            phrase_b: "phrase:database".to_string(),
            similarity: 0.92,
            reason: "lexicon_bilingual".to_string(),
        }];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:database".to_string(),
                passage_id: "passage:c-en".to_string(),
                weight: 2.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:weather".to_string(),
                passage_id: "passage:c-unrelated".to_string(),
                weight: 2.5,
                mentions: 1,
                in_title: true,
            },
        ];

        // Deliberately zero triples to verify direct phrase + 1-hop synonym seeding.
        let graph = assemble_graph(phrases, passages, Vec::new(), synonym_edges, containment_edges);

        let req = HippoQueryRequest {
            query: "ฐานข้อมูล".to_string(),
            mode: HippoRetrievalMode::PanyaForgeEnhanced,
            ..HippoQueryRequest::default()
        };
        let resp = query_hippo_dual_graph(&graph, &req);

        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].passage_id, "passage:c-en");
        assert_eq!(resp.hits[0].rank, 1);
        assert!(resp.hits[0].ppr_score > 0.0);
        assert!(resp.hits[0].phrase_bridge_score > 0.0);
        assert!(resp.phrase_seed_count >= 2);
        assert!(!resp.recognition.synonym_bridges_used.is_empty());
        assert!(!resp.top_phrases.is_empty());
        assert!(resp.hits[0]
            .matched_phrases
            .iter()
            .any(|p| p.eq_ignore_ascii_case("database")));
    }

    #[test]
    fn empty_graph_and_blank_query_return_clean_empty_response() {
        let empty_graph = HippoDualGraph::default();
        let req = HippoQueryRequest {
            query: "architecture overview".to_string(),
            ..HippoQueryRequest::default()
        };
        let resp = query_hippo_dual_graph(&empty_graph, &req);
        assert!(resp.hits.is_empty());
        assert!(resp.top_phrases.is_empty());
        assert_eq!(resp.ppr_iterations, 0);
        assert!(!resp.trace_en.is_empty());
        assert!(!resp.trace_th.is_empty());

        let blank_req = HippoQueryRequest {
            query: "   \t  ".to_string(),
            ..HippoQueryRequest::default()
        };
        let blank_resp = query_hippo_dual_graph(&empty_graph, &blank_req);
        assert!(blank_resp.hits.is_empty());
        assert!(blank_resp.query.is_empty());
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
    fn query_hippo_scoped_enforces_fail_closed_scopes_with_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let docs = [
            sample_doc(
                "doc-alpha",
                "Alpha Gateway",
                "alpha",
                "AlphaGateway routes traffic through SharedRouter in namespace alpha.",
            ),
            sample_doc(
                "doc-beta",
                "Beta Archive",
                "beta",
                "BetaArchive connects through SharedRouter in namespace beta.",
            ),
        ];
        let chunks = [
            sample_chunk(
                "chunk-alpha",
                "doc-alpha",
                "Alpha Gateway",
                "alpha",
                "AlphaGateway routes traffic through SharedRouter in namespace alpha.",
            ),
            sample_chunk(
                "chunk-beta",
                "doc-beta",
                "Beta Archive",
                "beta",
                "BetaArchive connects through SharedRouter in namespace beta.",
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

        let alpha_scope = ["alpha".to_string()];
        let req = HippoQueryRequest {
            query: "SharedRouter".to_string(),
            ..HippoQueryRequest::default()
        };

        let scoped_resp = query_hippo_scoped(&paths, &req, Some(&alpha_scope)).unwrap();
        assert!(!scoped_resp.hits.is_empty());
        assert!(scoped_resp.hits.iter().all(|h| h.namespace == "alpha"));
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Cross-scope request must fail closed.
        let cross_req = HippoQueryRequest {
            query: "BetaArchive".to_string(),
            namespace: Some("beta".to_string()),
            ..HippoQueryRequest::default()
        };
        assert!(query_hippo_scoped(&paths, &cross_req, Some(&alpha_scope)).is_err());

        // Empty allowed scopes must fail closed.
        let empty_scopes: [String; 0] = [];
        assert!(query_hippo_scoped(&paths, &req, Some(&empty_scopes)).is_err());

        // Blank query must fail validation.
        let blank_req = HippoQueryRequest {
            query: "   ".to_string(),
            ..HippoQueryRequest::default()
        };
        assert!(query_hippo_scoped(&paths, &blank_req, Some(&alpha_scope)).is_err());

        // Unrestricted read query still performs zero disk writes.
        let full_resp = query_hippo_scoped(&paths, &req, None).unwrap();
        assert_eq!(full_resp.hits.len(), 2);
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());
    }

    #[test]
    fn query_hippo_v3_fast_executes_and_classifies_intent() {
        use crate::graphrag::hippo::conductance_types::HippoQueryIntent;

        let phrases = vec![
            make_phrase(
                "phrase:panyaforge",
                "PanyaForge",
                "panyaforge",
                1.8,
                vec!["passage:c-adr"],
            ),
            make_phrase(
                "phrase:modernstore",
                "ModernStore",
                "modernstore",
                2.0,
                vec!["passage:c-adr"],
            ),
        ];
        let passages = vec![make_passage(
            "passage:c-adr",
            "c-adr",
            "doc-adr",
            "Storage ADR",
            "PanyaForge chose ModernStore for deterministic local persistence.",
            vec![
                "panyaforge",
                "chose",
                "modernstore",
                "deterministic",
                "local",
                "persistence",
            ],
            vec!["phrase:panyaforge", "phrase:modernstore"],
            false,
        )];
        let triples = vec![HippoTriple {
            id: "triple:adr".to_string(),
            subject_id: "phrase:panyaforge".to_string(),
            subject: "PanyaForge".to_string(),
            predicate: "CHOSE".to_string(),
            object_id: "phrase:modernstore".to_string(),
            object: "ModernStore".to_string(),
            passage_id: "passage:c-adr".to_string(),
            chunk_id: "c-adr".to_string(),
            doc_id: "doc-adr".to_string(),
            namespace: "default".to_string(),
            confidence: 0.95,
            relation_family: "decision".to_string(),
            temporal_status: "active".to_string(),
            valid_from: None,
            valid_until: None,
        }];
        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:panyaforge".to_string(),
                passage_id: "passage:c-adr".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:modernstore".to_string(),
                passage_id: "passage:c-adr".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
        ];

        let graph = assemble_graph(phrases, passages, triples, Vec::new(), containment_edges);
        let resp =
            query_hippo_v3_fast(&graph, "Why did PanyaForge make the ModernStore decision?", 5)
                .unwrap();

        assert_eq!(resp.detected_intent, HippoQueryIntent::Causal);
        assert_eq!(resp.conductance_profile.intent, HippoQueryIntent::Causal);
        assert!(resp.pattern_separation.enabled);
        assert!(!resp.response.hits.is_empty());
        assert_eq!(resp.response.hits[0].passage_id, "passage:c-adr");
    }
}
