//! Phase 43 Relation-Typed Bi-Temporal Conductance & Dentate-Gyrus Pattern
//! Separation query orchestrator for PanyaForge's Neuro-Hippocampal Dual-Graph.
//!
//! Coordinates optional bi-temporal `as_of` time-travel filtering, bilingual
//! query intent classification, GABAergic-style inhibitory hub masking,
//! Recognition Memory triple pruning, dual phrase+passage seeding with hub
//! attenuation, relation-typed conductance Personalized PageRank, segment-
//! balanced multi-facet passage scoring, greedy hit orthogonalization,
//! bilingual conductance traces, and fail-closed zero-write namespace scoping.

use anyhow::Result;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crate::config::StorePaths;
use crate::rag::tokenizer::{expand_query_tokens, is_stopword, tokenize_normalized};

use super::conductance_types::{
    ConductanceProfile, ConductanceQueryRequest, ConductanceQueryResponse, PatternSeparationReport,
};
use super::explain::format_conductance_trace;
use super::intent::classify_hippo_query_intent;
use super::passage_seeder::score_passages_for_query;
use super::pattern_separation::{compute_hub_inhibition_map, orthogonalize_ranked_hits};
use super::persistence::load_or_build_hippo_dual_graph_with_persist;
use super::phrase_index::canonicalize_phrase;
use super::plasticity::synaptic_edge_multiplier;
use super::plasticity_store::load_synaptic_store;
use super::plasticity_types::{
    SynapticWeightStore, MAX_SYNAPTIC_MULTIPLIER, MIN_SYNAPTIC_MULTIPLIER,
};
use super::ppr::run_dual_seeded_ppr_with_edge_weight;
use super::query_types::{
    HippoPprConfig, HippoQueryRequest, HippoQueryResponse, HippoRetrievalHit, HippoRetrievalMode,
    HippoSynonymBridge,
};
use super::recognition::filter_recognition_memory;
use super::scoping::filter_hippo_dual_graph_by_scopes;
use super::temporal_filter::filter_dual_graph_as_of;
use super::types::{HippoAdjEntry, HippoDualGraph, HippoPassageNode, HippoPhraseNode};

/// Discount applied when propagating direct phrase seeds across 1-hop synonymy edges.
const SYNONYM_SEED_DISCOUNT: f64 = 0.75;
/// Fallback PPR transition demotion factor for superseded edges when typed conductance is off.
const DEFAULT_SUPERSEDED_EDGE_FACTOR: f64 = 0.25;
/// Passage freshness multiplier applied to superseded passages in non-faithful modes.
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

fn shared_phrase_namespace<'a>(
    phrase_by_id: &HashMap<&str, &'a HippoPhraseNode>,
    a: &str,
    b: &str,
) -> Option<&'a str> {
    let pa: &'a HippoPhraseNode = *phrase_by_id.get(a)?;
    let pb: &'a HippoPhraseNode = *phrase_by_id.get(b)?;
    let mut shared: Option<&'a str> = None;
    for ns_a in &pa.namespaces {
        let na = ns_a.trim();
        if na.is_empty() {
            continue;
        }
        if pb
            .namespaces
            .iter()
            .any(|ns_b| ns_b.trim().eq_ignore_ascii_case(na))
        {
            match shared {
                None => shared = Some(na),
                Some(prev) if prev.eq_ignore_ascii_case(na) => {}
                Some(_) => return None,
            }
        }
    }
    shared
}

/// Computes a gentle `[0.45, 1.85]` multiplier for a passage's direct seeding
/// score from the mean learned synaptic multiplier across its incident phrase
/// edges. Returns `1.0` when no learned incident edges differ from neutral.
fn passage_synaptic_direct_scale(
    store: &SynapticWeightStore,
    passage: &HippoPassageNode,
    incident_phrases: Option<&BTreeSet<&str>>,
    allowed_scopes: Option<&[String]>,
) -> f64 {
    let Some(pids) = incident_phrases else {
        return 1.0;
    };
    let mut syn_sum = 0.0_f64;
    let mut syn_count = 0_usize;
    for &pid in pids {
        let m = synaptic_edge_multiplier(
            store,
            Some(passage.namespace.as_str()),
            passage.id.as_str(),
            pid,
            allowed_scopes,
        );
        if m.is_finite() && m > 0.0 && (m - 1.0).abs() > 1e-6 {
            syn_sum += m;
            syn_count += 1;
        }
    }
    if syn_count == 0 {
        return 1.0;
    }
    let mean_syn = syn_sum / syn_count as f64;
    if (mean_syn - 1.0).abs() > 1e-3 {
        mean_syn.clamp(0.45, 1.85)
    } else {
        1.0
    }
}

/// Executes Phase 43 Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus
/// Pattern Separation retrieval over an already-loaded (and optionally
/// pre-scoped) [`HippoDualGraph`].
pub fn query_hippo_with_conductance(
    graph: &HippoDualGraph,
    req: &ConductanceQueryRequest,
) -> Result<ConductanceQueryResponse> {
    query_hippo_with_conductance_and_plasticity(graph, req, None, None)
}

/// Executes Phase 43 Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus
/// Pattern Separation retrieval with optional Phase 45 Hebbian Synaptic
/// Plasticity edge weighting over an already-loaded (and optionally
/// pre-scoped) [`HippoDualGraph`].
///
/// In [`HippoRetrievalMode::HippoV2Faithful`] mode, Hebbian plasticity is
/// bypassed (`syn_m = 1.0`) so the faithful HippoRAG v2 baseline remains
/// completely unaffected.
pub fn query_hippo_with_conductance_and_plasticity(
    graph: &HippoDualGraph,
    req: &ConductanceQueryRequest,
    synaptic_store: Option<&SynapticWeightStore>,
    allowed_scopes: Option<&[String]>,
) -> Result<ConductanceQueryResponse> {
    let started = Instant::now();
    let clean = req.sanitized()?;

    // 0. Fail-closed namespace scoping before time-travel filtering or PPR.
    let (effective_scopes, scoped_graph) =
        if allowed_scopes.is_some() || clean.base.namespace.is_some() {
            let narrowed = crate::brain::tokens::narrow_scopes(
                clean.base.namespace.as_deref(),
                allowed_scopes,
            )?;
            let filtered = filter_hippo_dual_graph_by_scopes(graph, narrowed.as_deref())?;
            (narrowed, Some(filtered))
        } else {
            (None, None)
        };
    let scoped_base_graph: &HippoDualGraph = scoped_graph.as_ref().unwrap_or(graph);
    let effective_scopes_slice = effective_scopes.as_deref();

    // 1. Optional bi-temporal `as_of` time-travel filter.
    let (filtered_graph, as_of_filtered_passages) = if let Some(as_of) = clean.as_of.as_deref() {
        let (g, removed) = filter_dual_graph_as_of(scoped_base_graph, as_of)?;
        (Some(g), removed)
    } else {
        (None, 0)
    };
    let working_graph: &HippoDualGraph = filtered_graph.as_ref().unwrap_or(scoped_base_graph);

    // 2. Intent classification (honoring explicit `intent_override` with confidence 1.0).
    let (detected_intent, intent_confidence, intent_cues) =
        if let Some(override_intent) = clean.intent_override {
            (override_intent, 1.0, vec!["intent_override".to_string()])
        } else {
            classify_hippo_query_intent(&clean.base.query, clean.as_of.as_deref())
        };

    // 3. Select intent-conditioned relation conductance profile.
    let profile = ConductanceProfile::for_intent(detected_intent);

    if working_graph.passages.is_empty() {
        let mut empty = ConductanceQueryResponse {
            response: HippoQueryResponse {
                query: clean.base.query,
                mode: clean.base.mode,
                elapsed_ms: started.elapsed().as_millis() as u64,
                ..HippoQueryResponse::default()
            },
            detected_intent,
            intent_confidence,
            intent_cues,
            conductance_profile: profile,
            pattern_separation: PatternSeparationReport {
                enabled: clean.pattern_separation.enabled,
                hub_threshold_degree: clean.pattern_separation.min_hub_degree,
                inhibited_hubs: Vec::new(),
                orthogonalized_duplicates: 0,
                superseded_edges_attenuated: 0,
                as_of_filtered_passages,
            },
            as_of: clean.as_of,
        };
        let (trace_en, trace_th) = format_conductance_trace(&empty);
        empty.response.trace_en = trace_en;
        empty.response.trace_th = trace_th;
        return Ok(empty);
    }

    // 4. Dentate-Gyrus GABAergic hub inhibition map.
    let (hub_inhibition, inhibited_hubs, hub_threshold) = compute_hub_inhibition_map(
        working_graph,
        &clean.base.query,
        &clean.pattern_separation,
    );

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = working_graph
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();
    let passages_by_id: HashMap<&str, &HippoPassageNode> = working_graph
        .passages
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    // 5. Recognition Memory triple pruning & direct passage seeding.
    let mut recognition = filter_recognition_memory(
        working_graph,
        &clean.base.query,
        clean.base.max_recognition_triples,
    );
    let passage_seeds = score_passages_for_query(working_graph, &clean.base.query);

    // 6. Build phrase seeds (kept triples + direct query-matched phrases + 1-hop synonyms)
    //    and attenuate hub-inhibited phrase seeds so generic hubs cannot hijack the reset vector.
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
                && !working_graph
                    .adjacency
                    .node_kinds
                    .contains_key(endpoint.as_str())
            {
                continue;
            }
            let (idf, deg) = phrase_specificity_weight(working_graph, &phrase_by_id, endpoint);
            let contrib = t_score * idf / (1.0 + (deg as f64).ln_1p());
            if contrib.is_finite() && contrib > 0.0 {
                *phrase_seeds.entry(endpoint.clone()).or_insert(0.0) += contrib;
            }
        }
    }

    let query_lower = clean.base.query.to_lowercase();
    let query_canon = canonicalize_phrase(&clean.base.query);
    let raw_query_tokens: BTreeSet<String> = extract_content_tokens(&clean.base.query)
        .into_iter()
        .collect();
    let expanded_query_tokens: BTreeSet<String> = expand_query_tokens(&clean.base.query)
        .into_iter()
        .filter(|tok| !is_stopword(tok) && tok.chars().count() >= 2)
        .collect();

    let mut direct_phrase_seeds: BTreeMap<String, f64> = BTreeMap::new();
    for phrase in &working_graph.phrases {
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
        let (idf, deg) = phrase_specificity_weight(working_graph, &phrase_by_id, &phrase.id);
        let contrib = strength * idf / (1.0 + (deg as f64).ln_1p());
        if contrib.is_finite() && contrib > 0.0 {
            *direct_phrase_seeds.entry(phrase.id.clone()).or_insert(0.0) += contrib;
            *phrase_seeds.entry(phrase.id.clone()).or_insert(0.0) += contrib;
        }
    }

    if !direct_phrase_seeds.is_empty() && !working_graph.synonym_edges.is_empty() {
        let mut synonym_adj: HashMap<&str, Vec<(&str, f64, &str)>> = HashMap::new();
        for edge in &working_graph.synonym_edges {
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
            let src_hub = hub_inhibition.get(src_id.as_str()).copied().unwrap_or(1.0);
            for &(dst_id, sim, reason) in neighbors {
                if !phrase_by_id.contains_key(dst_id)
                    && !working_graph.adjacency.node_kinds.contains_key(dst_id)
                {
                    continue;
                }
                let discounted = base_seed * src_hub * SYNONYM_SEED_DISCOUNT * sim;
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

    for (pid, weight) in &mut phrase_seeds {
        let factor = hub_inhibition.get(pid.as_str()).copied().unwrap_or(1.0);
        *weight *= factor;
    }

    // 7. Configure and run relation-typed, hub-inhibited Dual-Seeded PPR.
    let default_passage_weight = HippoQueryRequest::default().passage_node_weight;
    let effective_passage_weight = if clean.enable_typed_conductance
        && (clean.base.passage_node_weight - default_passage_weight).abs() < 1e-9
    {
        (0.5 * clean.base.passage_node_weight + 0.5 * profile.recommended_passage_weight)
            .clamp(0.0, 1.0)
    } else {
        clean.base.passage_node_weight
    };

    let superseded_edge_factor = if clean.base.mode == HippoRetrievalMode::HippoV2Faithful {
        1.0
    } else if clean.enable_typed_conductance {
        profile.superseded_edge_factor
    } else {
        DEFAULT_SUPERSEDED_EDGE_FACTOR
    };

    let ppr_cfg = HippoPprConfig {
        alpha: clean.base.damping_alpha,
        max_iterations: clean.base.ppr_iterations,
        tolerance: 1e-6,
        passage_node_weight: effective_passage_weight,
        superseded_edge_factor,
    };

    let superseded_edges_attenuated = if ppr_cfg.superseded_edge_factor < 1.0 {
        working_graph
            .adjacency
            .neighbors
            .values()
            .flatten()
            .filter(|entry| entry.is_superseded)
            .count()
    } else {
        0
    };

    let active_synaptic_store: Option<&SynapticWeightStore> =
        if clean.base.mode != HippoRetrievalMode::HippoV2Faithful {
            synaptic_store.filter(|store| !store.edges.is_empty())
        } else {
            None
        };

    let passage_ns: HashMap<&str, &str> = if active_synaptic_store.is_some() {
        working_graph
            .passages
            .iter()
            .map(|p| (p.id.as_str(), p.namespace.as_str()))
            .collect()
    } else {
        HashMap::new()
    };

    let triple_pair_ns: HashMap<(&str, &str), Option<&str>> = if active_synaptic_store.is_some() {
        let mut map: HashMap<(&str, &str), Option<&str>> = HashMap::new();
        for triple in &working_graph.triples {
            let ns = triple.namespace.trim();
            if ns.is_empty() || triple.subject_id.is_empty() || triple.object_id.is_empty() {
                continue;
            }
            let a = triple.subject_id.as_str();
            let b = triple.object_id.as_str();
            let key = if a <= b { (a, b) } else { (b, a) };
            map.entry(key)
                .and_modify(|existing| {
                    if let Some(prev) = *existing {
                        if !prev.eq_ignore_ascii_case(ns) {
                            *existing = None;
                        }
                    }
                })
                .or_insert(Some(ns));
        }
        map
    } else {
        HashMap::new()
    };

    let edge_multiplier = |src: &str, entry: &HippoAdjEntry| -> f64 {
        let kind_m = if clean.enable_typed_conductance {
            profile.edge_kind_multiplier(entry.edge_kind)
        } else {
            1.0
        };
        let src_h = hub_inhibition.get(src).copied().unwrap_or(1.0);
        let dst_h = hub_inhibition
            .get(entry.target_id.as_str())
            .copied()
            .unwrap_or(1.0);
        let hub_m = (src_h * dst_h).sqrt();
        let syn_m = if let Some(store) = active_synaptic_store {
            let dst = entry.target_id.as_str();
            let edge_ns = passage_ns
                .get(src)
                .or_else(|| passage_ns.get(dst))
                .copied()
                .or_else(|| {
                    let key = if src <= dst { (src, dst) } else { (dst, src) };
                    triple_pair_ns
                        .get(&key)
                        .copied()
                        .flatten()
                        .or_else(|| shared_phrase_namespace(&phrase_by_id, src, dst))
                });
            let raw = synaptic_edge_multiplier(
                store,
                edge_ns,
                src,
                dst,
                effective_scopes_slice,
            );
            if raw.is_finite() && raw > 0.0 {
                raw.clamp(MIN_SYNAPTIC_MULTIPLIER, MAX_SYNAPTIC_MULTIPLIER)
            } else {
                1.0
            }
        } else {
            1.0
        };
        let combined = kind_m * hub_m * syn_m;
        if combined.is_finite() {
            combined.clamp(0.01, 20.0)
        } else {
            1.0
        }
    };

    let mut ppr_passage_seeds = passage_seeds.clone();
    if let Some(store) = active_synaptic_store {
        for passage in &working_graph.passages {
            if let Some(seed_w) = ppr_passage_seeds.get_mut(&passage.id) {
                let mut pids: BTreeSet<&str> = passage
                    .phrase_ids
                    .iter()
                    .map(String::as_str)
                    .filter(|s| !s.is_empty())
                    .collect();
                for edge in &working_graph.containment_edges {
                    if edge.passage_id == passage.id && !edge.phrase_id.is_empty() {
                        pids.insert(edge.phrase_id.as_str());
                    }
                }
                let scale = passage_synaptic_direct_scale(
                    store,
                    passage,
                    Some(&pids),
                    effective_scopes_slice,
                );
                *seed_w *= scale;
            }
        }
    }

    let ppr = run_dual_seeded_ppr_with_edge_weight(
        working_graph,
        &phrase_seeds,
        &ppr_passage_seeds,
        &ppr_cfg,
        edge_multiplier,
    );

    // 8. Pre-index incident phrases and kept triples per passage.
    let mut incident_phrases_by_passage: HashMap<&str, BTreeSet<&str>> =
        HashMap::with_capacity(working_graph.passages.len());
    for passage in &working_graph.passages {
        let entry = incident_phrases_by_passage
            .entry(passage.id.as_str())
            .or_default();
        for pid in &passage.phrase_ids {
            if !pid.is_empty() {
                entry.insert(pid.as_str());
            }
        }
    }
    for edge in &working_graph.containment_edges {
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

    // 9. Compute raw signals per passage, blend with segment-balanced multi-facet
    //    coherence + superseded passage freshness demotion, then orthogonalize hits.
    struct RawPassageSignals<'a> {
        passage: &'a HippoPassageNode,
        ppr_score: f64,
        direct_passage_score: f64,
        phrase_bridge_score: f64,
    }

    let mut raw_signals: Vec<RawPassageSignals<'_>> =
        Vec::with_capacity(working_graph.passages.len());
    let mut max_ppr = 0.0_f64;
    let mut max_direct = 0.0_f64;
    let mut max_bridge = 0.0_f64;

    for passage in &working_graph.passages {
        let ppr_score = sanitize_non_neg(
            ppr.passage_scores
                .get(&passage.id)
                .copied()
                .unwrap_or(0.0),
        );
        let base_direct = sanitize_non_neg(
            passage_seeds
                .get(&passage.id)
                .copied()
                .unwrap_or(0.0),
        );
        let direct_passage_score = match active_synaptic_store {
            Some(store) if base_direct > 0.0 => {
                base_direct
                    * passage_synaptic_direct_scale(
                        store,
                        passage,
                        incident_phrases_by_passage.get(passage.id.as_str()),
                        effective_scopes_slice,
                    )
            }
            _ => base_direct,
        };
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

    let mut query_facet_groups: Vec<BTreeSet<String>> = Vec::new();
    for seg in clean.base.query.split_whitespace() {
        let seg_canon = canonicalize_phrase(seg);
        let seg_toks = extract_content_tokens(seg);
        if seg_canon.is_empty() && seg_toks.is_empty() {
            continue;
        }
        let mut group: BTreeSet<String> = BTreeSet::new();
        if !seg_canon.is_empty() {
            group.insert(seg_canon);
        }
        for tok in seg_toks {
            group.insert(tok);
        }
        let seed_keys: Vec<String> = group.iter().cloned().collect();
        for key in seed_keys {
            let key_pid = format!("phrase:{key}");
            for edge in &working_graph.synonym_edges {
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

    let mut candidate_hits: Vec<HippoRetrievalHit> = Vec::new();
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

        if clean.base.mode != HippoRetrievalMode::HippoV2Faithful && sig.passage.is_superseded {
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

        candidate_hits.push(HippoRetrievalHit {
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

    candidate_hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.passage_id.cmp(&b.passage_id))
    });

    let (hits, orthogonalized_duplicates) = orthogonalize_ranked_hits(
        candidate_hits,
        &passages_by_id,
        clean.base.top_k,
        &clean.pattern_separation,
    );

    // 10. Top phrases by PPR score.
    let mut top_phrases: Vec<(String, f64)> = ppr
        .phrase_scores
        .iter()
        .filter_map(|(pid, &score)| {
            let clean_score = sanitize_non_neg(score);
            if clean_score > 0.0 {
                Some((phrase_display_label(&phrase_by_id, pid), clean_score))
            } else {
                None
            }
        })
        .collect();
    top_phrases.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    top_phrases.truncate(MAX_TOP_PHRASES);

    let mut result = ConductanceQueryResponse {
        response: HippoQueryResponse {
            query: clean.base.query,
            mode: clean.base.mode,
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
        },
        detected_intent,
        intent_confidence,
        intent_cues,
        conductance_profile: profile,
        pattern_separation: PatternSeparationReport {
            enabled: clean.pattern_separation.enabled,
            hub_threshold_degree: hub_threshold,
            inhibited_hubs,
            orthogonalized_duplicates,
            superseded_edges_attenuated,
            as_of_filtered_passages,
        },
        as_of: clean.as_of,
    };

    let (trace_en, trace_th) = format_conductance_trace(&result);
    result.response.trace_en = trace_en;
    result.response.trace_th = trace_th;

    Ok(result)
}

/// Fail-closed scoped entry point for Phase 43 Conductance + Pattern Separation
/// dual-graph retrieval with optional Phase 45 Hebbian Synaptic Plasticity.
///
/// Validates request parameters, narrows requested/allowed scopes fail-closed
/// via [`crate::brain::tokens::narrow_scopes`], loads or builds the dual-graph
/// and optional synaptic weights in read-only mode (**zero disk writes**),
/// applies namespace scoping, and delegates to
/// [`query_hippo_with_conductance_and_plasticity`].
pub fn query_hippo_conductance_scoped(
    paths: &StorePaths,
    req: &ConductanceQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<ConductanceQueryResponse> {
    let mut clean_req = req.sanitized()?;
    let effective_scopes = crate::brain::tokens::narrow_scopes(
        clean_req.base.namespace.as_deref(),
        allowed_scopes,
    )?;
    clean_req.base.namespace = None;

    // Read-only queries never persist on cache miss (guaranteeing zero disk writes).
    let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
    let synaptic_store = load_synaptic_store(paths).ok().flatten();

    query_hippo_with_conductance_and_plasticity(
        &graph,
        &clean_req,
        synaptic_store.as_ref(),
        effective_scopes.as_deref(),
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument};
    use crate::graphrag::hippo::adjacency::build_hippo_adjacency;
    use crate::graphrag::hippo::builder::compute_dual_graph_stats;
    use crate::graphrag::hippo::conductance_types::{HippoQueryIntent, PatternSeparationConfig};
    use crate::graphrag::hippo::persistence::hippo_dual_graph_path;
    use crate::graphrag::hippo::types::{
        HippoContainmentEdge, HippoDualGraphStats, HippoSynonymEdge, HippoTriple,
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
        timestamp: &str,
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
            timestamp: Some(timestamp.to_string()),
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
        let mut graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges,
            containment_edges,
            adjacency,
            stats: HippoDualGraphStats::default(),
        };
        graph.stats = compute_dual_graph_stats(&graph, 0);
        graph
    }

    #[test]
    fn hub_inhibited_two_hop_retrieval_beats_uninhibited_walk() {
        let mut hub_passages: Vec<String> = vec![
            "passage:bridge".to_string(),
            "passage:hub-decoy".to_string(),
        ];
        let mut passages = vec![
            make_passage(
                "passage:bridge",
                "bridge",
                "doc-bridge",
                "AlphaKernel Bridge Note",
                "AlphaKernel touches GenericHub and RingBuffer.",
                vec!["alphakernel", "generichub", "ringbuffer"],
                vec![
                    "phrase:alphakernel",
                    "phrase:generic_hub",
                    "phrase:ringbuffer",
                ],
                "2026-06-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:hub-decoy",
                "hub-decoy",
                "doc-decoy",
                "GenericHub Overview",
                "GenericHub collects unrelated telemetry.",
                vec!["generichub", "unrelated", "telemetry"],
                vec!["phrase:generic_hub"],
                "2026-06-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:target-bridge",
                "target-bridge",
                "doc-target",
                "RingBuffer Deep Dive",
                "RingBuffer lockless queue architecture.",
                vec!["ringbuffer", "lockless", "queue", "architecture"],
                vec!["phrase:ringbuffer"],
                "2026-06-01T00:00:00Z",
                false,
            ),
        ];

        let mut containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:alphakernel".to_string(),
                passage_id: "passage:bridge".to_string(),
                weight: 3.0,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:generic_hub".to_string(),
                passage_id: "passage:bridge".to_string(),
                weight: 2.5,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:ringbuffer".to_string(),
                passage_id: "passage:bridge".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:generic_hub".to_string(),
                passage_id: "passage:hub-decoy".to_string(),
                weight: 18.0,
                mentions: 3,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:ringbuffer".to_string(),
                passage_id: "passage:target-bridge".to_string(),
                weight: 18.0,
                mentions: 3,
                in_title: true,
            },
        ];

        for i in 0..18 {
            let pid = format!("passage:noise-{i}");
            let cid = format!("noise-{i}");
            let did = format!("doc-noise-{i}");
            hub_passages.push(pid.clone());
            passages.push(make_passage(
                &pid,
                &cid,
                &did,
                &format!("Noise {i}"),
                "GenericHub background noise record.",
                vec!["generichub", "background", "noise"],
                vec!["phrase:generic_hub"],
                "2026-06-01T00:00:00Z",
                false,
            ));
            containment_edges.push(HippoContainmentEdge {
                phrase_id: "phrase:generic_hub".to_string(),
                passage_id: pid,
                weight: 0.1,
                mentions: 1,
                in_title: false,
            });
        }

        let hub_refs: Vec<&str> = hub_passages.iter().map(String::as_str).collect();
        let phrases = vec![
            make_phrase(
                "phrase:alphakernel",
                "AlphaKernel",
                "alphakernel",
                3.0,
                vec!["passage:bridge"],
            ),
            make_phrase(
                "phrase:generic_hub",
                "GenericHub",
                "generichub",
                1.1,
                hub_refs,
            ),
            make_phrase(
                "phrase:ringbuffer",
                "RingBuffer",
                "ringbuffer",
                2.8,
                vec!["passage:bridge", "passage:target-bridge"],
            ),
        ];

        let graph = assemble_graph(phrases, passages, Vec::new(), Vec::new(), containment_edges);

        let base = HippoQueryRequest {
            query: "AlphaKernel".to_string(),
            top_k: 10,
            ..HippoQueryRequest::default()
        };

        let uninhibited_req = ConductanceQueryRequest {
            base: base.clone(),
            pattern_separation: PatternSeparationConfig {
                enabled: false,
                ..PatternSeparationConfig::default()
            },
            ..ConductanceQueryRequest::default()
        };
        let inhibited_req = ConductanceQueryRequest {
            base,
            pattern_separation: PatternSeparationConfig {
                enabled: true,
                hub_inhibition_strength: 0.90,
                min_hub_degree: 8,
                ..PatternSeparationConfig::default()
            },
            ..ConductanceQueryRequest::default()
        };

        let uninhibited = query_hippo_with_conductance(&graph, &uninhibited_req).unwrap();
        let inhibited = query_hippo_with_conductance(&graph, &inhibited_req).unwrap();

        assert!(uninhibited.pattern_separation.inhibited_hubs.is_empty());
        assert!(inhibited
            .pattern_separation
            .inhibited_hubs
            .iter()
            .any(|h| h.phrase_id == "phrase:generic_hub"));

        let uninh_decoy = uninhibited
            .response
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:hub-decoy")
            .unwrap();
        let uninh_target = uninhibited
            .response
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:target-bridge")
            .unwrap();
        assert!(uninh_decoy.ppr_score > uninh_target.ppr_score);
        assert!(uninh_decoy.score > uninh_target.score);

        let inh_decoy = inhibited
            .response
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:hub-decoy")
            .unwrap();
        let inh_target = inhibited
            .response
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:target-bridge")
            .unwrap();
        assert!(inh_target.ppr_score > inh_decoy.ppr_score);
        assert!(inh_target.score > inh_decoy.score);
    }

    #[test]
    fn as_of_time_travel_rewinds_graph_and_sets_temporal_intent() {
        let phrases = vec![
            make_phrase(
                "phrase:panyaforge",
                "PanyaForge",
                "panyaforge",
                1.5,
                vec!["passage:old-2025", "passage:new-2026"],
            ),
            make_phrase(
                "phrase:legacyengine",
                "LegacyEngine",
                "legacyengine",
                2.0,
                vec!["passage:old-2025"],
            ),
            make_phrase(
                "phrase:modernengine",
                "ModernEngine",
                "modernengine",
                2.0,
                vec!["passage:new-2026"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:old-2025",
                "old-2025",
                "doc-2025",
                "2025 Storage Engine",
                "PanyaForge uses LegacyEngine for indexing.",
                vec!["panyaforge", "uses", "legacyengine", "indexing"],
                vec!["phrase:panyaforge", "phrase:legacyengine"],
                "2025-02-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:new-2026",
                "new-2026",
                "doc-2026",
                "2026 Storage Engine",
                "PanyaForge uses ModernEngine for indexing.",
                vec!["panyaforge", "uses", "modernengine", "indexing"],
                vec!["phrase:panyaforge", "phrase:modernengine"],
                "2026-06-01T00:00:00Z",
                false,
            ),
        ];

        let triples = vec![
            HippoTriple {
                id: "triple:2025".to_string(),
                subject_id: "phrase:panyaforge".to_string(),
                subject: "PanyaForge".to_string(),
                predicate: "USES".to_string(),
                object_id: "phrase:legacyengine".to_string(),
                object: "LegacyEngine".to_string(),
                passage_id: "passage:old-2025".to_string(),
                chunk_id: "old-2025".to_string(),
                doc_id: "doc-2025".to_string(),
                namespace: "default".to_string(),
                confidence: 0.9,
                relation_family: "runtime_stack".to_string(),
                temporal_status: "active".to_string(),
                valid_from: Some("2025-02-01T00:00:00Z".to_string()),
                valid_until: None,
            },
            HippoTriple {
                id: "triple:2026".to_string(),
                subject_id: "phrase:panyaforge".to_string(),
                subject: "PanyaForge".to_string(),
                predicate: "USES".to_string(),
                object_id: "phrase:modernengine".to_string(),
                object: "ModernEngine".to_string(),
                passage_id: "passage:new-2026".to_string(),
                chunk_id: "new-2026".to_string(),
                doc_id: "doc-2026".to_string(),
                namespace: "default".to_string(),
                confidence: 0.95,
                relation_family: "runtime_stack".to_string(),
                temporal_status: "active".to_string(),
                valid_from: Some("2026-06-01T00:00:00Z".to_string()),
                valid_until: None,
            },
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:panyaforge".to_string(),
                passage_id: "passage:old-2025".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:legacyengine".to_string(),
                passage_id: "passage:old-2025".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:panyaforge".to_string(),
                passage_id: "passage:new-2026".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:modernengine".to_string(),
                passage_id: "passage:new-2026".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
        ];

        let graph = assemble_graph(phrases, passages, triples, Vec::new(), containment_edges);

        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "PanyaForge indexing".to_string(),
                ..HippoQueryRequest::default()
            },
            as_of: Some("2025-12-31".to_string()),
            ..ConductanceQueryRequest::default()
        };

        let resp = query_hippo_with_conductance(&graph, &req).unwrap();
        assert_eq!(resp.detected_intent, HippoQueryIntent::Temporal);
        assert_eq!(resp.as_of.as_deref(), Some("2025-12-31"));
        assert_eq!(resp.pattern_separation.as_of_filtered_passages, 1);
        assert_eq!(resp.response.hits.len(), 1);
        assert_eq!(resp.response.hits[0].passage_id, "passage:old-2025");
        assert!(resp.response.trace_en.contains("2025-12-31"));
        assert!(resp.response.trace_th.contains("2025-12-31"));
    }

    #[test]
    fn causal_vs_temporal_intent_profiles_and_intent_override() {
        let phrases = vec![
            make_phrase(
                "phrase:gateway",
                "Gateway",
                "gateway",
                1.8,
                vec!["passage:anchor"],
            ),
            make_phrase(
                "phrase:adr_choice",
                "AdrChoice",
                "adr_choice",
                2.2,
                vec!["passage:causal-adr"],
            ),
            make_phrase(
                "phrase:plain_fact",
                "PlainFact",
                "plain_fact",
                2.2,
                vec!["passage:factual-note"],
            ),
            make_phrase(
                "phrase:old_stack",
                "OldStack",
                "old_stack",
                2.0,
                vec!["passage:legacy-stack"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:anchor",
                "anchor",
                "doc-anchor",
                "Gateway Overview",
                "Gateway routing entry point.",
                vec!["gateway", "routing", "entry", "point"],
                vec!["phrase:gateway"],
                "2026-05-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:causal-adr",
                "causal-adr",
                "doc-causal",
                "AdrChoice Record",
                "AdrChoice explains architecture rationale.",
                vec!["adr_choice", "explains", "architecture", "rationale"],
                vec!["phrase:adr_choice"],
                "2026-05-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:factual-note",
                "factual-note",
                "doc-factual",
                "PlainFact Record",
                "PlainFact lists configuration values.",
                vec!["plain_fact", "lists", "configuration", "values"],
                vec!["phrase:plain_fact"],
                "2026-05-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:legacy-stack",
                "legacy-stack",
                "doc-legacy",
                "OldStack Record",
                "OldStack deprecated proxy layer.",
                vec!["old_stack", "deprecated", "proxy", "layer"],
                vec!["phrase:old_stack"],
                "2025-01-01T00:00:00Z",
                true,
            ),
        ];

        let triples = vec![
            HippoTriple {
                id: "triple:causal".to_string(),
                subject_id: "phrase:gateway".to_string(),
                subject: "Gateway".to_string(),
                predicate: "DECIDED".to_string(),
                object_id: "phrase:adr_choice".to_string(),
                object: "AdrChoice".to_string(),
                passage_id: "passage:causal-adr".to_string(),
                chunk_id: "causal-adr".to_string(),
                doc_id: "doc-causal".to_string(),
                namespace: "default".to_string(),
                confidence: 0.9,
                relation_family: "causal".to_string(),
                temporal_status: "active".to_string(),
                valid_from: None,
                valid_until: None,
            },
            HippoTriple {
                id: "triple:factual".to_string(),
                subject_id: "phrase:gateway".to_string(),
                subject: "Gateway".to_string(),
                predicate: "MENTIONS".to_string(),
                object_id: "phrase:plain_fact".to_string(),
                object: "PlainFact".to_string(),
                passage_id: "passage:factual-note".to_string(),
                chunk_id: "factual-note".to_string(),
                doc_id: "doc-factual".to_string(),
                namespace: "default".to_string(),
                confidence: 0.9,
                relation_family: "factual".to_string(),
                temporal_status: "active".to_string(),
                valid_from: None,
                valid_until: None,
            },
            HippoTriple {
                id: "triple:superseded".to_string(),
                subject_id: "phrase:gateway".to_string(),
                subject: "Gateway".to_string(),
                predicate: "USED".to_string(),
                object_id: "phrase:old_stack".to_string(),
                object: "OldStack".to_string(),
                passage_id: "passage:legacy-stack".to_string(),
                chunk_id: "legacy-stack".to_string(),
                doc_id: "doc-legacy".to_string(),
                namespace: "default".to_string(),
                confidence: 0.9,
                relation_family: "factual".to_string(),
                temporal_status: "superseded".to_string(),
                valid_from: None,
                valid_until: None,
            },
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:gateway".to_string(),
                passage_id: "passage:anchor".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:adr_choice".to_string(),
                passage_id: "passage:causal-adr".to_string(),
                weight: 3.0,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:plain_fact".to_string(),
                passage_id: "passage:factual-note".to_string(),
                weight: 3.0,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:old_stack".to_string(),
                passage_id: "passage:legacy-stack".to_string(),
                weight: 3.0,
                mentions: 2,
                in_title: true,
            },
        ];

        let graph = assemble_graph(phrases, passages, triples, Vec::new(), containment_edges);

        let causal_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "Why did we decide Gateway rationale?".to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        let causal_resp = query_hippo_with_conductance(&graph, &causal_req).unwrap();
        assert_eq!(causal_resp.detected_intent, HippoQueryIntent::Causal);
        assert!((causal_resp.conductance_profile.causal_mult - 1.80).abs() < 1e-9);
        assert!(causal_resp.pattern_separation.superseded_edges_attenuated > 0);

        let causal_hit = causal_resp
            .response
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:causal-adr")
            .unwrap();
        let factual_hit = causal_resp
            .response
            .hits
            .iter()
            .find(|h| h.passage_id == "passage:factual-note")
            .unwrap();
        assert!(causal_hit.ppr_score > factual_hit.ppr_score);

        let temporal_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "What is the latest Gateway timeline evolution?".to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        let temporal_resp = query_hippo_with_conductance(&graph, &temporal_req).unwrap();
        assert_eq!(temporal_resp.detected_intent, HippoQueryIntent::Temporal);
        assert!((temporal_resp.conductance_profile.superseded_edge_factor - 0.12).abs() < 1e-9);
        assert!(
            temporal_resp.conductance_profile.superseded_edge_factor
                < causal_resp.conductance_profile.superseded_edge_factor
        );

        let override_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "Gateway overview".to_string(),
                ..HippoQueryRequest::default()
            },
            intent_override: Some(HippoQueryIntent::CodeImpact),
            ..ConductanceQueryRequest::default()
        };
        let override_resp = query_hippo_with_conductance(&graph, &override_req).unwrap();
        assert_eq!(override_resp.detected_intent, HippoQueryIntent::CodeImpact);
        assert!((override_resp.intent_confidence - 1.0).abs() < 1e-9);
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
    fn query_hippo_conductance_scoped_enforces_fail_closed_scopes_with_zero_disk_writes() {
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
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "SharedRouter".to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };

        let scoped_resp = query_hippo_conductance_scoped(&paths, &req, Some(&alpha_scope)).unwrap();
        assert!(!scoped_resp.response.hits.is_empty());
        assert!(scoped_resp
            .response
            .hits
            .iter()
            .all(|h| h.namespace == "alpha"));
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Cross-scope request must fail closed.
        let cross_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "BetaArchive".to_string(),
                namespace: Some("beta".to_string()),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        assert!(query_hippo_conductance_scoped(&paths, &cross_req, Some(&alpha_scope)).is_err());

        // Empty allowed scopes must fail closed.
        let empty_scopes: [String; 0] = [];
        assert!(query_hippo_conductance_scoped(&paths, &req, Some(&empty_scopes)).is_err());

        // Blank query must fail validation.
        let blank_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "   ".to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        assert!(query_hippo_conductance_scoped(&paths, &blank_req, Some(&alpha_scope)).is_err());

        // Unrestricted read query still performs zero disk writes.
        let full_resp = query_hippo_conductance_scoped(&paths, &req, None).unwrap();
        assert_eq!(full_resp.response.hits.len(), 2);
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());
    }

    #[test]
    fn test_phase45_plasticity_ltp_and_ltd_steer_conductance_ranking() {
        use crate::graphrag::hippo::plasticity_types::{
            canonical_synaptic_edge_key, SynapticEdgeRecord, SYNAPTIC_WEIGHT_STORE_VERSION,
        };

        let phrases = vec![make_phrase(
            "phrase:quantumrouter",
            "QuantumRouter",
            "quantumrouter",
            2.5,
            vec!["passage:a", "passage:b"],
        )];

        // Two equal passages with identical query match, token length, and containment
        // weight, but disjoint filler tokens so pattern-separation orthogonalization keeps both.
        let passages = vec![
            make_passage(
                "passage:a",
                "chunk-a",
                "doc-a",
                "QuantumRouter Alpha Guide",
                "QuantumRouter alpha north sector cobalt beacon.",
                vec![
                    "quantumrouter",
                    "alpha",
                    "north",
                    "sector",
                    "cobalt",
                    "beacon",
                ],
                vec!["phrase:quantumrouter"],
                "2026-06-01T00:00:00Z",
                false,
            ),
            make_passage(
                "passage:b",
                "chunk-b",
                "doc-b",
                "QuantumRouter Beta Guide",
                "QuantumRouter beta south harbor amber prism.",
                vec![
                    "quantumrouter",
                    "beta",
                    "south",
                    "harbor",
                    "amber",
                    "prism",
                ],
                vec!["phrase:quantumrouter"],
                "2026-06-01T00:00:00Z",
                false,
            ),
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:quantumrouter".to_string(),
                passage_id: "passage:a".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:quantumrouter".to_string(),
                passage_id: "passage:b".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
        ];

        let graph = assemble_graph(phrases, passages, Vec::new(), Vec::new(), containment_edges);

        // Build a synaptic store with LTD on passage:a <-> phrase:quantumrouter
        // and LTP on passage:b <-> phrase:quantumrouter.
        let mut store = SynapticWeightStore {
            version: SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            total_ltp_events: 3,
            total_ltd_events: 3,
            total_decay_runs: 0,
            edges: BTreeMap::new(),
        };

        let (key_a, node_a1, node_a2) =
            canonical_synaptic_edge_key("default", "passage:a", "phrase:quantumrouter");
        store.edges.insert(
            key_a.clone(),
            SynapticEdgeRecord {
                edge_key: key_a,
                node_a: node_a1,
                node_b: node_a2,
                namespace: "default".to_string(),
                multiplier: 0.40,
                ltp_count: 0,
                ltd_count: 3,
                last_updated: "2026-12-27T00:00:00Z".to_string(),
                last_reason: "wrong_citation".to_string(),
            },
        );

        let (key_b, node_b1, node_b2) =
            canonical_synaptic_edge_key("default", "passage:b", "phrase:quantumrouter");
        store.edges.insert(
            key_b.clone(),
            SynapticEdgeRecord {
                edge_key: key_b,
                node_a: node_b1,
                node_b: node_b2,
                namespace: "default".to_string(),
                multiplier: 1.95,
                ltp_count: 3,
                ltd_count: 0,
                last_updated: "2026-12-27T00:00:00Z".to_string(),
                last_reason: "positive_signal".to_string(),
            },
        );

        let enhanced_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "QuantumRouter".to_string(),
                mode: HippoRetrievalMode::PanyaForgeEnhanced,
                top_k: 5,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };

        // Baseline without plasticity: equal scores, deterministic ID tie-break puts passage:a first.
        let baseline = query_hippo_with_conductance(&graph, &enhanced_req).unwrap();
        assert_eq!(baseline.response.hits.len(), 2);
        assert_eq!(baseline.response.hits[0].passage_id, "passage:a");
        assert_eq!(baseline.response.hits[1].passage_id, "passage:b");
        assert!(
            (baseline.response.hits[0].score - baseline.response.hits[1].score).abs() < 1e-9
        );

        // With plasticity in PanyaForgeEnhanced mode: LTP boosts passage:b above LTD-depressed passage:a.
        let enhanced_plastic = query_hippo_with_conductance_and_plasticity(
            &graph,
            &enhanced_req,
            Some(&store),
            None,
        )
        .unwrap();
        assert_eq!(enhanced_plastic.response.hits.len(), 2);
        assert_eq!(enhanced_plastic.response.hits[0].passage_id, "passage:b");
        assert_eq!(enhanced_plastic.response.hits[1].passage_id, "passage:a");
        assert!(enhanced_plastic.response.hits[0].score > enhanced_plastic.response.hits[1].score);
        assert!(
            enhanced_plastic.response.hits[0].ppr_score
                > enhanced_plastic.response.hits[1].ppr_score
        );
        assert!(
            enhanced_plastic.response.hits[0].direct_passage_score
                > enhanced_plastic.response.hits[1].direct_passage_score
        );

        // HippoV2Faithful mode must remain 100% unaffected by Hebbian plasticity.
        let faithful_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "QuantumRouter".to_string(),
                mode: HippoRetrievalMode::HippoV2Faithful,
                top_k: 5,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        let faithful_plain = query_hippo_with_conductance(&graph, &faithful_req).unwrap();
        let faithful_plastic = query_hippo_with_conductance_and_plasticity(
            &graph,
            &faithful_req,
            Some(&store),
            None,
        )
        .unwrap();
        assert_eq!(faithful_plastic.response.hits.len(), 2);
        assert_eq!(
            faithful_plastic.response.hits[0].passage_id,
            faithful_plain.response.hits[0].passage_id
        );
        assert_eq!(
            faithful_plastic.response.hits[1].passage_id,
            faithful_plain.response.hits[1].passage_id
        );
        assert!(
            (faithful_plastic.response.hits[0].score - faithful_plain.response.hits[0].score).abs()
                < 1e-12
        );
        assert!(
            (faithful_plastic.response.hits[1].score - faithful_plain.response.hits[1].score).abs()
                < 1e-12
        );
    }
}
