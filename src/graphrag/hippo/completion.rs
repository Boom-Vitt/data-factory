//! Hippocampal CA3 Pattern Completion (Zero-LLM Structural Latent Link Prediction)
//! for PanyaForge's Neuro-Hippocampal Dual-Graph (Phase 44).
//!
//! Discovers unwritten 2-hop structural associations between phrase nodes using
//! degree-penalized Adamic-Adar and Resource Allocation indices over both
//! phrase and passage witnesses, with synonym-triangle boosting (`1.25x`),
//! hyper-hub witness skipping, strict same-namespace tenant isolation,
//! deterministic IDs/ordering, bilingual secret-redacted traces, and
//! fail-closed zero-disk-write scoped queries.

use anyhow::Result;
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::time::Instant;

use crate::config::StorePaths;
use crate::redact::redact_secrets;

use super::completion_types::{
    AnalogicalBridgeConfig, AnalogicalBridgeRequest, AnalogicalBridgeResponse,
    AnalogicalIdeaBridge, GraphEvidencePath, GraphEvidenceStep, LatentBridgeEdge,
    LinkPredictionQueryRequest, LinkPredictionResponse, PatternCompletionConfig, SupernodeConfig,
    MAX_LATENT_BRIDGES, MAX_WITNESSES_PER_BRIDGE,
};
use super::persistence::load_or_build_hippo_dual_graph_with_persist;
use super::phrase_index::canonicalize_phrase;
use super::scoping::filter_hippo_dual_graph_by_scopes;
use super::supernodes::build_community_supernodes;
use super::types::{
    HippoDualGraph, HippoEdgeKind, HippoNodeKind, HippoPassageNode, HippoPhraseNode,
};

/// Default number of predicted links returned when `top_k == 0`.
const DEFAULT_LINK_PRED_TOP_K: usize = 15;

/// Weight applied to Adamic-Adar contribution during score normalization.
const WEIGHT_ADAMIC_ADAR: f64 = 0.55;
/// Weight applied to Resource Allocation contribution during score normalization.
const WEIGHT_RESOURCE_ALLOCATION: f64 = 1.40;
/// Score multiplier applied when a witness edge forms a synonym triangle.
const SYNONYM_TRIANGLE_BOOST: f64 = 1.25;
/// Maximum top predicted links highlighted in bilingual reasoning traces.
const MAX_TRACE_BRIDGES: usize = 3;

#[derive(Default)]
struct BridgeAccumulator {
    adamic_adar: f64,
    resource_allocation: f64,
    synonym_witness_hits: usize,
    phrase_witness_hits: usize,
    passage_witness_hits: usize,
    witnesses: BTreeSet<String>,
}

#[inline]
fn round6(value: f64) -> f64 {
    if !value.is_finite() {
        return 0.0;
    }
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[inline]
fn normalize_namespace(ns: &str) -> String {
    ns.trim().to_lowercase()
}

#[inline]
fn inline_text(raw: &str) -> String {
    raw.trim().replace(['\r', '\n'], " ")
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

fn canonical_pair<'a>(a: &'a str, b: &'a str) -> (&'a str, &'a str) {
    if a <= b {
        (a, b)
    } else {
        (b, a)
    }
}

fn insert_bounded_witness(witnesses: &mut BTreeSet<String>, label: String) {
    if label.is_empty() || witnesses.contains(&label) {
        return;
    }
    if witnesses.len() < MAX_WITNESSES_PER_BRIDGE {
        witnesses.insert(label);
    } else if witnesses.last().is_some_and(|last| label < *last) {
        witnesses.pop_last();
        witnesses.insert(label);
    }
}

fn witness_display_label(
    witness_id: &str,
    witness_kind: HippoNodeKind,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    passage_by_id: &HashMap<&str, &HippoPassageNode>,
) -> String {
    let raw = match witness_kind {
        HippoNodeKind::Phrase => phrase_by_id
            .get(witness_id)
            .map(|p| p.surface.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(witness_id),
        HippoNodeKind::Passage => passage_by_id
            .get(witness_id)
            .map(|p| p.doc_title.as_str())
            .filter(|s| !s.trim().is_empty())
            .unwrap_or(witness_id),
        HippoNodeKind::CommunitySupernode => witness_id,
    };
    let (safe, _) = redact_secrets(&inline_text(raw));
    safe
}

/// Predicts unwritten structural latent bridges between phrase nodes via
/// Hippocampal CA3 Pattern Completion (Adamic-Adar + Resource Allocation +
/// Synonym-Triangle boost).
///
/// Guarantees:
/// - Never predicts pairs that are already directly connected by a `Factual`,
///   `Causal`, or `Synonymy` edge in `graph.adjacency`.
/// - Skips hyper-hub witness nodes whose degree exceeds `cfg.max_witness_degree`.
/// - Enforces strict tenant isolation: both endpoint phrases MUST share at least
///   one common normalized namespace.
/// - Produces deterministic scores, ordering, witness lists, and `latent:<16hex>` IDs.
pub fn predict_latent_bridges(
    graph: &HippoDualGraph,
    cfg: &PatternCompletionConfig,
) -> Vec<LatentBridgeEdge> {
    let cfg = cfg.sanitized();
    let max_bridges = cfg.max_bridges.min(MAX_LATENT_BRIDGES);
    if !cfg.enabled
        || max_bridges == 0
        || cfg.max_bridges_per_phrase == 0
        || cfg.max_witness_degree < 2
        || graph.phrases.len() < 2
    {
        return Vec::new();
    }

    let min_score = cfg.min_score;

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .filter(|p| !p.id.is_empty())
        .map(|p| (p.id.as_str(), p))
        .collect();
    let passage_by_id: HashMap<&str, &HippoPassageNode> = graph
        .passages
        .iter()
        .filter(|p| !p.id.is_empty())
        .map(|p| (p.id.as_str(), p))
        .collect();

    let phrase_namespaces: HashMap<&str, BTreeSet<String>> = phrase_by_id
        .iter()
        .map(|(&id, phrase)| {
            let ns_set: BTreeSet<String> = phrase
                .namespaces
                .iter()
                .map(|ns| normalize_namespace(ns))
                .filter(|ns| !ns.is_empty())
                .collect();
            (id, ns_set)
        })
        .collect();

    // 1. Collect all phrase pairs already directly linked by Factual, Causal, or Synonymy edges.
    let mut direct_pairs: HashSet<(&str, &str)> = HashSet::new();
    for (src_id, entries) in &graph.adjacency.neighbors {
        if !phrase_by_id.contains_key(src_id.as_str()) {
            continue;
        }
        for entry in entries {
            if entry.target_kind != HippoNodeKind::Phrase || entry.target_id == *src_id {
                continue;
            }
            if !matches!(
                entry.edge_kind,
                HippoEdgeKind::Factual | HippoEdgeKind::Causal | HippoEdgeKind::Synonymy
            ) {
                continue;
            }
            if let Some(&target_ref) = phrase_by_id.get(entry.target_id.as_str()) {
                direct_pairs.insert(canonical_pair(src_id.as_str(), target_ref.id.as_str()));
            }
        }
    }

    // 2. Accumulate Adamic-Adar & Resource Allocation evidence across non-hub witnesses
    //    strictly per shared namespace (ns, u, v) so foreign-tenant witnesses never leak.
    enum WitnessScopes<'a> {
        Phrase(&'a BTreeSet<String>),
        Passage(String),
    }

    impl WitnessScopes<'_> {
        fn contains(&self, ns: &str) -> bool {
            match self {
                Self::Phrase(set) => set.contains(ns),
                Self::Passage(single) => single == ns,
            }
        }
    }

    let mut accumulators: HashMap<(&str, &str, &str), BridgeAccumulator> = HashMap::new();

    for (witness_id, entries) in &graph.adjacency.neighbors {
        let Some(&witness_kind) = graph.adjacency.node_kinds.get(witness_id) else {
            continue;
        };
        let witness_scopes = match witness_kind {
            HippoNodeKind::Phrase => {
                let Some(&witness_phrase) = phrase_by_id.get(witness_id.as_str()) else {
                    continue;
                };
                if !is_clean_bridge_phrase(witness_phrase) {
                    continue;
                }
                let Some(ns_set) = phrase_namespaces.get(witness_id.as_str()) else {
                    continue;
                };
                if ns_set.is_empty() {
                    continue;
                }
                WitnessScopes::Phrase(ns_set)
            }
            HippoNodeKind::Passage => {
                let Some(&witness_passage) = passage_by_id.get(witness_id.as_str()) else {
                    continue;
                };
                if witness_passage.is_superseded {
                    continue;
                }
                let ns = normalize_namespace(&witness_passage.namespace);
                if ns.is_empty() {
                    continue;
                }
                WitnessScopes::Passage(ns)
            }
            HippoNodeKind::CommunitySupernode => continue,
        };

        let deg_w = entries.len();
        if deg_w < 2 || deg_w > cfg.max_witness_degree {
            continue;
        }

        // Gather adjacent non-superseded Phrase neighbors (sorted by phrase ID, fan-out capped).
        let mut adj_phrases_map: BTreeMap<&str, bool> = BTreeMap::new();
        for entry in entries {
            if entry.target_kind != HippoNodeKind::Phrase
                || entry.target_id == *witness_id
                || entry.is_superseded
            {
                continue;
            }
            if matches!(
                entry.edge_kind,
                HippoEdgeKind::LatentBridge | HippoEdgeKind::SupernodeMember
            ) {
                continue;
            }
            let Some(&phrase_node) = phrase_by_id.get(entry.target_id.as_str()) else {
                continue;
            };
            if !is_clean_bridge_phrase(phrase_node) {
                continue;
            }
            let is_syn = entry.edge_kind == HippoEdgeKind::Synonymy;
            adj_phrases_map
                .entry(phrase_node.id.as_str())
                .and_modify(|flag| *flag |= is_syn)
                .or_insert(is_syn);
        }

        if adj_phrases_map.len() < 2 {
            continue;
        }

        let adj_phrases: Vec<(&str, bool)> = adj_phrases_map
            .into_iter()
            .take(cfg.max_witness_degree)
            .collect();

        let deg_f = deg_w as f64;
        let aa_base = 1.0 / (1.0 + deg_f).ln().max(0.5);
        let ra_base = 1.0 / deg_f;
        let witness_label =
            witness_display_label(witness_id, witness_kind, &phrase_by_id, &passage_by_id);

        for i in 0..adj_phrases.len() {
            let (u, u_via_syn) = adj_phrases[i];
            let Some(ns_u) = phrase_namespaces.get(u) else {
                continue;
            };
            if ns_u.is_empty() {
                continue;
            }
            for &(v, v_via_syn) in &adj_phrases[(i + 1)..] {
                if direct_pairs.contains(&(u, v)) {
                    continue;
                }
                let Some(ns_v) = phrase_namespaces.get(v) else {
                    continue;
                };
                if ns_v.is_empty() {
                    continue;
                }

                let via_synonym = u_via_syn || v_via_syn;
                let multiplier = if via_synonym {
                    SYNONYM_TRIANGLE_BOOST
                } else {
                    1.0
                };

                // Strict tenant isolation: endpoints and witness must share each namespace.
                for ns in ns_u.intersection(ns_v) {
                    if !witness_scopes.contains(ns) {
                        continue;
                    }
                    let acc = accumulators.entry((ns.as_str(), u, v)).or_default();
                    acc.adamic_adar += aa_base * multiplier;
                    acc.resource_allocation += ra_base * multiplier;
                    if via_synonym {
                        acc.synonym_witness_hits += 1;
                    } else if witness_kind == HippoNodeKind::Passage {
                        acc.passage_witness_hits += 1;
                    } else {
                        acc.phrase_witness_hits += 1;
                    }
                    insert_bounded_witness(&mut acc.witnesses, witness_label.clone());
                }
            }
        }
    }

    // 3. Normalize, filter by min_score, and sort deterministically.
    struct ScoredCandidate<'a> {
        namespace: &'a str,
        phrase_a: &'a str,
        phrase_b: &'a str,
        score: f64,
        adamic_adar: f64,
        resource_allocation: f64,
        reason: &'static str,
        witnesses: Vec<String>,
    }

    let mut candidates: Vec<ScoredCandidate<'_>> = Vec::with_capacity(accumulators.len());
    for ((namespace, phrase_a, phrase_b), acc) in accumulators {
        if namespace.is_empty() {
            continue;
        }
        let raw = WEIGHT_ADAMIC_ADAR * acc.adamic_adar
            + WEIGHT_RESOURCE_ALLOCATION * acc.resource_allocation;
        if !raw.is_finite() || raw <= 0.0 {
            continue;
        }
        let score = round6((1.0 - (-raw).exp()).clamp(0.0, 1.0));
        if score <= 0.0 || score < min_score {
            continue;
        }

        let reason = if acc.synonym_witness_hits > 0 {
            "synonym_triangle"
        } else if acc.phrase_witness_hits > 0 {
            "adamic_adar"
        } else {
            "co_passage"
        };

        candidates.push(ScoredCandidate {
            namespace,
            phrase_a,
            phrase_b,
            score,
            adamic_adar: round6(acc.adamic_adar),
            resource_allocation: round6(acc.resource_allocation),
            reason,
            witnesses: acc.witnesses.into_iter().collect(),
        });
    }

    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.phrase_a.cmp(b.phrase_a))
            .then_with(|| a.phrase_b.cmp(b.phrase_b))
            .then_with(|| a.namespace.cmp(b.namespace))
    });

    // 4. Enforce per-phrase and global caps and assign deterministic latent IDs.
    let mut per_phrase_counts: HashMap<(&str, &str), usize> = HashMap::new();
    let mut bridges: Vec<LatentBridgeEdge> = Vec::with_capacity(candidates.len().min(max_bridges));

    for cand in candidates {
        if bridges.len() >= max_bridges {
            break;
        }
        let count_a = per_phrase_counts
            .get(&(cand.namespace, cand.phrase_a))
            .copied()
            .unwrap_or(0);
        let count_b = per_phrase_counts
            .get(&(cand.namespace, cand.phrase_b))
            .copied()
            .unwrap_or(0);
        if count_a >= cfg.max_bridges_per_phrase || count_b >= cfg.max_bridges_per_phrase {
            continue;
        }

        per_phrase_counts.insert((cand.namespace, cand.phrase_a), count_a + 1);
        per_phrase_counts.insert((cand.namespace, cand.phrase_b), count_b + 1);

        let surface_a = phrase_by_id
            .get(cand.phrase_a)
            .map(|p| p.surface.clone())
            .unwrap_or_else(|| cand.phrase_a.to_string());
        let surface_b = phrase_by_id
            .get(cand.phrase_b)
            .map(|p| p.surface.clone())
            .unwrap_or_else(|| cand.phrase_b.to_string());
        let id = format!(
            "latent:{}",
            &sha256_hex(&format!(
                "{}|{}|{}",
                cand.namespace, cand.phrase_a, cand.phrase_b
            ))[..16]
        );

        bridges.push(LatentBridgeEdge {
            id,
            phrase_a: cand.phrase_a.to_string(),
            surface_a,
            phrase_b: cand.phrase_b.to_string(),
            surface_b,
            score: cand.score,
            adamic_adar: cand.adamic_adar,
            resource_allocation: cand.resource_allocation,
            reason: cand.reason.to_string(),
            shared_witnesses: cand.witnesses,
            namespaces: vec![cand.namespace.to_string()],
        });
    }

    bridges
}

fn endpoint_matches_target(
    phrase_id: &str,
    surface: &str,
    phrase_node: Option<&HippoPhraseNode>,
    target_raw: &str,
    target_lower: &str,
    target_canon: &str,
) -> bool {
    if phrase_id.eq_ignore_ascii_case(target_raw) {
        return true;
    }

    let surface_lower = surface.to_lowercase();
    if !target_lower.is_empty()
        && (surface_lower == target_lower || surface_lower.contains(target_lower))
    {
        return true;
    }

    if !target_canon.is_empty() {
        let target_id = format!("phrase:{target_canon}");
        if phrase_id == target_id {
            return true;
        }

        let surface_canon = canonicalize_phrase(surface);
        if !surface_canon.is_empty()
            && (surface_canon == target_canon
                || surface_canon.contains(target_canon)
                || target_canon.contains(&surface_canon))
        {
            return true;
        }
    }

    if let Some(node) = phrase_node {
        if !target_canon.is_empty()
            && !node.canonical.is_empty()
            && (node.canonical == target_canon
                || node.canonical.contains(target_canon)
                || target_canon.contains(&node.canonical))
        {
            return true;
        }
        for alias in &node.aliases {
            let alias_lower = alias.to_lowercase();
            if !target_lower.is_empty()
                && (alias_lower == target_lower || alias_lower.contains(target_lower))
            {
                return true;
            }
            if !target_canon.is_empty() {
                let alias_canon = canonicalize_phrase(alias);
                if !alias_canon.is_empty()
                    && (alias_canon == target_canon
                        || alias_canon.contains(target_canon)
                        || target_canon.contains(&alias_canon))
                {
                    return true;
                }
            }
        }
    }

    false
}

/// Rejects raw temp/filesystem path nodes and unparsed wikilink/heading fragments
/// from acting as CA3 latent bridge endpoints so predicted associations stay semantic.
fn is_clean_bridge_phrase(node: &HippoPhraseNode) -> bool {
    let s = node.surface.trim();
    if s.is_empty() {
        return false;
    }
    if s.contains("[[") || s.contains("]]") || s.starts_with('#') || s.starts_with('/') {
        return false;
    }
    let lower = s.to_lowercase();
    !(lower.starts_with("project:.")
        || lower.starts_with("file:")
        || lower.contains("/tmp")
        || lower.contains("/var/folders/"))
}

fn endpoint_exact_target_match(
    phrase_id: &str,
    surface: &str,
    node: Option<&HippoPhraseNode>,
    target: &str,
    target_lower: &str,
    target_canon: &str,
) -> bool {
    if phrase_id == target || phrase_id.eq_ignore_ascii_case(target) {
        return true;
    }
    if !target_lower.is_empty() && surface.to_lowercase() == target_lower {
        return true;
    }
    if !target_canon.is_empty() {
        if phrase_id == format!("phrase:{target_canon}") {
            return true;
        }
        if canonicalize_phrase(surface) == target_canon {
            return true;
        }
        if let Some(n) = node {
            if n.canonical == target_canon
                || n.aliases
                    .iter()
                    .any(|a| canonicalize_phrase(a) == target_canon)
            {
                return true;
            }
        }
    }
    false
}

fn format_prediction_traces(
    target: Option<&str>,
    links: &[LatentBridgeEdge],
    total_candidates_evaluated: usize,
    supernode_count: usize,
) -> (String, String) {
    let top_preview: Vec<String> = links
        .iter()
        .take(MAX_TRACE_BRIDGES)
        .map(|b| {
            let via = if b.shared_witnesses.is_empty() {
                String::new()
            } else {
                format!(
                    " via {}",
                    b.shared_witnesses
                        .iter()
                        .take(2)
                        .map(|w| inline_text(w))
                        .collect::<Vec<_>>()
                        .join(", ")
                )
            };
            format!(
                "{} ↔ {} ({:.3}, {}{})",
                inline_text(&b.surface_a),
                inline_text(&b.surface_b),
                b.score,
                b.reason,
                via
            )
        })
        .collect();

    let target_en = target
        .map(inline_text)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "global".to_string());
    let target_th = target
        .map(inline_text)
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "ทั้งกราฟ".to_string());

    let en = if top_preview.is_empty() {
        format!(
            "CA3 Pattern Completion (target: {target_en}): 0/{total_candidates_evaluated} latent bridges matched | Supernodes: {supernode_count}"
        )
    } else {
        format!(
            "CA3 Pattern Completion (target: {target_en}): {}/{total_candidates_evaluated} latent bridges | Supernodes: {supernode_count} | Top: {}",
            links.len(),
            top_preview.join("; ")
        )
    };

    let th = if top_preview.is_empty() {
        format!(
            "การเติมเต็มรูปแบบ CA3 (เป้าหมาย: {target_th}): ไม่พบสะพานแฝงที่ตรงกัน (ประเมิน {total_candidates_evaluated} คู่) | โหนดชุมชน: {supernode_count}"
        )
    } else {
        format!(
            "การเติมเต็มรูปแบบ CA3 (เป้าหมาย: {target_th}): พบ {}/{total_candidates_evaluated} สะพานแฝง | โหนดชุมชน: {supernode_count} | เด่น: {}",
            links.len(),
            top_preview.join("; ")
        )
    };

    let (safe_en, _) = redact_secrets(&en);
    let (safe_th, _) = redact_secrets(&th);
    (safe_en, safe_th)
}

/// Runs CA3 Pattern Completion on `graph`, optionally filtering predictions to
/// bridges incident to `req.target` and truncating to `req.top_k`, with concise
/// secret-redacted bilingual (`trace_en` / `trace_th`) explanations.
pub fn predict_links_for_phrase(
    graph: &HippoDualGraph,
    req: &LinkPredictionQueryRequest,
    cfg: &PatternCompletionConfig,
) -> LinkPredictionResponse {
    let started = Instant::now();

    let mut effective_cfg = cfg.clone();
    if let Some(req_min) = req.min_score {
        if req_min.is_finite() {
            effective_cfg.min_score = req_min.clamp(0.0, 1.0);
        }
    }

    let all_bridges = predict_latent_bridges(graph, &effective_cfg);
    let total_candidates_evaluated = all_bridges.len();

    let req_ns = req
        .namespace
        .as_deref()
        .map(normalize_namespace)
        .filter(|ns| !ns.is_empty());

    let clean_target = req
        .target
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string);

    let target_match_ctx = clean_target.as_deref().map(|t| {
        (t, t.to_lowercase(), canonicalize_phrase(t))
    });

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    let mut filtered: Vec<LatentBridgeEdge> = all_bridges
        .into_iter()
        .filter(|bridge| {
            if let Some(ref ns) = req_ns {
                if !bridge.namespaces.iter().any(|b_ns| b_ns == ns) {
                    return false;
                }
            }
            if let Some((target, ref target_lower, ref target_canon)) = target_match_ctx {
                let match_a = endpoint_matches_target(
                    &bridge.phrase_a,
                    &bridge.surface_a,
                    phrase_by_id.get(bridge.phrase_a.as_str()).copied(),
                    target,
                    target_lower,
                    target_canon,
                );
                let match_b = endpoint_matches_target(
                    &bridge.phrase_b,
                    &bridge.surface_b,
                    phrase_by_id.get(bridge.phrase_b.as_str()).copied(),
                    target,
                    target_lower,
                    target_canon,
                );
                match_a || match_b
            } else {
                true
            }
        })
        .collect();

    if let Some((target, ref target_lower, ref target_canon)) = target_match_ctx {
        filtered.sort_by(|a, b| {
            let a_exact = endpoint_exact_target_match(
                &a.phrase_a,
                &a.surface_a,
                phrase_by_id.get(a.phrase_a.as_str()).copied(),
                target,
                target_lower,
                target_canon,
            ) || endpoint_exact_target_match(
                &a.phrase_b,
                &a.surface_b,
                phrase_by_id.get(a.phrase_b.as_str()).copied(),
                target,
                target_lower,
                target_canon,
            );
            let b_exact = endpoint_exact_target_match(
                &b.phrase_a,
                &b.surface_a,
                phrase_by_id.get(b.phrase_a.as_str()).copied(),
                target,
                target_lower,
                target_canon,
            ) || endpoint_exact_target_match(
                &b.phrase_b,
                &b.surface_b,
                phrase_by_id.get(b.phrase_b.as_str()).copied(),
                target,
                target_lower,
                target_canon,
            );
            b_exact
                .cmp(&a_exact)
                .then_with(|| b.score.total_cmp(&a.score))
                .then_with(|| a.phrase_a.cmp(&b.phrase_a))
                .then_with(|| a.phrase_b.cmp(&b.phrase_b))
        });
    }

    let top_k = if req.top_k == 0 {
        DEFAULT_LINK_PRED_TOP_K
    } else {
        req.top_k.min(MAX_LATENT_BRIDGES)
    };
    filtered.truncate(top_k);

    let supernode_count = graph
        .adjacency
        .node_kinds
        .values()
        .filter(|&&kind| kind == HippoNodeKind::CommunitySupernode)
        .count();

    let (trace_en, trace_th) = format_prediction_traces(
        clean_target.as_deref(),
        &filtered,
        total_candidates_evaluated,
        supernode_count,
    );

    LinkPredictionResponse {
        target: clean_target.map(|t| redact_secrets(&t).0),
        predicted_links: filtered,
        total_candidates_evaluated,
        supernode_count,
        trace_en,
        trace_th,
        elapsed_ms: started.elapsed().as_millis() as u64,
    }
}

/// Fail-closed scoped entry point for CA3 Latent Link Prediction.
///
/// Validates request parameters via [`LinkPredictionQueryRequest::sanitized`],
/// narrows scopes fail-closed via [`crate::brain::tokens::narrow_scopes`],
/// loads or builds the dual-graph read-only with **ZERO disk writes**,
/// applies namespace scoping via [`filter_hippo_dual_graph_by_scopes`], and
/// runs [`predict_links_for_phrase`].
pub fn predict_links_scoped(
    paths: &StorePaths,
    req: &LinkPredictionQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<LinkPredictionResponse> {
    let clean_req = req.sanitized()?;
    let effective_scopes =
        crate::brain::tokens::narrow_scopes(clean_req.namespace.as_deref(), allowed_scopes)?;

    // Read-only link prediction never persists on cache miss (guaranteeing zero disk writes).
    let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
    let scoped_graph = filter_hippo_dual_graph_by_scopes(&graph, effective_scopes.as_deref())?;

    Ok(predict_links_for_phrase(
        &scoped_graph,
        &clean_req,
        &PatternCompletionConfig::default(),
    ))
}

// ============================================================================
// v0.4 Analogical New-Idea Bridge (Cross-Domain Concept Synthesis with Evidence)
// ============================================================================

const ANALOGY_CROSS_DOMAIN_BOOST: f64 = 1.35;
const ANALOGY_MAX_PATHS_PER_PAIR: usize = 3;
const ANALOGY_MAX_HIGH_SALIENCE_CONCEPTS: usize = 64;
const ANALOGY_MAX_EXPANSION_FANOUT: usize = 16;

fn edge_kind_label(kind: HippoEdgeKind) -> &'static str {
    match kind {
        HippoEdgeKind::Factual => "factual",
        HippoEdgeKind::Synonymy => "synonymy",
        HippoEdgeKind::Containment => "containment",
        HippoEdgeKind::Causal => "causal",
        HippoEdgeKind::SupernodeMember => "supernode_member",
        HippoEdgeKind::LatentBridge => "latent_bridge",
    }
}

fn node_display_label(
    node_id: &str,
    graph: &HippoDualGraph,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    passage_by_id: &HashMap<&str, &HippoPassageNode>,
) -> String {
    let kind = graph
        .adjacency
        .node_kinds
        .get(node_id)
        .copied()
        .unwrap_or(HippoNodeKind::Phrase);
    witness_display_label(node_id, kind, phrase_by_id, passage_by_id)
}

fn node_has_namespace(
    node_id: &str,
    ns: &str,
    phrase_namespaces: &HashMap<&str, BTreeSet<String>>,
    passage_by_id: &HashMap<&str, &HippoPassageNode>,
) -> bool {
    if let Some(set) = phrase_namespaces.get(node_id) {
        return set.contains(ns);
    }
    if let Some(p) = passage_by_id.get(node_id) {
        return !p.is_superseded && normalize_namespace(&p.namespace) == ns;
    }
    false
}

fn format_evidence_path(steps: Vec<GraphEvidenceStep>) -> GraphEvidencePath {
    let hops = steps.len();
    let mut parts = Vec::with_capacity(steps.len() + 1);
    if let Some(first) = steps.first() {
        parts.push(first.from_label.clone());
    }
    for step in &steps {
        let rel = if step.relation.trim().is_empty() {
            step.edge_kind.as_str()
        } else {
            step.relation.as_str()
        };
        parts.push(format!("--[{rel}]--> {}", step.to_label));
    }
    let raw_summary = parts.join(" ");
    let (summary, _) = redact_secrets(&raw_summary);
    GraphEvidencePath {
        hops,
        steps,
        summary,
    }
}

/// Proposes verifiable cross-domain concept/algorithm syntheses connecting
/// high-salience unlinked concepts with explicit 2-hop / 3-hop graph evidence
/// paths and structural predicate analogy scores.
///
/// Guarantees:
/// - Never proposes pairs already linked by a direct `Factual`, `Causal`, or `Synonymy` edge.
/// - Every proposed synthesis carries at least one explicit verifiable [`GraphEvidencePath`].
/// - Strict same-namespace tenant isolation across endpoints AND every intermediate witness.
/// - Deterministic IDs (`analogy:<16hex>`), deterministic ordering, and secret-redacted text.
pub fn propose_analogical_idea_bridges(
    graph: &HippoDualGraph,
    cfg: &AnalogicalBridgeConfig,
) -> Vec<AnalogicalIdeaBridge> {
    let cfg = cfg.sanitized();
    if graph.phrases.len() < 2 {
        return Vec::new();
    }

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .filter(|p| !p.id.is_empty() && is_clean_bridge_phrase(p))
        .map(|p| (p.id.as_str(), p))
        .collect();
    if phrase_by_id.len() < 2 {
        return Vec::new();
    }

    let passage_by_id: HashMap<&str, &HippoPassageNode> = graph
        .passages
        .iter()
        .filter(|p| !p.id.is_empty())
        .map(|p| (p.id.as_str(), p))
        .collect();

    let phrase_namespaces: HashMap<&str, BTreeSet<String>> = phrase_by_id
        .iter()
        .map(|(&id, p)| {
            let set: BTreeSet<String> = p
                .namespaces
                .iter()
                .map(|ns| normalize_namespace(ns))
                .filter(|ns| !ns.is_empty())
                .collect();
            (id, set)
        })
        .collect();

    // 1. Collect direct phrase pairs (never propose already directly connected concepts).
    let mut direct_pairs: HashSet<(&str, &str)> = HashSet::new();
    for (src_id, entries) in &graph.adjacency.neighbors {
        if !phrase_by_id.contains_key(src_id.as_str()) {
            continue;
        }
        for entry in entries {
            if entry.target_kind != HippoNodeKind::Phrase || entry.target_id == *src_id {
                continue;
            }
            if matches!(
                entry.edge_kind,
                HippoEdgeKind::Factual | HippoEdgeKind::Causal | HippoEdgeKind::Synonymy
            ) {
                if let Some(&target_ref) = phrase_by_id.get(entry.target_id.as_str()) {
                    direct_pairs.insert(canonical_pair(src_id.as_str(), target_ref.id.as_str()));
                }
            }
        }
    }

    // 2. Infer domain labels per phrase from community supernodes (fallback: primary passage title).
    let supernodes = build_community_supernodes(graph, &SupernodeConfig::default());
    let mut domain_by_phrase: HashMap<&str, String> = HashMap::new();
    let mut passage_to_supernode: HashMap<&str, &str> = HashMap::new();
    for sn in &supernodes {
        for pid in &sn.member_passage_ids {
            passage_to_supernode
                .entry(pid.as_str())
                .or_insert(sn.label.as_str());
        }
        for phr_id in &sn.top_phrase_ids {
            if let Some(&p) = phrase_by_id.get(phr_id.as_str()) {
                domain_by_phrase
                    .entry(p.id.as_str())
                    .or_insert_with(|| redact_secrets(&inline_text(&sn.label)).0);
            }
        }
    }
    for (&pid, node) in &phrase_by_id {
        domain_by_phrase.entry(pid).or_insert_with(|| {
            for passage_id in &node.passage_ids {
                if let Some(sn_label) = passage_to_supernode.get(passage_id.as_str()) {
                    return redact_secrets(&inline_text(sn_label)).0;
                }
                if let Some(pass) = passage_by_id.get(passage_id.as_str()) {
                    let t = inline_text(&pass.doc_title);
                    if !t.is_empty() {
                        return redact_secrets(&t).0;
                    }
                }
            }
            node.entity_type.clone()
        });
    }

    // 3. Collect structural predicate signatures per phrase from active triples.
    let mut predicates_by_phrase: HashMap<&str, BTreeSet<String>> = HashMap::new();
    for triple in &graph.triples {
        if triple.temporal_status.eq_ignore_ascii_case("superseded") {
            continue;
        }
        let pred = triple.predicate.trim().to_ascii_uppercase();
        if pred.is_empty() {
            continue;
        }
        if phrase_by_id.contains_key(triple.subject_id.as_str()) {
            predicates_by_phrase
                .entry(triple.subject_id.as_str())
                .or_default()
                .insert(pred.clone());
        }
        if phrase_by_id.contains_key(triple.object_id.as_str()) {
            predicates_by_phrase
                .entry(triple.object_id.as_str())
                .or_default()
                .insert(pred);
        }
    }

    // 4. Compute normalized concept salience for clean phrases and keep top salient concepts.
    let mut raw_salience: HashMap<&str, f64> = HashMap::with_capacity(phrase_by_id.len());
    let mut max_raw = 0.0_f64;
    for (&pid, node) in &phrase_by_id {
        let deg = graph
            .adjacency
            .neighbors
            .get(pid)
            .map_or(node.degree, Vec::len);
        if deg == 0 || deg > cfg.max_witness_degree {
            continue;
        }
        let idf = if node.idf_weight.is_finite() && node.idf_weight > 0.0 {
            node.idf_weight
        } else {
            1.0
        };
        let pred_bonus = 1.0 + (predicates_by_phrase.get(pid).map_or(0, BTreeSet::len) as f64 * 0.15);
        let raw = (idf * (1.0 + (node.doc_freq as f64).ln_1p()) * pred_bonus)
            / (1.0 + (deg as f64).ln_1p()).max(1.0);
        if raw.is_finite() && raw > 0.0 {
            max_raw = max_raw.max(raw);
            raw_salience.insert(pid, raw);
        }
    }
    if max_raw <= 0.0 {
        return Vec::new();
    }

    let mut salience_by_phrase: HashMap<&str, f64> = HashMap::with_capacity(raw_salience.len());
    let mut top_concepts: Vec<(&str, f64)> = raw_salience
        .into_iter()
        .map(|(pid, raw)| {
            let norm = round6((raw / max_raw).clamp(0.05, 1.0));
            salience_by_phrase.insert(pid, norm);
            (pid, norm)
        })
        .collect();
    top_concepts.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(b.0)));
    top_concepts.truncate(ANALOGY_MAX_HIGH_SALIENCE_CONCEPTS);
    let salient_set: HashSet<&str> = top_concepts.iter().map(|&(pid, _)| pid).collect();

    // 5. Discover explicit verifiable 2-hop and 3-hop paths between unlinked salient concepts.
    struct AnalogyAcc {
        path_weight: f64,
        paths: Vec<GraphEvidencePath>,
        seen_path_summaries: HashSet<String>,
    }
    let mut accumulators: HashMap<(String, &str, &str), AnalogyAcc> = HashMap::new();

    for &(src_id, _) in &top_concepts {
        let Some(src_ns) = phrase_namespaces.get(src_id) else {
            continue;
        };
        let Some(src_edges) = graph.adjacency.neighbors.get(src_id) else {
            continue;
        };
        let src_label = node_display_label(src_id, graph, &phrase_by_id, &passage_by_id);

        for e1 in src_edges.iter().take(ANALOGY_MAX_EXPANSION_FANOUT) {
            if e1.is_superseded
                || e1.target_id == src_id
                || matches!(
                    e1.edge_kind,
                    HippoEdgeKind::LatentBridge | HippoEdgeKind::SupernodeMember
                )
            {
                continue;
            }
            let w1_id = e1.target_id.as_str();
            let Some(w1_edges) = graph.adjacency.neighbors.get(w1_id) else {
                continue;
            };
            let deg_w1 = w1_edges.len();
            if deg_w1 < 2 || deg_w1 > cfg.max_witness_degree {
                continue;
            }
            let w1_label = node_display_label(w1_id, graph, &phrase_by_id, &passage_by_id);
            let step1 = GraphEvidenceStep {
                from_id: src_id.to_string(),
                from_label: src_label.clone(),
                relation: if e1.relation.trim().is_empty() {
                    edge_kind_label(e1.edge_kind).to_string()
                } else {
                    e1.relation.clone()
                },
                edge_kind: edge_kind_label(e1.edge_kind).to_string(),
                to_id: w1_id.to_string(),
                to_label: w1_label.clone(),
            };

            for e2 in w1_edges.iter().take(ANALOGY_MAX_EXPANSION_FANOUT) {
                if e2.is_superseded
                    || e2.target_id == src_id
                    || e2.target_id == w1_id
                    || matches!(
                        e2.edge_kind,
                        HippoEdgeKind::LatentBridge | HippoEdgeKind::SupernodeMember
                    )
                {
                    continue;
                }
                let n2_id = e2.target_id.as_str();
                let n2_label = node_display_label(n2_id, graph, &phrase_by_id, &passage_by_id);
                let step2 = GraphEvidenceStep {
                    from_id: w1_id.to_string(),
                    from_label: w1_label.clone(),
                    relation: if e2.relation.trim().is_empty() {
                        edge_kind_label(e2.edge_kind).to_string()
                    } else {
                        e2.relation.clone()
                    },
                    edge_kind: edge_kind_label(e2.edge_kind).to_string(),
                    to_id: n2_id.to_string(),
                    to_label: n2_label.clone(),
                };

                // 2-hop candidate: src_id -> w1_id -> n2_id (where n2_id is a salient unlinked concept)
                if e2.target_kind == HippoNodeKind::Phrase && salient_set.contains(n2_id) {
                    let (u, v) = canonical_pair(src_id, n2_id);
                    if !direct_pairs.contains(&(u, v)) {
                        if let Some(dst_ns) = phrase_namespaces.get(n2_id) {
                            let hop_weight = 1.0 / (1.0 + deg_w1 as f64).ln().max(0.5);
                            let path = format_evidence_path(vec![step1.clone(), step2.clone()]);
                            for ns in src_ns.intersection(dst_ns) {
                                if !node_has_namespace(w1_id, ns, &phrase_namespaces, &passage_by_id)
                                {
                                    continue;
                                }
                                let acc = accumulators
                                    .entry((ns.clone(), u, v))
                                    .or_insert_with(|| AnalogyAcc {
                                        path_weight: 0.0,
                                        paths: Vec::new(),
                                        seen_path_summaries: HashSet::new(),
                                    });
                                acc.path_weight += hop_weight;
                                if acc.paths.len() < ANALOGY_MAX_PATHS_PER_PAIR
                                    && acc.seen_path_summaries.insert(path.summary.clone())
                                {
                                    acc.paths.push(path.clone());
                                }
                            }
                        }
                    }
                }

                // 3-hop cross-domain structural candidate: src_id -> w1_id -> w2_id -> dst_id
                if cfg.max_hops >= 3 {
                    let Some(w2_edges) = graph.adjacency.neighbors.get(n2_id) else {
                        continue;
                    };
                    let deg_w2 = w2_edges.len();
                    if deg_w2 < 2 || deg_w2 > cfg.max_witness_degree {
                        continue;
                    }
                    for e3 in w2_edges.iter().take(ANALOGY_MAX_EXPANSION_FANOUT) {
                        if e3.is_superseded
                            || e3.target_kind != HippoNodeKind::Phrase
                            || e3.target_id == src_id
                            || e3.target_id == w1_id
                            || e3.target_id == n2_id
                            || matches!(
                                e3.edge_kind,
                                HippoEdgeKind::LatentBridge | HippoEdgeKind::SupernodeMember
                            )
                        {
                            continue;
                        }
                        let dst_id = e3.target_id.as_str();
                        if !salient_set.contains(dst_id) {
                            continue;
                        }
                        let (u, v) = canonical_pair(src_id, dst_id);
                        if direct_pairs.contains(&(u, v)) {
                            continue;
                        }
                        let Some(dst_ns) = phrase_namespaces.get(dst_id) else {
                            continue;
                        };
                        let dst_label =
                            node_display_label(dst_id, graph, &phrase_by_id, &passage_by_id);
                        let step3 = GraphEvidenceStep {
                            from_id: n2_id.to_string(),
                            from_label: n2_label.clone(),
                            relation: if e3.relation.trim().is_empty() {
                                edge_kind_label(e3.edge_kind).to_string()
                            } else {
                                e3.relation.clone()
                            },
                            edge_kind: edge_kind_label(e3.edge_kind).to_string(),
                            to_id: dst_id.to_string(),
                            to_label: dst_label,
                        };
                        let hop_weight = 0.65
                            / ((1.0 + deg_w1 as f64).ln().max(0.5)
                                * (1.0 + deg_w2 as f64).ln().max(0.5));
                        let path = format_evidence_path(vec![step1.clone(), step2.clone(), step3]);
                        for ns in src_ns.intersection(dst_ns) {
                            if !node_has_namespace(w1_id, ns, &phrase_namespaces, &passage_by_id)
                                || !node_has_namespace(
                                    n2_id,
                                    ns,
                                    &phrase_namespaces,
                                    &passage_by_id,
                                )
                            {
                                continue;
                            }
                            let acc = accumulators
                                .entry((ns.clone(), u, v))
                                .or_insert_with(|| AnalogyAcc {
                                    path_weight: 0.0,
                                    paths: Vec::new(),
                                    seen_path_summaries: HashSet::new(),
                                });
                            acc.path_weight += hop_weight;
                            if acc.paths.len() < ANALOGY_MAX_PATHS_PER_PAIR
                                && acc.seen_path_summaries.insert(path.summary.clone())
                            {
                                acc.paths.push(path.clone());
                            }
                        }
                    }
                }
            }
        }
    }

    // 6. Score, filter, and assemble deterministic AnalogicalIdeaBridge proposals.
    let mut bridges: Vec<AnalogicalIdeaBridge> = Vec::with_capacity(accumulators.len());
    for ((ns, u, v), mut acc) in accumulators {
        if acc.paths.is_empty() {
            continue;
        }
        acc.paths
            .sort_by(|a, b| a.hops.cmp(&b.hops).then_with(|| a.summary.cmp(&b.summary)));

        let Some(&node_a) = phrase_by_id.get(u) else {
            continue;
        };
        let Some(&node_b) = phrase_by_id.get(v) else {
            continue;
        };
        let concept_a = redact_secrets(&inline_text(&node_a.surface)).0;
        let concept_b = redact_secrets(&inline_text(&node_b.surface)).0;
        let domain_a = domain_by_phrase
            .get(u)
            .cloned()
            .unwrap_or_else(|| node_a.entity_type.clone());
        let domain_b = domain_by_phrase
            .get(v)
            .cloned()
            .unwrap_or_else(|| node_b.entity_type.clone());
        let cross_domain = !domain_a.eq_ignore_ascii_case(&domain_b);

        let salience_a = salience_by_phrase.get(u).copied().unwrap_or(0.5);
        let salience_b = salience_by_phrase.get(v).copied().unwrap_or(0.5);
        let combined_salience = (salience_a * salience_b).sqrt();

        let preds_a = predicates_by_phrase.get(u);
        let preds_b = predicates_by_phrase.get(v);
        let (shared_predicates, pred_jaccard) = match (preds_a, preds_b) {
            (Some(pa), Some(pb)) if !pa.is_empty() && !pb.is_empty() => {
                let shared: Vec<String> = pa.intersection(pb).cloned().collect();
                let union = pa.len() + pb.len() - shared.len();
                let jaccard = if union == 0 {
                    0.0
                } else {
                    shared.len() as f64 / union as f64
                };
                (shared, jaccard)
            }
            _ => (Vec::new(), 0.0),
        };

        let path_signal = (1.0 - (-acc.path_weight).exp()).clamp(0.0, 1.0);
        let structural_analogy_score =
            round6((0.65 * path_signal + 0.35 * pred_jaccard).clamp(0.0, 1.0));
        let domain_mult = if cross_domain && cfg.prefer_cross_domain {
            ANALOGY_CROSS_DOMAIN_BOOST
        } else {
            1.0
        };
        let raw_synthesis = (0.55 * structural_analogy_score + 0.45 * combined_salience) * domain_mult;
        let synthesis_score = round6(raw_synthesis.clamp(0.0, 1.0));
        if synthesis_score < cfg.min_score {
            continue;
        }

        let primary_path = &acc.paths[0].summary;
        let shared_clause_en = if shared_predicates.is_empty() {
            String::new()
        } else {
            format!(" sharing structural roles [{}]", shared_predicates.join(", "))
        };
        let shared_clause_th = if shared_predicates.is_empty() {
            String::new()
        } else {
            format!(" โดยมีบทบาทโครงสร้างร่วม [{}]", shared_predicates.join(", "))
        };
        let hypothesis_en = redact_secrets(&format!(
            "Cross-domain synthesis hypothesis: combine `{concept_a}` ({domain_a}) with `{concept_b}` ({domain_b}){shared_clause_en}; verified via graph path: {primary_path}"
        ))
        .0;
        let hypothesis_th = redact_secrets(&format!(
            "สมมติฐานการผสานแนวคิดข้ามโดเมน: นำ `{concept_a}` ({domain_a}) มาผสานกับ `{concept_b}` ({domain_b}){shared_clause_th} โดยอ้างอิงเส้นทางกราฟ: {primary_path}"
        ))
        .0;

        let id = format!(
            "analogy:{}",
            &sha256_hex(&format!("{ns}|{u}|{v}"))[..16]
        );

        bridges.push(AnalogicalIdeaBridge {
            id,
            concept_a_id: u.to_string(),
            concept_a,
            domain_a,
            concept_b_id: v.to_string(),
            concept_b,
            domain_b,
            cross_domain,
            synthesis_score,
            salience_a,
            salience_b,
            structural_analogy_score,
            shared_predicates,
            evidence_paths: acc.paths,
            hypothesis_en,
            hypothesis_th,
            namespaces: vec![ns],
        });
    }

    bridges.sort_by(|a, b| {
        b.synthesis_score
            .total_cmp(&a.synthesis_score)
            .then_with(|| b.cross_domain.cmp(&a.cross_domain))
            .then_with(|| a.concept_a_id.cmp(&b.concept_a_id))
            .then_with(|| a.concept_b_id.cmp(&b.concept_b_id))
    });
    bridges.truncate(cfg.max_bridges);
    bridges
}

/// Fail-closed scoped entry point for Analogical New-Idea Bridge discovery
/// (ZERO disk writes; strict namespace isolation).
pub fn propose_analogical_idea_bridges_scoped(
    paths: &StorePaths,
    req: &AnalogicalBridgeRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<AnalogicalBridgeResponse> {
    let started = Instant::now();
    let clean_req = req.sanitized()?;
    let effective_scopes =
        crate::brain::tokens::narrow_scopes(clean_req.namespace.as_deref(), allowed_scopes)?;

    let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
    let scoped_graph = filter_hippo_dual_graph_by_scopes(&graph, effective_scopes.as_deref())?;

    let mut cfg = AnalogicalBridgeConfig::default();
    if let Some(min_score) = clean_req.min_score {
        cfg.min_score = min_score;
    }

    let all_bridges = propose_analogical_idea_bridges(&scoped_graph, &cfg);
    let total_candidates_evaluated = all_bridges.len();

    let clean_target = clean_req.target.clone();
    let target_ctx = clean_target
        .as_deref()
        .map(|t| (t, t.to_lowercase(), canonicalize_phrase(t)));
    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = scoped_graph
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p))
        .collect();

    let mut filtered: Vec<AnalogicalIdeaBridge> = all_bridges
        .into_iter()
        .filter(|b| {
            if clean_req.cross_domain_only && !b.cross_domain {
                return false;
            }
            if let Some((target, ref target_lower, ref target_canon)) = target_ctx {
                endpoint_matches_target(
                    &b.concept_a_id,
                    &b.concept_a,
                    phrase_by_id.get(b.concept_a_id.as_str()).copied(),
                    target,
                    target_lower,
                    target_canon,
                ) || endpoint_matches_target(
                    &b.concept_b_id,
                    &b.concept_b,
                    phrase_by_id.get(b.concept_b_id.as_str()).copied(),
                    target,
                    target_lower,
                    target_canon,
                )
            } else {
                true
            }
        })
        .collect();
    filtered.truncate(clean_req.top_k);

    let supernode_count = build_community_supernodes(&scoped_graph, &SupernodeConfig::default()).len();
    let target_en = clean_target.as_deref().unwrap_or("global");
    let trace_en = redact_secrets(&format!(
        "Analogical Concept Bridge (target: {target_en}): {}/{total_candidates_evaluated} verifiable syntheses | Supernodes: {supernode_count}",
        filtered.len()
    ))
    .0;
    let trace_th = redact_secrets(&format!(
        "สะพานแนวคิดเชิงอุปมา (เป้าหมาย: {target_en}): พบ {}/{total_candidates_evaluated} แนวคิดผสานที่มีเส้นทางหลักฐานยืนยัน | โหนดชุมชน: {supernode_count}",
        filtered.len()
    ))
    .0;

    Ok(AnalogicalBridgeResponse {
        target: clean_target.map(|t| redact_secrets(&t).0),
        bridges: filtered,
        total_candidates_evaluated,
        supernode_count,
        trace_en,
        trace_th,
        elapsed_ms: started.elapsed().as_millis() as u64,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{chunks_file, documents_file};
    use crate::brain::types::{BrainChunk, BrainDocKind, BrainDocument};
    use crate::graphrag::hippo::adjacency::build_hippo_adjacency;
    use crate::graphrag::hippo::builder::compute_dual_graph_stats;
    use crate::graphrag::hippo::persistence::hippo_dual_graph_path;
    use crate::graphrag::hippo::types::{
        HippoContainmentEdge, HippoDualGraphStats, HippoSynonymEdge, HippoTriple,
        HIPPO_DUAL_GRAPH_VERSION,
    };
    use tempfile::tempdir;

    fn make_phrase(id: &str, surface: &str, namespaces: &[&str]) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: canonicalize_phrase(surface),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 1,
            idf_weight: 1.5,
            namespaces: namespaces.iter().map(|s| (*s).to_string()).collect(),
            passage_ids: Vec::new(),
            degree: 0,
        }
    }

    fn make_passage(id: &str, title: &str, namespace: &str) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: format!("chunk:{id}"),
            doc_id: format!("doc:{id}"),
            doc_title: title.to_string(),
            source_path: None,
            namespace: namespace.to_string(),
            preview: title.to_string(),
            tokens: Vec::new(),
            token_count: 8,
            timestamp: None,
            phrase_ids: Vec::new(),
            is_superseded: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_triple(
        id: &str,
        subj_id: &str,
        subj: &str,
        pred: &str,
        obj_id: &str,
        obj: &str,
        passage_id: &str,
        namespace: &str,
    ) -> HippoTriple {
        HippoTriple {
            id: id.to_string(),
            subject_id: subj_id.to_string(),
            subject: subj.to_string(),
            predicate: pred.to_string(),
            object_id: obj_id.to_string(),
            object: obj.to_string(),
            passage_id: passage_id.to_string(),
            chunk_id: format!("chunk:{passage_id}"),
            doc_id: format!("doc:{passage_id}"),
            namespace: namespace.to_string(),
            confidence: 0.9,
            relation_family: "dependency".to_string(),
            temporal_status: "active".to_string(),
            valid_from: None,
            valid_until: None,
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
    fn predicts_unwritten_two_hop_gateway_ratelimiter_bridge() {
        let phrases = vec![
            make_phrase("phrase:gateway", "Gateway", &["default"]),
            make_phrase("phrase:edgeproxy", "EdgeProxy", &["default"]),
            make_phrase("phrase:ratelimiter", "RateLimiter", &["default"]),
        ];
        // No passages attached so witness is strictly the shared Phrase node `EdgeProxy` (deg = 2).
        let triples = vec![
            make_triple(
                "triple:1",
                "phrase:gateway",
                "Gateway",
                "ROUTES_TO",
                "phrase:edgeproxy",
                "EdgeProxy",
                "passage:none",
                "default",
            ),
            make_triple(
                "triple:2",
                "phrase:edgeproxy",
                "EdgeProxy",
                "ENFORCES",
                "phrase:ratelimiter",
                "RateLimiter",
                "passage:none",
                "default",
            ),
        ];
        let graph = assemble_graph(phrases, Vec::new(), triples, Vec::new(), Vec::new());

        let bridges = predict_latent_bridges(&graph, &PatternCompletionConfig::default());
        assert_eq!(bridges.len(), 1);
        let bridge = &bridges[0];
        assert_eq!(bridge.phrase_a, "phrase:gateway");
        assert_eq!(bridge.phrase_b, "phrase:ratelimiter");
        assert_eq!(bridge.surface_a, "Gateway");
        assert_eq!(bridge.surface_b, "RateLimiter");
        assert_eq!(bridge.reason, "adamic_adar");
        assert_eq!(bridge.shared_witnesses, vec!["EdgeProxy".to_string()]);
        assert_eq!(bridge.namespaces, vec!["default".to_string()]);
        assert!(bridge.id.starts_with("latent:"));
        assert_eq!(bridge.id.len(), "latent:".len() + 16);

        let expected_aa = 1.0 / (1.0_f64 + 2.0).ln().max(0.5);
        let expected_ra = 0.5_f64;
        let expected_score = round6(1.0 - (-(0.55 * expected_aa + 1.40 * expected_ra)).exp());
        assert!((bridge.adamic_adar - round6(expected_aa)).abs() < 1e-6);
        assert!((bridge.resource_allocation - expected_ra).abs() < 1e-6);
        assert!((bridge.score - expected_score).abs() < 1e-6);

        // Targeted phrase prediction filters cleanly and produces bilingual traces.
        let req = LinkPredictionQueryRequest {
            target: Some("Gateway".to_string()),
            namespace: None,
            top_k: 5,
            min_score: Some(0.2),
        };
        let resp = predict_links_for_phrase(&graph, &req, &PatternCompletionConfig::default());
        assert_eq!(resp.predicted_links.len(), 1);
        assert_eq!(resp.total_candidates_evaluated, 1);
        assert!(resp.trace_en.contains("Gateway"));
        assert!(resp.trace_en.contains("RateLimiter"));
        assert!(resp.trace_th.contains("สะพานแฝง"));
    }

    #[test]
    fn skips_hyper_hub_witness_nodes() {
        let mut phrases = vec![make_phrase("phrase:hub", "GenericHub", &["default"])];
        let mut triples = Vec::new();
        for i in 0..8 {
            let id = format!("phrase:leaf{i}");
            let surface = format!("LeafNode{i}");
            phrases.push(make_phrase(&id, &surface, &["default"]));
            triples.push(make_triple(
                &format!("triple:hub-{i}"),
                "phrase:hub",
                "GenericHub",
                "MENTIONS",
                &id,
                &surface,
                "passage:none",
                "default",
            ));
        }
        let graph = assemble_graph(phrases, Vec::new(), triples, Vec::new(), Vec::new());

        let cfg = PatternCompletionConfig {
            max_witness_degree: 4,
            min_score: 0.01,
            ..PatternCompletionConfig::default()
        };
        let bridges = predict_latent_bridges(&graph, &cfg);
        assert!(
            bridges.is_empty(),
            "hyper-hub witness with degree 8 > max_witness_degree 4 must produce zero bridges"
        );
    }

    #[test]
    fn enforces_strict_namespace_isolation() {
        let phrases = vec![
            make_phrase("phrase:alpha_gw", "AlphaGateway", &["alpha"]),
            make_phrase("phrase:alpha_rl", "AlphaRateLimiter", &["alpha"]),
            make_phrase("phrase:beta_vault", "BetaVault", &["beta"]),
            make_phrase("phrase:shared_bus", "SharedBus", &["alpha", "beta"]),
        ];
        let triples = vec![
            make_triple(
                "triple:a1",
                "phrase:alpha_gw",
                "AlphaGateway",
                "USES",
                "phrase:shared_bus",
                "SharedBus",
                "passage:none",
                "alpha",
            ),
            make_triple(
                "triple:a2",
                "phrase:alpha_rl",
                "AlphaRateLimiter",
                "USES",
                "phrase:shared_bus",
                "SharedBus",
                "passage:none",
                "alpha",
            ),
            make_triple(
                "triple:b1",
                "phrase:beta_vault",
                "BetaVault",
                "USES",
                "phrase:shared_bus",
                "SharedBus",
                "passage:none",
                "beta",
            ),
        ];
        let graph = assemble_graph(phrases, Vec::new(), triples, Vec::new(), Vec::new());

        let bridges = predict_latent_bridges(&graph, &PatternCompletionConfig::default());
        assert_eq!(bridges.len(), 1);
        assert_eq!(bridges[0].phrase_a, "phrase:alpha_gw");
        assert_eq!(bridges[0].phrase_b, "phrase:alpha_rl");
        assert_eq!(bridges[0].namespaces, vec!["alpha".to_string()]);
        assert!(bridges
            .iter()
            .all(|b| b.phrase_a != "phrase:beta_vault" && b.phrase_b != "phrase:beta_vault"));
    }

    #[test]
    fn synonym_triangle_boosts_score_and_sets_reason() {
        // Two symmetric 2-hop triangles (each witness has degree == 2):
        // 1) Factual-only triangle: a1 - w_plain - a2
        // 2) Synonym triangle: b1 -(synonym)-> w_syn -(factual)-> b2
        let phrases = vec![
            make_phrase("phrase:a1", "PlainA", &["default"]),
            make_phrase("phrase:a2", "PlainB", &["default"]),
            make_phrase("phrase:w_plain", "PlainWitness", &["default"]),
            make_phrase("phrase:b1", "SynA", &["default"]),
            make_phrase("phrase:b2", "SynB", &["default"]),
            make_phrase("phrase:w_syn", "SynWitness", &["default"]),
        ];
        let triples = vec![
            make_triple(
                "triple:p1",
                "phrase:a1",
                "PlainA",
                "USES",
                "phrase:w_plain",
                "PlainWitness",
                "passage:none",
                "default",
            ),
            make_triple(
                "triple:p2",
                "phrase:w_plain",
                "PlainWitness",
                "USES",
                "phrase:a2",
                "PlainB",
                "passage:none",
                "default",
            ),
            make_triple(
                "triple:s2",
                "phrase:w_syn",
                "SynWitness",
                "USES",
                "phrase:b2",
                "SynB",
                "passage:none",
                "default",
            ),
        ];
        let synonym_edges = vec![HippoSynonymEdge {
            phrase_a: "phrase:b1".to_string(),
            phrase_b: "phrase:w_syn".to_string(),
            similarity: 0.92,
            reason: "lexicon_bilingual".to_string(),
        }];
        let graph = assemble_graph(phrases, Vec::new(), triples, synonym_edges, Vec::new());

        let bridges = predict_latent_bridges(&graph, &PatternCompletionConfig::default());
        assert_eq!(bridges.len(), 2);

        let syn_bridge = bridges
            .iter()
            .find(|b| b.phrase_a == "phrase:b1" && b.phrase_b == "phrase:b2")
            .expect("synonym triangle bridge");
        let plain_bridge = bridges
            .iter()
            .find(|b| b.phrase_a == "phrase:a1" && b.phrase_b == "phrase:a2")
            .expect("plain factual bridge");

        assert_eq!(syn_bridge.reason, "synonym_triangle");
        assert_eq!(plain_bridge.reason, "adamic_adar");
        assert!(syn_bridge.score > plain_bridge.score);
        assert!(syn_bridge.adamic_adar > plain_bridge.adamic_adar);
        assert!(syn_bridge.resource_allocation > plain_bridge.resource_allocation);
        // Sorted deterministically: higher-scoring synonym triangle comes first.
        assert_eq!(bridges[0].id, syn_bridge.id);
    }

    #[test]
    fn predicts_co_passage_bridge_when_witness_is_passage() {
        let phrases = vec![
            make_phrase("phrase:gateway", "Gateway", &["default"]),
            make_phrase("phrase:ratelimiter", "RateLimiter", &["default"]),
        ];
        let passages = vec![make_passage("passage:p1", "Edge Architecture", "default")];
        let containment = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:gateway".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:ratelimiter".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: false,
            },
        ];
        let graph = assemble_graph(phrases, passages, Vec::new(), Vec::new(), containment);

        let bridges = predict_latent_bridges(&graph, &PatternCompletionConfig::default());
        assert_eq!(bridges.len(), 1);
        assert_eq!(bridges[0].reason, "co_passage");
        assert_eq!(
            bridges[0].shared_witnesses,
            vec!["Edge Architecture".to_string()]
        );
    }

    #[test]
    fn predict_links_scoped_enforces_isolation_and_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let make_doc = |id: &str, title: &str, ns: &str, content: &str| BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
            source: "unit-test".to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-27T00:00:00Z".to_string(),
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            content_hash: format!("doc-hash-{id}"),
            metadata: BTreeMap::new(),
        };
        let make_chunk = |id: &str, doc_id: &str, title: &str, ns: &str, text: &str| BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: ns.to_string(),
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
        };

        let docs = [
            make_doc(
                "doc-a1",
                "Alpha Ingress",
                "alpha",
                "Gateway depends on EdgeProxy for ingress traffic.",
            ),
            make_doc(
                "doc-a2",
                "Alpha Quotas",
                "alpha",
                "EdgeProxy uses RateLimiter for quota enforcement.",
            ),
            make_doc(
                "doc-b1",
                "Beta Ledger",
                "beta",
                "BetaVault depends on PolicyEngine for compliance audits.",
            ),
            make_doc(
                "doc-b2",
                "Beta Audit",
                "beta",
                "PolicyEngine uses AuditTrail for immutable logs.",
            ),
        ];
        let chunks = [
            make_chunk(
                "chunk-a1",
                "doc-a1",
                "Alpha Ingress",
                "alpha",
                "Gateway depends on EdgeProxy for ingress traffic.",
            ),
            make_chunk(
                "chunk-a2",
                "doc-a2",
                "Alpha Quotas",
                "alpha",
                "EdgeProxy uses RateLimiter for quota enforcement.",
            ),
            make_chunk(
                "chunk-b1",
                "doc-b1",
                "Beta Ledger",
                "beta",
                "BetaVault depends on PolicyEngine for compliance audits.",
            ),
            make_chunk(
                "chunk-b2",
                "doc-b2",
                "Beta Audit",
                "beta",
                "PolicyEngine uses AuditTrail for immutable logs.",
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

        let req = LinkPredictionQueryRequest {
            target: None,
            namespace: None,
            top_k: 10,
            min_score: Some(0.1),
        };
        let alpha_scope = ["alpha".to_string()];
        let resp = predict_links_scoped(&paths, &req, Some(alpha_scope.as_slice())).unwrap();

        // Zero disk writes guaranteed on cache miss.
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());
        assert!(!resp.predicted_links.is_empty());
        assert!(resp
            .predicted_links
            .iter()
            .all(|b| b.namespaces == vec!["alpha".to_string()]));
        assert!(!resp.trace_en.is_empty());
        assert!(!resp.trace_th.is_empty());

        // Cross-scope request fails closed with zero disk writes.
        let forbidden_req = LinkPredictionQueryRequest {
            namespace: Some("beta".to_string()),
            ..req.clone()
        };
        assert!(predict_links_scoped(&paths, &forbidden_req, Some(alpha_scope.as_slice())).is_err());
        assert!(!paths.graph.exists());

        // Empty allowed_scopes fails closed.
        let empty_scopes: &[String] = &[];
        assert!(predict_links_scoped(&paths, &req, Some(empty_scopes)).is_err());

        // NUL byte in target fails sanitization fail-closed.
        let bad_target_req = LinkPredictionQueryRequest {
            target: Some("bad\0target".to_string()),
            ..req
        };
        assert!(predict_links_scoped(&paths, &bad_target_req, None).is_err());
    }
}
