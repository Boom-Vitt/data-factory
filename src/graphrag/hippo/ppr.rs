//! Deterministic Dual-Seeded Personalized PageRank (PPR) solver over
//! PanyaForge's Neuro-Hippocampal Bipartite Dual-Graph (`HippoDualGraph`).

use std::collections::BTreeMap;

use super::query_types::{HippoPprConfig, HippoPprResult, MAX_HIPPO_PPR_ITERATIONS};
use super::types::{HippoAdjEntry, HippoDualGraph, HippoNodeKind};

/// Number of top-ranked passages included in Shannon entropy diagnostics.
const TOP_ENTROPY_PASSAGES: usize = 10;

/// Runs Dual-Seeded Personalized PageRank over `graph` using uniform (`1.0`)
/// custom edge multipliers.
pub fn run_dual_seeded_ppr(
    graph: &HippoDualGraph,
    phrase_seeds: &BTreeMap<String, f64>,
    passage_seeds: &BTreeMap<String, f64>,
    config: &HippoPprConfig,
) -> HippoPprResult {
    run_dual_seeded_ppr_with_edge_weight(graph, phrase_seeds, passage_seeds, config, |_, _| 1.0)
}

/// Runs Dual-Seeded Personalized PageRank over `graph` with a caller-supplied
/// per-edge weight multiplier `edge_multiplier(source_node_id, adj_entry)`.
///
/// Nodes are indexed densely (`0..num_nodes`) in deterministic lexicographical
/// order of `graph.adjacency.node_kinds.keys()`, so the power-iteration loop
/// performs only contiguous `Vec<f64>` indexing with zero hashing overhead.
pub fn run_dual_seeded_ppr_with_edge_weight<F>(
    graph: &HippoDualGraph,
    phrase_seeds: &BTreeMap<String, f64>,
    passage_seeds: &BTreeMap<String, f64>,
    config: &HippoPprConfig,
    edge_multiplier: F,
) -> HippoPprResult
where
    F: Fn(&str, &HippoAdjEntry) -> f64,
{
    let num_nodes = graph.adjacency.node_kinds.len();
    if num_nodes == 0 {
        return HippoPprResult::default();
    }

    // 1. Deterministic dense node table ordered by `node_kinds.keys()` (BTreeMap).
    let mut node_ids: Vec<&str> = Vec::with_capacity(num_nodes);
    let mut node_kinds: Vec<HippoNodeKind> = Vec::with_capacity(num_nodes);
    for (id, &kind) in &graph.adjacency.node_kinds {
        node_ids.push(id.as_str());
        node_kinds.push(kind);
    }

    // 2. Build combined normalized reset vector `p0`.
    let defaults = HippoPprConfig::default();
    let w_p = if config.passage_node_weight.is_finite() {
        config.passage_node_weight.clamp(0.0, 1.0)
    } else {
        defaults.passage_node_weight
    };

    let (phrase_entries, phrase_sum) = collect_valid_seeds(&node_ids, phrase_seeds);
    let (passage_entries, passage_sum) = collect_valid_seeds(&node_ids, passage_seeds);

    if phrase_entries.is_empty() && passage_entries.is_empty() {
        return HippoPprResult::default();
    }

    let mut p0 = vec![0.0_f64; num_nodes];
    let (phrase_seed_count, passage_seed_count) = match (
        !phrase_entries.is_empty(),
        !passage_entries.is_empty(),
    ) {
        (true, true) => {
            let phrase_mix = 1.0 - w_p;
            let passage_mix = w_p;
            if phrase_mix > 0.0 {
                for &(idx, w) in &phrase_entries {
                    p0[idx] += phrase_mix * (w / phrase_sum);
                }
            }
            if passage_mix > 0.0 {
                for &(idx, w) in &passage_entries {
                    p0[idx] += passage_mix * (w / passage_sum);
                }
            }
            (
                if phrase_mix > 0.0 {
                    phrase_entries.len()
                } else {
                    0
                },
                if passage_mix > 0.0 {
                    passage_entries.len()
                } else {
                    0
                },
            )
        }
        (true, false) => {
            for &(idx, w) in &phrase_entries {
                p0[idx] += w / phrase_sum;
            }
            (phrase_entries.len(), 0)
        }
        (false, true) => {
            for &(idx, w) in &passage_entries {
                p0[idx] += w / passage_sum;
            }
            (0, passage_entries.len())
        }
        (false, false) => return HippoPprResult::default(),
    };

    let p0_sum: f64 = p0.iter().sum();
    if !p0_sum.is_finite() || p0_sum <= 0.0 {
        return HippoPprResult::default();
    }
    if (p0_sum - 1.0).abs() > 1e-15 {
        for v in &mut p0 {
            *v /= p0_sum;
        }
    }

    // 3. Build row-normalized CSR transition matrix using effective edge weights.
    let superseded_factor = if config.superseded_edge_factor.is_finite() {
        config.superseded_edge_factor.clamp(0.01, 1.0)
    } else {
        defaults.superseded_edge_factor
    };

    let mut row_offsets: Vec<usize> = Vec::with_capacity(num_nodes + 1);
    let mut col_indices: Vec<usize> = Vec::new();
    let mut col_probs: Vec<f64> = Vec::new();
    let mut scratch_edges: Vec<(usize, f64)> = Vec::new();
    row_offsets.push(0);

    for &u_id in &node_ids {
        scratch_edges.clear();
        let mut out_sum = 0.0_f64;

        if let Some(entries) = graph.adjacency.neighbors.get(u_id) {
            for entry in entries {
                let Ok(v_idx) = node_ids.binary_search(&entry.target_id.as_str()) else {
                    continue;
                };
                let mult = edge_multiplier(u_id, entry);
                let sup = if entry.is_superseded {
                    superseded_factor
                } else {
                    1.0
                };
                let eff_w = entry.weight * mult * sup;
                if eff_w.is_finite() && eff_w > 0.0 {
                    scratch_edges.push((v_idx, eff_w));
                    out_sum += eff_w;
                }
            }
        }

        if out_sum.is_finite() && out_sum > 0.0 {
            for &(v_idx, eff_w) in &scratch_edges {
                col_indices.push(v_idx);
                col_probs.push(eff_w / out_sum);
            }
        }
        row_offsets.push(col_indices.len());
    }

    // 4. Power iteration: r_{t+1} = alpha * p0 + (1 - alpha) * (P^T * r_t + dangling_mass * p0).
    let alpha = if config.alpha.is_finite() {
        config.alpha.clamp(0.0, 1.0)
    } else {
        defaults.alpha
    };
    let one_minus_alpha = 1.0 - alpha;
    let max_iterations = config.max_iterations.clamp(1, MAX_HIPPO_PPR_ITERATIONS);
    let tolerance = if config.tolerance.is_finite() {
        config.tolerance.max(1e-9)
    } else {
        defaults.tolerance
    };

    let mut r = p0.clone();
    let mut next = vec![0.0_f64; num_nodes];
    let mut iterations_run = 0usize;
    let mut final_l1_delta = 0.0_f64;

    for iter in 1..=max_iterations {
        next.fill(0.0);
        let mut dangling_mass = 0.0_f64;

        for u in 0..num_nodes {
            let ru = r[u];
            if ru <= 0.0 {
                continue;
            }
            let start = row_offsets[u];
            let end = row_offsets[u + 1];
            if start == end {
                dangling_mass += ru;
            } else {
                for k in start..end {
                    next[col_indices[k]] += ru * col_probs[k];
                }
            }
        }

        let reset_scale = alpha + one_minus_alpha * dangling_mass;
        let mut l1_delta = 0.0_f64;
        for i in 0..num_nodes {
            let updated = one_minus_alpha * next[i] + reset_scale * p0[i];
            next[i] = updated;
            l1_delta += (updated - r[i]).abs();
        }

        std::mem::swap(&mut r, &mut next);
        iterations_run = iter;
        final_l1_delta = l1_delta;

        if l1_delta <= tolerance {
            break;
        }
    }

    // 5. Split converged vector `r` by node kind and compute top-10 passage entropy.
    let mut passage_scores = BTreeMap::new();
    let mut phrase_scores = BTreeMap::new();

    for i in 0..num_nodes {
        let score = r[i];
        if !score.is_finite() || score <= 0.0 {
            continue;
        }
        match node_kinds[i] {
            HippoNodeKind::Passage => {
                passage_scores.insert(node_ids[i].to_string(), score);
            }
            HippoNodeKind::Phrase => {
                phrase_scores.insert(node_ids[i].to_string(), score);
            }
            // Transit-only node: participates in the `0..num_nodes` power-iteration matrix
            // (preserving L1 mass conservation across all 3 node kinds) without polluting
            // `passage_scores` or `phrase_scores`.
            HippoNodeKind::CommunitySupernode => {}
        }
    }

    let passage_entropy = compute_top_k_shannon_entropy(&passage_scores, TOP_ENTROPY_PASSAGES);

    HippoPprResult {
        passage_scores,
        phrase_scores,
        iterations_run,
        final_l1_delta,
        passage_entropy,
        phrase_seed_count,
        passage_seed_count,
    }
}

fn collect_valid_seeds(
    sorted_node_ids: &[&str],
    seeds: &BTreeMap<String, f64>,
) -> (Vec<(usize, f64)>, f64) {
    let mut valid = Vec::new();
    let mut total = 0.0_f64;

    for (id, &weight) in seeds {
        if !weight.is_finite() || weight <= 0.0 {
            continue;
        }
        if let Ok(idx) = sorted_node_ids.binary_search(&id.as_str()) {
            valid.push((idx, weight));
            total += weight;
        }
    }

    if !total.is_finite() || total <= 0.0 {
        return (Vec::new(), 0.0);
    }
    (valid, total)
}

fn compute_top_k_shannon_entropy(scores: &BTreeMap<String, f64>, k: usize) -> f64 {
    if scores.is_empty() || k == 0 {
        return 0.0;
    }

    let mut top: Vec<f64> = scores
        .values()
        .copied()
        .filter(|v| v.is_finite() && *v > 0.0)
        .collect();
    if top.is_empty() {
        return 0.0;
    }

    top.sort_by(|a, b| b.total_cmp(a));
    top.truncate(k);

    let total: f64 = top.iter().sum();
    if !total.is_finite() || total <= 0.0 {
        return 0.0;
    }

    let mut entropy = 0.0_f64;
    for s in top {
        let p = s / total;
        if p > 0.0 {
            entropy -= p * p.ln();
        }
    }
    if entropy <= 0.0 {
        0.0
    } else {
        entropy
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::types::{HippoAdjacency, HippoEdgeKind};

    fn make_graph(
        nodes: &[(&str, HippoNodeKind)],
        edges: &[(&str, &str, HippoEdgeKind, f64, &str, bool)],
    ) -> HippoDualGraph {
        let mut adjacency = HippoAdjacency::default();
        for &(id, kind) in nodes {
            adjacency.node_kinds.insert(id.to_string(), kind);
            adjacency.neighbors.entry(id.to_string()).or_default();
            adjacency.out_weight_sum.entry(id.to_string()).or_insert(0.0);
        }

        for &(from, to, edge_kind, weight, relation, is_superseded) in edges {
            let target_kind = *adjacency
                .node_kinds
                .get(to)
                .expect("target node must exist in test graph");
            adjacency
                .neighbors
                .entry(from.to_string())
                .or_default()
                .push(HippoAdjEntry {
                    target_id: to.to_string(),
                    target_kind,
                    edge_kind,
                    weight,
                    relation: relation.to_string(),
                    is_superseded,
                });
            *adjacency
                .out_weight_sum
                .entry(from.to_string())
                .or_insert(0.0) += weight;
        }

        HippoDualGraph {
            adjacency,
            ..HippoDualGraph::default()
        }
    }

    #[test]
    fn test_dual_seed_convergence_and_l1_conservation() {
        let graph = make_graph(
            &[
                ("phrase:rust", HippoNodeKind::Phrase),
                ("phrase:ppr", HippoNodeKind::Phrase),
                ("passage:c1", HippoNodeKind::Passage),
                ("passage:c2", HippoNodeKind::Passage),
            ],
            &[
                ("phrase:rust", "phrase:ppr", HippoEdgeKind::Factual, 1.0, "USES", false),
                ("phrase:ppr", "phrase:rust", HippoEdgeKind::Factual, 1.0, "USES", false),
                ("phrase:rust", "passage:c1", HippoEdgeKind::Containment, 1.5, "", false),
                ("passage:c1", "phrase:rust", HippoEdgeKind::Containment, 1.5, "", false),
                ("phrase:ppr", "passage:c2", HippoEdgeKind::Containment, 1.0, "", false),
                ("passage:c2", "phrase:ppr", HippoEdgeKind::Containment, 1.0, "", false),
            ],
        );

        let phrase_seeds = BTreeMap::from([
            ("phrase:rust".to_string(), 2.0),
            ("phrase:ppr".to_string(), 1.0),
        ]);
        let passage_seeds = BTreeMap::from([("passage:c1".to_string(), 3.0)]);
        let config = HippoPprConfig {
            alpha: 0.5,
            max_iterations: 50,
            tolerance: 1e-8,
            passage_node_weight: 0.25,
            superseded_edge_factor: 1.0,
        };

        let res = run_dual_seeded_ppr(&graph, &phrase_seeds, &passage_seeds, &config);
        let res_repeat = run_dual_seeded_ppr(&graph, &phrase_seeds, &passage_seeds, &config);

        assert_eq!(res, res_repeat);
        assert_eq!(res.phrase_seed_count, 2);
        assert_eq!(res.passage_seed_count, 1);
        assert!(res.iterations_run > 0 && res.iterations_run <= 50);
        assert!(res.final_l1_delta <= 1e-8);

        let total_mass: f64 =
            res.phrase_scores.values().sum::<f64>() + res.passage_scores.values().sum::<f64>();
        assert!((total_mass - 1.0).abs() < 1e-9);
        assert!(res.passage_scores["passage:c1"] > res.passage_scores["passage:c2"]);
        assert!(res.passage_entropy > 0.0);
    }

    #[test]
    fn test_multi_hop_propagation_phrase_synonym_phrase_passage() {
        let graph = make_graph(
            &[
                ("phrase:db", HippoNodeKind::Phrase),
                ("phrase:database", HippoNodeKind::Phrase),
                ("passage:pg", HippoNodeKind::Passage),
                ("passage:isolated", HippoNodeKind::Passage),
            ],
            &[
                ("phrase:db", "phrase:database", HippoEdgeKind::Synonymy, 0.9, "synonym", false),
                ("phrase:database", "phrase:db", HippoEdgeKind::Synonymy, 0.9, "synonym", false),
                ("phrase:database", "passage:pg", HippoEdgeKind::Containment, 1.0, "", false),
                ("passage:pg", "phrase:database", HippoEdgeKind::Containment, 1.0, "", false),
            ],
        );

        let phrase_seeds = BTreeMap::from([("phrase:db".to_string(), 1.0)]);
        let passage_seeds = BTreeMap::new();
        let config = HippoPprConfig::default();

        let res = run_dual_seeded_ppr(&graph, &phrase_seeds, &passage_seeds, &config);

        assert_eq!(res.phrase_seed_count, 1);
        assert_eq!(res.passage_seed_count, 0);
        assert!(*res.phrase_scores.get("phrase:database").unwrap_or(&0.0) > 0.0);
        assert!(*res.passage_scores.get("passage:pg").unwrap_or(&0.0) > 0.0);
        assert!(!res.passage_scores.contains_key("passage:isolated"));
        assert_eq!(res.passage_entropy, 0.0);

        let total_mass: f64 =
            res.phrase_scores.values().sum::<f64>() + res.passage_scores.values().sum::<f64>();
        assert!((total_mass - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_dangling_node_handling_preserves_l1_mass() {
        let graph = make_graph(
            &[
                ("phrase:a", HippoNodeKind::Phrase),
                ("passage:sink", HippoNodeKind::Passage),
            ],
            &[("phrase:a", "passage:sink", HippoEdgeKind::Containment, 1.0, "", false)],
        );

        let phrase_seeds = BTreeMap::from([("phrase:a".to_string(), 1.0)]);
        let passage_seeds = BTreeMap::new();
        let config = HippoPprConfig {
            alpha: 0.5,
            max_iterations: 60,
            tolerance: 1e-9,
            passage_node_weight: 0.0,
            superseded_edge_factor: 1.0,
        };

        let res = run_dual_seeded_ppr(&graph, &phrase_seeds, &passage_seeds, &config);

        // Analytical stationary solution for a -> sink (dangling) with alpha = 0.5:
        // r_a = 0.5 + 0.5 * r_sink, r_sink = 0.5 * r_a => r_a = 2/3, r_sink = 1/3.
        let r_a = res.phrase_scores["phrase:a"];
        let r_sink = res.passage_scores["passage:sink"];
        assert!((r_a - 2.0 / 3.0).abs() < 1e-6);
        assert!((r_sink - 1.0 / 3.0).abs() < 1e-6);
        assert!((r_a + r_sink - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_superseded_edge_factor_demotion() {
        let graph = make_graph(
            &[
                ("phrase:hub", HippoNodeKind::Phrase),
                ("passage:active", HippoNodeKind::Passage),
                ("passage:old", HippoNodeKind::Passage),
            ],
            &[
                ("phrase:hub", "passage:active", HippoEdgeKind::Containment, 1.0, "", false),
                ("phrase:hub", "passage:old", HippoEdgeKind::Containment, 1.0, "", true),
            ],
        );

        let phrase_seeds = BTreeMap::from([("phrase:hub".to_string(), 1.0)]);
        let passage_seeds = BTreeMap::new();

        let neutral = run_dual_seeded_ppr(
            &graph,
            &phrase_seeds,
            &passage_seeds,
            &HippoPprConfig {
                superseded_edge_factor: 1.0,
                ..HippoPprConfig::default()
            },
        );
        assert!(
            (neutral.passage_scores["passage:active"] - neutral.passage_scores["passage:old"])
                .abs()
                < 1e-9
        );

        let demoted = run_dual_seeded_ppr(
            &graph,
            &phrase_seeds,
            &passage_seeds,
            &HippoPprConfig {
                superseded_edge_factor: 0.1,
                ..HippoPprConfig::default()
            },
        );
        let ratio =
            demoted.passage_scores["passage:active"] / demoted.passage_scores["passage:old"];
        assert!((ratio - 10.0).abs() < 1e-6);
    }

    #[test]
    fn test_custom_edge_multiplier_callback() {
        let graph = make_graph(
            &[
                ("phrase:src", HippoNodeKind::Phrase),
                ("passage:causal", HippoNodeKind::Passage),
                ("passage:plain", HippoNodeKind::Passage),
            ],
            &[
                ("phrase:src", "passage:causal", HippoEdgeKind::Causal, 1.0, "MIGRATED_TO", false),
                ("phrase:src", "passage:plain", HippoEdgeKind::Containment, 1.0, "", false),
            ],
        );

        let phrase_seeds = BTreeMap::from([("phrase:src".to_string(), 1.0)]);
        let passage_seeds = BTreeMap::new();
        let config = HippoPprConfig::default();

        let boosted = run_dual_seeded_ppr_with_edge_weight(
            &graph,
            &phrase_seeds,
            &passage_seeds,
            &config,
            |_u, entry| {
                if entry.edge_kind == HippoEdgeKind::Causal {
                    4.0
                } else {
                    1.0
                }
            },
        );
        let ratio =
            boosted.passage_scores["passage:causal"] / boosted.passage_scores["passage:plain"];
        assert!((ratio - 4.0).abs() < 1e-6);

        let masked = run_dual_seeded_ppr_with_edge_weight(
            &graph,
            &phrase_seeds,
            &passage_seeds,
            &config,
            |_u, entry| {
                if entry.edge_kind == HippoEdgeKind::Causal {
                    0.0
                } else {
                    1.0
                }
            },
        );
        assert!(!masked.passage_scores.contains_key("passage:causal"));
        assert!(*masked.passage_scores.get("passage:plain").unwrap_or(&0.0) > 0.0);
    }

    #[test]
    fn test_empty_graph_and_empty_or_invalid_seeds() {
        let empty_graph = HippoDualGraph::default();
        let seeds = BTreeMap::from([("phrase:a".to_string(), 1.0)]);
        let empty = BTreeMap::new();
        let config = HippoPprConfig::default();

        assert_eq!(
            run_dual_seeded_ppr(&empty_graph, &seeds, &empty, &config),
            HippoPprResult::default()
        );

        let graph = make_graph(
            &[("phrase:a", HippoNodeKind::Phrase)],
            &[],
        );
        assert_eq!(
            run_dual_seeded_ppr(&graph, &empty, &empty, &config),
            HippoPprResult::default()
        );

        let invalid_seeds = BTreeMap::from([
            ("phrase:a".to_string(), -2.0),
            ("phrase:missing".to_string(), 5.0),
        ]);
        let non_finite_seeds = BTreeMap::from([
            ("phrase:a".to_string(), f64::NAN),
        ]);
        assert_eq!(
            run_dual_seeded_ppr(&graph, &invalid_seeds, &non_finite_seeds, &config),
            HippoPprResult::default()
        );
    }

    #[test]
    fn test_ppr_propagates_through_community_supernode_to_sibling_passage() {
        let graph = make_graph(
            &[
                ("passage:a", HippoNodeKind::Passage),
                ("passage:b", HippoNodeKind::Passage),
                ("passage:isolated", HippoNodeKind::Passage),
                ("supernode:comm_1", HippoNodeKind::CommunitySupernode),
            ],
            &[
                ("passage:a", "supernode:comm_1", HippoEdgeKind::SupernodeMember, 1.0, "member", false),
                ("supernode:comm_1", "passage:a", HippoEdgeKind::SupernodeMember, 1.0, "member", false),
                ("supernode:comm_1", "passage:b", HippoEdgeKind::SupernodeMember, 1.0, "member", false),
                ("passage:b", "supernode:comm_1", HippoEdgeKind::SupernodeMember, 1.0, "member", false),
            ],
        );

        let phrase_seeds = BTreeMap::new();
        let passage_seeds = BTreeMap::from([("passage:a".to_string(), 1.0)]);
        let config = HippoPprConfig {
            alpha: 0.5,
            max_iterations: 60,
            tolerance: 1e-9,
            passage_node_weight: 0.25,
            superseded_edge_factor: 1.0,
        };

        let res = run_dual_seeded_ppr(&graph, &phrase_seeds, &passage_seeds, &config);

        // Analytical stationary solution for a <-> supernode <-> b with alpha = 0.5, seed on a:
        // r_supernode = 1/3, r_a = 7/12, r_b = 1/12 (L1 total = 1.0 across all 3 node kinds).
        let score_a = *res.passage_scores.get("passage:a").expect("passage:a scored");
        let score_b = *res.passage_scores.get("passage:b").expect("sibling passage:b reached");
        assert!((score_a - 7.0 / 12.0).abs() < 1e-6);
        assert!((score_b - 1.0 / 12.0).abs() < 1e-6);
        assert!(score_a > score_b && score_b > 0.0);
        assert!(!res.passage_scores.contains_key("passage:isolated"));
        assert!(!res.passage_scores.contains_key("supernode:comm_1"));
        assert!(!res.phrase_scores.contains_key("supernode:comm_1"));
        assert!(res.phrase_scores.is_empty());
        assert!((score_a + score_b - 2.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn test_ppr_propagates_across_latent_bridge_edge() {
        let graph = make_graph(
            &[
                ("phrase:seed", HippoNodeKind::Phrase),
                ("phrase:bridged", HippoNodeKind::Phrase),
                ("passage:direct", HippoNodeKind::Passage),
                ("passage:hop2", HippoNodeKind::Passage),
            ],
            &[
                ("phrase:seed", "passage:direct", HippoEdgeKind::Containment, 1.0, "", false),
                ("phrase:seed", "phrase:bridged", HippoEdgeKind::LatentBridge, 1.0, "latent_bridge", false),
                ("phrase:bridged", "passage:hop2", HippoEdgeKind::Containment, 1.0, "", false),
            ],
        );

        let phrase_seeds = BTreeMap::from([("phrase:seed".to_string(), 1.0)]);
        let passage_seeds = BTreeMap::new();
        let config = HippoPprConfig {
            alpha: 0.5,
            max_iterations: 60,
            tolerance: 1e-9,
            passage_node_weight: 0.0,
            superseded_edge_factor: 1.0,
        };

        let baseline = run_dual_seeded_ppr(&graph, &phrase_seeds, &passage_seeds, &config);
        let hop2_base = *baseline
            .passage_scores
            .get("passage:hop2")
            .expect("second-hop passage reached via LatentBridge");
        let direct_base = baseline.passage_scores["passage:direct"];
        assert!((hop2_base - 1.0 / 13.0).abs() < 1e-6);
        assert!((direct_base - 2.0 / 13.0).abs() < 1e-6);

        let boosted = run_dual_seeded_ppr_with_edge_weight(
            &graph,
            &phrase_seeds,
            &passage_seeds,
            &config,
            |_u, entry| {
                if entry.edge_kind == HippoEdgeKind::LatentBridge {
                    4.0
                } else {
                    1.0
                }
            },
        );
        let hop2_boosted = boosted.passage_scores["passage:hop2"];
        let direct_boosted = boosted.passage_scores["passage:direct"];
        assert!((hop2_boosted - 2.0 / 17.0).abs() < 1e-6);
        assert!((direct_boosted - 1.0 / 17.0).abs() < 1e-6);
        assert!(hop2_boosted > hop2_base);
        let boosted_ratio = hop2_boosted / direct_boosted;
        let base_ratio = hop2_base / direct_base;
        assert!((boosted_ratio / base_ratio - 4.0).abs() < 1e-6);

        let masked = run_dual_seeded_ppr_with_edge_weight(
            &graph,
            &phrase_seeds,
            &passage_seeds,
            &config,
            |_u, entry| {
                if entry.edge_kind == HippoEdgeKind::LatentBridge {
                    0.0
                } else {
                    1.0
                }
            },
        );
        assert!(!masked.passage_scores.contains_key("passage:hop2"));
        assert!(!masked.phrase_scores.contains_key("phrase:bridged"));
        assert!(*masked.passage_scores.get("passage:direct").unwrap_or(&0.0) > 0.0);

        for res in [&baseline, &boosted, &masked] {
            let total_mass: f64 =
                res.phrase_scores.values().sum::<f64>() + res.passage_scores.values().sum::<f64>();
            assert!((total_mass - 1.0).abs() < 1e-9);
        }
    }
}
