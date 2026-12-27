//! Phase 44 Multi-Resolution Overlay & Unified Conductance Query Orchestrator
//! (`Entity <-> Passage <-> CommunitySupernode` + CA3 `LatentBridge` completion).
//!
//! Attaches per-namespace [`super::completion_types::CommunitySupernode`] clusters
//! and zero-LLM structural [`super::completion_types::LatentBridgeEdge`] links to
//! an in-memory clone of [`HippoDualGraph`] (never mutating disk), runs Phase 43
//! Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus Pattern Separation PPR
//! over the augmented graph, appends bilingual multi-resolution traces, and
//! enforces fail-closed zero-write namespace scoping.

use anyhow::Result;
use std::collections::BTreeSet;
use std::time::Instant;

use crate::config::StorePaths;

use super::completion::predict_latent_bridges;
use super::completion_types::{
    MultiResolutionOverlay, PatternCompletionConfig, SupernodeConfig,
};
use super::conductance::query_hippo_with_conductance;
use super::conductance_types::{ConductanceQueryRequest, ConductanceQueryResponse};
use super::explain::format_multiresolution_trace;
use super::persistence::load_or_build_hippo_dual_graph_with_persist;
use super::scoping::filter_hippo_dual_graph_by_scopes;
use super::supernodes::build_community_supernodes;
use super::types::{
    HippoAdjEntry, HippoAdjacency, HippoDualGraph, HippoEdgeKind, HippoNodeKind,
};

/// Upper bound matching `adjacency.rs` to guard against non-finite sums.
const MAX_MERGED_EDGE_WEIGHT: f64 = 100.0;

#[inline]
fn round6(value: f64) -> f64 {
    (value * 1_000_000.0).round() / 1_000_000.0
}

#[allow(clippy::too_many_arguments)]
fn upsert_directed_edge(
    adj: &mut HippoAdjacency,
    src: &str,
    dst: &str,
    dst_kind: HippoNodeKind,
    edge_kind: HippoEdgeKind,
    weight: f64,
    relation: &str,
    is_superseded: bool,
    touched: &mut BTreeSet<String>,
) -> usize {
    let rounded = round6(weight);
    let entries = adj.neighbors.entry(src.to_string()).or_default();
    touched.insert(src.to_string());

    if let Some(existing) = entries
        .iter_mut()
        .find(|e| e.target_id == dst && e.edge_kind == edge_kind)
    {
        if rounded > existing.weight {
            existing.weight = rounded.min(MAX_MERGED_EDGE_WEIGHT);
            if !relation.is_empty() {
                existing.relation = relation.to_string();
            }
        }
        existing.is_superseded &= is_superseded;
        return 0;
    }

    entries.push(HippoAdjEntry {
        target_id: dst.to_string(),
        target_kind: dst_kind,
        edge_kind,
        weight: rounded.min(MAX_MERGED_EDGE_WEIGHT),
        relation: relation.to_string(),
        is_superseded,
    });
    1
}

#[allow(clippy::too_many_arguments)]
fn insert_bidirectional_edge(
    adj: &mut HippoAdjacency,
    node_a: &str,
    node_b: &str,
    edge_kind: HippoEdgeKind,
    weight: f64,
    relation: &str,
    is_superseded: bool,
    touched: &mut BTreeSet<String>,
) -> usize {
    if node_a.is_empty() || node_b.is_empty() || node_a == node_b {
        return 0;
    }
    if !weight.is_finite() || weight <= 0.0 {
        return 0;
    }
    let (Some(&kind_a), Some(&kind_b)) = (adj.node_kinds.get(node_a), adj.node_kinds.get(node_b))
    else {
        return 0;
    };

    let added_ab = upsert_directed_edge(
        adj,
        node_a,
        node_b,
        kind_b,
        edge_kind,
        weight,
        relation,
        is_superseded,
        touched,
    );
    let added_ba = upsert_directed_edge(
        adj,
        node_b,
        node_a,
        kind_a,
        edge_kind,
        weight,
        relation,
        is_superseded,
        touched,
    );
    added_ab + added_ba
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

/// Attaches Phase 44 multi-resolution community supernodes and CA3 latent bridge
/// edges to an in-memory clone of `graph`, returning the augmented dual-graph
/// alongside the [`MultiResolutionOverlay`] summary.
///
/// Guarantees:
/// - Never mutates `graph` in place and never performs disk I/O.
/// - Deterministically sorts every modified neighbor list by `(target_id, edge_kind)`
///   and recomputes 6-decimal-rounded `out_weight_sum` for every touched node.
pub fn attach_multiresolution_overlay(
    graph: &HippoDualGraph,
    supernode_cfg: &SupernodeConfig,
    completion_cfg: &PatternCompletionConfig,
) -> (HippoDualGraph, MultiResolutionOverlay) {
    let started = Instant::now();
    let clean_supernode_cfg = supernode_cfg.sanitized();
    let clean_completion_cfg = completion_cfg.sanitized();

    let mut augmented = graph.clone();
    let supernodes = build_community_supernodes(graph, &clean_supernode_cfg);
    let latent_bridges = predict_latent_bridges(graph, &clean_completion_cfg);

    let mut touched: BTreeSet<String> = BTreeSet::new();
    let mut supernode_edges_added = 0usize;
    let mut latent_bridge_edges_added = 0usize;

    for sn in &supernodes {
        if sn.id.is_empty() {
            continue;
        }
        augmented
            .adjacency
            .node_kinds
            .insert(sn.id.clone(), HippoNodeKind::CommunitySupernode);
        touched.insert(sn.id.clone());

        let cohesion = if sn.cohesion_score.is_finite() {
            sn.cohesion_score.clamp(0.0, 1.0)
        } else {
            0.3
        };
        let passage_weight = clean_supernode_cfg.edge_weight * cohesion.max(0.3);
        for passage_id in &sn.member_passage_ids {
            if !matches!(
                augmented.adjacency.node_kinds.get(passage_id),
                Some(HippoNodeKind::Passage)
            ) {
                continue;
            }
            supernode_edges_added += insert_bidirectional_edge(
                &mut augmented.adjacency,
                &sn.id,
                passage_id,
                HippoEdgeKind::SupernodeMember,
                passage_weight,
                "supernode_member",
                false,
                &mut touched,
            );
        }

        let phrase_weight = clean_supernode_cfg.edge_weight * 0.70;
        for phrase_id in &sn.top_phrase_ids {
            if !matches!(
                augmented.adjacency.node_kinds.get(phrase_id),
                Some(HippoNodeKind::Phrase)
            ) {
                continue;
            }
            supernode_edges_added += insert_bidirectional_edge(
                &mut augmented.adjacency,
                &sn.id,
                phrase_id,
                HippoEdgeKind::SupernodeMember,
                phrase_weight,
                "supernode_phrase",
                false,
                &mut touched,
            );
        }
    }

    for bridge in &latent_bridges {
        if !matches!(
            augmented.adjacency.node_kinds.get(&bridge.phrase_a),
            Some(HippoNodeKind::Phrase)
        ) || !matches!(
            augmented.adjacency.node_kinds.get(&bridge.phrase_b),
            Some(HippoNodeKind::Phrase)
        ) {
            continue;
        }

        let raw_score = if bridge.score.is_finite() {
            bridge.score
        } else {
            0.0
        };
        let weight = (raw_score * clean_completion_cfg.edge_weight_scale).clamp(0.1, 3.0);
        latent_bridge_edges_added += insert_bidirectional_edge(
            &mut augmented.adjacency,
            &bridge.phrase_a,
            &bridge.phrase_b,
            HippoEdgeKind::LatentBridge,
            weight,
            &bridge.reason,
            false,
            &mut touched,
        );
    }

    for node_id in &touched {
        let sum = match augmented.adjacency.neighbors.get_mut(node_id) {
            Some(entries) => {
                entries.sort_by(|a, b| {
                    a.target_id
                        .cmp(&b.target_id)
                        .then_with(|| a.edge_kind.cmp(&b.edge_kind))
                });
                let total: f64 = entries
                    .iter()
                    .map(|e| {
                        if e.weight.is_finite() && e.weight > 0.0 {
                            e.weight
                        } else {
                            0.0
                        }
                    })
                    .sum();
                if total.is_finite() {
                    round6(total)
                } else {
                    MAX_MERGED_EDGE_WEIGHT
                }
            }
            None => 0.0,
        };
        augmented
            .adjacency
            .out_weight_sum
            .insert(node_id.clone(), sum);
    }

    let overlay = MultiResolutionOverlay {
        supernodes,
        latent_bridges,
        supernode_edges_added,
        latent_bridge_edges_added,
        elapsed_ms: started.elapsed().as_millis() as u64,
    };

    (augmented, overlay)
}

/// Runs unified Phase 44 multi-resolution retrieval over an in-memory
/// [`HippoDualGraph`]: attaches supernodes + CA3 latent bridges via
/// [`attach_multiresolution_overlay`], executes Phase 43 conductance PPR via
/// [`query_hippo_with_conductance`], and appends bilingual multi-resolution
/// traces onto `cresp.response.trace_en` / `trace_th`.
pub fn query_hippo_multiresolution(
    graph: &HippoDualGraph,
    req: &ConductanceQueryRequest,
    supernode_cfg: &SupernodeConfig,
    completion_cfg: &PatternCompletionConfig,
) -> Result<(ConductanceQueryResponse, MultiResolutionOverlay)> {
    let clean_req = req.sanitized()?;
    let (augmented, overlay) =
        attach_multiresolution_overlay(graph, supernode_cfg, completion_cfg);
    let mut cresp = query_hippo_with_conductance(&augmented, &clean_req)?;
    let (mr_en, mr_th) = format_multiresolution_trace(&overlay);
    append_trace(&mut cresp.response.trace_en, &mr_en);
    append_trace(&mut cresp.response.trace_th, &mr_th);
    Ok((cresp, overlay))
}

/// Fail-closed scoped entry point for Phase 44 multi-resolution dual-graph
/// retrieval with **zero disk writes**.
///
/// Validates `req.sanitized()?`, narrows requested and allowed scopes
/// fail-closed via [`crate::brain::tokens::narrow_scopes`], loads or builds
/// the dual-graph read-only (`persist = false`), filters strictly to the
/// authorized namespaces, and delegates to [`query_hippo_multiresolution`].
pub fn query_hippo_multiresolution_scoped(
    paths: &StorePaths,
    req: &ConductanceQueryRequest,
    supernode_cfg: &SupernodeConfig,
    completion_cfg: &PatternCompletionConfig,
    allowed_scopes: Option<&[String]>,
) -> Result<(ConductanceQueryResponse, MultiResolutionOverlay)> {
    let clean_req = req.sanitized()?;
    let effective_scopes = crate::brain::tokens::narrow_scopes(
        clean_req.base.namespace.as_deref(),
        allowed_scopes,
    )?;

    // Read-only queries never persist on cache miss (guaranteeing zero disk writes).
    let graph = load_or_build_hippo_dual_graph_with_persist(paths, false)?;
    let scoped_graph = filter_hippo_dual_graph_by_scopes(&graph, effective_scopes.as_deref())?;

    query_hippo_multiresolution(&scoped_graph, &clean_req, supernode_cfg, completion_cfg)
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
    use crate::graphrag::hippo::conductance_types::HippoQueryIntent;
    use crate::graphrag::hippo::persistence::hippo_dual_graph_path;
    use crate::graphrag::hippo::query_types::HippoQueryRequest;
    use crate::graphrag::hippo::scoping::verify_overlay_scope_isolation;
    use crate::graphrag::hippo::types::{
        HippoContainmentEdge, HippoDualGraphStats, HippoPassageNode, HippoPhraseNode,
        HippoSynonymEdge, HippoTriple, HIPPO_DUAL_GRAPH_VERSION,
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
            idf_weight: 2.0,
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
            confidence: 0.9,
            relation_family: "factual".to_string(),
            temporal_status: "active".to_string(),
            valid_from: None,
            valid_until: None,
        }
    }

    fn build_multires_fixture_graph() -> HippoDualGraph {
        let ns = "work";
        let mut phrases = vec![
            make_phrase("phrase:wal", "WAL", ns, &["passage:p1", "passage:p2"]),
            make_phrase("phrase:sqlite", "SQLite", ns, &["passage:p1", "passage:p2"]),
            make_phrase("phrase:alpha_engine", "AlphaEngine", ns, &["passage:p1"]),
            make_phrase("phrase:beta_cache", "BetaCache", ns, &["passage:p3"]),
            make_phrase(
                "phrase:witness_sync",
                "WitnessSync",
                ns,
                &["passage:p1", "passage:p3"],
            ),
            make_phrase(
                "phrase:witness_checkpoint",
                "WitnessCheckpoint",
                ns,
                &["passage:p1", "passage:p3"],
            ),
        ];

        let passages = vec![
            make_passage(
                "passage:p1",
                "doc-1",
                "SQLite WAL Engine",
                ns,
                "AlphaEngine uses SQLite WAL with WitnessSync and WitnessCheckpoint.",
                &[
                    "alphaengine",
                    "sqlite",
                    "wal",
                    "witnesssync",
                    "witnesscheckpoint",
                ],
                &[
                    "phrase:wal",
                    "phrase:sqlite",
                    "phrase:alpha_engine",
                    "phrase:witness_sync",
                    "phrase:witness_checkpoint",
                ],
            ),
            make_passage(
                "passage:p2",
                "doc-2",
                "SQLite WAL Compaction",
                ns,
                "SQLite WAL compaction tunes durable journal frames.",
                &["sqlite", "wal", "compaction", "journal", "frames"],
                &["phrase:wal", "phrase:sqlite"],
            ),
            make_passage(
                "passage:p3",
                "doc-3",
                "BetaCache Durability",
                ns,
                "BetaCache coordinates WitnessSync and WitnessCheckpoint snapshots.",
                &["betacache", "witnesssync", "witnesscheckpoint", "snapshots"],
                &[
                    "phrase:beta_cache",
                    "phrase:witness_sync",
                    "phrase:witness_checkpoint",
                ],
            ),
        ];

        let triples = vec![
            make_triple(
                "triple:1",
                "phrase:alpha_engine",
                "AlphaEngine",
                "USES",
                "phrase:witness_sync",
                "WitnessSync",
                "passage:p1",
                ns,
            ),
            make_triple(
                "triple:2",
                "phrase:alpha_engine",
                "AlphaEngine",
                "USES",
                "phrase:witness_checkpoint",
                "WitnessCheckpoint",
                "passage:p1",
                ns,
            ),
            make_triple(
                "triple:3",
                "phrase:beta_cache",
                "BetaCache",
                "USES",
                "phrase:witness_sync",
                "WitnessSync",
                "passage:p3",
                ns,
            ),
            make_triple(
                "triple:4",
                "phrase:beta_cache",
                "BetaCache",
                "USES",
                "phrase:witness_checkpoint",
                "WitnessCheckpoint",
                "passage:p3",
                ns,
            ),
        ];

        let synonym_edges = vec![
            HippoSynonymEdge {
                phrase_a: "phrase:alpha_engine".to_string(),
                phrase_b: "phrase:witness_sync".to_string(),
                similarity: 0.72,
                reason: "token_overlap".to_string(),
            },
            HippoSynonymEdge {
                phrase_a: "phrase:beta_cache".to_string(),
                phrase_b: "phrase:witness_sync".to_string(),
                similarity: 0.72,
                reason: "token_overlap".to_string(),
            },
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:wal".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:sqlite".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:alpha_engine".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.6,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:witness_sync".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:witness_checkpoint".to_string(),
                passage_id: "passage:p1".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:wal".to_string(),
                passage_id: "passage:p2".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:sqlite".to_string(),
                passage_id: "passage:p2".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:beta_cache".to_string(),
                passage_id: "passage:p3".to_string(),
                weight: 1.6,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:witness_sync".to_string(),
                passage_id: "passage:p3".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:witness_checkpoint".to_string(),
                passage_id: "passage:p3".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
        ];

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
    fn attach_multiresolution_overlay_injects_sorted_edges_and_recomputes_weights() {
        let base = build_multires_fixture_graph();
        let sn_cfg = SupernodeConfig::default();
        let pc_cfg = PatternCompletionConfig {
            min_score: 0.05,
            ..PatternCompletionConfig::default()
        };

        let (augmented, overlay) = attach_multiresolution_overlay(&base, &sn_cfg, &pc_cfg);

        // Base graph remains untouched.
        assert!(!base
            .adjacency
            .node_kinds
            .values()
            .any(|&k| k == HippoNodeKind::CommunitySupernode));

        assert!(!overlay.supernodes.is_empty());
        assert!(overlay.supernode_edges_added > 0);
        assert!(!overlay.latent_bridges.is_empty());
        assert!(overlay.latent_bridge_edges_added > 0);

        // Verify supernode node_kinds and bidirectional weighted SupernodeMember edges.
        let clean_sn = sn_cfg.sanitized();
        for sn in &overlay.supernodes {
            assert_eq!(
                augmented.adjacency.node_kinds.get(&sn.id),
                Some(&HippoNodeKind::CommunitySupernode)
            );
            let sn_neighbors = augmented.adjacency.neighbors.get(&sn.id).unwrap();
            let expected_passage_w = round6(clean_sn.edge_weight * sn.cohesion_score.max(0.3));
            for pid in &sn.member_passage_ids {
                let fwd = sn_neighbors
                    .iter()
                    .find(|e| e.target_id == *pid && e.edge_kind == HippoEdgeKind::SupernodeMember)
                    .expect("supernode -> passage edge");
                assert!((fwd.weight - expected_passage_w).abs() < 1e-6);

                let rev = augmented.adjacency.neighbors[pid]
                    .iter()
                    .find(|e| e.target_id == sn.id && e.edge_kind == HippoEdgeKind::SupernodeMember)
                    .expect("passage -> supernode edge");
                assert!((rev.weight - expected_passage_w).abs() < 1e-6);
            }

            let expected_phrase_w = round6(clean_sn.edge_weight * 0.70);
            for ph_id in &sn.top_phrase_ids {
                let fwd = sn_neighbors
                    .iter()
                    .find(|e| {
                        e.target_id == *ph_id && e.edge_kind == HippoEdgeKind::SupernodeMember
                    })
                    .expect("supernode -> phrase edge");
                assert!((fwd.weight - expected_phrase_w).abs() < 1e-6);
            }
        }

        // Verify bidirectional LatentBridge edges and clamped weights.
        let clean_pc = pc_cfg.sanitized();
        for bridge in &overlay.latent_bridges {
            let expected_w =
                round6((bridge.score * clean_pc.edge_weight_scale).clamp(0.1, 3.0));
            let fwd = augmented.adjacency.neighbors[&bridge.phrase_a]
                .iter()
                .find(|e| {
                    e.target_id == bridge.phrase_b && e.edge_kind == HippoEdgeKind::LatentBridge
                })
                .expect("phrase_a -> phrase_b latent bridge");
            assert!((fwd.weight - expected_w).abs() < 1e-6);
            assert_eq!(fwd.relation, bridge.reason);
            assert!(!fwd.is_superseded);

            let rev = augmented.adjacency.neighbors[&bridge.phrase_b]
                .iter()
                .find(|e| {
                    e.target_id == bridge.phrase_a && e.edge_kind == HippoEdgeKind::LatentBridge
                })
                .expect("phrase_b -> phrase_a latent bridge");
            assert!((rev.weight - expected_w).abs() < 1e-6);
        }

        // Every node's neighbor list is deterministically sorted and out_weight_sum matches.
        for (node_id, entries) in &augmented.adjacency.neighbors {
            for pair in entries.windows(2) {
                let ord = pair[0]
                    .target_id
                    .cmp(&pair[1].target_id)
                    .then_with(|| pair[0].edge_kind.cmp(&pair[1].edge_kind));
                assert!(ord.is_lt(), "unsorted neighbors on {node_id}");
            }
            let expected_sum = round6(entries.iter().map(|e| e.weight).sum::<f64>());
            let actual_sum = augmented.adjacency.out_weight_sum[node_id];
            assert!((actual_sum - expected_sum).abs() < 1e-6);
        }

        // Disabling both configs yields an empty overlay and identical adjacency.
        let disabled_sn = SupernodeConfig {
            enabled: false,
            ..SupernodeConfig::default()
        };
        let disabled_pc = PatternCompletionConfig {
            enabled: false,
            ..PatternCompletionConfig::default()
        };
        let (unchanged, empty_overlay) =
            attach_multiresolution_overlay(&base, &disabled_sn, &disabled_pc);
        assert!(empty_overlay.supernodes.is_empty());
        assert!(empty_overlay.latent_bridges.is_empty());
        assert_eq!(empty_overlay.supernode_edges_added, 0);
        assert_eq!(empty_overlay.latent_bridge_edges_added, 0);
        assert_eq!(unchanged.adjacency, base.adjacency);
    }

    #[test]
    fn query_hippo_multiresolution_traverses_overlay_and_appends_bilingual_trace() {
        let graph = build_multires_fixture_graph();
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "AlphaEngine SQLite WAL overview".to_string(),
                top_k: 5,
                ..HippoQueryRequest::default()
            },
            intent_override: Some(HippoQueryIntent::Thematic),
            ..ConductanceQueryRequest::default()
        };
        let sn_cfg = SupernodeConfig::default();
        let pc_cfg = PatternCompletionConfig {
            min_score: 0.05,
            ..PatternCompletionConfig::default()
        };

        let (cresp, overlay) =
            query_hippo_multiresolution(&graph, &req, &sn_cfg, &pc_cfg).expect("multires query");

        assert!(!overlay.supernodes.is_empty());
        assert!(!overlay.latent_bridges.is_empty());
        assert!(!cresp.response.hits.is_empty());
        assert!(cresp
            .response
            .hits
            .iter()
            .any(|h| h.passage_id == "passage:p1"));
        assert!(cresp
            .response
            .hits
            .iter()
            .any(|h| h.passage_id == "passage:p2"));
        assert!(cresp
            .response
            .hits
            .iter()
            .any(|h| h.passage_id == "passage:p3"));

        // Bilingual traces contain both Phase 43 conductance and Phase 44 multi-resolution sections.
        assert!(cresp.response.trace_en.contains("Intent: thematic"));
        assert!(cresp.response.trace_en.contains("Community supernodes:"));
        assert!(cresp.response.trace_en.contains("CA3 latent bridges:"));
        assert!(cresp.response.trace_th.contains("เจตนาคำค้น: thematic"));
        assert!(cresp.response.trace_th.contains("โหนดชุมชนระดับสูง:"));
        assert!(cresp.response.trace_th.contains("สะพานแฝง CA3:"));

        // Invalid query fails validation before running.
        let bad_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "bad\0query".to_string(),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        assert!(query_hippo_multiresolution(&graph, &bad_req, &sn_cfg, &pc_cfg).is_err());
    }

    #[test]
    fn query_hippo_multiresolution_scoped_enforces_fail_closed_zero_write() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        std::fs::create_dir_all(&paths.brain).unwrap();

        let docs = [
            sample_doc(
                "doc-w1",
                "Work SQLite Engine",
                "work",
                "WorkEngine uses SQLite WAL and CheckpointSync for durability.",
            ),
            sample_doc(
                "doc-w2",
                "Work SQLite Tuning",
                "work",
                "SQLite WAL tuning pairs CheckpointSync with JournalFlush.",
            ),
            sample_doc(
                "doc-s1",
                "Secret Vault Alpha",
                "secret",
                "ClassifiedToken999 guards SQLite WAL backups in namespace secret.",
            ),
            sample_doc(
                "doc-s2",
                "Secret Vault Beta",
                "secret",
                "ClassifiedToken999 rotates SecretVault keys in namespace secret.",
            ),
        ];
        let chunks = [
            sample_chunk(
                "chunk-w1",
                "doc-w1",
                "Work SQLite Engine",
                "work",
                "WorkEngine uses SQLite WAL and CheckpointSync for durability.",
            ),
            sample_chunk(
                "chunk-w2",
                "doc-w2",
                "Work SQLite Tuning",
                "work",
                "SQLite WAL tuning pairs CheckpointSync with JournalFlush.",
            ),
            sample_chunk(
                "chunk-s1",
                "doc-s1",
                "Secret Vault Alpha",
                "secret",
                "ClassifiedToken999 guards SQLite WAL backups in namespace secret.",
            ),
            sample_chunk(
                "chunk-s2",
                "doc-s2",
                "Secret Vault Beta",
                "secret",
                "ClassifiedToken999 rotates SecretVault keys in namespace secret.",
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
        let sn_cfg = SupernodeConfig::default();
        let pc_cfg = PatternCompletionConfig::default();
        let req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "SQLite WAL CheckpointSync".to_string(),
                top_k: 5,
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };

        // Scoped query succeeds with strict tenant isolation and zero disk writes.
        let (cresp, overlay) = query_hippo_multiresolution_scoped(
            &paths,
            &req,
            &sn_cfg,
            &pc_cfg,
            Some(&work_scope),
        )
        .expect("scoped multires query");

        assert!(!cresp.response.hits.is_empty());
        assert!(cresp.response.hits.iter().all(|h| h.namespace == "work"));
        assert!(verify_overlay_scope_isolation(&overlay, &work_scope));
        assert!(!cresp.response.trace_en.contains("ClassifiedToken999"));
        assert!(!cresp.response.trace_th.contains("ClassifiedToken999"));
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Cross-namespace request must fail closed with zero disk writes.
        let cross_req = ConductanceQueryRequest {
            base: HippoQueryRequest {
                query: "ClassifiedToken999".to_string(),
                namespace: Some("secret".to_string()),
                ..HippoQueryRequest::default()
            },
            ..ConductanceQueryRequest::default()
        };
        assert!(query_hippo_multiresolution_scoped(
            &paths,
            &cross_req,
            &sn_cfg,
            &pc_cfg,
            Some(&work_scope),
        )
        .is_err());
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());

        // Empty allowed scopes must fail closed.
        let empty_scopes: [String; 0] = [];
        assert!(query_hippo_multiresolution_scoped(
            &paths,
            &req,
            &sn_cfg,
            &pc_cfg,
            Some(&empty_scopes),
        )
        .is_err());
        assert!(!paths.graph.exists());
        assert!(!hippo_dual_graph_path(&paths).exists());
    }
}
