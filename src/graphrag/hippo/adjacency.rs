//! Deterministic bipartite adjacency index builder for PanyaForge's
//! Neuro-Hippocampal Dual-Graph (`Phrase <-> Phrase`, `Phrase <-> Passage`).

use std::collections::{BTreeMap, HashMap, HashSet};

use super::types::{
    HippoAdjEntry, HippoAdjacency, HippoContainmentEdge, HippoEdgeKind, HippoNodeKind,
    HippoPassageNode, HippoPhraseNode, HippoSynonymEdge, HippoTriple,
};

/// Upper bound for merged edge weights to prevent runaway accumulation or `Inf`.
const MAX_MERGED_EDGE_WEIGHT: f64 = 100.0;

/// Multiplier applied to clamped triple confidence for factual/causal edges.
const TRIPLE_WEIGHT_MULTIPLIER: f64 = 1.25;

/// Multiplier applied to clamped synonym similarity for synonymy edges.
const SYNONYM_WEIGHT_MULTIPLIER: f64 = 0.85;

/// Multiplier applied to clamped triple confidence for fallback anchor links.
const TRIPLE_ANCHOR_WEIGHT_MULTIPLIER: f64 = 0.5;

struct MergedAdjEntry {
    entry: HippoAdjEntry,
    /// Single-edge weight of the contributing edge that currently owns `entry.relation`.
    best_rel_weight: f64,
    /// Supersession state of the contributing edge that currently owns `entry.relation`.
    best_rel_superseded: bool,
}

type EdgeTable = BTreeMap<String, BTreeMap<(String, HippoEdgeKind), MergedAdjEntry>>;

/// Builds the deterministic bidirectional weighted adjacency index for the dual-graph
/// and updates every `phrase.degree` in place.
pub fn build_hippo_adjacency(
    phrases: &mut [HippoPhraseNode],
    passages: &[HippoPassageNode],
    triples: &[HippoTriple],
    synonym_edges: &[HippoSynonymEdge],
    containment_edges: &[HippoContainmentEdge],
) -> HippoAdjacency {
    let mut node_kinds: BTreeMap<String, HippoNodeKind> = BTreeMap::new();
    for phrase in phrases.iter() {
        if !phrase.id.is_empty() {
            node_kinds.insert(phrase.id.clone(), HippoNodeKind::Phrase);
        }
    }

    let mut passage_superseded: HashMap<&str, bool> = HashMap::with_capacity(passages.len());
    for passage in passages {
        if !passage.id.is_empty() {
            node_kinds.insert(passage.id.clone(), HippoNodeKind::Passage);
            passage_superseded.insert(passage.id.as_str(), passage.is_superseded);
        }
    }

    let mut edge_table: EdgeTable = BTreeMap::new();
    let mut containment_pairs: HashSet<(&str, &str)> = HashSet::with_capacity(containment_edges.len());

    // 1. Containment edges (`phrase_id <-> passage_id`) inserted first so triple anchoring
    //    can detect whether a phrase-passage pair is already linked by containment.
    for edge in containment_edges {
        let weight = sanitize_clamped(edge.weight, 0.1, 20.0);
        let relation = if edge.in_title { "in_title" } else { "mentions" };
        let is_superseded = passage_superseded
            .get(edge.passage_id.as_str())
            .copied()
            .unwrap_or(false);

        if insert_bidirectional(
            &mut edge_table,
            &node_kinds,
            &edge.phrase_id,
            &edge.passage_id,
            HippoEdgeKind::Containment,
            weight,
            relation,
            is_superseded,
        ) {
            containment_pairs.insert((edge.phrase_id.as_str(), edge.passage_id.as_str()));
        }
    }

    // 2. Triple factual/causal edges (`subject_id <-> object_id`) + weak passage anchor links.
    for triple in triples {
        let edge_kind =
            if triple.relation_family == "causal" || triple.relation_family == "runtime_stack" {
                HippoEdgeKind::Causal
            } else {
                HippoEdgeKind::Factual
            };
        let base_conf = sanitize_clamped(triple.confidence, 0.1, 1.0);
        let weight = base_conf * TRIPLE_WEIGHT_MULTIPLIER;
        let is_superseded = triple.temporal_status == "superseded";

        insert_bidirectional(
            &mut edge_table,
            &node_kinds,
            &triple.subject_id,
            &triple.object_id,
            edge_kind,
            weight,
            &triple.predicate,
            is_superseded,
        );

        let anchor_weight = (base_conf * TRIPLE_ANCHOR_WEIGHT_MULTIPLIER).clamp(0.1, 0.5);
        let passage_is_sup = passage_superseded
            .get(triple.passage_id.as_str())
            .copied()
            .unwrap_or(false);
        let anchor_superseded = is_superseded || passage_is_sup;

        if !containment_pairs.contains(&(triple.subject_id.as_str(), triple.passage_id.as_str())) {
            insert_bidirectional(
                &mut edge_table,
                &node_kinds,
                &triple.subject_id,
                &triple.passage_id,
                HippoEdgeKind::Containment,
                anchor_weight,
                "triple_anchor",
                anchor_superseded,
            );
        }

        if triple.object_id != triple.subject_id
            && !containment_pairs.contains(&(triple.object_id.as_str(), triple.passage_id.as_str()))
        {
            insert_bidirectional(
                &mut edge_table,
                &node_kinds,
                &triple.object_id,
                &triple.passage_id,
                HippoEdgeKind::Containment,
                anchor_weight,
                "triple_anchor",
                anchor_superseded,
            );
        }
    }

    // 3. Synonymy edges (`phrase_a <-> phrase_b`).
    for edge in synonym_edges {
        let weight = sanitize_clamped(edge.similarity, 0.1, 1.0) * SYNONYM_WEIGHT_MULTIPLIER;
        insert_bidirectional(
            &mut edge_table,
            &node_kinds,
            &edge.phrase_a,
            &edge.phrase_b,
            HippoEdgeKind::Synonymy,
            weight,
            &edge.reason,
            false,
        );
    }

    let round6 = |v: f64| -> f64 { (v * 1_000_000.0).round() / 1_000_000.0 };

    // Finalize deterministic sorted neighbor lists (`(target_id, edge_kind)` order from BTreeMap).
    let mut neighbors: BTreeMap<String, Vec<HippoAdjEntry>> = BTreeMap::new();
    for (src, entries_map) in edge_table {
        if !entries_map.is_empty() {
            let entries: Vec<HippoAdjEntry> = entries_map
                .into_values()
                .map(|mut merged| {
                    merged.entry.weight = round6(merged.entry.weight);
                    merged.entry
                })
                .collect();
            neighbors.insert(src, entries);
        }
    }

    // Compute `out_weight_sum` for every registered node.
    let mut out_weight_sum: BTreeMap<String, f64> = BTreeMap::new();
    for node_id in node_kinds.keys() {
        let sum = neighbors.get(node_id).map_or(0.0, |entries| {
            let total: f64 = entries
                .iter()
                .map(|e| if e.weight.is_finite() && e.weight > 0.0 { e.weight } else { 0.0 })
                .sum();
            if total.is_finite() { round6(total) } else { MAX_MERGED_EDGE_WEIGHT }
        });
        out_weight_sum.insert(node_id.clone(), sum);
    }

    // Update each phrase node's incident degree.
    for phrase in phrases.iter_mut() {
        phrase.degree = neighbors.get(&phrase.id).map_or(0, Vec::len);
    }

    HippoAdjacency {
        neighbors,
        out_weight_sum,
        node_kinds,
    }
}

/// Returns the outgoing adjacency degree (number of merged incident edges) for `node_id`.
pub fn degree_of(adj: &HippoAdjacency, node_id: &str) -> usize {
    adj.neighbors.get(node_id).map_or(0, Vec::len)
}

/// Returns the total number of directed adjacency entries across the graph.
pub fn directed_edge_count(adj: &HippoAdjacency) -> usize {
    adj.neighbors.values().map(Vec::len).sum()
}

fn sanitize_clamped(value: f64, min: f64, max: f64) -> f64 {
    if value.is_nan() {
        min
    } else if value.is_infinite() {
        if value.is_sign_positive() { max } else { min }
    } else {
        value.clamp(min, max)
    }
}

#[allow(clippy::too_many_arguments)]
fn insert_bidirectional(
    edge_table: &mut EdgeTable,
    node_kinds: &BTreeMap<String, HippoNodeKind>,
    node_a: &str,
    node_b: &str,
    edge_kind: HippoEdgeKind,
    weight: f64,
    relation: &str,
    is_superseded: bool,
) -> bool {
    if node_a.is_empty() || node_b.is_empty() || node_a == node_b {
        return false;
    }
    let (Some(&kind_a), Some(&kind_b)) = (node_kinds.get(node_a), node_kinds.get(node_b)) else {
        return false;
    };
    let safe_weight = if weight.is_finite() && weight > 0.0 {
        weight.min(MAX_MERGED_EDGE_WEIGHT)
    } else {
        0.1
    };

    upsert_directed(
        edge_table,
        node_a,
        node_b,
        kind_b,
        edge_kind,
        safe_weight,
        relation,
        is_superseded,
    );
    upsert_directed(
        edge_table,
        node_b,
        node_a,
        kind_a,
        edge_kind,
        safe_weight,
        relation,
        is_superseded,
    );
    true
}

#[allow(clippy::too_many_arguments)]
fn upsert_directed(
    edge_table: &mut EdgeTable,
    src: &str,
    dst: &str,
    dst_kind: HippoNodeKind,
    edge_kind: HippoEdgeKind,
    weight: f64,
    relation: &str,
    is_superseded: bool,
) {
    let key = (dst.to_string(), edge_kind);
    let slot = edge_table.entry(src.to_string()).or_default();

    if let Some(existing) = slot.get_mut(&key) {
        let prefer_incoming_rel = !relation.is_empty()
            && (existing.entry.relation.is_empty()
                || (existing.best_rel_superseded && !is_superseded)
                || (existing.best_rel_superseded == is_superseded
                    && match weight.total_cmp(&existing.best_rel_weight) {
                        std::cmp::Ordering::Greater => true,
                        std::cmp::Ordering::Equal => relation < existing.entry.relation.as_str(),
                        std::cmp::Ordering::Less => false,
                    }));

        let combined = existing.entry.weight + weight;
        existing.entry.weight = if combined.is_finite() {
            combined.min(MAX_MERGED_EDGE_WEIGHT)
        } else {
            MAX_MERGED_EDGE_WEIGHT
        };

        if prefer_incoming_rel {
            existing.entry.relation = relation.to_string();
            existing.best_rel_weight = weight;
            existing.best_rel_superseded = is_superseded;
        }
        // Only remain superseded when every contributing edge is superseded.
        existing.entry.is_superseded &= is_superseded;
    } else {
        slot.insert(
            key,
            MergedAdjEntry {
                entry: HippoAdjEntry {
                    target_id: dst.to_string(),
                    target_kind: dst_kind,
                    edge_kind,
                    weight,
                    relation: relation.to_string(),
                    is_superseded,
                },
                best_rel_weight: if relation.is_empty() { 0.0 } else { weight },
                best_rel_superseded: is_superseded,
            },
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_phrase(id: &str) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: id.to_string(),
            canonical: id.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 1,
            idf_weight: 1.0,
            namespaces: vec!["default".to_string()],
            passage_ids: Vec::new(),
            degree: 99,
        }
    }

    fn mk_passage(id: &str, is_superseded: bool) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: format!("chunk_{id}"),
            doc_id: format!("doc_{id}"),
            doc_title: "Test Doc".to_string(),
            source_path: None,
            namespace: "default".to_string(),
            preview: "preview".to_string(),
            tokens: Vec::new(),
            token_count: 10,
            timestamp: None,
            phrase_ids: Vec::new(),
            is_superseded,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn mk_triple(
        id: &str,
        subject_id: &str,
        predicate: &str,
        object_id: &str,
        passage_id: &str,
        confidence: f64,
        relation_family: &str,
        temporal_status: &str,
    ) -> HippoTriple {
        HippoTriple {
            id: id.to_string(),
            subject_id: subject_id.to_string(),
            subject: subject_id.to_string(),
            predicate: predicate.to_string(),
            object_id: object_id.to_string(),
            object: object_id.to_string(),
            passage_id: passage_id.to_string(),
            chunk_id: "c1".to_string(),
            doc_id: "d1".to_string(),
            namespace: "default".to_string(),
            confidence,
            relation_family: relation_family.to_string(),
            temporal_status: temporal_status.to_string(),
            valid_from: None,
            valid_until: None,
        }
    }

    #[test]
    fn bidirectional_symmetry_and_anchor_links() {
        let mut phrases = vec![mk_phrase("phrase:a"), mk_phrase("phrase:b"), mk_phrase("phrase:c")];
        let passages = vec![mk_passage("passage:1", false), mk_passage("passage:2", true)];

        let triples = vec![
            mk_triple(
                "triple:1",
                "phrase:a",
                "MIGRATED_TO",
                "phrase:b",
                "passage:1",
                0.8,
                "causal",
                "active",
            ),
            mk_triple(
                "triple:2",
                "phrase:a",
                "USES",
                "phrase:b",
                "passage:1",
                0.6,
                "factual",
                "superseded",
            ),
        ];
        let synonyms = vec![HippoSynonymEdge {
            phrase_a: "phrase:b".to_string(),
            phrase_b: "phrase:c".to_string(),
            similarity: 0.9,
            reason: "acronym".to_string(),
        }];
        // Only `phrase:a` has explicit containment with `passage:1`; `phrase:b` must get a weak anchor.
        let containment = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:a".to_string(),
                passage_id: "passage:1".to_string(),
                weight: 4.0,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:c".to_string(),
                passage_id: "passage:2".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
        ];

        let adj = build_hippo_adjacency(&mut phrases, &passages, &triples, &synonyms, &containment);

        // Verify strict bidirectional symmetry for every directed edge.
        for (src, entries) in &adj.neighbors {
            for entry in entries {
                let rev = adj
                    .neighbors
                    .get(&entry.target_id)
                    .and_then(|list| {
                        list.iter()
                            .find(|e| e.target_id == *src && e.edge_kind == entry.edge_kind)
                    })
                    .expect("reverse edge must exist");
                assert!((rev.weight - entry.weight).abs() < 1e-12);
                assert_eq!(rev.relation, entry.relation);
                assert_eq!(rev.is_superseded, entry.is_superseded);
                assert_eq!(rev.target_kind, adj.node_kinds[src]);
            }
        }

        // `phrase:a -> passage:1` kept explicit containment (weight 4.0, relation "in_title").
        let a_to_p1 = adj.neighbors["phrase:a"]
            .iter()
            .find(|e| e.target_id == "passage:1" && e.edge_kind == HippoEdgeKind::Containment)
            .unwrap();
        assert!((a_to_p1.weight - 4.0).abs() < 1e-12);
        assert_eq!(a_to_p1.relation, "in_title");
        assert!(!a_to_p1.is_superseded);

        // `phrase:b -> passage:1` received a weak triple anchor (merged from 2 triples: 0.4 + 0.3).
        let b_to_p1 = adj.neighbors["phrase:b"]
            .iter()
            .find(|e| e.target_id == "passage:1" && e.edge_kind == HippoEdgeKind::Containment)
            .unwrap();
        assert!((b_to_p1.weight - 0.7).abs() < 1e-12);
        assert_eq!(b_to_p1.relation, "triple_anchor");
        assert!(!b_to_p1.is_superseded);

        // `phrase:c -> passage:2` inherits `passage.is_superseded == true`.
        let c_to_p2 = adj.neighbors["phrase:c"]
            .iter()
            .find(|e| e.target_id == "passage:2" && e.edge_kind == HippoEdgeKind::Containment)
            .unwrap();
        assert_eq!(c_to_p2.relation, "mentions");
        assert!(c_to_p2.is_superseded);

        // Degrees match neighbor list lengths, and directed edge count is even.
        assert_eq!(phrases[0].degree, degree_of(&adj, "phrase:a"));
        assert_eq!(phrases[1].degree, degree_of(&adj, "phrase:b"));
        assert_eq!(phrases[2].degree, degree_of(&adj, "phrase:c"));
        assert_eq!(phrases[0].degree, 3); // passage:1 (Containment), phrase:b (Factual), phrase:b (Causal)
        assert_eq!(directed_edge_count(&adj) % 2, 0);
        assert_eq!(directed_edge_count(&adj), 12);
    }

    #[test]
    fn deterministic_ordering_and_duplicate_merge() {
        let mut phrases = vec![
            mk_phrase("phrase:z"),
            mk_phrase("phrase:a"),
            mk_phrase("phrase:m"),
            mk_phrase("phrase:isolated"),
        ];
        let passages = vec![mk_passage("passage:1", false)];

        let triples = vec![
            mk_triple("t1", "phrase:z", "DEPENDS_ON", "phrase:a", "passage:1", 0.4, "runtime_stack", "active"),
            mk_triple("t2", "phrase:z", "USES", "phrase:a", "passage:1", 0.8, "factual", "active"),
            mk_triple("t3", "phrase:z", "CALLS", "phrase:a", "passage:1", 0.4, "factual", "active"),
        ];
        let synonyms = vec![
            HippoSynonymEdge {
                phrase_a: "phrase:z".to_string(),
                phrase_b: "phrase:m".to_string(),
                similarity: 0.5,
                reason: "char_ngram".to_string(),
            },
            HippoSynonymEdge {
                phrase_a: "phrase:z".to_string(),
                phrase_b: "phrase:a".to_string(),
                similarity: 0.6,
                reason: "lexicon".to_string(),
            },
        ];

        let adj = build_hippo_adjacency(&mut phrases, &passages, &triples, &synonyms, &[]);
        let z_edges = &adj.neighbors["phrase:z"];

        let keys: Vec<(&str, HippoEdgeKind)> = z_edges
            .iter()
            .map(|e| (e.target_id.as_str(), e.edge_kind))
            .collect();
        assert_eq!(
            keys,
            vec![
                ("passage:1", HippoEdgeKind::Containment),
                ("phrase:a", HippoEdgeKind::Factual),
                ("phrase:a", HippoEdgeKind::Synonymy),
                ("phrase:a", HippoEdgeKind::Causal),
                ("phrase:m", HippoEdgeKind::Synonymy),
            ]
        );

        // Duplicate factual edges (0.8 * 1.25 + 0.4 * 1.25 = 1.5) merged cleanly.
        let factual = z_edges
            .iter()
            .find(|e| e.target_id == "phrase:a" && e.edge_kind == HippoEdgeKind::Factual)
            .unwrap();
        assert!((factual.weight - 1.5).abs() < 1e-12);
        assert_eq!(factual.relation, "USES");

        // Isolated phrase degree reset from 99 -> 0 and has 0.0 out_weight_sum.
        assert_eq!(phrases[3].degree, 0);
        assert_eq!(degree_of(&adj, "phrase:isolated"), 0);
        assert_eq!(adj.out_weight_sum["phrase:isolated"], 0.0);
    }

    #[test]
    fn nan_and_inf_weights_are_sanitized() {
        let mut phrases = vec![mk_phrase("phrase:x"), mk_phrase("phrase:y")];
        let passages = vec![mk_passage("passage:1", false)];

        let triples = vec![
            mk_triple("t1", "phrase:x", "REL", "phrase:y", "passage:1", f64::NAN, "factual", "active"),
            mk_triple("t2", "phrase:x", "REL2", "phrase:y", "passage:1", f64::INFINITY, "causal", "active"),
        ];
        let synonyms = vec![HippoSynonymEdge {
            phrase_a: "phrase:x".to_string(),
            phrase_b: "phrase:y".to_string(),
            similarity: f64::NEG_INFINITY,
            reason: "bad".to_string(),
        }];
        let containment = vec![HippoContainmentEdge {
            phrase_id: "phrase:x".to_string(),
            passage_id: "passage:1".to_string(),
            weight: f64::NAN,
            mentions: 1,
            in_title: false,
        }];

        let adj = build_hippo_adjacency(&mut phrases, &passages, &triples, &synonyms, &containment);

        for entries in adj.neighbors.values() {
            for entry in entries {
                assert!(entry.weight.is_finite() && entry.weight > 0.0);
            }
        }
        for &sum in adj.out_weight_sum.values() {
            assert!(sum.is_finite() && sum >= 0.0);
        }

        // NaN confidence -> clamped to 0.1 -> * 1.25 = 0.125.
        let factual = adj.neighbors["phrase:x"]
            .iter()
            .find(|e| e.target_id == "phrase:y" && e.edge_kind == HippoEdgeKind::Factual)
            .unwrap();
        assert!((factual.weight - 0.125).abs() < 1e-12);

        // +Inf confidence -> clamped to 1.0 -> * 1.25 = 1.25.
        let causal = adj.neighbors["phrase:x"]
            .iter()
            .find(|e| e.target_id == "phrase:y" && e.edge_kind == HippoEdgeKind::Causal)
            .unwrap();
        assert!((causal.weight - 1.25).abs() < 1e-12);

        // -Inf similarity -> clamped to 0.1 -> * 0.85 = 0.085.
        let syn = adj.neighbors["phrase:x"]
            .iter()
            .find(|e| e.target_id == "phrase:y" && e.edge_kind == HippoEdgeKind::Synonymy)
            .unwrap();
        assert!((syn.weight - 0.085).abs() < 1e-12);
    }

    #[test]
    fn parallel_edge_relation_is_insertion_order_independent() {
        let mut phrases_a = vec![mk_phrase("phrase:a"), mk_phrase("phrase:b")];
        let mut phrases_b = vec![mk_phrase("phrase:a"), mk_phrase("phrase:b")];
        let passages = vec![mk_passage("passage:1", false)];

        // Two 0.4 edges sum to 1.0 > single 0.6 edge (0.75), yet the single 0.6 edge
        // must win `relation` regardless of insertion order.
        let triples_fwd = vec![
            mk_triple("t1", "phrase:a", "ALPHA", "phrase:b", "passage:1", 0.4, "factual", "active"),
            mk_triple("t2", "phrase:a", "BETA", "phrase:b", "passage:1", 0.4, "factual", "active"),
            mk_triple("t3", "phrase:a", "GAMMA", "phrase:b", "passage:1", 0.6, "factual", "active"),
        ];
        let triples_rev = vec![
            triples_fwd[2].clone(),
            triples_fwd[1].clone(),
            triples_fwd[0].clone(),
        ];

        let adj_fwd = build_hippo_adjacency(&mut phrases_a, &passages, &triples_fwd, &[], &[]);
        let adj_rev = build_hippo_adjacency(&mut phrases_b, &passages, &triples_rev, &[], &[]);
        for adj in [&adj_fwd, &adj_rev] {
            let rel = &adj.neighbors["phrase:a"]
                .iter()
                .find(|e| e.target_id == "phrase:b" && e.edge_kind == HippoEdgeKind::Factual)
                .unwrap()
                .relation;
            assert_eq!(rel, "GAMMA");
        }

        // Equal single-edge weights break ties lexicographically regardless of insertion order.
        let tie_fwd = vec![
            mk_triple("t1", "phrase:a", "USES", "phrase:b", "passage:1", 0.5, "factual", "active"),
            mk_triple("t2", "phrase:a", "CALLS", "phrase:b", "passage:1", 0.5, "factual", "active"),
        ];
        let tie_rev = vec![tie_fwd[1].clone(), tie_fwd[0].clone()];
        let adj_tie_fwd = build_hippo_adjacency(&mut phrases_a, &passages, &tie_fwd, &[], &[]);
        let adj_tie_rev = build_hippo_adjacency(&mut phrases_b, &passages, &tie_rev, &[], &[]);
        for adj in [&adj_tie_fwd, &adj_tie_rev] {
            let rel = &adj.neighbors["phrase:a"]
                .iter()
                .find(|e| e.target_id == "phrase:b" && e.edge_kind == HippoEdgeKind::Factual)
                .unwrap()
                .relation;
            assert_eq!(rel, "CALLS");
        }
    }
}
