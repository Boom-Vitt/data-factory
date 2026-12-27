//! Fail-closed namespace scoping for PanyaForge's Neuro-Hippocampal Dual-Graph.
//!
//! Ensures scoped guest tokens and namespace-restricted callers never observe
//! cross-namespace passages, phrases, triples, synonym links, adjacency edges,
//! or corpus statistics.

use anyhow::{bail, Result};
use std::collections::{BTreeMap, BTreeSet};

use super::completion_types::MultiResolutionOverlay;
use super::types::{
    HippoContainmentEdge, HippoDualGraph, HippoDualGraphStats, HippoPassageNode, HippoPhraseNode,
    HippoSynonymEdge, HippoTriple,
};

const TITLE_BOOST_MULTIPLIER: f64 = 1.35;
const MIN_CONTAINMENT_WEIGHT: f64 = 0.1;
const MAX_CONTAINMENT_WEIGHT: f64 = 20.0;

fn normalize_namespace(ns: &str) -> String {
    ns.trim().to_lowercase()
}

fn containment_weight(mentions: usize, idf_weight: f64, in_title: bool) -> f64 {
    let title_boost = if in_title {
        TITLE_BOOST_MULTIPLIER
    } else {
        1.0
    };
    let raw = (1.0 + (mentions.max(1) as f64).ln()) * idf_weight * title_boost;
    raw.clamp(MIN_CONTAINMENT_WEIGHT, MAX_CONTAINMENT_WEIGHT)
}

fn alias_appears_in_text(haystack_lower: &str, needle_lower: &str) -> bool {
    if haystack_lower.is_empty() || needle_lower.is_empty() {
        return false;
    }
    let ascii_word_boundary = needle_lower.chars().all(|c| {
        c.is_ascii_alphanumeric() || matches!(c, ' ' | '-' | '_' | '.' | '/' | '+' | '#')
    });
    if !ascii_word_boundary {
        return haystack_lower.contains(needle_lower);
    }

    let bytes = haystack_lower.as_bytes();
    let needle_len = needle_lower.len();
    let mut search_start = 0usize;
    while let Some(rel_idx) = haystack_lower[search_start..].find(needle_lower) {
        let start = search_start + rel_idx;
        let end = start + needle_len;
        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        search_start = start + 1;
    }
    false
}

fn alias_appears_in_surviving_context(
    alias: &str,
    kept_passage_ids: &[String],
    passage_by_id: &BTreeMap<&str, &HippoPassageNode>,
    triple_terms: Option<&BTreeSet<String>>,
) -> bool {
    let alias_lower = alias.trim().to_lowercase();
    if alias_lower.is_empty() {
        return false;
    }
    if triple_terms.is_some_and(|terms| terms.contains(&alias_lower)) {
        return true;
    }
    for pid in kept_passage_ids {
        if let Some(passage) = passage_by_id.get(pid.as_str()) {
            if passage
                .tokens
                .iter()
                .any(|tok| tok.trim().to_lowercase() == alias_lower)
            {
                return true;
            }
            if alias_appears_in_text(&passage.doc_title.to_lowercase(), &alias_lower)
                || alias_appears_in_text(&passage.preview.to_lowercase(), &alias_lower)
            {
                return true;
            }
        }
    }
    false
}

/// Filters a [`HippoDualGraph`] to strictly enforce `allowed_scopes`.
///
/// - When `allowed_scopes` is `None`, returns `Ok(graph.clone())`.
/// - When `allowed_scopes` is `Some(scopes)`, validates fail-closed via
///   [`crate::brain::tokens::narrow_scopes`] (rejecting empty, blank, wildcard,
///   traversal, control, zero-width, and BiDi scopes), strips all foreign
///   passages, containment edges, triples, phrases, synonym edges, and foreign
///   phrase provenance, then rebuilds `adjacency` and `stats` from scratch.
pub fn filter_hippo_dual_graph_by_scopes(
    graph: &HippoDualGraph,
    allowed_scopes: Option<&[String]>,
) -> Result<HippoDualGraph> {
    let Some(scopes) = allowed_scopes else {
        return Ok(graph.clone());
    };

    let validated = crate::brain::tokens::narrow_scopes(None, Some(scopes))?.unwrap_or_default();
    let allowed_namespaces: BTreeSet<String> = validated
        .iter()
        .map(|s| normalize_namespace(s))
        .filter(|s| !s.is_empty())
        .collect();
    if allowed_namespaces.is_empty() {
        bail!("forbidden scope: guest token has no allowed scopes");
    }

    // 1. Filter passages strictly to authorized namespaces.
    let mut allowed_passage_ids: BTreeSet<String> = BTreeSet::new();
    let mut passage_ns_by_id: BTreeMap<String, String> = BTreeMap::new();
    let mut passages: Vec<HippoPassageNode> = Vec::new();

    for passage in &graph.passages {
        let norm_ns = normalize_namespace(&passage.namespace);
        if !norm_ns.is_empty() && allowed_namespaces.contains(&norm_ns) {
            allowed_passage_ids.insert(passage.id.clone());
            passage_ns_by_id.insert(passage.id.clone(), norm_ns);
            passages.push(passage.clone());
        }
    }

    // Known phrase IDs present in the source graph (prevents dangling references from
    // pulling partial endpoints into the scoped subgraph).
    let known_phrase_ids: BTreeSet<&str> = graph.phrases.iter().map(|p| p.id.as_str()).collect();

    // 2. Filter containment edges strictly to surviving passages and existing phrases.
    let mut containment_edges: Vec<HippoContainmentEdge> = graph
        .containment_edges
        .iter()
        .filter(|edge| {
            allowed_passage_ids.contains(&edge.passage_id)
                && known_phrase_ids.contains(edge.phrase_id.as_str())
        })
        .cloned()
        .collect();

    // 3. Filter triples strictly to surviving passages, authorized namespaces, and existing phrases.
    let mut triples: Vec<HippoTriple> = graph
        .triples
        .iter()
        .filter(|triple| {
            allowed_passage_ids.contains(&triple.passage_id)
                && allowed_namespaces.contains(&normalize_namespace(&triple.namespace))
                && known_phrase_ids.contains(triple.subject_id.as_str())
                && known_phrase_ids.contains(triple.object_id.as_str())
        })
        .cloned()
        .collect();

    // 4. Collect allowed phrase IDs and surviving triple surface terms.
    let mut allowed_phrase_ids: BTreeSet<String> = BTreeSet::new();
    for edge in &containment_edges {
        allowed_phrase_ids.insert(edge.phrase_id.clone());
    }
    let mut triple_terms_by_phrase: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for triple in &triples {
        allowed_phrase_ids.insert(triple.subject_id.clone());
        allowed_phrase_ids.insert(triple.object_id.clone());
        let subj = triple.subject.trim().to_lowercase();
        if !subj.is_empty() {
            triple_terms_by_phrase
                .entry(triple.subject_id.clone())
                .or_default()
                .insert(subj);
        }
        let obj = triple.object.trim().to_lowercase();
        if !obj.is_empty() {
            triple_terms_by_phrase
                .entry(triple.object_id.clone())
                .or_default()
                .insert(obj);
        }
    }

    // 5. Rebuild surviving phrases, stripping foreign passage_ids/namespaces/aliases and recomputing IDF.
    let total_passages = passages.len();
    let passage_by_id: BTreeMap<&str, &HippoPassageNode> =
        passages.iter().map(|p| (p.id.as_str(), p)).collect();
    let mut phrases: Vec<HippoPhraseNode> = Vec::new();
    let mut surviving_phrase_ids: BTreeSet<String> = BTreeSet::new();
    let mut phrase_idf_by_id: BTreeMap<String, f64> = BTreeMap::new();

    for phrase in &graph.phrases {
        if !allowed_phrase_ids.contains(&phrase.id) {
            continue;
        }

        let kept_passage_ids: Vec<String> = phrase
            .passage_ids
            .iter()
            .filter(|pid| allowed_passage_ids.contains(*pid))
            .cloned()
            .collect::<BTreeSet<_>>()
            .into_iter()
            .collect();

        let mut kept_namespaces: BTreeSet<String> = phrase
            .namespaces
            .iter()
            .map(|ns| normalize_namespace(ns))
            .filter(|ns| allowed_namespaces.contains(ns))
            .collect();
        if kept_namespaces.is_empty() {
            for pid in &kept_passage_ids {
                if let Some(ns) = passage_ns_by_id.get(pid) {
                    kept_namespaces.insert(ns.clone());
                }
            }
        }

        let namespaces_within_scope = !phrase.namespaces.is_empty()
            && phrase.namespaces.iter().all(|ns| {
                let norm = normalize_namespace(ns);
                !norm.is_empty() && kept_namespaces.contains(&norm)
            })
            && phrase
                .passage_ids
                .iter()
                .all(|pid| allowed_passage_ids.contains(pid));

        let df = kept_passage_ids.len();
        let idf_weight = super::phrase_index::compute_idf(total_passages, df);

        let mut rebuilt = phrase.clone();
        if !namespaces_within_scope {
            let triple_terms = triple_terms_by_phrase.get(&phrase.id);
            rebuilt.aliases.retain(|alias| {
                alias_appears_in_surviving_context(
                    alias,
                    &kept_passage_ids,
                    &passage_by_id,
                    triple_terms,
                )
            });
        }
        rebuilt.passage_ids = kept_passage_ids;
        rebuilt.namespaces = kept_namespaces.into_iter().collect();
        rebuilt.doc_freq = df;
        rebuilt.idf_weight = idf_weight;
        rebuilt.degree = 0;

        phrase_idf_by_id.insert(rebuilt.id.clone(), idf_weight);
        surviving_phrase_ids.insert(rebuilt.id.clone());
        phrases.push(rebuilt);
    }
    drop(passage_by_id);

    // Prune containment edges and triples strictly to surviving_phrase_ids and recompute
    // containment weights from scoped IDF to eliminate global-DF cross-tenant side channels.
    containment_edges.retain(|edge| surviving_phrase_ids.contains(&edge.phrase_id));
    for edge in &mut containment_edges {
        if let Some(&idf_weight) = phrase_idf_by_id.get(&edge.phrase_id) {
            edge.weight = containment_weight(edge.mentions, idf_weight, edge.in_title);
        }
    }
    triples.retain(|triple| {
        surviving_phrase_ids.contains(&triple.subject_id)
            && surviving_phrase_ids.contains(&triple.object_id)
    });

    // Prune any dangling or foreign phrase references from retained passages.
    for passage in &mut passages {
        passage
            .phrase_ids
            .retain(|pid| surviving_phrase_ids.contains(pid));
    }

    // 6. Filter synonym edges strictly to pairs where both endpoints survived.
    let synonym_edges: Vec<HippoSynonymEdge> = graph
        .synonym_edges
        .iter()
        .filter(|edge| {
            surviving_phrase_ids.contains(&edge.phrase_a)
                && surviving_phrase_ids.contains(&edge.phrase_b)
        })
        .cloned()
        .collect();

    // 7. Rebuild deterministic adjacency (updating phrase degrees in place) and stats.
    let adjacency = super::adjacency::build_hippo_adjacency(
        &mut phrases,
        &passages,
        &triples,
        &synonym_edges,
        &containment_edges,
    );

    let mut scoped = HippoDualGraph {
        version: graph.version,
        built_at: graph.built_at.clone(),
        phrases,
        passages,
        triples,
        synonym_edges,
        containment_edges,
        adjacency,
        stats: HippoDualGraphStats::default(),
    };
    scoped.stats = super::builder::compute_dual_graph_stats(&scoped, 0);

    Ok(scoped)
}

/// Defense-in-depth invariant verifier ensuring a [`MultiResolutionOverlay`]
/// strictly respects `allowed_scopes` fail-closed.
///
/// Returns `false` if `allowed_scopes` fails [`crate::brain::tokens::narrow_scopes`],
/// if any [`super::completion_types::CommunitySupernode`] has a namespace outside the
/// allowed set, or if any [`super::completion_types::LatentBridgeEdge`] has empty
/// `namespaces` or any namespace outside the allowed set.
pub fn verify_overlay_scope_isolation(
    overlay: &MultiResolutionOverlay,
    allowed_scopes: &[String],
) -> bool {
    let Ok(Some(validated)) = crate::brain::tokens::narrow_scopes(None, Some(allowed_scopes))
    else {
        return false;
    };
    let allowed_namespaces: BTreeSet<String> = validated
        .iter()
        .map(|s| normalize_namespace(s))
        .filter(|s| !s.is_empty())
        .collect();
    if allowed_namespaces.is_empty() {
        return false;
    }

    let supernodes_ok = overlay.supernodes.iter().all(|node| {
        let norm_ns = normalize_namespace(&node.namespace);
        !norm_ns.is_empty() && allowed_namespaces.contains(&norm_ns)
    });
    if !supernodes_ok {
        return false;
    }

    overlay.latent_bridges.iter().all(|bridge| {
        !bridge.namespaces.is_empty()
            && bridge.namespaces.iter().all(|ns| {
                let norm_ns = normalize_namespace(ns);
                !norm_ns.is_empty() && allowed_namespaces.contains(&norm_ns)
            })
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::types::HIPPO_DUAL_GRAPH_VERSION;

    fn make_phrase(
        id: &str,
        surface: &str,
        namespaces: &[&str],
        passage_ids: &[&str],
        total_passages: usize,
    ) -> HippoPhraseNode {
        let df = passage_ids.len();
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: surface.to_lowercase(),
            aliases: vec![surface.to_string()],
            entity_type: "concept".to_string(),
            doc_freq: df,
            idf_weight: super::super::phrase_index::compute_idf(total_passages, df),
            namespaces: namespaces.iter().map(|s| (*s).to_string()).collect(),
            passage_ids: passage_ids.iter().map(|s| (*s).to_string()).collect(),
            degree: 0,
        }
    }

    fn make_passage(id: &str, namespace: &str, phrase_ids: &[&str]) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: format!("chunk:{id}"),
            doc_id: format!("doc:{id}"),
            doc_title: format!("Title {id}"),
            source_path: None,
            namespace: namespace.to_string(),
            preview: format!("Preview for {id}"),
            tokens: vec!["token".to_string()],
            token_count: 1,
            timestamp: Some("2026-01-01T00:00:00Z".to_string()),
            phrase_ids: phrase_ids.iter().map(|s| (*s).to_string()).collect(),
            is_superseded: false,
        }
    }

    fn make_triple(
        id: &str,
        subject_id: &str,
        object_id: &str,
        passage_id: &str,
        namespace: &str,
    ) -> HippoTriple {
        HippoTriple {
            id: id.to_string(),
            subject_id: subject_id.to_string(),
            subject: subject_id.to_string(),
            predicate: "RELATES_TO".to_string(),
            object_id: object_id.to_string(),
            object: object_id.to_string(),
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

    fn sample_multi_namespace_graph() -> HippoDualGraph {
        let passages = vec![
            make_passage("passage:w1", "work", &["phrase:rust", "phrase:shared"]),
            make_passage(
                "passage:s1",
                "secret",
                &["phrase:secret_key", "phrase:shared"],
            ),
            make_passage(
                "passage:s2",
                "secret",
                &["phrase:secret_key", "phrase:vault"],
            ),
        ];
        let total = passages.len();

        let mut phrases = vec![
            make_phrase("phrase:rust", "Rust", &["work"], &["passage:w1"], total),
            make_phrase(
                "phrase:shared",
                "Shared",
                &["secret", "work"],
                &["passage:s1", "passage:w1"],
                total,
            ),
            make_phrase(
                "phrase:secret_key",
                "SecretKey",
                &["secret"],
                &["passage:s1", "passage:s2"],
                total,
            ),
            make_phrase("phrase:vault", "Vault", &["secret"], &["passage:s2"], total),
        ];

        let containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:rust".to_string(),
                passage_id: "passage:w1".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:shared".to_string(),
                passage_id: "passage:w1".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:shared".to_string(),
                passage_id: "passage:s1".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:secret_key".to_string(),
                passage_id: "passage:s1".to_string(),
                weight: 1.5,
                mentions: 2,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:secret_key".to_string(),
                passage_id: "passage:s2".to_string(),
                weight: 1.5,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:vault".to_string(),
                passage_id: "passage:s2".to_string(),
                weight: 1.2,
                mentions: 1,
                in_title: false,
            },
        ];

        let triples = vec![
            make_triple(
                "triple:w1",
                "phrase:rust",
                "phrase:shared",
                "passage:w1",
                "work",
            ),
            make_triple(
                "triple:s1",
                "phrase:shared",
                "phrase:secret_key",
                "passage:s1",
                "secret",
            ),
            make_triple(
                "triple:s2",
                "phrase:secret_key",
                "phrase:vault",
                "passage:s2",
                "secret",
            ),
            // Foreign triple namespace anchored to an allowed passage must still be dropped.
            make_triple(
                "triple:mismatched",
                "phrase:rust",
                "phrase:secret_key",
                "passage:w1",
                "secret",
            ),
        ];

        let synonym_edges = vec![
            HippoSynonymEdge {
                phrase_a: "phrase:rust".to_string(),
                phrase_b: "phrase:shared".to_string(),
                similarity: 0.75,
                reason: "token_overlap".to_string(),
            },
            HippoSynonymEdge {
                phrase_a: "phrase:shared".to_string(),
                phrase_b: "phrase:secret_key".to_string(),
                similarity: 0.80,
                reason: "char_ngram".to_string(),
            },
            HippoSynonymEdge {
                phrase_a: "phrase:secret_key".to_string(),
                phrase_b: "phrase:vault".to_string(),
                similarity: 0.90,
                reason: "lexicon_bilingual".to_string(),
            },
        ];

        let adjacency = super::super::adjacency::build_hippo_adjacency(
            &mut phrases,
            &passages,
            &triples,
            &synonym_edges,
            &containment_edges,
        );

        let mut graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges,
            containment_edges,
            adjacency,
            stats: HippoDualGraphStats::default(),
        };
        graph.stats = super::super::builder::compute_dual_graph_stats(&graph, 0);
        graph
    }

    #[test]
    fn none_scopes_returns_exact_clone() {
        let graph = sample_multi_namespace_graph();
        let unscoped = filter_hippo_dual_graph_by_scopes(&graph, None).expect("unscoped succeeds");
        assert_eq!(unscoped, graph);
    }

    #[test]
    fn scoped_filtering_eliminates_all_cross_namespace_leakage() {
        let graph = sample_multi_namespace_graph();
        let scopes = vec!["  Work  ".to_string()];
        let scoped =
            filter_hippo_dual_graph_by_scopes(&graph, Some(&scopes)).expect("work scope succeeds");

        // Passages: strictly work-only.
        let passage_ids: Vec<&str> = scoped.passages.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(passage_ids, vec!["passage:w1"]);

        // Phrases: foreign phrases dropped; shared phrase stripped of foreign provenance & recomputed.
        let phrase_ids: BTreeSet<&str> = scoped.phrases.iter().map(|p| p.id.as_str()).collect();
        assert_eq!(
            phrase_ids,
            BTreeSet::from(["phrase:rust", "phrase:shared"])
        );
        let shared = scoped
            .phrases
            .iter()
            .find(|p| p.id == "phrase:shared")
            .expect("shared phrase retained");
        assert_eq!(shared.passage_ids, vec!["passage:w1"]);
        assert_eq!(shared.namespaces, vec!["work"]);
        assert_eq!(shared.doc_freq, 1);
        let expected_idf = super::super::phrase_index::compute_idf(1, 1);
        assert!((shared.idf_weight - expected_idf).abs() < 1e-12);
        assert_eq!(
            shared.degree,
            scoped
                .adjacency
                .neighbors
                .get("phrase:shared")
                .map_or(0, Vec::len)
        );

        // Containment edges & triples: strictly work-only (including mismatched triple rejected).
        assert_eq!(scoped.containment_edges.len(), 2);
        assert!(scoped
            .containment_edges
            .iter()
            .all(|e| e.passage_id == "passage:w1"));
        let triple_ids: Vec<&str> = scoped.triples.iter().map(|t| t.id.as_str()).collect();
        assert_eq!(triple_ids, vec!["triple:w1"]);

        // Synonym edges: cross-namespace and foreign pairs stripped.
        assert_eq!(scoped.synonym_edges.len(), 1);
        assert_eq!(scoped.synonym_edges[0].phrase_a, "phrase:rust");
        assert_eq!(scoped.synonym_edges[0].phrase_b, "phrase:shared");

        // Adjacency: zero foreign nodes or edges anywhere.
        let forbidden = ["passage:s1", "passage:s2", "phrase:secret_key", "phrase:vault"];
        for bad in forbidden {
            assert!(!scoped.adjacency.node_kinds.contains_key(bad));
            assert!(!scoped.adjacency.neighbors.contains_key(bad));
            assert!(!scoped.adjacency.out_weight_sum.contains_key(bad));
        }
        for entries in scoped.adjacency.neighbors.values() {
            for entry in entries {
                assert!(!forbidden.contains(&entry.target_id.as_str()));
            }
        }

        // Stats: recomputed strictly from scoped subgraph.
        assert_eq!(scoped.stats.passage_count, 1);
        assert_eq!(scoped.stats.phrase_count, 2);
        assert_eq!(scoped.stats.triple_count, 1);
        assert_eq!(scoped.stats.synonym_edge_count, 1);
        assert_eq!(scoped.stats.containment_edge_count, 2);
        assert_eq!(scoped.stats.namespaces, vec!["work"]);
        if let Some(hub) = scoped.stats.max_hub_phrase.as_deref() {
            assert!(!forbidden.contains(&hub));
        }
    }

    #[test]
    fn disjoint_scope_returns_empty_graph_without_leakage() {
        let graph = sample_multi_namespace_graph();
        let scopes = vec!["research".to_string()];
        let scoped = filter_hippo_dual_graph_by_scopes(&graph, Some(&scopes))
            .expect("valid disjoint scope succeeds");

        assert!(scoped.passages.is_empty());
        assert!(scoped.phrases.is_empty());
        assert!(scoped.triples.is_empty());
        assert!(scoped.synonym_edges.is_empty());
        assert!(scoped.containment_edges.is_empty());
        assert!(scoped.adjacency.neighbors.is_empty());
        assert!(scoped.adjacency.node_kinds.is_empty());
        assert_eq!(scoped.stats.passage_count, 0);
        assert_eq!(scoped.stats.phrase_count, 0);
        assert!(scoped.stats.namespaces.is_empty());
    }

    #[test]
    fn rejects_empty_blank_wildcard_traversal_and_bidi_scopes_fail_closed() {
        let graph = sample_multi_namespace_graph();

        let empty: Vec<String> = Vec::new();
        assert!(filter_hippo_dual_graph_by_scopes(&graph, Some(&empty)).is_err());

        let invalid_cases: Vec<Vec<String>> = vec![
            vec!["".to_string()],
            vec!["   ".to_string()],
            vec!["*".to_string()],
            vec!["work*".to_string()],
            vec!["work?".to_string()],
            vec!["../secret".to_string()],
            vec!["work\u{202E}secret".to_string()],
            vec!["work\u{200B}".to_string()],
            vec!["work".to_string(), "   ".to_string()],
        ];

        for scopes in invalid_cases {
            assert!(
                filter_hippo_dual_graph_by_scopes(&graph, Some(&scopes)).is_err(),
                "expected fail-closed error for scopes {scopes:?}"
            );
        }
    }

    #[test]
    fn verify_overlay_scope_isolation_enforces_strict_namespace_bounds() {
        use crate::graphrag::hippo::completion_types::{CommunitySupernode, LatentBridgeEdge};

        let make_supernode = |id: &str, ns: &str| CommunitySupernode {
            id: id.to_string(),
            namespace: ns.to_string(),
            label: "Cluster".to_string(),
            summary: "Summary".to_string(),
            member_passage_ids: vec!["passage:w1".to_string()],
            top_phrase_ids: vec!["phrase:rust".to_string()],
            cohesion_score: 0.8,
        };
        let make_bridge = |id: &str, namespaces: &[&str]| LatentBridgeEdge {
            id: id.to_string(),
            phrase_a: "phrase:a".to_string(),
            surface_a: "A".to_string(),
            phrase_b: "phrase:b".to_string(),
            surface_b: "B".to_string(),
            score: 0.5,
            adamic_adar: 0.4,
            resource_allocation: 0.2,
            reason: "adamic_adar".to_string(),
            shared_witnesses: vec!["phrase:w".to_string()],
            namespaces: namespaces.iter().map(|s| (*s).to_string()).collect(),
        };

        let scopes = vec!["work".to_string()];
        let allowed = MultiResolutionOverlay {
            supernodes: vec![make_supernode("supernode:work:01", "  Work  ")],
            latent_bridges: vec![make_bridge("latent:01", &["work"])],
            ..MultiResolutionOverlay::default()
        };
        assert!(verify_overlay_scope_isolation(&allowed, &scopes));

        let cross_ns_supernode = MultiResolutionOverlay {
            supernodes: vec![
                make_supernode("supernode:work:01", "work"),
                make_supernode("supernode:secret:02", "secret"),
            ],
            latent_bridges: vec![make_bridge("latent:01", &["work"])],
            ..MultiResolutionOverlay::default()
        };
        assert!(!verify_overlay_scope_isolation(&cross_ns_supernode, &scopes));

        let cross_ns_bridge = MultiResolutionOverlay {
            supernodes: vec![make_supernode("supernode:work:01", "work")],
            latent_bridges: vec![make_bridge("latent:02", &["work", "secret"])],
            ..MultiResolutionOverlay::default()
        };
        assert!(!verify_overlay_scope_isolation(&cross_ns_bridge, &scopes));

        let empty_ns_bridge = MultiResolutionOverlay {
            supernodes: vec![make_supernode("supernode:work:01", "work")],
            latent_bridges: vec![make_bridge("latent:03", &[])],
            ..MultiResolutionOverlay::default()
        };
        assert!(!verify_overlay_scope_isolation(&empty_ns_bridge, &scopes));

        let empty_scopes: Vec<String> = Vec::new();
        assert!(!verify_overlay_scope_isolation(&allowed, &empty_scopes));
    }

    #[test]
    fn scoped_filtering_prunes_dangling_recomputes_weights_and_strips_foreign_aliases() {
        let mut graph = sample_multi_namespace_graph();

        if let Some(w1) = graph.passages.iter_mut().find(|p| p.id == "passage:w1") {
            w1.preview = "Preview for passage:w1 mentioning LocalWorkAlias".to_string();
        }
        if let Some(shared) = graph.phrases.iter_mut().find(|p| p.id == "phrase:shared") {
            shared.aliases = vec![
                "Shared".to_string(),
                "LocalWorkAlias".to_string(),
                "SecretOnlyCodename".to_string(),
            ];
        }
        if let Some(rust) = graph.phrases.iter_mut().find(|p| p.id == "phrase:rust") {
            rust.aliases = vec!["Rust".to_string(), "RustLang".to_string()];
        }

        // Inject dangling containment edge & triple referencing a non-existent phrase.
        graph.containment_edges.push(HippoContainmentEdge {
            phrase_id: "phrase:ghost".to_string(),
            passage_id: "passage:w1".to_string(),
            weight: 9.9,
            mentions: 3,
            in_title: true,
        });
        graph.triples.push(make_triple(
            "triple:dangling",
            "phrase:rust",
            "phrase:ghost",
            "passage:w1",
            "work",
        ));

        let scopes = vec!["work".to_string()];
        let scoped =
            filter_hippo_dual_graph_by_scopes(&graph, Some(&scopes)).expect("work scope succeeds");

        let surviving_ids: BTreeSet<&str> = scoped.phrases.iter().map(|p| p.id.as_str()).collect();
        assert!(scoped
            .containment_edges
            .iter()
            .all(|e| surviving_ids.contains(e.phrase_id.as_str())));
        assert!(scoped.triples.iter().all(|t| {
            surviving_ids.contains(t.subject_id.as_str())
                && surviving_ids.contains(t.object_id.as_str())
        }));

        // Containment edge weights must be recomputed strictly from scoped phrase IDF.
        for edge in &scoped.containment_edges {
            let phrase = scoped
                .phrases
                .iter()
                .find(|p| p.id == edge.phrase_id)
                .expect("surviving phrase");
            let expected = containment_weight(edge.mentions, phrase.idf_weight, edge.in_title);
            assert!(
                (edge.weight - expected).abs() < 1e-12,
                "expected scoped containment weight {expected}, got {}",
                edge.weight
            );
        }

        // Shared phrase strips foreign-only aliases while retaining aliases attested in scope.
        let shared = scoped
            .phrases
            .iter()
            .find(|p| p.id == "phrase:shared")
            .expect("shared phrase retained");
        assert!(!shared.aliases.iter().any(|a| a == "SecretOnlyCodename"));
        assert!(shared.aliases.iter().any(|a| a == "LocalWorkAlias"));

        // Work-only phrase preserves its aliases intact.
        let rust = scoped
            .phrases
            .iter()
            .find(|p| p.id == "phrase:rust")
            .expect("rust phrase retained");
        assert!(rust.aliases.iter().any(|a| a == "RustLang"));
    }
}
