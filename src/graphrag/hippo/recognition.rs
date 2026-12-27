//! Deterministic Recognition Memory Filter (zero-LLM replacement for HippoRAG v2's
//! LLM triple filter) for PanyaForge's Neuro-Hippocampal Bipartite Dual-Graph.
//!
//! Takes scored candidate triples from [`super::triple_scorer::score_triples_for_query`]
//! and applies deterministic pruning rules:
//! 1. **Hub-Noise Rejection**: prunes single-term, non-causal/non-runtime triples whose
//!    average endpoint degree exceeds the corpus hub threshold (unless it is the sole
//!    surviving candidate).
//! 2. **Relative Relevance Cutoff with Facet-Coverage Diversity**: prunes triples below
//!    `0.28 * top_score` unless they cover a previously uncovered query term.
//! 3. **Redundant Pair Deduplication**: caps kept triples to at most 2 per
//!    `(subject_id, object_id)` pair so a single noisy document cannot monopolize the
//!    seed budget.
//! 4. **Deterministic Ordering & Synonym Bridge Filtering**: sorts kept triples by
//!    `score` desc then `triple_id` asc, caps at `max_keep.clamp(1, 64)`, and retains
//!    only relevant synonym bridges (capped at 16).

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

use crate::rag::tokenizer::tokenize;

use super::phrase_index::canonicalize_phrase;
use super::query_types::{HippoSynonymBridge, RecognitionResult, ScoredHippoTriple};
use super::triple_scorer::score_triples_for_query;
use super::types::HippoDualGraph;

const MIN_MAX_KEEP: usize = 1;
const MAX_MAX_KEEP: usize = 64;
const CANDIDATE_MULTIPLIER: usize = 4;
const MIN_CANDIDATE_LIMIT: usize = 16;
const MAX_CANDIDATE_LIMIT: usize = 128;

const HUB_DEGREE_MULTIPLIER: f64 = 3.0;
const MIN_HUB_DEGREE_THRESHOLD: f64 = 12.0;
const RELATIVE_RELEVANCE_RATIO: f64 = 0.28;
const MAX_TRIPLES_PER_PAIR: usize = 2;
const MAX_SYNONYM_BRIDGES_USED: usize = 16;
const MAX_TOP_QUERY_PHRASES: usize = 8;

/// Run HippoRAG v2's deterministic Recognition Memory filter over scored candidate
/// triples for `query`.
pub fn filter_recognition_memory(
    graph: &HippoDualGraph,
    query: &str,
    max_keep: usize,
) -> RecognitionResult {
    let start = Instant::now();
    let effective_max_keep = max_keep.clamp(MIN_MAX_KEEP, MAX_MAX_KEEP);

    if graph.triples.is_empty() || query.trim().is_empty() {
        return RecognitionResult {
            kept_triples: Vec::new(),
            candidate_count: 0,
            pruned_count: 0,
            hub_pruned_count: 0,
            synonym_bridges_used: Vec::new(),
            elapsed_ms: start.elapsed().as_millis() as u64,
        };
    }

    let candidate_limit = (effective_max_keep * CANDIDATE_MULTIPLIER)
        .clamp(MIN_CANDIDATE_LIMIT, MAX_CANDIDATE_LIMIT);
    let (candidates, synonym_bridges) = score_triples_for_query(graph, query, candidate_limit);

    apply_recognition_filter(
        graph,
        query,
        candidates,
        synonym_bridges,
        effective_max_keep,
        start,
    )
}

fn apply_recognition_filter(
    graph: &HippoDualGraph,
    query: &str,
    mut candidates: Vec<ScoredHippoTriple>,
    synonym_bridges: Vec<HippoSynonymBridge>,
    effective_max_keep: usize,
    start: Instant,
) -> RecognitionResult {
    let candidate_count = candidates.len();
    if candidates.is_empty() {
        return RecognitionResult {
            kept_triples: Vec::new(),
            candidate_count: 0,
            pruned_count: 0,
            hub_pruned_count: 0,
            synonym_bridges_used: Vec::new(),
            elapsed_ms: start.elapsed().as_millis() as u64,
        };
    }

    // Pre-filter non-finite or non-positive candidates before hub pruning so they
    // cannot occupy the sole-candidate exemption or `best_hub_fallback` slot.
    candidates.retain(|t| t.score.is_finite() && t.score > 0.0);
    if candidates.is_empty() {
        let synonym_bridges_used = filter_relevant_bridges(graph, query, &[], synonym_bridges);
        return RecognitionResult {
            kept_triples: Vec::new(),
            candidate_count,
            pruned_count: candidate_count,
            hub_pruned_count: 0,
            synonym_bridges_used,
            elapsed_ms: start.elapsed().as_millis() as u64,
        };
    }

    // Deterministic descending score ordering so top triples claim facet coverage
    // and pair slots first.
    candidates.sort_by(compare_scored_triples);

    let avg_node_degree =
        if graph.stats.avg_node_degree.is_finite() && graph.stats.avg_node_degree >= 0.0 {
            graph.stats.avg_node_degree
        } else {
            0.0
        };
    let hub_deg_threshold = (avg_node_degree * HUB_DEGREE_MULTIPLIER).max(MIN_HUB_DEGREE_THRESHOLD);

    let phrase_degrees: HashMap<&str, usize> = graph
        .phrases
        .iter()
        .map(|p| (p.id.as_str(), p.degree))
        .collect();

    // 1. Hub-Noise Rejection (preserve the sole candidate if only one exists, or
    //    fall back to the single highest-scoring candidate if all would be pruned).
    let mut after_hub: Vec<ScoredHippoTriple> = Vec::with_capacity(candidates.len());
    let mut hub_pruned_count: usize = 0;
    let mut best_hub_fallback: Option<ScoredHippoTriple> = None;

    if candidates.len() == 1 {
        after_hub = candidates;
    } else {
        for triple in candidates {
            let endpoint_deg = effective_endpoint_degree(&triple, &phrase_degrees);
            let is_hub_noise = triple.matched_terms.len() <= 1
                && !is_high_intent_causal_runtime(&triple)
                && endpoint_deg > hub_deg_threshold;

            if is_hub_noise {
                hub_pruned_count += 1;
                if best_hub_fallback.is_none() {
                    best_hub_fallback = Some(triple);
                }
            } else {
                after_hub.push(triple);
            }
        }

        if after_hub.is_empty() {
            if let Some(fallback) = best_hub_fallback {
                hub_pruned_count = hub_pruned_count.saturating_sub(1);
                after_hub.push(fallback);
            }
        }
    }

    // 2. Relative Relevance Cutoff (0.28 * top_score) with Facet-Coverage Diversity
    //    + Redundant (subject_id, object_id) Pair Deduplication (max 2 per pair).
    let top_score = after_hub
        .first()
        .map(|t| t.score)
        .filter(|s| s.is_finite() && *s > 0.0)
        .unwrap_or(0.0);
    let relevance_cutoff = top_score * RELATIVE_RELEVANCE_RATIO;

    let mut covered_terms: HashSet<String> = HashSet::new();
    let mut pair_counts: HashMap<(String, String), usize> = HashMap::new();
    let mut kept_triples: Vec<ScoredHippoTriple> = Vec::with_capacity(after_hub.len());

    for triple in after_hub {
        if !triple.score.is_finite() || triple.score <= 0.0 {
            continue;
        }

        let pair_key = (triple.subject_id.clone(), triple.object_id.clone());
        if pair_counts.get(&pair_key).copied().unwrap_or(0) >= MAX_TRIPLES_PER_PAIR {
            continue;
        }

        let norm_terms: Vec<String> = triple
            .matched_terms
            .iter()
            .map(|t| normalize_key(t))
            .filter(|t| !t.is_empty())
            .collect();
        let covers_new_term = norm_terms.iter().any(|t| !covered_terms.contains(t));

        if triple.score >= relevance_cutoff || covers_new_term {
            *pair_counts.entry(pair_key).or_insert(0) += 1;
            for term in norm_terms {
                covered_terms.insert(term);
            }
            kept_triples.push(triple);
        }
    }

    // 3. Deterministic sort (`score.total_cmp` desc, then `triple_id` asc) and cap.
    kept_triples.sort_by(compare_scored_triples);
    kept_triples.truncate(effective_max_keep);

    // 4. Filter synonym bridges to those relevant to kept triples or top query phrases.
    let synonym_bridges_used = filter_relevant_bridges(graph, query, &kept_triples, synonym_bridges);

    let pruned_count = candidate_count.saturating_sub(kept_triples.len());

    RecognitionResult {
        kept_triples,
        candidate_count,
        pruned_count,
        hub_pruned_count,
        synonym_bridges_used,
        elapsed_ms: start.elapsed().as_millis() as u64,
    }
}

fn compare_scored_triples(a: &ScoredHippoTriple, b: &ScoredHippoTriple) -> Ordering {
    let score_a = if a.score.is_finite() {
        a.score
    } else {
        f64::NEG_INFINITY
    };
    let score_b = if b.score.is_finite() {
        b.score
    } else {
        f64::NEG_INFINITY
    };
    score_b
        .total_cmp(&score_a)
        .then_with(|| a.triple_id.cmp(&b.triple_id))
}

fn effective_endpoint_degree(
    triple: &ScoredHippoTriple,
    phrase_degrees: &HashMap<&str, usize>,
) -> f64 {
    if triple.avg_endpoint_degree.is_finite() && triple.avg_endpoint_degree > 0.0 {
        return triple.avg_endpoint_degree;
    }
    let s_deg = phrase_degrees
        .get(triple.subject_id.as_str())
        .copied()
        .unwrap_or(0);
    let o_deg = phrase_degrees
        .get(triple.object_id.as_str())
        .copied()
        .unwrap_or(0);
    (s_deg + o_deg) as f64 / 2.0
}

fn is_high_intent_causal_runtime(triple: &ScoredHippoTriple) -> bool {
    let family = triple.relation_family.trim().to_ascii_lowercase();
    if matches!(family.as_str(), "causal" | "runtime_stack") {
        return true;
    }
    if !family.is_empty() {
        return false;
    }
    matches!(
        triple.predicate.trim().to_ascii_uppercase().as_str(),
        "MIGRATED_TO"
            | "MIGRATED_FROM"
            | "REPLACED_BY"
            | "REPLACES"
            | "REPLACED"
            | "SUPERSEDES"
            | "SUPERSEDED_BY"
            | "DECIDED"
            | "DECIDED_TO_USE"
            | "CHOSE"
            | "CAUSED"
            | "CAUSES"
            | "CAUSED_BY"
            | "FIXED"
            | "FIXES"
            | "FIXED_BY"
            | "DEPRECATED"
            | "DEPRECATED_BY"
            | "LED_TO"
            | "RESULTED_IN"
            | "TRIGGERED"
            | "RESOLVED"
            | "USES"
            | "BUILT_WITH"
            | "RUNS_ON"
            | "DEPLOYED_ON"
            | "DEPLOYED_TO"
            | "HOSTED_ON"
            | "POWERED_BY"
            | "BACKED_BY"
            | "STORED_IN"
            | "SERVED_BY"
            | "WRITTEN_IN"
    )
}

fn normalize_key(raw: &str) -> String {
    let stripped = raw.trim().strip_prefix("phrase:").unwrap_or(raw.trim());
    let canonical = canonicalize_phrase(stripped);
    if !canonical.is_empty() {
        canonical
    } else {
        stripped.to_ascii_lowercase()
    }
}

fn insert_normalized_variants(set: &mut HashSet<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    let lowered = trimmed.to_ascii_lowercase();
    let stripped = lowered.strip_prefix("phrase:").unwrap_or(&lowered);
    if !stripped.is_empty() {
        set.insert(stripped.to_string());
    }
    let canonical = canonicalize_phrase(stripped);
    if !canonical.is_empty() {
        set.insert(canonical);
    }
}

fn matches_query_key(key: &str, query_terms: &HashSet<String>, query_lower: &str) -> bool {
    if key.is_empty() {
        return false;
    }
    if query_terms.contains(key) {
        return true;
    }
    !key.is_ascii() && key.chars().count() >= 2 && query_lower.contains(key)
}

fn collect_top_query_phrase_keys(graph: &HippoDualGraph, query: &str) -> HashSet<String> {
    let mut query_terms: HashSet<String> = HashSet::new();
    for tok in tokenize(query) {
        insert_normalized_variants(&mut query_terms, &tok);
    }
    for word in query.split_whitespace() {
        insert_normalized_variants(&mut query_terms, word);
    }
    let query_lower = query.to_lowercase();

    let mut matched_phrases: Vec<(f64, &str, &str)> = Vec::new();
    for phrase in &graph.phrases {
        let canon = normalize_key(&phrase.canonical);
        let surface_norm = normalize_key(&phrase.surface);
        let direct_match = matches_query_key(&canon, &query_terms, &query_lower)
            || matches_query_key(&surface_norm, &query_terms, &query_lower)
            || phrase.aliases.iter().any(|alias| {
                let a = normalize_key(alias);
                matches_query_key(&a, &query_terms, &query_lower)
            });

        if direct_match {
            let idf = if phrase.idf_weight.is_finite() {
                phrase.idf_weight
            } else {
                0.0
            };
            matched_phrases.push((idf, phrase.id.as_str(), phrase.canonical.as_str()));
        }
    }

    matched_phrases.sort_by(|a, b| b.0.total_cmp(&a.0).then_with(|| a.1.cmp(b.1)));
    matched_phrases.truncate(MAX_TOP_QUERY_PHRASES);

    let mut top_keys: HashSet<String> = HashSet::new();
    for (_, id, canonical) in matched_phrases {
        insert_normalized_variants(&mut top_keys, id);
        insert_normalized_variants(&mut top_keys, canonical);
    }
    top_keys
}

fn filter_relevant_bridges(
    graph: &HippoDualGraph,
    query: &str,
    kept_triples: &[ScoredHippoTriple],
    synonym_bridges: Vec<HippoSynonymBridge>,
) -> Vec<HippoSynonymBridge> {
    if synonym_bridges.is_empty() {
        return Vec::new();
    }

    let mut kept_keys: HashSet<String> = HashSet::new();
    for triple in kept_triples {
        insert_normalized_variants(&mut kept_keys, &triple.subject_id);
        insert_normalized_variants(&mut kept_keys, &triple.subject);
        insert_normalized_variants(&mut kept_keys, &triple.object_id);
        insert_normalized_variants(&mut kept_keys, &triple.object);
        for term in &triple.matched_terms {
            insert_normalized_variants(&mut kept_keys, term);
        }
    }

    let top_query_keys = collect_top_query_phrase_keys(graph, query);

    let mut ranked: Vec<(u8, HippoSynonymBridge)> = Vec::new();
    for bridge in synonym_bridges {
        if !bridge.similarity.is_finite() || bridge.similarity <= 0.0 {
            continue;
        }
        let from_key = normalize_key(&bridge.from_phrase);
        let to_key = normalize_key(&bridge.to_phrase);
        if from_key.is_empty() || to_key.is_empty() {
            continue;
        }

        let touches_kept = kept_keys.contains(&from_key) || kept_keys.contains(&to_key);
        let touches_top_query =
            top_query_keys.contains(&from_key) || top_query_keys.contains(&to_key);

        if touches_kept {
            ranked.push((0, bridge));
        } else if touches_top_query {
            ranked.push((1, bridge));
        }
    }

    ranked.sort_by(|(tier_a, a), (tier_b, b)| {
        let sim_a = if a.similarity.is_finite() {
            a.similarity
        } else {
            f64::NEG_INFINITY
        };
        let sim_b = if b.similarity.is_finite() {
            b.similarity
        } else {
            f64::NEG_INFINITY
        };
        tier_a
            .cmp(tier_b)
            .then_with(|| sim_b.total_cmp(&sim_a))
            .then_with(|| a.from_phrase.cmp(&b.from_phrase))
            .then_with(|| a.to_phrase.cmp(&b.to_phrase))
            .then_with(|| a.reason.cmp(&b.reason))
    });

    let mut seen: HashSet<(String, String, String)> = HashSet::new();
    let mut kept_bridges: Vec<HippoSynonymBridge> =
        Vec::with_capacity(ranked.len().min(MAX_SYNONYM_BRIDGES_USED));
    for (_, bridge) in ranked {
        let dedup_key = (
            normalize_key(&bridge.from_phrase),
            normalize_key(&bridge.to_phrase),
            bridge.reason.clone(),
        );
        if seen.insert(dedup_key) {
            kept_bridges.push(bridge);
            if kept_bridges.len() >= MAX_SYNONYM_BRIDGES_USED {
                break;
            }
        }
    }

    kept_bridges
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::adjacency::build_hippo_adjacency;
    use crate::graphrag::hippo::builder::compute_dual_graph_stats;
    use crate::graphrag::hippo::types::{
        HippoContainmentEdge, HippoPassageNode, HippoPhraseNode, HippoTriple,
        HIPPO_DUAL_GRAPH_VERSION,
    };

    fn make_phrase(canonical: &str, surface: &str, idf_weight: f64, degree: usize) -> HippoPhraseNode {
        HippoPhraseNode {
            id: format!("phrase:{canonical}"),
            surface: surface.to_string(),
            canonical: canonical.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 1,
            idf_weight,
            namespaces: vec!["default".to_string()],
            passage_ids: Vec::new(),
            degree,
        }
    }

    fn make_passage(id: &str, tokens: &[&str], phrase_ids: &[&str]) -> HippoPassageNode {
        HippoPassageNode {
            id: format!("passage:{id}"),
            chunk_id: id.to_string(),
            doc_id: format!("doc:{id}"),
            doc_title: format!("Doc {id}"),
            source_path: None,
            namespace: "default".to_string(),
            preview: tokens.join(" "),
            tokens: tokens.iter().map(|t| (*t).to_string()).collect(),
            token_count: tokens.len(),
            timestamp: None,
            phrase_ids: phrase_ids.iter().map(|p| (*p).to_string()).collect(),
            is_superseded: false,
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn make_scored(
        id: &str,
        subject: &str,
        predicate: &str,
        object: &str,
        relation_family: &str,
        score: f64,
        matched_terms: &[&str],
        avg_endpoint_degree: f64,
    ) -> ScoredHippoTriple {
        ScoredHippoTriple {
            triple_id: id.to_string(),
            subject_id: format!("phrase:{}", subject.to_ascii_lowercase()),
            subject: subject.to_string(),
            predicate: predicate.to_string(),
            object_id: format!("phrase:{}", object.to_ascii_lowercase()),
            object: object.to_string(),
            passage_id: format!("passage:{id}"),
            namespace: "default".to_string(),
            temporal_status: "active".to_string(),
            relation_family: relation_family.to_string(),
            score,
            matched_terms: matched_terms.iter().map(|t| (*t).to_string()).collect(),
            via_synonym: false,
            avg_endpoint_degree,
        }
    }

    #[test]
    fn test_empty_graph_and_empty_query_return_cleanly() {
        let empty = HippoDualGraph::default();
        let res = filter_recognition_memory(&empty, "phoenix postgres", 12);
        assert!(res.kept_triples.is_empty());
        assert_eq!(res.candidate_count, 0);
        assert_eq!(res.pruned_count, 0);
        assert_eq!(res.hub_pruned_count, 0);
        assert!(res.synonym_bridges_used.is_empty());

        let mut graph = HippoDualGraph::default();
        graph.triples.push(HippoTriple {
            id: "triple:0001".to_string(),
            subject_id: "phrase:phoenix".to_string(),
            subject: "Phoenix".to_string(),
            predicate: "USES".to_string(),
            object_id: "phrase:postgres".to_string(),
            object: "Postgres".to_string(),
            passage_id: "passage:c1".to_string(),
            chunk_id: "c1".to_string(),
            doc_id: "d1".to_string(),
            namespace: "default".to_string(),
            confidence: 0.9,
            relation_family: "runtime_stack".to_string(),
            temporal_status: "active".to_string(),
            valid_from: None,
            valid_until: None,
        });
        let blank_res = filter_recognition_memory(&graph, "   \t\n ", 12);
        assert!(blank_res.kept_triples.is_empty());
        assert_eq!(blank_res.candidate_count, 0);
        assert_eq!(blank_res.pruned_count, 0);
        assert_eq!(blank_res.hub_pruned_count, 0);
    }

    #[test]
    fn test_off_topic_hub_triples_are_pruned_end_to_end_and_sole_candidate_survives() {
        // Build a dual-graph where `phrase:system` is a high-degree hub (> 28 edges)
        // while `phrase:phoenix` and `phrase:postgres` are specific low-degree nodes.
        let mut phrases = vec![
            make_phrase("system", "System", 1.05, 0),
            make_phrase("phoenix", "Phoenix", 4.2, 0),
            make_phrase("postgres", "Postgres", 4.0, 0),
        ];
        let mut passages = vec![
            make_passage(
                "p_good",
                &["phoenix", "migrated", "postgres"],
                &["phrase:phoenix", "phrase:postgres"],
            ),
            make_passage("p_hub", &["system", "phoenix"], &["phrase:system", "phrase:phoenix"]),
        ];
        let mut containment_edges = vec![
            HippoContainmentEdge {
                phrase_id: "phrase:phoenix".to_string(),
                passage_id: "passage:p_good".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: true,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:postgres".to_string(),
                passage_id: "passage:p_good".to_string(),
                weight: 2.0,
                mentions: 1,
                in_title: false,
            },
            HippoContainmentEdge {
                phrase_id: "phrase:system".to_string(),
                passage_id: "passage:p_hub".to_string(),
                weight: 1.0,
                mentions: 1,
                in_title: false,
            },
        ];

        for i in 0..28 {
            let cid = format!("noise_{i}");
            let pid = format!("passage:{cid}");
            passages.push(make_passage(&cid, &["system", "log"], &["phrase:system"]));
            containment_edges.push(HippoContainmentEdge {
                phrase_id: "phrase:system".to_string(),
                passage_id: pid,
                weight: 1.0,
                mentions: 1,
                in_title: false,
            });
        }

        let triples = vec![
            HippoTriple {
                id: "triple:good".to_string(),
                subject_id: "phrase:phoenix".to_string(),
                subject: "Phoenix".to_string(),
                predicate: "MIGRATED_TO".to_string(),
                object_id: "phrase:postgres".to_string(),
                object: "Postgres".to_string(),
                passage_id: "passage:p_good".to_string(),
                chunk_id: "p_good".to_string(),
                doc_id: "doc:p_good".to_string(),
                namespace: "default".to_string(),
                confidence: 0.95,
                relation_family: "causal".to_string(),
                temporal_status: "active".to_string(),
                valid_from: None,
                valid_until: None,
            },
            HippoTriple {
                id: "triple:hub_noise".to_string(),
                subject_id: "phrase:system".to_string(),
                subject: "System".to_string(),
                predicate: "MENTIONS".to_string(),
                object_id: "phrase:phoenix".to_string(),
                object: "Phoenix".to_string(),
                passage_id: "passage:p_hub".to_string(),
                chunk_id: "p_hub".to_string(),
                doc_id: "doc:p_hub".to_string(),
                namespace: "default".to_string(),
                confidence: 0.70,
                relation_family: "factual".to_string(),
                temporal_status: "active".to_string(),
                valid_from: None,
                valid_until: None,
            },
        ];

        let adjacency = build_hippo_adjacency(&mut phrases, &passages, &triples, &[], &containment_edges);
        let mut graph = HippoDualGraph {
            version: HIPPO_DUAL_GRAPH_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            phrases,
            passages,
            triples,
            synonym_edges: Vec::new(),
            containment_edges,
            adjacency,
            stats: Default::default(),
        };
        graph.stats = compute_dual_graph_stats(&graph, 1);

        let res = filter_recognition_memory(&graph, "phoenix postgres", 8);
        assert!(res.hub_pruned_count > 0, "off-topic hub triple should be pruned");
        assert!(res.kept_triples.iter().any(|t| t.triple_id == "triple:good"));
        assert!(!res.kept_triples.iter().any(|t| t.triple_id == "triple:hub_noise"));
        assert_eq!(res.candidate_count, res.kept_triples.len() + res.pruned_count);

        // Sole hub candidate must survive instead of being pruned away.
        let sole_hub = vec![make_scored(
            "triple:only_hub",
            "System",
            "MENTIONS",
            "Phoenix",
            "factual",
            1.5,
            &["phoenix"],
            25.0,
        )];
        let sole_res =
            apply_recognition_filter(&graph, "phoenix", sole_hub, Vec::new(), 8, Instant::now());
        assert_eq!(sole_res.hub_pruned_count, 0);
        assert_eq!(sole_res.kept_triples.len(), 1);
        assert_eq!(sole_res.kept_triples[0].triple_id, "triple:only_hub");
    }

    #[test]
    fn test_multi_facet_bridge_triple_survives_via_coverage_diversity() {
        let mut graph = HippoDualGraph::default();
        graph.stats.avg_node_degree = 3.0; // hub threshold = 12.0

        let candidates = vec![
            make_scored(
                "triple:top",
                "Phoenix",
                "MIGRATED_TO",
                "Postgres",
                "causal",
                10.0,
                &["phoenix", "postgres"],
                4.0,
            ),
            // Below 0.28 * 10.0 = 2.8, redundant (only covers already-covered "phoenix") -> pruned.
            make_scored(
                "triple:weak_redundant",
                "Phoenix",
                "RELATED_TO",
                "Archive",
                "factual",
                2.0,
                &["phoenix"],
                3.0,
            ),
            // Below 0.28 * 10.0 = 2.8, but covers uncovered facet "qdrant" -> survives!
            make_scored(
                "triple:facet_bridge",
                "Postgres",
                "INTEGRATES_WITH",
                "Qdrant",
                "runtime_stack",
                1.6,
                &["qdrant"],
                3.5,
            ),
            // High-intent causal triple on a hub node still survives hub pruning.
            make_scored(
                "triple:causal_hub",
                "System",
                "DECIDED_TO_USE",
                "Postgres",
                "causal",
                4.5,
                &["postgres"],
                30.0,
            ),
        ];

        let res = apply_recognition_filter(
            &graph,
            "phoenix postgres qdrant",
            candidates,
            Vec::new(),
            8,
            Instant::now(),
        );

        let kept_ids: Vec<&str> = res.kept_triples.iter().map(|t| t.triple_id.as_str()).collect();
        assert_eq!(
            kept_ids,
            vec!["triple:top", "triple:causal_hub", "triple:facet_bridge"]
        );
        assert_eq!(res.hub_pruned_count, 0);
        assert_eq!(res.pruned_count, 1);
    }

    #[test]
    fn test_pair_deduplication_ordering_and_synonym_bridge_filtering() {
        let mut graph = HippoDualGraph::default();
        graph.stats.avg_node_degree = 2.0;
        graph.phrases = vec![
            make_phrase("phoenix", "Phoenix", 4.5, 2),
            make_phrase("postgres", "Postgres", 4.0, 2),
        ];

        // Three triples share the exact same (subject_id, object_id) pair; only top 2 survive.
        // The 3rd triple carries facet "backup" — because it is deduplicated, it must NOT
        // prevent `triple:other_backup` from surviving via facet-coverage diversity.
        let candidates = vec![
            make_scored("triple:b", "Phoenix", "USES", "Postgres", "runtime_stack", 8.0, &["phoenix"], 2.0),
            make_scored("triple:a", "Phoenix", "RUNS_ON", "Postgres", "runtime_stack", 8.0, &["phoenix"], 2.0),
            make_scored(
                "triple:c_dup",
                "Phoenix",
                "STORED_IN",
                "Postgres",
                "runtime_stack",
                7.5,
                &["phoenix", "backup"],
                2.0,
            ),
            make_scored(
                "triple:other_backup",
                "Postgres",
                "REQUIRES",
                "WalG",
                "dependency",
                1.2,
                &["backup"],
                2.0,
            ),
        ];

        let mut bridges = vec![
            HippoSynonymBridge {
                from_phrase: "ฐานข้อมูล".to_string(),
                to_phrase: "postgres".to_string(),
                similarity: 0.95,
                reason: "lexicon_bilingual".to_string(),
            },
            HippoSynonymBridge {
                from_phrase: "unrelated_a".to_string(),
                to_phrase: "unrelated_b".to_string(),
                similarity: 0.99,
                reason: "char_ngram".to_string(),
            },
        ];
        // Add 20 extra relevant bridges to verify the 16-bridge cap.
        for i in 0..20 {
            bridges.push(HippoSynonymBridge {
                from_phrase: format!("alias_{i:02}"),
                to_phrase: "phoenix".to_string(),
                similarity: 0.80 - (i as f64) * 0.01,
                reason: "char_ngram".to_string(),
            });
        }

        let res = apply_recognition_filter(
            &graph,
            "phoenix postgres backup",
            candidates,
            bridges,
            10,
            Instant::now(),
        );

        let kept_ids: Vec<&str> = res.kept_triples.iter().map(|t| t.triple_id.as_str()).collect();
        // Tie between triple:a and triple:b at score 8.0 breaks deterministically by triple_id asc.
        assert_eq!(kept_ids, vec!["triple:a", "triple:b", "triple:other_backup"]);
        assert_eq!(res.candidate_count, 4);
        assert_eq!(res.pruned_count, 1);

        assert_eq!(res.synonym_bridges_used.len(), MAX_SYNONYM_BRIDGES_USED);
        assert_eq!(res.synonym_bridges_used[0].from_phrase, "ฐานข้อมูล");
        assert!(res
            .synonym_bridges_used
            .iter()
            .all(|b| b.from_phrase != "unrelated_a"));
    }
}
