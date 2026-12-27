//! Dentate-Gyrus Pattern Separation Engine (Phase 43).
//!
//! Suppresses high-degree generic hub phrases during dual-graph Personalized
//! PageRank (GABAergic-style inhibitory hub masking) while preserving explicit
//! rare query anchors, and greedily orthogonalizes ranked passage hits so
//! near-duplicate or single-document chunks do not crowd out distinct evidence.

use std::collections::{BTreeMap, HashMap, HashSet};

use crate::rag::tokenizer::tokenize;

use super::adjacency::degree_of;
use super::conductance_types::{InhibitedHubPhrase, PatternSeparationConfig};
use super::phrase_index::canonicalize_phrase;
use super::query_types::HippoRetrievalHit;
use super::types::{HippoDualGraph, HippoPassageNode, HippoPhraseNode};

/// Multiplier applied to `graph.stats.avg_node_degree` for adaptive hub detection.
const HUB_THRESHOLD_MULTIPLIER: f64 = 2.5;

/// Lower and upper bounds for hub conductance suppression factors.
const MIN_CONDUCTANCE_FACTOR: f64 = 0.12;
const MAX_CONDUCTANCE_FACTOR: f64 = 0.95;

/// Maximum number of top inhibited hubs returned in diagnostic reports.
const MAX_REPORTED_INHIBITED_HUBS: usize = 16;

/// Fallback Jaccard threshold if a caller supplies `NaN` or non-finite values.
const DEFAULT_NEAR_DUPLICATE_JACCARD: f64 = 0.72;

/// Scale factor for deterministic 6-decimal rounding.
const ROUND_SCALE: f64 = 1_000_000.0;

/// Computes GABAergic-style inhibitory conductance multipliers for high-degree
/// generic hub phrases in `graph`, preserving explicit rare query anchors.
///
/// Returns `(inhibition_map, top_inhibited_hubs, threshold)` where:
/// - `inhibition_map` maps every inhibited `phrase.id` to its 6-decimal rounded
///   conductance factor in `[0.12, 0.95]`.
/// - `top_inhibited_hubs` lists up to `16` most strongly inhibited hubs sorted
///   by `conductance_factor` ascending, then `phrase_id` ascending.
/// - `threshold` is the adaptive hub degree threshold used.
pub fn compute_hub_inhibition_map(
    graph: &HippoDualGraph,
    query: &str,
    cfg: &PatternSeparationConfig,
) -> (BTreeMap<String, f64>, Vec<InhibitedHubPhrase>, usize) {
    if !cfg.enabled
        || !cfg.hub_inhibition_strength.is_finite()
        || cfg.hub_inhibition_strength <= 0.0
        || graph.phrases.is_empty()
    {
        return (BTreeMap::new(), Vec::new(), cfg.min_hub_degree);
    }

    let avg_degree =
        if graph.stats.avg_node_degree.is_finite() && graph.stats.avg_node_degree > 0.0 {
            graph.stats.avg_node_degree
        } else {
            0.0
        };
    let threshold =
        ((avg_degree * HUB_THRESHOLD_MULTIPLIER).ceil() as usize).max(cfg.min_hub_degree);
    let denom = threshold.max(1) as f64;

    let rare_doc_freq_cap = (graph.passages.len() / 2).max(1);
    let query_canonical = canonicalize_phrase(query);
    let query_tokens = collect_query_tokens(query);

    let mut inhibition_map: BTreeMap<String, f64> = BTreeMap::new();
    let mut inhibited_hubs: Vec<InhibitedHubPhrase> = Vec::new();

    for phrase in &graph.phrases {
        if phrase.id.is_empty() {
            continue;
        }
        let deg = phrase.degree.max(degree_of(&graph.adjacency, &phrase.id));
        if deg < threshold {
            continue;
        }
        if is_direct_rare_query_anchor(phrase, &query_canonical, &query_tokens, rare_doc_freq_cap) {
            continue;
        }

        let excess = (deg as f64 / denom).ln_1p();
        let raw_factor = 1.0 / (1.0 + cfg.hub_inhibition_strength * excess);
        let factor = round6(raw_factor.clamp(MIN_CONDUCTANCE_FACTOR, MAX_CONDUCTANCE_FACTOR));

        inhibition_map.insert(phrase.id.clone(), factor);
        inhibited_hubs.push(InhibitedHubPhrase {
            phrase_id: phrase.id.clone(),
            surface: phrase.surface.clone(),
            degree: deg,
            conductance_factor: factor,
        });
    }

    inhibited_hubs.sort_by(|a, b| {
        a.conductance_factor
            .total_cmp(&b.conductance_factor)
            .then_with(|| a.phrase_id.cmp(&b.phrase_id))
    });
    inhibited_hubs.truncate(MAX_REPORTED_INHIBITED_HUBS);

    (inhibition_map, inhibited_hubs, threshold)
}

/// Greedily orthogonalizes ranked retrieval hits to suppress per-document
/// crowding and near-duplicate passages while backfilling from deferred
/// candidates when fewer than `top_k` primary orthogonal hits exist.
///
/// Returns `(selected_hits, orthogonalized_count)` with `rank` re-numbered
/// `1..=selected_hits.len()`.
pub fn orthogonalize_ranked_hits(
    mut hits: Vec<HippoRetrievalHit>,
    passages_by_id: &HashMap<&str, &HippoPassageNode>,
    top_k: usize,
    cfg: &PatternSeparationConfig,
) -> (Vec<HippoRetrievalHit>, usize) {
    if top_k == 0 || hits.is_empty() {
        return (Vec::new(), 0);
    }

    if !cfg.enabled {
        hits.truncate(top_k);
        renumber_ranks(&mut hits);
        return (hits, 0);
    }

    let dup_threshold = if cfg.near_duplicate_jaccard.is_finite() {
        cfg.near_duplicate_jaccard
    } else {
        DEFAULT_NEAR_DUPLICATE_JACCARD
    };

    let mut selected: Vec<HippoRetrievalHit> = Vec::with_capacity(top_k.min(hits.len()));
    let mut selected_tokens: Vec<HashSet<String>> = Vec::with_capacity(top_k.min(hits.len()));
    let mut overflow: Vec<HippoRetrievalHit> = Vec::new();
    let mut per_doc_count: HashMap<String, usize> = HashMap::new();
    let mut orthogonalized_count: usize = 0;

    for hit in hits {
        if selected.len() >= top_k {
            break;
        }

        let doc_capped = cfg.max_passages_per_doc > 0
            && !hit.doc_id.is_empty()
            && per_doc_count.get(&hit.doc_id).copied().unwrap_or(0) >= cfg.max_passages_per_doc;

        let cand_tokens = if doc_capped {
            HashSet::new()
        } else {
            hit_token_set(&hit, passages_by_id)
        };

        let is_near_dup = !doc_capped
            && selected_tokens.iter().any(|existing| {
                let jaccard = token_jaccard(&cand_tokens, existing);
                jaccard > 0.0 && jaccard >= dup_threshold
            });

        if doc_capped || is_near_dup {
            orthogonalized_count += 1;
            overflow.push(hit);
        } else {
            if !hit.doc_id.is_empty() {
                *per_doc_count.entry(hit.doc_id.clone()).or_insert(0) += 1;
            }
            selected_tokens.push(cand_tokens);
            selected.push(hit);
        }
    }

    if selected.len() < top_k {
        let remaining = top_k - selected.len();
        selected.extend(overflow.into_iter().take(remaining));
    }

    renumber_ranks(&mut selected);
    (selected, orthogonalized_count)
}

fn collect_query_tokens(query: &str) -> HashSet<String> {
    let mut tokens = HashSet::new();
    let trimmed = query.trim();
    if trimmed.is_empty() {
        return tokens;
    }
    for tok in tokenize(trimmed) {
        if !tok.is_empty() {
            tokens.insert(tok);
        }
    }
    for seg in trimmed.split_whitespace() {
        let canon = canonicalize_phrase(seg);
        if !canon.is_empty() {
            tokens.insert(canon);
        }
    }
    tokens
}

fn is_direct_rare_query_anchor(
    phrase: &HippoPhraseNode,
    query_canonical: &str,
    query_tokens: &HashSet<String>,
    rare_doc_freq_cap: usize,
) -> bool {
    if phrase.doc_freq > rare_doc_freq_cap {
        return false;
    }
    if query_canonical.is_empty() && query_tokens.is_empty() {
        return false;
    }

    let canonical = if phrase.canonical.trim().is_empty() {
        canonicalize_phrase(&phrase.surface)
    } else {
        canonicalize_phrase(&phrase.canonical)
    };
    if matches_query_candidate(&canonical, query_canonical, query_tokens) {
        return true;
    }

    let raw_canon = phrase.canonical.trim().to_lowercase();
    if !raw_canon.is_empty()
        && raw_canon != canonical
        && matches_query_candidate(&raw_canon, query_canonical, query_tokens)
    {
        return true;
    }

    let surface_canon = canonicalize_phrase(&phrase.surface);
    if surface_canon != canonical
        && matches_query_candidate(&surface_canon, query_canonical, query_tokens)
    {
        return true;
    }

    for alias in &phrase.aliases {
        let alias_canon = canonicalize_phrase(alias);
        if matches_query_candidate(&alias_canon, query_canonical, query_tokens) {
            return true;
        }
    }

    false
}

fn matches_query_candidate(
    cand: &str,
    query_canonical: &str,
    query_tokens: &HashSet<String>,
) -> bool {
    if cand.is_empty() {
        return false;
    }
    if (!query_canonical.is_empty() && cand == query_canonical) || query_tokens.contains(cand) {
        return true;
    }
    if !query_canonical.is_empty() && contains_phrase_boundary(query_canonical, cand) {
        return true;
    }

    let parts: Vec<&str> = cand.split_whitespace().collect();
    parts.len() >= 2 && parts.iter().all(|part| query_tokens.contains(*part))
}

fn contains_phrase_boundary(haystack: &str, needle: &str) -> bool {
    if needle.chars().count() < 2 || needle.len() > haystack.len() {
        return false;
    }
    if needle.chars().any(is_thai_char) {
        return haystack.contains(needle);
    }
    for (idx, _) in haystack.match_indices(needle) {
        let left_ok = haystack[..idx]
            .chars()
            .next_back()
            .is_none_or(|c| !c.is_alphanumeric());
        let right_ok = haystack[idx + needle.len()..]
            .chars()
            .next()
            .is_none_or(|c| !c.is_alphanumeric());
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn hit_token_set(
    hit: &HippoRetrievalHit,
    passages_by_id: &HashMap<&str, &HippoPassageNode>,
) -> HashSet<String> {
    if let Some(passage) = passages_by_id.get(hit.passage_id.as_str()) {
        if !passage.tokens.is_empty() {
            let tokens: HashSet<String> = passage
                .tokens
                .iter()
                .map(|t| t.trim().to_lowercase())
                .filter(|t| !t.is_empty())
                .collect();
            if !tokens.is_empty() {
                return tokens;
            }
        }
        if !passage.preview.trim().is_empty() {
            return tokenize(&passage.preview).into_iter().collect();
        }
    }
    if !hit.preview.trim().is_empty() {
        return tokenize(&hit.preview).into_iter().collect();
    }
    tokenize(&hit.doc_title).into_iter().collect()
}

fn token_jaccard(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let intersection = smaller.iter().filter(|tok| larger.contains(*tok)).count();
    if intersection == 0 {
        return 0.0;
    }
    let union = a.len() + b.len() - intersection;
    intersection as f64 / union as f64
}

fn renumber_ranks(hits: &mut [HippoRetrievalHit]) {
    for (idx, hit) in hits.iter_mut().enumerate() {
        hit.rank = idx + 1;
    }
}

#[inline]
fn round6(value: f64) -> f64 {
    (value * ROUND_SCALE).round() / ROUND_SCALE
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::graphrag::hippo::types::HippoDualGraphStats;

    fn make_phrase(
        id: &str,
        surface: &str,
        canonical: &str,
        doc_freq: usize,
        degree: usize,
    ) -> HippoPhraseNode {
        HippoPhraseNode {
            id: id.to_string(),
            surface: surface.to_string(),
            canonical: canonical.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq,
            idf_weight: 1.0,
            namespaces: vec!["default".to_string()],
            passage_ids: Vec::new(),
            degree,
        }
    }

    fn make_passage(id: &str, doc_id: &str, tokens: &[&str], preview: &str) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: format!("chunk-{id}"),
            doc_id: doc_id.to_string(),
            doc_title: format!("Doc {doc_id}"),
            source_path: None,
            namespace: "default".to_string(),
            preview: preview.to_string(),
            tokens: tokens.iter().map(|t| (*t).to_string()).collect(),
            token_count: tokens.len(),
            timestamp: None,
            phrase_ids: Vec::new(),
            is_superseded: false,
        }
    }

    fn make_hit(rank: usize, passage_id: &str, doc_id: &str, score: f64) -> HippoRetrievalHit {
        HippoRetrievalHit {
            rank,
            passage_id: passage_id.to_string(),
            chunk_id: format!("chunk-{passage_id}"),
            doc_id: doc_id.to_string(),
            doc_title: format!("Doc {doc_id}"),
            namespace: "default".to_string(),
            preview: String::new(),
            score,
            ppr_score: score,
            direct_passage_score: 0.0,
            phrase_bridge_score: 0.0,
            is_superseded: false,
            matched_triples: Vec::new(),
            matched_phrases: Vec::new(),
        }
    }

    #[test]
    fn high_degree_generic_hubs_are_inhibited_and_rare_query_anchors_preserved() {
        let passages: Vec<HippoPassageNode> = (0..10)
            .map(|i| make_passage(&format!("passage:p{i}"), &format!("doc-{i}"), &["x"], "x"))
            .collect();

        let graph = HippoDualGraph {
            phrases: vec![
                // High-degree generic hub (not rare, not query-specific) -> strongly inhibited.
                make_phrase("phrase:system", "System", "system", 9, 32),
                // Even if mentioned in query, high doc_freq (> 5) is NOT rare -> inhibited.
                make_phrase("phrase:architecture", "Architecture", "architecture", 8, 24),
                // Explicit rare query anchor (matches query + doc_freq 2 <= 5) -> preserved!
                make_phrase("phrase:duckdb", "DuckDB", "duckdb", 2, 20),
                // Below threshold -> untouched.
                make_phrase("phrase:sqlite", "SQLite", "sqlite", 2, 4),
            ],
            passages,
            stats: HippoDualGraphStats {
                avg_node_degree: 3.0, // ceil(3.0 * 2.5) = 8, max(min_hub_degree=8) = 8
                ..Default::default()
            },
            ..Default::default()
        };

        let cfg = PatternSeparationConfig::default();
        let (map, top_hubs, threshold) =
            compute_hub_inhibition_map(&graph, "Explain DuckDB architecture", &cfg);

        assert_eq!(threshold, 8);
        assert!(
            !map.contains_key("phrase:duckdb"),
            "explicit rare query anchor must not be inhibited"
        );
        assert!(
            !map.contains_key("phrase:sqlite"),
            "below-threshold phrase must not be inhibited"
        );

        let sys_factor = *map
            .get("phrase:system")
            .expect("generic hub 'system' should be inhibited");
        let arch_factor = *map
            .get("phrase:architecture")
            .expect("non-rare hub 'architecture' should be inhibited");
        assert!(
            sys_factor < 0.6,
            "high-degree generic hub factor should be < 0.6, got {sys_factor}"
        );
        assert!(
            arch_factor < 0.6,
            "high-degree non-rare hub factor should be < 0.6, got {arch_factor}"
        );
        assert!(sys_factor < arch_factor);
        assert_eq!(top_hubs.len(), 2);
        assert_eq!(top_hubs[0].phrase_id, "phrase:system");
        assert_eq!(top_hubs[1].phrase_id, "phrase:architecture");
    }

    #[test]
    fn disabled_or_zero_strength_returns_empty_inhibition_map() {
        let graph = HippoDualGraph {
            phrases: vec![make_phrase("phrase:hub", "Hub", "hub", 10, 40)],
            stats: HippoDualGraphStats {
                avg_node_degree: 4.0,
                ..Default::default()
            },
            ..Default::default()
        };

        let disabled = PatternSeparationConfig {
            enabled: false,
            min_hub_degree: 10,
            ..Default::default()
        };
        let (map, hubs, thresh) = compute_hub_inhibition_map(&graph, "test", &disabled);
        assert!(map.is_empty());
        assert!(hubs.is_empty());
        assert_eq!(thresh, 10);

        let zero_strength = PatternSeparationConfig {
            enabled: true,
            hub_inhibition_strength: 0.0,
            min_hub_degree: 9,
            ..Default::default()
        };
        let (map2, hubs2, thresh2) = compute_hub_inhibition_map(&graph, "test", &zero_strength);
        assert!(map2.is_empty());
        assert!(hubs2.is_empty());
        assert_eq!(thresh2, 9);
    }

    #[test]
    fn orthogonalize_defers_near_duplicates_in_favor_of_distinct_evidence() {
        let p1 = make_passage(
            "passage:1",
            "doc-a",
            &["duckdb", "vector", "columnar", "storage", "engine"],
            "DuckDB vector columnar storage engine",
        );
        // Near-duplicate of p1 (Jaccard = 4/5 = 0.80 >= 0.72), even in a different doc.
        let p2 = make_passage(
            "passage:2",
            "doc-b",
            &["duckdb", "vector", "columnar", "storage"],
            "DuckDB vector columnar storage",
        );
        // Distinct evidence passage.
        let p3 = make_passage(
            "passage:3",
            "doc-c",
            &["hipporag", "ppr", "graph", "synonymy", "bridge"],
            "HippoRAG PPR graph synonymy bridge",
        );

        let mut by_id: HashMap<&str, &HippoPassageNode> = HashMap::new();
        by_id.insert(p1.id.as_str(), &p1);
        by_id.insert(p2.id.as_str(), &p2);
        by_id.insert(p3.id.as_str(), &p3);

        let hits = vec![
            make_hit(1, "passage:1", "doc-a", 0.95),
            make_hit(2, "passage:2", "doc-b", 0.90),
            make_hit(3, "passage:3", "doc-c", 0.80),
        ];

        let cfg = PatternSeparationConfig::default();
        let (selected, ortho_count) = orthogonalize_ranked_hits(hits, &by_id, 2, &cfg);

        assert_eq!(ortho_count, 1);
        assert_eq!(selected.len(), 2);
        assert_eq!(selected[0].passage_id, "passage:1");
        assert_eq!(selected[0].rank, 1);
        assert_eq!(selected[1].passage_id, "passage:3");
        assert_eq!(selected[1].rank, 2);
    }

    #[test]
    fn orthogonalize_backfills_from_overflow_on_tiny_corpora() {
        let p1 = make_passage("passage:1", "doc-a", &["alpha", "beta", "gamma", "delta"], "p1");
        // Near-duplicate of p1 (Jaccard = 1.0) AND same doc.
        let p2 = make_passage("passage:2", "doc-a", &["alpha", "beta", "gamma", "delta"], "p2");
        // Distinct evidence.
        let p3 = make_passage("passage:3", "doc-b", &["omega", "sigma", "theta"], "p3");

        let mut by_id: HashMap<&str, &HippoPassageNode> = HashMap::new();
        by_id.insert(p1.id.as_str(), &p1);
        by_id.insert(p2.id.as_str(), &p2);
        by_id.insert(p3.id.as_str(), &p3);

        let hits = vec![
            make_hit(1, "passage:1", "doc-a", 0.95),
            make_hit(2, "passage:2", "doc-a", 0.91),
            make_hit(3, "passage:3", "doc-b", 0.70),
        ];

        let cfg = PatternSeparationConfig {
            max_passages_per_doc: 1,
            ..Default::default()
        };
        // Asking for top_k=3 on a 3-passage corpus should prioritize distinct p3 at rank 2,
        // then backfill deferred p2 at rank 3 so recall is never lost.
        let (selected, ortho_count) = orthogonalize_ranked_hits(hits, &by_id, 3, &cfg);

        assert_eq!(ortho_count, 1);
        assert_eq!(selected.len(), 3);
        assert_eq!(selected[0].passage_id, "passage:1");
        assert_eq!(selected[0].rank, 1);
        assert_eq!(selected[1].passage_id, "passage:3");
        assert_eq!(selected[1].rank, 2);
        assert_eq!(selected[2].passage_id, "passage:2");
        assert_eq!(selected[2].rank, 3);
    }
}
