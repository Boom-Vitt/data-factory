//! Direct Query-to-Passage Seed Scorer for HippoRAG v2 Dual-Graph Retrieval.
//!
//! Scores `HippoPassageNode`s directly against a user query using:
//! 1. Multilingual query tokenization (`crate::rag::tokenizer::tokenize`) augmented with
//!    1-hop `graph.synonym_edges` phrase expansion discounted at `0.65` (enabling direct
//!    cross-lingual seeding such as Thai `"ฐานข้อมูล"` -> English `"database"` passages).
//! 2. Corpus BM25-style IDF weighting with passage length normalization (`avg_len`).
//! 3. Title match bonus (`+0.35 * matched_title_idf`) and exact multi-word/code phrase bonus.
//! 4. Deterministic `[6-decimal]` normalization into `(0.0, 1.0]` capped to the top `64` passages.

use super::types::{HippoDualGraph, HippoPhraseNode};
use crate::rag::tokenizer::tokenize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

/// Discount applied to 1-hop synonym-expanded phrase tokens relative to direct query tokens.
const SYNONYM_TOKEN_DISCOUNT: f64 = 0.65;

/// Bonus multiplier applied to IDF-weighted query tokens matching `passage.doc_title`.
const TITLE_MATCH_BONUS_WEIGHT: f64 = 0.35;

/// Bonus multiplier applied when a canonical multi-word or code query substring appears
/// verbatim inside `passage.preview.to_lowercase()`.
const EXACT_PHRASE_BONUS_WEIGHT: f64 = 0.40;

/// Standard Okapi BM25 saturation and length-normalization parameters.
const BM25_K1: f64 = 1.2;
const BM25_B: f64 = 0.75;

/// Minimum BM25 IDF floor so even ubiquitous query terms retain a small positive weight.
const MIN_IDF: f64 = 0.1;

/// Maximum number of seeded passages returned for downstream dual-seeded PPR.
const MAX_SEEDED_PASSAGES: usize = 64;

/// Scale factor for deterministic 6-decimal rounding.
const ROUND_SCALE: f64 = 1_000_000.0;

/// Score `graph.passages` directly against `query` for HippoRAG v2 dual-seeded PPR.
///
/// Returns up to `64` highest-scoring `passage_id -> normalized_score` entries with
/// finite scores strictly inside `(0.0, 1.0]` (top passage = `1.0`), rounded to 6 decimal
/// places for cross-platform determinism.
pub fn score_passages_for_query(graph: &HippoDualGraph, query: &str) -> BTreeMap<String, f64> {
    let trimmed = query.trim();
    if trimmed.is_empty() || graph.passages.is_empty() {
        return BTreeMap::new();
    }

    let canonical_query = canonicalize_query(trimmed);
    let mut direct_tokens: BTreeSet<String> = BTreeSet::new();
    let mut query_weights: BTreeMap<String, f64> = BTreeMap::new();
    // Normalize per-segment token weights so an exact segment token keeps weight 1.0
    // while its Thai/subword n-gram expansion shares a bounded 0.35 budget instead of
    // outweighing English technical identifiers by 5x-10x in bilingual queries.
    for seg in trimmed.split_whitespace() {
        let seg_lower = seg.to_lowercase();
        let seg_core = seg_lower.trim_matches(|c: char| {
            !c.is_alphanumeric() && !('\u{0E00}'..='\u{0E7F}').contains(&c)
        });
        let seg_tokens: BTreeSet<String> = tokenize(seg)
            .into_iter()
            .filter(|t| !t.is_empty())
            .collect();
        if seg_tokens.is_empty() {
            continue;
        }
        let is_primary = |tok: &str| {
            tok == seg_lower.as_str() || (!seg_core.is_empty() && tok == seg_core)
        };
        let extra_count = seg_tokens
            .iter()
            .filter(|t| !is_primary(t.as_str()))
            .count();
        let extra_weight = if extra_count > 0 {
            (0.35 / extra_count as f64).min(0.35)
        } else {
            1.0
        };
        let single_token = seg_tokens.len() == 1;
        for tok in seg_tokens {
            let tok_weight = if single_token || is_primary(tok.as_str()) || extra_count == 0 {
                1.0
            } else {
                extra_weight
            };
            direct_tokens.insert(tok.clone());
            query_weights
                .entry(tok)
                .and_modify(|w| *w = w.max(tok_weight))
                .or_insert(tok_weight);
        }
    }
    if query_weights.is_empty() {
        return BTreeMap::new();
    }

    expand_query_with_synonyms(graph, &canonical_query, &direct_tokens, &mut query_weights);

    // Compute corpus document frequencies df(tok) across `graph.passages` and mean passage length.
    let corpus_n = graph.passages.len();
    let mut df_counts: BTreeMap<&str, usize> = BTreeMap::new();
    let mut total_len: f64 = 0.0;

    for passage in &graph.passages {
        let doc_len = passage.token_count.max(passage.tokens.len()).max(1) as f64;
        total_len += doc_len;

        let mut seen_in_passage: HashSet<&str> = HashSet::new();
        for tok in &passage.tokens {
            let tok_str = tok.as_str();
            if query_weights.contains_key(tok_str) && seen_in_passage.insert(tok_str) {
                *df_counts.entry(tok_str).or_insert(0) += 1;
            }
        }
    }

    let avg_len = (total_len / corpus_n as f64).max(1.0);

    let idf_by_token: BTreeMap<&str, f64> = query_weights
        .keys()
        .map(|tok| {
            let df = df_counts.get(tok.as_str()).copied().unwrap_or(0);
            (tok.as_str(), bm25_idf(corpus_n, df))
        })
        .collect();

    let direct_query_idf_sum: f64 = direct_tokens
        .iter()
        .filter_map(|tok| idf_by_token.get(tok.as_str()).copied())
        .sum();
    let check_exact_phrase = is_multiword_or_code_phrase(&canonical_query);
    let exact_phrase_bonus = EXACT_PHRASE_BONUS_WEIGHT * direct_query_idf_sum.max(1.0);

    let mut raw_scores: BTreeMap<String, f64> = BTreeMap::new();

    for passage in &graph.passages {
        if passage.id.is_empty() {
            continue;
        }

        let doc_len = passage.token_count.max(passage.tokens.len()).max(1) as f64;
        let len_norm = 1.0 - BM25_B + BM25_B * (doc_len / avg_len);

        // 1. IDF-weighted BM25 overlap against `passage.tokens` with length normalization.
        let mut tf_in_passage: BTreeMap<&str, usize> = BTreeMap::new();
        for tok in &passage.tokens {
            let tok_str = tok.as_str();
            if query_weights.contains_key(tok_str) {
                *tf_in_passage.entry(tok_str).or_insert(0) += 1;
            }
        }

        let mut score = 0.0_f64;
        for (tok, tf_count) in tf_in_passage {
            let q_weight = query_weights.get(tok).copied().unwrap_or(0.0);
            let idf = idf_by_token.get(tok).copied().unwrap_or(MIN_IDF);
            let tf = tf_count as f64;
            let tf_norm = (tf * (BM25_K1 + 1.0)) / (tf + BM25_K1 * len_norm);
            score += q_weight * idf * tf_norm;
        }

        // 2. Title match bonus (`+0.35 * matched_title_idf`).
        if !passage.doc_title.trim().is_empty() {
            let title_tokens: HashSet<String> = tokenize(&passage.doc_title).into_iter().collect();
            if !title_tokens.is_empty() {
                let mut matched_title_idf = 0.0_f64;
                for (tok, &q_weight) in &query_weights {
                    if title_tokens.contains(tok) {
                        let idf = idf_by_token.get(tok.as_str()).copied().unwrap_or(MIN_IDF);
                        matched_title_idf += q_weight * idf;
                    }
                }
                score += TITLE_MATCH_BONUS_WEIGHT * matched_title_idf;
            }
        }

        // 3. Exact multi-word/code phrase bonus against `passage.preview.to_lowercase()`.
        if check_exact_phrase && !passage.preview.is_empty() {
            let preview_lower = passage.preview.to_lowercase();
            if preview_lower.contains(&canonical_query) {
                score += exact_phrase_bonus;
            }
        }

        if score.is_finite() && score > 0.0 {
            let entry = raw_scores.entry(passage.id.clone()).or_insert(0.0);
            if score > *entry {
                *entry = score;
            }
        }
    }

    if raw_scores.is_empty() {
        return BTreeMap::new();
    }

    let max_score = raw_scores
        .values()
        .copied()
        .filter(|s| s.is_finite() && *s > 0.0)
        .fold(0.0_f64, f64::max);

    if !max_score.is_finite() || max_score <= 0.0 {
        return BTreeMap::new();
    }

    let mut ranked: Vec<(String, f64)> = raw_scores
        .into_iter()
        .filter_map(|(passage_id, raw)| {
            if !raw.is_finite() || raw <= 0.0 {
                return None;
            }
            let norm = round_6((raw / max_score).clamp(0.0, 1.0));
            if norm.is_finite() && norm > 0.0 {
                Some((passage_id, norm))
            } else {
                None
            }
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    ranked.truncate(MAX_SEEDED_PASSAGES);

    ranked.into_iter().collect()
}

fn bm25_idf(corpus_n: usize, df: usize) -> f64 {
    let n = corpus_n as f64;
    let df_clamped = df.min(corpus_n) as f64;
    (((n - df_clamped + 0.5) / (df_clamped + 0.5)) + 1.0)
        .ln()
        .max(MIN_IDF)
}

fn canonicalize_query(raw: &str) -> String {
    raw.split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
        .to_lowercase()
}

fn is_multiword_or_code_phrase(canonical_query: &str) -> bool {
    if canonical_query.chars().count() < 3 {
        return false;
    }
    canonical_query.contains(' ')
        || canonical_query.contains('_')
        || canonical_query.contains('-')
        || canonical_query.contains('/')
        || canonical_query.contains('.')
        || canonical_query.contains("::")
        || canonical_query.contains("++")
        || canonical_query.contains('#')
}

fn round_6(val: f64) -> f64 {
    ((val * ROUND_SCALE).round() / ROUND_SCALE).clamp(0.0, 1.0)
}

fn expand_query_with_synonyms(
    graph: &HippoDualGraph,
    canonical_query: &str,
    direct_tokens: &BTreeSet<String>,
    query_weights: &mut BTreeMap<String, f64>,
) {
    if graph.synonym_edges.is_empty() {
        return;
    }

    let phrase_by_id: HashMap<&str, &HippoPhraseNode> = graph
        .phrases
        .iter()
        .filter(|p| !p.id.is_empty())
        .map(|p| (p.id.as_str(), p))
        .collect();

    let mut matched_phrase_ids: HashSet<&str> = HashSet::new();

    for phrase in &graph.phrases {
        if !phrase.id.is_empty()
            && phrase_node_matches_query(phrase, canonical_query, direct_tokens)
        {
            matched_phrase_ids.insert(phrase.id.as_str());
        }
    }

    for edge in &graph.synonym_edges {
        for pid in [edge.phrase_a.as_str(), edge.phrase_b.as_str()] {
            if pid.is_empty()
                || matched_phrase_ids.contains(pid)
                || phrase_by_id.contains_key(pid)
            {
                continue;
            }
            let fallback = fallback_phrase_text(pid);
            if phrase_form_matches_query(fallback, canonical_query, direct_tokens) {
                matched_phrase_ids.insert(pid);
            }
        }
    }

    if matched_phrase_ids.is_empty() {
        return;
    }

    for edge in &graph.synonym_edges {
        if edge.phrase_a == edge.phrase_b || !edge.similarity.is_finite() || edge.similarity <= 0.0
        {
            continue;
        }
        let syn_weight = SYNONYM_TOKEN_DISCOUNT * edge.similarity.clamp(0.0, 1.0);
        if syn_weight <= 0.0 {
            continue;
        }

        let a_matched = matched_phrase_ids.contains(edge.phrase_a.as_str());
        let b_matched = matched_phrase_ids.contains(edge.phrase_b.as_str());

        if a_matched {
            add_synonym_phrase_tokens(
                edge.phrase_b.as_str(),
                &phrase_by_id,
                syn_weight,
                query_weights,
            );
        }
        if b_matched {
            add_synonym_phrase_tokens(
                edge.phrase_a.as_str(),
                &phrase_by_id,
                syn_weight,
                query_weights,
            );
        }
    }
}

fn fallback_phrase_text(phrase_id: &str) -> &str {
    phrase_id.strip_prefix("phrase:").unwrap_or(phrase_id)
}

fn phrase_node_matches_query(
    phrase: &HippoPhraseNode,
    canonical_query: &str,
    direct_tokens: &BTreeSet<String>,
) -> bool {
    if phrase_form_matches_query(&phrase.canonical, canonical_query, direct_tokens)
        || phrase_form_matches_query(&phrase.surface, canonical_query, direct_tokens)
    {
        return true;
    }
    phrase
        .aliases
        .iter()
        .any(|alias| phrase_form_matches_query(alias, canonical_query, direct_tokens))
}

fn phrase_form_matches_query(
    form: &str,
    canonical_query: &str,
    direct_tokens: &BTreeSet<String>,
) -> bool {
    let norm = canonicalize_query(form);
    if norm.is_empty() {
        return false;
    }
    if direct_tokens.contains(&norm) {
        return true;
    }
    if !norm.is_ascii() && norm.chars().count() >= 2 && canonical_query.contains(&norm) {
        return true;
    }
    if norm.contains(' ') {
        let form_tokens = tokenize(&norm);
        if !form_tokens.is_empty() && form_tokens.iter().all(|t| direct_tokens.contains(t)) {
            return true;
        }
    }
    false
}

fn add_synonym_phrase_tokens(
    phrase_id: &str,
    phrase_by_id: &HashMap<&str, &HippoPhraseNode>,
    weight: f64,
    query_weights: &mut BTreeMap<String, f64>,
) {
    if let Some(node) = phrase_by_id.get(phrase_id) {
        let mut added = false;
        if !node.canonical.trim().is_empty() {
            for tok in tokenize(&node.canonical) {
                insert_max_weight(query_weights, tok, weight);
                added = true;
            }
        }
        if !node.surface.trim().is_empty()
            && node.surface.trim().to_lowercase() != node.canonical.trim().to_lowercase()
        {
            for tok in tokenize(&node.surface) {
                insert_max_weight(query_weights, tok, weight);
                added = true;
            }
        }
        if added {
            return;
        }
    }

    let fallback = fallback_phrase_text(phrase_id);
    for tok in tokenize(fallback) {
        insert_max_weight(query_weights, tok, weight);
    }
}

fn insert_max_weight(query_weights: &mut BTreeMap<String, f64>, tok: String, weight: f64) {
    if tok.is_empty() {
        return;
    }
    let entry = query_weights.entry(tok).or_insert(0.0);
    if weight > *entry {
        *entry = weight;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use super::super::types::{HippoPassageNode, HippoSynonymEdge};

    fn make_passage(
        id: &str,
        title: &str,
        preview: &str,
        tokens: &[&str],
        token_count: usize,
    ) -> HippoPassageNode {
        HippoPassageNode {
            id: id.to_string(),
            chunk_id: id.strip_prefix("passage:").unwrap_or(id).to_string(),
            doc_id: format!("doc:{id}"),
            doc_title: title.to_string(),
            source_path: None,
            namespace: "default".to_string(),
            preview: preview.to_string(),
            tokens: tokens.iter().map(|s| (*s).to_string()).collect(),
            token_count,
            timestamp: None,
            phrase_ids: Vec::new(),
            is_superseded: false,
        }
    }

    fn make_phrase(canonical: &str) -> HippoPhraseNode {
        HippoPhraseNode {
            id: format!("phrase:{canonical}"),
            surface: canonical.to_string(),
            canonical: canonical.to_string(),
            aliases: Vec::new(),
            entity_type: "concept".to_string(),
            doc_freq: 1,
            idf_weight: 1.0,
            namespaces: vec!["default".to_string()],
            passage_ids: Vec::new(),
            degree: 1,
        }
    }

    #[test]
    fn empty_inputs_return_empty_map() {
        let empty_graph = HippoDualGraph::default();
        assert!(score_passages_for_query(&empty_graph, "database").is_empty());

        let mut graph = HippoDualGraph::default();
        graph.passages.push(make_passage(
            "passage:p1",
            "Database Guide",
            "PostgreSQL indexing",
            &["database", "postgresql", "indexing"],
            10,
        ));
        assert!(score_passages_for_query(&graph, "").is_empty());
        assert!(score_passages_for_query(&graph, "   \t\n  ").is_empty());
        assert!(score_passages_for_query(&graph, "quantum_nonexistent").is_empty());
    }

    #[test]
    fn bm25_idf_ranking_and_length_normalization() {
        let graph = HippoDualGraph {
            passages: vec![
                make_passage(
                    "passage:short_rare",
                    "Notes",
                    "rust common",
                    &["rust", "common"],
                    10,
                ),
                make_passage(
                    "passage:long_rare",
                    "Notes",
                    "rust common long text",
                    &["rust", "common", "filler"],
                    120,
                ),
                make_passage(
                    "passage:common_only_1",
                    "Notes",
                    "common alpha",
                    &["common", "alpha"],
                    10,
                ),
                make_passage(
                    "passage:common_only_2",
                    "Notes",
                    "common beta",
                    &["common", "beta"],
                    10,
                ),
            ],
            ..Default::default()
        };

        let scores = score_passages_for_query(&graph, "rust common");
        assert_eq!(scores.len(), 4);
        assert_eq!(scores["passage:short_rare"], 1.0);
        assert!(scores["passage:short_rare"] > scores["passage:long_rare"]);
        assert!(scores["passage:long_rare"] > scores["passage:common_only_1"]);
        for &v in scores.values() {
            assert!(v.is_finite() && v > 0.0 && v <= 1.0);
        }
    }

    #[test]
    fn title_boost_and_exact_phrase_bonus() {
        let title_graph = HippoDualGraph {
            passages: vec![
                make_passage(
                    "passage:title_hit",
                    "Postgres Migration Guide",
                    "Steps to migrate safely",
                    &["postgres", "migration"],
                    20,
                ),
                make_passage(
                    "passage:body_only",
                    "Weekly Engineering Notes",
                    "Steps to migrate safely",
                    &["postgres", "migration"],
                    20,
                ),
            ],
            ..Default::default()
        };

        let title_scores = score_passages_for_query(&title_graph, "postgres");
        assert_eq!(title_scores["passage:title_hit"], 1.0);
        assert!(title_scores["passage:title_hit"] > title_scores["passage:body_only"]);

        let phrase_graph = HippoDualGraph {
            passages: vec![
                make_passage(
                    "passage:exact_phrase",
                    "Architecture",
                    "We deploy a vector database for retrieval.",
                    &["vector", "database", "retrieval"],
                    20,
                ),
                make_passage(
                    "passage:scattered",
                    "Architecture",
                    "A database stores rows while a vector holds floats.",
                    &["vector", "database", "retrieval"],
                    20,
                ),
            ],
            ..Default::default()
        };

        let phrase_scores = score_passages_for_query(&phrase_graph, "vector database");
        assert_eq!(phrase_scores["passage:exact_phrase"], 1.0);
        assert!(phrase_scores["passage:exact_phrase"] > phrase_scores["passage:scattered"]);
    }

    #[test]
    fn thai_english_synonym_passage_seeding() {
        let mut graph = HippoDualGraph {
            phrases: vec![make_phrase("ฐานข้อมูล"), make_phrase("database")],
            synonym_edges: vec![HippoSynonymEdge {
                phrase_a: "phrase:database".to_string(),
                phrase_b: "phrase:ฐานข้อมูล".to_string(),
                similarity: 0.90,
                reason: "lexicon_bilingual".to_string(),
            }],
            passages: vec![
                make_passage(
                    "passage:th_direct",
                    "ระบบฐานข้อมูล",
                    "การออกแบบฐานข้อมูลหลัก",
                    &["ฐานข้อมูล", "ออกแบบ"],
                    12,
                ),
                make_passage(
                    "passage:en_synonym",
                    "Database Tuning",
                    "PostgreSQL database indexing and WAL",
                    &["database", "postgresql", "indexing"],
                    12,
                ),
                make_passage(
                    "passage:unrelated",
                    "Frontend CSS",
                    "Tailwind grid layout",
                    &["frontend", "css", "tailwind", "grid"],
                    12,
                ),
            ],
            ..Default::default()
        };

        let scores = score_passages_for_query(&graph, "ฐานข้อมูล");
        assert_eq!(scores.get("passage:th_direct").copied(), Some(1.0));
        let en_score = scores
            .get("passage:en_synonym")
            .copied()
            .expect("Thai query must directly seed English database passage via synonym edge");
        assert!(en_score > 0.0 && en_score < 1.0);
        assert!(!scores.contains_key("passage:unrelated"));

        // Even with no Thai passage present, the Thai query still seeds the English passage at 1.0.
        graph.passages.retain(|p| p.id != "passage:th_direct");
        let cross_only = score_passages_for_query(&graph, "ฐานข้อมูล");
        assert_eq!(cross_only.len(), 1);
        assert_eq!(cross_only.get("passage:en_synonym").copied(), Some(1.0));
    }

    #[test]
    fn normalization_rounding_and_top_64_cap() {
        let mut graph = HippoDualGraph::default();
        for idx in 0..80 {
            let id = format!("passage:p{idx:03}");
            let title = if idx == 79 { "Hippo" } else { "" };
            graph.passages.push(make_passage(
                &id,
                title,
                "hippo graph",
                &["hippo"],
                10,
            ));
        }

        let scores = score_passages_for_query(&graph, "hippo");
        assert_eq!(scores.len(), MAX_SEEDED_PASSAGES);
        assert_eq!(scores.get("passage:p079").copied(), Some(1.0));
        assert!(scores.contains_key("passage:p000"));
        assert!(scores.contains_key("passage:p062"));
        assert!(!scores.contains_key("passage:p063"));

        for &val in scores.values() {
            assert!(val.is_finite() && val > 0.0 && val <= 1.0);
            let scaled = val * ROUND_SCALE;
            assert!((scaled - scaled.round()).abs() < 1e-9);
        }
    }
}
