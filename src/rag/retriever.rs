//! Hybrid Fusion Retriever combining BM25 lexical search and dense/local vector
//! search via Weighted Reciprocal Rank Fusion (RRF), metadata filtering, exact
//! phrase/title/identifier bonus, optional temporal recency boost, Maximal
//! Marginal Relevance (MMR) diversity selection, adjacent sibling chunk
//! stitching, automatic query intent classification with adaptive RRF alpha
//! tuning, and UI score explanations.

use crate::brain::types::{
    BrainChunk, BrainDocKind, RagHit, RagQueryRequest, RagQueryResponse, RetrievalMode,
};
use crate::rag::bm25::{extract_best_snippet, Bm25Index};
use crate::rag::packer::pack_hits;
use crate::rag::vector::{cosine_similarity, VectorIndex};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const RRF_K: f64 = 60.0;
const DEFAULT_RRF_ALPHA: f64 = 0.5;
const DEFAULT_MMR_LAMBDA: f64 = 0.75;
const MAX_TOP_K: usize = 200;
const MAX_EXTRACTED_PHRASES: usize = 16;
const MAX_EXTRACTED_IDENTIFIERS: usize = 16;
const RECENCY_HALF_LIFE_DAYS: f64 = 60.0;
const WEIGHT_RRF_WITH_RECENCY: f64 = 0.80;
const WEIGHT_RRF_NO_RECENCY: f64 = 0.88;
const WEIGHT_TITLE_MATCH: f64 = 0.07;
const WEIGHT_TEXT_EXACT_MATCH: f64 = 0.05;
const WEIGHT_QUOTED_PHRASE_BOOST: f64 = 0.12;
const WEIGHT_IDENTIFIER_BOOST: f64 = 0.14;
const IDENTIFIER_CASE_INSENSITIVE_FACTOR: f64 = 0.75;
const WEIGHT_RECENCY: f64 = 0.08;
const WEIGHT_CROSSLINGUAL_BONUS: f64 = 0.08;
const MAX_STITCHED_TOKENS: usize = 900;
const BM25_NORM_PIVOT: f64 = 3.0;
const DOMINANT_SIGNAL_RATIO: f64 = 0.5;
const SIGNAL_EPSILON: f64 = 1e-9;
const IGNORABLE_ZWSP: [char; 2] = ['\u{200B}', '\u{FEFF}'];

/// High-level retrieval intent inferred from a user query, used to adaptively
/// tune Hybrid RRF `alpha` between BM25 lexical precision and dense semantic
/// recall.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum QueryIntent {
    ExactLookup,
    CodeSymbol,
    TemporalRecent,
    GraphRelational,
    SemanticConcept,
}

/// Classifies a query (English or Thai) into a [`QueryIntent`] for adaptive
/// retrieval tuning.
pub fn classify_query_intent(query: &str) -> QueryIntent {
    let cleaned = strip_ignorable_zwsp(query);
    let trimmed = cleaned.trim();
    if trimmed.is_empty() || !has_meaningful_term(trimmed) {
        return QueryIntent::SemanticConcept;
    }

    let normalized = normalize_for_match(trimmed);

    if is_exact_lookup(trimmed, &normalized) {
        return QueryIntent::ExactLookup;
    }
    if is_code_symbol(trimmed, &normalized) {
        return QueryIntent::CodeSymbol;
    }
    if is_temporal_recent(&normalized) {
        return QueryIntent::TemporalRecent;
    }
    if is_graph_relational(&normalized) {
        return QueryIntent::GraphRelational;
    }

    QueryIntent::SemanticConcept
}

/// Returns the recommended Hybrid RRF `alpha` weight for a [`QueryIntent`],
/// where lower values favor BM25 lexical precision and higher values favor
/// dense semantic vector recall.
pub fn recommended_alpha_for_intent(intent: QueryIntent) -> f64 {
    match intent {
        QueryIntent::ExactLookup => 0.25,
        QueryIntent::CodeSymbol => 0.30,
        QueryIntent::TemporalRecent => 0.45,
        QueryIntent::GraphRelational => 0.55,
        QueryIntent::SemanticConcept => 0.60,
    }
}

/// Human- and UI-readable breakdown of the scoring signals behind a [`RagHit`],
/// intended for the UI Playground inspector.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoreExplanation {
    pub dominant_signal: String,
    pub final_score: f64,
    pub bm25_score: f64,
    pub vector_score: f64,
    pub graph_score: f64,
    pub matched_terms: Vec<String>,
    pub summary: String,
}

/// Explains which retrieval signal (`bm25`, `vector`, `hybrid`, or `graph`)
/// drove a [`RagHit`]'s ranking, with a compact summary for UI inspection.
pub fn explain_hit(hit: &RagHit) -> ScoreExplanation {
    let final_score = sanitize_score(hit.score);
    let bm25_score = sanitize_positive_score(hit.bm25_score);
    let vector_score = sanitize_positive_score(hit.vector_score);
    let graph_score = sanitize_positive_score(hit.graph_score);

    let bm25_strength = if bm25_score > SIGNAL_EPSILON {
        bm25_score / (bm25_score + BM25_NORM_PIVOT)
    } else {
        0.0
    };
    let vector_strength = if vector_score > SIGNAL_EPSILON {
        vector_score.clamp(0.0, 1.0)
    } else {
        0.0
    };
    let graph_strength = if graph_score > SIGNAL_EPSILON {
        graph_score.clamp(0.0, 1.0)
    } else {
        0.0
    };

    let max_strength = bm25_strength.max(vector_strength).max(graph_strength);
    let dominant_signal = if max_strength <= SIGNAL_EPSILON {
        if hit.matched_terms.is_empty() {
            "hybrid"
        } else {
            "bm25"
        }
    } else {
        let threshold = max_strength * DOMINANT_SIGNAL_RATIO;
        let strong_channels = [bm25_strength, vector_strength, graph_strength]
            .into_iter()
            .filter(|&strength| strength > SIGNAL_EPSILON && strength >= threshold)
            .count();

        if strong_channels >= 2 {
            "hybrid"
        } else if (graph_strength - max_strength).abs() <= SIGNAL_EPSILON {
            "graph"
        } else if (vector_strength - max_strength).abs() <= SIGNAL_EPSILON {
            "vector"
        } else {
            "bm25"
        }
    };

    let label = match dominant_signal {
        "bm25" => "Lexical BM25 dominant",
        "vector" => "Semantic vector dominant",
        "graph" => "Knowledge graph dominant",
        _ => "Hybrid multi-signal fusion",
    };

    let terms_suffix = if hit.matched_terms.is_empty() {
        String::new()
    } else {
        format!("; terms: {}", hit.matched_terms.join(", "))
    };

    let summary = format!(
        "{label} (score {final_score:.2} | bm25 {bm25_score:.2}, vector {vector_score:.2}, graph {graph_score:.2}{terms_suffix})"
    );

    ScoreExplanation {
        dominant_signal: dominant_signal.to_string(),
        final_score,
        bm25_score,
        vector_score,
        graph_score,
        matched_terms: hit.matched_terms.clone(),
        summary,
    }
}

struct StitchedEntry {
    hit: RagHit,
    start_index: usize,
    end_index: usize,
    tokens: usize,
}

/// Stitches consecutive sibling hits from the same document (`chunk_index + 1`)
/// into unbroken passages when their combined `token_estimate` stays within 900
/// tokens, keeping the higher-ranked hit and re-ranking citations cleanly.
pub fn stitch_adjacent_hits(hits: Vec<RagHit>, all_chunks: &[BrainChunk]) -> Vec<RagHit> {
    if hits.is_empty() {
        return hits;
    }

    let chunk_lookup: HashMap<&str, &BrainChunk> = all_chunks
        .iter()
        .map(|chunk| (chunk.id.as_str(), chunk))
        .collect();

    let mut ordered: Vec<(usize, RagHit)> = hits.into_iter().enumerate().collect();
    ordered.sort_by(|(idx_a, a), (idx_b, b)| {
        rank_key(a)
            .cmp(&rank_key(b))
            .then_with(|| sanitize_score(b.score).total_cmp(&sanitize_score(a.score)))
            .then_with(|| idx_a.cmp(idx_b))
    });

    let mut stitched: Vec<StitchedEntry> = Vec::with_capacity(ordered.len());
    let mut seen_chunk_ids: HashSet<String> = HashSet::with_capacity(ordered.len());

    for (_, mut hit) in ordered {
        if !hit.chunk.id.is_empty() && !seen_chunk_ids.insert(hit.chunk.id.clone()) {
            continue;
        }
        hit.score = sanitize_score(hit.score);
        hit.bm25_score = sanitize_score(hit.bm25_score);
        hit.vector_score = sanitize_score(hit.vector_score);
        hit.graph_score = sanitize_score(hit.graph_score);
        hydrate_from_corpus(&mut hit.chunk, &chunk_lookup);
        let incoming = StitchedEntry {
            start_index: hit.chunk.chunk_index,
            end_index: hit.chunk.chunk_index,
            tokens: hit.chunk.token_estimate,
            hit,
        };

        if let Some(target_pos) = stitched
            .iter()
            .position(|existing| can_stitch(existing, &incoming))
        {
            merge_entries(&mut stitched[target_pos], incoming);
            coalesce_stitched_around(&mut stitched, target_pos);
        } else {
            stitched.push(incoming);
        }
    }

    stitched
        .into_iter()
        .enumerate()
        .map(|(idx, mut entry)| {
            let rank = idx + 1;
            entry.hit.rank = rank;
            entry.hit.citation_id = format!("[{rank}]");
            entry.hit
        })
        .collect()
}

/// Bridges `f32` or `f64` similarity scores into `f64` without casts or
/// Clippy conversion warnings.
trait IntoF64 {
    fn into_f64(self) -> f64;
}

impl IntoF64 for f32 {
    fn into_f64(self) -> f64 {
        f64::from(self)
    }
}

impl IntoF64 for f64 {
    fn into_f64(self) -> f64 {
        self
    }
}

/// Retrieve ranked chunks using BM25, local vector embeddings, or Hybrid RRF
/// fusion with metadata filtering and MMR diversification.
pub fn retrieve_hybrid(
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    req: &RagQueryRequest,
) -> RagQueryResponse {
    retrieve_with_query_vector(chunks, bm25, vectors, None, req)
}

/// Classify `req.query` via [`classify_query_intent`], adaptively tune Hybrid
/// RRF `alpha` when the caller left `req.alpha` at the default (`0.5`), enable
/// `recency_boost` for [`QueryIntent::TemporalRecent`], and run
/// [`retrieve_hybrid`].
pub fn retrieve_adaptive(
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    req: &RagQueryRequest,
) -> (RagQueryResponse, QueryIntent) {
    retrieve_adaptive_with_query_vector(chunks, bm25, vectors, None, req)
}

/// Adaptive-intent retrieval with an optional precomputed dense query embedding.
pub fn retrieve_adaptive_with_query_vector(
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    query_vec: Option<&[f32]>,
    req: &RagQueryRequest,
) -> (RagQueryResponse, QueryIntent) {
    let intent = classify_query_intent(&req.query);
    let mut effective = req.clone();
    effective.top_k = clamp_top_k(effective.top_k);
    effective.alpha = sanitize_unit_weight(effective.alpha, DEFAULT_RRF_ALPHA);
    effective.mmr_lambda = sanitize_unit_weight(effective.mmr_lambda, DEFAULT_MMR_LAMBDA);
    if (effective.alpha - DEFAULT_RRF_ALPHA).abs() <= SIGNAL_EPSILON {
        effective.alpha = recommended_alpha_for_intent(intent);
    }
    if intent == QueryIntent::TemporalRecent {
        effective.recency_boost = true;
    }
    let response = retrieve_with_query_vector(chunks, bm25, vectors, query_vec, &effective);
    (response, intent)
}

/// Returns `true` when `chunk.namespace` matches any entry in `allowed_scopes`
/// case-insensitively (after trimming surrounding whitespace).
///
/// Fail-closed: an empty `allowed_scopes` slice, an empty chunk namespace, or
/// blank scope entries never grant access.
pub fn chunk_allowed_in_scopes(chunk: &BrainChunk, allowed_scopes: &[String]) -> bool {
    let chunk_ns = chunk.namespace.trim();
    if chunk_ns.is_empty() || allowed_scopes.is_empty() {
        return false;
    }
    allowed_scopes
        .iter()
        .any(|scope| scope_matches_namespace(scope, chunk_ns))
}

/// Retrieves ranked chunks while enforcing strict namespace scope narrowing for
/// Scoped Guest Tokens.
///
/// - When `allowed_scopes` is `None`, delegates directly to [`retrieve_hybrid`].
/// - When `allowed_scopes` is `Some(scopes)`, rejects any explicit
///   `query.namespace` outside `scopes` and filters `chunks` via
///   [`chunk_allowed_in_scopes`] before retrieval, sibling stitching, and
///   context packing so unauthorized chunks can never leak.
pub fn retrieve_scoped(
    query: &RagQueryRequest,
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    allowed_scopes: Option<&[String]>,
) -> anyhow::Result<RagQueryResponse> {
    retrieve_scoped_with_query_vector(query, chunks, bm25, vectors, None, allowed_scopes)
}

/// Scoped variant of [`retrieve_with_query_vector`] with fail-closed namespace
/// scope narrowing.
pub fn retrieve_scoped_with_query_vector(
    query: &RagQueryRequest,
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    query_vec: Option<&[f32]>,
    allowed_scopes: Option<&[String]>,
) -> anyhow::Result<RagQueryResponse> {
    let Some(scopes) = allowed_scopes else {
        return Ok(retrieve_with_query_vector(
            chunks, bm25, vectors, query_vec, query,
        ));
    };

    let scoped_chunks = narrow_chunks_for_scopes(query, chunks, scopes)?;
    Ok(retrieve_with_query_vector(
        &scoped_chunks,
        bm25,
        vectors,
        query_vec,
        query,
    ))
}

/// Adaptive-intent variant of [`retrieve_scoped`] with the same fail-closed
/// namespace scope guard.
///
/// - When `allowed_scopes` is `None`, delegates directly to [`retrieve_adaptive`].
/// - When `allowed_scopes` is `Some(scopes)`, rejects any explicit
///   `query.namespace` outside `scopes` and filters `chunks` via
///   [`chunk_allowed_in_scopes`] before adaptive retrieval, sibling stitching,
///   and context packing.
pub fn retrieve_adaptive_scoped(
    query: &RagQueryRequest,
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    allowed_scopes: Option<&[String]>,
) -> anyhow::Result<RagQueryResponse> {
    retrieve_adaptive_scoped_with_query_vector(query, chunks, bm25, vectors, None, allowed_scopes)
}

/// Adaptive-intent scoped retrieval with an optional precomputed dense query embedding.
pub fn retrieve_adaptive_scoped_with_query_vector(
    query: &RagQueryRequest,
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    query_vec: Option<&[f32]>,
    allowed_scopes: Option<&[String]>,
) -> anyhow::Result<RagQueryResponse> {
    let Some(scopes) = allowed_scopes else {
        return Ok(
            retrieve_adaptive_with_query_vector(chunks, bm25, vectors, query_vec, query).0,
        );
    };

    let scoped_chunks = narrow_chunks_for_scopes(query, chunks, scopes)?;
    Ok(retrieve_adaptive_with_query_vector(
        &scoped_chunks,
        bm25,
        vectors,
        query_vec,
        query,
    )
    .0)
}

fn scope_matches_namespace(scope: &str, namespace: &str) -> bool {
    let scope_trimmed = scope.trim();
    let ns_trimmed = namespace.trim();
    if scope_trimmed.is_empty() || ns_trimmed.is_empty() {
        return false;
    }
    if scope_trimmed.is_ascii() && ns_trimmed.is_ascii() {
        scope_trimmed.eq_ignore_ascii_case(ns_trimmed)
    } else {
        scope_trimmed.to_lowercase() == ns_trimmed.to_lowercase()
    }
}

fn narrow_chunks_for_scopes(
    query: &RagQueryRequest,
    chunks: &[BrainChunk],
    scopes: &[String],
) -> anyhow::Result<Vec<BrainChunk>> {
    if let Some(req_ns) = query.namespace.as_deref() {
        let trimmed = req_ns.trim();
        if !trimmed.is_empty()
            && !scopes
                .iter()
                .any(|scope| scope_matches_namespace(scope, trimmed))
        {
            anyhow::bail!("namespace '{trimmed}' is outside token scope");
        }
    }

    Ok(chunks
        .iter()
        .filter(|chunk| chunk_allowed_in_scopes(chunk, scopes))
        .cloned()
        .collect())
}

/// Build focused, Thai/UTF-8-safe preview snippets `(chunk_id, snippet)` for
/// every [`RagHit`], centered on its highest-density `matched_terms` window.
pub fn build_hit_snippets(hits: &[RagHit], max_chars: usize) -> Vec<(String, String)> {
    hits.iter()
        .map(|hit| {
            let snippet = extract_best_snippet(&hit.chunk.text, &hit.matched_terms, max_chars);
            (hit.chunk.id.clone(), snippet)
        })
        .collect()
}

/// Retrieve ranked chunks with an optional precomputed dense query embedding.
///
/// When `query_vec` is `Some`, vector candidates are fetched via
/// `VectorIndex::search_vector`; otherwise `VectorIndex::search_text_local` is
/// used.
pub fn retrieve_with_query_vector(
    chunks: &[BrainChunk],
    bm25: &Bm25Index,
    vectors: &VectorIndex,
    query_vec: Option<&[f32]>,
    req: &RagQueryRequest,
) -> RagQueryResponse {
    let started = Instant::now();
    let top_k = clamp_top_k(req.top_k);
    let cleaned_query = strip_ignorable_zwsp(&req.query);
    let has_query_terms = has_meaningful_term(cleaned_query.trim());
    if chunks.is_empty() || top_k == 0 || (!has_query_terms && query_vec.is_none()) {
        return empty_response(req, started);
    }

    let pool_k = top_k.saturating_mul(6).max(40);
    let (use_bm25, use_vector) = mode_channels(req.mode);

    let bm25_results = if use_bm25 && has_query_terms {
        bm25.search(&req.query, pool_k)
    } else {
        Vec::new()
    };

    let vector_results = if use_vector {
        if let Some(qvec) = query_vec {
            vectors.search_vector(qvec, pool_k)
        } else if has_query_terms {
            vectors.search_text_local(&req.query, pool_k)
        } else {
            Vec::new()
        }
    } else {
        Vec::new()
    };

    retrieve_from_pools(
        chunks,
        bm25_results,
        vector_results,
        |chunk_id| vectors.vector_for(chunk_id),
        req,
        started,
    )
}

pub(crate) fn is_quarantined_skill_chunk(chunk: &BrainChunk) -> bool {
    chunk.tags.iter().any(|t| {
        let low = t.trim().to_ascii_lowercase();
        low == "skill_level:lv0_quarantined" || low == "skill_status:quarantined"
    })
}

fn skill_chunk_weight(chunk: &BrainChunk) -> f64 {
    let mut weight = 1.0_f64;
    for tag in &chunk.tags {
        let low = tag.trim().to_ascii_lowercase();
        if low == "skill_level:lv1_draft" {
            weight *= 0.6;
        } else if low == "skill_status:disputed" {
            weight *= 0.5;
        }
    }
    weight
}

struct MetadataFilter {
    namespace: Option<String>,
    source: Option<String>,
    kind: Option<BrainDocKind>,
    tags: Vec<String>,
    after: Option<(String, Option<DateTime<Utc>>)>,
    before: Option<(String, Option<DateTime<Utc>>)>,
}

impl MetadataFilter {
    fn from_request(req: &RagQueryRequest) -> Self {
        let namespace = req
            .namespace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let source = req
            .source
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_lowercase);
        let tags = req
            .tags
            .iter()
            .map(String::as_str)
            .map(str::trim)
            .filter(|t| !t.is_empty())
            .map(str::to_lowercase)
            .collect();
        let after = req
            .after
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| (s.to_string(), parse_rfc3339_utc(s)));
        let before = req
            .before
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| (s.to_string(), parse_rfc3339_utc(s)));

        Self {
            namespace,
            source,
            kind: req.kind,
            tags,
            after,
            before,
        }
    }

    /// Returns `true` when `chunk` satisfies all configured metadata filters.
    ///
    /// Tags require all requested non-empty tags to match case-insensitively.
    /// `after`/`before` compare RFC3339 timestamps when both sides parse cleanly,
    /// falling back to ISO-8601 lexicographical string comparison otherwise.
    fn matches(&self, chunk: &BrainChunk) -> bool {
        if is_quarantined_skill_chunk(chunk) {
            return false;
        }
        if self
            .namespace
            .as_deref()
            .is_some_and(|ns| chunk.namespace.trim().to_lowercase() != ns)
        {
            return false;
        }
        if self
            .source
            .as_deref()
            .is_some_and(|src| chunk.source.trim().to_lowercase() != src)
        {
            return false;
        }
        if self.kind.is_some_and(|kind| chunk.kind != kind) {
            return false;
        }
        if !self.tags.is_empty() {
            let chunk_tags: Vec<String> = chunk
                .tags
                .iter()
                .map(|t| t.trim().to_lowercase())
                .filter(|t| !t.is_empty())
                .collect();
            if !self
                .tags
                .iter()
                .all(|req_tag| chunk_tags.iter().any(|ct| ct == req_tag))
            {
                return false;
            }
        }
        if let Some((ref after_str, after_dt)) = self.after {
            let ts = chunk.created_at.trim();
            if ts.is_empty() {
                return false;
            }
            let passes = match (after_dt, parse_rfc3339_utc(ts)) {
                (Some(bound), Some(actual)) => actual >= bound,
                _ => ts >= after_str.as_str(),
            };
            if !passes {
                return false;
            }
        }
        if let Some((ref before_str, before_dt)) = self.before {
            let ts = chunk.created_at.trim();
            if ts.is_empty() {
                return false;
            }
            let passes = match (before_dt, parse_rfc3339_utc(ts)) {
                (Some(bound), Some(actual)) => actual <= bound,
                _ => ts <= before_str.as_str(),
            };
            if !passes {
                return false;
            }
        }
        true
    }
}

struct CandidateEntry<'a> {
    chunk: &'a BrainChunk,
    bm25_rank: Option<usize>,
    bm25_score: f64,
    vec_rank: Option<usize>,
    vector_score: f64,
    matched_terms: Vec<String>,
}

struct ScoredCandidate<'a> {
    chunk: &'a BrainChunk,
    score: f64,
    bm25_score: f64,
    vector_score: f64,
    matched_terms: Vec<String>,
}

fn retrieve_from_pools<'a, 'v, F>(
    chunks: &'a [BrainChunk],
    bm25_results: Vec<(String, f64, Vec<String>)>,
    vector_results: Vec<(String, f64)>,
    vector_lookup: F,
    req: &RagQueryRequest,
    started: Instant,
) -> RagQueryResponse
where
    F: Fn(&str) -> Option<&'v [f32]>,
{
    let top_k = clamp_top_k(req.top_k);
    if chunks.is_empty() || top_k == 0 {
        return empty_response(req, started);
    }

    let filter = MetadataFilter::from_request(req);
    let eligible: HashMap<&str, &BrainChunk> = chunks
        .iter()
        .filter(|chunk| filter.matches(chunk))
        .map(|chunk| (chunk.id.as_str(), chunk))
        .collect();

    if eligible.is_empty() {
        return empty_response(req, started);
    }

    let (use_bm25, use_vector) = mode_channels(req.mode);
    let mut fused: HashMap<&str, CandidateEntry<'a>> = HashMap::new();

    if use_bm25 {
        let mut rank = 0usize;
        for (chunk_id, raw_score, terms) in bm25_results {
            let Some(&chunk) = eligible.get(chunk_id.as_str()) else {
                continue;
            };
            let entry = fused
                .entry(chunk.id.as_str())
                .or_insert_with(|| CandidateEntry {
                    chunk,
                    bm25_rank: None,
                    bm25_score: 0.0,
                    vec_rank: None,
                    vector_score: 0.0,
                    matched_terms: Vec::new(),
                });
            if entry.bm25_rank.is_none() {
                rank += 1;
                entry.bm25_rank = Some(rank);
                entry.bm25_score = sanitize_score(raw_score);
                entry.matched_terms = terms;
            }
        }
    }

    if use_vector {
        let mut rank = 0usize;
        for (chunk_id, raw_score) in vector_results {
            let Some(&chunk) = eligible.get(chunk_id.as_str()) else {
                continue;
            };
            let entry = fused
                .entry(chunk.id.as_str())
                .or_insert_with(|| CandidateEntry {
                    chunk,
                    bm25_rank: None,
                    bm25_score: 0.0,
                    vec_rank: None,
                    vector_score: 0.0,
                    matched_terms: Vec::new(),
                });
            if entry.vec_rank.is_none() {
                rank += 1;
                entry.vec_rank = Some(rank);
                entry.vector_score = sanitize_score(raw_score);
            }
        }
    }

    if fused.is_empty() {
        return empty_response(req, started);
    }

    let alpha = effective_alpha(req.mode, req.alpha);
    let query_norm = normalize_for_match(&req.query);
    let has_exact_query = query_norm.chars().count() >= 2 && has_meaningful_term(&query_norm);
    let quoted_phrases = extract_quoted_phrases(&req.query);
    let backtick_identifiers = extract_backtick_identifiers(&req.query);

    let mut reference_ts = Utc::now();
    if req.recency_boost {
        for entry in fused.values() {
            if let Some(ts) = parse_timestamp_utc(&entry.chunk.created_at) {
                reference_ts = reference_ts.max(ts);
            }
        }
    }

    let rrf_weight = if req.recency_boost {
        WEIGHT_RRF_WITH_RECENCY
    } else {
        WEIGHT_RRF_NO_RECENCY
    };

    let query_has_thai = crate::rag::crosslingual::has_thai_script(&req.query);

    let mut scored: Vec<ScoredCandidate<'a>> = Vec::with_capacity(fused.len());
    for entry in fused.into_values() {
        let bm25_rrf = entry
            .bm25_rank
            .map_or(0.0, |r| (1.0 - alpha) / (RRF_K + r as f64));
        let vec_rrf = entry
            .vec_rank
            .map_or(0.0, |r| alpha / (RRF_K + r as f64));
        let rrf = bm25_rrf + vec_rrf;
        if !rrf.is_finite() || rrf <= 0.0 {
            continue;
        }

        // Theoretical maximum RRF is 1.0 / (RRF_K + 1.0) regardless of alpha,
        // so scaling by (RRF_K + 1.0) maps base_rrf cleanly into (0.0, 1.0].
        let base_rrf = sanitize_unit_weight(rrf * (RRF_K + 1.0), 0.0);

        let exact_bonus = if has_exact_query {
            sanitize_unit_weight(compute_exact_match_bonus(entry.chunk, &query_norm), 0.0)
        } else {
            0.0
        };

        let phrase_ident_bonus = sanitize_unit_weight(
            compute_phrase_identifier_boost(entry.chunk, &quoted_phrases, &backtick_identifiers),
            0.0,
        );

        let recency_bonus = if req.recency_boost {
            sanitize_unit_weight(
                WEIGHT_RECENCY * compute_recency_signal(&entry.chunk.created_at, reference_ts),
                0.0,
            )
        } else {
            0.0
        };

        let chunk_has_thai = crate::rag::crosslingual::has_thai_script(&entry.chunk.doc_title)
            || crate::rag::crosslingual::has_thai_script(&entry.chunk.text);
        let crosslingual_bonus = if req.mode != RetrievalMode::Vector
            && query_has_thai != chunk_has_thai
            && exact_bonus == 0.0
        {
            let mut chunk_buf =
                String::with_capacity(entry.chunk.doc_title.len() + entry.chunk.text.len() + 1);
            chunk_buf.push_str(&entry.chunk.doc_title);
            chunk_buf.push(' ');
            chunk_buf.push_str(&entry.chunk.text);
            let xl_overlap =
                crate::rag::crosslingual::crosslingual_overlap_score(&req.query, &chunk_buf);
            sanitize_unit_weight(WEIGHT_CROSSLINGUAL_BONUS * xl_overlap, 0.0)
        } else {
            0.0
        };

        let base_score = sanitize_unit_weight(
            rrf_weight * base_rrf
                + exact_bonus
                + phrase_ident_bonus
                + recency_bonus
                + crosslingual_bonus,
            0.0,
        );
        let final_score = sanitize_unit_weight(base_score * skill_chunk_weight(entry.chunk), 0.0);
        scored.push(ScoredCandidate {
            chunk: entry.chunk,
            score: final_score,
            bm25_score: entry.bm25_score,
            vector_score: entry.vector_score,
            matched_terms: entry.matched_terms,
        });
    }

    if scored.is_empty() {
        return empty_response(req, started);
    }

    let total_candidates = scored.len();
    let mmr_lambda = sanitize_unit_weight(req.mmr_lambda, DEFAULT_MMR_LAMBDA);

    let selected_indices = mmr_select(&mut scored, top_k, mmr_lambda, vector_lookup);

    let mut hits: Vec<RagHit> = Vec::with_capacity(selected_indices.len());
    for (idx, cand_idx) in selected_indices.into_iter().enumerate() {
        let rank = idx + 1;
        let cand = &mut scored[cand_idx];
        hits.push(RagHit {
            rank,
            chunk: cand.chunk.clone(),
            score: cand.score,
            bm25_score: cand.bm25_score,
            vector_score: cand.vector_score,
            graph_score: 0.0,
            citation_id: format!("[{rank}]"),
            matched_terms: std::mem::take(&mut cand.matched_terms),
        });
    }

    let hits = stitch_adjacent_hits(hits, chunks);
    let packed_context = pack_hits(&hits, req.max_context_tokens);
    let calibration = Some(calibrate_retrieval_evidence(&req.query, &hits));
    RagQueryResponse {
        query: req.query.clone(),
        mode: req.mode,
        hits,
        packed_context,
        total_candidates,
        elapsed_ms: elapsed_ms(started),
        calibration,
    }
}

fn mmr_select<'a, 'v, F>(
    candidates: &mut [ScoredCandidate<'a>],
    top_k: usize,
    mmr_lambda: f64,
    vector_lookup: F,
) -> Vec<usize>
where
    F: Fn(&str) -> Option<&'v [f32]>,
{
    let mmr_lambda = sanitize_unit_weight(mmr_lambda, DEFAULT_MMR_LAMBDA);
    for cand in candidates.iter_mut() {
        cand.score = sanitize_unit_weight(cand.score, 0.0);
    }

    candidates.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.chunk.doc_title.cmp(&b.chunk.doc_title))
            .then_with(|| a.chunk.chunk_index.cmp(&b.chunk.chunk_index))
            .then_with(|| a.chunk.id.cmp(&b.chunk.id))
    });

    let target = clamp_top_k(top_k).min(candidates.len());
    if target == 0 {
        return Vec::new();
    }
    if mmr_lambda >= 1.0 || target == 1 {
        return (0..target).collect();
    }

    let vectors: Vec<Option<&'v [f32]>> = candidates
        .iter()
        .map(|c| vector_lookup(&c.chunk.id).filter(|v| !v.is_empty()))
        .collect();

    let all_have_same_dim_vectors = vectors
        .first()
        .and_then(|v| v.map(<[f32]>::len))
        .is_some_and(|dim| {
            vectors
                .iter()
                .all(|v| v.is_some_and(|slice| slice.len() == dim))
        });

    let token_sets: Vec<HashSet<String>> = if all_have_same_dim_vectors {
        Vec::new()
    } else {
        candidates
            .iter()
            .map(|c| tokenize_for_jaccard(&c.chunk.text))
            .collect()
    };

    let mut selected: Vec<usize> = Vec::with_capacity(target);
    let mut remaining: Vec<usize> = (0..candidates.len()).collect();
    let mut max_sim_to_selected: Vec<f64> = vec![0.0; candidates.len()];

    // Always seed MMR with the top-scoring relevance candidate.
    let first_sel = remaining.remove(0);
    selected.push(first_sel);
    for &cand_idx in &remaining {
        let sim = pair_similarity(cand_idx, first_sel, &vectors, &token_sets);
        if sim > max_sim_to_selected[cand_idx] {
            max_sim_to_selected[cand_idx] = sim;
        }
    }

    while selected.len() < target && !remaining.is_empty() {
        let mut best_pos = 0usize;
        let mut best_mmr = f64::NEG_INFINITY;
        let mut best_rel = f64::NEG_INFINITY;
        let mut best_id = "";

        for (pos, &cand_idx) in remaining.iter().enumerate() {
            let cand = &candidates[cand_idx];
            let max_sim = max_sim_to_selected[cand_idx];

            let mmr_score = sanitize_score(mmr_lambda * cand.score - (1.0 - mmr_lambda) * max_sim);
            let is_better = match mmr_score.total_cmp(&best_mmr) {
                Ordering::Greater => true,
                Ordering::Less => false,
                Ordering::Equal => match cand.score.total_cmp(&best_rel) {
                    Ordering::Greater => true,
                    Ordering::Less => false,
                    Ordering::Equal => best_id.is_empty() || cand.chunk.id.as_str() < best_id,
                },
            };

            if is_better {
                best_pos = pos;
                best_mmr = mmr_score;
                best_rel = cand.score;
                best_id = cand.chunk.id.as_str();
            }
        }

        let newly_selected = remaining.remove(best_pos);
        selected.push(newly_selected);
        for &cand_idx in &remaining {
            let sim = pair_similarity(cand_idx, newly_selected, &vectors, &token_sets);
            if sim > max_sim_to_selected[cand_idx] {
                max_sim_to_selected[cand_idx] = sim;
            }
        }
    }

    selected
}

fn pair_similarity(
    a: usize,
    b: usize,
    vectors: &[Option<&[f32]>],
    token_sets: &[HashSet<String>],
) -> f64 {
    match (vectors[a], vectors[b]) {
        (Some(va), Some(vb)) if !va.is_empty() && va.len() == vb.len() => {
            let sim = cosine_similarity(va, vb).into_f64();
            if sim.is_finite() {
                sim.clamp(0.0, 1.0)
            } else {
                0.0
            }
        }
        _ => jaccard_similarity(&token_sets[a], &token_sets[b]),
    }
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (smaller, larger) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let intersection = smaller.iter().filter(|tok| larger.contains(*tok)).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

/// Tokenizes UTF-8 text into a set for Jaccard similarity.
///
/// Uses alphanumeric word runs for whitespace-delimited scripts and adds
/// 3-character sliding windows for non-ASCII runs (e.g. Thai, CJK) so
/// near-duplicate Thai chunks without spaces still show accurate overlap.
fn tokenize_for_jaccard(text: &str) -> HashSet<String> {
    let cleaned = normalize_for_match(text);
    let mut tokens = HashSet::new();

    for run in cleaned.split(|c: char| !c.is_alphanumeric()) {
        if run.is_empty() {
            continue;
        }
        let has_non_ascii_alpha = run.chars().any(|c| !c.is_ascii() && c.is_alphabetic());
        if has_non_ascii_alpha {
            let chars: Vec<char> = run.chars().collect();
            if chars.len() <= 3 {
                tokens.insert(run.to_string());
            } else {
                for window in chars.windows(3) {
                    tokens.insert(window.iter().collect());
                }
            }
        } else {
            tokens.insert(run.to_string());
        }
    }

    tokens
}

fn mode_channels(mode: RetrievalMode) -> (bool, bool) {
    match mode {
        RetrievalMode::Bm25 => (true, false),
        RetrievalMode::Vector => (false, true),
        RetrievalMode::Hybrid
        | RetrievalMode::GraphLocal
        | RetrievalMode::GraphGlobal
        | RetrievalMode::GraphHybrid => (true, true),
    }
}

fn effective_alpha(mode: RetrievalMode, raw_alpha: f64) -> f64 {
    match mode {
        RetrievalMode::Bm25 => 0.0,
        RetrievalMode::Vector => 1.0,
        RetrievalMode::Hybrid
        | RetrievalMode::GraphLocal
        | RetrievalMode::GraphGlobal
        | RetrievalMode::GraphHybrid => sanitize_unit_weight(raw_alpha, DEFAULT_RRF_ALPHA),
    }
}

fn compute_exact_match_bonus(chunk: &BrainChunk, query_norm: &str) -> f64 {
    let mut bonus = 0.0;
    let title_norm = normalize_for_match(&chunk.doc_title);
    let section_norm = normalize_for_match(&chunk.section);
    if (!title_norm.is_empty() && title_norm.contains(query_norm))
        || (!section_norm.is_empty() && section_norm.contains(query_norm))
    {
        bonus += WEIGHT_TITLE_MATCH;
    }

    let text_norm = normalize_for_match(&chunk.text);
    if text_norm.contains(query_norm) {
        bonus += WEIGHT_TEXT_EXACT_MATCH;
    }

    bonus
}

const KNOWN_FILE_EXTENSIONS: &[&str] = &[
    "rs", "py", "ts", "tsx", "js", "jsx", "go", "java", "kt", "swift", "cpp", "hpp", "toml",
    "yaml", "yml", "json", "jsonl", "md", "sql", "sh", "zsh", "css", "html", "xml", "csv", "pdf",
    "lock",
];

const PROSE_SLASH_PAIRS: &[&str] = &[
    "and/or",
    "or/and",
    "yes/no",
    "no/yes",
    "true/false",
    "on/off",
    "in/out",
    "up/down",
    "he/she",
    "him/her",
    "his/her",
    "pros/cons",
    "read/write",
    "input/output",
    "client/server",
    "front/back",
    "left/right",
    "min/max",
    "start/end",
    "add/remove",
    "get/set",
    "push/pull",
    "open/close",
    "en/th",
    "th/en",
    "a/b",
    "i/o",
    "w/o",
    "n/a",
    "c/o",
    "s/n",
    "async/await",
    "bm25/vector",
    "lexical/semantic",
    "local/global",
    "sync/async",
];

const CODE_KEYWORDS: &[&str] = &["fn", "struct", "class", "def", "async"];

const TEMPORAL_ASCII_PHRASES: &[&str] = &[
    "latest",
    "recent",
    "recently",
    "newest",
    "today",
    "yesterday",
    "last week",
    "this week",
    "past week",
    "last month",
    "this month",
];

const TEMPORAL_THAI_TERMS: &[&str] = &[
    "ล่าสุด",
    "เมื่อวาน",
    "วันนี้",
    "สัปดาห์นี้",
    "สัปดาห์ที่แล้ว",
    "อาทิตย์นี้",
    "อาทิตย์ที่แล้ว",
];

const GRAPH_ASCII_PHRASES: &[&str] = &[
    "relationship",
    "relationships",
    "depends on",
    "depend on",
    "dependency",
    "dependencies",
    "architecture",
    "overview",
    "connected to",
    "connection between",
    "connections between",
];

const GRAPH_THAI_TERMS: &[&str] = &[
    "เกี่ยวข้อง",
    "เชื่อมโยง",
    "โครงสร้าง",
    "สรุปทั้งหมด",
    "ความสัมพันธ์",
    "ภาพรวม",
];

fn is_exact_lookup(raw: &str, normalized: &str) -> bool {
    if has_quoted_phrase(raw) || has_url(normalized) || has_error_code(raw) {
        return true;
    }

    raw.split(|c: char| c.is_whitespace() || !c.is_ascii())
        .filter(|token| !token.is_empty())
        .any(is_file_path_or_model_id)
}

fn has_quoted_phrase(text: &str) -> bool {
    let mut rest = text;
    while let Some(open_idx) = rest.find('"') {
        let after_open = &rest[open_idx + 1..];
        let Some(close_idx) = after_open.find('"') else {
            break;
        };
        if has_meaningful_term(&after_open[..close_idx]) {
            return true;
        }
        rest = &after_open[close_idx + 1..];
    }
    false
}

fn has_url(normalized: &str) -> bool {
    normalized.contains("http://")
        || normalized.contains("https://")
        || normalized.contains("ftp://")
        || normalized.contains("www.")
}

fn trim_exact_token(token: &str) -> &str {
    token
        .trim_matches(|c: char| {
            matches!(
                c,
                ',' | ':'
                    | ';'
                    | '!'
                    | '?'
                    | '('
                    | ')'
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '\''
                    | '"'
                    | '<'
                    | '>'
                    | '`'
            )
        })
        .trim_end_matches('.')
}

fn has_error_code(raw: &str) -> bool {
    let ws_tokens: Vec<&str> = raw.split_whitespace().collect();
    for pair in ws_tokens.windows(2) {
        let first = trim_exact_token(pair[0]).to_ascii_lowercase();
        let second = trim_exact_token(pair[1]);
        let is_status_prefix = first == "http"
            || first.starts_with("http/")
            || matches!(first.as_str(), "error" | "err" | "status");
        if is_status_prefix
            && (3..=5).contains(&second.len())
            && second.as_bytes().iter().all(u8::is_ascii_digit)
        {
            return true;
        }
    }

    raw.split(|c: char| c.is_whitespace() || !c.is_ascii())
        .filter(|token| !token.is_empty())
        .any(is_single_error_code)
}

fn is_single_error_code(token: &str) -> bool {
    let t = trim_exact_token(token);
    if t.len() < 4 {
        return false;
    }

    if let Some(rest) = t.strip_prefix("ERR_") {
        return !rest.is_empty()
            && rest
                .bytes()
                .all(|b| b.is_ascii_uppercase() || b.is_ascii_digit() || b == b'_');
    }

    let lower = t.to_ascii_lowercase();
    if let Some(rest) = lower.strip_prefix("http") {
        let digits = rest
            .strip_prefix('-')
            .or_else(|| rest.strip_prefix('_'))
            .unwrap_or(rest);
        if digits.len() == 3 && digits.as_bytes().iter().all(u8::is_ascii_digit) {
            return true;
        }
    }

    let bytes = t.as_bytes();
    let prefix_len = bytes
        .iter()
        .copied()
        .take_while(u8::is_ascii_uppercase)
        .count();
    if !(1..=3).contains(&prefix_len) {
        return false;
    }
    let after_prefix = &bytes[prefix_len..];
    let digits = after_prefix.strip_prefix(b"-").unwrap_or(after_prefix);
    (3..=6).contains(&digits.len()) && digits.iter().all(u8::is_ascii_digit)
}

fn is_path_or_id_byte(b: u8) -> bool {
    b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b'@' | b'+' | b'/')
}

fn is_file_path_or_model_id(token: &str) -> bool {
    let t = trim_exact_token(token);
    if t.len() < 3 {
        return false;
    }

    if t.contains('\\') {
        let parts: Vec<&str> = t.split('\\').collect();
        return parts.len() >= 2
            && parts.iter().all(|p| !p.is_empty())
            && parts
                .iter()
                .any(|p| p.as_bytes().iter().any(u8::is_ascii_alphabetic));
    }

    if t.contains('/') {
        if t.contains("//") {
            return false;
        }
        if let Some(rest) = t
            .strip_prefix("./")
            .or_else(|| t.strip_prefix("../"))
            .or_else(|| t.strip_prefix("~/"))
            .or_else(|| t.strip_prefix('/'))
        {
            return !rest.is_empty()
                && rest.as_bytes().iter().any(u8::is_ascii_alphabetic)
                && rest.bytes().all(is_path_or_id_byte);
        }

        let parts: Vec<&str> = t.split('/').collect();
        if parts.len() < 2
            || parts
                .iter()
                .any(|p| p.is_empty() || !p.bytes().all(is_path_or_id_byte))
        {
            return false;
        }
        if parts.len() >= 3 {
            return parts
                .iter()
                .any(|p| p.as_bytes().iter().any(u8::is_ascii_alphabetic));
        }

        let left = parts[0];
        let right = parts[1];
        if !left.as_bytes().iter().any(u8::is_ascii_alphabetic)
            || !right.as_bytes().iter().any(u8::is_ascii_alphabetic)
        {
            return false;
        }

        let lower = t.to_ascii_lowercase();
        if PROSE_SLASH_PAIRS.contains(&lower.as_str()) {
            return false;
        }

        return left.len() >= 2 && right.len() >= 2;
    }

    let Some((stem, ext)) = t.rsplit_once('.') else {
        return false;
    };
    if stem.is_empty()
        || !stem.as_bytes()[0].is_ascii_alphanumeric()
        || stem.ends_with('.')
        || !stem
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
    {
        return false;
    }
    let ext_lower = ext.to_ascii_lowercase();
    KNOWN_FILE_EXTENSIONS.contains(&ext_lower.as_str())
}

fn is_code_symbol(raw: &str, normalized: &str) -> bool {
    if !extract_backtick_identifiers(raw).is_empty() || raw.contains("::") {
        return true;
    }

    if CODE_KEYWORDS
        .iter()
        .any(|kw| contains_ascii_word(normalized, kw))
    {
        return true;
    }

    raw.split(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .filter(|ident| !ident.is_empty())
        .any(|ident| is_snake_case_ident(ident) || is_camel_case_ident(ident))
}

fn is_snake_case_ident(ident: &str) -> bool {
    if !ident.contains('_') {
        return false;
    }
    let mut non_empty_parts = 0usize;
    let mut has_alpha = false;
    for part in ident.split('_') {
        if part.is_empty() {
            continue;
        }
        non_empty_parts += 1;
        if part.as_bytes().iter().any(u8::is_ascii_alphabetic) {
            has_alpha = true;
        }
    }
    non_empty_parts >= 2 && has_alpha
}

fn is_camel_case_ident(ident: &str) -> bool {
    let bytes = ident.as_bytes();
    if bytes.len() < 3 || ident.contains('_') {
        return false;
    }
    if bytes
        .windows(2)
        .any(|w| w[0].is_ascii_lowercase() && w[1].is_ascii_uppercase())
    {
        return true;
    }
    let lower_count = bytes.iter().copied().filter(u8::is_ascii_lowercase).count();
    lower_count >= 2
        && bytes.windows(3).any(|w| {
            (w[0].is_ascii_uppercase() || w[0].is_ascii_digit())
                && w[1].is_ascii_uppercase()
                && w[2].is_ascii_lowercase()
        })
}

fn is_temporal_recent(normalized: &str) -> bool {
    TEMPORAL_ASCII_PHRASES
        .iter()
        .any(|phrase| contains_ascii_word(normalized, phrase))
        || TEMPORAL_THAI_TERMS
            .iter()
            .any(|term| normalized.contains(term))
}

fn is_graph_relational(normalized: &str) -> bool {
    let how_connect = ["how does ", "how do "].iter().any(|prefix| {
        normalized
            .find(prefix)
            .is_some_and(|idx| normalized[idx + prefix.len()..].contains("connect"))
    });

    how_connect
        || GRAPH_ASCII_PHRASES
            .iter()
            .any(|phrase| contains_ascii_word(normalized, phrase))
        || GRAPH_THAI_TERMS
            .iter()
            .any(|term| normalized.contains(term))
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    for (start, _) in haystack.match_indices(needle) {
        let end = start + needle.len();
        let left_ok = !haystack[..start]
            .chars()
            .next_back()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let right_ok = !haystack[end..]
            .chars()
            .next()
            .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if left_ok && right_ok {
            return true;
        }
    }
    false
}

fn extract_quoted_phrases(query: &str) -> Vec<String> {
    let mut phrases = Vec::new();
    let mut rest = query;

    while let Some(open_idx) = rest.find('"') {
        if phrases.len() >= MAX_EXTRACTED_PHRASES {
            break;
        }
        let after_open = &rest[open_idx + 1..];
        let Some(close_idx) = after_open.find('"') else {
            break;
        };
        let phrase = normalize_for_match(&after_open[..close_idx]);
        if phrase.chars().count() >= 2
            && has_meaningful_term(&phrase)
            && !phrases.contains(&phrase)
        {
            phrases.push(phrase);
        }
        rest = &after_open[close_idx + 1..];
    }

    phrases
}

fn extract_backtick_identifiers(query: &str) -> Vec<String> {
    let mut identifiers = Vec::new();
    let bytes = query.as_bytes();
    let mut pos = 0;

    while pos < bytes.len() && identifiers.len() < MAX_EXTRACTED_IDENTIFIERS {
        if bytes[pos] != b'`' {
            pos += 1;
            continue;
        }
        let open_start = pos;
        while pos < bytes.len() && bytes[pos] == b'`' {
            pos += 1;
        }
        let tick_len = pos - open_start;
        let content_start = pos;

        let mut close_match = None;
        let mut scan = content_start;
        while scan < bytes.len() {
            if bytes[scan] == b'`' {
                let run_start = scan;
                while scan < bytes.len() && bytes[scan] == b'`' {
                    scan += 1;
                }
                if scan - run_start == tick_len {
                    close_match = Some((run_start, scan));
                    break;
                }
            } else {
                scan += 1;
            }
        }

        let Some((content_end, next_pos)) = close_match else {
            break;
        };

        let cleaned = strip_ignorable_zwsp(&query[content_start..content_end])
            .trim()
            .to_string();
        if !cleaned.is_empty()
            && has_meaningful_term(&cleaned)
            && !identifiers.contains(&cleaned)
        {
            identifiers.push(cleaned);
        }
        pos = next_pos;
    }

    identifiers
}

fn is_ident_char(ch: char) -> bool {
    ch.is_alphanumeric() || ch == '_'
}

fn contains_identifier(haystack: &str, ident: &str) -> bool {
    if ident.is_empty() || haystack.len() < ident.len() {
        return false;
    }
    let require_left_boundary = ident.chars().next().is_some_and(is_ident_char);
    let require_right_boundary = ident.chars().next_back().is_some_and(is_ident_char);

    for (start, _) in haystack.match_indices(ident) {
        let end = start + ident.len();
        let left_ok = !require_left_boundary
            || !haystack[..start]
                .chars()
                .next_back()
                .is_some_and(is_ident_char);
        let right_ok = !require_right_boundary
            || !haystack[end..].chars().next().is_some_and(is_ident_char);
        if left_ok && right_ok {
            return true;
        }
    }

    false
}

fn compute_phrase_identifier_boost(
    chunk: &BrainChunk,
    quoted_phrases: &[String],
    backtick_identifiers: &[String],
) -> f64 {
    if quoted_phrases.is_empty() && backtick_identifiers.is_empty() {
        return 0.0;
    }

    let mut bonus = 0.0;

    if !quoted_phrases.is_empty() {
        let title_norm = normalize_for_match(&chunk.doc_title);
        let section_norm = normalize_for_match(&chunk.section);
        let text_norm = normalize_for_match(&chunk.text);

        let matched = quoted_phrases
            .iter()
            .filter(|phrase| {
                let p = phrase.as_str();
                title_norm.contains(p) || section_norm.contains(p) || text_norm.contains(p)
            })
            .count();

        if matched > 0 {
            bonus += WEIGHT_QUOTED_PHRASE_BOOST * (matched as f64 / quoted_phrases.len() as f64);
        }
    }

    if !backtick_identifiers.is_empty() {
        let title_raw = strip_ignorable_zwsp(&chunk.doc_title);
        let section_raw = strip_ignorable_zwsp(&chunk.section);
        let text_raw = strip_ignorable_zwsp(&chunk.text);

        let title_lower = title_raw.to_lowercase();
        let section_lower = section_raw.to_lowercase();
        let text_lower = text_raw.to_lowercase();

        let mut credit = 0.0;
        for ident in backtick_identifiers {
            let exact = contains_identifier(&title_raw, ident)
                || contains_identifier(&section_raw, ident)
                || contains_identifier(&text_raw, ident);
            if exact {
                credit += 1.0;
            } else {
                let ident_lower = ident.to_lowercase();
                let ci = contains_identifier(&title_lower, &ident_lower)
                    || contains_identifier(&section_lower, &ident_lower)
                    || contains_identifier(&text_lower, &ident_lower);
                if ci {
                    credit += IDENTIFIER_CASE_INSENSITIVE_FACTOR;
                }
            }
        }

        if credit > 0.0 {
            bonus += WEIGHT_IDENTIFIER_BOOST * (credit / backtick_identifiers.len() as f64);
        }
    }

    bonus
}

fn rank_key(hit: &RagHit) -> usize {
    if hit.rank == 0 {
        usize::MAX
    } else {
        hit.rank
    }
}

fn hydrate_from_corpus(chunk: &mut BrainChunk, lookup: &HashMap<&str, &BrainChunk>) {
    if let Some(&corpus_chunk) = lookup.get(chunk.id.as_str()) {
        if chunk.text.is_empty() && !corpus_chunk.text.is_empty() {
            chunk.text.clone_from(&corpus_chunk.text);
        }
        if chunk.token_estimate == 0 && corpus_chunk.token_estimate > 0 {
            chunk.token_estimate = corpus_chunk.token_estimate;
        }
    }
}

fn can_stitch(a: &StitchedEntry, b: &StitchedEntry) -> bool {
    if a.hit.chunk.doc_id.is_empty()
        || a.hit.chunk.doc_id != b.hit.chunk.doc_id
        || !a
            .hit
            .chunk
            .namespace
            .trim()
            .eq_ignore_ascii_case(b.hit.chunk.namespace.trim())
    {
        return false;
    }
    let is_adjacent = a.end_index.checked_add(1) == Some(b.start_index)
        || b.end_index.checked_add(1) == Some(a.start_index);
    is_adjacent && a.tokens.saturating_add(b.tokens) <= MAX_STITCHED_TOKENS
}

fn join_stitched_text(earlier: &str, later: &str) -> String {
    let left = earlier.trim_end_matches('\n');
    let right = later.trim_start_matches('\n');
    if left.is_empty() {
        right.to_string()
    } else if right.is_empty() {
        left.to_string()
    } else {
        format!("{left}\n{right}")
    }
}

fn merge_entries(kept: &mut StitchedEntry, absorbed: StitchedEntry) {
    if kept.end_index.checked_add(1) == Some(absorbed.start_index) {
        kept.hit.chunk.text = join_stitched_text(&kept.hit.chunk.text, &absorbed.hit.chunk.text);
        kept.end_index = absorbed.end_index;
    } else {
        kept.hit.chunk.text = join_stitched_text(&absorbed.hit.chunk.text, &kept.hit.chunk.text);
        kept.start_index = absorbed.start_index;
    }

    kept.tokens = kept.tokens.saturating_add(absorbed.tokens);
    kept.hit.chunk.chunk_index = kept.start_index;
    kept.hit.chunk.token_estimate = kept.tokens;
    kept.hit.chunk.char_start = kept.hit.chunk.char_start.min(absorbed.hit.chunk.char_start);
    kept.hit.chunk.char_end = kept.hit.chunk.char_end.max(absorbed.hit.chunk.char_end);

    for term in absorbed.hit.matched_terms {
        if !kept.hit.matched_terms.contains(&term) {
            kept.hit.matched_terms.push(term);
        }
    }
}

fn coalesce_stitched_around(stitched: &mut Vec<StitchedEntry>, mut focus: usize) {
    loop {
        let neighbor_pos = stitched
            .iter()
            .enumerate()
            .find(|&(idx, other)| idx != focus && can_stitch(&stitched[focus], other))
            .map(|(idx, _)| idx);

        let Some(other_pos) = neighbor_pos else {
            break;
        };

        let (keep_pos, drop_pos) = if focus < other_pos {
            (focus, other_pos)
        } else {
            (other_pos, focus)
        };
        let absorbed = stitched.remove(drop_pos);
        merge_entries(&mut stitched[keep_pos], absorbed);
        focus = keep_pos;
    }
}

fn compute_recency_signal(created_at: &str, reference_ts: DateTime<Utc>) -> f64 {
    let Some(ts) = parse_timestamp_utc(created_at) else {
        return 0.0;
    };
    let age_secs = (reference_ts - ts).num_seconds().max(0) as f64;
    let age_days = age_secs / 86_400.0;
    sanitize_unit_weight(1.0 / (1.0 + age_days / RECENCY_HALF_LIFE_DAYS), 0.0)
}

fn parse_rfc3339_utc(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn parse_timestamp_utc(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    if let Some(dt) = parse_rfc3339_utc(trimmed) {
        return Some(dt);
    }
    NaiveDate::parse_from_str(trimmed, "%Y-%m-%d")
        .ok()
        .and_then(|d| d.and_hms_opt(0, 0, 0))
        .map(|ndt| ndt.and_utc())
}

fn strip_ignorable_zwsp(text: &str) -> String {
    if text.contains(IGNORABLE_ZWSP) {
        text.chars()
            .filter(|ch| !IGNORABLE_ZWSP.contains(ch))
            .collect()
    } else {
        text.to_string()
    }
}

fn normalize_for_match(text: &str) -> String {
    strip_ignorable_zwsp(text)
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

fn clamp_top_k(top_k: usize) -> usize {
    top_k.min(MAX_TOP_K)
}

fn has_meaningful_term(text: &str) -> bool {
    text.chars().any(char::is_alphanumeric)
}

fn sanitize_unit_weight(value: f64, default: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        default
    }
}

fn sanitize_score(score: f64) -> f64 {
    if score.is_finite() {
        score
    } else {
        0.0
    }
}

fn sanitize_positive_score(score: f64) -> f64 {
    if score.is_finite() && score > 0.0 {
        score
    } else {
        0.0
    }
}

fn elapsed_ms(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// LongMemEval-inspired deterministic evidence calibration and Abstention Gate.
///
/// Computes bounded confidence (`0.0..=1.0`) from bilingual EN+TH query-term coverage,
/// top hit score, rank margin, and BM25/vector agreement so agents can abstain cleanly
/// instead of hallucinating when retrieved hits are just background noise.
pub fn calibrate_retrieval_evidence(
    query: &str,
    hits: &[RagHit],
) -> crate::brain::types::EvidenceCalibration {
    if hits.is_empty() {
        return crate::brain::types::EvidenceCalibration {
            confidence_score: 0.0,
            confidence_band: "abstain".to_string(),
            abstention_recommended: true,
            abstention_reason: Some(
                "insufficient_evidence: no candidate chunks matched this query in allowed scopes"
                    .to_string(),
            ),
            top_score: 0.0,
            score_margin: 0.0,
            query_term_coverage: 0.0,
        };
    }

    let query_terms = extract_calibration_terms(query);
    let top_score = sanitize_score(hits[0].score).clamp(0.0, 1.0);
    let second_score = hits
        .get(1)
        .map(|h| sanitize_score(h.score).clamp(0.0, 1.0))
        .unwrap_or(0.0);
    let score_margin = (top_score - second_score).max(0.0);
    let best_bm25 = sanitize_score(hits[0].bm25_score);
    let best_vec = sanitize_score(hits[0].vector_score).clamp(0.0, 1.0);

    let mut evidence_terms: HashSet<String> = HashSet::new();
    for hit in hits.iter().take(3) {
        for term in extract_calibration_terms(&hit.chunk.doc_title) {
            evidence_terms.insert(term);
        }
        for term in extract_calibration_terms(&hit.chunk.text) {
            evidence_terms.insert(term);
        }
        for term in &hit.matched_terms {
            evidence_terms.insert(term.to_ascii_lowercase());
        }
    }

    let literal_coverage = if query_terms.is_empty() {
        if top_score >= 0.45 {
            0.5
        } else {
            0.0
        }
    } else {
        let matched = query_terms
            .iter()
            .filter(|t| evidence_terms.contains(*t))
            .count();
        (matched as f64 / query_terms.len() as f64).clamp(0.0, 1.0)
    };

    let query_has_thai = crate::rag::crosslingual::has_thai_script(query);
    let top_hit_has_thai = crate::rag::crosslingual::has_thai_script(&hits[0].chunk.doc_title)
        || crate::rag::crosslingual::has_thai_script(&hits[0].chunk.text);
    let xl_concept_coverage = if query_has_thai != top_hit_has_thai {
        let xl_query_concepts = crate::rag::crosslingual::extract_crosslingual_concept_tags(query);
        if xl_query_concepts.is_empty() {
            0.0
        } else {
            let mut evidence_concepts: HashSet<String> = HashSet::new();
            for hit in hits.iter().take(3) {
                evidence_concepts.extend(
                    crate::rag::crosslingual::extract_crosslingual_concept_tags(
                        &hit.chunk.doc_title,
                    ),
                );
                evidence_concepts.extend(
                    crate::rag::crosslingual::extract_crosslingual_concept_tags(&hit.chunk.text),
                );
                for tag in &hit.chunk.tags {
                    evidence_concepts.extend(
                        crate::rag::crosslingual::extract_crosslingual_concept_tags(tag),
                    );
                }
                for term in &hit.matched_terms {
                    if term.starts_with(crate::rag::crosslingual::CONCEPT_TAG_PREFIX) {
                        evidence_concepts.insert(term.to_ascii_lowercase());
                    }
                }
            }
            let matched_xl = xl_query_concepts
                .iter()
                .filter(|c| evidence_concepts.contains(*c))
                .count();
            (matched_xl as f64 / xl_query_concepts.len() as f64).clamp(0.0, 1.0)
        }
    } else {
        0.0
    };

    let query_term_coverage = literal_coverage.max(xl_concept_coverage).clamp(0.0, 1.0);

    let effective_top = top_score * (0.25 + 0.75 * query_term_coverage);
    let raw_conf = (0.50 * query_term_coverage
        + 0.32 * effective_top
        + 0.10 * best_vec
        + 0.08 * (score_margin * 2.0).min(1.0) * query_term_coverage)
        .clamp(0.0, 1.0);
    let confidence_score = (raw_conf * 1000.0).round() / 1000.0;

    let lexical_noise = (query_term_coverage < 0.15 && best_bm25 <= 0.01 && best_vec < 0.60)
        || (query_term_coverage < 0.12 && best_vec < 0.72);
    let abstention_recommended = lexical_noise || confidence_score < 0.24;
    let confidence_band = if abstention_recommended {
        "abstain"
    } else if confidence_score >= 0.65 {
        "high"
    } else if confidence_score >= 0.38 {
        "medium"
    } else {
        "low"
    }
    .to_string();

    let abstention_reason = if abstention_recommended {
        Some(format!(
            "insufficient_evidence: calibrated confidence {:.2} (term_coverage={:.2}, top_score={:.2}) is below abstention threshold",
            confidence_score, query_term_coverage, top_score
        ))
    } else {
        None
    };

    crate::brain::types::EvidenceCalibration {
        confidence_score,
        confidence_band,
        abstention_recommended,
        abstention_reason,
        top_score: (top_score * 1000.0).round() / 1000.0,
        score_margin: (score_margin * 1000.0).round() / 1000.0,
        query_term_coverage: (query_term_coverage * 1000.0).round() / 1000.0,
    }
}

fn extract_calibration_terms(text: &str) -> HashSet<String> {
    let mut terms = HashSet::new();
    for tok in super::tokenizer::tokenize(text) {
        let len = tok.chars().count();
        if tok.is_ascii() {
            if len >= 2
                && !matches!(
                    tok.as_str(),
                    "the" | "and" | "for" | "with" | "from" | "that" | "this" | "what" | "how"
                        | "why" | "when" | "where" | "are" | "was" | "were" | "is" | "in" | "on"
                        | "of" | "to" | "do" | "does" | "did" | "can" | "our" | "your" | "about"
                )
            {
                terms.insert(tok);
            }
        } else if len >= 2 {
            let chars: Vec<char> = tok.chars().collect();
            if chars.iter().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(c)) && chars.len() >= 3 {
                for w in chars.windows(3) {
                    terms.insert(w.iter().collect());
                }
            }
            terms.insert(tok);
        }
    }
    terms
}

fn empty_response(req: &RagQueryRequest, started: Instant) -> RagQueryResponse {
    RagQueryResponse {
        query: req.query.clone(),
        mode: req.mode,
        hits: Vec::new(),
        packed_context: pack_hits(&[], req.max_context_tokens),
        total_candidates: 0,
        elapsed_ms: elapsed_ms(started),
        calibration: Some(calibrate_retrieval_evidence(&req.query, &[])),
    }
}

const SUPERSEDED_PENALTY_FACTOR: f64 = 0.65;

/// Applies a deterministic freshness demotion (`0.65x`) to RAG hits whose
/// `chunk.doc_id` belongs to `superseded_doc_ids` (for example, documents backing
/// superseded/deprecated bi-temporal facts), re-sorts hits descending by `score`,
/// and renumbers `rank` (`1..=n`) and `citation_id` (`"[1]"..="[n]"`).
pub fn apply_freshness_rerank(hits: &mut [RagHit], superseded_doc_ids: &HashSet<String>) {
    if hits.is_empty() || superseded_doc_ids.is_empty() {
        return;
    }

    for hit in hits.iter_mut() {
        hit.score = sanitize_score(hit.score);
        if superseded_doc_ids.contains(&hit.chunk.doc_id) {
            hit.score *= SUPERSEDED_PENALTY_FACTOR;
        }
    }

    hits.sort_by(|a, b| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| a.rank.cmp(&b.rank))
            .then_with(|| a.chunk.id.cmp(&b.chunk.id))
    });

    for (idx, hit) in hits.iter_mut().enumerate() {
        let rank = idx + 1;
        hit.rank = rank;
        hit.citation_id = format!("[{rank}]");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;

    fn make_chunk(id: &str, title: &str, text: &str, created_at: &str) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: format!("doc-{id}"),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "default".to_string(),
            source: "notes".to_string(),
            source_path: None,
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: text.split_whitespace().count().max(1),
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: created_at.to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    #[test]
    fn test_bm25_vs_vector_vs_hybrid_rrf() {
        let chunks = vec![
            make_chunk(
                "c_bm25",
                "Lexical Overview",
                "BM25 keyword scoring details",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "c_vec",
                "Dense Overview",
                "Semantic embedding space details",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "c_both",
                "Consensus Document",
                "Covers both lexical and dense signals",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "c_low",
                "Tail Document",
                "Background appendix notes",
                "2026-12-20T00:00:00Z",
            ),
        ];

        let bm25_pool = vec![
            ("c_bm25".to_string(), 9.5, vec!["hybrid".to_string()]),
            ("c_both".to_string(), 8.0, vec!["hybrid".to_string()]),
            ("c_low".to_string(), 2.0, vec!["hybrid".to_string()]),
        ];
        let vec_pool = vec![
            ("c_vec".to_string(), 0.94),
            ("c_both".to_string(), 0.91),
            ("c_low".to_string(), 0.40),
        ];

        // 1. BM25-only mode
        let bm25_req = RagQueryRequest {
            query: "hybrid search".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 5,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let bm25_resp = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &bm25_req,
            Instant::now(),
        );
        assert_eq!(bm25_resp.total_candidates, 3);
        assert_eq!(bm25_resp.hits.len(), 3);
        assert_eq!(bm25_resp.hits[0].chunk.id, "c_bm25");
        assert_eq!(bm25_resp.hits[0].rank, 1);
        assert_eq!(bm25_resp.hits[0].citation_id, "[1]");
        assert!((bm25_resp.hits[0].bm25_score - 9.5).abs() < 1e-9);
        assert!(bm25_resp.hits[0].vector_score.abs() < 1e-9);
        assert!(bm25_resp.hits.iter().all(|h| h.chunk.id != "c_vec"));

        // 2. Vector-only mode
        let vec_req = RagQueryRequest {
            query: "hybrid search".to_string(),
            mode: RetrievalMode::Vector,
            top_k: 5,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let vec_resp = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &vec_req,
            Instant::now(),
        );
        assert_eq!(vec_resp.total_candidates, 3);
        assert_eq!(vec_resp.hits[0].chunk.id, "c_vec");
        assert!((vec_resp.hits[0].vector_score - 0.94).abs() < 1e-9);
        assert!(vec_resp.hits[0].bm25_score.abs() < 1e-9);
        assert!(vec_resp.hits.iter().all(|h| h.chunk.id != "c_bm25"));

        // 3. Hybrid RRF (alpha = 0.5): consensus hit `c_both` beats single-channel rank-1 hits
        let hybrid_req = RagQueryRequest {
            query: "hybrid search".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            alpha: 0.5,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let hybrid_resp = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &hybrid_req,
            Instant::now(),
        );
        assert_eq!(hybrid_resp.total_candidates, 4);
        assert_eq!(hybrid_resp.hits[0].chunk.id, "c_both");
        assert_eq!(hybrid_resp.hits[0].citation_id, "[1]");
        assert_eq!(hybrid_resp.hits[1].citation_id, "[2]");
        assert!(hybrid_resp.hits[0].score > 0.0 && hybrid_resp.hits[0].score <= 1.0);
        assert!(hybrid_resp.packed_context.chunks_included > 0);
        assert!(!hybrid_resp.packed_context.text.is_empty());

        // 4. Alpha favoring vector (0.85) lifts `c_vec` above `c_bm25`
        let vec_biased_req = RagQueryRequest {
            alpha: 0.85,
            ..hybrid_req.clone()
        };
        let vec_biased = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &vec_biased_req,
            Instant::now(),
        );
        let pos_vec = vec_biased
            .hits
            .iter()
            .position(|h| h.chunk.id == "c_vec")
            .unwrap();
        let pos_bm25 = vec_biased
            .hits
            .iter()
            .position(|h| h.chunk.id == "c_bm25")
            .unwrap();
        assert!(pos_vec < pos_bm25);

        // 5. Alpha favoring BM25 (0.15) lifts `c_bm25` above `c_vec`
        let bm25_biased_req = RagQueryRequest {
            alpha: 0.15,
            ..hybrid_req
        };
        let bm25_biased = retrieve_from_pools(
            &chunks,
            bm25_pool,
            vec_pool,
            |_| None,
            &bm25_biased_req,
            Instant::now(),
        );
        let pos_vec_2 = bm25_biased
            .hits
            .iter()
            .position(|h| h.chunk.id == "c_vec")
            .unwrap();
        let pos_bm25_2 = bm25_biased
            .hits
            .iter()
            .position(|h| h.chunk.id == "c_bm25")
            .unwrap();
        assert!(pos_bm25_2 < pos_vec_2);
    }

    #[test]
    fn test_metadata_filtering() {
        let mut base = make_chunk(
            "c1",
            "Target Note",
            "Rust RAG architecture",
            "2026-06-15T10:00:00Z",
        );
        base.namespace = "Work".to_string();
        base.source = "Obsidian".to_string();
        base.kind = BrainDocKind::ObsidianNote;
        base.tags = vec![
            "Rust".to_string(),
            "RAG".to_string(),
            "Architecture".to_string(),
        ];

        let mut wrong_ns = base.clone();
        wrong_ns.id = "c2".to_string();
        wrong_ns.namespace = "personal".to_string();

        let mut wrong_kind = base.clone();
        wrong_kind.id = "c3".to_string();
        wrong_kind.kind = BrainDocKind::CodeFile;

        let mut too_old = base.clone();
        too_old.id = "c4".to_string();
        too_old.created_at = "2025-01-01T00:00:00Z".to_string();

        let mut missing_ts = base.clone();
        missing_ts.id = "c5".to_string();
        missing_ts.created_at = String::new();

        let mut missing_tag = base.clone();
        missing_tag.id = "c6".to_string();
        missing_tag.tags = vec!["rust".to_string()];

        let mut wrong_source = base.clone();
        wrong_source.id = "c7".to_string();
        wrong_source.source = "claude".to_string();

        let chunks = vec![
            base,
            wrong_ns,
            wrong_kind,
            too_old,
            missing_ts,
            missing_tag,
            wrong_source,
        ];

        let bm25_pool: Vec<(String, f64, Vec<String>)> = chunks
            .iter()
            .enumerate()
            .map(|(i, c)| (c.id.clone(), 10.0 - i as f64, vec!["rag".to_string()]))
            .collect();

        let req = RagQueryRequest {
            query: "rust rag".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 10,
            namespace: Some("work".to_string()),
            source: Some("obsidian".to_string()),
            kind: Some(BrainDocKind::ObsidianNote),
            tags: vec!["RUST".to_string(), "rag".to_string()],
            after: Some("2026-01-01T00:00:00Z".to_string()),
            before: Some("2026-12-31T23:59:59Z".to_string()),
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };

        let resp =
            retrieve_from_pools(&chunks, bm25_pool, Vec::new(), |_| None, &req, Instant::now());
        assert_eq!(resp.total_candidates, 1);
        assert_eq!(resp.hits.len(), 1);
        assert_eq!(resp.hits[0].chunk.id, "c1");
    }

    #[test]
    fn test_mmr_diversity_vectors_and_thai_jaccard_fallback() {
        // Part A: Vector cosine similarity MMR
        let chunks = vec![
            make_chunk(
                "c1",
                "Chunk A",
                "First discussion of vector indexing",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "c2_dup",
                "Chunk A Duplicate",
                "Near duplicate discussion of vector indexing",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "c3_diverse",
                "Chunk B",
                "Completely distinct perspective on latency tuning",
                "2026-12-20T00:00:00Z",
            ),
        ];

        let vec_a: &[f32] = &[1.0, 0.0, 0.0];
        let vec_a_dup: &[f32] = &[0.995, 0.1, 0.0];
        let vec_b: &[f32] = &[0.0, 1.0, 0.0];
        let lookup = |id: &str| match id {
            "c1" => Some(vec_a),
            "c2_dup" => Some(vec_a_dup),
            "c3_diverse" => Some(vec_b),
            _ => None,
        };

        let bm25_pool = vec![
            ("c1".to_string(), 10.0, vec!["index".to_string()]),
            ("c2_dup".to_string(), 9.8, vec!["index".to_string()]),
            ("c3_diverse".to_string(), 9.0, vec!["index".to_string()]),
        ];

        // Pure relevance (lambda = 1.0) keeps near-duplicate at rank 2
        let pure_req = RagQueryRequest {
            query: "vector indexing".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 2,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let pure_resp = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            Vec::new(),
            lookup,
            &pure_req,
            Instant::now(),
        );
        assert_eq!(pure_resp.hits.len(), 2);
        assert_eq!(pure_resp.hits[0].chunk.id, "c1");
        assert_eq!(pure_resp.hits[1].chunk.id, "c2_dup");

        // Diversified MMR (lambda = 0.5) promotes `c3_diverse` ahead of `c2_dup`
        let diverse_req = RagQueryRequest {
            mmr_lambda: 0.5,
            ..pure_req
        };
        let diverse_resp = retrieve_from_pools(
            &chunks,
            bm25_pool,
            Vec::new(),
            lookup,
            &diverse_req,
            Instant::now(),
        );
        assert_eq!(diverse_resp.hits.len(), 2);
        assert_eq!(diverse_resp.hits[0].chunk.id, "c1");
        assert_eq!(diverse_resp.hits[1].chunk.id, "c3_diverse");
        assert_eq!(diverse_resp.hits[1].rank, 2);
        assert_eq!(diverse_resp.hits[1].citation_id, "[2]");

        // Part B: Fallback to UTF-8 / Thai-safe Jaccard when vectors are absent
        let thai_chunks = vec![
            make_chunk(
                "t1",
                "สถาปัตยกรรม",
                "การออกแบบระบบค้นหาความรู้ภาษาไทยด้วยอัลกอริทึมไฮบริด",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "t2_dup",
                "สถาปัตยกรรมเพิ่มเติม",
                "การออกแบบระบบค้นหาความรู้ภาษาไทยด้วยอัลกอริทึมไฮบริดฉบับสรุป",
                "2026-12-20T00:00:00Z",
            ),
            make_chunk(
                "t3_diverse",
                "การวัดผล",
                "ตัวชี้วัดความแม่นยำและเวลาตอบสนองของเครื่องมือประเมินผล",
                "2026-12-20T00:00:00Z",
            ),
        ];
        let thai_pool = vec![
            ("t1".to_string(), 10.0, vec![]),
            ("t2_dup".to_string(), 9.9, vec![]),
            ("t3_diverse".to_string(), 9.2, vec![]),
        ];
        let thai_req = RagQueryRequest {
            query: "ค้นหา".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 2,
            mmr_lambda: 0.5,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let thai_resp = retrieve_from_pools(
            &thai_chunks,
            thai_pool,
            Vec::new(),
            |_| None,
            &thai_req,
            Instant::now(),
        );
        assert_eq!(thai_resp.hits.len(), 2);
        assert_eq!(thai_resp.hits[0].chunk.id, "t1");
        assert_eq!(thai_resp.hits[1].chunk.id, "t3_diverse");
    }

    #[test]
    fn test_recency_boost_and_exact_title_bonus() {
        let now = Utc::now();
        let old_ts = (now - Duration::days(365)).to_rfc3339();
        let fresh_ts = (now - Duration::days(1)).to_rfc3339();

        let chunks = vec![
            make_chunk(
                "c_old",
                "Old Architecture Note",
                "General retrieval notes",
                &old_ts,
            ),
            make_chunk(
                "c_new",
                "Fresh Architecture Note",
                "General retrieval notes",
                &fresh_ts,
            ),
        ];

        let bm25_pool = vec![
            ("c_old".to_string(), 9.0, vec!["notes".to_string()]),
            ("c_new".to_string(), 8.8, vec!["notes".to_string()]),
        ];
        let vec_pool = vec![("c_old".to_string(), 0.90), ("c_new".to_string(), 0.89)];

        // Without recency boost, rank-1 `c_old` stays first
        let no_boost_req = RagQueryRequest {
            query: "retrieval".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 2,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let no_boost = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &no_boost_req,
            Instant::now(),
        );
        assert_eq!(no_boost.hits[0].chunk.id, "c_old");

        // With recency boost enabled, much newer `c_new` overtakes `c_old`
        let boost_req = RagQueryRequest {
            recency_boost: true,
            ..no_boost_req
        };
        let boosted = retrieve_from_pools(
            &chunks,
            bm25_pool,
            vec_pool,
            |_| None,
            &boost_req,
            Instant::now(),
        );
        assert_eq!(boosted.hits[0].chunk.id, "c_new");
        assert!(boosted.hits[0].score > boosted.hits[1].score);

        // Exact title/text bonus (with Thai zero-width space stripping)
        let title_chunks = vec![
            make_chunk(
                "no_exact",
                "General Guide",
                "Some related overview",
                &fresh_ts,
            ),
            make_chunk(
                "exact_title",
                "คู่มือ\u{200B}ปัญญาฟอร์จ",
                "รายละเอียด คู่มือปัญญาฟอร์จ ฉบับสมบูรณ์",
                &fresh_ts,
            ),
        ];
        let title_bm25 = vec![
            ("no_exact".to_string(), 10.0, vec![]),
            ("exact_title".to_string(), 9.5, vec![]),
        ];
        let title_req = RagQueryRequest {
            query: "คู่มือปัญญาฟอร์จ".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 2,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let title_resp = retrieve_from_pools(
            &title_chunks,
            title_bm25,
            Vec::new(),
            |_| None,
            &title_req,
            Instant::now(),
        );
        assert_eq!(title_resp.hits[0].chunk.id, "exact_title");
    }

    #[test]
    fn test_empty_and_edge_cases() {
        let chunks = vec![make_chunk("c1", "Title", "Body text", "2026-12-20T00:00:00Z")];

        // top_k = 0 returns empty hits
        let zero_req = RagQueryRequest {
            query: "body".to_string(),
            top_k: 0,
            ..RagQueryRequest::default()
        };
        let zero_resp = retrieve_from_pools(
            &chunks,
            vec![("c1".to_string(), 5.0, vec![])],
            Vec::new(),
            |_| None,
            &zero_req,
            Instant::now(),
        );
        assert!(zero_resp.hits.is_empty());
        assert_eq!(zero_resp.total_candidates, 0);
        assert_eq!(zero_resp.packed_context.chunks_included, 0);

        // NaN parameters and duplicate candidate IDs are handled cleanly
        let edge_req = RagQueryRequest {
            query: "body".to_string(),
            mode: RetrievalMode::GraphHybrid,
            top_k: 5,
            alpha: f64::NAN,
            mmr_lambda: f64::NAN,
            ..RagQueryRequest::default()
        };
        let edge_resp = retrieve_from_pools(
            &chunks,
            vec![
                ("c1".to_string(), 5.0, vec!["body".to_string()]),
                ("c1".to_string(), 1.0, vec!["dup".to_string()]),
            ],
            vec![("c1".to_string(), f64::NAN)],
            |_| None,
            &edge_req,
            Instant::now(),
        );
        assert_eq!(edge_resp.total_candidates, 1);
        assert_eq!(edge_resp.hits.len(), 1);
        assert!(edge_resp.hits[0].score.is_finite());
        assert!(edge_resp.hits[0].vector_score.abs() < 1e-9);
        assert_eq!(edge_resp.hits[0].matched_terms, vec!["body".to_string()]);
    }

    fn make_hit(
        rank: usize,
        chunk: BrainChunk,
        score: f64,
        bm25_score: f64,
        vector_score: f64,
        graph_score: f64,
        matched_terms: Vec<String>,
    ) -> RagHit {
        RagHit {
            rank,
            chunk,
            score,
            bm25_score,
            vector_score,
            graph_score,
            citation_id: format!("[{rank}]"),
            matched_terms,
        }
    }

    #[test]
    fn test_stitch_adjacent_hits() {
        // 1. Consecutive sibling hits (chunk 0 + chunk 1) merge cleanly and re-rank citations.
        let mut c0 = make_chunk("a0", "Code Doc", "fn parse() {", "2026-12-20T00:00:00Z");
        c0.doc_id = "doc-code".to_string();
        c0.chunk_index = 0;
        c0.total_chunks = 3;
        c0.token_estimate = 320;
        c0.char_start = 0;
        c0.char_end = 12;

        let mut c1 = make_chunk("a1", "Code Doc", "    Ok(())\n}", "2026-12-20T00:00:00Z");
        c1.doc_id = "doc-code".to_string();
        c1.chunk_index = 1;
        c1.total_chunks = 3;
        c1.token_estimate = 280;
        c1.char_start = 13;
        c1.char_end = 25;

        let other = make_chunk("b0", "Other Doc", "Unrelated note", "2026-12-20T00:00:00Z");
        let all_chunks = vec![c0.clone(), c1.clone(), other.clone()];

        let hits = vec![
            make_hit(1, c0.clone(), 0.92, 9.0, 0.85, 0.0, vec!["parse".to_string()]),
            make_hit(2, other, 0.85, 7.5, 0.70, 0.0, vec!["note".to_string()]),
            make_hit(3, c1.clone(), 0.80, 6.0, 0.65, 0.0, vec!["ok".to_string()]),
        ];

        let stitched = stitch_adjacent_hits(hits, &all_chunks);
        assert_eq!(stitched.len(), 2);
        assert_eq!(stitched[0].rank, 1);
        assert_eq!(stitched[0].citation_id, "[1]");
        assert_eq!(stitched[0].chunk.id, "a0");
        assert_eq!(stitched[0].chunk.text, "fn parse() {\n    Ok(())\n}");
        assert_eq!(stitched[0].chunk.token_estimate, 600);
        assert_eq!(stitched[0].chunk.char_start, 0);
        assert_eq!(stitched[0].chunk.char_end, 25);
        assert_eq!(
            stitched[0].matched_terms,
            vec!["parse".to_string(), "ok".to_string()]
        );
        assert_eq!(stitched[1].rank, 2);
        assert_eq!(stitched[1].citation_id, "[2]");
        assert_eq!(stitched[1].chunk.id, "b0");

        // 2. Higher-ranked later sibling (chunk 1 at rank 1, chunk 0 at rank 2) keeps
        // rank-1 identity/score while preserving document order in merged text.
        let reverse_hits = vec![
            make_hit(1, c1.clone(), 0.95, 9.5, 0.90, 0.0, vec!["ok".to_string()]),
            make_hit(2, c0.clone(), 0.78, 6.0, 0.60, 0.0, vec!["parse".to_string()]),
        ];
        let reverse_stitched = stitch_adjacent_hits(reverse_hits, &all_chunks);
        assert_eq!(reverse_stitched.len(), 1);
        assert_eq!(reverse_stitched[0].chunk.id, "a1");
        assert!((reverse_stitched[0].score - 0.95).abs() < 1e-9);
        assert_eq!(reverse_stitched[0].chunk.chunk_index, 0);
        assert_eq!(reverse_stitched[0].chunk.text, "fn parse() {\n    Ok(())\n}");
        assert_eq!(reverse_stitched[0].citation_id, "[1]");

        // 3. Respects the 900-token ceiling: oversized consecutive chunks stay separate.
        let mut big0 = c0.clone();
        big0.token_estimate = 500;
        let mut big1 = c1;
        big1.token_estimate = 450;
        let oversized = stitch_adjacent_hits(
            vec![
                make_hit(1, big0, 0.90, 8.0, 0.0, 0.0, vec![]),
                make_hit(2, big1, 0.82, 7.0, 0.0, 0.0, vec![]),
            ],
            &[],
        );
        assert_eq!(oversized.len(), 2);
        assert_eq!(oversized[0].citation_id, "[1]");
        assert_eq!(oversized[1].citation_id, "[2]");

        // 4. Non-consecutive chunks (chunk 0 and chunk 2) do not merge.
        let mut c2 = make_chunk("a2", "Code Doc", "// footer", "2026-12-20T00:00:00Z");
        c2.doc_id = "doc-code".to_string();
        c2.chunk_index = 2;
        c2.total_chunks = 3;
        c2.token_estimate = 50;
        let gapped = stitch_adjacent_hits(
            vec![
                make_hit(1, c0, 0.90, 8.0, 0.0, 0.0, vec![]),
                make_hit(2, c2, 0.80, 7.0, 0.0, 0.0, vec![]),
            ],
            &all_chunks,
        );
        assert_eq!(gapped.len(), 2);

        // 5. End-to-end retrieval stitches consecutive hits before packing context.
        let req = RagQueryRequest {
            query: "parse".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 3,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let resp = retrieve_from_pools(
            &all_chunks,
            vec![
                ("a0".to_string(), 9.0, vec!["parse".to_string()]),
                ("a1".to_string(), 8.5, vec!["ok".to_string()]),
                ("b0".to_string(), 7.0, vec!["note".to_string()]),
            ],
            Vec::new(),
            |_| None,
            &req,
            Instant::now(),
        );
        assert_eq!(resp.hits.len(), 2);
        assert_eq!(resp.hits[0].chunk.text, "fn parse() {\n    Ok(())\n}");
        assert_eq!(resp.hits[1].citation_id, "[2]");
    }

    #[test]
    fn test_quoted_phrase_and_backtick_identifier_boost() {
        let ts = "2026-12-20T00:00:00Z";

        // Part A: Exact quoted phrase boost lifts lower-ranked matching chunk.
        let phrase_chunks = vec![
            make_chunk(
                "c_generic",
                "Search Overview",
                "Fusion methods combine lexical and dense signals.",
                ts,
            ),
            make_chunk(
                "c_phrase",
                "Retriever Spec",
                "This module uses Hybrid  Fusion across BM25 and dense vectors.",
                ts,
            ),
        ];
        let phrase_req = RagQueryRequest {
            query: "how does \"hybrid fusion\" rank results".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 2,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let phrase_resp = retrieve_from_pools(
            &phrase_chunks,
            vec![
                ("c_generic".to_string(), 10.0, vec!["fusion".to_string()]),
                ("c_phrase".to_string(), 9.0, vec!["fusion".to_string()]),
            ],
            Vec::new(),
            |_| None,
            &phrase_req,
            Instant::now(),
        );
        assert_eq!(phrase_resp.hits[0].chunk.id, "c_phrase");
        assert!(phrase_resp.hits[0].score > phrase_resp.hits[1].score);

        // Part B: Exact backticked identifier boost respects identifier boundaries
        // (matching `retrieve_hybrid(...)` without falsely matching `retrieve_hybrid_v2`).
        let ident_chunks = vec![
            make_chunk(
                "c_partial_ident",
                "Legacy Wrapper",
                "Calls retrieve_hybrid_v2 for legacy compatibility.",
                ts,
            ),
            make_chunk(
                "c_exact_ident",
                "Core Retriever",
                "pub fn retrieve_hybrid(chunks: &[BrainChunk]) -> RagQueryResponse",
                ts,
            ),
        ];
        let ident_req = RagQueryRequest {
            query: "signature of `retrieve_hybrid` function".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 2,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let ident_resp = retrieve_from_pools(
            &ident_chunks,
            vec![
                (
                    "c_partial_ident".to_string(),
                    10.0,
                    vec!["retrieve".to_string()],
                ),
                (
                    "c_exact_ident".to_string(),
                    8.5,
                    vec!["retrieve".to_string()],
                ),
            ],
            Vec::new(),
            |_| None,
            &ident_req,
            Instant::now(),
        );
        assert_eq!(ident_resp.hits[0].chunk.id, "c_exact_ident");
        assert!(ident_resp.hits[0].score > ident_resp.hits[1].score);

        // Part C: Combined quoted phrase + backticked identifier beats single-match and none.
        let combo_chunks = vec![
            make_chunk("c_none", "Notes", "General pipeline notes.", ts),
            make_chunk(
                "c_only_phrase",
                "Notes",
                "Explains token budget packing in detail.",
                ts,
            ),
            make_chunk(
                "c_both",
                "Notes",
                "Token budget packing operates on Vec<RagHit> cleanly.",
                ts,
            ),
        ];
        let combo_req = RagQueryRequest {
            query: "\"token budget packing\" for `RagHit`".to_string(),
            mode: RetrievalMode::Bm25,
            top_k: 3,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let combo_resp = retrieve_from_pools(
            &combo_chunks,
            vec![
                ("c_none".to_string(), 10.0, vec!["notes".to_string()]),
                ("c_only_phrase".to_string(), 9.0, vec!["notes".to_string()]),
                ("c_both".to_string(), 8.0, vec!["notes".to_string()]),
            ],
            Vec::new(),
            |_| None,
            &combo_req,
            Instant::now(),
        );
        assert_eq!(combo_resp.hits[0].chunk.id, "c_both");
        assert_eq!(combo_resp.hits[1].chunk.id, "c_only_phrase");
        assert_eq!(combo_resp.hits[2].chunk.id, "c_none");
    }

    #[test]
    fn test_explain_hit() {
        let chunk = make_chunk("c1", "Doc", "Body text", "2026-12-20T00:00:00Z");

        // 1. BM25 dominant
        let bm25_hit = make_hit(
            1,
            chunk.clone(),
            0.88,
            9.5,
            0.0,
            0.0,
            vec!["rust".to_string(), "bm25".to_string()],
        );
        let bm25_exp = explain_hit(&bm25_hit);
        assert_eq!(bm25_exp.dominant_signal, "bm25");
        assert!((bm25_exp.final_score - 0.88).abs() < 1e-9);
        assert!((bm25_exp.bm25_score - 9.5).abs() < 1e-9);
        assert!(bm25_exp.summary.contains("BM25"));
        assert!(bm25_exp.summary.contains("rust, bm25"));

        // 2. Vector dominant
        let vec_hit = make_hit(1, chunk.clone(), 0.86, 0.0, 0.93, 0.0, vec![]);
        let vec_exp = explain_hit(&vec_hit);
        assert_eq!(vec_exp.dominant_signal, "vector");
        assert!(vec_exp.summary.contains("vector"));

        // 3. Hybrid multi-signal
        let hybrid_hit = make_hit(
            1,
            chunk.clone(),
            0.94,
            8.0,
            0.91,
            0.0,
            vec!["hybrid".to_string()],
        );
        let hybrid_exp = explain_hit(&hybrid_hit);
        assert_eq!(hybrid_exp.dominant_signal, "hybrid");
        assert!(hybrid_exp.summary.contains("Hybrid"));

        // 4. Graph dominant (both pure graph and graph-dominated mixed)
        let graph_hit = make_hit(1, chunk.clone(), 0.85, 0.0, 0.0, 0.85, vec![]);
        let graph_exp = explain_hit(&graph_hit);
        assert_eq!(graph_exp.dominant_signal, "graph");
        assert!(graph_exp.summary.contains("graph"));

        let graph_mixed = make_hit(1, chunk.clone(), 0.80, 0.1, 0.05, 0.90, vec![]);
        assert_eq!(explain_hit(&graph_mixed).dominant_signal, "graph");

        // 5. NaN safety and JSON serde roundtrip
        let nan_hit = make_hit(1, chunk, f64::NAN, f64::NAN, -0.2, f64::INFINITY, vec![]);
        let nan_exp = explain_hit(&nan_hit);
        assert_eq!(nan_exp.dominant_signal, "hybrid");
        assert!(nan_exp.final_score.abs() < 1e-9);
        assert!(nan_exp.bm25_score.abs() < 1e-9);
        assert!(nan_exp.vector_score.abs() < 1e-9);
        assert!(nan_exp.graph_score.abs() < 1e-9);

        let serialized = serde_json::to_string(&hybrid_exp).unwrap();
        let deserialized: ScoreExplanation = serde_json::from_str(&serialized).unwrap();
        assert_eq!(deserialized, hybrid_exp);
    }

    #[test]
    fn test_classify_query_intent_english_and_thai() {
        // 1. ExactLookup (English + Thai)
        assert_eq!(
            classify_query_intent("find \"hybrid fusion\" in notes"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("open src/rag/retriever.rs"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("check https://docs.rs/chrono/latest"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("how to fix rustc E0502 borrow error"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("API returned HTTP 429 rate limit"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("compare org/model and BAAI/bge-m3"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("ค้นหาคำว่า \"การค้นหาแบบผสม\" ในบันทึก"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("ช่วยดูไฟล์ src/rag/retriever.rs ให้หน่อย"),
            QueryIntent::ExactLookup
        );
        assert_eq!(
            classify_query_intent("เจอ HTTP 429 ตอนเรียกโมเดลแก้ยังไง"),
            QueryIntent::ExactLookup
        );

        // 2. CodeSymbol (English + Thai)
        assert_eq!(
            classify_query_intent("signature of `retrieve_hybrid`"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("how does mmr_lambda affect ranking"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("explain RagQueryRequest fields"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("usage of RetrievalMode::Hybrid"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("fn main entrypoint"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("struct BrainChunk definition"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("class Retriever in python"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("def rank_hits helper"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("async runtime cancellation"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("อธิบายฟังก์ชัน retrieve_hybrid และ RagHit"),
            QueryIntent::CodeSymbol
        );
        assert_eq!(
            classify_query_intent("ใช้ async ในรัสท์อย่างไร"),
            QueryIntent::CodeSymbol
        );

        // 3. TemporalRecent (English + Thai)
        assert_eq!(
            classify_query_intent("what are the latest updates"),
            QueryIntent::TemporalRecent
        );
        assert_eq!(
            classify_query_intent("show recent notes from yesterday"),
            QueryIntent::TemporalRecent
        );
        assert_eq!(
            classify_query_intent("tasks completed today and last week"),
            QueryIntent::TemporalRecent
        );
        assert_eq!(
            classify_query_intent("อัปเดตล่าสุดของโปรเจกต์คืออะไร"),
            QueryIntent::TemporalRecent
        );
        assert_eq!(
            classify_query_intent("สรุปงานที่ทำเมื่อวานและวันนี้"),
            QueryIntent::TemporalRecent
        );
        assert_eq!(
            classify_query_intent("มีบันทึกใหม่อะไรบ้างในสัปดาห์นี้"),
            QueryIntent::TemporalRecent
        );

        // 4. GraphRelational (English + Thai)
        assert_eq!(
            classify_query_intent("how does the retriever connect to the packer"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("what is the relationship between chunks and docs"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("which modules depends on vector search"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("give an architecture overview of the system"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("โมดูลนี้เกี่ยวข้องกับส่วนไหนบ้าง"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("ข้อมูลทั้งหมดเชื่อมโยงกันอย่างไร"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("อธิบายโครงสร้างของระบบค้นหา"),
            QueryIntent::GraphRelational
        );
        assert_eq!(
            classify_query_intent("ช่วยสรุปทั้งหมดขององค์ความรู้นี้"),
            QueryIntent::GraphRelational
        );

        // 5. SemanticConcept (English + Thai + edge cases without false positives)
        assert_eq!(
            classify_query_intent("what is reciprocal rank fusion"),
            QueryIntent::SemanticConcept
        );
        assert_eq!(
            classify_query_intent("explain the default structure of BM25 and/or dense scoring"),
            QueryIntent::SemanticConcept
        );
        assert_eq!(
            classify_query_intent("why is HTTP/2 faster than HTTP/1.1"),
            QueryIntent::SemanticConcept
        );
        assert_eq!(
            classify_query_intent("อธิบายหลักการทำงานของการค้นหาเชิงความหมาย"),
            QueryIntent::SemanticConcept
        );
        assert_eq!(classify_query_intent("   "), QueryIntent::SemanticConcept);
    }

    #[test]
    fn test_recommended_alpha_for_intent_and_serde() {
        let cases = [
            (QueryIntent::ExactLookup, 0.25, "\"exact_lookup\""),
            (QueryIntent::CodeSymbol, 0.30, "\"code_symbol\""),
            (QueryIntent::TemporalRecent, 0.45, "\"temporal_recent\""),
            (QueryIntent::GraphRelational, 0.55, "\"graph_relational\""),
            (QueryIntent::SemanticConcept, 0.60, "\"semantic_concept\""),
        ];

        for (intent, expected_alpha, expected_json) in cases {
            assert!((recommended_alpha_for_intent(intent) - expected_alpha).abs() < 1e-9);
            let encoded = serde_json::to_string(&intent).unwrap();
            assert_eq!(encoded, expected_json);
            let decoded: QueryIntent = serde_json::from_str(&encoded).unwrap();
            assert_eq!(decoded, intent);
        }

        // Alpha increases monotonically from exact lexical lookup to semantic concept.
        assert!(
            recommended_alpha_for_intent(QueryIntent::ExactLookup)
                < recommended_alpha_for_intent(QueryIntent::CodeSymbol)
        );
        assert!(
            recommended_alpha_for_intent(QueryIntent::CodeSymbol)
                < recommended_alpha_for_intent(QueryIntent::TemporalRecent)
        );
        assert!(
            recommended_alpha_for_intent(QueryIntent::TemporalRecent)
                < recommended_alpha_for_intent(QueryIntent::GraphRelational)
        );
        assert!(
            recommended_alpha_for_intent(QueryIntent::GraphRelational)
                < recommended_alpha_for_intent(QueryIntent::SemanticConcept)
        );
    }

    #[test]
    fn test_retrieve_adaptive_tunes_alpha_and_preserves_overrides() {
        let now = Utc::now();
        let old_ts = (now - Duration::days(365)).to_rfc3339();
        let fresh_ts = (now - Duration::days(1)).to_rfc3339();

        let chunks = vec![
            make_chunk(
                "c_code",
                "Retriever Source",
                "Core implementation in src/rag/retriever.rs for hybrid retrieval and reciprocal rank fusion",
                &fresh_ts,
            ),
            make_chunk(
                "c_other",
                "Orchard Inventory",
                "banana mango papaya guava lychee harvest schedule",
                &fresh_ts,
            ),
        ];
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);

        // 1. Default alpha (0.5) on ExactLookup query tunes alpha to 0.25.
        let exact_default_req = RagQueryRequest {
            query: "open src/rag/retriever.rs".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            alpha: 0.5,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let (exact_adaptive, exact_intent) =
            retrieve_adaptive(&chunks, &bm25, &vectors, &exact_default_req);
        assert_eq!(exact_intent, QueryIntent::ExactLookup);

        let exact_expected = retrieve_hybrid(
            &chunks,
            &bm25,
            &vectors,
            &RagQueryRequest {
                alpha: recommended_alpha_for_intent(QueryIntent::ExactLookup),
                ..exact_default_req.clone()
            },
        );
        let exact_unadapted = retrieve_hybrid(&chunks, &bm25, &vectors, &exact_default_req);

        assert_eq!(exact_adaptive.hits.len(), exact_expected.hits.len());
        for (got, exp) in exact_adaptive.hits.iter().zip(&exact_expected.hits) {
            assert_eq!(got.chunk.id, exp.chunk.id);
            assert!((got.score - exp.score).abs() < 1e-12);
        }
        let adaptive_other_score = exact_adaptive
            .hits
            .iter()
            .find(|h| h.chunk.id == "c_other")
            .unwrap()
            .score;
        let unadapted_other_score = exact_unadapted
            .hits
            .iter()
            .find(|h| h.chunk.id == "c_other")
            .unwrap()
            .score;
        assert!(adaptive_other_score < unadapted_other_score);

        // 2. Explicit non-default alpha (0.85) is preserved without overriding.
        let override_req = RagQueryRequest {
            alpha: 0.85,
            ..exact_default_req
        };
        let (override_resp, override_intent) =
            retrieve_adaptive(&chunks, &bm25, &vectors, &override_req);
        assert_eq!(override_intent, QueryIntent::ExactLookup);
        let override_expected = retrieve_hybrid(&chunks, &bm25, &vectors, &override_req);
        assert_eq!(override_resp.hits.len(), override_expected.hits.len());
        for (got, exp) in override_resp.hits.iter().zip(&override_expected.hits) {
            assert_eq!(got.chunk.id, exp.chunk.id);
            assert!((got.score - exp.score).abs() < 1e-12);
        }
        let override_other_score = override_resp
            .hits
            .iter()
            .find(|h| h.chunk.id == "c_other")
            .unwrap()
            .score;
        assert!(override_other_score > unadapted_other_score);

        // 3. Default alpha (0.5) on SemanticConcept query tunes alpha upward to 0.60.
        let semantic_req = RagQueryRequest {
            query: "what is reciprocal rank fusion".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            alpha: 0.5,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let (semantic_adaptive, semantic_intent) =
            retrieve_adaptive(&chunks, &bm25, &vectors, &semantic_req);
        assert_eq!(semantic_intent, QueryIntent::SemanticConcept);
        let semantic_expected = retrieve_hybrid(
            &chunks,
            &bm25,
            &vectors,
            &RagQueryRequest {
                alpha: recommended_alpha_for_intent(QueryIntent::SemanticConcept),
                ..semantic_req.clone()
            },
        );
        let semantic_unadapted = retrieve_hybrid(&chunks, &bm25, &vectors, &semantic_req);
        for (got, exp) in semantic_adaptive.hits.iter().zip(&semantic_expected.hits) {
            assert_eq!(got.chunk.id, exp.chunk.id);
            assert!((got.score - exp.score).abs() < 1e-12);
        }
        let semantic_adaptive_other = semantic_adaptive
            .hits
            .iter()
            .find(|h| h.chunk.id == "c_other")
            .unwrap()
            .score;
        let semantic_unadapted_other = semantic_unadapted
            .hits
            .iter()
            .find(|h| h.chunk.id == "c_other")
            .unwrap()
            .score;
        assert!(semantic_adaptive_other > semantic_unadapted_other);

        // 4. TemporalRecent query automatically enables recency_boost even when caller passed false.
        let temporal_chunks = vec![
            make_chunk(
                "a_old",
                "Latest Project Updates",
                "latest project updates summary",
                &old_ts,
            ),
            make_chunk(
                "b_new",
                "Latest Project Updates",
                "latest project updates summary",
                &fresh_ts,
            ),
        ];
        let temporal_bm25 = Bm25Index::build(&temporal_chunks);
        let temporal_vectors = VectorIndex::build_local(&temporal_chunks, 64);
        let temporal_req = RagQueryRequest {
            query: "latest project updates".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 2,
            alpha: 0.5,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let baseline_temporal = retrieve_hybrid(
            &temporal_chunks,
            &temporal_bm25,
            &temporal_vectors,
            &temporal_req,
        );
        assert_eq!(baseline_temporal.hits[0].chunk.id, "a_old");

        let (adaptive_temporal, temporal_intent) = retrieve_adaptive(
            &temporal_chunks,
            &temporal_bm25,
            &temporal_vectors,
            &temporal_req,
        );
        assert_eq!(temporal_intent, QueryIntent::TemporalRecent);
        assert_eq!(adaptive_temporal.hits[0].chunk.id, "b_new");
        assert!(adaptive_temporal.hits[0].score > adaptive_temporal.hits[1].score);
    }

    #[test]
    fn test_build_hit_snippets() {
        assert!(build_hit_snippets(&[], 80).is_empty());

        let ts = "2026-12-20T00:00:00Z";
        let english_long = make_chunk(
            "hit_en",
            "Long Guide",
            "Introductory background filler repeated to push the key section far from the start of the passage so the snippet window must slide forward. Later in the document we explain how hybrid fusion balances BM25 lexical precision with dense semantic recall cleanly.",
            ts,
        );
        let thai_long = make_chunk(
            "hit_th",
            "คู่มือภาษาไทย",
            "เนื้อหาเกริ่นนำทั่วไปของเอกสารฉบับนี้เพื่อทดสอบการตัดข้อความภาษาไทยอย่างปลอดภัยโดยไม่ตัดวรรณยุกต์หรือสระบนล่างขาดกลางคำ ส่วนสำคัญคือระบบค้นหาข้อมูลภาษาไทยแบบไฮบริดสำหรับคลังความรู้องค์กรที่รองรับการค้นหาทั้งคำตรงตัวและความหมาย",
            ts,
        );
        let short_chunk = make_chunk("hit_short", "Short Note", "Compact summary text.", ts);

        let hits = vec![
            make_hit(
                1,
                english_long,
                0.92,
                8.5,
                0.80,
                0.0,
                vec!["hybrid".to_string(), "fusion".to_string()],
            ),
            make_hit(
                2,
                thai_long,
                0.88,
                7.2,
                0.76,
                0.0,
                vec!["ไฮบริด".to_string()],
            ),
            make_hit(3, short_chunk, 0.70, 5.0, 0.50, 0.0, vec![]),
        ];

        let snippets = build_hit_snippets(&hits, 80);
        assert_eq!(snippets.len(), 3);

        assert_eq!(snippets[0].0, "hit_en");
        assert!(snippets[0].1.chars().count() <= 80);
        assert!(snippets[0].1.starts_with("..."));
        assert!(snippets[0].1.contains("hybrid fusion"));

        assert_eq!(snippets[1].0, "hit_th");
        assert!(snippets[1].1.chars().count() <= 80);
        assert!(snippets[1].1.starts_with("..."));
        assert!(snippets[1].1.contains("ไฮบริด"));

        assert_eq!(snippets[2].0, "hit_short");
        assert_eq!(snippets[2].1, "Compact summary text.");
    }

    #[test]
    fn test_top_k_zero_and_usize_max_clamping() {
        let ts = "2026-12-20T00:00:00Z";
        let total = MAX_TOP_K + 25;
        let chunks: Vec<BrainChunk> = (0..total)
            .map(|i| {
                make_chunk(
                    &format!("c{i:03}"),
                    &format!("Note {i}"),
                    &format!("hybrid retrieval benchmark entry {i}"),
                    ts,
                )
            })
            .collect();
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);

        // 1. top_k = 0 returns empty hits immediately across all retrieval entry points.
        let zero_req = RagQueryRequest {
            query: "hybrid retrieval".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 0,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let zero_hybrid = retrieve_hybrid(&chunks, &bm25, &vectors, &zero_req);
        assert!(zero_hybrid.hits.is_empty());
        assert_eq!(zero_hybrid.total_candidates, 0);
        assert_eq!(zero_hybrid.packed_context.chunks_included, 0);

        let (zero_adaptive, zero_intent) = retrieve_adaptive(&chunks, &bm25, &vectors, &zero_req);
        assert!(zero_adaptive.hits.is_empty());
        assert_eq!(zero_adaptive.total_candidates, 0);
        assert_eq!(zero_intent, QueryIntent::SemanticConcept);

        let qvec = vec![1.0_f32; 64];
        let zero_vec = retrieve_with_query_vector(&chunks, &bm25, &vectors, Some(&qvec), &zero_req);
        assert!(zero_vec.hits.is_empty());
        assert_eq!(zero_vec.total_candidates, 0);

        // 2. top_k = usize::MAX never OOMs and clamps cleanly to MAX_TOP_K.
        let max_req = RagQueryRequest {
            query: "hybrid retrieval".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: usize::MAX,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let max_hybrid = retrieve_hybrid(&chunks, &bm25, &vectors, &max_req);
        assert_eq!(max_hybrid.hits.len(), MAX_TOP_K);
        assert_eq!(max_hybrid.hits[0].rank, 1);
        assert_eq!(max_hybrid.hits[MAX_TOP_K - 1].rank, MAX_TOP_K);
        assert!(max_hybrid
            .hits
            .iter()
            .all(|h| h.score.is_finite() && (0.0..=1.0).contains(&h.score)));

        let (max_adaptive, _) = retrieve_adaptive(&chunks, &bm25, &vectors, &max_req);
        assert_eq!(max_adaptive.hits.len(), MAX_TOP_K);
    }

    #[test]
    fn test_non_finite_and_out_of_range_alpha_and_mmr_lambda() {
        let ts = "2026-12-20T00:00:00Z";
        let chunks = vec![
            make_chunk("c_bm25", "Lexical Doc", "BM25 keyword retrieval", ts),
            make_chunk("c_vec", "Semantic Doc", "Dense vector retrieval", ts),
            make_chunk("c_both", "Hybrid Doc", "Hybrid BM25 and vector retrieval", ts),
        ];
        let bm25_pool = vec![
            ("c_bm25".to_string(), 9.0, vec!["retrieval".to_string()]),
            ("c_both".to_string(), 7.5, vec!["retrieval".to_string()]),
        ];
        let vec_pool = vec![("c_vec".to_string(), 0.95), ("c_both".to_string(), 0.90)];

        let baseline_req = RagQueryRequest {
            query: "retrieval".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            alpha: DEFAULT_RRF_ALPHA,
            mmr_lambda: DEFAULT_MMR_LAMBDA,
            recency_boost: false,
            ..RagQueryRequest::default()
        };
        let baseline = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &baseline_req,
            Instant::now(),
        );

        // Non-finite alpha & mmr_lambda (NaN, +Inf, -Inf) fall back to defaults cleanly.
        for bad_alpha in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            for bad_lambda in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
                let req = RagQueryRequest {
                    alpha: bad_alpha,
                    mmr_lambda: bad_lambda,
                    ..baseline_req.clone()
                };
                let resp = retrieve_from_pools(
                    &chunks,
                    bm25_pool.clone(),
                    vec_pool.clone(),
                    |_| None,
                    &req,
                    Instant::now(),
                );
                assert_eq!(resp.hits.len(), baseline.hits.len());
                for (got, exp) in resp.hits.iter().zip(&baseline.hits) {
                    assert_eq!(got.chunk.id, exp.chunk.id);
                    assert!(got.score.is_finite());
                    assert!((got.score - exp.score).abs() < 1e-12);
                }
            }
        }

        // Out-of-range finite alpha clamps into [0.0, 1.0].
        let clamped_low = retrieve_from_pools(
            &chunks,
            bm25_pool.clone(),
            vec_pool.clone(),
            |_| None,
            &RagQueryRequest {
                alpha: -3.5,
                mmr_lambda: 2.5,
                ..baseline_req.clone()
            },
            Instant::now(),
        );
        assert_eq!(clamped_low.hits[0].chunk.id, "c_bm25");
        assert!(clamped_low.hits.iter().all(|h| h.score.is_finite()));

        let clamped_high = retrieve_from_pools(
            &chunks,
            bm25_pool,
            vec_pool,
            |_| None,
            &RagQueryRequest {
                alpha: 4.2,
                mmr_lambda: -1.5,
                ..baseline_req
            },
            Instant::now(),
        );
        assert_eq!(clamped_high.hits[0].chunk.id, "c_vec");
        assert!(clamped_high.hits.iter().all(|h| h.score.is_finite()));

        // retrieve_adaptive handles NaN/Inf alpha and mmr_lambda safely without NaN scores.
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);
        for bad in [f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let req = RagQueryRequest {
                query: "hybrid vector retrieval".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                alpha: bad,
                mmr_lambda: bad,
                recency_boost: false,
                ..RagQueryRequest::default()
            };
            let (resp, intent) = retrieve_adaptive(&chunks, &bm25, &vectors, &req);
            assert_eq!(intent, QueryIntent::SemanticConcept);
            assert!(!resp.hits.is_empty());
            assert!(resp
                .hits
                .iter()
                .all(|h| h.score.is_finite() && (0.0..=1.0).contains(&h.score)));
        }

        // Direct mmr_select with NaN scores and non-finite lambda never produces invalid indices.
        let mut cands = vec![
            ScoredCandidate {
                chunk: &chunks[0],
                score: f64::NAN,
                bm25_score: 0.0,
                vector_score: 0.0,
                matched_terms: Vec::new(),
            },
            ScoredCandidate {
                chunk: &chunks[1],
                score: 0.8,
                bm25_score: 0.0,
                vector_score: 0.0,
                matched_terms: Vec::new(),
            },
        ];
        let picked = mmr_select(&mut cands, usize::MAX, f64::NAN, |_| None);
        assert_eq!(picked.len(), 2);
        assert_eq!(cands[picked[0]].chunk.id, "c_vec");
        assert!(cands.iter().all(|c| c.score.is_finite()));
    }

    #[test]
    fn test_adversarial_regex_metachar_queries() {
        let ts = "2026-12-20T00:00:00Z";
        let chunks = vec![
            make_chunk(
                "c1",
                "Regex Guide",
                "Literal pattern (.*)+[a-z and anchors ^$ with backslash \\\\ notes.",
                ts,
            ),
            make_chunk(
                "c2",
                "Rust Retriever",
                "Hybrid BM25 and dense vector fusion module.",
                ts,
            ),
        ];
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);

        let adversarial_queries = [
            "(.*)+[a-z",
            "\\\\",
            "^$",
            "(a+)+$",
            "[a-z]{1,999999}",
            "\"(.*)+[a-z\"",
            "`(.*)+[a-z`",
            "(.*)\\[a-z]+",
        ];

        for query in adversarial_queries {
            let _intent = classify_query_intent(query);
            let req = RagQueryRequest {
                query: query.to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 5,
                recency_boost: false,
                ..RagQueryRequest::default()
            };
            let hybrid = retrieve_hybrid(&chunks, &bm25, &vectors, &req);
            assert!(hybrid
                .hits
                .iter()
                .all(|h| h.score.is_finite() && (0.0..=1.0).contains(&h.score)));

            let (adaptive, _) = retrieve_adaptive(&chunks, &bm25, &vectors, &req);
            assert!(adaptive
                .hits
                .iter()
                .all(|h| h.score.is_finite() && (0.0..=1.0).contains(&h.score)));
        }

        // Excessive repeated quoted phrases and backtick identifiers are capped safely.
        let many_phrases = (0..50)
            .map(|i| format!("\"phrase number {i}\""))
            .collect::<Vec<_>>()
            .join(" ");
        let many_idents = (0..50)
            .map(|i| format!("`ident_{i}`"))
            .collect::<Vec<_>>()
            .join(" ");
        assert_eq!(
            extract_quoted_phrases(&many_phrases).len(),
            MAX_EXTRACTED_PHRASES
        );
        assert_eq!(
            extract_backtick_identifiers(&many_idents).len(),
            MAX_EXTRACTED_IDENTIFIERS
        );
    }

    #[test]
    fn test_pure_whitespace_and_punctuation_queries() {
        let ts = "2026-12-20T00:00:00Z";
        let chunks = vec![
            make_chunk("c1", "Doc One", "Rust hybrid search engine ... --- !!!", ts),
            make_chunk("c2", "Doc Two", "Second document with () [] {} ^$ \\\\", ts),
        ];
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);

        let degenerate_queries = [
            "",
            "   \t\n  ",
            "\u{200B}\u{FEFF}   ",
            "!!! ??? ...",
            "--- /// \\\\ ::: ;;; () [] {}",
            "^$",
            "\"...\" \"   \" \"^$\"",
            "`...` `   ` `___`",
        ];

        for query in degenerate_queries {
            assert_eq!(
                classify_query_intent(query),
                QueryIntent::SemanticConcept,
                "unexpected intent for degenerate query: {query:?}"
            );
            assert!(extract_quoted_phrases(query).is_empty());
            assert!(extract_backtick_identifiers(query).is_empty());

            let req = RagQueryRequest {
                query: query.to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 5,
                recency_boost: false,
                ..RagQueryRequest::default()
            };
            let hybrid = retrieve_hybrid(&chunks, &bm25, &vectors, &req);
            assert!(hybrid.hits.is_empty());
            assert_eq!(hybrid.total_candidates, 0);

            let (adaptive, intent) = retrieve_adaptive(&chunks, &bm25, &vectors, &req);
            assert!(adaptive.hits.is_empty());
            assert_eq!(adaptive.total_candidates, 0);
            assert_eq!(intent, QueryIntent::SemanticConcept);
        }
    }

    #[test]
    fn test_stitch_adjacent_hits_duplicate_and_missing_sibling_safety() {
        let ts = "2026-12-20T00:00:00Z";

        let mut c0 = make_chunk("a0", "Doc", "part0", ts);
        c0.doc_id = "doc-shared".to_string();
        c0.chunk_index = 0;
        c0.total_chunks = 3;
        c0.token_estimate = 100;

        let mut c1 = make_chunk("a1", "Doc", "part1", ts);
        c1.doc_id = "doc-shared".to_string();
        c1.chunk_index = 1;
        c1.total_chunks = 3;
        c1.token_estimate = 100;

        let mut c2 = make_chunk("a2", "Doc", "part2", ts);
        c2.doc_id = "doc-shared".to_string();
        c2.chunk_index = 2;
        c2.total_chunks = 3;
        c2.token_estimate = 100;

        // 1. Duplicate standalone and already-absorbed sibling chunk IDs are never duplicated.
        let solo = make_chunk("solo", "Standalone Doc", "standalone body", ts);
        let dup_hits = vec![
            make_hit(1, c0.clone(), 0.95, 9.0, 0.9, 0.0, vec!["part0".to_string()]),
            make_hit(2, solo.clone(), 0.92, 8.8, 0.85, 0.0, vec!["solo".to_string()]),
            make_hit(3, c1.clone(), 0.90, 8.5, 0.8, 0.0, vec!["part1".to_string()]),
            make_hit(4, solo, 0.60, 5.0, 0.5, 0.0, vec!["dup_solo".to_string()]),
            make_hit(5, c0.clone(), 0.50, 4.0, 0.4, 0.0, vec!["dup0".to_string()]),
            make_hit(6, c1.clone(), 0.45, 3.0, 0.3, 0.0, vec!["dup1".to_string()]),
        ];
        let deduped = stitch_adjacent_hits(dup_hits, &[c0.clone(), c1.clone()]);
        assert_eq!(deduped.len(), 2);
        assert_eq!(deduped[0].chunk.id, "a0");
        assert_eq!(deduped[0].chunk.text, "part0\npart1");
        assert_eq!(deduped[0].chunk.token_estimate, 200);
        assert_eq!(deduped[0].rank, 1);
        assert_eq!(deduped[0].citation_id, "[1]");
        assert_eq!(deduped[1].chunk.id, "solo");
        assert_eq!(deduped[1].rank, 2);
        assert_eq!(deduped[1].citation_id, "[2]");
        let unique_ids: HashSet<&str> = deduped.iter().map(|h| h.chunk.id.as_str()).collect();
        assert_eq!(unique_ids.len(), deduped.len());

        // 2. Missing neighbor chunks in `all_chunks` and gapped indices (0 and 2, missing 1)
        // are handled cleanly without panicking.
        let missing_neighbor_hits = vec![
            make_hit(1, c0.clone(), 0.90, 8.0, 0.0, 0.0, vec![]),
            make_hit(2, c2, 0.85, 7.5, 0.0, 0.0, vec![]),
        ];
        let gapped = stitch_adjacent_hits(missing_neighbor_hits, &[]);
        assert_eq!(gapped.len(), 2);
        assert_eq!(gapped[0].chunk.id, "a0");
        assert_eq!(gapped[0].citation_id, "[1]");
        assert_eq!(gapped[1].chunk.id, "a2");
        assert_eq!(gapped[1].citation_id, "[2]");

        // 3. Adjacent hits still stitch cleanly even when `all_chunks` is missing their neighbors,
        // and extreme `chunk_index = usize::MAX` plus NaN score never overflow or mis-rank.
        let mut max_idx_chunk = make_chunk("z_max", "Edge Doc", "tail chunk", ts);
        max_idx_chunk.doc_id = "doc-shared".to_string();
        max_idx_chunk.chunk_index = usize::MAX;
        max_idx_chunk.token_estimate = 50;

        let edge_hits = vec![
            make_hit(0, max_idx_chunk, f64::NAN, f64::INFINITY, 0.0, 0.0, vec![]),
            make_hit(0, c0, 0.88, 7.0, 0.0, 0.0, vec![]),
            make_hit(0, c1, 0.84, 6.5, 0.0, 0.0, vec![]),
        ];
        let edge_stitched = stitch_adjacent_hits(edge_hits, &[]);
        assert_eq!(edge_stitched.len(), 2);
        assert_eq!(edge_stitched[0].chunk.id, "a0");
        assert_eq!(edge_stitched[0].chunk.text, "part0\npart1");
        assert_eq!(edge_stitched[1].chunk.id, "z_max");
        assert!(edge_stitched[1].score.is_finite());
        assert!(edge_stitched[1].bm25_score.is_finite());
    }

    #[test]
    fn test_chunk_allowed_in_scopes_case_insensitive_and_fail_closed() {
        let ts = "2026-12-20T00:00:00Z";
        let mut chunk_a = make_chunk("ca", "Client A", "alpha notes", ts);
        chunk_a.namespace = "client_a".to_string();

        let mut chunk_upper = make_chunk("cu", "Client A Upper", "alpha notes", ts);
        chunk_upper.namespace = "  CLIENT_A  ".to_string();

        let mut chunk_b = make_chunk("cb", "Client B", "beta notes", ts);
        chunk_b.namespace = "client_b".to_string();

        let mut chunk_empty_ns = make_chunk("ce", "Empty NS", "orphan notes", ts);
        chunk_empty_ns.namespace = "   ".to_string();

        // Empty scopes always deny (fail-closed).
        assert!(!chunk_allowed_in_scopes(&chunk_a, &[]));
        assert!(!chunk_allowed_in_scopes(&chunk_empty_ns, &[]));

        // Blank scope entries never match anything (including empty namespaces).
        let blank_scopes = [String::new(), "   ".to_string()];
        assert!(!chunk_allowed_in_scopes(&chunk_a, &blank_scopes));
        assert!(!chunk_allowed_in_scopes(&chunk_empty_ns, &blank_scopes));

        // Case-insensitive and trimmed matching against valid scopes.
        let scopes = [" Client_A ".to_string(), "shared".to_string()];
        assert!(chunk_allowed_in_scopes(&chunk_a, &scopes));
        assert!(chunk_allowed_in_scopes(&chunk_upper, &scopes));
        assert!(!chunk_allowed_in_scopes(&chunk_b, &scopes));
        assert!(!chunk_allowed_in_scopes(&chunk_empty_ns, &scopes));
    }

    #[test]
    fn test_retrieve_scoped_isolates_guest_token_and_rejects_out_of_scope_namespace() {
        let ts = "2026-12-20T00:00:00Z";
        let mut a1 = make_chunk(
            "a1",
            "Client A Runbook",
            "deployment runbook for client alpha service",
            ts,
        );
        a1.namespace = "client_a".to_string();

        let mut a2 = make_chunk(
            "a2",
            "Client A Checklist",
            "deployment runbook verification steps for alpha",
            ts,
        );
        a2.namespace = "client_a".to_string();

        // Higher lexical density in client_b so unscoped retrieval ranks it first.
        let mut b1 = make_chunk(
            "b1",
            "Client B Deployment Runbook",
            "CLIENT_B_SECRET deployment runbook deployment runbook deployment runbook",
            ts,
        );
        b1.namespace = "client_b".to_string();

        let mut b2 = make_chunk(
            "b2",
            "Client B Notes",
            "CLIENT_B_SECRET secondary deployment runbook",
            ts,
        );
        b2.namespace = "client_b".to_string();

        let chunks = [a1, a2, b1, b2];
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);
        let guest_scopes = ["client_a".to_string()];

        let base_req = RagQueryRequest {
            query: "deployment runbook".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 10,
            namespace: None,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };

        // 1. Unscoped (`None`) delegates directly and sees both namespaces.
        let unscoped = retrieve_scoped(&base_req, &chunks, &bm25, &vectors, None)
            .expect("unscoped retrieve_scoped should succeed");
        assert!(unscoped.hits.iter().any(|h| h.chunk.namespace == "client_a"));
        assert!(unscoped.hits.iter().any(|h| h.chunk.namespace == "client_b"));

        let unscoped_adaptive =
            retrieve_adaptive_scoped(&base_req, &chunks, &bm25, &vectors, None)
                .expect("unscoped retrieve_adaptive_scoped should succeed");
        assert!(unscoped_adaptive
            .hits
            .iter()
            .any(|h| h.chunk.namespace == "client_b"));

        // 2. Guest token with `["client_a"]` ONLY retrieves `client_a` chunks and never leaks `client_b`.
        let scoped = retrieve_scoped(
            &base_req,
            &chunks,
            &bm25,
            &vectors,
            Some(guest_scopes.as_slice()),
        )
        .expect("scoped retrieve_scoped should succeed");
        assert_eq!(scoped.hits.len(), 2);
        assert_eq!(scoped.total_candidates, 2);
        assert!(scoped.hits.iter().all(|h| h.chunk.namespace == "client_a"));
        assert!(!scoped.packed_context.text.contains("CLIENT_B_SECRET"));

        let scoped_adaptive = retrieve_adaptive_scoped(
            &base_req,
            &chunks,
            &bm25,
            &vectors,
            Some(guest_scopes.as_slice()),
        )
        .expect("scoped retrieve_adaptive_scoped should succeed");
        assert_eq!(scoped_adaptive.hits.len(), 2);
        assert!(scoped_adaptive
            .hits
            .iter()
            .all(|h| h.chunk.namespace == "client_a"));
        assert!(!scoped_adaptive
            .packed_context
            .text
            .contains("CLIENT_B_SECRET"));

        // 3. Requesting an allowed namespace with different casing/whitespace succeeds.
        let allowed_ns_req = RagQueryRequest {
            namespace: Some("  CLIENT_A  ".to_string()),
            ..base_req.clone()
        };
        let allowed_resp = retrieve_scoped(
            &allowed_ns_req,
            &chunks,
            &bm25,
            &vectors,
            Some(guest_scopes.as_slice()),
        )
        .expect("in-scope namespace request should succeed");
        assert_eq!(allowed_resp.hits.len(), 2);
        assert!(allowed_resp
            .hits
            .iter()
            .all(|h| h.chunk.namespace == "client_a"));

        // 4. Requesting `namespace: Some("client_b")` returns Err on both APIs.
        let forbidden_req = RagQueryRequest {
            namespace: Some("client_b".to_string()),
            ..base_req
        };
        let err = retrieve_scoped(
            &forbidden_req,
            &chunks,
            &bm25,
            &vectors,
            Some(guest_scopes.as_slice()),
        )
        .expect_err("out-of-scope namespace must be rejected");
        assert!(
            err.to_string()
                .contains("namespace 'client_b' is outside token scope"),
            "unexpected error: {err}"
        );

        let adaptive_err = retrieve_adaptive_scoped(
            &forbidden_req,
            &chunks,
            &bm25,
            &vectors,
            Some(guest_scopes.as_slice()),
        )
        .expect_err("adaptive out-of-scope namespace must be rejected");
        assert!(
            adaptive_err
                .to_string()
                .contains("namespace 'client_b' is outside token scope"),
            "unexpected error: {adaptive_err}"
        );
    }

    #[test]
    fn test_retrieve_scoped_empty_scopes_fail_closed() {
        let ts = "2026-12-20T00:00:00Z";
        let mut c1 = make_chunk("c1", "Client A", "hybrid search architecture", ts);
        c1.namespace = "client_a".to_string();
        let c2 = make_chunk("c2", "Default Doc", "hybrid search architecture", ts);
        let chunks = [c1, c2];
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);

        let req = RagQueryRequest {
            query: "hybrid search architecture".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            namespace: None,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };

        // Empty `allowed_scopes: Some(&[])` returns 0 hits (fail-closed).
        let scoped = retrieve_scoped(&req, &chunks, &bm25, &vectors, Some(&[]))
            .expect("empty scopes with no explicit namespace should return empty response");
        assert!(scoped.hits.is_empty());
        assert_eq!(scoped.total_candidates, 0);
        assert_eq!(scoped.packed_context.chunks_included, 0);
        assert!(scoped.packed_context.text.is_empty());

        let adaptive = retrieve_adaptive_scoped(&req, &chunks, &bm25, &vectors, Some(&[]))
            .expect("adaptive empty scopes with no explicit namespace should return empty response");
        assert!(adaptive.hits.is_empty());
        assert_eq!(adaptive.total_candidates, 0);
        assert_eq!(adaptive.packed_context.chunks_included, 0);
        assert!(adaptive.packed_context.text.is_empty());

        // Blank scopes also deny everything.
        let blank_scopes = ["   ".to_string()];
        let blank_resp =
            retrieve_scoped(&req, &chunks, &bm25, &vectors, Some(blank_scopes.as_slice()))
                .expect("blank scopes should fail closed");
        assert!(blank_resp.hits.is_empty());

        // Explicit namespace with empty scopes returns Err.
        let ns_req = RagQueryRequest {
            namespace: Some("client_a".to_string()),
            ..req
        };
        assert!(retrieve_scoped(&ns_req, &chunks, &bm25, &vectors, Some(&[])).is_err());
        assert!(retrieve_adaptive_scoped(&ns_req, &chunks, &bm25, &vectors, Some(&[])).is_err());
    }

    #[test]
    fn test_retrieve_scoped_sibling_stitching_never_pulls_unauthorized_chunks() {
        let ts = "2026-12-20T00:00:00Z";

        // Adversarial/mixed-namespace shared doc_id where unauthorized chunk sits at chunk_index = 1.
        let mut s0 = make_chunk("s0", "Shared Doc", "alpha rollout checklist step zero", ts);
        s0.doc_id = "shared-doc".to_string();
        s0.namespace = "client_a".to_string();
        s0.chunk_index = 0;
        s0.total_chunks = 3;
        s0.token_estimate = 100;

        let mut s1 = make_chunk(
            "s1",
            "Shared Doc",
            "CONFIDENTIAL_CLIENT_B_SIBLING alpha rollout checklist step one",
            ts,
        );
        s1.doc_id = "shared-doc".to_string();
        s1.namespace = "client_b".to_string();
        s1.chunk_index = 1;
        s1.total_chunks = 3;
        s1.token_estimate = 100;

        let mut s2 = make_chunk("s2", "Shared Doc", "alpha rollout checklist step two", ts);
        s2.doc_id = "shared-doc".to_string();
        s2.namespace = "client_a".to_string();
        s2.chunk_index = 2;
        s2.total_chunks = 3;
        s2.token_estimate = 100;

        // Authorized consecutive siblings within client_a should still stitch normally.
        let mut a0 = make_chunk("a0", "Client A Guide", "alpha rollout guide part one", ts);
        a0.doc_id = "client-a-doc".to_string();
        a0.namespace = "client_a".to_string();
        a0.chunk_index = 0;
        a0.total_chunks = 2;
        a0.token_estimate = 100;

        let mut a1 = make_chunk("a1", "Client A Guide", "alpha rollout guide part two", ts);
        a1.doc_id = "client-a-doc".to_string();
        a1.namespace = "client_a".to_string();
        a1.chunk_index = 1;
        a1.total_chunks = 2;
        a1.token_estimate = 100;

        let chunks = [s0.clone(), s1.clone(), s2, a0, a1];
        let bm25 = Bm25Index::build(&chunks);
        let vectors = VectorIndex::build_local(&chunks, 64);
        let scopes = ["client_a".to_string()];

        let req = RagQueryRequest {
            query: "alpha rollout".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 10,
            namespace: None,
            mmr_lambda: 1.0,
            recency_boost: false,
            ..RagQueryRequest::default()
        };

        for resp in [
            retrieve_scoped(&req, &chunks, &bm25, &vectors, Some(scopes.as_slice()))
                .expect("retrieve_scoped should succeed"),
            retrieve_adaptive_scoped(&req, &chunks, &bm25, &vectors, Some(scopes.as_slice()))
                .expect("retrieve_adaptive_scoped should succeed"),
        ] {
            assert_eq!(resp.hits.len(), 3);
            assert!(resp.hits.iter().all(|h| h.chunk.namespace == "client_a"));
            assert!(resp
                .hits
                .iter()
                .all(|h| !h.chunk.text.contains("CONFIDENTIAL_CLIENT_B_SIBLING")));
            assert!(!resp
                .packed_context
                .text
                .contains("CONFIDENTIAL_CLIENT_B_SIBLING"));

            let stitched_a = resp
                .hits
                .iter()
                .find(|h| h.chunk.doc_id == "client-a-doc")
                .expect("authorized client_a siblings should be present");
            assert!(stitched_a.chunk.text.contains("part one"));
            assert!(stitched_a.chunk.text.contains("part two"));

            let shared_hits: Vec<&RagHit> = resp
                .hits
                .iter()
                .filter(|h| h.chunk.doc_id == "shared-doc")
                .collect();
            assert_eq!(shared_hits.len(), 2);
        }

        // Defense-in-depth: even direct stitch_adjacent_hits refuses cross-namespace merges.
        let direct = stitch_adjacent_hits(
            vec![
                make_hit(1, s0, 0.95, 9.0, 0.9, 0.0, vec!["alpha".to_string()]),
                make_hit(2, s1, 0.90, 8.5, 0.85, 0.0, vec!["alpha".to_string()]),
            ],
            &chunks,
        );
        assert_eq!(direct.len(), 2);
        assert!(!direct[0].chunk.text.contains("CONFIDENTIAL_CLIENT_B_SIBLING"));
    }

    #[test]
    fn test_apply_freshness_rerank_demotes_superseded_doc_and_renumbers_citations() {
        let ts = "2026-12-20T00:00:00Z";
        let old_chunk = make_chunk("old_arch", "Legacy Auth", "auth token flow v1", ts);
        let new_chunk = make_chunk("new_arch", "Current Auth", "auth token flow v2", ts);
        let mid_chunk = make_chunk("mid_doc", "Auth FAQ", "auth token rotation guide", ts);

        let mut hits = [
            make_hit(1, old_chunk, 0.90, 8.0, 0.9, 0.0, Vec::new()),
            make_hit(2, new_chunk, 0.85, 7.5, 0.85, 0.0, Vec::new()),
            make_hit(3, mid_chunk, 0.60, 5.0, 0.60, 0.0, Vec::new()),
        ];
        let superseded = HashSet::from(["doc-old_arch".to_string()]);

        apply_freshness_rerank(&mut hits, &superseded);

        assert_eq!(hits[0].chunk.id, "new_arch");
        assert_eq!(hits[0].rank, 1);
        assert_eq!(hits[0].citation_id, "[1]");
        assert!((hits[0].score - 0.85).abs() < 1e-12);

        assert_eq!(hits[1].chunk.id, "mid_doc");
        assert_eq!(hits[1].rank, 2);
        assert_eq!(hits[1].citation_id, "[2]");
        assert!((hits[1].score - 0.60).abs() < 1e-12);

        assert_eq!(hits[2].chunk.id, "old_arch");
        assert_eq!(hits[2].rank, 3);
        assert_eq!(hits[2].citation_id, "[3]");
        assert!((hits[2].score - (0.90 * SUPERSEDED_PENALTY_FACTOR)).abs() < 1e-12);
    }

    #[test]
    fn test_apply_freshness_rerank_noop_when_no_superseded_ids() {
        let ts = "2026-12-20T00:00:00Z";
        let first = make_chunk("first", "Doc One", "alpha beta", ts);
        let second = make_chunk("second", "Doc Two", "gamma delta", ts);

        // Intentionally unsorted scores verify an early zero-cost no-op.
        let mut hits = [
            make_hit(1, first, 0.40, 4.0, 0.4, 0.0, Vec::new()),
            make_hit(2, second, 0.90, 9.0, 0.9, 0.0, Vec::new()),
        ];
        let empty_superseded: HashSet<String> = HashSet::new();

        apply_freshness_rerank(&mut hits, &empty_superseded);

        assert_eq!(hits[0].chunk.id, "first");
        assert_eq!(hits[0].rank, 1);
        assert_eq!(hits[0].citation_id, "[1]");
        assert!((hits[0].score - 0.40).abs() < 1e-12);

        assert_eq!(hits[1].chunk.id, "second");
        assert_eq!(hits[1].rank, 2);
        assert_eq!(hits[1].citation_id, "[2]");
        assert!((hits[1].score - 0.90).abs() < 1e-12);

        let empty_hits: &mut [RagHit] = &mut [];
        let non_empty_superseded = HashSet::from(["doc-first".to_string()]);
        apply_freshness_rerank(empty_hits, &non_empty_superseded);
        assert!(empty_hits.is_empty());
    }

    #[test]
    fn test_apply_freshness_rerank_deterministic_tiebreak_and_non_finite_guard() {
        let ts = "2026-12-20T00:00:00Z";
        let mut hits = [
            make_hit(
                1,
                make_chunk("nan_sup", "NaN Superseded", "broken score", ts),
                f64::NAN,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
            make_hit(
                2,
                make_chunk("inf_cur", "Inf Current", "overflow score", ts),
                f64::INFINITY,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
            make_hit(
                4,
                make_chunk("chunk_a", "Superseded Tie", "equal after penalty", ts),
                1.0,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
            make_hit(
                3,
                make_chunk("chunk_z", "Current Tie", "equal score higher rank", ts),
                0.65,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
            make_hit(
                5,
                make_chunk("id_b", "Same Rank B", "tie broken by chunk id", ts),
                0.40,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
            make_hit(
                5,
                make_chunk("id_a", "Same Rank A", "tie broken by chunk id", ts),
                0.40,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
            make_hit(
                6,
                make_chunk("neg_inf_cur", "Neg Inf Current", "underflow score", ts),
                f64::NEG_INFINITY,
                0.0,
                0.0,
                0.0,
                Vec::new(),
            ),
        ];
        let superseded = HashSet::from(["doc-nan_sup".to_string(), "doc-chunk_a".to_string()]);

        apply_freshness_rerank(&mut hits, &superseded);

        let expected_ids = [
            "chunk_z",
            "chunk_a",
            "id_a",
            "id_b",
            "nan_sup",
            "inf_cur",
            "neg_inf_cur",
        ];
        for (idx, (hit, expected_id)) in hits.iter().zip(expected_ids.iter()).enumerate() {
            let expected_rank = idx + 1;
            assert_eq!(hit.chunk.id, *expected_id);
            assert_eq!(hit.rank, expected_rank);
            assert_eq!(hit.citation_id, format!("[{expected_rank}]"));
            assert!(hit.score.is_finite());
        }

        assert!((hits[0].score - 0.65).abs() < 1e-12);
        assert!((hits[1].score - 0.65).abs() < 1e-12);
        assert!((hits[2].score - 0.40).abs() < 1e-12);
        assert!((hits[3].score - 0.40).abs() < 1e-12);
        assert!(hits[4].score.abs() < 1e-12);
        assert!(hits[5].score.abs() < 1e-12);
        assert!(hits[6].score.abs() < 1e-12);
    }
}
