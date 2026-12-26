//! Pure-Rust ColBERT-style Late-Interaction MaxSim + Proximity-Span Reranker.
//!
//! Operates entirely in-memory with zero external ML weights or native dependencies,
//! natively supporting Thai, English, CJK, and source-code identifiers via
//! [`crate::rag::tokenizer::tokenize`].

use crate::brain::types::RagHit;
use crate::rag::tokenizer::tokenize;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::hash_map::Entry;
use std::collections::{HashMap, HashSet};
use std::time::Instant;

const DEFAULT_BLEND_ALPHA: f64 = 0.45;
const DEFAULT_PROXIMITY_WEIGHT: f64 = 0.20;
const DEFAULT_TITLE_WEIGHT: f64 = 0.15;
const DEFAULT_RERANK_TOP_K: usize = 10;

const MAX_QUERY_TOKENS: usize = 32;
const MAX_DOC_TOKENS_FOR_MAXSIM: usize = 512;
const MIN_TOP_K: usize = 1;
const MAX_TOP_K: usize = 100;
const CONTAINMENT_WEIGHT: f64 = 0.85;
const PROXIMITY_MATCH_THRESHOLD: f64 = 0.80;
const SINGLE_TOKEN_MATCH_COVERAGE: f64 = 0.30;

fn default_blend_alpha() -> f64 {
    DEFAULT_BLEND_ALPHA
}

fn default_proximity_weight() -> f64 {
    DEFAULT_PROXIMITY_WEIGHT
}

fn default_title_weight() -> f64 {
    DEFAULT_TITLE_WEIGHT
}

fn default_rerank_top_k() -> usize {
    DEFAULT_RERANK_TOP_K
}

/// Configuration parameters for ColBERT-style MaxSim + proximity-span reranking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankConfig {
    /// Blend weight on MaxSim late-interaction score vs first-stage RRF score (default 0.45, clamped 0.0..=1.0).
    #[serde(default = "default_blend_alpha")]
    pub blend_alpha: f64,
    /// Bonus weight for tight query-term proximity span (default 0.20, clamped 0.0..=0.5).
    #[serde(default = "default_proximity_weight")]
    pub proximity_weight: f64,
    /// Bonus weight for title/section alignment (default 0.15, clamped 0.0..=0.5).
    #[serde(default = "default_title_weight")]
    pub title_weight: f64,
    /// Maximum output hits to keep (default 10, clamped 1..=100).
    #[serde(default = "default_rerank_top_k")]
    pub top_k: usize,
}

impl Default for RerankConfig {
    fn default() -> Self {
        Self {
            blend_alpha: default_blend_alpha(),
            proximity_weight: default_proximity_weight(),
            title_weight: default_title_weight(),
            top_k: default_rerank_top_k(),
        }
    }
}

/// Per-hit reranking telemetry explaining how late-interaction signals shifted ranking.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RerankSignal {
    pub chunk_id: String,
    pub original_rank: usize,
    pub new_rank: usize,
    pub first_stage_score: f64,
    pub maxsim_score: f64,
    pub proximity_score: f64,
    pub title_score: f64,
    pub final_score: f64,
}

/// Output of [`rerank_hits_maxsim`], containing reordered hits, per-hit score signals, and latency.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RerankResult {
    pub query: String,
    pub hits: Vec<RagHit>,
    pub signals: Vec<RerankSignal>,
    pub elapsed_ms: u64,
}

struct PreparedToken<'a> {
    text: &'a str,
    char_len: usize,
    trigrams: Vec<[char; 3]>,
}

impl<'a> PreparedToken<'a> {
    fn new(text: &'a str) -> Self {
        let mut chars = text.chars();
        let Some(mut c0) = chars.next() else {
            return Self {
                text,
                char_len: 0,
                trigrams: Vec::new(),
            };
        };
        let Some(mut c1) = chars.next() else {
            return Self {
                text,
                char_len: 1,
                trigrams: Vec::new(),
            };
        };
        let Some(c2) = chars.next() else {
            return Self {
                text,
                char_len: 2,
                trigrams: Vec::new(),
            };
        };

        let mut char_len = 3usize;
        let est = if text.is_ascii() {
            text.len().saturating_sub(2)
        } else {
            (text.len() / 3).saturating_sub(2).max(1)
        };
        let mut grams = Vec::with_capacity(est);
        grams.push([c0, c1, c2]);
        c0 = c1;
        c1 = c2;
        for c in chars {
            char_len += 1;
            grams.push([c0, c1, c]);
            c0 = c1;
            c1 = c;
        }
        grams.sort_unstable();
        grams.dedup();
        Self {
            text,
            char_len,
            trigrams: grams,
        }
    }
}

struct PreparedQuery<'a> {
    tokens: Vec<PreparedToken<'a>>,
    exact_index: HashMap<&'a str, usize>,
}

impl<'a> PreparedQuery<'a> {
    /// Precomputes deduplicated query tokens (capped at [`MAX_QUERY_TOKENS`]),
    /// their sorted subword 3-grams, and an exact-match index once per query.
    fn from_tokens(query_tokens: &'a [String]) -> Self {
        let cap = query_tokens.len().min(MAX_QUERY_TOKENS);
        let mut tokens = Vec::with_capacity(cap);
        let mut exact_index = HashMap::with_capacity(cap);
        for tok in query_tokens {
            if tokens.len() >= MAX_QUERY_TOKENS {
                break;
            }
            let s = tok.as_str();
            if s.is_empty() {
                continue;
            }
            if let Entry::Vacant(entry) = exact_index.entry(s) {
                entry.insert(tokens.len());
                tokens.push(PreparedToken::new(s));
            }
        }
        Self {
            tokens,
            exact_index,
        }
    }

    fn is_empty(&self) -> bool {
        self.tokens.is_empty()
    }
}

fn sorted_trigram_dice(a: &[[char; 3]], b: &[[char; 3]]) -> f64 {
    let total = a.len() + b.len();
    if total == 0 {
        return 0.0;
    }

    let mut i = 0usize;
    let mut j = 0usize;
    let mut shared = 0usize;

    while i < a.len() && j < b.len() {
        match a[i].cmp(&b[j]) {
            Ordering::Less => i += 1,
            Ordering::Greater => j += 1,
            Ordering::Equal => {
                shared += 1;
                i += 1;
                j += 1;
            }
        }
    }

    ((2.0 * shared as f64) / total as f64).clamp(0.0, 1.0)
}

fn prepared_similarity(q: &PreparedToken<'_>, d: &PreparedToken<'_>) -> f64 {
    if q.text.is_empty() || d.text.is_empty() {
        return 0.0;
    }
    if q.text == d.text {
        return 1.0;
    }

    let min_len = q.char_len.min(d.char_len);
    let max_len = q.char_len.max(d.char_len);
    if min_len >= 3
        && ((q.text.len() < d.text.len() && d.text.contains(q.text))
            || (d.text.len() < q.text.len() && q.text.contains(d.text)))
    {
        return (CONTAINMENT_WEIGHT * (min_len as f64 / max_len as f64)).clamp(0.0, 1.0);
    }

    if q.trigrams.is_empty() || d.trigrams.is_empty() {
        return 0.0;
    }

    sorted_trigram_dice(&q.trigrams, &d.trigrams)
}

fn dedup_query_tokens(tokens: Vec<String>, cap: usize) -> Vec<String> {
    let mut seen: HashSet<String> = HashSet::with_capacity(tokens.len().min(cap));
    let mut out: Vec<String> = Vec::with_capacity(tokens.len().min(cap));
    for tok in tokens {
        if out.len() >= cap {
            break;
        }
        if !tok.is_empty() && seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
}

fn sanitize_weight(value: f64, default: f64, min: f64, max: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
    }
}

fn sanitize_positive_score(score: f64) -> f64 {
    if score.is_finite() && score > 0.0 {
        score
    } else {
        0.0
    }
}

/// Computes ColBERT-style MaxSim token similarity in `[0.0, 1.0]`.
///
/// For each query token `q` (capped at 32 tokens), finds `max_{d in doc_tokens} sim(q, d)`
/// across up to 512 document tokens where `sim` scores exact matches as `1.0`,
/// prefix/substring containment (char length >= 3) as `0.85 * (min_len / max_len)`,
/// and falls back to character 3-gram Dice similarity.
pub fn maxsim_token_score(query_tokens: &[String], doc_tokens: &[String]) -> f64 {
    let q_slice = &query_tokens[..query_tokens.len().min(MAX_QUERY_TOKENS)];
    let doc_slice = &doc_tokens[..doc_tokens.len().min(MAX_DOC_TOKENS_FOR_MAXSIM)];
    if q_slice.is_empty() || doc_slice.is_empty() {
        return 0.0;
    }

    let mut exact_doc: HashSet<&str> = HashSet::with_capacity(doc_slice.len());
    let mut unique_doc_strs: Vec<&str> = Vec::with_capacity(doc_slice.len());
    for tok in doc_slice {
        let s = tok.as_str();
        if !s.is_empty() && exact_doc.insert(s) {
            unique_doc_strs.push(s);
        }
    }
    if unique_doc_strs.is_empty() {
        return 0.0;
    }

    // Lazily prepare doc tokens only when a query token misses exact lookup.
    let mut prepared_docs: Option<Vec<PreparedToken<'_>>> = None;
    let mut sum = 0.0f64;

    for q_tok in q_slice {
        let q_str = q_tok.as_str();
        if q_str.is_empty() {
            continue;
        }
        if exact_doc.contains(q_str) {
            sum += 1.0;
            continue;
        }

        let docs = prepared_docs.get_or_insert_with(|| {
            unique_doc_strs
                .iter()
                .map(|&s| PreparedToken::new(s))
                .collect()
        });
        let q_prep = PreparedToken::new(q_str);
        let mut best = 0.0f64;
        for d_prep in docs.iter() {
            let sim = prepared_similarity(&q_prep, d_prep);
            if sim > best {
                best = sim;
                if best >= 1.0 {
                    break;
                }
            }
        }
        sum += best;
    }

    (sum / q_slice.len() as f64).clamp(0.0, 1.0)
}

fn maxsim_score_prepared(query: &PreparedQuery<'_>, doc_tokens: &[String]) -> f64 {
    let doc_slice = &doc_tokens[..doc_tokens.len().min(MAX_DOC_TOKENS_FOR_MAXSIM)];
    if query.is_empty() || doc_slice.is_empty() {
        return 0.0;
    }

    let mut exact_doc: HashSet<&str> = HashSet::with_capacity(doc_slice.len());
    let mut unique_doc_strs: Vec<&str> = Vec::with_capacity(doc_slice.len());
    for tok in doc_slice {
        let s = tok.as_str();
        if !s.is_empty() && exact_doc.insert(s) {
            unique_doc_strs.push(s);
        }
    }
    if unique_doc_strs.is_empty() {
        return 0.0;
    }

    // Lazily prepare doc tokens only when a query token misses exact lookup.
    let mut prepared_docs: Option<Vec<PreparedToken<'_>>> = None;
    let mut sum = 0.0f64;

    for q_prep in &query.tokens {
        if exact_doc.contains(q_prep.text) {
            sum += 1.0;
            continue;
        }

        let docs = prepared_docs.get_or_insert_with(|| {
            unique_doc_strs
                .iter()
                .map(|&s| PreparedToken::new(s))
                .collect()
        });
        let mut best = 0.0f64;
        for d_prep in docs.iter() {
            let sim = prepared_similarity(q_prep, d_prep);
            if sim > best {
                best = sim;
                if best >= 1.0 {
                    break;
                }
            }
        }
        sum += best;
    }

    (sum / query.tokens.len() as f64).clamp(0.0, 1.0)
}

struct ProximitySpanMetrics {
    matched_distinct: usize,
    total_distinct: usize,
    min_span: Option<usize>,
    coverage: f64,
    tightness: f64,
    score: f64,
}

fn finalize_proximity_span(
    total_distinct: usize,
    matched_distinct: usize,
    occurrences: &[(usize, usize)],
) -> ProximitySpanMetrics {
    if matched_distinct == 0 {
        return ProximitySpanMetrics {
            matched_distinct: 0,
            total_distinct,
            min_span: None,
            coverage: 0.0,
            tightness: 0.0,
            score: 0.0,
        };
    }
    if total_distinct == 1 {
        return ProximitySpanMetrics {
            matched_distinct: 1,
            total_distinct: 1,
            min_span: Some(1),
            coverage: 1.0,
            tightness: 1.0,
            score: SINGLE_TOKEN_MATCH_COVERAGE,
        };
    }

    let coverage = matched_distinct as f64 / total_distinct as f64;
    if matched_distinct < 2 {
        return ProximitySpanMetrics {
            matched_distinct,
            total_distinct,
            min_span: None,
            coverage,
            tightness: 0.0,
            score: 0.0,
        };
    }

    let mut counts = vec![0usize; total_distinct];
    let mut covered = 0usize;
    let mut left = 0usize;
    let mut min_span = usize::MAX;

    for &(right_pos, right_q) in occurrences {
        if counts[right_q] == 0 {
            covered += 1;
        }
        counts[right_q] += 1;

        while covered == matched_distinct {
            let (left_pos, left_q) = occurrences[left];
            let span = right_pos.saturating_sub(left_pos) + 1;
            if span < min_span {
                min_span = span;
            }
            counts[left_q] -= 1;
            if counts[left_q] == 0 {
                covered -= 1;
            }
            left += 1;
        }
    }

    if min_span == usize::MAX {
        return ProximitySpanMetrics {
            matched_distinct,
            total_distinct,
            min_span: None,
            coverage,
            tightness: 0.0,
            score: 0.0,
        };
    }

    let tightness = total_distinct as f64 / min_span.max(total_distinct) as f64;
    let score = (coverage * tightness).clamp(0.0, 1.0);
    ProximitySpanMetrics {
        matched_distinct,
        total_distinct,
        min_span: Some(min_span),
        coverage,
        tightness,
        score,
    }
}

/// Evaluates both MaxSim and proximity-span metrics in a single bounded pass
/// over up to [`MAX_DOC_TOKENS_FOR_MAXSIM`] document tokens using precomputed
/// query tokens and subword 3-grams.
fn evaluate_doc_with_prepared_query(
    query: &PreparedQuery<'_>,
    doc_tokens: &[String],
) -> (f64, ProximitySpanMetrics) {
    let total_distinct = query.tokens.len();
    let doc_slice = &doc_tokens[..doc_tokens.len().min(MAX_DOC_TOKENS_FOR_MAXSIM)];
    if total_distinct == 0 || doc_slice.is_empty() {
        return (
            0.0,
            ProximitySpanMetrics {
                matched_distinct: 0,
                total_distinct,
                min_span: None,
                coverage: 0.0,
                tightness: 0.0,
                score: 0.0,
            },
        );
    }

    // Cache matched query indices per unique doc token to avoid repeated trigram work,
    // while tracking per-query MaxSim best similarities in the same pass.
    let mut best_sim = vec![0.0f64; total_distinct];
    let mut token_match_cache: HashMap<&str, Vec<usize>> =
        HashMap::with_capacity(doc_slice.len().min(128));
    let mut occurrences: Vec<(usize, usize)> = Vec::new();
    let mut seen_q = vec![false; total_distinct];
    let mut matched_distinct = 0usize;
    let mut has_non_empty_doc = false;

    for (pos, d_tok) in doc_slice.iter().enumerate() {
        let d_str = d_tok.as_str();
        if d_str.is_empty() {
            continue;
        }
        has_non_empty_doc = true;

        let matched_indices = token_match_cache.entry(d_str).or_insert_with(|| {
            if d_str.len() < 3 || d_str.chars().nth(2).is_none() {
                return if let Some(&q_idx) = query.exact_index.get(d_str) {
                    best_sim[q_idx] = 1.0;
                    vec![q_idx]
                } else {
                    Vec::new()
                };
            }

            let d_prep = PreparedToken::new(d_str);
            let mut hits = Vec::new();
            for (q_idx, q_prep) in query.tokens.iter().enumerate() {
                let sim = prepared_similarity(q_prep, &d_prep);
                if sim > best_sim[q_idx] {
                    best_sim[q_idx] = sim;
                }
                if sim >= PROXIMITY_MATCH_THRESHOLD {
                    hits.push(q_idx);
                }
            }
            hits
        });

        for &q_idx in matched_indices.iter() {
            occurrences.push((pos, q_idx));
            if !seen_q[q_idx] {
                seen_q[q_idx] = true;
                matched_distinct += 1;
            }
        }
    }

    let maxsim_score = if has_non_empty_doc {
        let sum: f64 = best_sim.iter().sum();
        (sum / total_distinct as f64).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let proximity = finalize_proximity_span(total_distinct, matched_distinct, &occurrences);
    (maxsim_score, proximity)
}

/// Computes a query-term proximity span score in `[0.0, 1.0]`.
///
/// Locates document token positions matching each distinct query token (exact or
/// `sim >= 0.80`) within the first 512 document tokens. When at least 2 distinct
/// query tokens match, computes the minimum contiguous token window `min_span`
/// covering all matched distinct query tokens and scores:
/// `(matched_distinct / total_distinct) * (total_distinct / min_span.max(total_distinct))`.
pub fn proximity_span_score(query_tokens: &[String], doc_tokens: &[String]) -> f64 {
    let prepared_query = PreparedQuery::from_tokens(query_tokens);
    evaluate_doc_with_prepared_query(&prepared_query, doc_tokens)
        .1
        .score
}

/// Computes a deterministic JSON transparency breakdown of ColBERT-style MaxSim
/// per-token matching, proximity-span metrics, and combined rerank scoring for a
/// single `(query, text)` pair under `cfg`.
pub fn explain_maxsim_score(query: &str, text: &str, cfg: &RerankConfig) -> serde_json::Value {
    let alpha = sanitize_weight(cfg.blend_alpha, DEFAULT_BLEND_ALPHA, 0.0, 1.0);
    let prox_w = sanitize_weight(cfg.proximity_weight, DEFAULT_PROXIMITY_WEIGHT, 0.0, 0.5);
    let title_w = sanitize_weight(cfg.title_weight, DEFAULT_TITLE_WEIGHT, 0.0, 0.5);
    let maxsim_w = (1.0 - prox_w - title_w).max(0.2);

    let q_tokens = dedup_query_tokens(tokenize(query), MAX_QUERY_TOKENS);
    let prepared_query = PreparedQuery::from_tokens(&q_tokens);
    let doc_tokens = tokenize(text);
    let doc_token_count = doc_tokens.len();
    let doc_slice = &doc_tokens[..doc_token_count.min(MAX_DOC_TOKENS_FOR_MAXSIM)];

    let mut exact_doc: HashSet<&str> = HashSet::with_capacity(doc_slice.len());
    let mut unique_doc_strs: Vec<&str> = Vec::with_capacity(doc_slice.len());
    for tok in doc_slice {
        let s = tok.as_str();
        if !s.is_empty() && exact_doc.insert(s) {
            unique_doc_strs.push(s);
        }
    }

    let mut prepared_docs: Option<Vec<PreparedToken<'_>>> = None;
    let mut token_matches: Vec<serde_json::Value> =
        Vec::with_capacity(prepared_query.tokens.len());
    let mut sum = 0.0f64;

    for q_prep in &prepared_query.tokens {
        let q_str = q_prep.text;
        let (best_doc_token, best_sim): (Option<&str>, f64) = if unique_doc_strs.is_empty() {
            (None, 0.0)
        } else if exact_doc.contains(q_str) {
            (Some(q_str), 1.0)
        } else {
            let docs = prepared_docs.get_or_insert_with(|| {
                unique_doc_strs
                    .iter()
                    .map(|&s| PreparedToken::new(s))
                    .collect()
            });
            let mut best = 0.0f64;
            let mut matched: Option<&str> = None;
            for d_prep in docs.iter() {
                let sim = prepared_similarity(q_prep, d_prep);
                if sim > best {
                    best = sim;
                    matched = Some(d_prep.text);
                    if best >= 1.0 {
                        break;
                    }
                }
            }
            (matched, best)
        };

        sum += best_sim;
        token_matches.push(serde_json::json!({
            "query_token": q_str,
            "best_doc_token": best_doc_token,
            "similarity": best_sim,
        }));
    }

    let maxsim_score = if prepared_query.is_empty() || unique_doc_strs.is_empty() {
        0.0
    } else {
        (sum / prepared_query.tokens.len() as f64).clamp(0.0, 1.0)
    };

    let (_, proximity) = evaluate_doc_with_prepared_query(&prepared_query, &doc_tokens);
    let proximity_bonus = (prox_w * proximity.score).clamp(0.0, 0.5);
    let combined_score = (maxsim_w * maxsim_score + proximity_bonus).clamp(0.0, 1.0);

    serde_json::json!({
        "query_tokens": q_tokens,
        "doc_token_count": doc_token_count,
        "token_matches": token_matches,
        "maxsim_score": maxsim_score,
        "proximity_span": {
            "score": proximity.score,
            "matched_distinct": proximity.matched_distinct,
            "total_distinct": proximity.total_distinct,
            "min_span": proximity.min_span,
            "coverage": proximity.coverage,
            "tightness": proximity.tightness,
        },
        "proximity_bonus": proximity_bonus,
        "combined_score": combined_score,
        "weights": {
            "blend_alpha": alpha,
            "maxsim_weight": maxsim_w,
            "proximity_weight": prox_w,
            "title_weight": title_w,
        },
    })
}

struct ScoredCandidate {
    hit: RagHit,
    input_idx: usize,
    original_rank: usize,
    first_stage_score: f64,
    maxsim_score: f64,
    proximity_score: f64,
    title_score: f64,
    final_score: f64,
}

/// Reranks first-stage [`RagHit`] candidates using ColBERT-style MaxSim late interaction,
/// query-term proximity span tightness, and title/section alignment blended with
/// normalized first-stage scores.
pub fn rerank_hits_maxsim(query: &str, hits: &[RagHit], cfg: &RerankConfig) -> RerankResult {
    let started = Instant::now();
    if hits.is_empty() {
        return RerankResult {
            query: query.to_string(),
            hits: Vec::new(),
            signals: Vec::new(),
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        };
    }

    let alpha = sanitize_weight(cfg.blend_alpha, DEFAULT_BLEND_ALPHA, 0.0, 1.0);
    let prox_w = sanitize_weight(cfg.proximity_weight, DEFAULT_PROXIMITY_WEIGHT, 0.0, 0.5);
    let title_w = sanitize_weight(cfg.title_weight, DEFAULT_TITLE_WEIGHT, 0.0, 0.5);
    let top_k = cfg.top_k.clamp(MIN_TOP_K, MAX_TOP_K);
    let maxsim_w = (1.0 - prox_w - title_w).max(0.2);

    let raw_query_tokens = tokenize(query);
    let prepared_query = PreparedQuery::from_tokens(&raw_query_tokens);
    // Preserve first-stage ordering without penalizing scores when the query yields no tokens.
    let effective_alpha = if prepared_query.is_empty() {
        0.0
    } else {
        alpha
    };

    let max_first_stage = hits
        .iter()
        .map(|h| sanitize_positive_score(h.score))
        .fold(0.0f64, f64::max);
    let norm_divisor = if max_first_stage > 0.0 {
        max_first_stage
    } else {
        1.0
    };

    let mut scored: Vec<ScoredCandidate> = Vec::with_capacity(hits.len());

    for (idx, hit) in hits.iter().enumerate() {
        let original_rank = if hit.rank > 0 { hit.rank } else { idx + 1 };
        let first_stage_score = sanitize_positive_score(hit.score);
        let norm_first = (first_stage_score / norm_divisor).clamp(0.0, 1.0);

        let (maxsim_score, proximity_score, title_score) = if prepared_query.is_empty() {
            (0.0, 0.0, 0.0)
        } else {
            let doc_tokens = tokenize(&hit.chunk.text);
            let (maxsim, proximity) =
                evaluate_doc_with_prepared_query(&prepared_query, &doc_tokens);
            let title_score = if hit.chunk.doc_title.is_empty() && hit.chunk.section.is_empty() {
                0.0
            } else {
                let mut title_section_tokens = tokenize(&hit.chunk.doc_title);
                if !hit.chunk.section.is_empty()
                    && title_section_tokens.len() < MAX_DOC_TOKENS_FOR_MAXSIM
                {
                    title_section_tokens.extend(tokenize(&hit.chunk.section));
                }
                maxsim_score_prepared(&prepared_query, &title_section_tokens)
            };
            (maxsim, proximity.score, title_score)
        };

        let late_score =
            (maxsim_w * maxsim_score + prox_w * proximity_score + title_w * title_score)
                .clamp(0.0, 1.0);
        let final_score =
            ((1.0 - effective_alpha) * norm_first + effective_alpha * late_score).clamp(0.0, 1.0);

        scored.push(ScoredCandidate {
            hit: hit.clone(),
            input_idx: idx,
            original_rank,
            first_stage_score,
            maxsim_score,
            proximity_score,
            title_score,
            final_score,
        });
    }

    scored.sort_by(|a, b| {
        b.final_score
            .total_cmp(&a.final_score)
            .then_with(|| a.original_rank.cmp(&b.original_rank))
            .then_with(|| a.hit.chunk.id.cmp(&b.hit.chunk.id))
            .then_with(|| a.input_idx.cmp(&b.input_idx))
    });

    let limit = top_k.min(scored.len());
    let mut out_hits = Vec::with_capacity(limit);
    let mut signals = Vec::with_capacity(limit);

    for (idx, mut candidate) in scored.into_iter().take(limit).enumerate() {
        let new_rank = idx + 1;
        let chunk_id = candidate.hit.chunk.id.clone();
        candidate.hit.rank = new_rank;
        candidate.hit.score = candidate.final_score;
        candidate.hit.citation_id = format!("[{new_rank}]");

        out_hits.push(candidate.hit);
        signals.push(RerankSignal {
            chunk_id,
            original_rank: candidate.original_rank,
            new_rank,
            first_stage_score: candidate.first_stage_score,
            maxsim_score: candidate.maxsim_score,
            proximity_score: candidate.proximity_score,
            title_score: candidate.title_score,
            final_score: candidate.final_score,
        });
    }

    RerankResult {
        query: query.to_string(),
        hits: out_hits,
        signals,
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainChunk, BrainDocKind};

    fn make_hit(
        id: &str,
        rank: usize,
        score: f64,
        title: &str,
        section: &str,
        text: &str,
    ) -> RagHit {
        RagHit {
            rank,
            chunk: BrainChunk {
                id: id.to_string(),
                doc_id: format!("doc_{id}"),
                doc_title: title.to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "default".to_string(),
                source: "test".to_string(),
                source_path: None,
                section: section.to_string(),
                chunk_index: 0,
                total_chunks: 1,
                text: text.to_string(),
                token_estimate: text.split_whitespace().count(),
                char_start: 0,
                char_end: text.len(),
                tags: Vec::new(),
                created_at: "2026-01-01T00:00:00Z".to_string(),
                content_hash: format!("hash_{id}"),
            },
            score,
            bm25_score: score,
            vector_score: score,
            graph_score: 0.0,
            citation_id: format!("[{rank}]"),
            matched_terms: Vec::new(),
        }
    }

    #[test]
    fn test_maxsim_reranker_promotes_tight_proximity_phrase_over_scattered_terms() {
        let scattered = make_hit(
            "chunk_scattered",
            1,
            0.85,
            "Notes",
            "Overview",
            "colbert alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau maxsim upsilon phi chi psi omega alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi reranker",
        );
        let tight = make_hit(
            "chunk_tight",
            2,
            0.78,
            "Notes",
            "Overview",
            "intro colbert maxsim reranker summary",
        );

        let result = rerank_hits_maxsim(
            "colbert maxsim reranker",
            &[scattered, tight],
            &RerankConfig::default(),
        );

        assert_eq!(result.hits.len(), 2);
        assert_eq!(result.hits[0].chunk.id, "chunk_tight");
        assert_eq!(result.hits[0].rank, 1);
        assert_eq!(result.hits[0].citation_id, "[1]");
        assert_eq!(result.hits[1].chunk.id, "chunk_scattered");
        assert_eq!(result.hits[1].rank, 2);
        assert_eq!(result.hits[1].citation_id, "[2]");

        assert_eq!(result.signals[0].original_rank, 2);
        assert_eq!(result.signals[0].new_rank, 1);
        assert!(result.signals[0].proximity_score > result.signals[1].proximity_score + 0.5);
        assert!(result.signals[0].final_score > result.signals[1].final_score);
    }

    #[test]
    fn test_maxsim_reranker_handles_thai_compound_and_subword_matches() {
        // Containment subword match on Thai compound token.
        let contain_score = maxsim_token_score(
            &["ฐานข้อมูล".to_string()],
            &["ฐานข้อมูลเวกเตอร์".to_string()],
        );
        assert!(contain_score > 0.40 && contain_score < 0.85);

        // Non-containment Thai char-3gram Dice similarity.
        let dice_score = maxsim_token_score(
            &["การค้นหาข้อมูล".to_string()],
            &["ระบบค้นหาข้อมูล".to_string()],
        );
        assert!(dice_score > 0.55);

        let irrelevant_thai = make_hit(
            "th_unrelated",
            1,
            0.90,
            "บันทึกประจำวัน",
            "ทั่วไป",
            "วันนี้อากาศแจ่มใสและเหมาะสำหรับการเดินเล่นในสวนสาธารณะช่วงเช้า",
        );
        let relevant_thai = make_hit(
            "th_compound",
            2,
            0.70,
            "ระบบค้นหาฐานข้อมูลเวกเตอร์",
            "สถาปัตยกรรม",
            "สถาปัตยกรรมระบบค้นหาแบบผสมผสานใช้ฐานข้อมูลเวกเตอร์สำหรับจัดอันดับเอกสารภาษาไทย",
        );

        let result = rerank_hits_maxsim(
            "ระบบค้นหา ฐานข้อมูลเวกเตอร์",
            &[irrelevant_thai, relevant_thai],
            &RerankConfig::default(),
        );

        assert_eq!(result.hits.len(), 2);
        assert_eq!(result.hits[0].chunk.id, "th_compound");
        assert_eq!(result.hits[0].rank, 1);
        assert!(result.signals[0].maxsim_score > result.signals[1].maxsim_score);
        assert!(result.signals[0].title_score > result.signals[1].title_score);
    }

    #[test]
    fn test_maxsim_reranker_boosts_code_identifiers_and_title_alignment() {
        let generic = make_hit(
            "code_generic",
            1,
            0.88,
            "Changelog",
            "Misc",
            "minor documentation update for search pipeline without implementation details",
        );
        let aligned = make_hit(
            "code_aligned",
            2,
            0.76,
            "src/rag/reranker.rs",
            "rerank_hits_maxsim lateInteraction",
            "pub fn rerank_hits_maxsim implements lateInteraction MaxSim scoring in pure Rust",
        );

        let result = rerank_hits_maxsim(
            "rerank_hits_maxsim lateInteraction",
            &[generic, aligned],
            &RerankConfig::default(),
        );

        assert_eq!(result.hits.len(), 2);
        assert_eq!(result.hits[0].chunk.id, "code_aligned");
        assert_eq!(result.hits[0].rank, 1);
        assert!(result.signals[0].title_score > 0.80);
        assert!(result.signals[0].maxsim_score > 0.80);
        assert!(result.signals[0].title_score > result.signals[1].title_score);
    }

    #[test]
    fn test_maxsim_reranker_empty_query_or_empty_hits_safe() {
        let empty_hits = rerank_hits_maxsim("rust rag", &[], &RerankConfig::default());
        assert!(empty_hits.hits.is_empty());
        assert!(empty_hits.signals.is_empty());
        assert_eq!(empty_hits.query, "rust rag");

        assert!(maxsim_token_score(&[], &["rust".to_string()]).abs() < 1e-12);
        assert!(maxsim_token_score(&["rust".to_string()], &[]).abs() < 1e-12);
        assert!(proximity_span_score(&[], &["rust".to_string()]).abs() < 1e-12);
        assert!(proximity_span_score(&["rust".to_string()], &[]).abs() < 1e-12);

        let h1 = make_hit("c1", 1, 0.9, "Title A", "Sec A", "rust hybrid rag");
        let h2 = make_hit("c2", 2, 0.4, "Title B", "Sec B", "dense vectors");
        let empty_query = rerank_hits_maxsim("   ...   ", &[h1, h2], &RerankConfig::default());

        assert_eq!(empty_query.hits.len(), 2);
        assert_eq!(empty_query.hits[0].chunk.id, "c1");
        assert_eq!(empty_query.hits[1].chunk.id, "c2");
        for (idx, signal) in empty_query.signals.iter().enumerate() {
            assert_eq!(signal.new_rank, idx + 1);
            assert!(signal.maxsim_score.abs() < 1e-12);
            assert!(signal.proximity_score.abs() < 1e-12);
            assert!(signal.title_score.abs() < 1e-12);
            assert!(signal.final_score.is_finite());
            assert!((0.0..=1.0).contains(&signal.final_score));
        }
    }

    #[test]
    fn test_maxsim_reranker_handles_nan_and_infinite_first_stage_scores() {
        let hits = vec![
            make_hit(
                "nan_hit",
                1,
                f64::NAN,
                "Unrelated",
                "",
                "completely different words",
            ),
            make_hit(
                "inf_hit",
                2,
                f64::INFINITY,
                "Unrelated",
                "",
                "other text without match",
            ),
            make_hit(
                "neg_inf_hit",
                3,
                f64::NEG_INFINITY,
                "MaxSim Guide",
                "ColBERT",
                "colbert maxsim reranker explanation",
            ),
            make_hit(
                "finite_hit",
                4,
                0.8,
                "ColBERT MaxSim",
                "Reranker",
                "colbert maxsim reranker in pure rust",
            ),
        ];

        let result = rerank_hits_maxsim("colbert maxsim reranker", &hits, &RerankConfig::default());
        assert_eq!(result.hits.len(), 4);
        assert_eq!(result.hits[0].chunk.id, "finite_hit");
        for (hit, sig) in result.hits.iter().zip(result.signals.iter()) {
            assert!(hit.score.is_finite());
            assert!((0.0..=1.0).contains(&hit.score));
            assert!(sig.first_stage_score.is_finite());
            assert!(sig.maxsim_score.is_finite());
            assert!(sig.proximity_score.is_finite());
            assert!(sig.title_score.is_finite());
            assert!(sig.final_score.is_finite());
            assert!((0.0..=1.0).contains(&sig.final_score));
        }

        // Config with NaN/out-of-bounds weights and top_k = 0 must sanitize and clamp safely.
        let bad_cfg = RerankConfig {
            blend_alpha: f64::NAN,
            proximity_weight: 5.0,
            title_weight: -2.0,
            top_k: 0,
        };
        let clamped = rerank_hits_maxsim("colbert maxsim", &hits, &bad_cfg);
        assert_eq!(clamped.hits.len(), 1);
        assert!(clamped.hits[0].score.is_finite());
    }

    #[test]
    fn test_maxsim_reranker_deterministic_tiebreak_and_top_k_cap() {
        // Equal final_score ties must break deterministically by original_rank, then chunk.id.
        let tied = vec![
            make_hit("chunk_c", 2, 0.5, "Same", "Same", "rust reranker"),
            make_hit("chunk_b", 1, 0.5, "Same", "Same", "rust reranker"),
            make_hit("chunk_a", 1, 0.5, "Same", "Same", "rust reranker"),
            make_hit("chunk_d", 3, 0.5, "Same", "Same", "rust reranker"),
        ];

        let cfg_small = RerankConfig {
            top_k: 3,
            ..RerankConfig::default()
        };
        let run1 = rerank_hits_maxsim("rust reranker", &tied, &cfg_small);
        let run2 = rerank_hits_maxsim("rust reranker", &tied, &cfg_small);

        let ids1: Vec<&str> = run1.hits.iter().map(|h| h.chunk.id.as_str()).collect();
        let ids2: Vec<&str> = run2.hits.iter().map(|h| h.chunk.id.as_str()).collect();
        assert_eq!(ids1, vec!["chunk_a", "chunk_b", "chunk_c"]);
        assert_eq!(ids1, ids2);
        for (idx, hit) in run1.hits.iter().enumerate() {
            assert_eq!(hit.rank, idx + 1);
            assert_eq!(hit.citation_id, format!("[{}]", idx + 1));
        }

        // top_k > 100 must clamp to 100.
        let many: Vec<RagHit> = (1..=115)
            .map(|i| {
                make_hit(
                    &format!("chunk_{i:03}"),
                    i,
                    0.5,
                    "Doc",
                    "Sec",
                    "rust reranker benchmark",
                )
            })
            .collect();
        let cfg_over = RerankConfig {
            top_k: 250,
            ..RerankConfig::default()
        };
        let capped = rerank_hits_maxsim("rust reranker", &many, &cfg_over);
        assert_eq!(capped.hits.len(), 100);
        assert_eq!(capped.signals.len(), 100);
        assert_eq!(capped.hits[99].rank, 100);
        assert_eq!(capped.hits[99].citation_id, "[100]");
    }

    #[test]
    fn test_explain_maxsim_score_thai_and_english_proximity() {
        let cfg = RerankConfig::default();

        // English tight vs scattered proximity.
        let en_query = "colbert maxsim reranker";
        let en_tight_text = "intro colbert maxsim reranker summary";
        let en_scattered_text = "colbert alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi maxsim omicron pi rho sigma tau upsilon phi chi psi omega reranker";

        let en_tight = explain_maxsim_score(en_query, en_tight_text, &cfg);
        let en_scattered = explain_maxsim_score(en_query, en_scattered_text, &cfg);

        // Deterministic output.
        assert_eq!(en_tight, explain_maxsim_score(en_query, en_tight_text, &cfg));
        assert_eq!(en_tight["doc_token_count"].as_u64(), Some(5));
        assert_eq!(
            en_tight["query_tokens"].as_array().map(Vec::len),
            Some(3)
        );
        assert_eq!(
            en_tight["token_matches"].as_array().map(Vec::len),
            Some(3)
        );

        let en_tight_prox = en_tight["proximity_bonus"].as_f64().unwrap_or(f64::NAN);
        let en_scattered_prox = en_scattered["proximity_bonus"].as_f64().unwrap_or(f64::NAN);
        let en_tight_combined = en_tight["combined_score"].as_f64().unwrap_or(f64::NAN);
        let en_scattered_combined = en_scattered["combined_score"].as_f64().unwrap_or(f64::NAN);

        assert!(en_tight_prox.is_finite() && en_scattered_prox.is_finite());
        assert!(en_tight_combined.is_finite() && en_scattered_combined.is_finite());
        assert!(en_tight_prox > en_scattered_prox);
        assert!(en_tight_combined > en_scattered_combined);

        // Thai tight vs scattered proximity.
        let th_query = "ระบบค้นหา ฐานข้อมูล";
        let th_tight_text = "ระบบค้นหา ฐานข้อมูล";
        let th_scattered_text = "ระบบค้นหา alpha beta gamma delta epsilon zeta eta theta iota kappa lambda mu nu xi omicron pi rho sigma tau upsilon phi chi psi omega ฐานข้อมูล";

        let th_tight = explain_maxsim_score(th_query, th_tight_text, &cfg);
        let th_scattered = explain_maxsim_score(th_query, th_scattered_text, &cfg);

        let th_tight_maxsim = th_tight["maxsim_score"].as_f64().unwrap_or(f64::NAN);
        let th_tight_prox = th_tight["proximity_bonus"].as_f64().unwrap_or(f64::NAN);
        let th_scattered_prox = th_scattered["proximity_bonus"].as_f64().unwrap_or(f64::NAN);
        let th_tight_combined = th_tight["combined_score"].as_f64().unwrap_or(f64::NAN);
        let th_scattered_combined = th_scattered["combined_score"].as_f64().unwrap_or(f64::NAN);

        assert!(th_tight_maxsim > 0.99);
        assert!(th_tight_prox.is_finite() && th_scattered_prox.is_finite());
        assert!(th_tight_combined.is_finite() && th_scattered_combined.is_finite());
        assert!(th_tight_prox > th_scattered_prox);
        assert!(th_tight_combined > th_scattered_combined);
        let th_tight_span = th_tight["proximity_span"]["min_span"]
            .as_u64()
            .unwrap_or(u64::MAX);
        let th_scattered_span = th_scattered["proximity_span"]["min_span"]
            .as_u64()
            .unwrap_or(0);
        assert!(th_tight_span < th_scattered_span);

        // Empty / punctuation-only query returns zeroed finite scores safely, even with non-finite cfg weights.
        let bad_cfg = RerankConfig {
            blend_alpha: f64::NAN,
            proximity_weight: f64::INFINITY,
            title_weight: f64::NEG_INFINITY,
            top_k: 0,
        };
        for empty_q in ["", "   ...   "] {
            let explained = explain_maxsim_score(empty_q, en_tight_text, &bad_cfg);
            assert_eq!(explained["query_tokens"].as_array().map(Vec::len), Some(0));
            assert_eq!(explained["token_matches"].as_array().map(Vec::len), Some(0));
            assert_eq!(explained["doc_token_count"].as_u64(), Some(5));

            let maxsim = explained["maxsim_score"].as_f64().unwrap_or(f64::NAN);
            let prox = explained["proximity_bonus"].as_f64().unwrap_or(f64::NAN);
            let combined = explained["combined_score"].as_f64().unwrap_or(f64::NAN);

            assert!(maxsim.is_finite() && maxsim.abs() < 1e-12);
            assert!(prox.is_finite() && prox.abs() < 1e-12);
            assert!(combined.is_finite() && combined.abs() < 1e-12);
        }
    }

    #[test]
    fn test_maxsim_reranker_200_candidates_and_oversized_chunk_bounded() {
        let query = "colbert maxsim reranker ระบบค้นหา ฐานข้อมูลเวกเตอร์";

        // Build an oversized >30KB bilingual chunk whose trailing query terms sit far beyond
        // MAX_DOC_TOKENS_FOR_MAXSIM so per-document comparison remains bounded.
        let filler_unit = "archive telemetry entry batch payload บันทึกสำรองระบบทั่วไป ";
        let mut oversized_text = String::with_capacity(36 * 1024);
        while oversized_text.len() < 32 * 1024 {
            oversized_text.push_str(filler_unit);
        }
        oversized_text.push_str("colbert maxsim reranker ระบบค้นหา ฐานข้อมูลเวกเตอร์");
        assert!(oversized_text.len() >= 30 * 1024);

        let oversized_hit = make_hit(
            "oversized_30kb",
            1,
            0.85,
            "Archive Log",
            "Bulk Dump",
            &oversized_text,
        );

        let bilingual_target = make_hit(
            "bilingual_target",
            120,
            0.78,
            "ColBERT MaxSim Reranker ระบบค้นหา",
            "ฐานข้อมูลเวกเตอร์",
            "colbert maxsim reranker ระบบค้นหา ฐานข้อมูลเวกเตอร์ for fast hybrid retrieval",
        );

        let mut candidates: Vec<RagHit> = Vec::with_capacity(200);
        candidates.push(oversized_hit.clone());
        candidates.push(bilingual_target);
        for i in 1..=198usize {
            let score = 0.90 - (i as f64) * 0.0035;
            let (title, section, text) = if i % 2 == 0 {
                (
                    format!("Pipeline Report {i}"),
                    "Telemetry".to_string(),
                    format!(
                        "distributed pipeline telemetry metrics ประมวลผลข้อมูลทั่วไป batch {i}"
                    ),
                )
            } else {
                (
                    format!("บันทึกเอกสาร {i}"),
                    "Storage".to_string(),
                    format!(
                        "storage engine snapshot backup บันทึกโครงสร้างไฟล์เอกสาร shard {i}"
                    ),
                )
            };
            candidates.push(make_hit(
                &format!("cand_{i:03}"),
                i + 2,
                score,
                &title,
                &section,
                &text,
            ));
        }
        assert_eq!(candidates.len(), 200);

        let cfg = RerankConfig {
            top_k: 25,
            ..RerankConfig::default()
        };

        let started = Instant::now();
        let run1 = rerank_hits_maxsim(query, &candidates, &cfg);
        let elapsed = started.elapsed();
        let run2 = rerank_hits_maxsim(query, &candidates, &cfg);

        assert!(
            elapsed < std::time::Duration::from_secs(5),
            "reranking 200 bilingual candidates with oversized 30KB chunk took too long: {elapsed:?}"
        );
        assert_eq!(run1.hits.len(), 25);
        assert_eq!(run1.signals.len(), 25);
        assert_eq!(run2.hits.len(), 25);
        assert_eq!(run2.signals.len(), 25);
        assert_eq!(run1.hits[0].chunk.id, "bilingual_target");

        for (idx, (h1, h2)) in run1.hits.iter().zip(run2.hits.iter()).enumerate() {
            assert_eq!(h1.chunk.id, h2.chunk.id);
            assert_eq!(h1.rank, idx + 1);
            assert_eq!(h1.rank, h2.rank);
            assert_eq!(h1.citation_id, format!("[{}]", idx + 1));
            assert_eq!(h1.citation_id, h2.citation_id);
            assert!(h1.score.is_finite() && (0.0..=1.0).contains(&h1.score));
            assert_eq!(h1.score.to_bits(), h2.score.to_bits());
        }

        for (idx, (s1, s2)) in run1.signals.iter().zip(run2.signals.iter()).enumerate() {
            assert_eq!(s1.chunk_id, s2.chunk_id);
            assert_eq!(s1.original_rank, s2.original_rank);
            assert_eq!(s1.new_rank, idx + 1);
            assert_eq!(s1.new_rank, s2.new_rank);
            assert!(s1.first_stage_score.is_finite());
            assert!(s1.maxsim_score.is_finite() && (0.0..=1.0).contains(&s1.maxsim_score));
            assert!(s1.proximity_score.is_finite() && (0.0..=1.0).contains(&s1.proximity_score));
            assert!(s1.title_score.is_finite() && (0.0..=1.0).contains(&s1.title_score));
            assert!(s1.final_score.is_finite() && (0.0..=1.0).contains(&s1.final_score));
            assert_eq!(s1.maxsim_score.to_bits(), s2.maxsim_score.to_bits());
            assert_eq!(s1.proximity_score.to_bits(), s2.proximity_score.to_bits());
            assert_eq!(s1.title_score.to_bits(), s2.title_score.to_bits());
            assert_eq!(s1.final_score.to_bits(), s2.final_score.to_bits());
        }

        for window in run1.signals.windows(2) {
            assert!(window[0].final_score >= window[1].final_score);
        }

        // Verify the oversized chunk itself scores finitely and that tokens past
        // MAX_DOC_TOKENS_FOR_MAXSIM are bounded out of MaxSim and proximity comparisons.
        let oversized_only = rerank_hits_maxsim(query, &[oversized_hit], &cfg);
        assert_eq!(oversized_only.hits.len(), 1);
        assert!(oversized_only.signals[0].final_score.is_finite());
        assert!((0.0..=1.0).contains(&oversized_only.signals[0].final_score));

        let q_pair = vec!["colbert".to_string(), "ฐานข้อมูลเวกเตอร์".to_string()];
        let capped_doc = vec!["filler".to_string(); MAX_DOC_TOKENS_FOR_MAXSIM];
        let mut extended_doc = capped_doc.clone();
        extended_doc.extend(q_pair.iter().cloned());
        assert_eq!(
            maxsim_token_score(&q_pair, &capped_doc).to_bits(),
            maxsim_token_score(&q_pair, &extended_doc).to_bits()
        );
        assert_eq!(
            proximity_span_score(&q_pair, &capped_doc).to_bits(),
            proximity_span_score(&q_pair, &extended_doc).to_bits()
        );
    }
}
