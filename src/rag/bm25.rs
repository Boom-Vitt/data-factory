use crate::brain::types::BrainChunk;
use crate::config::{atomic_write, StorePaths};
use crate::rag::tokenizer::tokenize;
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::{HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use unicode_normalization::UnicodeNormalization;

const WEIGHT_TITLE: f32 = 2.5;
const WEIGHT_SECTION: f32 = 1.8;
const WEIGHT_TAGS: f32 = 2.0;
const WEIGHT_TEXT: f32 = 1.0;

const DEFAULT_K1: f64 = 1.5;
const DEFAULT_B: f64 = 0.75;
const COVERAGE_BOOST_WEIGHT: f64 = 0.15;
const MAX_QUERY_TERMS: usize = 256;
const MAX_SUGGEST_LIMIT: usize = 100;
const MAX_SUGGEST_PREFIX_CHARS: usize = 256;
const MAX_SUGGEST_PREFIX_RAW_CHARS: usize = MAX_SUGGEST_PREFIX_CHARS * 4;
const MIN_SNIPPET_CHARS: usize = 40;
const WORD_SNAP_LIMIT: usize = 16;

fn default_k1() -> f64 {
    DEFAULT_K1
}

fn default_b() -> f64 {
    DEFAULT_B
}

/// Returns the on-disk JSON path for the persisted BM25F inverted index.
pub fn bm25_index_path(paths: &StorePaths) -> PathBuf {
    paths.rag.join("bm25.json")
}

/// Pure-Rust persistent Okapi BM25F inverted index over [`BrainChunk`]s.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct Bm25Index {
    /// Inverted posting lists mapping `term -> Vec<(doc_idx, weighted_tf)>`.
    #[serde(default)]
    pub postings: HashMap<String, Vec<(usize, f32)>>,
    /// Chunk IDs indexed by `doc_idx`.
    #[serde(default)]
    pub chunk_ids: Vec<String>,
    /// Field-weighted document lengths indexed by `doc_idx`.
    #[serde(default)]
    pub doc_lengths: Vec<f32>,
    /// Mean weighted document length across indexed chunks.
    #[serde(default)]
    pub avg_doc_len: f64,
    /// Term-frequency saturation parameter (`1.5`).
    #[serde(default = "default_k1")]
    pub k1: f64,
    /// Document-length normalization parameter (`0.75`).
    #[serde(default = "default_b")]
    pub b: f64,
}

#[inline]
fn sanitize_score(score: f64) -> f64 {
    if score.is_finite() && score > 0.0 {
        score.clamp(0.0, f64::MAX)
    } else {
        0.0
    }
}

fn compute_avg_doc_len(doc_lengths: &[f32]) -> f64 {
    if doc_lengths.is_empty() {
        return 0.0;
    }
    let total: f64 = doc_lengths
        .iter()
        .map(|&len| {
            let v = f64::from(len);
            if v.is_finite() && v >= 0.0 {
                v
            } else {
                0.0
            }
        })
        .sum();
    let avg = total / doc_lengths.len() as f64;
    if avg.is_finite() && avg >= 0.0 {
        avg
    } else {
        0.0
    }
}

fn add_field_tokens(text: &str, weight: f32, term_weights: &mut HashMap<String, f32>) {
    if text.is_empty() || !weight.is_finite() || weight <= 0.0 {
        return;
    }
    for token in tokenize(text) {
        let entry = term_weights.entry(token).or_insert(0.0);
        let next = *entry + weight;
        *entry = if next.is_finite() { next } else { f32::MAX };
    }
    for concept_tag in crate::rag::crosslingual::extract_crosslingual_concept_tags(text) {
        let entry = term_weights.entry(concept_tag).or_insert(0.0);
        let next = *entry + weight;
        *entry = if next.is_finite() { next } else { f32::MAX };
    }
}

fn collect_chunk_term_weights(chunk: &BrainChunk, term_weights: &mut HashMap<String, f32>) {
    add_field_tokens(&chunk.doc_title, WEIGHT_TITLE, term_weights);
    add_field_tokens(&chunk.section, WEIGHT_SECTION, term_weights);
    for tag in &chunk.tags {
        add_field_tokens(tag, WEIGHT_TAGS, term_weights);
    }
    add_field_tokens(&chunk.text, WEIGHT_TEXT, term_weights);
    if !chunk.created_at.trim().is_empty() {
        for (_, iso) in
            crate::brain::chunker::annotate_relative_date_anchors(&chunk.text, &chunk.created_at)
        {
            add_field_tokens(&iso, WEIGHT_TAGS, term_weights);
        }
    }
}

fn is_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036F}'
            | '\u{0E31}'
            | '\u{0E34}'..='\u{0E3A}'
            | '\u{0E47}'..='\u{0E4E}'
            | '\u{1AB0}'..='\u{1AFF}'
            | '\u{1DC0}'..='\u{1DFF}'
            | '\u{20D0}'..='\u{20FF}'
            | '\u{FE20}'..='\u{FE2F}'
    )
}

/// Extracts a UTF-8 and Thai-safe excerpt of at most `max_chars.max(40)` characters
/// focused on the character window with the highest density of `matched_terms`
/// (case-insensitive).
///
/// Adds `"..."` prefix and/or suffix only when trimmed on that side, and avoids
/// splitting Thai combining marks or nearby word boundaries.
pub fn extract_best_snippet(text: &str, matched_terms: &[String], max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let limit = max_chars.max(MIN_SNIPPET_CHARS);
    let char_indices: Vec<(usize, char)> = trimmed.char_indices().collect();
    let total_chars = char_indices.len();
    if total_chars <= limit {
        return trimmed.to_string();
    }

    // Build lowercase text with a byte-to-original-char-index map so case-folding
    // that alters UTF-8 byte length or char count maps safely back to `trimmed`.
    let mut lower_text = String::with_capacity(trimmed.len());
    let mut lower_byte_to_char: Vec<usize> = Vec::with_capacity(trimmed.len());
    for (char_idx, &(_, ch)) in char_indices.iter().enumerate() {
        for lc in ch.to_lowercase() {
            let mut buf = [0u8; 4];
            let encoded = lc.encode_utf8(&mut buf);
            lower_text.push_str(encoded);
            lower_byte_to_char.resize(lower_byte_to_char.len() + encoded.len(), char_idx);
        }
    }

    let mut seen_needles: HashSet<String> = HashSet::with_capacity(matched_terms.len());
    let mut needles: Vec<String> = Vec::with_capacity(matched_terms.len());
    for term in matched_terms {
        let normalized = term.trim().to_lowercase();
        if !normalized.is_empty() && seen_needles.insert(normalized.clone()) {
            needles.push(normalized);
        }
    }

    let mut hits: Vec<(usize, usize, usize)> = Vec::new();
    for (term_idx, needle) in needles.iter().enumerate() {
        for (byte_start, matched) in lower_text.match_indices(needle.as_str()) {
            let byte_end = byte_start + matched.len();
            if let (Some(&orig_start), Some(&orig_last)) = (
                lower_byte_to_char.get(byte_start),
                lower_byte_to_char.get(byte_end.saturating_sub(1)),
            ) {
                hits.push((orig_start, (orig_last + 1).min(total_chars), term_idx));
            }
        }
    }
    hits.sort_unstable();

    let inner_budget = limit.saturating_sub(6);
    let mut best_distinct = 0usize;
    let mut best_count = 0usize;
    let mut best_span = usize::MAX;
    let mut best_cluster: Option<(usize, usize)> = None;

    let mut term_counts = vec![0usize; needles.len()];
    let mut distinct = 0usize;
    let mut right = 0usize;
    for (left, &(anchor, first_end, _)) in hits.iter().enumerate() {
        let window_limit = anchor.saturating_add(inner_budget);
        if right < left {
            right = left;
        }
        while right < hits.len() {
            let (start, end, term_idx) = hits[right];
            if start >= window_limit {
                break;
            }
            if end <= window_limit || right == left {
                if term_counts[term_idx] == 0 {
                    distinct += 1;
                }
                term_counts[term_idx] += 1;
                right += 1;
            } else {
                break;
            }
        }

        let count = right.saturating_sub(left);
        let cluster_end = if count > 0 {
            hits[right - 1].1.min(window_limit).max(first_end.min(window_limit))
        } else {
            first_end.min(window_limit)
        };
        let span = cluster_end.saturating_sub(anchor);
        let is_better = (distinct, count) > (best_distinct, best_count)
            || ((distinct, count) == (best_distinct, best_count) && span < best_span);
        if is_better {
            best_distinct = distinct;
            best_count = count;
            best_span = span;
            best_cluster = Some((anchor, cluster_end));
        }

        if right > left {
            let leaving_term = hits[left].2;
            term_counts[leaving_term] = term_counts[leaving_term].saturating_sub(1);
            if term_counts[leaving_term] == 0 {
                distinct = distinct.saturating_sub(1);
            }
        }
    }

    let (cluster_start, cluster_end) = best_cluster.unwrap_or((0, 0));
    let (mut win_start, mut win_end) = if best_cluster.is_some() {
        let cluster_len = cluster_end.saturating_sub(cluster_start);
        if cluster_len >= inner_budget {
            (
                cluster_start,
                (cluster_start + inner_budget).min(total_chars),
            )
        } else {
            let spare = inner_budget - cluster_len;
            let start = cluster_start.saturating_sub(spare / 2);
            let end = (start + inner_budget).min(total_chars);
            let start = end.saturating_sub(inner_budget);
            (start, end)
        }
    } else {
        (0, (limit - 3).min(total_chars))
    };

    // Reclaim the 3-char ellipsis budget when anchored to either end of the text.
    if win_start == 0 && win_end < total_chars {
        win_end = (limit - 3).min(total_chars);
    } else if win_end == total_chars && win_start > 0 {
        win_start = total_chars.saturating_sub(limit - 3);
    }

    // Snap `win_start` to a nearby word boundary without crossing `cluster_start`,
    // and skip any leading whitespace or orphaned combining marks.
    if win_start > 0 {
        if !char_indices[win_start - 1].1.is_whitespace()
            && !char_indices[win_start].1.is_whitespace()
        {
            let snap_cap = if best_cluster.is_some() {
                cluster_start.min(win_start + WORD_SNAP_LIMIT)
            } else {
                win_start + WORD_SNAP_LIMIT
            }
            .clamp(win_start, win_end.saturating_sub(1));
            if let Some(rel) = char_indices[win_start..snap_cap]
                .iter()
                .position(|&(_, ch)| ch.is_whitespace())
            {
                win_start += rel;
            }
        }
        while win_start + 1 < win_end
            && (char_indices[win_start].1.is_whitespace()
                || is_combining_mark(char_indices[win_start].1))
        {
            win_start += 1;
        }
    }

    // Snap `win_end` to a nearby word boundary without cutting `cluster_end`,
    // and never split a trailing Thai/Unicode combining-mark cluster.
    if win_end < total_chars {
        if !char_indices[win_end - 1].1.is_whitespace()
            && !char_indices[win_end].1.is_whitespace()
        {
            let snap_floor = if best_cluster.is_some() {
                cluster_end.max(win_end.saturating_sub(WORD_SNAP_LIMIT))
            } else {
                win_end.saturating_sub(WORD_SNAP_LIMIT)
            }
            .clamp(win_start + 1, win_end);
            if let Some(rel) = char_indices[snap_floor..win_end]
                .iter()
                .rposition(|&(_, ch)| ch.is_whitespace())
            {
                win_end = snap_floor + rel;
            }
        }
        while win_end > win_start + 1 && char_indices[win_end - 1].1.is_whitespace() {
            win_end -= 1;
        }
        if win_end < total_chars && is_combining_mark(char_indices[win_end].1) {
            let mut adjusted = win_end;
            while adjusted > win_start && is_combining_mark(char_indices[adjusted].1) {
                adjusted -= 1;
            }
            if adjusted > win_start {
                win_end = adjusted;
            }
            while win_end > win_start + 1 && char_indices[win_end - 1].1.is_whitespace() {
                win_end -= 1;
            }
        }
    }

    let start_byte = char_indices[win_start].0;
    let end_byte = if win_end < total_chars {
        char_indices[win_end].0
    } else {
        trimmed.len()
    };
    let excerpt = &trimmed[start_byte..end_byte];

    let mut snippet = String::with_capacity(excerpt.len() + 6);
    if win_start > 0 {
        snippet.push_str("...");
    }
    snippet.push_str(excerpt);
    if win_end < total_chars {
        snippet.push_str("...");
    }
    snippet
}

impl Bm25Index {
    /// Builds a field-weighted BM25F inverted index from the supplied chunks.
    ///
    /// Field weights: `doc_title` = 2.5, `section` = 1.8, `tags` = 2.0, `text` = 1.0.
    pub fn build(chunks: &[BrainChunk]) -> Self {
        let mut postings: HashMap<String, Vec<(usize, f32)>> = HashMap::new();
        let mut chunk_ids = Vec::with_capacity(chunks.len());
        let mut doc_lengths = Vec::with_capacity(chunks.len());
        let mut term_weights: HashMap<String, f32> = HashMap::with_capacity(64);

        for (doc_idx, chunk) in chunks.iter().enumerate() {
            chunk_ids.push(chunk.id.clone());

            collect_chunk_term_weights(chunk, &mut term_weights);

            let mut doc_len = 0.0_f64;
            for (term, weighted_tf) in term_weights.drain() {
                if weighted_tf.is_finite() && weighted_tf > 0.0 {
                    doc_len += f64::from(weighted_tf);
                    postings.entry(term).or_default().push((doc_idx, weighted_tf));
                }
            }

            let doc_len_f32 = if doc_len.is_finite() && doc_len >= 0.0 {
                doc_len.min(f64::from(f32::MAX)) as f32
            } else {
                0.0
            };
            doc_lengths.push(doc_len_f32);
        }

        let avg_doc_len = compute_avg_doc_len(&doc_lengths);

        Self {
            postings,
            chunk_ids,
            doc_lengths,
            avg_doc_len,
            k1: DEFAULT_K1,
            b: DEFAULT_B,
        }
    }

    fn validate(&self) -> Result<()> {
        let doc_count = self.chunk_ids.len();
        if self.doc_lengths.len() != doc_count {
            bail!(
                "corrupted BM25 index: doc_lengths count ({}) does not match doc_count ({doc_count})",
                self.doc_lengths.len()
            );
        }
        if !self.avg_doc_len.is_finite() || self.avg_doc_len < 0.0 {
            bail!(
                "corrupted BM25 index: invalid avg_doc_len ({})",
                self.avg_doc_len
            );
        }
        if doc_count == 0 && self.avg_doc_len > 0.0 {
            bail!(
                "corrupted BM25 index: non-zero avg_doc_len ({}) with doc_count 0",
                self.avg_doc_len
            );
        }
        if !self.k1.is_finite() || self.k1 < 0.0 {
            bail!("corrupted BM25 index: invalid k1 ({})", self.k1);
        }
        if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) {
            bail!("corrupted BM25 index: invalid b ({})", self.b);
        }
        for (doc_idx, &len) in self.doc_lengths.iter().enumerate() {
            if !len.is_finite() || len < 0.0 {
                bail!("corrupted BM25 index: invalid doc_lengths[{doc_idx}] ({len})");
            }
        }
        for (term, list) in &self.postings {
            for &(doc_idx, weighted_tf) in list {
                if doc_idx >= doc_count {
                    bail!(
                        "corrupted BM25 index: posting for term '{term}' references out-of-bounds doc_idx {doc_idx} (doc_count={doc_count})"
                    );
                }
                if !weighted_tf.is_finite() || weighted_tf < 0.0 {
                    bail!(
                        "corrupted BM25 index: posting for term '{term}' has invalid weight ({weighted_tf})"
                    );
                }
            }
        }
        Ok(())
    }

    /// Persists the index atomically to `paths.rag/bm25.json`.
    pub fn save(&self, paths: &StorePaths) -> Result<()> {
        let path = bm25_index_path(paths);
        let bytes = serde_json::to_vec(self).context("failed to serialize BM25 index")?;
        atomic_write(&path, &bytes)
            .with_context(|| format!("failed to persist BM25 index to {}", path.display()))?;
        Ok(())
    }

    /// Loads a previously saved index from `paths.rag/bm25.json`, returning `Ok(None)` if absent.
    ///
    /// Returns an error if the file is unreadable, contains malformed/truncated JSON,
    /// or fails structural/numeric invariant validation.
    pub fn load(paths: &StorePaths) -> Result<Option<Self>> {
        let path = bm25_index_path(paths);
        let bytes = match fs::read(&path) {
            Ok(bytes) => bytes,
            Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(None),
            Err(err) => {
                return Err(err)
                    .with_context(|| format!("failed to read BM25 index from {}", path.display()));
            }
        };
        if bytes.iter().find(|b| !b.is_ascii_whitespace()) != Some(&b'{') {
            anyhow::bail!("BM25 index in {} must be a JSON object", path.display());
        }
        let index: Self = serde_json::from_slice(&bytes)
            .with_context(|| format!("failed to deserialize BM25 index from {}", path.display()))?;
        index
            .validate()
            .with_context(|| format!("invalid BM25 index in {}", path.display()))?;
        Ok(Some(index))
    }

    /// Searches the index with Robertson-Sparck Jones IDF and Okapi BM25 TF saturation,
    /// applying a smooth multi-term query coverage boost via [`Self::search_with_coverage`].
    ///
    /// Returns `(chunk_id, score, matched_terms)` sorted descending by score with
    /// deterministic ascending `chunk_id` tie-breaking.
    pub fn search(&self, query: &str, top_k: usize) -> Vec<(String, f64, Vec<String>)> {
        self.search_with_coverage(query, top_k)
    }

    /// Searches the index with Okapi BM25F scoring and a smooth query-term coverage boost.
    ///
    /// For multi-term queries (`query_unique >= 2`), each document's BM25 score is scaled by
    /// `1.0 + 0.15 * (matched_unique / query_unique)` so chunks covering more distinct query
    /// terms rank ahead of single-term repetition. Single-term queries keep exact unboosted
    /// BM25 math unchanged.
    pub fn search_with_coverage(
        &self,
        query: &str,
        top_k: usize,
    ) -> Vec<(String, f64, Vec<String>)> {
        if top_k == 0 || self.chunk_ids.is_empty() || query.trim().is_empty() {
            return Vec::new();
        }

        let mut raw_terms = tokenize(query);
        for concept_tag in crate::rag::crosslingual::extract_crosslingual_concept_tags(query) {
            raw_terms.push(concept_tag);
        }
        if raw_terms.is_empty() {
            return Vec::new();
        }

        let mut seen: HashSet<&str> = HashSet::with_capacity(raw_terms.len().min(MAX_QUERY_TERMS));
        let query_terms: Vec<&str> = raw_terms
            .iter()
            .map(String::as_str)
            .filter(|term| seen.insert(*term))
            .take(MAX_QUERY_TERMS)
            .collect();
        let query_unique = query_terms.len();
        if query_unique == 0 {
            return Vec::new();
        }

        let n = self.chunk_ids.len() as f64;
        let avg_dl = if self.avg_doc_len.is_finite() && self.avg_doc_len > 0.0 {
            self.avg_doc_len
        } else {
            1.0
        };
        let k1 = if self.k1.is_finite() && self.k1 >= 0.0 {
            self.k1
        } else {
            DEFAULT_K1
        };
        let b = if self.b.is_finite() && (0.0..=1.0).contains(&self.b) {
            self.b
        } else {
            DEFAULT_B
        };

        let mut scores: HashMap<usize, (f64, Vec<&str>)> = HashMap::new();

        for &term in &query_terms {
            let Some(postings) = self.postings.get(term) else {
                continue;
            };
            let df = postings.len() as f64;
            if !df.is_finite() || df <= 0.0 {
                continue;
            }

            let ratio = (n - df + 0.5) / (df + 0.5);
            if !ratio.is_finite() || ratio <= 0.0 {
                continue;
            }
            let idf = (1.0 + ratio).ln();
            if !idf.is_finite() || idf <= 0.0 {
                continue;
            }

            for &(doc_idx, weighted_tf) in postings {
                if doc_idx >= self.chunk_ids.len() {
                    continue;
                }
                let tf = f64::from(weighted_tf);
                if !tf.is_finite() || tf <= 0.0 {
                    continue;
                }
                let doc_len = self
                    .doc_lengths
                    .get(doc_idx)
                    .copied()
                    .map(f64::from)
                    .filter(|len| len.is_finite() && *len >= 0.0)
                    .unwrap_or(avg_dl);
                let norm = 1.0 - b + b * (doc_len / avg_dl);
                if !norm.is_finite() || norm < 0.0 {
                    continue;
                }
                let denom = tf + k1 * norm;
                if !denom.is_finite() || denom <= 0.0 {
                    continue;
                }
                let term_score = idf * (tf * (k1 + 1.0)) / denom;
                if !term_score.is_finite() || term_score <= 0.0 {
                    continue;
                }
                let entry = scores.entry(doc_idx).or_insert_with(|| (0.0, Vec::new()));
                let next_score = entry.0 + term_score;
                entry.0 = if next_score.is_finite() {
                    next_score
                } else {
                    f64::MAX
                };
                if !entry.1.contains(&term) {
                    entry.1.push(term);
                }
            }
        }

        let mut ranked: Vec<(usize, f64, Vec<&str>)> = scores
            .into_iter()
            .filter_map(|(doc_idx, (raw_score, terms))| {
                let raw_score = sanitize_score(raw_score);
                if raw_score <= 0.0 {
                    return None;
                }
                let boosted = if query_unique >= 2 {
                    let coverage = terms.len() as f64 / query_unique as f64;
                    raw_score * (1.0 + COVERAGE_BOOST_WEIGHT * coverage)
                } else {
                    raw_score
                };
                let score = sanitize_score(boosted);
                (score > 0.0).then_some((doc_idx, score, terms))
            })
            .collect();

        let cmp = |a: &(usize, f64, Vec<&str>), b: &(usize, f64, Vec<&str>)| {
            sanitize_score(b.1)
                .total_cmp(&sanitize_score(a.1))
                .then_with(|| self.chunk_ids[a.0].cmp(&self.chunk_ids[b.0]))
                .then_with(|| a.0.cmp(&b.0))
        };

        if ranked.len() > top_k {
            ranked.select_nth_unstable_by(top_k, cmp);
            ranked.truncate(top_k);
        }
        ranked.sort_by(cmp);

        ranked
            .into_iter()
            .map(|(doc_idx, score, terms)| {
                (
                    self.chunk_ids[doc_idx].clone(),
                    score,
                    terms.into_iter().map(str::to_string).collect(),
                )
            })
            .collect()
    }

    /// Returns up to `limit` highest document-frequency terms `(term, doc_freq)`
    /// sorted descending by document frequency with ascending lexicographical tie-breaking.
    pub fn top_terms(&self, limit: usize) -> Vec<(String, usize)> {
        if limit == 0 || self.postings.is_empty() {
            return Vec::new();
        }

        let mut terms: Vec<(&str, usize)> = self
            .postings
            .iter()
            .filter_map(|(term, list)| {
                (!list.is_empty()
                    && !term.starts_with(crate::rag::crosslingual::CONCEPT_TAG_PREFIX))
                .then_some((term.as_str(), list.len()))
            })
            .collect();

        let cmp = |a: &(&str, usize), b: &(&str, usize)| {
            b.1.cmp(&a.1).then_with(|| a.0.cmp(b.0))
        };

        if terms.len() > limit {
            terms.select_nth_unstable_by(limit, cmp);
            terms.truncate(limit);
        }
        terms.sort_by(cmp);

        terms
            .into_iter()
            .map(|(term, df)| (term.to_string(), df))
            .collect()
    }

    /// Returns up to `limit.clamp(1, 100)` indexed terms `(term, doc_freq)` whose
    /// normalized form starts with `prefix` (UTF-8 NFC, lowercased, trimmed).
    ///
    /// When the normalized prefix is empty, delegates to [`Self::top_terms`].
    /// Matching terms are sorted descending by document frequency, then ascending
    /// by character length, then ascending lexicographically.
    pub fn suggest_terms(&self, prefix: &str, limit: usize) -> Vec<(String, usize)> {
        if self.postings.is_empty() {
            return Vec::new();
        }
        let max_results = limit.clamp(1, MAX_SUGGEST_LIMIT);

        let trimmed = prefix.trim();
        if trimmed.is_empty() {
            return self.top_terms(max_results);
        }

        // Guard against adversarial huge prefixes before NFC normalization/allocation
        // without byte-slicing multi-byte UTF-8 characters (such as Thai).
        if trimmed.chars().nth(MAX_SUGGEST_PREFIX_RAW_CHARS).is_some() {
            return Vec::new();
        }

        let normalized = trimmed.nfc().collect::<String>().to_lowercase();
        let normalized = normalized.trim();
        if normalized.is_empty() {
            return self.top_terms(max_results);
        }
        if normalized.chars().nth(MAX_SUGGEST_PREFIX_CHARS).is_some() {
            return Vec::new();
        }

        let allow_xl = normalized.starts_with(crate::rag::crosslingual::CONCEPT_TAG_PREFIX);
        let mut matches: Vec<(&str, usize, usize)> = self
            .postings
            .iter()
            .filter(|(term, list)| {
                !list.is_empty()
                    && (allow_xl
                        || !term.starts_with(crate::rag::crosslingual::CONCEPT_TAG_PREFIX))
                    && term.starts_with(normalized)
            })
            .map(|(term, list)| (term.as_str(), list.len(), term.chars().count()))
            .collect();

        let cmp = |a: &(&str, usize, usize), b: &(&str, usize, usize)| {
            b.1.cmp(&a.1)
                .then_with(|| a.2.cmp(&b.2))
                .then_with(|| a.0.cmp(b.0))
        };

        if matches.len() > max_results {
            matches.select_nth_unstable_by(max_results, cmp);
            matches.truncate(max_results);
        }
        matches.sort_by(cmp);

        matches
            .into_iter()
            .map(|(term, df, _)| (term.to_string(), df))
            .collect()
    }

    /// Removes `chunk_id` from the index incrementally, pruning empty posting lists
    /// and updating `avg_doc_len` without requiring a full rebuild.
    ///
    /// Returns `true` if the chunk existed and was removed, or `false` if not found.
    pub fn remove_chunk(&mut self, chunk_id: &str) -> bool {
        let mut removed = false;

        while let Some(doc_idx) = self.chunk_ids.iter().position(|id| id == chunk_id) {
            removed = true;
            let last_idx = self.chunk_ids.len() - 1;
            self.chunk_ids.swap_remove(doc_idx);
            if doc_idx < self.doc_lengths.len() {
                self.doc_lengths.swap_remove(doc_idx);
            }

            self.postings.retain(|_, list| {
                list.retain_mut(|(idx, _)| {
                    if *idx == doc_idx {
                        return false;
                    }
                    if *idx == last_idx {
                        *idx = doc_idx;
                    }
                    true
                });
                !list.is_empty()
            });
        }

        if removed {
            self.avg_doc_len = compute_avg_doc_len(&self.doc_lengths);
        }

        removed
    }

    /// Inserts or replaces `chunk` incrementally using the exact same BM25F field
    /// weights as [`Self::build`], updating postings and `avg_doc_len` in place.
    pub fn upsert_chunk(&mut self, chunk: &BrainChunk) {
        self.remove_chunk(&chunk.id);

        if !self.k1.is_finite() || self.k1 <= 0.0 {
            self.k1 = DEFAULT_K1;
            if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) || self.b == 0.0 {
                self.b = DEFAULT_B;
            }
        } else if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) {
            self.b = DEFAULT_B;
        }

        let doc_idx = self.chunk_ids.len();
        self.chunk_ids.push(chunk.id.clone());
        if self.doc_lengths.len() < doc_idx {
            self.doc_lengths.resize(doc_idx, 0.0);
        }

        let mut term_weights: HashMap<String, f32> = HashMap::with_capacity(64);
        collect_chunk_term_weights(chunk, &mut term_weights);

        let mut doc_len = 0.0_f64;
        for (term, weighted_tf) in term_weights {
            if weighted_tf.is_finite() && weighted_tf > 0.0 {
                doc_len += f64::from(weighted_tf);
                self.postings
                    .entry(term)
                    .or_default()
                    .push((doc_idx, weighted_tf));
            }
        }

        let doc_len_f32 = if doc_len.is_finite() && doc_len >= 0.0 {
            doc_len.min(f64::from(f32::MAX)) as f32
        } else {
            0.0
        };
        self.doc_lengths.push(doc_len_f32);
        self.avg_doc_len = compute_avg_doc_len(&self.doc_lengths);
    }

    /// Incrementally removes `removed_chunk_ids` (plus any IDs superseded by `added_chunks`)
    /// and appends `added_chunks` to the BM25F inverted index, compacting doc indices and
    /// recomputing `avg_doc_len` without re-tokenizing untouched chunks.
    /// Returns the total number of chunks removed + added.
    pub fn upsert_chunks(
        &mut self,
        removed_chunk_ids: &HashSet<String>,
        added_chunks: &[BrainChunk],
    ) -> usize {
        if removed_chunk_ids.is_empty() && added_chunks.is_empty() {
            return 0;
        }

        let mut remove_ids: HashSet<&str> =
            HashSet::with_capacity(removed_chunk_ids.len() + added_chunks.len());
        remove_ids.extend(removed_chunk_ids.iter().map(String::as_str));

        let mut last_added_index: HashMap<&str, usize> =
            HashMap::with_capacity(added_chunks.len());
        for (idx, chunk) in added_chunks.iter().enumerate() {
            let id = chunk.id.as_str();
            remove_ids.insert(id);
            last_added_index.insert(id, idx);
        }

        let mut removed_count = 0usize;
        if self
            .chunk_ids
            .iter()
            .any(|id| remove_ids.contains(id.as_str()))
        {
            let old_count = self.chunk_ids.len();
            let mut old_to_new: Vec<Option<usize>> = Vec::with_capacity(old_count);
            let mut new_chunk_ids: Vec<String> = Vec::with_capacity(old_count);
            let mut new_doc_lengths: Vec<f32> = Vec::with_capacity(old_count);

            for (old_idx, chunk_id) in self.chunk_ids.drain(..).enumerate() {
                let doc_len = self.doc_lengths.get(old_idx).copied().unwrap_or(0.0);
                if remove_ids.contains(chunk_id.as_str()) {
                    old_to_new.push(None);
                    removed_count += 1;
                } else {
                    let new_idx = new_chunk_ids.len();
                    old_to_new.push(Some(new_idx));
                    new_chunk_ids.push(chunk_id);
                    new_doc_lengths.push(doc_len);
                }
            }

            self.chunk_ids = new_chunk_ids;
            self.doc_lengths = new_doc_lengths;

            self.postings.retain(|_, list| {
                list.retain_mut(|(doc_idx, _)| {
                    if let Some(new_idx) = old_to_new.get(*doc_idx).copied().flatten() {
                        *doc_idx = new_idx;
                        true
                    } else {
                        false
                    }
                });
                !list.is_empty()
            });
        } else if added_chunks.is_empty() {
            return 0;
        }

        let mut added_count = 0usize;
        if !added_chunks.is_empty() {
            if !self.k1.is_finite() || self.k1 <= 0.0 {
                self.k1 = DEFAULT_K1;
                if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) || self.b == 0.0 {
                    self.b = DEFAULT_B;
                }
            } else if !self.b.is_finite() || !(0.0..=1.0).contains(&self.b) {
                self.b = DEFAULT_B;
            }

            if self.doc_lengths.len() != self.chunk_ids.len() {
                self.doc_lengths.resize(self.chunk_ids.len(), 0.0);
            }

            self.chunk_ids.reserve(last_added_index.len());
            self.doc_lengths.reserve(last_added_index.len());

            let mut term_weights: HashMap<String, f32> = HashMap::with_capacity(64);
            for (idx, chunk) in added_chunks.iter().enumerate() {
                if last_added_index.get(chunk.id.as_str()) != Some(&idx) {
                    continue;
                }

                let doc_idx = self.chunk_ids.len();
                self.chunk_ids.push(chunk.id.clone());

                collect_chunk_term_weights(chunk, &mut term_weights);

                let mut doc_len = 0.0_f64;
                for (term, weighted_tf) in term_weights.drain() {
                    if weighted_tf.is_finite() && weighted_tf > 0.0 {
                        doc_len += f64::from(weighted_tf);
                        self.postings
                            .entry(term)
                            .or_default()
                            .push((doc_idx, weighted_tf));
                    }
                }

                let doc_len_f32 = if doc_len.is_finite() && doc_len >= 0.0 {
                    doc_len.min(f64::from(f32::MAX)) as f32
                } else {
                    0.0
                };
                self.doc_lengths.push(doc_len_f32);
                added_count += 1;
            }
        }

        self.avg_doc_len = compute_avg_doc_len(&self.doc_lengths);
        removed_count + added_count
    }

    /// Number of distinct indexed terms.
    pub fn vocab_size(&self) -> usize {
        self.postings.len()
    }

    /// Number of indexed chunks.
    pub fn doc_count(&self) -> usize {
        self.chunk_ids.len()
    }

    /// Mean field-weighted document length across indexed chunks.
    pub fn avg_doc_len(&self) -> f64 {
        self.avg_doc_len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::BrainDocKind;
    use tempfile::tempdir;

    fn make_chunk(
        id: &str,
        title: &str,
        section: &str,
        tags: &[&str],
        text: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: format!("doc-{id}"),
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
            tags: tags.iter().map(|t| (*t).to_string()).collect(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    #[test]
    fn test_empty_index_and_empty_queries() {
        let default_idx = Bm25Index::default();
        assert_eq!(default_idx.doc_count(), 0);
        assert_eq!(default_idx.vocab_size(), 0);
        assert!(default_idx.avg_doc_len().abs() < 1e-12);
        assert!(default_idx.search("rust", 5).is_empty());

        let empty_built = Bm25Index::build(&[]);
        assert_eq!(empty_built.doc_count(), 0);
        assert_eq!(empty_built.vocab_size(), 0);
        assert!(empty_built.avg_doc_len().abs() < 1e-12);
        assert!((empty_built.k1 - DEFAULT_K1).abs() < 1e-12);
        assert!((empty_built.b - DEFAULT_B).abs() < 1e-12);
        assert!(empty_built.search("rust", 5).is_empty());

        let chunks = vec![make_chunk(
            "c1",
            "Rust Guide",
            "Intro",
            &["systems"],
            "memory safety without garbage collection",
        )];
        let idx = Bm25Index::build(&chunks);
        assert!(idx.search("", 5).is_empty());
        assert!(idx.search("   \t\n  ", 5).is_empty());
        assert!(idx.search("rust", 0).is_empty());
        assert!(idx.search("unmatchedtokenxyz", 5).is_empty());
    }

    #[test]
    fn test_field_weights_title_tags_section_boost() {
        let chunks = vec![
            make_chunk(
                "body-only",
                "General Engineering Handbook",
                "Overview",
                &["notes"],
                "detailed discussion about photonics hardware design principles",
            ),
            make_chunk(
                "section-hit",
                "General Engineering Handbook",
                "Photonics Overview",
                &["notes"],
                "detailed discussion about hardware design principles",
            ),
            make_chunk(
                "tag-hit",
                "General Engineering Handbook",
                "Overview",
                &["photonics"],
                "detailed discussion about hardware design principles",
            ),
            make_chunk(
                "title-hit",
                "Photonics Engineering Handbook",
                "Overview",
                &["notes"],
                "detailed discussion about hardware design principles",
            ),
        ];

        let idx = Bm25Index::build(&chunks);
        let hits = idx.search("photonics", 10);
        assert_eq!(hits.len(), 4);
        assert_eq!(hits[0].0, "title-hit");
        assert_eq!(hits[1].0, "tag-hit");
        assert_eq!(hits[2].0, "section-hit");
        assert_eq!(hits[3].0, "body-only");
        assert!(hits[0].1 > hits[1].1);
        assert!(hits[1].1 > hits[2].1);
        assert!(hits[2].1 > hits[3].1);
    }

    #[test]
    fn test_thai_english_and_code_queries() {
        let chunks = vec![
            make_chunk(
                "thai-rag",
                "ระบบปัญญาประดิษฐ์และโรงงานข้อมูล",
                "การค้นหาเอกสาร",
                &["ภาษาไทย", "rag"],
                "ระบบค้นหาข้อมูลภาษาไทยแบบไฮบริดสำหรับคลังความรู้องค์กร",
            ),
            make_chunk(
                "code-bm25",
                "Inverted Index Implementation",
                "Bm25Index::search",
                &["rust", "search"],
                "StorePaths and bm25_index_path persist atomic_write JSON snapshots for fast retrieval",
            ),
            make_chunk(
                "mixed-bilingual",
                "คู่มือ StorePaths และ Hybrid RAG",
                "Architecture",
                &["panyaforge", "bilingual"],
                "การใช้งาน bm25_index_path ร่วมกับฐานข้อมูลเอกสารภาษาไทยและอังกฤษ",
            ),
            make_chunk(
                "unrelated",
                "เมนูอาหารไทยยอดนิยม",
                "ต้มยำกุ้ง",
                &["cooking"],
                "วัตถุดิบประกอบด้วยกุ้งสด ตะไคร้ ใบมะกรูด และพริกขี้หนูสวน",
            ),
        ];

        let idx = Bm25Index::build(&chunks);
        assert_eq!(idx.doc_count(), 4);
        assert!(idx.vocab_size() > 0);
        assert!(idx.avg_doc_len() > 0.0);

        let thai_hits = idx.search("ปัญญาประดิษฐ์ โรงงานข้อมูล", 3);
        assert!(!thai_hits.is_empty());
        assert_eq!(thai_hits[0].0, "thai-rag");
        assert!(!thai_hits[0].2.is_empty());

        let code_hits = idx.search("atomic_write bm25_index_path", 3);
        assert!(!code_hits.is_empty());
        assert_eq!(code_hits[0].0, "code-bm25");
        assert!(!code_hits[0].2.is_empty());

        let mixed_hits = idx.search("คู่มือ StorePaths Hybrid", 3);
        assert!(!mixed_hits.is_empty());
        assert_eq!(mixed_hits[0].0, "mixed-bilingual");
        assert!(!mixed_hits[0].2.is_empty());
    }

    #[test]
    fn test_deterministic_tie_breaking_and_exact_bm25_score() {
        let chunks = vec![
            make_chunk("chunk-b", "", "", &[], "alpha beta"),
            make_chunk("chunk-a", "", "", &[], "alpha beta"),
            make_chunk("chunk-c", "", "", &[], "gamma delta"),
        ];

        let idx = Bm25Index::build(&chunks);
        let hits = idx.search("alpha", 5);
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0, "chunk-a");
        assert_eq!(hits[1].0, "chunk-b");
        assert!((hits[0].1 - hits[1].1).abs() < 1e-12);

        // N = 3, df = 2, tf = 1.0, doc_len = avg_doc_len = 2.0 => norm = 1.0.
        let expected_idf = (1.0_f64 + (3.0 - 2.0 + 0.5) / (2.0 + 0.5)).ln();
        let expected_score = expected_idf * (1.0 * (DEFAULT_K1 + 1.0)) / (1.0 + DEFAULT_K1);
        assert!(
            (hits[0].1 - expected_score).abs() < 1e-9,
            "got {}, expected {}",
            hits[0].1,
            expected_score
        );
    }

    #[test]
    fn test_save_and_load_roundtrip() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        assert!(Bm25Index::load(&paths).unwrap().is_none());

        let chunks = vec![
            make_chunk(
                "c-1",
                "Local AI Foundry",
                "Indexing",
                &["rust", "bm25"],
                "Pure Rust inverted index with UTF-8 Thai support ปัญญาฟอร์จ",
            ),
            make_chunk(
                "c-2",
                "Graph Engine",
                "Communities",
                &["graphrag"],
                "Entity extraction and community summarization for second brain",
            ),
        ];

        let original = Bm25Index::build(&chunks);
        original.save(&paths).unwrap();
        assert!(bm25_index_path(&paths).is_file());

        let loaded = Bm25Index::load(&paths)
            .unwrap()
            .expect("saved BM25 index should load");

        assert_eq!(loaded.doc_count(), original.doc_count());
        assert_eq!(loaded.vocab_size(), original.vocab_size());
        assert!((loaded.avg_doc_len() - original.avg_doc_len()).abs() < 1e-12);
        assert!((loaded.k1 - original.k1).abs() < 1e-12);
        assert!((loaded.b - original.b).abs() < 1e-12);

        let before = original.search("inverted index ปัญญาฟอร์จ", 5);
        let after = loaded.search("inverted index ปัญญาฟอร์จ", 5);
        assert_eq!(before.len(), after.len());
        for (a, b) in before.iter().zip(after.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-9);
            assert_eq!(a.2, b.2);
        }
    }

    #[test]
    fn test_scale_5000_chunks() {
        let chunks: Vec<BrainChunk> = (0..5_000)
            .map(|i| {
                let text = if i == 4_321 {
                    "needleterm unique retrieval benchmark document"
                } else {
                    "common background corpus paragraph for scale testing"
                };
                make_chunk(
                    &format!("chunk-{i:05}"),
                    &format!("Doc {i}"),
                    "Body",
                    &["scale"],
                    text,
                )
            })
            .collect();

        let idx = Bm25Index::build(&chunks);
        assert_eq!(idx.doc_count(), 5_000);

        let hits = idx.search("needleterm benchmark", 5);
        assert!(!hits.is_empty());
        assert_eq!(hits[0].0, "chunk-04321");

        let broad_hits = idx.search("common corpus testing", 10);
        assert_eq!(broad_hits.len(), 10);
    }

    #[test]
    fn test_search_with_coverage_prefers_multi_term_matches() {
        let chunks = vec![
            make_chunk("doc-both", "", "", &[], "alpha beta gamma delta"),
            make_chunk("doc-single", "", "", &[], "alpha alpha alpha gamma"),
            make_chunk("doc-f1", "", "", &[], "beta gamma delta epsilon"),
            make_chunk("doc-f2", "", "", &[], "beta gamma delta zeta"),
            make_chunk("doc-f3", "", "", &[], "gamma delta epsilon omega"),
        ];

        let idx = Bm25Index::build(&chunks);

        // N = 5, doc_len = avg_doc_len = 4.0 => norm = 1.0 for every chunk.
        let idf_alpha = (1.0_f64 + (5.0 - 2.0 + 0.5) / (2.0 + 0.5)).ln();
        let idf_beta = (1.0_f64 + (5.0 - 3.0 + 0.5) / (3.0 + 0.5)).ln();
        let raw_both = idf_alpha + idf_beta;
        let raw_single = idf_alpha * (3.0 * (DEFAULT_K1 + 1.0)) / (3.0 + DEFAULT_K1);
        assert!(raw_single > raw_both);

        let expected_both = raw_both * (1.0 + COVERAGE_BOOST_WEIGHT);
        let expected_single = raw_single * (1.0 + COVERAGE_BOOST_WEIGHT * 0.5);
        assert!(expected_both > expected_single);

        let hits = idx.search_with_coverage("alpha beta", 5);
        assert_eq!(hits.len(), 4);
        assert_eq!(hits[0].0, "doc-both");
        assert_eq!(hits[0].2.len(), 2);
        assert!((hits[0].1 - expected_both).abs() < 1e-9);
        assert_eq!(hits[1].0, "doc-single");
        assert_eq!(hits[1].2, vec!["alpha".to_string()]);
        assert!((hits[1].1 - expected_single).abs() < 1e-9);
        assert!(hits[0].1 > hits[1].1);

        // Single-term queries (and repeated single terms) keep exact unboosted BM25 math.
        let single_hits = idx.search_with_coverage("alpha", 5);
        assert_eq!(single_hits.len(), 2);
        assert_eq!(single_hits[0].0, "doc-single");
        assert!((single_hits[0].1 - raw_single).abs() < 1e-9);
        assert_eq!(single_hits[1].0, "doc-both");
        assert!((single_hits[1].1 - idf_alpha).abs() < 1e-9);

        let repeated_hits = idx.search_with_coverage("alpha alpha", 5);
        assert_eq!(repeated_hits.len(), single_hits.len());
        for (a, b) in repeated_hits.iter().zip(single_hits.iter()) {
            assert_eq!(a.0, b.0);
            assert!((a.1 - b.1).abs() < 1e-12);
        }
    }

    #[test]
    fn test_top_terms_ordering_tie_breaking_and_limits() {
        assert!(Bm25Index::default().top_terms(10).is_empty());

        let chunks = vec![
            make_chunk("c1", "", "", &[], "rust rust alpha delta"),
            make_chunk("c2", "", "", &[], "rust beta alpha"),
            make_chunk("c3", "", "", &[], "rust gamma"),
        ];

        let idx = Bm25Index::build(&chunks);
        assert!(idx.top_terms(0).is_empty());

        assert_eq!(
            idx.top_terms(3),
            vec![
                ("rust".to_string(), 3),
                ("alpha".to_string(), 2),
                ("beta".to_string(), 1),
            ]
        );

        assert_eq!(
            idx.top_terms(100),
            vec![
                ("rust".to_string(), 3),
                ("alpha".to_string(), 2),
                ("beta".to_string(), 1),
                ("delta".to_string(), 1),
                ("gamma".to_string(), 1),
            ]
        );
    }

    #[test]
    fn test_remove_chunk_updates_postings_avg_doc_len_and_matches_rebuild() {
        let c1 = make_chunk("c1", "", "", &[], "alpha beta");
        let c2 = make_chunk("c2", "", "", &[], "alpha gamma delta epsilon kappa");
        let c3 = make_chunk("c3", "", "", &[], "beta delta zeta omega theta iota");

        let mut idx = Bm25Index::build(&[c1.clone(), c2, c3.clone()]);
        assert_eq!(idx.doc_count(), 3);
        assert!((idx.avg_doc_len() - (13.0 / 3.0)).abs() < 1e-12);

        // Removing a non-existent chunk leaves the index unchanged.
        assert!(!idx.remove_chunk("missing"));
        assert_eq!(idx.doc_count(), 3);
        assert!((idx.avg_doc_len() - (13.0 / 3.0)).abs() < 1e-12);

        // Removing a middle chunk swaps the last chunk into its slot and prunes exclusive terms.
        assert!(idx.remove_chunk("c2"));
        assert!(!idx.remove_chunk("c2"));
        assert_eq!(idx.doc_count(), 2);
        assert!((idx.avg_doc_len() - 4.0).abs() < 1e-12);
        assert!(idx.search("gamma", 5).is_empty());
        assert!(idx.search("epsilon", 5).is_empty());
        assert!(!idx.postings.contains_key("gamma"));
        assert!(!idx.postings.contains_key("epsilon"));

        // Incremental removal must match a fresh rebuild over the surviving chunks.
        let rebuilt = Bm25Index::build(&[c1, c3]);
        assert_eq!(idx.doc_count(), rebuilt.doc_count());
        assert_eq!(idx.vocab_size(), rebuilt.vocab_size());
        assert!((idx.avg_doc_len() - rebuilt.avg_doc_len()).abs() < 1e-12);
        assert_eq!(idx.top_terms(20), rebuilt.top_terms(20));

        for query in ["alpha", "beta", "delta", "beta zeta"] {
            let incremental = idx.search(query, 5);
            let fresh = rebuilt.search(query, 5);
            assert_eq!(incremental.len(), fresh.len());
            for (a, b) in incremental.iter().zip(fresh.iter()) {
                assert_eq!(a.0, b.0);
                assert!((a.1 - b.1).abs() < 1e-9);
                assert_eq!(a.2, b.2);
            }
        }

        // Remove remaining chunks down to an empty index.
        assert!(idx.remove_chunk("c1"));
        assert_eq!(idx.doc_count(), 1);
        assert!((idx.avg_doc_len() - 6.0).abs() < 1e-12);
        assert!(idx.search("alpha", 5).is_empty());
        let c3_hits = idx.search("zeta", 5);
        assert_eq!(c3_hits.len(), 1);
        assert_eq!(c3_hits[0].0, "c3");

        assert!(idx.remove_chunk("c3"));
        assert_eq!(idx.doc_count(), 0);
        assert_eq!(idx.vocab_size(), 0);
        assert!(idx.avg_doc_len().abs() < 1e-12);
        assert!(idx.search("zeta", 5).is_empty());
        assert!(idx.top_terms(10).is_empty());
        assert!(!idx.remove_chunk("c3"));
    }

    #[test]
    fn test_upsert_chunk_insert_and_replace_matches_rebuild() {
        let c1 = make_chunk(
            "c1",
            "Rust Hybrid Search",
            "BM25F Scoring",
            &["rust", "search"],
            "inverted index with field weights for fast retrieval",
        );
        let c2 = make_chunk(
            "c2",
            "Legacy Storage Notes",
            "Deprecated",
            &["legacy"],
            "obsolete flatfile scanner without incremental updates",
        );
        let c3 = make_chunk(
            "c3",
            "คู่มือปัญญาประดิษฐ์",
            "การค้นหาภาษาไทย",
            &["ภาษาไทย", "rag"],
            "ระบบค้นหาเอกสารภาษาไทยและอังกฤษสำหรับคลังความรู้องค์กร",
        );

        let mut idx = Bm25Index::default();
        idx.upsert_chunk(&c1);
        idx.upsert_chunk(&c2);
        idx.upsert_chunk(&c3);

        let rebuilt_initial = Bm25Index::build(&[c1.clone(), c2, c3.clone()]);
        assert_eq!(idx.doc_count(), rebuilt_initial.doc_count());
        assert_eq!(idx.vocab_size(), rebuilt_initial.vocab_size());
        assert!((idx.avg_doc_len() - rebuilt_initial.avg_doc_len()).abs() < 1e-12);
        assert_eq!(idx.top_terms(50), rebuilt_initial.top_terms(50));

        for query in ["rust search", "obsolete flatfile", "ปัญญาประดิษฐ์ ภาษาไทย"] {
            let incremental = idx.search(query, 10);
            let fresh = rebuilt_initial.search(query, 10);
            assert_eq!(incremental.len(), fresh.len());
            for (a, b) in incremental.iter().zip(fresh.iter()) {
                assert_eq!(a.0, b.0);
                assert!((a.1 - b.1).abs() < 1e-9);
                assert_eq!(a.2, b.2);
            }
        }

        // Replace `c2` in place and verify obsolete terms are pruned and scores match rebuild.
        let c2_updated = make_chunk(
            "c2",
            "Incremental BM25F Upsert",
            "Live Indexing",
            &["rust", "bm25"],
            "upsert_chunk updates inverted postings and avg_doc_len without full rebuild",
        );
        idx.upsert_chunk(&c2_updated);

        assert!(idx.search("obsolete", 5).is_empty());
        assert!(idx.search("flatfile", 5).is_empty());
        assert!(!idx.postings.contains_key("obsolete"));
        assert!(!idx.postings.contains_key("flatfile"));

        let rebuilt_after_replace = Bm25Index::build(&[c1.clone(), c2_updated.clone(), c3.clone()]);
        assert_eq!(idx.doc_count(), rebuilt_after_replace.doc_count());
        assert_eq!(idx.vocab_size(), rebuilt_after_replace.vocab_size());
        assert!((idx.avg_doc_len() - rebuilt_after_replace.avg_doc_len()).abs() < 1e-12);
        assert_eq!(idx.top_terms(50), rebuilt_after_replace.top_terms(50));

        for query in [
            "rust bm25",
            "upsert_chunk inverted postings",
            "retrieval",
            "ปัญญาประดิษฐ์ คลังความรู้",
        ] {
            let incremental = idx.search(query, 10);
            let fresh = rebuilt_after_replace.search(query, 10);
            assert_eq!(incremental.len(), fresh.len());
            for (a, b) in incremental.iter().zip(fresh.iter()) {
                assert_eq!(a.0, b.0);
                assert!((a.1 - b.1).abs() < 1e-9);
                assert_eq!(a.2, b.2);
            }
        }

        // Insert a fourth chunk after replacement and re-verify parity.
        let c4 = make_chunk(
            "c4",
            "Snippet Windowing",
            "Excerpts",
            &["thai", "utf8"],
            "focused snippet extraction over long bilingual documents ปัญญาฟอร์จ",
        );
        idx.upsert_chunk(&c4);

        let rebuilt_final = Bm25Index::build(&[c1, c2_updated, c3, c4]);
        assert_eq!(idx.doc_count(), rebuilt_final.doc_count());
        assert_eq!(idx.vocab_size(), rebuilt_final.vocab_size());
        assert!((idx.avg_doc_len() - rebuilt_final.avg_doc_len()).abs() < 1e-12);
        assert_eq!(idx.top_terms(50), rebuilt_final.top_terms(50));
    }

    #[test]
    fn test_extract_best_snippet_long_english_and_edge_cases() {
        assert_eq!(extract_best_snippet("   \n\t  ", &["rust".into()], 80), "");
        assert_eq!(
            extract_best_snippet("  Short Rust BM25F note.  ", &["bm25f".into()], 20),
            "Short Rust BM25F note."
        );

        let doc = concat!(
            "Opening context about general software engineering and occasional rust notes. ",
            "Several filler paragraphs follow with background telemetry, deployment schedules, ",
            "and routine operational checklists that do not discuss lexical scoring at all. ",
            "Later the architecture describes how BM25F Inverted Index scoring combines Rust ",
            "field weights with coverage boosting for crisp retrieval precision. ",
            "Closing remarks summarize quarterly maintenance windows and archival retention."
        );

        let terms = vec!["bm25f".to_string(), "inverted".to_string(), "rust".to_string()];
        let snippet = extract_best_snippet(doc, &terms, 110);
        assert!(snippet.starts_with("..."), "expected leading ellipsis: {snippet}");
        assert!(snippet.ends_with("..."), "expected trailing ellipsis: {snippet}");
        assert!(snippet.chars().count() <= 110);
        let lower = snippet.to_lowercase();
        assert!(lower.contains("bm25f"), "snippet missed bm25f: {snippet}");
        assert!(lower.contains("inverted"), "snippet missed inverted: {snippet}");
        assert!(lower.contains("rust"), "snippet missed rust: {snippet}");

        // Match anchored at the very start should omit leading ellipsis.
        let start_snippet = extract_best_snippet(doc, &["opening".to_string()], 60);
        assert!(!start_snippet.starts_with("..."));
        assert!(start_snippet.ends_with("..."));
        assert!(start_snippet.chars().count() <= 60);
        assert!(start_snippet.contains("Opening"));

        // Match anchored at the very end should omit trailing ellipsis.
        let end_snippet = extract_best_snippet(doc, &["retention".to_string()], 60);
        assert!(end_snippet.starts_with("..."));
        assert!(!end_snippet.ends_with("..."));
        assert!(end_snippet.chars().count() <= 60);
        assert!(end_snippet.contains("retention."));

        // Unmatched terms fall back to the start of the document and clamp max_chars >= 40.
        let fallback = extract_best_snippet(doc, &["nonexistent".to_string()], 12);
        assert!(!fallback.starts_with("..."));
        assert!(fallback.ends_with("..."));
        assert!(fallback.chars().count() <= 40);
    }

    #[test]
    fn test_extract_best_snippet_thai_multibyte_and_combining_marks() {
        let prefix = "บทนำทั่วไปเกี่ยวกับเอกสารองค์กรและขั้นตอนการเก็บรวบรวมข้อมูลพื้นฐานที่ไม่มีคำค้นหาเป้าหมายอยู่ในส่วนนี้เลยแม้แต่น้อย";
        let target = "ระบบปัญญาประดิษฐ์และโรงงานข้อมูลภาษาไทยรองรับการค้นหาแบบไฮบริดอย่างแม่นยำ";
        let suffix = "รายละเอียดเพิ่มเติมเกี่ยวกับการดูแลรักษาเซิร์ฟเวอร์และการสำรองข้อมูลประจำสัปดาห์สำหรับผู้ดูแลระบบทั่วไป";
        let doc = format!("{prefix}{target}{suffix}");

        let terms = vec!["ปัญญาประดิษฐ์".to_string(), "โรงงานข้อมูล".to_string()];
        let snippet = extract_best_snippet(&doc, &terms, 80);
        assert!(snippet.starts_with("..."), "expected leading ellipsis: {snippet}");
        assert!(snippet.ends_with("..."), "expected trailing ellipsis: {snippet}");
        assert!(snippet.chars().count() <= 80);
        assert!(snippet.contains("ปัญญาประดิษฐ์"), "snippet missed Thai term 1: {snippet}");
        assert!(snippet.contains("โรงงานข้อมูล"), "snippet missed Thai term 2: {snippet}");

        // Sweep window sizes across dense Thai combining marks to ensure no orphaned
        // leading marks and no stripped trailing marks at cut boundaries.
        for max_chars in 40..=72 {
            let excerpt_full = extract_best_snippet(&doc, &terms, max_chars);
            assert!(
                excerpt_full.chars().count() <= max_chars,
                "exceeded max_chars={max_chars}: {}",
                excerpt_full.chars().count()
            );
            let inner = excerpt_full
                .strip_prefix("...")
                .unwrap_or(&excerpt_full);
            let inner = inner.strip_suffix("...").unwrap_or(inner);
            let first_ch = inner.chars().next().expect("snippet should be non-empty");
            assert!(
                !is_combining_mark(first_ch),
                "orphaned leading Thai combining mark U+{:04X} for max_chars={max_chars}",
                first_ch as u32
            );
            if excerpt_full.ends_with("...") {
                let start_pos = doc.find(inner).expect("excerpt should be a substring of doc");
                let after = &doc[start_pos + inner.len()..];
                if let Some(next_ch) = after.chars().next() {
                    assert!(
                        !is_combining_mark(next_ch),
                        "split trailing Thai combining mark U+{:04X} for max_chars={max_chars}",
                        next_ch as u32
                    );
                }
            }
        }
    }

    #[test]
    fn test_suggest_terms_english_prefix_normalization_and_ordering() {
        let chunks = vec![
            make_chunk("c1", "", "", &[], "rust rustup rustc rusty rusta runtime alpha"),
            make_chunk("c2", "", "", &[], "rust rustc alpha"),
            make_chunk("c3", "", "", &[], "rustup beta café"),
        ];

        let idx = Bm25Index::build(&chunks);

        // Trim + lowercase prefix; ordered by df desc, then char len asc, then lex asc.
        assert_eq!(
            idx.suggest_terms("  Ru ", 10),
            vec![
                ("rust".to_string(), 2),
                ("rustc".to_string(), 2),
                ("rustup".to_string(), 2),
                ("rusta".to_string(), 1),
                ("rusty".to_string(), 1),
                ("runtime".to_string(), 1),
            ]
        );

        assert_eq!(
            idx.suggest_terms("RUST", 2),
            vec![("rust".to_string(), 2), ("rustc".to_string(), 2)]
        );

        // NFD decomposed uppercase prefix normalizes via NFC + lowercase + trim.
        assert_eq!(
            idx.suggest_terms("  CAFE\u{0301}  ", 5),
            vec![("café".to_string(), 1)]
        );
    }

    #[test]
    fn test_suggest_terms_thai_utf8_prefix() {
        let chunks = vec![
            make_chunk("t1", "", "", &[], "ปัญญาประดิษฐ์ ฐานข้อมูล"),
            make_chunk("t2", "", "", &[], "ปัญญาประดิษฐ์ ระบบค้นหา"),
            make_chunk("t3", "", "", &[], "ปัญญาชน ข้อมูล"),
            make_chunk("t4", "", "", &[], "ปัญญา โมเดล"),
        ];

        let idx = Bm25Index::build(&chunks);

        assert_eq!(
            idx.suggest_terms("  ปัญญา  ", 10),
            vec![
                ("ปัญญาประดิษฐ์".to_string(), 2),
                ("ปัญญา".to_string(), 1),
                ("ปัญญาชน".to_string(), 1),
            ]
        );

        assert_eq!(
            idx.suggest_terms("ปัญญา", 2),
            vec![("ปัญญาประดิษฐ์".to_string(), 2), ("ปัญญา".to_string(), 1)]
        );
    }

    #[test]
    fn test_suggest_terms_empty_prefix_limit_clamping_and_no_match() {
        assert!(Bm25Index::default().suggest_terms("rust", 10).is_empty());
        assert!(Bm25Index::default().suggest_terms("", 10).is_empty());
        assert!(Bm25Index::default().suggest_terms("rust", 0).is_empty());

        let chunks = vec![
            make_chunk("c1", "", "", &[], "rust rustc alpha"),
            make_chunk("c2", "", "", &[], "rust beta alpha"),
            make_chunk("c3", "", "", &[], "rust gamma"),
        ];
        let idx = Bm25Index::build(&chunks);

        // Empty and whitespace-only prefixes delegate to top_terms.
        assert_eq!(idx.suggest_terms("", 3), idx.top_terms(3));
        assert_eq!(idx.suggest_terms("   \t\n ", 3), idx.top_terms(3));

        // limit == 0 clamps to 1.
        assert_eq!(idx.suggest_terms("ru", 0), vec![("rust".to_string(), 3)]);
        assert_eq!(idx.suggest_terms("", 0), idx.top_terms(1));

        // No-match prefixes return empty results.
        assert!(idx.suggest_terms("zzz", 10).is_empty());
        assert!(idx.suggest_terms("ไม่พบคำนี้", 10).is_empty());

        // limit > 100 clamps to 100.
        let many_terms = (0..120)
            .map(|i| format!("tok{i:03}"))
            .collect::<Vec<_>>()
            .join(" ");
        let many_idx = Bm25Index::build(&[make_chunk("m1", "", "", &[], &many_terms)]);
        assert_eq!(many_idx.suggest_terms("tok", 500).len(), 100);
        assert_eq!(many_idx.suggest_terms("", 500).len(), 100);
    }

    #[test]
    fn test_adversarial_50kib_query_speed_deduplication_and_term_cap() {
        let many_terms_text = (0..320)
            .map(|i| format!("kterm{i:03}"))
            .collect::<Vec<_>>()
            .join(" ");
        let mut chunks = vec![
            make_chunk("target-many", "", "", &[], &many_terms_text),
            make_chunk("target-alpha", "", "", &[], "alpha beta gamma"),
        ];
        for i in 0..200 {
            chunks.push(make_chunk(
                &format!("bg-{i:03}"),
                "",
                "",
                &[],
                "background corpus document filler text",
            ));
        }

        let idx = Bm25Index::build(&chunks);

        // 1. >50 KiB query of repeated tokens deduplicates to a single query term.
        let repeated_query = "alpha ".repeat(9_000);
        assert!(repeated_query.len() > 50 * 1024);

        let started_repeat = std::time::Instant::now();
        let repeated_hits = idx.search(&repeated_query, 5);
        assert!(
            started_repeat.elapsed() < std::time::Duration::from_secs(5),
            "50 KiB repeated query took too long: {:?}",
            started_repeat.elapsed()
        );

        let single_hits = idx.search("alpha", 5);
        assert_eq!(repeated_hits.len(), single_hits.len());
        assert_eq!(repeated_hits.len(), 1);
        assert_eq!(repeated_hits[0].0, "target-alpha");
        assert!((repeated_hits[0].1 - single_hits[0].1).abs() < 1e-12);
        assert_eq!(repeated_hits[0].2, vec!["alpha".to_string()]);

        // 2. >50 KiB adversarial query with thousands of unique terms is capped at MAX_QUERY_TERMS.
        let mut unique_tokens: Vec<String> = (0..320).map(|i| format!("kterm{i:03}")).collect();
        unique_tokens.extend((0..5_500).map(|i| format!("advtok{i:04}")));
        let unique_query = unique_tokens.join(" ");
        assert!(unique_query.len() > 50 * 1024);

        let started_unique = std::time::Instant::now();
        let unique_hits = idx.search(&unique_query, 5);
        assert!(
            started_unique.elapsed() < std::time::Duration::from_secs(5),
            "50 KiB unique-term query took too long: {:?}",
            started_unique.elapsed()
        );

        assert_eq!(unique_hits.len(), 1);
        assert_eq!(unique_hits[0].0, "target-many");
        assert!(unique_hits[0].1.is_finite() && unique_hits[0].1 > 0.0);
        assert_eq!(unique_hits[0].2.len(), MAX_QUERY_TERMS);
    }

    #[test]
    fn test_corrupted_avg_doc_len_and_non_finite_score_safety() {
        let chunks = vec![
            make_chunk("c1", "", "", &[], "alpha beta"),
            make_chunk("c2", "", "", &[], "alpha gamma"),
            make_chunk("c3", "", "", &[], "delta epsilon"),
        ];
        let base = Bm25Index::build(&chunks);
        let expected_base_hits = base.search("alpha beta", 5);

        // Corrupted avg_doc_len values (0.0, negative, NaN, +/-Inf) must still produce finite sorted scores.
        for bad_avg_dl in [0.0, -5.0, f64::NAN, f64::INFINITY, f64::NEG_INFINITY] {
            let mut corrupted = base.clone();
            corrupted.avg_doc_len = bad_avg_dl;
            let hits = corrupted.search("alpha beta", 5);
            assert_eq!(hits.len(), 2, "failed for avg_doc_len={bad_avg_dl:?}");
            assert_eq!(hits[0].0, "c1");
            for (_, score, _) in &hits {
                assert!(score.is_finite() && *score > 0.0);
            }
            assert_ne!(
                hits[0].1.total_cmp(&hits[1].1),
                std::cmp::Ordering::Less
            );
        }

        // Corrupted k1 and b parameters safely fall back to defaults.
        for (bad_k1, bad_b) in [
            (f64::NAN, f64::NAN),
            (f64::INFINITY, f64::NEG_INFINITY),
            (-2.0, 2.5),
            (f64::NEG_INFINITY, -0.5),
        ] {
            let mut corrupted = base.clone();
            corrupted.k1 = bad_k1;
            corrupted.b = bad_b;
            let hits = corrupted.search("alpha beta", 5);
            assert_eq!(hits.len(), expected_base_hits.len());
            for (got, expected) in hits.iter().zip(expected_base_hits.iter()) {
                assert_eq!(got.0, expected.0);
                assert!(got.1.is_finite() && got.1 > 0.0);
                assert!((got.1 - expected.1).abs() < 1e-12);
            }
        }

        // Non-finite or negative doc_lengths fall back to avg_dl instead of poisoning scores.
        let mut bad_doc_lens = base.clone();
        bad_doc_lens.doc_lengths = vec![f32::NAN, f32::INFINITY, -10.0];
        let lens_hits = bad_doc_lens.search("alpha beta", 5);
        assert_eq!(lens_hits.len(), 2);
        for (_, score, _) in &lens_hits {
            assert!(score.is_finite() && *score > 0.0);
        }

        // Non-finite or non-positive posting weights are skipped without leaking NaN/Inf.
        let mut bad_postings = base;
        bad_postings.postings.insert(
            "poison".to_string(),
            vec![(0, f32::NAN), (1, f32::INFINITY), (2, -1.0)],
        );
        assert!(bad_postings.search("poison", 5).is_empty());

        bad_postings.postings.insert(
            "mixed".to_string(),
            vec![(0, f32::NAN), (1, 2.0), (2, f32::INFINITY)],
        );
        let mixed_hits = bad_postings.search("mixed", 5);
        assert_eq!(mixed_hits.len(), 1);
        assert_eq!(mixed_hits[0].0, "c2");
        assert!(mixed_hits[0].1.is_finite() && mixed_hits[0].1 > 0.0);
    }

    #[test]
    fn test_limit_zero_in_search_and_suggest_terms() {
        let chunks = vec![
            make_chunk("c1", "", "", &[], "rust rustc alpha"),
            make_chunk("c2", "", "", &[], "rust beta"),
            make_chunk("c3", "", "", &[], "gamma"),
        ];
        let idx = Bm25Index::build(&chunks);

        // search / search_with_coverage / top_terms return empty on limit == 0.
        assert!(idx.search("rust", 0).is_empty());
        assert!(idx.search_with_coverage("rust alpha", 0).is_empty());
        assert!(idx.top_terms(0).is_empty());

        // suggest_terms clamps limit == 0 to 1 on non-empty indexes and returns empty on empty indexes.
        assert_eq!(idx.suggest_terms("ru", 0), vec![("rust".to_string(), 2)]);
        assert_eq!(idx.suggest_terms("", 0), idx.top_terms(1));
        assert!(Bm25Index::default().suggest_terms("ru", 0).is_empty());
        assert!(Bm25Index::default().suggest_terms("", 0).is_empty());
    }

    #[test]
    fn test_suggest_terms_thai_prefix_and_huge_prefix_hardening() {
        let chunks = vec![
            make_chunk("t1", "", "", &[], "ปัญญาประดิษฐ์ ฐานข้อมูล"),
            make_chunk("t2", "", "", &[], "ปัญญาประดิษฐ์ ระบบค้นหา"),
            make_chunk("t3", "", "", &[], "ปัญญาชน ข้อมูล"),
            make_chunk("t4", "", "", &[], "ปัญญา โมเดล"),
        ];
        let idx = Bm25Index::build(&chunks);

        // Single consonant, base + Thai combining vowel, and multi-char Thai UTF-8 prefixes.
        for thai_prefix in ["ป", "ปั", "ปัญ"] {
            let suggestions = idx.suggest_terms(thai_prefix, 10);
            assert!(
                !suggestions.is_empty(),
                "expected matches for Thai prefix '{thai_prefix}'"
            );
            assert!(suggestions
                .iter()
                .all(|(term, _)| term.starts_with(thai_prefix)));
            assert!(suggestions
                .iter()
                .any(|(term, _)| term == "ปัญญาประดิษฐ์"));
        }

        // Valid Thai prefix padded with huge whitespace trims cleanly without over-allocation.
        let padded_thai = format!("{}ปัญญา{}", " ".repeat(30_000), " ".repeat(30_000));
        assert_eq!(
            idx.suggest_terms(&padded_thai, 10),
            vec![
                ("ปัญญาประดิษฐ์".to_string(), 2),
                ("ปัญญา".to_string(), 1),
                ("ปัญญาชน".to_string(), 1),
            ]
        );

        // Huge whitespace-only prefix delegates safely to top_terms.
        let huge_spaces = " ".repeat(60_000);
        assert_eq!(idx.suggest_terms(&huge_spaces, 3), idx.top_terms(3));

        // Huge ASCII and huge multi-byte Thai prefixes return empty safely without UTF-8 panic.
        let huge_ascii = "a".repeat(60_000);
        assert!(idx.suggest_terms(&huge_ascii, 10).is_empty());
        let huge_thai = "ปัญญา".repeat(12_000);
        assert!(idx.suggest_terms(&huge_thai, 10).is_empty());
    }

    #[test]
    fn test_corrupted_and_truncated_persistence_file_handling() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let path = bm25_index_path(&paths);

        // Missing file returns Ok(None).
        assert!(Bm25Index::load(&paths).unwrap().is_none());

        // Save a valid index first, then test truncated half-written bytes.
        let valid = Bm25Index::build(&[make_chunk("c1", "Title", "Sec", &["tag"], "rust bm25")]);
        valid.save(&paths).unwrap();
        let valid_bytes = fs::read(&path).unwrap();
        assert!(valid_bytes.len() > 20);

        fs::write(&path, &valid_bytes[..valid_bytes.len() / 2]).unwrap();
        assert!(
            Bm25Index::load(&paths).is_err(),
            "truncated JSON must return an error"
        );

        // Empty, malformed, and wrong-type JSON files return clean errors.
        for bad_payload in ["", "   ", "{corrupt json", "[]", "null", "\"not an index\""] {
            fs::write(&path, bad_payload).unwrap();
            assert!(
                Bm25Index::load(&paths).is_err(),
                "expected error for malformed payload: {bad_payload:?}"
            );
        }

        // Structurally or numerically invalid BM25 invariants return clean errors.
        let invalid_invariants = [
            r#"{"postings":{},"chunk_ids":["c1"],"doc_lengths":[1.0],"avg_doc_len":-1.0,"k1":1.5,"b":0.75}"#,
            r#"{"postings":{},"chunk_ids":[],"doc_lengths":[],"avg_doc_len":2.5,"k1":1.5,"b":0.75}"#,
            r#"{"postings":{},"chunk_ids":["c1","c2"],"doc_lengths":[1.0],"avg_doc_len":1.0,"k1":1.5,"b":0.75}"#,
            r#"{"postings":{"rust":[[3,1.0]]},"chunk_ids":["c1"],"doc_lengths":[1.0],"avg_doc_len":1.0,"k1":1.5,"b":0.75}"#,
            r#"{"postings":{},"chunk_ids":["c1"],"doc_lengths":[-2.0],"avg_doc_len":0.0,"k1":1.5,"b":0.75}"#,
            r#"{"postings":{"rust":[[0,-1.5]]},"chunk_ids":["c1"],"doc_lengths":[1.0],"avg_doc_len":1.0,"k1":1.5,"b":0.75}"#,
            r#"{"postings":{},"chunk_ids":["c1"],"doc_lengths":[1.0],"avg_doc_len":1.0,"k1":-0.5,"b":0.75}"#,
            r#"{"postings":{},"chunk_ids":["c1"],"doc_lengths":[1.0],"avg_doc_len":1.0,"k1":1.5,"b":1.5}"#,
        ];
        for payload in invalid_invariants {
            fs::write(&path, payload).unwrap();
            assert!(
                Bm25Index::load(&paths).is_err(),
                "expected invariant validation error for payload: {payload}"
            );
        }

        // Valid empty index still loads cleanly.
        fs::write(
            &path,
            r#"{"postings":{},"chunk_ids":[],"doc_lengths":[],"avg_doc_len":0.0,"k1":1.5,"b":0.75}"#,
        )
        .unwrap();
        let empty = Bm25Index::load(&paths)
            .unwrap()
            .expect("valid empty index should load");
        assert_eq!(empty.doc_count(), 0);
        assert!(empty.avg_doc_len().abs() < 1e-12);
    }

    #[test]
    fn test_bm25_upsert_chunks_matches_full_rebuild_scores() {
        let c1 = make_chunk(
            "c1",
            "Rust Storage Engine",
            "Snapshot Format",
            &["rust", "storage"],
            "atomic write durability for local inverted snapshots",
        );
        let c2 = make_chunk(
            "c2",
            "Legacy Flatfile Scanner",
            "Deprecated Path",
            &["legacy"],
            "obsolete fullscan linear reader scheduled for removal",
        );
        let c3 = make_chunk(
            "c3",
            "Hybrid Ranking Draft",
            "Scoring",
            &["ranking", "bm25"],
            "initial scoring notes before incremental batch upsert support",
        );
        let c4 = make_chunk(
            "c4",
            "Query Coverage Guide",
            "BM25F Weights",
            &["bm25", "search"],
            "field weighted retrieval over title section tags and body text",
        );

        let mut idx = Bm25Index::build(&[c1, c2, c3, c4.clone()]);

        let c1_updated = make_chunk(
            "c1",
            "Rust Storage Engine v2",
            "Compaction",
            &["rust", "compaction"],
            "incremental posting compaction avoids retokenizing untouched chunks",
        );
        let c3_updated = make_chunk(
            "c3",
            "Hybrid Ranking Production",
            "BM25F Coverage",
            &["ranking", "search", "bm25"],
            "batch upsert updates inverted postings and avg_doc_len accurately",
        );
        let c5 = make_chunk(
            "c5",
            "Photonics Hardware Notes",
            "Calibration",
            &["photonics", "hardware"],
            "optical waveguide calibration and thermal drift telemetry",
        );
        let c6_v1 = make_chunk(
            "c6",
            "Stale Duplicate Draft",
            "Ignored",
            &["staleonly"],
            "superseded duplicate chunk text that must not win",
        );
        let c6_v2 = make_chunk(
            "c6",
            "Final Deduplicated Entry",
            "Active",
            &["dedup", "search"],
            "last occurrence wins when duplicate chunk ids appear in added batch",
        );

        let removed_ids = HashSet::from([
            "c1".to_string(),
            "c2".to_string(),
            "nonexistent-chunk".to_string(),
        ]);
        let added = [
            c1_updated.clone(),
            c3_updated.clone(),
            c5.clone(),
            c6_v1,
            c6_v2.clone(),
        ];

        // Removed: c1, c2, c3 (superseded) = 3; Added (deduped): c1, c3, c5, c6_v2 = 4.
        let touched = idx.upsert_chunks(&removed_ids, &added);
        assert_eq!(touched, 7);
        assert!(idx.validate().is_ok());

        // Full rebuild in a different chunk ordering must yield matching stats & scores.
        let rebuilt = Bm25Index::build(&[c1_updated, c3_updated, c4, c5, c6_v2]);
        assert_eq!(idx.doc_count(), rebuilt.doc_count());
        assert_eq!(idx.vocab_size(), rebuilt.vocab_size());
        assert!((idx.avg_doc_len() - rebuilt.avg_doc_len()).abs() < 1e-9);
        assert_eq!(idx.top_terms(100), rebuilt.top_terms(100));

        // Removed and superseded-duplicate terms must no longer match.
        assert!(idx.search("obsolete fullscan", 5).is_empty());
        assert!(idx.search("staleonly superseded", 5).is_empty());
        assert!(!idx.postings.contains_key("obsolete"));
        assert!(!idx.postings.contains_key("staleonly"));

        for query in [
            "rust",
            "bm25",
            "search",
            "rust compaction",
            "bm25 search coverage",
            "photonics calibration",
            "duplicate chunk ids",
            "field weighted retrieval",
        ] {
            let incremental = idx.search(query, 10);
            let fresh = rebuilt.search(query, 10);
            assert_eq!(
                incremental.len(),
                fresh.len(),
                "result count mismatch for query '{query}'"
            );
            for (got, expected) in incremental.iter().zip(fresh.iter()) {
                assert_eq!(got.0, expected.0, "chunk_id mismatch for query '{query}'");
                assert!(
                    (got.1 - expected.1).abs() < 1e-9,
                    "score mismatch for query '{query}' chunk '{}': got={} expected={}",
                    got.0,
                    got.1,
                    expected.1
                );
                assert_eq!(
                    got.2, expected.2,
                    "matched_terms mismatch for query '{query}'"
                );
            }
        }
    }

    #[test]
    fn test_bm25_upsert_chunks_removes_empty_posting_terms() {
        let c1 = make_chunk("c1", "", "", &[], "shared alphaonly zuluonly");
        let c2 = make_chunk("c2", "", "", &[], "shared betaonly");
        let c3 = make_chunk("c3", "", "", &[], "shared gammaonly");
        let c4 = make_chunk("c4", "", "", &[], "shared deltaonly");

        let mut idx = Bm25Index::build(&[c1, c2, c3]);
        assert!(idx.postings.contains_key("alphaonly"));
        assert!(idx.postings.contains_key("betaonly"));
        assert!(idx.postings.contains_key("gammaonly"));

        let removed = HashSet::from(["c1".to_string(), "c2".to_string()]);
        let touched = idx.upsert_chunks(&removed, &[c4]);
        assert_eq!(touched, 3);
        assert!(idx.validate().is_ok());

        assert!(!idx.postings.contains_key("alphaonly"));
        assert!(!idx.postings.contains_key("zuluonly"));
        assert!(!idx.postings.contains_key("betaonly"));
        assert!(idx.postings.contains_key("gammaonly"));
        assert!(idx.postings.contains_key("deltaonly"));
        assert_eq!(idx.postings.get("shared").map(Vec::len), Some(2));
        assert!(idx.postings.values().all(|list| !list.is_empty()));

        // Replacing c3 removes its exclusive term from postings.
        let c3_replaced = make_chunk("c3", "", "", &[], "shared epsilononly");
        assert_eq!(idx.upsert_chunks(&HashSet::new(), &[c3_replaced]), 2);
        assert!(!idx.postings.contains_key("gammaonly"));
        assert!(idx.postings.contains_key("epsilononly"));
        assert!(idx.postings.values().all(|list| !list.is_empty()));

        // Removing every remaining chunk leaves postings completely empty.
        let remove_all = HashSet::from(["c3".to_string(), "c4".to_string()]);
        assert_eq!(idx.upsert_chunks(&remove_all, &[]), 2);
        assert_eq!(idx.doc_count(), 0);
        assert_eq!(idx.vocab_size(), 0);
        assert!(idx.postings.is_empty());
        assert!(idx.avg_doc_len().abs() < 1e-12);
        assert!(idx.validate().is_ok());
    }

    #[test]
    fn test_bm25_upsert_chunks_noop_and_empty_index() {
        let mut empty_idx = Bm25Index::default();
        assert_eq!(empty_idx.upsert_chunks(&HashSet::new(), &[]), 0);
        assert_eq!(empty_idx.doc_count(), 0);
        assert_eq!(empty_idx.vocab_size(), 0);
        assert!(empty_idx.avg_doc_len().abs() < 1e-12);

        let missing = HashSet::from(["missing-a".to_string(), "missing-b".to_string()]);
        assert_eq!(empty_idx.upsert_chunks(&missing, &[]), 0);
        assert_eq!(empty_idx.doc_count(), 0);
        assert!(empty_idx.avg_doc_len().abs() < 1e-12);

        // Inserting into Bm25Index::default() initializes k1/b defaults and matches build().
        let c1 = make_chunk("c1", "Rust Core", "Memory", &["rust"], "ownership borrowing");
        let c2 = make_chunk("c2", "BM25F", "Search", &["rag"], "inverted posting list");
        let added = [c1.clone(), c2.clone()];
        assert_eq!(empty_idx.upsert_chunks(&HashSet::new(), &added), 2);
        assert!((empty_idx.k1 - DEFAULT_K1).abs() < 1e-12);
        assert!((empty_idx.b - DEFAULT_B).abs() < 1e-12);
        assert!(empty_idx.validate().is_ok());

        let rebuilt = Bm25Index::build(&[c1, c2]);
        assert_eq!(empty_idx.doc_count(), rebuilt.doc_count());
        assert_eq!(empty_idx.vocab_size(), rebuilt.vocab_size());
        assert!((empty_idx.avg_doc_len() - rebuilt.avg_doc_len()).abs() < 1e-9);
        let hits_inc = empty_idx.search("rust ownership", 5);
        let hits_ref = rebuilt.search("rust ownership", 5);
        assert_eq!(hits_inc.len(), hits_ref.len());
        assert_eq!(hits_inc[0].0, hits_ref[0].0);
        assert!((hits_inc[0].1 - hits_ref[0].1).abs() < 1e-9);

        // No-op calls on a populated index leave all state unchanged.
        let before_count = empty_idx.doc_count();
        let before_vocab = empty_idx.vocab_size();
        let before_avg = empty_idx.avg_doc_len();
        let before_top = empty_idx.top_terms(50);

        assert_eq!(empty_idx.upsert_chunks(&HashSet::new(), &[]), 0);
        assert_eq!(empty_idx.upsert_chunks(&missing, &[]), 0);
        assert_eq!(empty_idx.doc_count(), before_count);
        assert_eq!(empty_idx.vocab_size(), before_vocab);
        assert!((empty_idx.avg_doc_len() - before_avg).abs() < 1e-12);
        assert_eq!(empty_idx.top_terms(50), before_top);
        assert!(empty_idx.validate().is_ok());
    }

    #[test]
    fn test_bm25_upsert_chunks_thai_and_code_updates() {
        let thai_keep = make_chunk(
            "thai-keep",
            "ระบบปัญญาประดิษฐ์และคลังความรู้",
            "การค้นหาเอกสาร",
            &["ภาษาไทย", "rag"],
            "ระบบค้นหาเอกสารภาษาไทยสำหรับสมองที่สองขององค์กร",
        );
        let thai_remove = make_chunk(
            "thai-remove",
            "คู่มือการ์ดจอรุ่นเก่า",
            "ฮาร์ดแวร์",
            &["legacy"],
            "ขั้นตอนการใช้งาน legacy_scanner สำหรับสแกนไฟล์แบบเดิม",
        );
        let mixed_update = make_chunk(
            "mixed-code",
            "BM25 Snapshot Loader",
            "Bm25Index::load",
            &["rust", "bm25"],
            "StorePaths และ bm25_index_path โหลดดัชนีจากดิสก์",
        );

        let mut idx = Bm25Index::build(&[thai_keep.clone(), thai_remove, mixed_update]);

        let mixed_updated = make_chunk(
            "mixed-code",
            "Incremental BM25F Upsert",
            "Bm25Index::upsert_chunks",
            &["rust", "ภาษาไทย", "bm25"],
            "upsert_chunks อัปเดตดัชนีภาษาไทยและฐานข้อมูลเวกเตอร์ร่วมกับ StorePaths",
        );
        let code_new = make_chunk(
            "code-new",
            "กราฟความรู้และอัลกอริทึมค้นหา",
            "Bm25Index::search",
            &["rust", "กราฟความรู้"],
            "การสืบค้นแบบไฮบริดด้วย bm25_index_path และ atomic_write สำหรับเอกสารภาษาไทย",
        );

        let removed = HashSet::from(["thai-remove".to_string()]);
        let touched = idx.upsert_chunks(&removed, &[mixed_updated.clone(), code_new.clone()]);
        // Removed: thai-remove + old mixed-code = 2; Added: mixed_updated + code_new = 2.
        assert_eq!(touched, 4);
        assert!(idx.validate().is_ok());

        // Removed Thai and code-only terms are completely purged.
        assert!(idx.search("legacy_scanner", 5).is_empty());
        assert!(!idx.postings.contains_key("legacy_scanner"));
        assert!(!idx.postings.contains_key("การ์ดจอ"));

        let rebuilt = Bm25Index::build(&[thai_keep, mixed_updated, code_new]);
        assert_eq!(idx.doc_count(), rebuilt.doc_count());
        assert_eq!(idx.vocab_size(), rebuilt.vocab_size());
        assert!((idx.avg_doc_len() - rebuilt.avg_doc_len()).abs() < 1e-9);
        assert_eq!(idx.top_terms(100), rebuilt.top_terms(100));

        for query in [
            "ปัญญาประดิษฐ์ สมองที่สอง",
            "upsert_chunks StorePaths",
            "กราฟความรู้ bm25_index_path",
            "ภาษาไทย ฐานข้อมูล เวกเตอร์",
            "Bm25Index::search atomic_write",
        ] {
            let incremental = idx.search(query, 10);
            let fresh = rebuilt.search(query, 10);
            assert!(
                !incremental.is_empty(),
                "expected hits for bilingual/code query '{query}'"
            );
            assert_eq!(incremental.len(), fresh.len());
            for (got, expected) in incremental.iter().zip(fresh.iter()) {
                assert_eq!(got.0, expected.0, "chunk_id mismatch for query '{query}'");
                assert!(
                    (got.1 - expected.1).abs() < 1e-9,
                    "score mismatch for query '{query}' chunk '{}': got={} expected={}",
                    got.0,
                    got.1,
                    expected.1
                );
                assert_eq!(got.2, expected.2);
            }
        }

        // Prefix suggestions reflect updated Thai and code vocabulary identically to rebuild.
        assert_eq!(idx.suggest_terms("ปัญญา", 10), rebuilt.suggest_terms("ปัญญา", 10));
        assert_eq!(idx.suggest_terms("upsert", 10), rebuilt.suggest_terms("upsert", 10));
        assert!(idx.suggest_terms("legacy", 10).is_empty());
    }

    #[test]
    fn test_bm25_scale_1000_bilingual_chunks_incremental_upsert_evict_matches_fresh_build() {
        const TOTAL_CHUNKS: usize = 1_000;
        const DELETED_COUNT: usize = 50;
        const MUTATED_COUNT: usize = 50;

        let en_topics = [
            "rust storage durability",
            "hybrid rag retrieval",
            "vector quantization pipeline",
            "knowledge graph indexing",
            "gpu inference throughput",
            "security audit sandbox",
            "workflow automation engine",
            "bm25f ranking calibration",
            "memory compaction snapshot",
            "benchmark evaluation suite",
        ];
        let th_topics = [
            "ปัญญาประดิษฐ์ ระบบค้นหา",
            "ฐานข้อมูล เอกสาร ภาษาไทย",
            "กราฟความรู้ สมองที่สอง",
            "ความปลอดภัย เครือข่าย",
            "ประสิทธิภาพ ความเร็ว",
            "การ์ดจอ หน่วยความจำ",
            "เวกเตอร์ อัลกอริทึม",
            "เวิร์กโฟลว์ อัตโนมัติ",
            "สถาปัตยกรรม โครงสร้าง",
            "ประเมินผล ความแม่นยำ",
        ];
        let sections = [
            "Overview ภาพรวม",
            "Architecture สถาปัตยกรรม",
            "Indexing การจัดทำดัชนี",
            "Retrieval การสืบค้น",
            "Benchmark การประเมินผล",
        ];

        let mut initial_chunks = Vec::with_capacity(TOTAL_CHUNKS);
        for i in 0..TOTAL_CHUNKS {
            let id = format!("bilingual-{i:04}");
            let en = en_topics[i % en_topics.len()];
            let th = th_topics[(i / 3 + i) % th_topics.len()];
            let section = sections[i % sections.len()];
            let group_tag = format!("cohort{}", i % 25);
            let title = format!("Doc {i:04} {en} {th}");
            let marker = if i % 20 == 0 {
                "evictsentinel ลบถาวร"
            } else if i % 20 == 1 {
                "staleversionsentinel ข้อมูลเก่า"
            } else {
                "steadycorpus คลังความรู้"
            };
            let extra_repeat = if i % 7 == 0 {
                "bm25f ระบบค้นหา hybrid"
            } else {
                "pipeline เอกสาร"
            };
            let text = format!(
                "Chunk {i:04} covers {en} and {th} with {marker} plus {extra_repeat} for multilingual search."
            );
            let tags = [group_tag.as_str(), "ภาษาไทย", "bilingual"];
            initial_chunks.push(make_chunk(&id, &title, section, &tags, &text));
        }

        let mut idx = Bm25Index::build(&initial_chunks);
        assert_eq!(idx.doc_count(), TOTAL_CHUNKS);
        assert!(idx.validate().is_ok());

        let mut deleted_ids: HashSet<String> = HashSet::with_capacity(DELETED_COUNT);
        let mut mutated_chunks: Vec<BrainChunk> = Vec::with_capacity(MUTATED_COUNT);
        let mut expected_chunks: Vec<BrainChunk> =
            Vec::with_capacity(TOTAL_CHUNKS - DELETED_COUNT);

        for (i, chunk) in initial_chunks.into_iter().enumerate() {
            if i % 20 == 0 {
                deleted_ids.insert(chunk.id);
            } else if i % 20 == 1 {
                let en = en_topics[(i + 3) % en_topics.len()];
                let th = th_topics[(i + 5) % th_topics.len()];
                let updated_title = format!("Updated {i:04} {en} ปรับแต่ง {th}");
                let updated_text = format!(
                    "Mutated chunk {i:04} migrated to mutatedsentinel {en} {th} ความแม่นยำ อัปเดตดัชนี bm25f"
                );
                let updated = make_chunk(
                    &chunk.id,
                    &updated_title,
                    "Incremental Upsert อัปเดต",
                    &["mutated", "ภาษาไทย", "ปรับแต่ง"],
                    &updated_text,
                );
                mutated_chunks.push(updated.clone());
                expected_chunks.push(updated);
            } else {
                expected_chunks.push(chunk);
            }
        }

        assert_eq!(deleted_ids.len(), DELETED_COUNT);
        assert_eq!(mutated_chunks.len(), MUTATED_COUNT);
        assert_eq!(expected_chunks.len(), TOTAL_CHUNKS - DELETED_COUNT);

        // 50 deleted + 50 superseded mutations removed (100) + 50 mutated re-inserted = 150.
        let touched = idx.upsert_chunks(&deleted_ids, &mutated_chunks);
        assert_eq!(touched, DELETED_COUNT + MUTATED_COUNT * 2);
        assert!(idx.validate().is_ok());

        let fresh = Bm25Index::build(&expected_chunks);
        assert_eq!(idx.doc_count(), TOTAL_CHUNKS - DELETED_COUNT);
        assert_eq!(idx.doc_count(), fresh.doc_count());
        assert_eq!(idx.vocab_size(), fresh.vocab_size());
        assert!((idx.avg_doc_len() - fresh.avg_doc_len()).abs() < 1e-9);
        assert!(idx.postings.values().all(|list| !list.is_empty()));
        assert_eq!(idx.top_terms(25), fresh.top_terms(25));

        // Evicted and pre-mutation exclusive terms must be completely purged.
        assert!(idx.search("evictsentinel", 10).is_empty());
        assert!(!idx.postings.contains_key("evictsentinel"));
        assert!(idx.search("staleversionsentinel", 10).is_empty());
        assert!(!idx.postings.contains_key("staleversionsentinel"));

        let queries = [
            "rust storage durability",
            "hybrid rag ภาษาไทย",
            "ปัญญาประดิษฐ์ ระบบค้นหา",
            "กราฟความรู้ สมองที่สอง",
            "gpu การ์ดจอ ประสิทธิภาพ",
            "ความปลอดภัย ฐานข้อมูล",
            "workflow เวิร์กโฟลว์ อัตโนมัติ",
            "mutatedsentinel ปรับแต่ง ความแม่นยำ",
            "bm25f",
            "สถาปัตยกรรม",
        ];

        for query in queries {
            let inc_hits = idx.search(query, 10);
            let fresh_hits = fresh.search(query, 10);
            assert_eq!(
                inc_hits.len(),
                10,
                "expected full top-10 hits for query '{query}'"
            );
            assert_eq!(
                inc_hits.len(),
                fresh_hits.len(),
                "top-10 hit count mismatch for query '{query}'"
            );
            for (got, expected) in inc_hits.iter().zip(fresh_hits.iter()) {
                assert_eq!(got.0, expected.0, "chunk_id mismatch for query '{query}'");
                assert!(
                    (got.1 - expected.1).abs() < 1e-9,
                    "score mismatch for query '{query}' chunk '{}': got={} expected={}",
                    got.0,
                    got.1,
                    expected.1
                );
                assert_eq!(
                    got.2, expected.2,
                    "matched_terms mismatch for query '{query}' chunk '{}'",
                    got.0
                );
            }
        }
    }
}
