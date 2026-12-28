//! Pure-Rust Hierarchical RAPTOR-Style Multi-Resolution Summary Pyramid (`<store>/rag/raptor_tree.json`).
//!
//! Builds a deterministic, zero-LLM 3-level summary hierarchy over Second Brain documents
//! and chunks:
//! - **Level 0 (`Leaf`)**: References to raw [`BrainChunk`] passages.
//! - **Level 1 (`Document`)**: Per-document extractive summaries synthesized via corpus-wide
//!   TF-IDF sentence salience (with a `1.25x` opening/heading boost), preserving reading order
//!   and UTF-8 / Thai combining-mark boundaries.
//! - **Level 2 (`Cluster`)**: Strictly per-namespace topic cluster super-summaries (or a
//!   namespace executive summary when a namespace has `<= 3` documents), ensuring zero
//!   cross-namespace leakage for fail-closed guest token scoping.
//!
//! Retrieval uses collapsed-tree scoring across allowed Level-1 and Level-2 nodes combining
//! lexical token overlap, 256-d local signed-hash cosine similarity, and a `1.08x` boost for
//! Level-2 cluster nodes on broad/overview queries (English & Thai).

use crate::brain::ingest::{load_chunks, load_documents};
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{BrainChunk, BrainDocument};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::preprocess::quality::estimate_tokens;
use crate::rag::tokenizer::{expand_query_tokens, tokenize};
use crate::rag::vector::{cosine_similarity, embed_local_hash};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{ErrorKind, Read};
use std::path::PathBuf;
use std::time::Instant;

const RAPTOR_TREE_VERSION: u32 = 1;
const RAPTOR_TREE_FILE_NAME: &str = "raptor_tree.json";
const MAX_RAPTOR_TREE_BYTES: u64 = 32 * 1024 * 1024;
const DEFAULT_NAMESPACE: &str = "default";
const RAPTOR_ID_HEX_CHARS: usize = 12;

const MAX_SENTENCE_CHARS: usize = 420;
const LEVEL1_SUMMARY_MAX_CHARS: usize = 600;
const LEVEL1_TOP_SENTENCES: usize = 3;
const LEVEL1_TOP_KEYWORDS: usize = 6;

const LEVEL2_SUMMARY_MAX_CHARS: usize = 900;
const LEVEL2_TOP_KEYWORDS: usize = 8;
const LEVEL2_TITLE_MAX_CHARS: usize = 160;
const LEVEL2_MAX_CLUSTERS_PER_NAMESPACE: usize = 12;
const LEVEL2_JACCARD_THRESHOLD: f64 = 0.20;
const LEVEL2_SMALL_NS_DOC_THRESHOLD: usize = 3;

const FIRST_SENTENCE_BONUS: f64 = 1.25;
const CLUSTER_LEAD_SENTENCE_BONUS: f64 = 1.15;
const BROAD_CLUSTER_BOOST: f64 = 1.08;

const LOCAL_EMBED_DIM: usize = 256;
const MIN_TOP_K: usize = 1;
const MAX_TOP_K: usize = 50;
const SUMMARY_CONTEXT_MAX_CHARS: usize = 4_000;

const BROAD_ASCII_MARKERS: &[&str] = &["overview", "summary", "architecture", "theme", "all"];
const BROAD_THAI_MARKERS: &[&str] = &["ภาพรวม", "สรุป", "สถาปัตยกรรม"];

/// Resolution tier of a node in the hierarchical RAPTOR summary pyramid.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RaptorLevel {
    #[default]
    Leaf, // Level 0 (reference to chunk)
    Document, // Level 1 (per-document extractive summary)
    Cluster,  // Level 2 (namespace/topic cluster super-summary)
}

impl RaptorLevel {
    fn as_label(self) -> &'static str {
        match self {
            Self::Leaf => "leaf",
            Self::Document => "document",
            Self::Cluster => "cluster",
        }
    }

    fn sort_priority(self) -> u8 {
        match self {
            Self::Cluster => 2,
            Self::Document => 1,
            Self::Leaf => 0,
        }
    }
}

/// A single summary node inside a [`RaptorTree`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaptorNode {
    pub id: String,
    pub level: RaptorLevel,
    pub namespace: String,
    pub title: String,
    pub summary: String,
    #[serde(default)]
    pub keywords: Vec<String>,
    #[serde(default)]
    pub child_ids: Vec<String>,
    #[serde(default)]
    pub source_doc_ids: Vec<String>,
    pub token_estimate: usize,
    pub created_at: String,
}

/// Persisted multi-resolution RAPTOR summary pyramid over Second Brain corpus content.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RaptorTree {
    pub version: u32,
    pub built_at: String,
    pub total_chunks_covered: usize,
    pub level1_count: usize,
    pub level2_count: usize,
    pub nodes: Vec<RaptorNode>,
}

/// A ranked retrieval hit returned by [`query_raptor_tree_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RaptorHit {
    pub rank: usize,
    pub node: RaptorNode,
    pub score: f64,
    pub matched_terms: Vec<String>,
}

/// Response payload returned by [`query_raptor_tree_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RaptorQueryResponse {
    pub query: String,
    pub hits: Vec<RaptorHit>,
    pub summary_context: String,
    pub total_nodes_searched: usize,
    pub elapsed_ms: u64,
}

struct PreparedDoc {
    doc_id: String,
    namespace: String,
    title: String,
    sentences: Vec<String>,
    sentence_tokens: Vec<Vec<String>>,
    child_chunk_ids: Vec<String>,
}

struct ClusterBucket {
    member_indices: Vec<usize>,
    union_keywords: HashSet<String>,
    primary_keywords: HashSet<String>,
}

/// Returns the canonical on-disk JSON path for the persisted RAPTOR summary pyramid
/// (`<store>/rag/raptor_tree.json`).
pub fn raptor_tree_path(paths: &StorePaths) -> PathBuf {
    paths.rag.join(RAPTOR_TREE_FILE_NAME)
}

/// Builds a deterministic 3-level RAPTOR summary pyramid from Second Brain documents
/// and chunks with zero LLM calls.
///
/// - Groups chunks by `doc_id` (falling back to `docs` directly when a document has no
///   chunks or when `chunks` is empty) to build Level-1 (`Document`) extractive summaries.
/// - Clusters Level-1 nodes strictly within each namespace independently to build Level-2
///   (`Cluster`) super-summaries with zero cross-namespace leakage.
pub fn build_raptor_tree(docs: &[BrainDocument], chunks: &[BrainChunk]) -> RaptorTree {
    let built_at = Utc::now().to_rfc3339();
    if docs.is_empty() && chunks.is_empty() {
        return RaptorTree {
            version: RAPTOR_TREE_VERSION,
            built_at,
            total_chunks_covered: 0,
            level1_count: 0,
            level2_count: 0,
            nodes: Vec::new(),
        };
    }

    let prepared_docs = prepare_documents(docs, chunks);
    let total_chunks_covered: usize = prepared_docs
        .iter()
        .map(|doc| doc.child_chunk_ids.len())
        .sum();

    let idf_map = compute_sentence_idf(&prepared_docs);

    let mut level1_nodes: Vec<RaptorNode> = Vec::with_capacity(prepared_docs.len());
    for doc in &prepared_docs {
        level1_nodes.push(build_level1_node(doc, &idf_map, &built_at));
    }

    let level2_nodes = build_level2_nodes(&level1_nodes, &idf_map, &built_at);
    let level1_count = level1_nodes.len();
    let level2_count = level2_nodes.len();

    let mut nodes = Vec::with_capacity(level1_count + level2_count);
    nodes.extend(level1_nodes);
    nodes.extend(level2_nodes);

    RaptorTree {
        version: RAPTOR_TREE_VERSION,
        built_at,
        total_chunks_covered,
        level1_count,
        level2_count,
        nodes,
    }
}

/// Atomically persists a [`RaptorTree`] as pretty JSON to `<store>/rag/raptor_tree.json`.
pub fn save_raptor_tree(paths: &StorePaths, tree: &RaptorTree) -> Result<()> {
    let path = raptor_tree_path(paths);
    let bytes = serde_json::to_vec_pretty(tree).context("failed to serialize RAPTOR tree")?;
    atomic_write(&path, &bytes)
}

/// Safely loads a persisted [`RaptorTree`] from `<store>/rag/raptor_tree.json` with a
/// strict 32 MiB read bound, returning `Ok(None)` if the file does not exist or is blank.
pub fn load_raptor_tree(paths: &StorePaths) -> Result<Option<RaptorTree>> {
    let path = raptor_tree_path(paths);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open RAPTOR tree file {}", path.display()));
        }
    };

    if file
        .metadata()
        .is_ok_and(|meta| meta.len() > MAX_RAPTOR_TREE_BYTES)
    {
        bail!(
            "RAPTOR tree file {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_RAPTOR_TREE_BYTES
        );
    }

    let mut bytes = Vec::new();
    file.take(MAX_RAPTOR_TREE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read RAPTOR tree file {}", path.display()))?;
    if bytes.len() as u64 > MAX_RAPTOR_TREE_BYTES {
        bail!(
            "RAPTOR tree file {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_RAPTOR_TREE_BYTES
        );
    }

    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }

    let tree: RaptorTree = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse RAPTOR tree JSON in {}", path.display()))?;
    Ok(Some(tree))
}

/// Returns `(max_level, total_summary_nodes, total_chunks_covered)` for the persisted
/// [`RaptorTree`] at `<store>/rag/raptor_tree.json`, returning `None` if the file is
/// missing, blank, or corrupt.
pub fn raptor_tree_summary_stats(paths: &StorePaths) -> Option<(usize, usize, usize)> {
    let tree = load_raptor_tree(paths).ok().flatten()?;
    let max_level = if tree.level2_count > 0 {
        2
    } else if tree.level1_count > 0 {
        1
    } else {
        0
    };
    let total_summary_nodes = tree.level1_count.saturating_add(tree.level2_count);
    Some((max_level, total_summary_nodes, tree.total_chunks_covered))
}

/// Loads all persisted Second Brain documents and chunks, builds a fresh [`RaptorTree`],
/// persists it atomically to `<store>/rag/raptor_tree.json`, and returns the built tree.
pub fn build_and_save_raptor_tree(paths: &StorePaths) -> Result<RaptorTree> {
    let docs = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    let tree = build_raptor_tree(&docs, &chunks);
    save_raptor_tree(paths, &tree)?;
    Ok(tree)
}

/// Performs collapsed-tree multi-resolution retrieval over Level-1 (`Document`) and
/// Level-2 (`Cluster`) nodes in `tree`, enforcing fail-closed namespace scope checks via
/// [`crate::brain::tokens::narrow_scopes`].
pub fn query_raptor_tree_scoped(
    tree: &RaptorTree,
    query: &str,
    top_k: usize,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<RaptorQueryResponse> {
    let started = Instant::now();
    let effective_scopes = narrow_scopes(namespace, allowed_scopes)?;
    let allowed_set: Option<HashSet<String>> = effective_scopes.map(|scopes| {
        scopes
            .into_iter()
            .map(|s| normalize_namespace_key(&s))
            .collect()
    });

    let limit = top_k.clamp(MIN_TOP_K, MAX_TOP_K);
    let candidates: Vec<&RaptorNode> = tree
        .nodes
        .iter()
        .filter(|node| {
            matches!(node.level, RaptorLevel::Document | RaptorLevel::Cluster)
                && allowed_set
                    .as_ref()
                    .is_none_or(|allowed| allowed.contains(&normalize_namespace_key(&node.namespace)))
        })
        .collect();

    let total_nodes_searched = candidates.len();
    let trimmed_query = query.trim();
    if candidates.is_empty() || trimmed_query.is_empty() {
        return Ok(RaptorQueryResponse {
            query: query.to_string(),
            hits: Vec::new(),
            summary_context: String::new(),
            total_nodes_searched,
            elapsed_ms: elapsed_millis_u64(started),
        });
    }

    let is_broad = is_broad_overview_query(trimmed_query);
    let query_terms = expand_query_tokens(trimmed_query);
    let query_vec = embed_local_hash(trimmed_query, LOCAL_EMBED_DIM);
    let pure_broad = is_broad && has_only_broad_markers(&query_terms);

    let mut scored: Vec<(&RaptorNode, f64, Vec<String>)> = Vec::with_capacity(candidates.len());
    for node in candidates {
        let node_text = build_node_search_text(node);
        let node_tokens = collect_node_tokens(node, &node_text);
        let title_and_kw_tokens = collect_title_and_keyword_tokens(node);

        let mut matched_terms = Vec::new();
        let mut title_kw_hits = 0usize;
        for term in &query_terms {
            if node_tokens.contains(term.as_str()) {
                matched_terms.push(term.clone());
                if title_and_kw_tokens.contains(term.as_str()) {
                    title_kw_hits += 1;
                }
            }
        }

        let lexical_score = if query_terms.is_empty() {
            0.0
        } else {
            let denom = query_terms.len() as f64;
            let overlap = (matched_terms.len() as f64) / denom;
            let kw_bonus = ((title_kw_hits as f64) / denom) * 0.15;
            overlap + kw_bonus
        };

        let node_vec = embed_local_hash(&node_text, LOCAL_EMBED_DIM);
        let cosine = cosine_similarity(&query_vec, &node_vec).max(0.0);

        let mut score = 0.55 * lexical_score + 0.45 * cosine;
        if is_broad && node.level == RaptorLevel::Cluster {
            if score > 0.0 {
                score *= BROAD_CLUSTER_BOOST;
            } else if pure_broad {
                score = 0.10 * BROAD_CLUSTER_BOOST;
            }
        } else if pure_broad && score <= 0.0 {
            score = 0.05;
        }

        if score.is_finite() && score > 0.0 {
            scored.push((node, score, matched_terms));
        }
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| b.0.level.sort_priority().cmp(&a.0.level.sort_priority()))
            .then_with(|| a.0.id.cmp(&b.0.id))
    });
    scored.truncate(limit);

    let hits: Vec<RaptorHit> = scored
        .into_iter()
        .enumerate()
        .map(|(idx, (node, score, matched_terms))| RaptorHit {
            rank: idx + 1,
            node: node.clone(),
            score,
            matched_terms,
        })
        .collect();

    let summary_context = format_summary_context(&hits);

    Ok(RaptorQueryResponse {
        query: query.to_string(),
        hits,
        summary_context,
        total_nodes_searched,
        elapsed_ms: elapsed_millis_u64(started),
    })
}

fn is_untrusted_skill_tags_for_raptor(tags: &[String]) -> bool {
    tags.iter().any(|tag| {
        let low = tag.trim().to_ascii_lowercase();
        low == "skill_level:lv0_quarantined"
            || low == "skill_status:quarantined"
            || low == "skill_level:lv1_draft"
    })
}

fn prepare_documents(docs: &[BrainDocument], chunks: &[BrainChunk]) -> Vec<PreparedDoc> {
    let mut docs_by_id: HashMap<&str, &BrainDocument> = HashMap::with_capacity(docs.len());
    let mut all_doc_ids: BTreeSet<String> = BTreeSet::new();
    let mut skipped_doc_ids: HashSet<&str> = HashSet::new();

    for doc in docs {
        let id = doc.id.trim();
        if id.is_empty() {
            continue;
        }
        if is_untrusted_skill_tags_for_raptor(&doc.tags) {
            skipped_doc_ids.insert(id);
            continue;
        }
        docs_by_id.insert(id, doc);
        all_doc_ids.insert(id.to_string());
    }

    let mut chunks_by_doc: HashMap<String, Vec<&BrainChunk>> = HashMap::new();
    for chunk in chunks {
        if is_untrusted_skill_tags_for_raptor(&chunk.tags) {
            continue;
        }
        let doc_id = if !chunk.doc_id.trim().is_empty() {
            chunk.doc_id.trim().to_string()
        } else if !chunk.id.trim().is_empty() {
            chunk.id.trim().to_string()
        } else {
            continue;
        };
        if skipped_doc_ids.contains(doc_id.as_str()) {
            continue;
        }
        all_doc_ids.insert(doc_id.clone());
        chunks_by_doc.entry(doc_id).or_default().push(chunk);
    }

    for doc_chunks in chunks_by_doc.values_mut() {
        doc_chunks.sort_by(|a, b| {
            a.chunk_index
                .cmp(&b.chunk_index)
                .then_with(|| a.id.cmp(&b.id))
        });
    }

    let mut prepared = Vec::with_capacity(all_doc_ids.len());
    for doc_id in all_doc_ids {
        let doc_opt = docs_by_id.get(doc_id.as_str()).copied();
        let doc_chunks = chunks_by_doc.remove(&doc_id).unwrap_or_default();

        let raw_namespace = doc_opt
            .map(|d| d.namespace.as_str())
            .or_else(|| doc_chunks.first().map(|c| c.namespace.as_str()))
            .unwrap_or(DEFAULT_NAMESPACE);
        let namespace = normalize_namespace(raw_namespace);

        let raw_title = doc_opt
            .map(|d| d.title.trim())
            .filter(|t| !t.is_empty())
            .or_else(|| {
                doc_chunks
                    .first()
                    .map(|c| c.doc_title.trim())
                    .filter(|t| !t.is_empty())
            });

        let mut sentences: Vec<String> = Vec::new();
        let mut seen_sentences: HashSet<String> = HashSet::new();
        let mut child_chunk_ids: Vec<String> = Vec::new();

        if !doc_chunks.is_empty() {
            for chunk in &doc_chunks {
                if !chunk.id.trim().is_empty() {
                    child_chunk_ids.push(chunk.id.clone());
                }
                for sent in extract_sentences(&chunk.text) {
                    if seen_sentences.insert(sent.clone()) {
                        sentences.push(sent);
                    }
                }
            }
        } else if let Some(doc) = doc_opt {
            for sent in extract_sentences(&doc.content) {
                if seen_sentences.insert(sent.clone()) {
                    sentences.push(sent);
                }
            }
        }

        let title = match raw_title {
            Some(t) => truncate_chars(t, LEVEL2_TITLE_MAX_CHARS),
            None => sentences
                .first()
                .map(|s| truncate_chars(s, 80))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| doc_id.clone()),
        };

        let sentence_tokens: Vec<Vec<String>> =
            sentences.iter().map(|s| tokenize(s)).collect();

        prepared.push(PreparedDoc {
            doc_id,
            namespace,
            title,
            sentences,
            sentence_tokens,
            child_chunk_ids,
        });
    }

    prepared
}

fn compute_sentence_idf(docs: &[PreparedDoc]) -> HashMap<String, f64> {
    let mut total_sentences: usize = 0;
    let mut doc_freq: HashMap<String, usize> = HashMap::new();

    for doc in docs {
        for tokens in &doc.sentence_tokens {
            total_sentences += 1;
            let unique: HashSet<&str> = tokens.iter().map(String::as_str).collect();
            for tok in unique {
                *doc_freq.entry(tok.to_string()).or_insert(0) += 1;
            }
        }
    }

    let n = total_sentences.max(1) as f64;
    doc_freq
        .into_iter()
        .map(|(tok, df)| {
            let idf = ((n + 1.0) / (df as f64 + 1.0)).ln() + 1.0;
            (tok, idf)
        })
        .collect()
}

fn build_level1_node(
    doc: &PreparedDoc,
    idf_map: &HashMap<String, f64>,
    built_at: &str,
) -> RaptorNode {
    let summary = if doc.sentences.is_empty() {
        truncate_chars(&doc.title, LEVEL1_SUMMARY_MAX_CHARS)
    } else {
        let mut scored: Vec<(usize, f64)> = doc
            .sentences
            .iter()
            .zip(doc.sentence_tokens.iter())
            .enumerate()
            .map(|(idx, (sent, tokens))| {
                let unique: BTreeSet<&str> = tokens.iter().map(String::as_str).collect();
                let mut salience: f64 = unique
                    .iter()
                    .map(|tok| idf_map.get(*tok).copied().unwrap_or(1.0))
                    .sum();
                if idx == 0 || sent.starts_with('#') {
                    salience *= FIRST_SENTENCE_BONUS;
                }
                (idx, salience)
            })
            .collect();

        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

        let mut picked: Vec<usize> = scored
            .into_iter()
            .take(LEVEL1_TOP_SENTENCES)
            .map(|(idx, _)| idx)
            .collect();
        picked.sort_unstable();

        let joined: String = picked
            .into_iter()
            .map(|idx| doc.sentences[idx].as_str())
            .collect::<Vec<&str>>()
            .join(" ");
        truncate_chars(joined.trim(), LEVEL1_SUMMARY_MAX_CHARS)
    };

    let keywords = extract_doc_keywords(doc, idf_map, LEVEL1_TOP_KEYWORDS);
    let token_estimate = estimate_tokens(&summary);

    RaptorNode {
        id: make_raptor_id("rap1", &doc.doc_id),
        level: RaptorLevel::Document,
        namespace: doc.namespace.clone(),
        title: doc.title.clone(),
        summary,
        keywords,
        child_ids: doc.child_chunk_ids.clone(),
        source_doc_ids: vec![doc.doc_id.clone()],
        token_estimate,
        created_at: built_at.to_string(),
    }
}

fn extract_doc_keywords(
    doc: &PreparedDoc,
    idf_map: &HashMap<String, f64>,
    max_keywords: usize,
) -> Vec<String> {
    let mut tf: HashMap<String, usize> = HashMap::new();
    for tokens in &doc.sentence_tokens {
        for tok in tokens {
            if is_keyword_candidate(tok) {
                *tf.entry(tok.clone()).or_insert(0) += 1;
            }
        }
    }
    for tok in tokenize(&doc.title) {
        if is_keyword_candidate(&tok) {
            *tf.entry(tok).or_insert(0) += 2;
        }
    }

    let mut ranked: Vec<(String, f64)> = tf
        .into_iter()
        .map(|(tok, count)| {
            let idf = idf_map.get(&tok).copied().unwrap_or(1.0);
            let char_len = tok.chars().count();
            let length_bonus = 1.0 + 0.04 * (char_len.min(12) as f64);
            let score = (count as f64) * idf * length_bonus;
            (tok, score)
        })
        .collect();

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    ranked
        .into_iter()
        .take(max_keywords)
        .map(|(tok, _)| tok)
        .collect()
}

fn build_level2_nodes(
    level1_nodes: &[RaptorNode],
    idf_map: &HashMap<String, f64>,
    built_at: &str,
) -> Vec<RaptorNode> {
    // Strictly isolate clustering per normalized namespace so Level-2 nodes never mix namespaces.
    let mut by_namespace: BTreeMap<String, Vec<&RaptorNode>> = BTreeMap::new();
    for node in level1_nodes {
        let ns_key = normalize_namespace_key(&node.namespace);
        by_namespace.entry(ns_key).or_default().push(node);
    }

    let mut level2_nodes = Vec::new();
    for mut members in by_namespace.into_values() {
        members.sort_by(|a, b| {
            a.id.cmp(&b.id)
                .then_with(|| a.source_doc_ids.cmp(&b.source_doc_ids))
                .then_with(|| a.title.cmp(&b.title))
        });
        let canonical_ns = members
            .first()
            .map(|n| n.namespace.clone())
            .unwrap_or_else(|| DEFAULT_NAMESPACE.to_string());

        if members.len() <= LEVEL2_SMALL_NS_DOC_THRESHOLD {
            let node = synthesize_cluster_node(
                &canonical_ns,
                "executive",
                &members,
                true,
                0,
                idf_map,
                built_at,
            );
            level2_nodes.push(node);
            continue;
        }

        let kw_sets: Vec<HashSet<String>> = members.iter().map(|n| node_keyword_set(n)).collect();
        let top_kws: Vec<Option<String>> = members
            .iter()
            .map(|n| n.keywords.first().cloned())
            .collect();

        let mut clusters: Vec<ClusterBucket> = Vec::new();
        for (idx, member_kws) in kw_sets.iter().enumerate() {
            let member_top = top_kws[idx].as_deref();
            let mut best_match: Option<(usize, f64)> = None;
            let mut best_fallback: Option<(usize, f64, usize)> = None;

            for (c_idx, cluster) in clusters.iter().enumerate() {
                let jac = jaccard_similarity(member_kws, &cluster.union_keywords);
                let cluster_len = cluster.member_indices.len();
                if best_fallback.is_none_or(|(_, prev_jac, prev_len)| {
                    jac.total_cmp(&prev_jac)
                        .then_with(|| prev_len.cmp(&cluster_len))
                        .is_gt()
                }) {
                    best_fallback = Some((c_idx, jac, cluster_len));
                }

                let shared_primary = member_top
                    .is_some_and(|kw| cluster.primary_keywords.contains(kw))
                    && !member_kws.is_empty();
                if jac >= LEVEL2_JACCARD_THRESHOLD || shared_primary {
                    let effective = if shared_primary { jac.max(0.21) } else { jac };
                    if best_match
                        .is_none_or(|(_, prev_score)| effective.total_cmp(&prev_score).is_gt())
                    {
                        best_match = Some((c_idx, effective));
                    }
                }
            }

            let target_idx = if let Some((idx_match, _)) = best_match {
                Some(idx_match)
            } else if clusters.len() < LEVEL2_MAX_CLUSTERS_PER_NAMESPACE {
                None
            } else {
                // Cluster cap reached: assign to closest existing cluster (tie-break smallest size).
                Some(best_fallback.map_or(0, |(idx_fb, _, _)| idx_fb))
            };

            if let Some(target_idx) = target_idx {
                let bucket = &mut clusters[target_idx];
                bucket.member_indices.push(idx);
                bucket.union_keywords.extend(member_kws.iter().cloned());
                if let Some(kw) = member_top {
                    bucket.primary_keywords.insert(kw.to_string());
                }
            } else {
                let mut primary_keywords = HashSet::new();
                if let Some(kw) = member_top {
                    primary_keywords.insert(kw.to_string());
                }
                clusters.push(ClusterBucket {
                    member_indices: vec![idx],
                    union_keywords: member_kws.clone(),
                    primary_keywords,
                });
            }
        }

        for (cluster_idx, bucket) in clusters.into_iter().enumerate() {
            let cluster_members: Vec<&RaptorNode> = bucket
                .member_indices
                .into_iter()
                .map(|i| members[i])
                .collect();
            let cluster_key: String = cluster_members
                .iter()
                .map(|m| m.id.as_str())
                .collect::<Vec<&str>>()
                .join(",");
            let node = synthesize_cluster_node(
                &canonical_ns,
                &cluster_key,
                &cluster_members,
                false,
                cluster_idx,
                idf_map,
                built_at,
            );
            level2_nodes.push(node);
        }
    }

    level2_nodes
}

fn synthesize_cluster_node(
    canonical_ns: &str,
    cluster_key: &str,
    members: &[&RaptorNode],
    is_executive: bool,
    cluster_idx: usize,
    idf_map: &HashMap<String, f64>,
    built_at: &str,
) -> RaptorNode {
    let ns_key = normalize_namespace_key(canonical_ns);
    let mut child_ids: Vec<String> = members.iter().map(|m| m.id.clone()).collect();
    child_ids.sort();
    child_ids.dedup();

    let mut source_doc_ids: Vec<String> = members
        .iter()
        .flat_map(|m| m.source_doc_ids.iter().cloned())
        .collect();
    source_doc_ids.sort();
    source_doc_ids.dedup();

    // Union and rank keywords across member Level-1 nodes.
    let mut kw_freq: HashMap<String, usize> = HashMap::new();
    for member in members {
        let unique: HashSet<&str> = member.keywords.iter().map(String::as_str).collect();
        for kw in unique {
            *kw_freq.entry(kw.to_string()).or_insert(0) += 1;
        }
    }
    let mut ranked_kws: Vec<(String, usize, f64)> = kw_freq
        .into_iter()
        .map(|(kw, freq)| {
            let idf = idf_map.get(&kw).copied().unwrap_or(1.0);
            (kw, freq, idf)
        })
        .collect();
    ranked_kws.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.total_cmp(&a.2))
            .then_with(|| a.0.cmp(&b.0))
    });
    let keywords: Vec<String> = ranked_kws
        .into_iter()
        .take(LEVEL2_TOP_KEYWORDS)
        .map(|(kw, _, _)| kw)
        .collect();

    let summary = synthesize_cluster_summary(members, idf_map);
    let token_estimate = estimate_tokens(&summary);

    let title_raw = if is_executive {
        if keywords.is_empty() {
            format!("{canonical_ns} Executive Summary")
        } else {
            let preview: String = keywords
                .iter()
                .take(3)
                .map(String::as_str)
                .collect::<Vec<&str>>()
                .join(", ");
            format!("{canonical_ns} Executive Summary ({preview})")
        }
    } else if keywords.is_empty() {
        format!("{canonical_ns} Topic Cluster {}", cluster_idx + 1)
    } else {
        let preview: String = keywords
            .iter()
            .take(3)
            .map(String::as_str)
            .collect::<Vec<&str>>()
            .join(", ");
        format!("{canonical_ns} Topic: {preview}")
    };
    let title = truncate_chars(&title_raw, LEVEL2_TITLE_MAX_CHARS);

    let id = make_raptor_id("rap2", &format!("{ns_key}:{cluster_key}"));

    RaptorNode {
        id,
        level: RaptorLevel::Cluster,
        namespace: canonical_ns.to_string(),
        title,
        summary,
        keywords,
        child_ids,
        source_doc_ids,
        token_estimate,
        created_at: built_at.to_string(),
    }
}

fn synthesize_cluster_summary(members: &[&RaptorNode], idf_map: &HashMap<String, f64>) -> String {
    // Score candidate sentences per member and pick top sentences ensuring coverage across members.
    let mut per_member_ranked: Vec<Vec<(usize, f64, String)>> = Vec::with_capacity(members.len());
    for member in members {
        let sentences = extract_sentences(&member.summary);
        let mut scored: Vec<(usize, f64, String)> = sentences
            .into_iter()
            .enumerate()
            .map(|(s_idx, sent)| {
                let unique: BTreeSet<String> = tokenize(&sent).into_iter().collect();
                let mut score: f64 = unique
                    .iter()
                    .map(|tok| idf_map.get(tok.as_str()).copied().unwrap_or(1.0))
                    .sum();
                if s_idx == 0 {
                    score *= CLUSTER_LEAD_SENTENCE_BONUS;
                }
                (s_idx, score, sent)
            })
            .collect();
        scored.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
        per_member_ranked.push(scored);
    }

    let mut chosen: Vec<String> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    let mut total_chars = 0usize;

    // Round-robin pass so every member contributes its strongest sentence first.
    let max_depth = per_member_ranked
        .iter()
        .map(Vec::len)
        .max()
        .unwrap_or(0);
    'outer: for depth in 0..max_depth {
        for ranked in &per_member_ranked {
            let Some((_, _, sent)) = ranked.get(depth) else {
                continue;
            };
            if !seen.insert(sent.clone()) {
                continue;
            }
            let sent_chars = sent.chars().count();
            if !chosen.is_empty() && total_chars + 1 + sent_chars > LEVEL2_SUMMARY_MAX_CHARS {
                if total_chars >= LEVEL2_SUMMARY_MAX_CHARS.saturating_sub(120) {
                    break 'outer;
                }
                chosen.push(sent.clone());
                break 'outer;
            }
            if !chosen.is_empty() {
                total_chars += 1;
            }
            total_chars += sent_chars;
            chosen.push(sent.clone());
            if total_chars >= LEVEL2_SUMMARY_MAX_CHARS {
                break 'outer;
            }
        }
    }

    if chosen.is_empty() {
        let fallback = members
            .iter()
            .map(|m| m.title.as_str())
            .collect::<Vec<&str>>()
            .join("; ");
        return truncate_chars(&fallback, LEVEL2_SUMMARY_MAX_CHARS);
    }

    truncate_chars(&chosen.join(" "), LEVEL2_SUMMARY_MAX_CHARS)
}

/// Extracts clean, UTF-8-safe sentences from English, Markdown, and Thai text.
///
/// Splits on newline boundaries, Western terminators (`. `, `! `, `? `), full-width CJK
/// terminators (`。`, `！`, `？`), and Thai clause boundaries (double spaces or spaces
/// separating substantial Thai clauses), then bounds each sentence with [`truncate_chars`].
fn extract_sentences(text: &str) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();

    for raw_line in text.lines() {
        let line = raw_line.trim();
        if line.is_empty() || is_markdown_divider(line) {
            continue;
        }

        for segment in split_western_sentences(line) {
            for clause in split_thai_clauses(&segment) {
                let bounded = truncate_chars(&clause, MAX_SENTENCE_CHARS);
                let trimmed = bounded.trim();
                if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
                    out.push(trimmed.to_string());
                }
            }
        }
    }

    out
}

fn is_markdown_divider(line: &str) -> bool {
    line.len() >= 3 && line.chars().all(|c| matches!(c, '-' | '=' | '*' | '_' | ' '))
}

fn split_western_sentences(line: &str) -> Vec<String> {
    let chars: Vec<(usize, char)> = line.char_indices().collect();
    if chars.is_empty() {
        return Vec::new();
    }

    let mut segments = Vec::new();
    let mut seg_start = 0usize;

    for (pos, &(byte_idx, ch)) in chars.iter().enumerate() {
        let is_cjk_end = matches!(ch, '。' | '！' | '？');
        let is_ascii_end = matches!(ch, '.' | '!' | '?')
            && chars
                .get(pos + 1)
                .is_some_and(|&(_, next_ch)| next_ch.is_whitespace());
        let is_thai_section_end = matches!(ch, 'ฯ' | '๚')
            && chars
                .get(pos + 1)
                .is_some_and(|&(_, next_ch)| next_ch.is_whitespace());

        if is_cjk_end || is_ascii_end || is_thai_section_end {
            let end_byte = byte_idx + ch.len_utf8();
            let piece = line[seg_start..end_byte].trim();
            if !piece.is_empty() {
                segments.push(piece.to_string());
            }
            seg_start = end_byte;
        }
    }

    if seg_start < line.len() {
        let tail = line[seg_start..].trim();
        if !tail.is_empty() {
            segments.push(tail.to_string());
        }
    }

    segments
}

fn split_thai_clauses(segment: &str) -> Vec<String> {
    if !segment.chars().any(is_thai_char) {
        let collapsed = collapse_whitespace(segment);
        return if collapsed.is_empty() {
            Vec::new()
        } else {
            vec![collapsed]
        };
    }

    let chars: Vec<(usize, char)> = segment.char_indices().collect();
    let total_chars = chars.len();
    let mut clauses = Vec::new();
    let mut start_pos = 0usize;
    let mut i = 0usize;

    while i < total_chars {
        if chars[i].1.is_whitespace() {
            let ws_start = i;
            while i < total_chars && chars[i].1.is_whitespace() {
                i += 1;
            }
            let ws_len = i - ws_start;
            let prefix_chars = ws_start.saturating_sub(start_pos);
            let remaining_chars = total_chars.saturating_sub(i);

            let prev_is_thai = ws_start > start_pos && is_thai_char(chars[ws_start - 1].1);
            let next_is_thai = i < total_chars && is_thai_char(chars[i].1);

            let should_split = (ws_len >= 2 && prefix_chars >= 8 && remaining_chars >= 6)
                || (prev_is_thai && next_is_thai && prefix_chars >= 20 && remaining_chars >= 10);

            if should_split {
                let slice_start = chars[start_pos].0;
                let slice_end = chars[ws_start].0;
                let piece = collapse_whitespace(&segment[slice_start..slice_end]);
                if !piece.is_empty() {
                    clauses.push(piece);
                }
                start_pos = i;
            }
        } else {
            i += 1;
        }
    }

    if start_pos < total_chars {
        let slice_start = chars[start_pos].0;
        let tail = collapse_whitespace(&segment[slice_start..]);
        if !tail.is_empty() {
            clauses.push(tail);
        }
    }

    clauses
}

fn collapse_whitespace(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    let mut prev_ws = false;
    for ch in s.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                out.push(' ');
                prev_ws = true;
            }
        } else {
            out.push(ch);
            prev_ws = false;
        }
    }
    out
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn is_keyword_candidate(tok: &str) -> bool {
    let count = tok.chars().count();
    count >= 2 && !tok.chars().all(|c| c.is_ascii_digit())
}

fn node_keyword_set(node: &RaptorNode) -> HashSet<String> {
    if !node.keywords.is_empty() {
        return node.keywords.iter().cloned().collect();
    }
    tokenize(&node.title)
        .into_iter()
        .filter(|tok| is_keyword_candidate(tok))
        .collect()
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let inter = small.iter().filter(|kw| large.contains(*kw)).count();
    if inter == 0 {
        return 0.0;
    }
    let union = a.len() + b.len() - inter;
    (inter as f64) / (union as f64)
}

fn make_raptor_id(prefix: &str, material: &str) -> String {
    let digest = Sha256::digest(material.as_bytes());
    let hex_str = hex::encode(digest);
    format!("{prefix}-{}", &hex_str[..RAPTOR_ID_HEX_CHARS])
}

fn normalize_namespace(ns: &str) -> String {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn normalize_namespace_key(ns: &str) -> String {
    normalize_namespace(ns).to_lowercase()
}

fn is_broad_overview_query(query: &str) -> bool {
    let lower = query.to_lowercase();
    if BROAD_THAI_MARKERS.iter().any(|m| lower.contains(m)) {
        return true;
    }
    lower
        .split(|c: char| !c.is_alphanumeric() && c != '_' && c != '-')
        .any(|word| BROAD_ASCII_MARKERS.contains(&word))
}

fn has_only_broad_markers(query_terms: &[String]) -> bool {
    if query_terms.is_empty() {
        return true;
    }
    query_terms.iter().all(|term| {
        BROAD_ASCII_MARKERS.contains(&term.as_str())
            || BROAD_THAI_MARKERS.iter().any(|m| term.contains(m))
    })
}

fn build_node_search_text(node: &RaptorNode) -> String {
    if node.keywords.is_empty() {
        format!("{} {}", node.title, node.summary)
    } else {
        format!("{} {} {}", node.title, node.keywords.join(" "), node.summary)
    }
}

fn collect_node_tokens(node: &RaptorNode, node_text: &str) -> HashSet<String> {
    let mut set: HashSet<String> = tokenize(node_text).into_iter().collect();
    for kw in &node.keywords {
        let lower = kw.trim().to_lowercase();
        if !lower.is_empty() {
            set.insert(lower);
        }
    }
    set
}

fn collect_title_and_keyword_tokens(node: &RaptorNode) -> HashSet<String> {
    let mut set: HashSet<String> = tokenize(&node.title).into_iter().collect();
    for kw in &node.keywords {
        let lower = kw.trim().to_lowercase();
        if !lower.is_empty() {
            set.insert(lower);
        }
    }
    set
}

fn format_summary_context(hits: &[RaptorHit]) -> String {
    if hits.is_empty() {
        return String::new();
    }

    let mut out = String::new();
    let mut out_chars = 0usize;
    for hit in hits {
        let mut block = String::new();
        let _ = writeln!(
            block,
            "[#{} | {} | ns:{} | score:{:.3}] {}",
            hit.rank,
            hit.node.level.as_label(),
            hit.node.namespace,
            hit.score,
            hit.node.title
        );
        block.push_str(hit.node.summary.trim());
        if !hit.node.keywords.is_empty() {
            let _ = write!(block, "\nKeywords: {}", hit.node.keywords.join(", "));
        }

        let sep = if out.is_empty() { "" } else { "\n\n" };
        let sep_chars = sep.len();
        let next_chars = out_chars + sep_chars + block.chars().count();
        if next_chars <= SUMMARY_CONTEXT_MAX_CHARS {
            out.push_str(sep);
            out.push_str(&block);
            out_chars = next_chars;
        } else {
            let remaining = SUMMARY_CONTEXT_MAX_CHARS.saturating_sub(out_chars + sep_chars);
            if remaining >= 40 {
                out.push_str(sep);
                out.push_str(&truncate_chars(&block, remaining));
            }
            break;
        }
    }

    truncate_chars(&out, SUMMARY_CONTEXT_MAX_CHARS)
}

fn elapsed_millis_u64(started: Instant) -> u64 {
    u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Extracts Level-2 (`Cluster`) summaries from `tree` as deterministically sorted
/// `(cluster_title_or_id, sorted_unique_doc_ids)` pairs, optionally filtered
/// case-insensitively by `namespace`, for cross-checking against community supernodes.
pub fn raptor_cluster_bridge_hints(
    tree: &RaptorTree,
    namespace: Option<&str>,
) -> Vec<(String, Vec<String>)> {
    let ns_filter = namespace
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let mut hints: Vec<(String, Vec<String>)> = tree
        .nodes
        .iter()
        .filter(|node| node.level == RaptorLevel::Cluster)
        .filter(|node| {
            ns_filter
                .as_ref()
                .is_none_or(|target| normalize_namespace_key(&node.namespace) == *target)
        })
        .map(|node| {
            let label = match node.title.trim() {
                "" => node.id.trim().to_string(),
                title => title.to_string(),
            };
            let doc_ids: Vec<String> = node
                .source_doc_ids
                .iter()
                .map(|id| id.trim())
                .filter(|id| !id.is_empty())
                .map(String::from)
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            (label, doc_ids)
        })
        .collect();

    hints.sort();
    hints
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::BrainDocKind;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn make_doc(id: &str, namespace: &str, title: &str, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: title.to_string(),
            content: content.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "test".to_string(),
            source_path: None,
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            updated_at: "2026-12-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
            metadata: BTreeMap::new(),
        }
    }

    fn make_chunk(
        id: &str,
        doc_id: &str,
        namespace: &str,
        doc_title: &str,
        chunk_index: usize,
        total_chunks: usize,
        text: &str,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: doc_title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: namespace.to_string(),
            source: "test".to_string(),
            source_path: None,
            section: String::new(),
            chunk_index,
            total_chunks,
            text: text.to_string(),
            token_estimate: estimate_tokens(text),
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            content_hash: format!("chash-{id}"),
        }
    }

    #[test]
    fn test_build_raptor_tree_creates_level1_and_level2_within_namespaces() {
        let docs = vec![
            make_doc(
                "doc-rag-1",
                "engineering",
                "Hybrid RAG Retrieval Engine",
                "Hybrid RAG combines BM25F lexical search with dense vector cosine similarity. Reciprocal rank fusion merges both rankings deterministically. Token packing enforces strict context budgets.",
            ),
            make_doc(
                "doc-rag-2",
                "engineering",
                "Vector Quantization and Hashing",
                "Signed feature hashing builds 256-d embeddings offline for Hybrid RAG. Cosine similarity evaluates dense vector proximity without GPU hardware. BM25F complements vector recall.",
            ),
            make_doc(
                "doc-ops-1",
                "engineering",
                "Docker Deployment Hardening",
                "Docker containers run behind Nginx reverse proxies with strict TLS certificates. Automated systemd timers trigger encrypted snapshots. Firewall rules restrict SSH ingress.",
            ),
            make_doc(
                "doc-ops-2",
                "engineering",
                "VPS Backup and Nginx Operations",
                "Docker volumes sync nightly to encrypted offsite backups. Nginx rate limits protect public endpoints from bursts. TLS renewals run automatically via systemd.",
            ),
            make_doc(
                "doc-prod-1",
                "product",
                "Q4 Roadmap Goals",
                "Product roadmap prioritizes offline-first local AI workflows. Users want sub-second search over Markdown vaults. Privacy remains the primary differentiator.",
            ),
            make_doc(
                "doc-prod-2",
                "product",
                "Customer Onboarding Feedback",
                "Onboarding interviews highlight fast local search and zero cloud setup. Markdown import speed improved retention across beta teams.",
            ),
        ];

        let chunks = vec![
            make_chunk(
                "chk-1",
                "doc-rag-1",
                "engineering",
                "Hybrid RAG Retrieval Engine",
                0,
                2,
                "Hybrid RAG combines BM25F lexical search with dense vector cosine similarity. Reciprocal rank fusion merges both rankings deterministically.",
            ),
            make_chunk(
                "chk-2",
                "doc-rag-1",
                "engineering",
                "Hybrid RAG Retrieval Engine",
                1,
                2,
                "Token packing enforces strict context budgets. Prompt injection tags are sanitized before MCP output.",
            ),
            make_chunk(
                "chk-3",
                "doc-rag-2",
                "engineering",
                "Vector Quantization and Hashing",
                0,
                1,
                "Signed feature hashing builds 256-d embeddings offline for Hybrid RAG. Cosine similarity evaluates dense vector proximity without GPU hardware.",
            ),
            make_chunk(
                "chk-4",
                "doc-ops-1",
                "engineering",
                "Docker Deployment Hardening",
                0,
                1,
                "Docker containers run behind Nginx reverse proxies with strict TLS certificates. Automated systemd timers trigger encrypted snapshots.",
            ),
            make_chunk(
                "chk-5",
                "doc-ops-2",
                "engineering",
                "VPS Backup and Nginx Operations",
                0,
                1,
                "Docker volumes sync nightly to encrypted offsite backups. Nginx rate limits protect public endpoints from bursts.",
            ),
        ];

        // Note: product docs have no chunks and should cleanly fall back to `docs` content.
        let tree = build_raptor_tree(&docs, &chunks);
        let tree_again = build_raptor_tree(&docs, &chunks);

        assert_eq!(tree.version, 1);
        assert_eq!(tree.total_chunks_covered, chunks.len());
        assert_eq!(tree.level1_count, docs.len());
        assert!(
            tree.level2_count >= 3,
            "expected >= 2 topic clusters in engineering + 1 executive summary in product, got {}",
            tree.level2_count
        );
        assert_eq!(tree.nodes.len(), tree.level1_count + tree.level2_count);

        let l1_nodes: Vec<&RaptorNode> = tree
            .nodes
            .iter()
            .filter(|n| n.level == RaptorLevel::Document)
            .collect();
        let l2_nodes: Vec<&RaptorNode> = tree
            .nodes
            .iter()
            .filter(|n| n.level == RaptorLevel::Cluster)
            .collect();

        assert_eq!(l1_nodes.len(), docs.len());
        assert_eq!(l2_nodes.len(), tree.level2_count);

        for node in &l1_nodes {
            assert!(node.id.starts_with("rap1-"));
            assert_eq!(node.id.len(), 5 + RAPTOR_ID_HEX_CHARS);
            assert!(!node.summary.is_empty());
            assert!(node.summary.chars().count() <= LEVEL1_SUMMARY_MAX_CHARS);
            assert!(node.keywords.len() <= LEVEL1_TOP_KEYWORDS);
            assert_eq!(node.source_doc_ids.len(), 1);
            assert!(node.token_estimate > 0);
        }

        for node in &l2_nodes {
            assert!(node.id.starts_with("rap2-"));
            assert_eq!(node.id.len(), 5 + RAPTOR_ID_HEX_CHARS);
            assert!(!node.summary.is_empty());
            assert!(node.summary.chars().count() <= LEVEL2_SUMMARY_MAX_CHARS);
            assert!(node.keywords.len() <= LEVEL2_TOP_KEYWORDS);
            assert!(!node.child_ids.is_empty());
            assert!(!node.source_doc_ids.is_empty());
        }

        // Verify deterministic node IDs across rebuilds.
        let ids_a: Vec<&str> = tree.nodes.iter().map(|n| n.id.as_str()).collect();
        let ids_b: Vec<&str> = tree_again.nodes.iter().map(|n| n.id.as_str()).collect();
        assert_eq!(ids_a, ids_b);

        // Verify product namespace (<= 3 docs) produced exactly 1 executive Level-2 cluster.
        let product_clusters: Vec<&RaptorNode> = l2_nodes
            .iter()
            .copied()
            .filter(|n| n.namespace == "product")
            .collect();
        assert_eq!(product_clusters.len(), 1);
        assert_eq!(product_clusters[0].source_doc_ids.len(), 2);
    }

    #[test]
    fn test_raptor_tree_save_load_roundtrip_and_missing_returns_none() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");

        assert!(
            load_raptor_tree(&paths).expect("missing load").is_none(),
            "missing raptor_tree.json must return Ok(None)"
        );

        let docs = vec![make_doc(
            "doc-roundtrip",
            "default",
            "Roundtrip Architecture Note",
            "PanyaForge persists the RAPTOR summary pyramid atomically. Bounded reads guard memory usage.",
        )];
        let tree = build_raptor_tree(&docs, &[]);
        save_raptor_tree(&paths, &tree).expect("save_raptor_tree");
        assert!(raptor_tree_path(&paths).is_file());

        let loaded = load_raptor_tree(&paths)
            .expect("load_raptor_tree")
            .expect("expected Some(tree)");
        assert_eq!(loaded.version, tree.version);
        assert_eq!(loaded.level1_count, tree.level1_count);
        assert_eq!(loaded.level2_count, tree.level2_count);
        assert_eq!(loaded.total_chunks_covered, tree.total_chunks_covered);
        assert_eq!(loaded.nodes.len(), tree.nodes.len());
        assert_eq!(loaded.nodes[0].id, tree.nodes[0].id);
        assert_eq!(loaded.nodes[0].summary, tree.nodes[0].summary);
        assert_eq!(loaded.nodes[0].keywords, tree.nodes[0].keywords);
    }

    #[test]
    fn test_raptor_tree_summary_stats_missing_corrupt_and_populated() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");

        assert_eq!(raptor_tree_summary_stats(&paths), None);

        std::fs::write(raptor_tree_path(&paths), "{not valid json")
            .expect("write corrupt raptor_tree.json");
        assert_eq!(raptor_tree_summary_stats(&paths), None);

        let docs = vec![
            make_doc(
                "doc-stats-1",
                "engineering",
                "Hybrid Retrieval Overview",
                "BM25F lexical search combines with local hash vectors for offline retrieval.",
            ),
            make_doc(
                "doc-stats-2",
                "engineering",
                "RAPTOR Summary Pyramid",
                "Hierarchical document and cluster summaries accelerate broad architecture queries.",
            ),
        ];
        let chunks = vec![
            make_chunk(
                "chk-stats-1",
                "doc-stats-1",
                "engineering",
                "Hybrid Retrieval Overview",
                0,
                2,
                "BM25F lexical search ranks exact matches across document fields.",
            ),
            make_chunk(
                "chk-stats-2",
                "doc-stats-1",
                "engineering",
                "Hybrid Retrieval Overview",
                1,
                2,
                "Local 256-d signed hash vectors score semantic similarity offline.",
            ),
            make_chunk(
                "chk-stats-3",
                "doc-stats-2",
                "engineering",
                "RAPTOR Summary Pyramid",
                0,
                1,
                "Level-1 document summaries roll up into namespace-scoped Level-2 cluster nodes.",
            ),
        ];

        let tree = build_raptor_tree(&docs, &chunks);
        save_raptor_tree(&paths, &tree).expect("save_raptor_tree");

        assert_eq!(
            raptor_tree_summary_stats(&paths),
            Some((2, tree.level1_count + tree.level2_count, chunks.len()))
        );
        assert_eq!(raptor_tree_summary_stats(&paths), Some((2, 3, 3)));
    }

    #[test]
    fn test_query_raptor_tree_broad_summary_and_thai_extraction() {
        let long_thai = "สถาปัตยกรรมระบบค้นหาแบบไฮบริดของปัญญาฟอร์จทำงานแบบออฟไลน์ทั้งหมด ข้อมูลเอกสารภาษาไทยถูกแบ่งเป็นประโยคและจัดทำดัชนีอย่างแม่นยำ ระบบสรุปผลหลายระดับช่วยเร่งการค้นหาภาพรวมได้อย่างรวดเร็ว\n\
            ความปลอดภัยของโทเค็นแขกถูกบังคับใช้แบบปิดตายในทุกขอบเขต การเข้ารหัสและการจัดเก็บไฟล์แบบอะตอมมิกช่วยป้องกันข้อมูลเสียหาย";

        let docs = vec![
            make_doc(
                "doc-thai-arch",
                "thai-core",
                "สถาปัตยกรรมระบบค้นหาภาษาไทย",
                long_thai,
            ),
            make_doc(
                "doc-eng-arch",
                "thai-core",
                "System Architecture Overview",
                "The architecture unifies BM25F lexical indexing, 256-d hash vectors, and hierarchical RAPTOR summaries. Overview queries prioritize cluster-level synthesis for fast orientation.",
            ),
        ];

        let tree = build_raptor_tree(&docs, &[]);
        assert_eq!(tree.level1_count, 2);
        assert_eq!(tree.level2_count, 1);

        let thai_l1 = tree
            .nodes
            .iter()
            .find(|n| n.level == RaptorLevel::Document && n.source_doc_ids == ["doc-thai-arch"])
            .expect("thai Level-1 node");
        assert!(thai_l1.summary.contains("สถาปัตยกรรม"));
        assert!(thai_l1.summary.chars().count() <= LEVEL1_SUMMARY_MAX_CHARS);

        // Query in Thai for broad architecture overview.
        let thai_resp =
            query_raptor_tree_scoped(&tree, "ภาพรวมสถาปัตยกรรมระบบค้นหา", 5, None, None)
                .expect("thai query");
        assert!(!thai_resp.hits.is_empty());
        assert_eq!(thai_resp.total_nodes_searched, 3);
        assert!(!thai_resp.summary_context.is_empty());
        assert!(thai_resp.summary_context.chars().count() <= SUMMARY_CONTEXT_MAX_CHARS);
        assert!(
            thai_resp
                .hits
                .iter()
                .any(|h| h.node.level == RaptorLevel::Cluster),
            "expected Level-2 cluster node in broad Thai overview results"
        );

        // Query in English for broad summary overview; cluster node should rank #1 with 1.08x boost.
        let eng_resp =
            query_raptor_tree_scoped(&tree, "architecture overview summary", 5, None, None)
                .expect("english query");
        assert!(!eng_resp.hits.is_empty());
        assert_eq!(eng_resp.hits[0].rank, 1);
        assert_eq!(eng_resp.hits[0].node.level, RaptorLevel::Cluster);
    }

    #[test]
    fn test_query_raptor_tree_enforces_fail_closed_guest_scopes() {
        let docs = vec![
            make_doc(
                "doc-pub",
                "public",
                "Public API Guide",
                "Public API documentation explains authentication headers and search endpoints.",
            ),
            make_doc(
                "doc-sec",
                "secret-vault",
                "Internal Secret Vault Runbook",
                "Secret vault credentials and master recovery procedures for internal operators.",
            ),
        ];

        let tree = build_raptor_tree(&docs, &[]);
        let guest_scopes = vec!["public".to_string()];

        // Unfiltered guest query must only search and return allowed `public` nodes.
        let scoped = query_raptor_tree_scoped(
            &tree,
            "secret vault public api overview",
            10,
            None,
            Some(&guest_scopes),
        )
        .expect("scoped query");
        assert_eq!(scoped.total_nodes_searched, 2); // 1 L1 + 1 L2 in `public`
        assert!(!scoped.hits.is_empty());
        for hit in &scoped.hits {
            assert_eq!(hit.node.namespace, "public");
            assert!(!hit.node.source_doc_ids.iter().any(|id| id == "doc-sec"));
        }
        assert!(!scoped.summary_context.contains("secret-vault"));

        // Explicit request for forbidden namespace must fail closed with Err.
        let forbidden = query_raptor_tree_scoped(
            &tree,
            "secret vault",
            10,
            Some("secret-vault"),
            Some(&guest_scopes),
        );
        assert!(forbidden.is_err(), "cross-scope request must fail closed");

        // Empty guest scope list must also fail closed with Err.
        let empty_scopes: Vec<String> = Vec::new();
        let empty_res =
            query_raptor_tree_scoped(&tree, "public api", 10, None, Some(&empty_scopes));
        assert!(empty_res.is_err(), "empty guest allowlist must fail closed");
    }

    #[test]
    fn test_raptor_tree_empty_corpus_safe() {
        let tree = build_raptor_tree(&[], &[]);
        assert_eq!(tree.version, 1);
        assert_eq!(tree.total_chunks_covered, 0);
        assert_eq!(tree.level1_count, 0);
        assert_eq!(tree.level2_count, 0);
        assert!(tree.nodes.is_empty());

        let resp =
            query_raptor_tree_scoped(&tree, "overview summary", 10, None, None).expect("empty ok");
        assert!(resp.hits.is_empty());
        assert!(resp.summary_context.is_empty());
        assert_eq!(resp.total_nodes_searched, 0);
    }

    #[test]
    fn test_raptor_tree_never_mixes_namespaces_into_level2_clusters() {
        let shared_body = "Rust async Tokio runtime executes Hybrid RAG vector indexing and BM25F scoring deterministically. Memory consolidation runs offline with strict security boundaries.";

        let mut docs = Vec::new();
        for idx in 1..=5 {
            docs.push(make_doc(
                &format!("alpha-doc-{idx}"),
                "tenant-alpha",
                &format!("Shared Topic Note {idx}"),
                shared_body,
            ));
            docs.push(make_doc(
                &format!("beta-doc-{idx}"),
                "tenant-beta",
                &format!("Shared Topic Note {idx}"),
                shared_body,
            ));
        }

        let tree = build_raptor_tree(&docs, &[]);
        assert_eq!(tree.level1_count, 10);
        assert!(tree.level2_count >= 2);

        let l1_ns_by_id: HashMap<&str, &str> = tree
            .nodes
            .iter()
            .filter(|n| n.level == RaptorLevel::Document)
            .map(|n| (n.id.as_str(), n.namespace.as_str()))
            .collect();

        for cluster in tree
            .nodes
            .iter()
            .filter(|n| n.level == RaptorLevel::Cluster)
        {
            assert!(!cluster.child_ids.is_empty());
            for child_id in &cluster.child_ids {
                let child_ns = l1_ns_by_id
                    .get(child_id.as_str())
                    .copied()
                    .expect("cluster child must reference existing Level-1 node");
                assert_eq!(
                    child_ns, cluster.namespace,
                    "Level-2 cluster {} mixed child {} from namespace {}",
                    cluster.id, child_id, child_ns
                );
            }
            for doc_id in &cluster.source_doc_ids {
                if cluster.namespace == "tenant-alpha" {
                    assert!(doc_id.starts_with("alpha-doc-"));
                } else {
                    assert!(doc_id.starts_with("beta-doc-"));
                }
            }
        }

        let alpha_scope = vec!["tenant-alpha".to_string()];
        let resp = query_raptor_tree_scoped(
            &tree,
            "Rust Tokio Hybrid RAG overview",
            20,
            None,
            Some(&alpha_scope),
        )
        .expect("alpha scoped query");
        assert!(!resp.hits.is_empty());
        for hit in &resp.hits {
            assert_eq!(hit.node.namespace, "tenant-alpha");
            assert!(hit
                .node
                .source_doc_ids
                .iter()
                .all(|id| id.starts_with("alpha-doc-")));
        }
    }

    #[test]
    fn test_raptor_tree_scale_200_bilingual_chunks_bounded_and_queryable() {
        let eng_topics = [
            ("Compiler", "คอมไพเลอร์และตัวแปลภาษา"),
            ("Cryptography", "วิทยาการเข้ารหัสลับ"),
            ("Kubernetes", "ระบบจัดการคอนเทนเนอร์"),
            ("Telemetry", "ระบบตรวจวัดและมอนิเตอร์"),
            ("GraphRAG", "กราฟความรู้และการเชื่อมโยง"),
            ("WebAssembly", "รันไทม์เว็บแอสเซมบลี"),
            ("PostgreSQL", "ฐานข้อมูลเชิงสัมพันธ์"),
            ("Streaming", "ระบบสตรีมมิงข้อมูลแบบเรียลไทม์"),
            ("Quantization", "การบีบอัดน้ำหนักโมเดล"),
            ("Networking", "โปรโตคอลเครือข่ายและเราติ้ง"),
            ("Scheduler", "ตัวจัดตารางงานอัตโนมัติ"),
            ("Sandboxing", "การแยกสภาพแวดล้อมความปลอดภัย"),
            ("Caching", "ระบบแคชหน่วยความจำความเร็วสูง"),
            ("Parser", "ตัววิเคราะห์ไวยากรณ์เอกสาร"),
            ("Embeddings", "เวกเตอร์แทนความหมายข้อความ"),
            ("Consensus", "อัลกอริทึมฉันทามติแบบกระจาย"),
            ("Compression", "การบีบอัดไฟล์และดัชนี"),
            ("Benchmarking", "การทดสอบประสิทธิภาพระบบ"),
            ("AuditTrail", "บันทึกตรวจสอบย้อนหลัง"),
            ("Federation", "การเชื่อมต่อคลังข้อมูลข้ามโหนด"),
        ];
        let ops_topics = [
            ("Backup", "การสำรองข้อมูลและการกู้คืน"),
            ("Firewall", "กำแพงไฟและการควบคุมการเข้าถึง"),
            ("Certificates", "ใบรับรองความปลอดภัยและคีย์"),
            ("Failover", "การสลับโหนดเมื่อระบบขัดข้อง"),
            ("Observability", "การติดตามสถานะเซิร์ฟเวอร์"),
        ];

        let mut docs = Vec::with_capacity(50);
        let mut chunks = Vec::with_capacity(200);

        for (topic_idx, &(en_topic, th_topic)) in eng_topics.iter().enumerate() {
            for variant in 0..2 {
                let doc_num = topic_idx * 2 + variant;
                let doc_id = format!("scale-eng-doc-{doc_num:03}");
                let title = format!("{en_topic} Architecture {variant} — {th_topic}");
                let mut doc_body = String::new();
                for chunk_idx in 0..4 {
                    let chunk_text = format!(
                        "# {en_topic} Section {chunk_idx}\n\
                         {en_topic} subsystem {variant} optimizes local indexing and summary ranking step {chunk_idx}. \
                         ภาพรวมสถาปัตยกรรม{th_topic}รุ่นที่ {variant} ช่วยประมวลผลเอกสารสองภาษาในส่วนที่ {chunk_idx} อย่างแม่นยำและปลอดภัย"
                    );
                    if !doc_body.is_empty() {
                        doc_body.push('\n');
                    }
                    doc_body.push_str(&chunk_text);
                    chunks.push(make_chunk(
                        &format!("scale-eng-chk-{doc_num:03}-{chunk_idx}"),
                        &doc_id,
                        "eng-th",
                        &title,
                        chunk_idx,
                        4,
                        &chunk_text,
                    ));
                }
                docs.push(make_doc(&doc_id, "eng-th", &title, &doc_body));
            }
        }

        for (topic_idx, &(en_topic, th_topic)) in ops_topics.iter().enumerate() {
            for variant in 0..2 {
                let doc_num = topic_idx * 2 + variant;
                let doc_id = format!("scale-ops-doc-{doc_num:03}");
                let title = format!("{en_topic} Runbook {variant} — {th_topic}");
                let mut doc_body = String::new();
                for chunk_idx in 0..4 {
                    let chunk_text = format!(
                        "# {en_topic} Procedure {chunk_idx}\n\
                         {en_topic} runbook {variant} verifies encrypted snapshots and health checks at stage {chunk_idx}. \
                         คู่มือปฏิบัติการ{th_topic}ชุดที่ {variant} ตรวจสอบความพร้อมของคลังข้อมูลในขั้นตอนที่ {chunk_idx} แบบอัตโนมัติ"
                    );
                    if !doc_body.is_empty() {
                        doc_body.push('\n');
                    }
                    doc_body.push_str(&chunk_text);
                    chunks.push(make_chunk(
                        &format!("scale-ops-chk-{doc_num:03}-{chunk_idx}"),
                        &doc_id,
                        "ops-th",
                        &title,
                        chunk_idx,
                        4,
                        &chunk_text,
                    ));
                }
                docs.push(make_doc(&doc_id, "ops-th", &title, &doc_body));
            }
        }

        assert_eq!(docs.len(), 50);
        assert_eq!(chunks.len(), 200);

        let tree_a = build_raptor_tree(&docs, &chunks);
        let tree_b = build_raptor_tree(&docs, &chunks);

        assert_eq!(tree_a.version, RAPTOR_TREE_VERSION);
        assert_eq!(tree_a.total_chunks_covered, 200);
        assert_eq!(tree_a.level1_count, 50);
        assert!(tree_a.level2_count >= 2);
        assert_eq!(tree_a.nodes.len(), tree_a.level1_count + tree_a.level2_count);

        // Verify deterministic tree construction across rebuilds.
        assert_eq!(tree_a.level1_count, tree_b.level1_count);
        assert_eq!(tree_a.level2_count, tree_b.level2_count);
        assert_eq!(tree_a.nodes.len(), tree_b.nodes.len());
        for (na, nb) in tree_a.nodes.iter().zip(tree_b.nodes.iter()) {
            assert_eq!(na.id, nb.id);
            assert_eq!(na.level, nb.level);
            assert_eq!(na.namespace, nb.namespace);
            assert_eq!(na.title, nb.title);
            assert_eq!(na.summary, nb.summary);
            assert_eq!(na.keywords, nb.keywords);
            assert_eq!(na.child_ids, nb.child_ids);
            assert_eq!(na.source_doc_ids, nb.source_doc_ids);
        }

        // Verify Level-1 validity and collect namespace index.
        let mut l1_ns_by_id: HashMap<&str, &str> = HashMap::new();
        for node in tree_a
            .nodes
            .iter()
            .filter(|n| n.level == RaptorLevel::Document)
        {
            assert!(node.id.starts_with("rap1-"));
            assert!(!node.summary.is_empty());
            assert!(node.summary.chars().count() <= LEVEL1_SUMMARY_MAX_CHARS);
            assert!(node.keywords.len() <= LEVEL1_TOP_KEYWORDS);
            assert_eq!(node.child_ids.len(), 4);
            assert_eq!(node.source_doc_ids.len(), 1);
            assert!(node.token_estimate > 0);
            l1_ns_by_id.insert(node.id.as_str(), node.namespace.as_str());
        }
        assert_eq!(l1_ns_by_id.len(), 50);

        // Verify bounded per-namespace Level-2 cluster counts, isolation, and complete L1 coverage.
        let mut l2_counts_by_ns: BTreeMap<&str, usize> = BTreeMap::new();
        let mut covered_l1_ids: HashSet<&str> = HashSet::new();
        for cluster in tree_a
            .nodes
            .iter()
            .filter(|n| n.level == RaptorLevel::Cluster)
        {
            assert!(cluster.id.starts_with("rap2-"));
            assert!(!cluster.summary.is_empty());
            assert!(cluster.summary.chars().count() <= LEVEL2_SUMMARY_MAX_CHARS);
            assert!(cluster.keywords.len() <= LEVEL2_TOP_KEYWORDS);
            assert!(!cluster.child_ids.is_empty());
            assert!(!cluster.source_doc_ids.is_empty());
            assert!(cluster.token_estimate > 0);
            *l2_counts_by_ns
                .entry(cluster.namespace.as_str())
                .or_insert(0) += 1;

            for child_id in &cluster.child_ids {
                let child_ns = l1_ns_by_id
                    .get(child_id.as_str())
                    .copied()
                    .expect("L2 child must reference an existing L1 node");
                assert_eq!(child_ns, cluster.namespace);
                assert!(
                    covered_l1_ids.insert(child_id.as_str()),
                    "each L1 node must belong to exactly one L2 cluster"
                );
            }
        }
        assert_eq!(covered_l1_ids.len(), 50);
        assert_eq!(l2_counts_by_ns.len(), 2);
        for (&ns, &count) in &l2_counts_by_ns {
            assert!(
                (1..=LEVEL2_MAX_CLUSTERS_PER_NAMESPACE).contains(&count),
                "namespace {ns} cluster count {count} out of bounds 1..={LEVEL2_MAX_CLUSTERS_PER_NAMESPACE}"
            );
        }

        // Verify deterministic, scoped bilingual querying for broad overview and targeted queries.
        let eng_scope = ["eng-th".to_string()];
        let eng_resp_a = query_raptor_tree_scoped(
            &tree_a,
            "ภาพรวม architecture GraphRAG กราฟความรู้",
            8,
            None,
            Some(eng_scope.as_slice()),
        )
        .expect("eng-th scoped query A");
        let eng_resp_b = query_raptor_tree_scoped(
            &tree_b,
            "ภาพรวม architecture GraphRAG กราฟความรู้",
            8,
            None,
            Some(eng_scope.as_slice()),
        )
        .expect("eng-th scoped query B");

        assert!(!eng_resp_a.hits.is_empty());
        assert!(eng_resp_a.hits.len() <= 8);
        assert!(!eng_resp_a.summary_context.is_empty());
        assert!(eng_resp_a.summary_context.chars().count() <= SUMMARY_CONTEXT_MAX_CHARS);
        assert!(eng_resp_a
            .hits
            .iter()
            .all(|h| h.node.namespace == "eng-th"));
        assert!(
            eng_resp_a
                .hits
                .iter()
                .any(|h| h.node.level == RaptorLevel::Cluster),
            "expected at least one L2 cluster node for broad bilingual overview query"
        );
        assert_eq!(eng_resp_a.hits.len(), eng_resp_b.hits.len());
        assert_eq!(eng_resp_a.summary_context, eng_resp_b.summary_context);
        for (ha, hb) in eng_resp_a.hits.iter().zip(eng_resp_b.hits.iter()) {
            assert_eq!(ha.rank, hb.rank);
            assert_eq!(ha.node.id, hb.node.id);
            assert_eq!(ha.score.to_bits(), hb.score.to_bits());
            assert_eq!(ha.matched_terms, hb.matched_terms);
        }

        let ops_scope = ["ops-th".to_string()];
        let ops_resp_a = query_raptor_tree_scoped(
            &tree_a,
            "Backup การสำรองข้อมูล snapshots",
            5,
            Some("ops-th"),
            Some(ops_scope.as_slice()),
        )
        .expect("ops-th scoped query A");
        let ops_resp_b = query_raptor_tree_scoped(
            &tree_b,
            "Backup การสำรองข้อมูล snapshots",
            5,
            Some("ops-th"),
            Some(ops_scope.as_slice()),
        )
        .expect("ops-th scoped query B");

        assert!(!ops_resp_a.hits.is_empty());
        assert!(ops_resp_a.hits.len() <= 5);
        assert!(ops_resp_a
            .hits
            .iter()
            .all(|h| h.node.namespace == "ops-th"));
        assert_eq!(ops_resp_a.hits.len(), ops_resp_b.hits.len());
        for (ha, hb) in ops_resp_a.hits.iter().zip(ops_resp_b.hits.iter()) {
            assert_eq!(ha.rank, hb.rank);
            assert_eq!(ha.node.id, hb.node.id);
            assert_eq!(ha.score.to_bits(), hb.score.to_bits());
            assert_eq!(ha.matched_terms, hb.matched_terms);
        }

        // Cross-namespace request must fail closed.
        let cross_scope = query_raptor_tree_scoped(
            &tree_a,
            "Backup snapshots",
            5,
            Some("ops-th"),
            Some(eng_scope.as_slice()),
        );
        assert!(cross_scope.is_err());
    }

    #[test]
    fn test_raptor_cluster_bridge_hints_filtering_and_sorting() {
        let make_node =
            |id: &str, level: RaptorLevel, namespace: &str, title: &str, docs: &[&str]| {
                RaptorNode {
                    id: id.to_string(),
                    level,
                    namespace: namespace.to_string(),
                    title: title.to_string(),
                    summary: String::new(),
                    keywords: Vec::new(),
                    child_ids: Vec::new(),
                    source_doc_ids: docs.iter().map(|s| (*s).to_string()).collect(),
                    token_estimate: 0,
                    created_at: "2026-12-27T00:00:00Z".to_string(),
                }
            };

        let nodes = vec![
            make_node("rap0-1", RaptorLevel::Leaf, "engineering", "Leaf Node", &["doc-x"]),
            make_node("rap1-1", RaptorLevel::Document, "engineering", "Doc Node", &["doc-y"]),
            make_node(
                "rap2-fallback",
                RaptorLevel::Cluster,
                "engineering",
                "   ",
                &["doc-d", "doc-c", "doc-d"],
            ),
            make_node(
                "rap2-zeta",
                RaptorLevel::Cluster,
                "Engineering",
                "Zeta Cluster",
                &["doc-b", "doc-a", "doc-b", ""],
            ),
            make_node(
                "rap2-alpha",
                RaptorLevel::Cluster,
                "product",
                "Alpha Product",
                &["doc-p2", "doc-p1"],
            ),
        ];

        let tree = RaptorTree {
            version: RAPTOR_TREE_VERSION,
            built_at: "2026-12-27T00:00:00Z".to_string(),
            total_chunks_covered: 0,
            level1_count: 1,
            level2_count: 3,
            nodes,
        };
        let mut reversed_tree = tree.clone();
        reversed_tree.nodes.reverse();

        let expected_all = vec![
            (
                "Alpha Product".to_string(),
                vec!["doc-p1".to_string(), "doc-p2".to_string()],
            ),
            (
                "Zeta Cluster".to_string(),
                vec!["doc-a".to_string(), "doc-b".to_string()],
            ),
            (
                "rap2-fallback".to_string(),
                vec!["doc-c".to_string(), "doc-d".to_string()],
            ),
        ];
        assert_eq!(raptor_cluster_bridge_hints(&tree, None), expected_all);
        assert_eq!(
            raptor_cluster_bridge_hints(&reversed_tree, None),
            expected_all
        );

        let expected_eng = vec![
            (
                "Zeta Cluster".to_string(),
                vec!["doc-a".to_string(), "doc-b".to_string()],
            ),
            (
                "rap2-fallback".to_string(),
                vec!["doc-c".to_string(), "doc-d".to_string()],
            ),
        ];
        assert_eq!(
            raptor_cluster_bridge_hints(&tree, Some("ENGINEERING")),
            expected_eng
        );
        assert_eq!(
            raptor_cluster_bridge_hints(&reversed_tree, Some("  engineering ")),
            expected_eng
        );

        assert_eq!(
            raptor_cluster_bridge_hints(&tree, Some("Product")),
            vec![(
                "Alpha Product".to_string(),
                vec!["doc-p1".to_string(), "doc-p2".to_string()],
            )]
        );
        assert!(raptor_cluster_bridge_hints(&tree, Some("unknown")).is_empty());
    }
}
