//! Hybrid RAG engine for the PanyaForge Second Brain.
//!
//! Coordinates BM25F lexical indexing ([`bm25`]), deterministic local / OpenAI-compatible
//! dense vector indexing ([`vector`]), Thai/English/code tokenization ([`tokenizer`]),
//! hybrid RRF + MMR retrieval ([`retriever`]), late-interaction reranking ([`reranker`]),
//! multi-hop agentic planning ([`planner`]), hierarchical RAPTOR tree indexing ([`raptor`]),
//! and token-budgeted context packing ([`packer`]).

pub mod abstention_calibrator;
pub mod bm25;
pub mod budget;
pub mod claim_grounder;
pub mod crosslingual;
pub mod glossary_expand;
pub mod packer;
pub mod planner;
pub mod prospective;
pub mod prospective_types;
pub mod query_router;
pub mod raptor;
pub mod reranker;
pub mod retriever;
pub mod score_fusion;
pub mod sufficiency;
pub mod thai_morph;
pub mod tokenizer;
pub mod vector;
pub mod verifier;
pub mod wave2_ppr;

pub use budget::{
    clear_stratified_session_cache, collect_stratum0_items,
    evict_memory_ids_from_stratified_sessions, pack_adaptive_budget_scoped,
    pack_stratified_budget_scoped, pack_stratified_budget_with_session_scoped,
    recommended_strata_weights, BudgetPackRequest, BudgetPackedResult, StratifiedBudgetRequest,
    StratifiedBudgetResult, StratumAllocation,
};
pub use crosslingual::{
    concept_lexicon_count, crosslingual_overlap_score, detect_local_embedding_providers,
    expand_bilingual_query_terms, extract_crosslingual_concept_tags, LocalEmbeddingProvider,
};
pub use packer::{
    common_prefix_bytes, format_anthropic_cached_system_blocks, pack_stratified_context,
    HotDeltaItem, StratifiedPackConfig, StratifiedPackedContext, Stratum0Item, WorkingMemoryEntry,
    WorkingMemorySession, KV_CACHE_BOUNDARY_MARKER,
};
pub use planner::{
    decompose_query, extract_prf_bridge_terms, retrieve_agentic_multihop, AgenticRagRequest,
    AgenticRagResponse, HopTrace, SubQuery,
};
pub use prospective::predict_next_context_scoped;
pub use prospective_types::{
    EvidenceSufficiencyReport, ProspectiveCodeBlastHint, ProspectiveContextRequest,
    ProspectiveContextResponse, ProspectiveDecisionWarning, ProspectiveWorkflowHint,
    Wave2PprConfig, Wave2PprRequest, Wave2PprResponse, DEFAULT_PROSPECTIVE_TOP_K,
    MAX_ACTIVE_FILE_BYTES, MAX_PROSPECTIVE_QUERY_BYTES, MAX_PROSPECTIVE_TOP_K,
};
pub use raptor::{
    build_and_save_raptor_tree, build_raptor_tree, load_raptor_tree, query_raptor_tree_scoped,
    raptor_tree_path, save_raptor_tree, RaptorHit, RaptorLevel, RaptorNode, RaptorQueryResponse,
    RaptorTree,
};
pub use reranker::{
    maxsim_token_score, proximity_span_score, rerank_hits_maxsim, RerankConfig, RerankResult,
    RerankSignal,
};
pub use retriever::{calibrate_retrieval_evidence, QueryIntent};
pub use sufficiency::{
    assess_evidence_sufficiency, extract_missing_bridge_terms, extract_query_facets,
};
pub use verifier::{
    extract_inline_citations, split_atomic_claims, verify_answer_against_passages,
    verify_answer_scoped, ClaimStatus, ClaimVerification, EvidencePassage, VerificationReport,
    VerifyAnswerRequest,
};
pub use wave2_ppr::{query_wave2_hippo, query_wave2_hippo_scoped};

use crate::brain::types::{
    BrainChunk, EmbeddingConfig, GraphQueryRequest, KnowledgeGraphSnapshot, RagHit, RagIndexStats,
    RagQueryRequest, RagQueryResponse, RetrievalMode,
};
use crate::config::{atomic_write, StorePaths};
use anyhow::{Context, Result};
use bm25::Bm25Index;
use chrono::Utc;
use std::collections::{hash_map::Entry, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;
use std::time::Instant;
use vector::VectorIndex;

const DEFAULT_LOCAL_EMBEDDING_DIM: usize = 256;

/// Returns the canonical on-disk JSON path for the persisted RAG index statistics.
pub fn rag_stats_path(paths: &StorePaths) -> PathBuf {
    paths.rag.join("stats.json")
}

/// Loads the latest persisted [`RagIndexStats`] from `paths.rag/stats.json`.
///
/// Returns `None` if the file does not exist or cannot be parsed.
pub fn load_stats(paths: &StorePaths) -> Option<RagIndexStats> {
    let raw = fs::read_to_string(rag_stats_path(paths)).ok()?;
    serde_json::from_str(&raw).ok()
}

/// Loads all Second Brain chunks, builds the BM25F and vector indexes using the
/// effective persisted embedding configuration (`embedding_config.json` -> existing
/// `vectors.json` metadata -> `PANYAFORGE_EMBEDDING_*` env -> `local_hash` 256d),
/// and persists both indexes along with `stats.json` atomically.
///
/// When the effective configuration is `openai_compat`, re-indexes strictly via the
/// configured remote endpoint and returns an error WITHOUT clobbering existing
/// `vectors.json` / `stats.json` if the endpoint is unreachable or misconfigured.
pub fn index_brain(paths: &StorePaths) -> Result<RagIndexStats> {
    let existing_vector = VectorIndex::load(paths)?;
    let cfg = vector::resolve_effective_embedding_config_checked(paths, existing_vector.as_ref())?;
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    if cfg.provider.eq_ignore_ascii_case("openai_compat") {
        let started = Instant::now();
        let vector = VectorIndex::build_openai_compat_blocking(&chunks, &cfg)?;
        let bm25 = Bm25Index::build(&chunks);
        let persisted_cfg = EmbeddingConfig {
            provider: vector.provider().to_string(),
            dim: vector.dim(),
            endpoint_url: vector.endpoint_url().map(str::to_string),
            model: vector.model().map(str::to_string),
            api_key_env: vector.api_key_env().map(str::to_string),
        };
        let stats = persist_indexes_and_stats(paths, &bm25, &vector, started)?;
        vector::save_embedding_config(paths, &persisted_cfg)?;
        return Ok(stats);
    }

    let started = Instant::now();
    let bm25 = Bm25Index::build(&chunks);
    let vector = VectorIndex::build_local(&chunks, cfg.dim);
    persist_indexes_and_stats(paths, &bm25, &vector, started)
}

/// Loads all Second Brain chunks, builds the BM25F index and a vector index configured
/// by `cfg` (`local_hash` or strict `openai_compat` when `endpoint_url` is set), and
/// persists both indexes, `stats.json`, and `embedding_config.json` atomically.
pub async fn index_brain_with_config(
    paths: &StorePaths,
    cfg: &EmbeddingConfig,
) -> Result<RagIndexStats> {
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    index_chunks_with_config(paths, &chunks, cfg).await
}

/// Queries the Second Brain Hybrid RAG store.
///
/// Loads chunks together with the persisted BM25F and vector indexes. If either
/// index has not been built yet (or is empty) while chunks exist, builds and saves
/// the missing index(es) and `stats.json` automatically on demand before running
/// [`retriever::retrieve_hybrid`].
pub fn query_rag(paths: &StorePaths, req: &RagQueryRequest) -> Result<RagQueryResponse> {
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    query_rag_with_chunks(paths, &chunks, req)
}

/// Queries the Second Brain Hybrid RAG store with automatic query intent
/// classification and adaptive RRF `alpha` / recency tuning.
///
/// Loads chunks together with the persisted BM25F and vector indexes. If either
/// index has not been built yet (or is empty) while chunks exist, builds and saves
/// the missing index(es) and `stats.json` automatically on demand before running
/// [`retriever::retrieve_adaptive`].
pub fn query_rag_adaptive(
    paths: &StorePaths,
    req: &RagQueryRequest,
) -> Result<(RagQueryResponse, retriever::QueryIntent)> {
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    if chunks.is_empty() {
        let bm25 = Bm25Index::default();
        let vectors = VectorIndex::default();
        return Ok(retriever::retrieve_adaptive(&chunks, &bm25, &vectors, req));
    }

    let (bm25, vectors) = load_or_build_indexes(paths, &chunks)?;
    let query_vec = vector::resolve_query_vector(paths, &vectors, &req.query, req.mode)?;
    Ok(retriever::retrieve_adaptive_with_query_vector(
        &chunks,
        &bm25,
        &vectors,
        query_vec.as_deref(),
        req,
    ))
}

/// Finds up to `top_k` (clamped to `1..=50`) chunks semantically similar to `chunk_id`
/// with cosine similarity at least `min_similarity`.
///
/// Loads chunks together with the persisted vector index, building and saving a local
/// vector index on demand only when no index exists on disk yet. Never overwrites an
/// existing non-empty or `openai_compat` `vectors.json` on a read.
pub fn similar_chunks(
    paths: &StorePaths,
    chunk_id: &str,
    top_k: usize,
    min_similarity: f64,
) -> Result<Vec<(BrainChunk, f64)>> {
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    if chunks.is_empty() {
        return Ok(Vec::new());
    }
    if chunks
        .iter()
        .find(|chunk| chunk.id == chunk_id)
        .is_some_and(retriever::is_quarantined_skill_chunk)
    {
        return Ok(Vec::new());
    }

    let vectors = match VectorIndex::load(paths)? {
        Some(idx) if !idx.is_empty() => idx,
        Some(idx) if idx.is_openai_compat() => return Ok(Vec::new()),
        _ => {
            let idx = VectorIndex::build_local(&chunks, DEFAULT_LOCAL_EMBEDDING_DIM);
            idx.save(paths)?;
            idx
        }
    };

    let effective_top_k = top_k.clamp(1, 50);
    let search_k = if chunks.iter().any(retriever::is_quarantined_skill_chunk) {
        vectors.len().max(effective_top_k)
    } else {
        effective_top_k
    };
    let matches = vectors.similar_chunks(chunk_id, search_k, min_similarity);
    if matches.is_empty() {
        return Ok(Vec::new());
    }

    let mut chunks_by_id: HashMap<String, BrainChunk> = chunks
        .into_iter()
        .filter(|chunk| !retriever::is_quarantined_skill_chunk(chunk))
        .map(|chunk| (chunk.id.clone(), chunk))
        .collect();

    Ok(matches
        .into_iter()
        .filter_map(|(id, score)| chunks_by_id.remove(&id).map(|chunk| (chunk, score)))
        .take(effective_top_k)
        .collect())
}

/// Queries the Second Brain Hybrid RAG (or GraphRAG) store while enforcing
/// fail-closed namespace scope narrowing for Scoped Guest Tokens.
///
/// - Rejects any explicit `req.namespace` outside `allowed_scopes` with `Err`.
/// - When `req.mode` is [`RetrievalMode::GraphLocal`], [`RetrievalMode::GraphGlobal`],
///   or [`RetrievalMode::GraphHybrid`], delegates to
///   [`crate::graphrag::search::query_graph_scoped`] and converts the scoped
///   graph response into a [`RagQueryResponse`].
/// - Otherwise loads or builds the BM25F and vector indexes cleanly on demand
///   and enforces `allowed_scopes` via [`retriever::retrieve_scoped`].
pub fn query_rag_scoped(
    paths: &StorePaths,
    req: &RagQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<RagQueryResponse> {
    validate_requested_namespace(req.namespace.as_deref(), allowed_scopes)?;
    let chunks = crate::brain::ingest::load_chunks(paths)?;

    if let Some(graph_mode) = graph_mode_str(req.mode) {
        return query_graph_as_rag_scoped(paths, &chunks, req, graph_mode, allowed_scopes);
    }

    if chunks.is_empty() || !has_accessible_chunks(&chunks, allowed_scopes) {
        let bm25 = Bm25Index::default();
        let vectors = VectorIndex::default();
        return retriever::retrieve_scoped(req, &chunks, &bm25, &vectors, allowed_scopes);
    }

    let (bm25, vectors) =
        load_or_build_indexes_with_persist(paths, &chunks, allowed_scopes.is_none())?;
    let query_vec = vector::resolve_query_vector(paths, &vectors, &req.query, req.mode)?;
    retriever::retrieve_scoped_with_query_vector(
        req,
        &chunks,
        &bm25,
        &vectors,
        query_vec.as_deref(),
        allowed_scopes,
    )
}

/// Adaptive-intent variant of [`query_rag_scoped`] with automatic query intent
/// classification and the same fail-closed namespace scope guard.
///
/// - Rejects any explicit `req.namespace` outside `allowed_scopes` with `Err`.
/// - Classifies `req.query` via [`retriever::classify_query_intent`].
/// - Supports [`RetrievalMode::GraphLocal`], [`RetrievalMode::GraphGlobal`],
///   and [`RetrievalMode::GraphHybrid`] via
///   [`crate::graphrag::search::query_graph_scoped`], and delegates non-graph
///   modes to [`retriever::retrieve_adaptive_scoped`].
pub fn query_rag_adaptive_scoped(
    paths: &StorePaths,
    req: &RagQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<(RagQueryResponse, QueryIntent)> {
    validate_requested_namespace(req.namespace.as_deref(), allowed_scopes)?;
    let intent = retriever::classify_query_intent(&req.query);
    let chunks = crate::brain::ingest::load_chunks(paths)?;

    if let Some(graph_mode) = graph_mode_str(req.mode) {
        let resp = query_graph_as_rag_scoped(paths, &chunks, req, graph_mode, allowed_scopes)?;
        return Ok((resp, intent));
    }

    if chunks.is_empty() || !has_accessible_chunks(&chunks, allowed_scopes) {
        let bm25 = Bm25Index::default();
        let vectors = VectorIndex::default();
        let resp =
            retriever::retrieve_adaptive_scoped(req, &chunks, &bm25, &vectors, allowed_scopes)?;
        return Ok((resp, intent));
    }

    let (bm25, vectors) =
        load_or_build_indexes_with_persist(paths, &chunks, allowed_scopes.is_none())?;
    let query_vec = vector::resolve_query_vector(paths, &vectors, &req.query, req.mode)?;
    let resp = retriever::retrieve_adaptive_scoped_with_query_vector(
        req,
        &chunks,
        &bm25,
        &vectors,
        query_vec.as_deref(),
        allowed_scopes,
    )?;
    Ok((resp, intent))
}

/// Finds up to `top_k` (clamped to `1..=50`) chunks semantically similar to
/// `chunk_id` with cosine similarity at least `min_similarity`, enforcing
/// fail-closed namespace isolation when `allowed_scopes` is `Some`.
///
/// - When `allowed_scopes` is `Some(scopes)`, verifies that `chunk_id` itself
///   exists in the corpus and belongs to `scopes` (failing closed with `Err` if
///   missing or unauthorized), and filters every returned similar chunk strictly
///   to `scopes` before truncating to `top_k`.
/// - Returns ranked [`RagHit`] entries (`rank` 1..=N, `citation_id` `"[1]"`..).
pub fn similar_chunks_scoped(
    paths: &StorePaths,
    chunk_id: &str,
    top_k: usize,
    min_similarity: f64,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<RagHit>> {
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    let source_chunk = chunks.iter().find(|chunk| chunk.id == chunk_id);

    if let Some(scopes) = allowed_scopes {
        let Some(source) = source_chunk else {
            anyhow::bail!("chunk '{chunk_id}' is not accessible in allowed token scopes");
        };
        if !retriever::chunk_allowed_in_scopes(source, scopes)
            || retriever::is_quarantined_skill_chunk(source)
        {
            anyhow::bail!("chunk '{chunk_id}' is not accessible in allowed token scopes");
        }
    } else if chunks.is_empty()
        || source_chunk.is_none()
        || source_chunk.is_some_and(retriever::is_quarantined_skill_chunk)
    {
        return Ok(Vec::new());
    }

    let vectors = match VectorIndex::load(paths)? {
        Some(idx) if !idx.is_empty() => {
            if idx.vector_for(chunk_id).is_none() {
                return Ok(Vec::new());
            }
            idx
        }
        Some(idx) if idx.is_openai_compat() => return Ok(Vec::new()),
        _ => {
            let idx = VectorIndex::build_local(&chunks, DEFAULT_LOCAL_EMBEDDING_DIM);
            if allowed_scopes.is_none() {
                idx.save(paths)?;
            }
            idx
        }
    };

    let effective_top_k = top_k.clamp(1, 50);
    let search_k = if allowed_scopes.is_some()
        || chunks.iter().any(retriever::is_quarantined_skill_chunk)
    {
        vectors.len().max(effective_top_k)
    } else {
        effective_top_k
    };

    let matches = vectors.similar_chunks(chunk_id, search_k, min_similarity);
    if matches.is_empty() {
        return Ok(Vec::new());
    }

    let mut chunks_by_id: HashMap<String, BrainChunk> = chunks
        .into_iter()
        .filter(|chunk| {
            !retriever::is_quarantined_skill_chunk(chunk)
                && match allowed_scopes {
                    Some(scopes) => retriever::chunk_allowed_in_scopes(chunk, scopes),
                    None => true,
                }
        })
        .map(|chunk| (chunk.id.clone(), chunk))
        .collect();

    let hits = matches
        .into_iter()
        .filter_map(|(id, score)| chunks_by_id.remove(&id).map(|chunk| (chunk, score)))
        .take(effective_top_k)
        .enumerate()
        .map(|(idx, (chunk, score))| {
            let rank = idx + 1;
            RagHit {
                rank,
                chunk,
                score,
                bm25_score: 0.0,
                vector_score: score,
                graph_score: 0.0,
                citation_id: format!("[{rank}]"),
                matched_terms: Vec::new(),
            }
        })
        .collect();

    Ok(hits)
}

/// Queries the Second Brain Hybrid RAG store with fail-closed namespace scope
/// enforcement and applies late-interaction MaxSim + proximity span reranking
/// over a widened first-stage candidate pool.
pub fn query_rag_reranked_scoped(
    paths: &StorePaths,
    req: &RagQueryRequest,
    rerank_cfg: &RerankConfig,
    allowed_scopes: Option<&[String]>,
) -> Result<RerankResult> {
    let mut widened = req.clone();
    widened.top_k = req
        .top_k
        .max(rerank_cfg.top_k)
        .saturating_mul(3)
        .clamp(10, 60);
    let resp = query_rag_scoped(paths, &widened, allowed_scopes)?;
    Ok(reranker::rerank_hits_maxsim(
        &req.query,
        &resp.hits,
        rerank_cfg,
    ))
}

/// Executes multi-hop agentic RAG query decomposition, pseudo-relevance feedback
/// bridging, and evidence aggregation with fail-closed namespace scope enforcement.
pub fn query_rag_agentic_scoped(
    paths: &StorePaths,
    req: &AgenticRagRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<AgenticRagResponse> {
    planner::retrieve_agentic_multihop(paths, req, allowed_scopes)
}

/// Builds and atomically persists the hierarchical RAPTOR summary tree index
/// from the Second Brain document and chunk corpus.
pub fn build_raptor_index(paths: &StorePaths) -> Result<RaptorTree> {
    raptor::build_and_save_raptor_tree(paths)
}

/// Queries the hierarchical RAPTOR summary tree with fail-closed namespace scope
/// enforcement.
///
/// Loads the persisted tree via [`raptor::load_raptor_tree`]; if absent on disk
/// and documents exist, builds the tree purely in memory via
/// [`raptor::build_raptor_tree`] without writing to disk (safe for scoped guest
/// reads), then delegates to [`raptor::query_raptor_tree_scoped`].
pub fn query_raptor_scoped(
    paths: &StorePaths,
    query: &str,
    top_k: usize,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<RaptorQueryResponse> {
    validate_requested_namespace(namespace, allowed_scopes)?;
    let tree = match raptor::load_raptor_tree(paths)? {
        Some(existing) => existing,
        None => {
            let docs = crate::brain::ingest::load_documents(paths)?;
            if docs.is_empty() {
                RaptorTree::default()
            } else {
                let chunks = crate::brain::ingest::load_chunks(paths)?;
                raptor::build_raptor_tree(&docs, &chunks)
            }
        }
    };
    raptor::query_raptor_tree_scoped(&tree, query, top_k, namespace, allowed_scopes)
}

/// Returns up to `limit` (clamped to `1..=200`) highest document-frequency terms
/// `(term, doc_freq)` across the indexed Second Brain corpus.
///
/// Loads the persisted BM25F index, building and saving it on demand if missing
/// or empty while chunks exist.
pub fn top_corpus_terms(paths: &StorePaths, limit: usize) -> Result<Vec<(String, usize)>> {
    let Some(bm25) = load_or_build_bm25(paths)? else {
        return Ok(Vec::new());
    };
    Ok(bm25.top_terms(limit.clamp(1, 200)))
}

/// Returns up to `limit` (clamped to `1..=100`) indexed corpus terms
/// `(term, doc_freq)` whose normalized form starts with `prefix`.
///
/// Loads the persisted BM25F index, building and saving it on demand if missing
/// or empty while chunks exist, and delegates to [`Bm25Index::suggest_terms`].
pub fn suggest_corpus_terms(
    paths: &StorePaths,
    prefix: &str,
    limit: usize,
) -> Result<Vec<(String, usize)>> {
    let Some(bm25) = load_or_build_bm25(paths)? else {
        return Ok(Vec::new());
    };
    Ok(bm25.suggest_terms(prefix, limit))
}

/// Removes `chunk_id` incrementally from persisted BM25F and vector indexes if present.
///
/// Saves any modified index together with a refreshed `stats.json` and returns `true`
/// if either index contained and removed the chunk.
pub fn remove_chunk_from_indexes(paths: &StorePaths, chunk_id: &str) -> Result<bool> {
    let started = Instant::now();
    let mut bm25 = Bm25Index::load(paths)?;
    let mut vector = VectorIndex::load(paths)?;

    let bm25_removed = if let Some(idx) = bm25.as_mut() {
        let removed = idx.remove_chunk(chunk_id);
        if removed {
            idx.save(paths)?;
        }
        removed
    } else {
        false
    };

    let vector_removed = if let Some(idx) = vector.as_mut() {
        let removed = idx.remove_chunk(chunk_id);
        if removed {
            idx.save(paths)?;
        }
        removed
    } else {
        false
    };

    if !bm25_removed && !vector_removed {
        return Ok(false);
    }

    let bm25_stats = bm25.unwrap_or_default();
    let vector_stats = vector.unwrap_or_default();
    save_stats(paths, &bm25_stats, &vector_stats, started)?;

    Ok(true)
}

/// Incrementally upserts `new_chunks` into the persisted BM25F and vector indexes
/// without rebuilding the full corpus when indexes already exist on disk.
///
/// Golden invariant for `openai_compat`:
/// - Always updates and saves BM25F (rebuilding BM25F if missing without touching vectors).
/// - Embeds ONLY `new_chunks` via the persisted `openai_compat` endpoint, checking that
///   every returned vector matches `vector.dim()`.
/// - On success, inserts into `vector` preserving `provider/dim/endpoint_url/model/api_key_env`
///   and atomically saves `vectors.json` + `stats.json`.
/// - On failure (endpoint offline, SSRF rejection, or dim mismatch), leaves `vectors.json`
///   and `stats.json` UNTOUCHED as `openai_compat` and returns `Err(...)`.
pub fn upsert_chunks_into_indexes(
    paths: &StorePaths,
    new_chunks: &[BrainChunk],
) -> Result<RagIndexStats> {
    let started = Instant::now();
    match (Bm25Index::load(paths)?, VectorIndex::load(paths)?) {
        (bm25_opt, Some(mut vector)) if vector.is_openai_compat() => {
            let bm25 = match bm25_opt {
                Some(mut existing_bm25) if existing_bm25.doc_count() > 0 => {
                    for chunk in new_chunks {
                        existing_bm25.upsert_chunk(chunk);
                    }
                    existing_bm25
                }
                _ => {
                    let merged = merge_chunks_for_rebuild(
                        crate::brain::ingest::load_chunks(paths)?,
                        new_chunks,
                    );
                    Bm25Index::build(&merged)
                }
            };
            bm25.save(paths)?;

            if new_chunks.is_empty() {
                return save_stats(paths, &bm25, &vector, started);
            }

            let cfg = vector::resolve_openai_compat_config_for_index(paths, &vector)?;
            let texts: Vec<String> = new_chunks
                .iter()
                .map(vector::chunk_embedding_text)
                .collect();
            let vecs = vector::embed_texts_openai_compat_strict_blocking(&texts, &cfg)?;
            if vecs.len() != new_chunks.len() {
                anyhow::bail!(
                    "openai_compat upsert count mismatch: expected {}, got {}",
                    new_chunks.len(),
                    vecs.len()
                );
            }
            let expected_dim = vector.dim();
            for vec in &vecs {
                if expected_dim > 0 && vec.len() != expected_dim {
                    anyhow::bail!(
                        "embedding dimension mismatch during incremental upsert: index expects {}d, got {}d",
                        expected_dim,
                        vec.len()
                    );
                }
            }
            for (chunk, vec) in new_chunks.iter().zip(vecs) {
                vector.insert_vector(chunk.id.clone(), vec)?;
            }
            vector.save(paths)?;
            save_stats(paths, &bm25, &vector, started)
        }
        (Some(mut bm25), Some(mut vector))
            if bm25.doc_count() > 0
                && !vector.is_empty()
                && vector.provider().eq_ignore_ascii_case("local_hash") =>
        {
            if new_chunks.is_empty() {
                return save_stats(paths, &bm25, &vector, started);
            }
            for chunk in new_chunks {
                bm25.upsert_chunk(chunk);
                vector.upsert_local(chunk);
            }
            persist_indexes_and_stats(paths, &bm25, &vector, started)
        }
        (_, existing_vector) => {
            let merged =
                merge_chunks_for_rebuild(crate::brain::ingest::load_chunks(paths)?, new_chunks);
            let vector_dim = existing_vector
                .as_ref()
                .map(VectorIndex::dim)
                .filter(|&dim| dim > 0)
                .unwrap_or(DEFAULT_LOCAL_EMBEDDING_DIM);
            let bm25 = Bm25Index::build(&merged);
            let vector = VectorIndex::build_local(&merged, vector_dim);
            persist_indexes_and_stats(paths, &bm25, &vector, started)
        }
    }
}

/// Incrementally updates persisted BM25F and vector indexes for removed and
/// newly added/modified chunks without re-indexing untouched chunks, and atomically
/// updates `rag/stats.json`.
///
/// When `vectors.provider() == "openai_compat"`, embeds `added_chunks` strictly via
/// `openai_compat` (never mixing `local_hash` vectors into an `openai_compat` index)
/// and leaves `vectors.json` / `stats.json` untouched on remote failure.
/// Falls back to `index_brain(paths)` (which preserves persisted config) if either
/// persisted index is missing.
pub fn sync_doc_chunks_incremental(
    paths: &StorePaths,
    removed_chunk_ids: &[String],
    added_chunks: &[BrainChunk],
) -> Result<RagIndexStats> {
    if removed_chunk_ids.is_empty() && added_chunks.is_empty() {
        return Ok(load_stats(paths).unwrap_or_default());
    }

    let started = Instant::now();
    let (Some(mut bm25), Some(mut vectors)) = (Bm25Index::load(paths)?, VectorIndex::load(paths)?)
    else {
        return index_brain(paths);
    };

    let removed_set: HashSet<String> = removed_chunk_ids.iter().cloned().collect();
    bm25.upsert_chunks(&removed_set, added_chunks);

    if vectors.is_openai_compat() {
        bm25.save(paths)?;
        let embedded_new = if added_chunks.is_empty() {
            Vec::new()
        } else {
            let cfg = vector::resolve_openai_compat_config_for_index(paths, &vectors)?;
            let texts: Vec<String> = added_chunks
                .iter()
                .map(vector::chunk_embedding_text)
                .collect();
            let vecs = vector::embed_texts_openai_compat_strict_blocking(&texts, &cfg)?;
            if vecs.len() != added_chunks.len() {
                anyhow::bail!(
                    "openai_compat incremental sync count mismatch: expected {}, got {}",
                    added_chunks.len(),
                    vecs.len()
                );
            }
            let expected_dim = vectors.dim();
            for vec in &vecs {
                if expected_dim > 0 && vec.len() != expected_dim {
                    anyhow::bail!(
                        "embedding dimension mismatch during incremental sync: index expects {}d, got {}d",
                        expected_dim,
                        vec.len()
                    );
                }
            }
            vecs
        };

        for chunk_id in &removed_set {
            vectors.remove_chunk(chunk_id);
        }
        for (chunk, vec) in added_chunks.iter().zip(embedded_new) {
            vectors.insert_vector(chunk.id.clone(), vec)?;
        }
        vectors.save(paths)?;
    } else {
        vectors.upsert_local_chunks(&removed_set, added_chunks);
        bm25.save(paths)?;
        vectors.save(paths)?;
    }

    let stats = RagIndexStats {
        chunks_indexed: bm25.chunk_ids.len(),
        vocab_size: bm25.postings.len(),
        avg_doc_len: bm25.avg_doc_len,
        embedding_dim: vectors.dim(),
        embedding_provider: vectors.provider().to_string(),
        indexed_at: Utc::now().to_rfc3339(),
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    };

    let stats_path = rag_stats_path(paths);
    let stats_bytes =
        serde_json::to_vec_pretty(&stats).context("failed to serialize RAG index stats")?;
    atomic_write(&stats_path, &stats_bytes)
        .with_context(|| format!("failed to persist RAG stats to {}", stats_path.display()))?;

    Ok(stats)
}

fn merge_chunks_for_rebuild(
    mut persisted: Vec<BrainChunk>,
    new_chunks: &[BrainChunk],
) -> Vec<BrainChunk> {
    if new_chunks.is_empty() {
        return persisted;
    }

    let mut index_by_id: HashMap<String, usize> = persisted
        .iter()
        .enumerate()
        .map(|(idx, chunk)| (chunk.id.clone(), idx))
        .collect();

    for chunk in new_chunks {
        match index_by_id.entry(chunk.id.clone()) {
            Entry::Occupied(entry) => {
                persisted[*entry.get()] = chunk.clone();
            }
            Entry::Vacant(entry) => {
                entry.insert(persisted.len());
                persisted.push(chunk.clone());
            }
        }
    }

    persisted
}

#[cfg(test)]
fn index_chunks_local(paths: &StorePaths, chunks: &[BrainChunk]) -> Result<RagIndexStats> {
    let started = Instant::now();
    let bm25 = Bm25Index::build(chunks);
    let vector = VectorIndex::build_local(chunks, DEFAULT_LOCAL_EMBEDDING_DIM);
    persist_indexes_and_stats(paths, &bm25, &vector, started)
}

async fn index_chunks_with_config(
    paths: &StorePaths,
    chunks: &[BrainChunk],
    cfg: &EmbeddingConfig,
) -> Result<RagIndexStats> {
    let started = Instant::now();
    let vector = VectorIndex::build_with_config_strict(chunks, cfg).await?;
    let bm25 = Bm25Index::build(chunks);
    let persisted_cfg = if vector.is_openai_compat() {
        EmbeddingConfig {
            provider: vector.provider().to_string(),
            dim: vector.dim(),
            endpoint_url: vector.endpoint_url().map(str::to_string),
            model: vector.model().map(str::to_string),
            api_key_env: vector.api_key_env().map(str::to_string),
        }
    } else {
        EmbeddingConfig {
            provider: "local_hash".to_string(),
            dim: vector.dim(),
            endpoint_url: None,
            model: None,
            api_key_env: None,
        }
    };
    let stats = persist_indexes_and_stats(paths, &bm25, &vector, started)?;
    vector::save_embedding_config(paths, &persisted_cfg)?;
    Ok(stats)
}

fn load_or_build_bm25(paths: &StorePaths) -> Result<Option<Bm25Index>> {
    match Bm25Index::load(paths)? {
        Some(idx) if idx.doc_count() > 0 => Ok(Some(idx)),
        _ => {
            let chunks = crate::brain::ingest::load_chunks(paths)?;
            if chunks.is_empty() {
                return Ok(None);
            }
            let idx = Bm25Index::build(&chunks);
            idx.save(paths)?;
            Ok(Some(idx))
        }
    }
}

pub fn load_or_build_indexes_with_persist(
    paths: &StorePaths,
    chunks: &[BrainChunk],
    persist: bool,
) -> Result<(Bm25Index, VectorIndex)> {
    let mut rebuilt = false;
    let build_started = Instant::now();

    let bm25 = match Bm25Index::load(paths)? {
        Some(idx) if idx.doc_count() > 0 => idx,
        _ => {
            let idx = Bm25Index::build(chunks);
            if persist {
                idx.save(paths)?;
            }
            rebuilt = true;
            idx
        }
    };

    let vector = match VectorIndex::load(paths)? {
        Some(idx) if !idx.is_empty() => idx,
        Some(idx) if idx.is_openai_compat() => idx,
        _ => {
            let idx = VectorIndex::build_local(chunks, DEFAULT_LOCAL_EMBEDDING_DIM);
            if persist {
                idx.save(paths)?;
            }
            rebuilt = true;
            idx
        }
    };

    if persist && (rebuilt || !rag_stats_path(paths).exists()) {
        save_stats(paths, &bm25, &vector, build_started)?;
    }

    Ok((bm25, vector))
}

fn load_or_build_indexes(
    paths: &StorePaths,
    chunks: &[BrainChunk],
) -> Result<(Bm25Index, VectorIndex)> {
    load_or_build_indexes_with_persist(paths, chunks, true)
}

fn graph_mode_str(mode: RetrievalMode) -> Option<&'static str> {
    match mode {
        RetrievalMode::GraphLocal => Some("local"),
        RetrievalMode::GraphGlobal => Some("global"),
        RetrievalMode::GraphHybrid => Some("hybrid"),
        RetrievalMode::Bm25 | RetrievalMode::Vector | RetrievalMode::Hybrid => None,
    }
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

fn validate_requested_namespace(
    requested_namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<()> {
    let Some(scopes) = allowed_scopes else {
        return Ok(());
    };
    let Some(trimmed) = requested_namespace
        .map(str::trim)
        .filter(|ns| !ns.is_empty())
    else {
        return Ok(());
    };
    if !scopes
        .iter()
        .any(|scope| scope_matches_namespace(scope, trimmed))
    {
        anyhow::bail!("namespace '{trimmed}' is outside allowed token scopes");
    }
    Ok(())
}

fn has_accessible_chunks(chunks: &[BrainChunk], allowed_scopes: Option<&[String]>) -> bool {
    match allowed_scopes {
        Some(scopes) => chunks
            .iter()
            .any(|chunk| retriever::chunk_allowed_in_scopes(chunk, scopes)),
        None => true,
    }
}

fn query_graph_as_rag_scoped(
    paths: &StorePaths,
    chunks: &[BrainChunk],
    req: &RagQueryRequest,
    graph_mode: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<RagQueryResponse> {
    let snapshot = if let Some(existing) = crate::graphrag::graph::load_graph(paths)? {
        existing
    } else if chunks.is_empty() {
        KnowledgeGraphSnapshot::default()
    } else {
        crate::graphrag::load_or_build_graph_with_persist(paths, allowed_scopes.is_none())?
    };

    let graph_req = GraphQueryRequest {
        query: req.query.clone(),
        mode: graph_mode.to_string(),
        top_k: req.top_k,
        namespace: req.namespace.clone(),
        max_context_tokens: req.max_context_tokens,
        ..GraphQueryRequest::default()
    };

    let graph_resp = crate::graphrag::search::query_graph_scoped(
        paths,
        &snapshot,
        chunks,
        &graph_req,
        allowed_scopes,
    )?;

    let hits = match allowed_scopes {
        Some(scopes) => graph_resp
            .supporting_chunks
            .into_iter()
            .filter(|hit| retriever::chunk_allowed_in_scopes(&hit.chunk, scopes))
            .collect(),
        None => graph_resp.supporting_chunks,
    };
    let total_candidates = hits.len();
    let calibration = Some(retriever::calibrate_retrieval_evidence(&req.query, &hits));

    Ok(RagQueryResponse {
        query: req.query.clone(),
        mode: req.mode,
        hits,
        packed_context: graph_resp.packed_context,
        total_candidates,
        elapsed_ms: graph_resp.elapsed_ms,
        calibration,
    })
}

fn query_rag_with_chunks(
    paths: &StorePaths,
    chunks: &[BrainChunk],
    req: &RagQueryRequest,
) -> Result<RagQueryResponse> {
    if chunks.is_empty() {
        let bm25 = Bm25Index::default();
        let vector = VectorIndex::default();
        return Ok(retriever::retrieve_hybrid(chunks, &bm25, &vector, req));
    }

    let (bm25, vector) = load_or_build_indexes(paths, chunks)?;
    let query_vec = vector::resolve_query_vector(paths, &vector, &req.query, req.mode)?;
    Ok(retriever::retrieve_with_query_vector(
        chunks,
        &bm25,
        &vector,
        query_vec.as_deref(),
        req,
    ))
}

fn persist_indexes_and_stats(
    paths: &StorePaths,
    bm25: &Bm25Index,
    vector: &VectorIndex,
    started: Instant,
) -> Result<RagIndexStats> {
    bm25.save(paths)?;
    vector.save(paths)?;
    save_stats(paths, bm25, vector, started)
}

fn save_stats(
    paths: &StorePaths,
    bm25: &Bm25Index,
    vector: &VectorIndex,
    started: Instant,
) -> Result<RagIndexStats> {
    let stats = RagIndexStats {
        chunks_indexed: bm25.doc_count().max(vector.len()),
        vocab_size: bm25.vocab_size(),
        avg_doc_len: bm25.avg_doc_len(),
        embedding_dim: vector.dim(),
        embedding_provider: vector.provider().to_string(),
        indexed_at: Utc::now().to_rfc3339(),
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    };

    let stats_path = rag_stats_path(paths);
    let stats_bytes =
        serde_json::to_vec_pretty(&stats).context("failed to serialize RAG index stats")?;
    atomic_write(&stats_path, &stats_bytes)
        .with_context(|| format!("failed to persist RAG stats to {}", stats_path.display()))?;

    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainDocKind, EntityType, GraphCommunity, GraphEdge, GraphEntity};
    use tempfile::tempdir;

    fn sample_chunk(id: &str, title: &str, text: &str, tags: &[&str]) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: format!("doc-{id}"),
            doc_title: title.to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "default".to_string(),
            source: "notes".to_string(),
            source_path: None,
            section: "Overview".to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: text.split_whitespace().count().max(1),
            char_start: 0,
            char_end: text.len(),
            tags: tags.iter().map(|t| (*t).to_string()).collect(),
            created_at: "2026-12-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
        }
    }

    #[test]
    fn test_rag_stats_path_and_load_stats_missing_or_invalid() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let expected = paths.rag.join("stats.json");
        assert_eq!(rag_stats_path(&paths), expected);
        assert!(load_stats(&paths).is_none());

        atomic_write(&expected, b"{not-valid-json").unwrap();
        assert!(load_stats(&paths).is_none());
    }

    #[test]
    fn test_index_brain_empty_store_persists_stats() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let stats = index_brain(&paths).unwrap();
        assert_eq!(stats.chunks_indexed, 0);
        assert_eq!(stats.vocab_size, 0);
        assert_eq!(stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(stats.embedding_provider, "local_hash");
        assert!(!stats.indexed_at.is_empty());

        assert!(bm25::bm25_index_path(&paths).is_file());
        assert!(vector::vector_index_path(&paths).is_file());
        assert!(rag_stats_path(&paths).is_file());

        let loaded = load_stats(&paths).expect("stats.json should load");
        assert_eq!(loaded.chunks_indexed, 0);
        assert_eq!(loaded.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(loaded.embedding_provider, "local_hash");
    }

    #[test]
    fn test_index_chunks_local_and_query_roundtrip() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = vec![
            sample_chunk(
                "c1",
                "Rust Hybrid RAG Architecture",
                "Okapi BM25F and signed feature hashing vector search combined with RRF.",
                &["rust", "rag"],
            ),
            sample_chunk(
                "c2",
                "คู่มืออาหารไทย",
                "ผัดกะเพราไก่ไข่ดาวและต้มยำกุ้งน้ำข้นเป็นอาหารไทยยอดนิยม",
                &["thai", "food"],
            ),
        ];

        let stats = index_chunks_local(&paths, &chunks).unwrap();
        assert_eq!(stats.chunks_indexed, 2);
        assert!(stats.vocab_size > 0);
        assert!(stats.avg_doc_len > 0.0);
        assert_eq!(stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(stats.embedding_provider, "local_hash");

        let loaded = load_stats(&paths).expect("persisted stats should load");
        assert_eq!(loaded.chunks_indexed, 2);
        assert_eq!(loaded.vocab_size, stats.vocab_size);

        let req = RagQueryRequest {
            query: "Rust BM25F RRF".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            ..RagQueryRequest::default()
        };
        let resp = query_rag_with_chunks(&paths, &chunks, &req).unwrap();
        assert!(!resp.hits.is_empty());
        assert_eq!(resp.hits[0].chunk.id, "c1");
    }

    #[tokio::test]
    async fn test_index_chunks_with_config_custom_dim_and_fallback() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = vec![sample_chunk(
            "c1",
            "Local Embeddings",
            "Deterministic local hash embeddings with configurable dimensionality.",
            &["embeddings"],
        )];

        // Unconfigured openai_compat cleanly falls back to local_hash with requested dim.
        let cfg = EmbeddingConfig {
            provider: "openai_compat".to_string(),
            dim: 128,
            endpoint_url: None,
            model: None,
            api_key_env: None,
        };
        let stats = index_chunks_with_config(&paths, &chunks, &cfg)
            .await
            .unwrap();
        assert_eq!(stats.chunks_indexed, 1);
        assert_eq!(stats.embedding_dim, 128);
        assert_eq!(stats.embedding_provider, "local_hash");

        let loaded_vec = VectorIndex::load(&paths)
            .unwrap()
            .expect("vector index should exist");
        assert_eq!(loaded_vec.dim(), 128);
        assert_eq!(loaded_vec.len(), 1);
    }

    #[test]
    fn test_query_rag_builds_indexes_on_demand_when_missing() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = vec![
            sample_chunk(
                "c1",
                "PanyaForge Deployment",
                "Serve fine-tuned local models via MLX and llama.cpp.",
                &["deploy", "mlx"],
            ),
            sample_chunk(
                "c2",
                "Knowledge Graph Notes",
                "Community detection and entity linking for GraphRAG.",
                &["graph"],
            ),
        ];

        assert!(!bm25::bm25_index_path(&paths).exists());
        assert!(!vector::vector_index_path(&paths).exists());
        assert!(!rag_stats_path(&paths).exists());

        let req = RagQueryRequest {
            query: "MLX llama.cpp deployment".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 2,
            ..RagQueryRequest::default()
        };
        let resp = query_rag_with_chunks(&paths, &chunks, &req).unwrap();
        assert!(!resp.hits.is_empty());
        assert_eq!(resp.hits[0].chunk.id, "c1");

        // Indexes and stats were automatically built and persisted on demand.
        assert!(bm25::bm25_index_path(&paths).is_file());
        assert!(vector::vector_index_path(&paths).is_file());
        let stats = load_stats(&paths).expect("stats.json should be auto-created");
        assert_eq!(stats.chunks_indexed, 2);
        assert_eq!(stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
    }

    #[test]
    fn test_query_rag_empty_store_does_not_fail_or_write_empty_indexes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let req = RagQueryRequest {
            query: "anything".to_string(),
            ..RagQueryRequest::default()
        };

        let resp = query_rag(&paths, &req).unwrap();
        assert!(resp.hits.is_empty());
        assert_eq!(resp.total_candidates, 0);
        assert!(!bm25::bm25_index_path(&paths).exists());
        assert!(!vector::vector_index_path(&paths).exists());
        assert!(!rag_stats_path(&paths).exists());
    }

    #[test]
    fn test_query_rag_rebuilds_only_missing_index_preserving_existing_vector_dim() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = vec![sample_chunk(
            "c1",
            "Custom Vector Preservation",
            "Ensure partial rebuild keeps existing 128-dim vector index intact.",
            &["vector"],
        )];

        let custom_vec = VectorIndex::build_local(&chunks, 128);
        custom_vec.save(&paths).unwrap();
        assert!(!bm25::bm25_index_path(&paths).exists());

        let req = RagQueryRequest {
            query: "partial rebuild vector".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 2,
            ..RagQueryRequest::default()
        };
        let resp = query_rag_with_chunks(&paths, &chunks, &req).unwrap();
        assert_eq!(resp.hits.len(), 1);
        assert!(bm25::bm25_index_path(&paths).is_file());

        let stats = load_stats(&paths).expect("stats.json should be written");
        assert_eq!(stats.embedding_dim, 128);
        assert_eq!(stats.chunks_indexed, 1);
    }

    fn write_chunks(paths: &StorePaths, chunks: &[BrainChunk]) {
        let mut buf = String::new();
        for chunk in chunks {
            buf.push_str(&serde_json::to_string(chunk).unwrap());
            buf.push('\n');
        }
        atomic_write(&crate::brain::ingest::chunks_file(paths), buf.as_bytes()).unwrap();
    }

    #[test]
    fn test_similar_chunks_builds_on_demand_and_ranks_related() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Empty store returns no results and does not write a vector index.
        assert!(similar_chunks(&paths, "c1", 5, 0.0).unwrap().is_empty());
        assert!(!vector::vector_index_path(&paths).exists());

        let chunks = vec![
            sample_chunk(
                "c1",
                "Rust Hybrid RAG",
                "Hybrid RAG retrieval combining BM25F lexical scoring and dense vector embeddings in Rust.",
                &["rust", "rag"],
            ),
            sample_chunk(
                "c2",
                "Rust Vector Search",
                "Dense vector embeddings and BM25F hybrid retrieval architecture implemented in Rust.",
                &["rust", "vector"],
            ),
            sample_chunk(
                "c3",
                "Thai Noodle Recipe",
                "ผัดไทยกุ้งสดเส้นจันท์ใส่น้ำมะขามเปียกถั่วงอกและกุยช่าย",
                &["cooking", "thai"],
            ),
        ];
        write_chunks(&paths, &chunks);

        let hits = similar_chunks(&paths, "c1", 5, -1.0).unwrap();
        assert!(vector::vector_index_path(&paths).is_file());
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].0.id, "c2");
        assert_eq!(hits[0].0.doc_title, "Rust Vector Search");
        assert!(hits[0].1 > hits[1].1);

        // top_k = 0 clamps to 1.
        let clamped = similar_chunks(&paths, "c1", 0, -1.0).unwrap();
        assert_eq!(clamped.len(), 1);
        assert_eq!(clamped[0].0.id, "c2");

        // Similarity threshold filters lower-scoring neighbors.
        let strict = similar_chunks(&paths, "c1", 5, hits[0].1 - 1e-6).unwrap();
        assert_eq!(strict.len(), 1);
        assert_eq!(strict[0].0.id, "c2");
        assert!(similar_chunks(&paths, "c1", 5, 1.1).unwrap().is_empty());

        // Unknown chunk ID yields no matches.
        assert!(similar_chunks(&paths, "missing", 5, -1.0).unwrap().is_empty());
    }

    #[test]
    fn test_top_corpus_terms_builds_on_demand_and_respects_limit() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Empty store returns empty list without writing bm25.json.
        assert!(top_corpus_terms(&paths, 10).unwrap().is_empty());
        assert!(!bm25::bm25_index_path(&paths).exists());

        let mut c1 = sample_chunk("c1", "", "rust rust alpha delta", &[]);
        c1.section.clear();
        let mut c2 = sample_chunk("c2", "", "rust beta alpha", &[]);
        c2.section.clear();
        let mut c3 = sample_chunk("c3", "", "rust gamma", &[]);
        c3.section.clear();
        write_chunks(&paths, &[c1, c2, c3]);

        let top2 = top_corpus_terms(&paths, 2).unwrap();
        assert!(bm25::bm25_index_path(&paths).is_file());
        assert_eq!(
            top2,
            vec![("rust".to_string(), 3), ("alpha".to_string(), 2)]
        );

        // limit = 0 clamps to 1.
        assert_eq!(
            top_corpus_terms(&paths, 0).unwrap(),
            vec![("rust".to_string(), 3)]
        );

        // limit > 200 clamps cleanly and returns all available terms in order.
        assert_eq!(
            top_corpus_terms(&paths, 500).unwrap(),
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
    fn test_remove_chunk_from_indexes_updates_both_indexes_and_stats() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Missing indexes -> returns false and writes nothing.
        assert!(!remove_chunk_from_indexes(&paths, "c1").unwrap());
        assert!(!bm25::bm25_index_path(&paths).exists());
        assert!(!vector::vector_index_path(&paths).exists());
        assert!(!rag_stats_path(&paths).exists());

        let chunks = vec![
            sample_chunk("c1", "Doc One", "sharedtoken uniqueone alpha", &["one"]),
            sample_chunk("c2", "Doc Two", "sharedtoken uniquetwo beta", &["two"]),
            sample_chunk("c3", "Doc Three", "sharedtoken uniquethree gamma", &["three"]),
        ];
        index_chunks_local(&paths, &chunks).unwrap();

        // Removing an absent chunk returns false and preserves stats.
        assert!(!remove_chunk_from_indexes(&paths, "missing").unwrap());
        assert_eq!(load_stats(&paths).unwrap().chunks_indexed, 3);

        // Removing an existing chunk updates both persisted indexes and stats.json.
        assert!(remove_chunk_from_indexes(&paths, "c2").unwrap());
        assert!(!remove_chunk_from_indexes(&paths, "c2").unwrap());

        let bm25 = Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25.doc_count(), 2);
        assert!(bm25.search("uniquetwo", 5).is_empty());
        assert_eq!(bm25.search("uniqueone", 5).len(), 1);
        assert_eq!(bm25.search("uniquethree", 5).len(), 1);

        let vectors = VectorIndex::load(&paths).unwrap().unwrap();
        assert_eq!(vectors.len(), 2);
        assert!(vectors.vector_for("c2").is_none());
        assert!(vectors.vector_for("c1").is_some());
        assert!(vectors.vector_for("c3").is_some());

        let stats = load_stats(&paths).expect("stats.json should be refreshed");
        assert_eq!(stats.chunks_indexed, 2);
        assert_eq!(stats.vocab_size, bm25.vocab_size());
        assert!((stats.avg_doc_len - bm25.avg_doc_len()).abs() < 1e-12);
        assert_eq!(stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(stats.embedding_provider, "local_hash");
    }

    #[test]
    fn test_remove_chunk_from_indexes_handles_single_present_index() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let chunks = vec![
            sample_chunk("c1", "First", "vector only chunk alpha", &[]),
            sample_chunk("c2", "Second", "vector only chunk beta", &[]),
        ];

        let vectors = VectorIndex::build_local(&chunks, 128);
        vectors.save(&paths).unwrap();
        assert!(!bm25::bm25_index_path(&paths).exists());

        assert!(remove_chunk_from_indexes(&paths, "c1").unwrap());
        assert!(!bm25::bm25_index_path(&paths).exists());

        let updated_vectors = VectorIndex::load(&paths).unwrap().unwrap();
        assert_eq!(updated_vectors.len(), 1);
        assert!(updated_vectors.vector_for("c1").is_none());
        assert!(updated_vectors.vector_for("c2").is_some());

        let stats = load_stats(&paths).expect("stats.json should be refreshed");
        assert_eq!(stats.chunks_indexed, 1);
        assert_eq!(stats.embedding_dim, 128);
        assert_eq!(stats.embedding_provider, "local_hash");
    }

    #[test]
    fn test_upsert_chunks_into_indexes_incremental_and_query_rag() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let c1 = sample_chunk(
            "c1",
            "Rust Storage Engine",
            "atomic write persistence for second brain",
            &["rust"],
        );
        let c2 = sample_chunk(
            "c2",
            "Thai Cuisine Notes",
            "ผัดกะเพราไก่ไข่ดาวและต้มยำกุ้ง",
            &["thai"],
        );
        // Indexed on disk but absent from chunks.jsonl to verify incremental upsert
        // updates existing indexes in place instead of rebuilding the whole corpus.
        let sentinel = sample_chunk(
            "sentinel",
            "Preexisting Indexed Sentinel",
            "sentinelonlymarker preserved across incremental upsert",
            &["sentinel"],
        );

        let initial_indexed = vec![c1.clone(), c2.clone(), sentinel];
        Bm25Index::build(&initial_indexed).save(&paths).unwrap();
        VectorIndex::build_local(&initial_indexed, 128)
            .save(&paths)
            .unwrap();

        let c3 = sample_chunk(
            "c3",
            "Incremental Indexing",
            "millisecond quantumquokka incremental upsert without full rebuild",
            &["rag"],
        );
        write_chunks(&paths, &[c1.clone(), c2.clone(), c3.clone()]);

        let stats = upsert_chunks_into_indexes(&paths, std::slice::from_ref(&c3)).unwrap();
        assert_eq!(stats.chunks_indexed, 4);
        assert_eq!(stats.embedding_dim, 128);
        assert_eq!(stats.embedding_provider, "local_hash");

        let loaded_stats = load_stats(&paths).expect("stats.json should be refreshed");
        assert_eq!(loaded_stats.chunks_indexed, 4);
        assert_eq!(loaded_stats.embedding_dim, 128);

        let req_new = RagQueryRequest {
            query: "quantumquokka incremental upsert".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            ..RagQueryRequest::default()
        };
        let resp_new = query_rag(&paths, &req_new).unwrap();
        assert!(!resp_new.hits.is_empty());
        assert_eq!(resp_new.hits[0].chunk.id, "c3");

        let req_old = RagQueryRequest {
            query: "Rust Storage Engine".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 3,
            ..RagQueryRequest::default()
        };
        let resp_old = query_rag(&paths, &req_old).unwrap();
        assert!(!resp_old.hits.is_empty());
        assert_eq!(resp_old.hits[0].chunk.id, "c1");

        // Upserting an existing chunk ID replaces its postings/vector without duplication.
        let c3_updated = sample_chunk(
            "c3",
            "Incremental Indexing",
            "millisecond zephyrlithium refreshed chunk content",
            &["rag"],
        );
        write_chunks(&paths, &[c1, c2, c3_updated.clone()]);

        let updated_stats =
            upsert_chunks_into_indexes(&paths, std::slice::from_ref(&c3_updated)).unwrap();
        assert_eq!(updated_stats.chunks_indexed, 4);
        assert_eq!(updated_stats.embedding_dim, 128);

        let resp_updated = query_rag(
            &paths,
            &RagQueryRequest {
                query: "zephyrlithium".to_string(),
                mode: RetrievalMode::Bm25,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert_eq!(resp_updated.hits.len(), 1);
        assert_eq!(resp_updated.hits[0].chunk.id, "c3");

        let resp_stale = query_rag(
            &paths,
            &RagQueryRequest {
                query: "quantumquokka".to_string(),
                mode: RetrievalMode::Bm25,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(resp_stale.hits.is_empty());

        // Empty slice against existing indexes preserves counts and refreshes stats.
        let noop_stats = upsert_chunks_into_indexes(&paths, &[]).unwrap();
        assert_eq!(noop_stats.chunks_indexed, 4);
        assert_eq!(noop_stats.embedding_dim, 128);
    }

    #[test]
    fn test_upsert_chunks_into_indexes_handles_empty_and_first_time_stores() {
        // 1. Completely empty store with no new chunks builds empty indexes and stats cleanly.
        let empty_dir = tempdir().unwrap();
        let empty_paths = StorePaths::from_root(empty_dir.path().to_path_buf());

        let empty_stats = upsert_chunks_into_indexes(&empty_paths, &[]).unwrap();
        assert_eq!(empty_stats.chunks_indexed, 0);
        assert_eq!(empty_stats.vocab_size, 0);
        assert_eq!(empty_stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(empty_stats.embedding_provider, "local_hash");
        assert!(bm25::bm25_index_path(&empty_paths).is_file());
        assert!(vector::vector_index_path(&empty_paths).is_file());
        assert!(rag_stats_path(&empty_paths).is_file());

        // 2. First-time store missing both indexes merges persisted chunks with unpersisted/updated new_chunks.
        let first_dir = tempdir().unwrap();
        let first_paths = StorePaths::from_root(first_dir.path().to_path_buf());

        let c1_old = sample_chunk("c1", "Initial Doc", "oldpersistedtoken", &["v1"]);
        let c1_new = sample_chunk("c1", "Initial Doc", "updatedpersistedtoken", &["v2"]);
        let c2 = sample_chunk("c2", "Unpersisted Doc", "brandnewunpersistedtoken", &["new"]);
        write_chunks(&first_paths, &[c1_old]);

        let first_stats =
            upsert_chunks_into_indexes(&first_paths, &[c1_new.clone(), c2.clone()]).unwrap();
        assert_eq!(first_stats.chunks_indexed, 2);
        assert_eq!(first_stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(first_stats.embedding_provider, "local_hash");

        let bm25 = Bm25Index::load(&first_paths)
            .unwrap()
            .expect("bm25 index should be built on fallback");
        assert_eq!(bm25.doc_count(), 2);
        assert_eq!(bm25.search("updatedpersistedtoken", 5).len(), 1);
        assert!(bm25.search("oldpersistedtoken", 5).is_empty());
        assert_eq!(bm25.search("brandnewunpersistedtoken", 5).len(), 1);

        let vectors = VectorIndex::load(&first_paths)
            .unwrap()
            .expect("vector index should be built on fallback");
        assert_eq!(vectors.len(), 2);
        assert!(vectors.vector_for("c1").is_some());
        assert!(vectors.vector_for("c2").is_some());

        write_chunks(&first_paths, &[c1_new, c2]);
        let resp = query_rag(
            &first_paths,
            &RagQueryRequest {
                query: "brandnewunpersistedtoken".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 2,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!resp.hits.is_empty());
        assert_eq!(resp.hits[0].chunk.id, "c2");

        // 3. Partial missing index (only vectors.json present) falls back cleanly and preserves vector dim.
        let partial_dir = tempdir().unwrap();
        let partial_paths = StorePaths::from_root(partial_dir.path().to_path_buf());

        let p1 = sample_chunk("p1", "Existing Chunk", "existingchunkbody", &[]);
        let p2 = sample_chunk("p2", "Added Chunk", "partialindexfallback token", &[]);
        write_chunks(&partial_paths, &[p1.clone(), p2.clone()]);
        VectorIndex::build_local(std::slice::from_ref(&p1), 128)
            .save(&partial_paths)
            .unwrap();
        assert!(!bm25::bm25_index_path(&partial_paths).exists());

        let partial_stats =
            upsert_chunks_into_indexes(&partial_paths, std::slice::from_ref(&p2)).unwrap();
        assert!(bm25::bm25_index_path(&partial_paths).is_file());
        assert!(vector::vector_index_path(&partial_paths).is_file());
        assert_eq!(partial_stats.chunks_indexed, 2);
        assert_eq!(partial_stats.embedding_dim, 128);

        let partial_resp = query_rag(
            &partial_paths,
            &RagQueryRequest {
                query: "partialindexfallback".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 2,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!partial_resp.hits.is_empty());
        assert_eq!(partial_resp.hits[0].chunk.id, "p2");
    }

    #[test]
    fn test_query_rag_adaptive_builds_on_demand_and_classifies_intent() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Empty store classifies intent, returns no hits, and writes no indexes.
        let (empty_resp, empty_intent) = query_rag_adaptive(
            &paths,
            &RagQueryRequest {
                query: "how does hybrid search work".to_string(),
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(empty_resp.hits.is_empty());
        assert_eq!(empty_intent, retriever::QueryIntent::SemanticConcept);
        assert!(!bm25::bm25_index_path(&paths).exists());
        assert!(!vector::vector_index_path(&paths).exists());
        assert!(!rag_stats_path(&paths).exists());

        let mut old_deploy = sample_chunk(
            "deploy-a-old",
            "Deployment Notes",
            "deployment notes for local inference server",
            &["deploy"],
        );
        old_deploy.created_at = "2020-01-01T00:00:00Z".to_string();

        let mut new_deploy = sample_chunk(
            "deploy-z-new",
            "Deployment Notes",
            "deployment notes for local inference server",
            &["deploy"],
        );
        new_deploy.created_at = Utc::now().to_rfc3339();

        let code_chunk = sample_chunk(
            "code-1",
            "Adaptive Retriever",
            "fn retrieve_adaptive classifies query intent and tunes hybrid alpha",
            &["rust", "rag"],
        );
        let exact_chunk = sample_chunk(
            "exact-1",
            "Storage Spec",
            "atomic write uses quantumquokka checkpointing for durability",
            &["storage"],
        );
        write_chunks(&paths, &[old_deploy, new_deploy, code_chunk, exact_chunk]);

        // Exact lookup auto-builds missing BM25 + vector indexes and stats.json.
        let (exact_resp, exact_intent) = query_rag_adaptive(
            &paths,
            &RagQueryRequest {
                query: "\"quantumquokka\"".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert_eq!(exact_intent, retriever::QueryIntent::ExactLookup);
        assert!(!exact_resp.hits.is_empty());
        assert_eq!(exact_resp.hits[0].chunk.id, "exact-1");
        assert!(bm25::bm25_index_path(&paths).is_file());
        assert!(vector::vector_index_path(&paths).is_file());
        assert_eq!(load_stats(&paths).unwrap().chunks_indexed, 4);

        // Code symbol query classifies as CodeSymbol and ranks matching code chunk first.
        let (code_resp, code_intent) = query_rag_adaptive(
            &paths,
            &RagQueryRequest {
                query: "fn retrieve_adaptive".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert_eq!(code_intent, retriever::QueryIntent::CodeSymbol);
        assert!(!code_resp.hits.is_empty());
        assert_eq!(code_resp.hits[0].chunk.id, "code-1");

        // Temporal query classifies as TemporalRecent and boosts the newer chunk first.
        let (temporal_resp, temporal_intent) = query_rag_adaptive(
            &paths,
            &RagQueryRequest {
                query: "latest deployment notes".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert_eq!(temporal_intent, retriever::QueryIntent::TemporalRecent);
        assert!(temporal_resp.hits.len() >= 2);
        assert_eq!(temporal_resp.hits[0].chunk.id, "deploy-z-new");
    }

    #[test]
    fn test_suggest_corpus_terms_builds_on_demand_and_filters_prefix() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Empty store returns empty list without creating bm25.json.
        assert!(suggest_corpus_terms(&paths, "ru", 10).unwrap().is_empty());
        assert!(!bm25::bm25_index_path(&paths).exists());

        let mut c1 = sample_chunk("c1", "", "rust rustc alpha ปัญญาประดิษฐ์", &[]);
        c1.section.clear();
        let mut c2 = sample_chunk("c2", "", "rust rustc rustup beta ปัญญาประดิษฐ์", &[]);
        c2.section.clear();
        let mut c3 = sample_chunk("c3", "", "rust rustup gamma ปัญญาชน", &[]);
        c3.section.clear();
        write_chunks(&paths, &[c1, c2, c3]);

        // Auto-builds BM25 index on demand and ranks matches by df desc, len asc, lex asc.
        let suggested = suggest_corpus_terms(&paths, "  Ru ", 10).unwrap();
        assert!(bm25::bm25_index_path(&paths).is_file());
        assert_eq!(
            suggested,
            vec![
                ("rust".to_string(), 3),
                ("rustc".to_string(), 2),
                ("rustup".to_string(), 2),
            ]
        );

        // limit = 0 clamps to 1 via Bm25Index::suggest_terms.
        assert_eq!(
            suggest_corpus_terms(&paths, "ru", 0).unwrap(),
            vec![("rust".to_string(), 3)]
        );

        // Thai UTF-8 prefix matching.
        assert_eq!(
            suggest_corpus_terms(&paths, "ปัญญา", 5).unwrap(),
            vec![
                ("ปัญญาประดิษฐ์".to_string(), 2),
                ("ปัญญาชน".to_string(), 1),
            ]
        );

        // Whitespace-only prefix delegates to top corpus terms.
        assert_eq!(
            suggest_corpus_terms(&paths, "   ", 1).unwrap(),
            vec![("rust".to_string(), 3)]
        );

        // Unmatched prefix returns empty results.
        assert!(suggest_corpus_terms(&paths, "nonexistent", 5)
            .unwrap()
            .is_empty());
    }

    fn scoped_sample_chunk(
        id: &str,
        namespace: &str,
        title: &str,
        text: &str,
        tags: &[&str],
    ) -> BrainChunk {
        let mut chunk = sample_chunk(id, title, text, tags);
        chunk.namespace = namespace.to_string();
        chunk
    }

    fn scoped_graph_fixture() -> (KnowledgeGraphSnapshot, Vec<BrainChunk>) {
        let alpha_chunk = scoped_sample_chunk(
            "g-alpha-1",
            "alpha",
            "Alpha Graph Engine",
            "AlphaEngine connects to SharedKernel for alpha scoped graph retrieval.",
            &["alpha", "graph"],
        );
        let beta_chunk = scoped_sample_chunk(
            "g-beta-1",
            "beta",
            "Beta Vault Secret",
            "BetaVault connects to SharedKernel with BETA_GRAPH_SECRET_TOKEN credentials.",
            &["beta", "secret"],
        );

        let e_alpha = GraphEntity {
            id: "ent-alpha".to_string(),
            name: "AlphaEngine".to_string(),
            canonical_key: "alphaengine".to_string(),
            entity_type: EntityType::Project,
            aliases: vec![],
            description: "Alpha scoped graph engine".to_string(),
            namespaces: vec!["alpha".to_string()],
            source_doc_ids: vec!["doc-g-alpha-1".to_string()],
            source_chunk_ids: vec!["g-alpha-1".to_string()],
            mention_count: 3,
            degree: 1,
            pagerank: 0.45,
            community_id: Some(0),
            first_seen: "2026-12-01T00:00:00Z".to_string(),
            last_seen: "2026-12-01T00:00:00Z".to_string(),
        };
        let e_shared = GraphEntity {
            id: "ent-shared".to_string(),
            name: "SharedKernel".to_string(),
            canonical_key: "sharedkernel".to_string(),
            entity_type: EntityType::Concept,
            aliases: vec![],
            description: "Shared kernel referenced by alpha and beta".to_string(),
            namespaces: vec!["alpha".to_string(), "beta".to_string()],
            source_doc_ids: vec!["doc-g-alpha-1".to_string(), "doc-g-beta-1".to_string()],
            source_chunk_ids: vec!["g-alpha-1".to_string(), "g-beta-1".to_string()],
            mention_count: 5,
            degree: 2,
            pagerank: 0.55,
            community_id: Some(0),
            first_seen: "2026-12-01T00:00:00Z".to_string(),
            last_seen: "2026-12-01T00:00:00Z".to_string(),
        };
        let e_beta = GraphEntity {
            id: "ent-beta".to_string(),
            name: "BetaVault".to_string(),
            canonical_key: "betavault".to_string(),
            entity_type: EntityType::Project,
            aliases: vec![],
            description: "Beta vault holding BETA_GRAPH_SECRET_TOKEN".to_string(),
            namespaces: vec!["beta".to_string()],
            source_doc_ids: vec!["doc-g-beta-1".to_string()],
            source_chunk_ids: vec!["g-beta-1".to_string()],
            mention_count: 4,
            degree: 1,
            pagerank: 0.50,
            community_id: Some(1),
            first_seen: "2026-12-01T00:00:00Z".to_string(),
            last_seen: "2026-12-01T00:00:00Z".to_string(),
        };

        let edge_alpha = GraphEdge {
            id: "edge-alpha".to_string(),
            source_id: "ent-alpha".to_string(),
            target_id: "ent-shared".to_string(),
            relation: "USES".to_string(),
            weight: 2.0,
            evidence: vec!["AlphaEngine uses SharedKernel".to_string()],
            source_chunk_ids: vec!["g-alpha-1".to_string()],
            first_seen: "2026-12-01T00:00:00Z".to_string(),
            last_seen: "2026-12-01T00:00:00Z".to_string(),
        };
        let edge_beta = GraphEdge {
            id: "edge-beta".to_string(),
            source_id: "ent-beta".to_string(),
            target_id: "ent-shared".to_string(),
            relation: "PROTECTS".to_string(),
            weight: 3.0,
            evidence: vec!["BetaVault protects BETA_GRAPH_SECRET_TOKEN".to_string()],
            source_chunk_ids: vec!["g-beta-1".to_string()],
            first_seen: "2026-12-01T00:00:00Z".to_string(),
            last_seen: "2026-12-01T00:00:00Z".to_string(),
        };

        let comm_alpha = GraphCommunity {
            id: 0,
            level: 0,
            title: "AlphaEngine SharedKernel Cluster".to_string(),
            summary_en: "AlphaEngine uses SharedKernel for scoped retrieval.".to_string(),
            summary_th: "คลัสเตอร์ AlphaEngine และ SharedKernel".to_string(),
            entity_ids: vec!["ent-alpha".to_string(), "ent-shared".to_string()],
            top_entities: vec!["AlphaEngine".to_string(), "SharedKernel".to_string()],
            top_relations: vec!["USES".to_string()],
            key_findings: vec!["AlphaEngine relies on SharedKernel".to_string()],
            density: 1.0,
            rank_score: 0.9,
        };
        let comm_beta = GraphCommunity {
            id: 1,
            level: 0,
            title: "BetaVault Secret Cluster".to_string(),
            summary_en: "BetaVault stores BETA_GRAPH_SECRET_TOKEN secrets.".to_string(),
            summary_th: "คลัสเตอร์ความลับ BetaVault".to_string(),
            entity_ids: vec!["ent-beta".to_string()],
            top_entities: vec!["BetaVault".to_string()],
            top_relations: vec!["PROTECTS".to_string()],
            key_findings: vec!["BETA_GRAPH_SECRET_TOKEN lives in BetaVault".to_string()],
            density: 1.0,
            rank_score: 0.95,
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-01T00:00:00Z".to_string(),
            entities: vec![e_alpha, e_shared, e_beta],
            edges: vec![edge_alpha, edge_beta],
            claims: vec![],
            communities: vec![comm_alpha, comm_beta],
        };

        (snapshot, vec![alpha_chunk, beta_chunk])
    }

    #[test]
    fn test_query_rag_scoped_isolates_namespaces_and_rejects_cross_scope() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let chunks = vec![
            scoped_sample_chunk(
                "alpha-1",
                "alpha",
                "Alpha Search Engine",
                "Hybrid BM25F vector fusion architecture for alpha workspace.",
                &["alpha", "rag"],
            ),
            scoped_sample_chunk(
                "beta-1",
                "beta",
                "Beta Search Engine",
                "Hybrid BM25F vector fusion with BETA_SECRET_TOKEN confidential notes.",
                &["beta", "rag"],
            ),
        ];
        write_chunks(&paths, &chunks);

        let base_req = RagQueryRequest {
            query: "Hybrid BM25F vector fusion".to_string(),
            mode: RetrievalMode::Hybrid,
            top_k: 5,
            ..RagQueryRequest::default()
        };

        // Unrestricted (None) builds indexes on demand and sees both namespaces.
        let unscoped = query_rag_scoped(&paths, &base_req, None).unwrap();
        assert_eq!(unscoped.hits.len(), 2);
        assert!(unscoped.hits.iter().any(|h| h.chunk.namespace == "alpha"));
        assert!(unscoped.hits.iter().any(|h| h.chunk.namespace == "beta"));
        assert!(bm25::bm25_index_path(&paths).is_file());
        assert!(vector::vector_index_path(&paths).is_file());

        // Scoped to ["alpha"] strictly returns alpha chunks and never leaks beta.
        let alpha_scopes = ["alpha".to_string()];
        let scoped = query_rag_scoped(&paths, &base_req, Some(alpha_scopes.as_slice())).unwrap();
        assert_eq!(scoped.hits.len(), 1);
        assert_eq!(scoped.hits[0].chunk.id, "alpha-1");
        assert!(scoped.hits.iter().all(|h| h.chunk.namespace == "alpha"));
        assert!(!scoped.packed_context.text.contains("BETA_SECRET_TOKEN"));

        // Case-insensitive in-scope explicit namespace succeeds.
        let in_scope_req = RagQueryRequest {
            namespace: Some("  ALPHA  ".to_string()),
            ..base_req.clone()
        };
        let in_scope =
            query_rag_scoped(&paths, &in_scope_req, Some(alpha_scopes.as_slice())).unwrap();
        assert_eq!(in_scope.hits.len(), 1);
        assert_eq!(in_scope.hits[0].chunk.id, "alpha-1");

        // Cross-scope and wildcard explicit namespaces fail closed with Err.
        for forbidden_ns in ["beta", "BETA", "*", "all"] {
            let forbidden_req = RagQueryRequest {
                namespace: Some(forbidden_ns.to_string()),
                ..base_req.clone()
            };
            assert!(
                query_rag_scoped(&paths, &forbidden_req, Some(alpha_scopes.as_slice())).is_err(),
                "namespace '{forbidden_ns}' must be rejected"
            );
        }

        // Empty and blank-only scopes fail closed.
        let empty_scopes: &[String] = &[];
        let empty_resp = query_rag_scoped(&paths, &base_req, Some(empty_scopes)).unwrap();
        assert!(empty_resp.hits.is_empty());
        assert!(empty_resp.packed_context.text.is_empty());

        let blank_scopes = ["   ".to_string()];
        let blank_resp =
            query_rag_scoped(&paths, &base_req, Some(blank_scopes.as_slice())).unwrap();
        assert!(blank_resp.hits.is_empty());

        let alpha_ns_req = RagQueryRequest {
            namespace: Some("alpha".to_string()),
            ..base_req
        };
        assert!(query_rag_scoped(&paths, &alpha_ns_req, Some(empty_scopes)).is_err());
    }

    #[test]
    fn test_query_rag_scoped_delegates_graph_modes_with_strict_scope_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let (snapshot, chunks) = scoped_graph_fixture();
        write_chunks(&paths, &chunks);
        crate::graphrag::graph::save_graph(&paths, &snapshot).unwrap();
        index_brain(&paths).unwrap();

        let alpha_scopes = ["alpha".to_string()];
        let empty_scopes: &[String] = &[];

        for mode in [
            RetrievalMode::GraphLocal,
            RetrievalMode::GraphGlobal,
            RetrievalMode::GraphHybrid,
        ] {
            let req = RagQueryRequest {
                query: "SharedKernel AlphaEngine".to_string(),
                mode,
                top_k: 5,
                ..RagQueryRequest::default()
            };

            let resp = query_rag_scoped(&paths, &req, Some(alpha_scopes.as_slice())).unwrap();
            assert_eq!(resp.mode, mode);
            assert!(
                !resp.hits.is_empty(),
                "alpha hits should be returned for mode {}",
                mode.as_str()
            );
            assert!(resp.hits.iter().all(|h| h.chunk.namespace == "alpha"));
            assert!(!resp.packed_context.text.contains("BETA_GRAPH_SECRET_TOKEN"));
            assert!(!resp.packed_context.text.contains("BetaVault"));

            // Cross-scope and wildcard namespace requests must be rejected.
            for forbidden_ns in ["beta", "*", "all"] {
                let forbidden_req = RagQueryRequest {
                    namespace: Some(forbidden_ns.to_string()),
                    ..req.clone()
                };
                assert!(
                    query_rag_scoped(&paths, &forbidden_req, Some(alpha_scopes.as_slice()))
                        .is_err(),
                    "graph mode {} must reject namespace '{forbidden_ns}'",
                    mode.as_str()
                );
            }

            // Empty scopes fail closed with 0 hits and no secret leakage.
            let empty_resp = query_rag_scoped(&paths, &req, Some(empty_scopes)).unwrap();
            assert_eq!(empty_resp.mode, mode);
            assert!(empty_resp.hits.is_empty());
            assert!(!empty_resp
                .packed_context
                .text
                .contains("BETA_GRAPH_SECRET_TOKEN"));
        }

        // Unrestricted graph query can access beta namespace explicitly.
        let beta_req = RagQueryRequest {
            query: "BetaVault SharedKernel".to_string(),
            mode: RetrievalMode::GraphLocal,
            namespace: Some("beta".to_string()),
            top_k: 5,
            ..RagQueryRequest::default()
        };
        let unrestricted = query_rag_scoped(&paths, &beta_req, None).unwrap();
        assert_eq!(unrestricted.mode, RetrievalMode::GraphLocal);
        assert!(unrestricted.hits.iter().any(|h| h.chunk.id == "g-beta-1"));
    }

    #[test]
    fn test_query_rag_adaptive_scoped_classifies_intent_and_enforces_isolation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let mut alpha_old = scoped_sample_chunk(
            "alpha-deploy-a-old",
            "alpha",
            "Alpha Deployment Notes",
            "deployment notes for local inference server",
            &["deploy"],
        );
        alpha_old.created_at = "2020-01-01T00:00:00Z".to_string();

        let mut alpha_new = scoped_sample_chunk(
            "alpha-deploy-z-new",
            "alpha",
            "Alpha Deployment Notes",
            "deployment notes for local inference server",
            &["deploy"],
        );
        alpha_new.created_at = (Utc::now() - chrono::Duration::days(1)).to_rfc3339();

        let mut beta_newest = scoped_sample_chunk(
            "beta-deploy-newest",
            "beta",
            "Beta Deployment Notes",
            "deployment notes for local inference server BETA_ADAPTIVE_SECRET",
            &["deploy"],
        );
        beta_newest.created_at = Utc::now().to_rfc3339();

        let alpha_code = scoped_sample_chunk(
            "alpha-code-1",
            "alpha",
            "Alpha Retriever",
            "fn retrieve_adaptive_scoped enforces namespace scope boundaries",
            &["rust"],
        );
        let beta_code = scoped_sample_chunk(
            "beta-code-1",
            "beta",
            "Beta Retriever",
            "fn retrieve_adaptive_scoped BETA_ADAPTIVE_SECRET internal vault",
            &["rust"],
        );

        let alpha_exact = scoped_sample_chunk(
            "alpha-exact-1",
            "alpha",
            "Alpha Spec",
            "atomic write uses quantumquokka checkpointing in alpha",
            &["spec"],
        );
        let beta_exact = scoped_sample_chunk(
            "beta-exact-1",
            "beta",
            "Beta Spec",
            "atomic write uses quantumquokka checkpointing with BETA_ADAPTIVE_SECRET",
            &["spec"],
        );

        write_chunks(
            &paths,
            &[
                alpha_old,
                alpha_new,
                beta_newest,
                alpha_code,
                beta_code,
                alpha_exact,
                beta_exact,
            ],
        );

        let alpha_scopes = ["alpha".to_string()];

        // 1. ExactLookup intent + strict alpha isolation.
        let (exact_resp, exact_intent) = query_rag_adaptive_scoped(
            &paths,
            &RagQueryRequest {
                query: "\"quantumquokka\"".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 5,
                ..RagQueryRequest::default()
            },
            Some(alpha_scopes.as_slice()),
        )
        .unwrap();
        assert_eq!(exact_intent, QueryIntent::ExactLookup);
        assert!(!exact_resp.hits.is_empty());
        assert_eq!(exact_resp.hits[0].chunk.id, "alpha-exact-1");
        assert!(exact_resp.hits.iter().all(|h| h.chunk.namespace == "alpha"));
        assert!(!exact_resp
            .packed_context
            .text
            .contains("BETA_ADAPTIVE_SECRET"));

        // 2. CodeSymbol intent + strict alpha isolation.
        let (code_resp, code_intent) = query_rag_adaptive_scoped(
            &paths,
            &RagQueryRequest {
                query: "fn retrieve_adaptive_scoped".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 5,
                ..RagQueryRequest::default()
            },
            Some(alpha_scopes.as_slice()),
        )
        .unwrap();
        assert_eq!(code_intent, QueryIntent::CodeSymbol);
        assert!(!code_resp.hits.is_empty());
        assert_eq!(code_resp.hits[0].chunk.id, "alpha-code-1");
        assert!(code_resp.hits.iter().all(|h| h.chunk.namespace == "alpha"));
        assert!(!code_resp
            .packed_context
            .text
            .contains("BETA_ADAPTIVE_SECRET"));

        // 3. TemporalRecent intent boosts newer alpha chunk while excluding even-newer beta chunk.
        let (temporal_resp, temporal_intent) = query_rag_adaptive_scoped(
            &paths,
            &RagQueryRequest {
                query: "latest deployment notes".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 5,
                ..RagQueryRequest::default()
            },
            Some(alpha_scopes.as_slice()),
        )
        .unwrap();
        assert_eq!(temporal_intent, QueryIntent::TemporalRecent);
        assert!(temporal_resp.hits.len() >= 2);
        assert_eq!(temporal_resp.hits[0].chunk.id, "alpha-deploy-z-new");
        assert!(temporal_resp
            .hits
            .iter()
            .all(|h| h.chunk.namespace == "alpha"));
        assert!(!temporal_resp
            .packed_context
            .text
            .contains("BETA_ADAPTIVE_SECRET"));

        // 4. Cross-scope explicit namespace request fails closed with Err.
        let forbidden = query_rag_adaptive_scoped(
            &paths,
            &RagQueryRequest {
                query: "latest deployment notes".to_string(),
                namespace: Some("beta".to_string()),
                ..RagQueryRequest::default()
            },
            Some(alpha_scopes.as_slice()),
        );
        assert!(forbidden.is_err());

        // 5. Empty scopes fail closed while preserving intent classification.
        let empty_scopes: &[String] = &[];
        let (empty_resp, empty_intent) = query_rag_adaptive_scoped(
            &paths,
            &RagQueryRequest {
                query: "fn retrieve_adaptive_scoped".to_string(),
                ..RagQueryRequest::default()
            },
            Some(empty_scopes),
        )
        .unwrap();
        assert_eq!(empty_intent, QueryIntent::CodeSymbol);
        assert!(empty_resp.hits.is_empty());

        assert!(query_rag_adaptive_scoped(
            &paths,
            &RagQueryRequest {
                query: "fn retrieve_adaptive_scoped".to_string(),
                namespace: Some("alpha".to_string()),
                ..RagQueryRequest::default()
            },
            Some(empty_scopes),
        )
        .is_err());
    }

    #[test]
    fn test_similar_chunks_scoped_verifies_source_chunk_and_filters_neighbors() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let chunks = vec![
            scoped_sample_chunk(
                "alpha-1",
                "alpha",
                "Rust Hybrid RAG",
                "Hybrid RAG retrieval combining BM25F lexical scoring and dense vector embeddings in Rust.",
                &["rust", "rag"],
            ),
            scoped_sample_chunk(
                "alpha-2",
                "alpha",
                "Rust Vector Search",
                "Dense vector embeddings and BM25F hybrid retrieval architecture in Rust.",
                &["rust", "vector"],
            ),
            // Nearly identical to alpha-1 so it ranks #1 globally in unscoped similarity search.
            scoped_sample_chunk(
                "beta-1",
                "beta",
                "Rust Hybrid RAG",
                "Hybrid RAG retrieval combining BM25F lexical scoring and dense vector embeddings in Rust.",
                &["rust", "rag", "secret"],
            ),
            scoped_sample_chunk(
                "gamma-1",
                "gamma",
                "Isolated Gamma Note",
                "Standalone note in gamma namespace.",
                &["gamma"],
            ),
        ];
        write_chunks(&paths, &chunks);

        // 1. Unrestricted (None) returns cross-namespace neighbors as ranked RagHits.
        let unscoped = similar_chunks_scoped(&paths, "alpha-1", 5, -1.0, None).unwrap();
        assert_eq!(unscoped.len(), 3);
        assert_eq!(unscoped[0].chunk.id, "beta-1");
        assert_eq!(unscoped[0].rank, 1);
        assert_eq!(unscoped[0].citation_id, "[1]");
        assert!((unscoped[0].score - unscoped[0].vector_score).abs() < 1e-12);
        assert!(unscoped[0].bm25_score.abs() < 1e-12);
        assert!(unscoped[0].graph_score.abs() < 1e-12);

        // 2. Scoped to ["alpha"] with top_k=1 filters unauthorized beta-1 BEFORE truncating,
        //    returning alpha-2 as rank 1 with zero cross-namespace leakage.
        let alpha_scopes = ["alpha".to_string()];
        let scoped =
            similar_chunks_scoped(&paths, "alpha-1", 1, -1.0, Some(alpha_scopes.as_slice()))
                .unwrap();
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].chunk.id, "alpha-2");
        assert_eq!(scoped[0].chunk.namespace, "alpha");
        assert_eq!(scoped[0].rank, 1);
        assert_eq!(scoped[0].citation_id, "[1]");

        // Case-insensitive scope matching allows accessing alpha-1.
        let upper_alpha = ["ALPHA".to_string()];
        let scoped_ci =
            similar_chunks_scoped(&paths, "alpha-1", 5, -1.0, Some(upper_alpha.as_slice()))
                .unwrap();
        assert_eq!(scoped_ci.len(), 1);
        assert_eq!(scoped_ci[0].chunk.id, "alpha-2");

        // 3. Unauthorized source chunk_id (in beta) MUST fail closed with Err.
        assert!(
            similar_chunks_scoped(&paths, "beta-1", 5, -1.0, Some(alpha_scopes.as_slice()))
                .is_err()
        );

        // 4. Empty scopes MUST fail closed with Err even for an existing chunk_id.
        let empty_scopes: &[String] = &[];
        assert!(similar_chunks_scoped(&paths, "alpha-1", 5, -1.0, Some(empty_scopes)).is_err());

        // 5. Missing chunk_id fails closed with Err when scoped (no existence oracle),
        //    and returns empty Vec when unrestricted.
        assert!(
            similar_chunks_scoped(&paths, "missing", 5, -1.0, Some(alpha_scopes.as_slice()))
                .is_err()
        );
        assert!(similar_chunks_scoped(&paths, "missing", 5, -1.0, None)
            .unwrap()
            .is_empty());

        // 6. Sole chunk in an allowed namespace returns empty Vec with zero leakage.
        let gamma_scopes = ["gamma".to_string()];
        let gamma_hits =
            similar_chunks_scoped(&paths, "gamma-1", 5, -1.0, Some(gamma_scopes.as_slice()))
                .unwrap();
        assert!(gamma_hits.is_empty());
    }

    #[test]
    fn test_sync_doc_chunks_incremental_add_modify_remove_without_full_reindex() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let c1 = sample_chunk(
            "c1",
            "Alpha Storage Engine",
            "atomic write persistence for second brain",
            &["rust"],
        );
        let c2 = sample_chunk(
            "c2",
            "Legacy Protocol Notes",
            "obsoletequantum legacy token scheduled for removal",
            &["legacy"],
        );
        let c3 = sample_chunk(
            "c3",
            "Mutable Architecture Doc",
            "originalamber version one implementation details",
            &["arch"],
        );
        // Indexed on disk only (absent from chunks.jsonl) and paired with a custom 128-dim
        // vector index so we can prove sync_doc_chunks_incremental mutates persisted indexes
        // in place instead of triggering a full 256-dim re-index via index_brain.
        let sentinel = sample_chunk(
            "sentinel",
            "Preexisting Indexed Sentinel",
            "sentinelonlymarker untouched across incremental sync",
            &["sentinel"],
        );

        let initial_indexed = [c1.clone(), c2, c3, sentinel];
        Bm25Index::build(&initial_indexed).save(&paths).unwrap();
        VectorIndex::build_local(&initial_indexed, 128)
            .save(&paths)
            .unwrap();

        let c3_updated = sample_chunk(
            "c3",
            "Mutable Architecture Doc",
            "refreshedcobalt version two incremental implementation",
            &["arch"],
        );
        let c4 = sample_chunk(
            "c4",
            "Brand New Incremental Doc",
            "brandnewquartz incremental sync target chunk",
            &["rag"],
        );

        write_chunks(&paths, &[c1, c3_updated.clone(), c4.clone()]);

        let removed = ["c2".to_string(), "c3".to_string()];
        let added = [c3_updated, c4];
        let stats = sync_doc_chunks_incremental(&paths, &removed, &added).unwrap();

        let bm25 = Bm25Index::load(&paths)
            .unwrap()
            .expect("bm25 index should persist");
        let vectors = VectorIndex::load(&paths)
            .unwrap()
            .expect("vector index should persist");

        assert_eq!(stats.chunks_indexed, 4);
        assert_eq!(stats.vocab_size, bm25.postings.len());
        assert!((stats.avg_doc_len - bm25.avg_doc_len).abs() < 1e-12);
        assert_eq!(stats.embedding_dim, 128);
        assert_eq!(stats.embedding_provider, "local_hash");
        assert!(!stats.indexed_at.is_empty());

        let persisted_stats = load_stats(&paths).expect("stats.json should be persisted");
        assert_eq!(persisted_stats.chunks_indexed, 4);
        assert_eq!(persisted_stats.vocab_size, stats.vocab_size);
        assert_eq!(persisted_stats.embedding_dim, 128);
        assert_eq!(persisted_stats.embedding_provider, "local_hash");

        // Untouched sentinel remains intact in both indexes (no full re-index).
        assert_eq!(bm25.doc_count(), 4);
        assert_eq!(vectors.len(), 4);
        assert_eq!(bm25.search("sentinelonlymarker", 5).len(), 1);
        assert!(vectors.vector_for("sentinel").is_some());

        // Removed chunk c2 is absent from both indexes; modified c3 and added c4 are present.
        assert!(bm25.search("obsoletequantum", 5).is_empty());
        assert!(vectors.vector_for("c2").is_none());
        assert!(bm25.search("originalamber", 5).is_empty());
        assert_eq!(bm25.search("refreshedcobalt", 5).len(), 1);
        assert!(vectors.vector_for("c3").is_some());
        assert_eq!(bm25.search("brandnewquartz", 5).len(), 1);
        assert!(vectors.vector_for("c4").is_some());

        // End-to-end retrieval hits reflect added, modified, untouched, and removed chunks.
        let added_resp = query_rag(
            &paths,
            &RagQueryRequest {
                query: "brandnewquartz incremental".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!added_resp.hits.is_empty());
        assert_eq!(added_resp.hits[0].chunk.id, "c4");

        let modified_resp = query_rag(
            &paths,
            &RagQueryRequest {
                query: "refreshedcobalt".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!modified_resp.hits.is_empty());
        assert_eq!(modified_resp.hits[0].chunk.id, "c3");

        let untouched_resp = query_rag(
            &paths,
            &RagQueryRequest {
                query: "atomic write persistence".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!untouched_resp.hits.is_empty());
        assert_eq!(untouched_resp.hits[0].chunk.id, "c1");

        let removed_resp = query_rag(
            &paths,
            &RagQueryRequest {
                query: "obsoletequantum".to_string(),
                mode: RetrievalMode::Bm25,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(removed_resp.hits.is_empty());

        let stale_resp = query_rag(
            &paths,
            &RagQueryRequest {
                query: "originalamber".to_string(),
                mode: RetrievalMode::Bm25,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(stale_resp.hits.is_empty());
    }

    #[test]
    fn test_sync_doc_chunks_incremental_noop_and_missing_index_fallback() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // 1. Empty delta on an uninitialized store returns default stats and writes nothing.
        let empty_stats = sync_doc_chunks_incremental(&paths, &[], &[]).unwrap();
        assert_eq!(empty_stats.chunks_indexed, 0);
        assert_eq!(empty_stats.vocab_size, 0);
        assert!(!bm25::bm25_index_path(&paths).exists());
        assert!(!vector::vector_index_path(&paths).exists());
        assert!(!rag_stats_path(&paths).exists());

        // 2. Missing both persisted indexes delegates cleanly to full index_brain(paths).
        let c1 = sample_chunk(
            "c1",
            "Fallback Core",
            "initialpersistedtoken indexed via fallback rebuild",
            &["core"],
        );
        let c2 = sample_chunk(
            "c2",
            "Fallback Added",
            "secondfallbacktoken newly ingested document chunk",
            &["added"],
        );
        write_chunks(&paths, &[c1.clone(), c2.clone()]);

        let rebuilt_stats =
            sync_doc_chunks_incremental(&paths, &[], std::slice::from_ref(&c2)).unwrap();
        assert!(bm25::bm25_index_path(&paths).is_file());
        assert!(vector::vector_index_path(&paths).is_file());
        assert!(rag_stats_path(&paths).is_file());
        assert_eq!(rebuilt_stats.chunks_indexed, 2);
        assert_eq!(rebuilt_stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);
        assert_eq!(rebuilt_stats.embedding_provider, "local_hash");

        let hit_c1 = query_rag(
            &paths,
            &RagQueryRequest {
                query: "initialpersistedtoken".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!hit_c1.hits.is_empty());
        assert_eq!(hit_c1.hits[0].chunk.id, "c1");

        // 3. Empty delta when stats.json already exists returns persisted stats unchanged.
        let noop_stats = sync_doc_chunks_incremental(&paths, &[], &[]).unwrap();
        assert_eq!(noop_stats.chunks_indexed, rebuilt_stats.chunks_indexed);
        assert_eq!(noop_stats.vocab_size, rebuilt_stats.vocab_size);
        assert_eq!(noop_stats.indexed_at, rebuilt_stats.indexed_at);

        // 4. Missing just one persisted index (vectors.json) also falls back to index_brain.
        fs::remove_file(vector::vector_index_path(&paths)).unwrap();
        let c3 = sample_chunk(
            "c3",
            "Partial Missing Rebuild",
            "partialmissingtoken synced after vector index deletion",
            &["rebuild"],
        );
        write_chunks(&paths, &[c1, c2, c3.clone()]);

        let partial_stats =
            sync_doc_chunks_incremental(&paths, &[], std::slice::from_ref(&c3)).unwrap();
        assert!(vector::vector_index_path(&paths).is_file());
        assert_eq!(partial_stats.chunks_indexed, 3);
        assert_eq!(partial_stats.embedding_dim, DEFAULT_LOCAL_EMBEDDING_DIM);

        let hit_c3 = query_rag(
            &paths,
            &RagQueryRequest {
                query: "partialmissingtoken".to_string(),
                mode: RetrievalMode::Hybrid,
                top_k: 3,
                ..RagQueryRequest::default()
            },
        )
        .unwrap();
        assert!(!hit_c3.hits.is_empty());
        assert_eq!(hit_c3.hits[0].chunk.id, "c3");
    }
}
