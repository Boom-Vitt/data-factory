//! Hybrid RAG engine for the PanyaForge Second Brain.
//!
//! Coordinates BM25F lexical indexing ([`bm25`]), deterministic local / OpenAI-compatible
//! dense vector indexing ([`vector`]), Thai/English/code tokenization ([`tokenizer`]),
//! hybrid RRF + MMR retrieval ([`retriever`]), and token-budgeted context packing ([`packer`]).

pub mod bm25;
pub mod packer;
pub mod retriever;
pub mod tokenizer;
pub mod vector;

use crate::brain::types::{
    BrainChunk, EmbeddingConfig, RagIndexStats, RagQueryRequest, RagQueryResponse,
};
use crate::config::{atomic_write, StorePaths};
use anyhow::{Context, Result};
use bm25::Bm25Index;
use chrono::Utc;
use std::collections::{hash_map::Entry, HashMap};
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

/// Loads all Second Brain chunks, builds the BM25F and local 256-d vector indexes,
/// and persists both indexes along with `stats.json` atomically.
pub fn index_brain(paths: &StorePaths) -> Result<RagIndexStats> {
    let chunks = crate::brain::ingest::load_chunks(paths)?;
    index_chunks_local(paths, &chunks)
}

/// Loads all Second Brain chunks, builds the BM25F index and a vector index configured
/// by `cfg` (`openai_compat` with automatic fallback to `local_hash`), and persists
/// both indexes along with `stats.json` atomically.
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
    Ok(retriever::retrieve_adaptive(&chunks, &bm25, &vectors, req))
}

/// Finds up to `top_k` (clamped to `1..=50`) chunks semantically similar to `chunk_id`
/// with cosine similarity at least `min_similarity`.
///
/// Loads chunks together with the persisted vector index, building and saving a local
/// vector index on demand if it is missing or empty while chunks exist.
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

    let vectors = match VectorIndex::load(paths)? {
        Some(idx) if !idx.is_empty() => idx,
        _ => {
            let idx = VectorIndex::build_local(&chunks, DEFAULT_LOCAL_EMBEDDING_DIM);
            idx.save(paths)?;
            idx
        }
    };

    let matches = vectors.similar_chunks(chunk_id, top_k.clamp(1, 50), min_similarity);
    if matches.is_empty() {
        return Ok(Vec::new());
    }

    let mut chunks_by_id: HashMap<String, BrainChunk> = chunks
        .into_iter()
        .map(|chunk| (chunk.id.clone(), chunk))
        .collect();

    Ok(matches
        .into_iter()
        .filter_map(|(id, score)| chunks_by_id.remove(&id).map(|chunk| (chunk, score)))
        .collect())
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

/// Incrementally upserts `new_chunks` into the persisted BM25F and local vector
/// indexes without rebuilding the full corpus when both indexes already exist on disk.
///
/// If either index is missing on disk, falls back to building both indexes from
/// `crate::brain::ingest::load_chunks(paths)` merged with any unpersisted or updated
/// entries in `new_chunks`, saves both atomically, refreshes `stats.json`, and returns
/// the updated [`RagIndexStats`].
pub fn upsert_chunks_into_indexes(
    paths: &StorePaths,
    new_chunks: &[BrainChunk],
) -> Result<RagIndexStats> {
    let started = Instant::now();
    match (Bm25Index::load(paths)?, VectorIndex::load(paths)?) {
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
    let bm25 = Bm25Index::build(chunks);
    let vector = VectorIndex::build_with_config(chunks, cfg).await;
    persist_indexes_and_stats(paths, &bm25, &vector, started)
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

fn load_or_build_indexes(
    paths: &StorePaths,
    chunks: &[BrainChunk],
) -> Result<(Bm25Index, VectorIndex)> {
    let mut rebuilt = false;
    let build_started = Instant::now();

    let bm25 = match Bm25Index::load(paths)? {
        Some(idx) if idx.doc_count() > 0 => idx,
        _ => {
            let idx = Bm25Index::build(chunks);
            idx.save(paths)?;
            rebuilt = true;
            idx
        }
    };

    let vector = match VectorIndex::load(paths)? {
        Some(idx) if !idx.is_empty() => idx,
        _ => {
            let idx = VectorIndex::build_local(chunks, DEFAULT_LOCAL_EMBEDDING_DIM);
            idx.save(paths)?;
            rebuilt = true;
            idx
        }
    };

    if rebuilt || !rag_stats_path(paths).exists() {
        save_stats(paths, &bm25, &vector, build_started)?;
    }

    Ok((bm25, vector))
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
    Ok(retriever::retrieve_hybrid(chunks, &bm25, &vector, req))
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
    use crate::brain::types::{BrainDocKind, RetrievalMode};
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
}
