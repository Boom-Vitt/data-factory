use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{FromRef, Path, Query, State};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::brain::memory::UpdateMemoryRequest;
use crate::brain::types::{
    BrainChunk, BrainDatasetExportConfig, BrainDatasetExportResult, BrainDocKind, BrainDocument,
    BrainIngestConfig, BrainIngestReport, BrainOverview, BrainProxyChatRequest, EmbeddingConfig,
    EntityType, GraphBuildReport, GraphCommunity, GraphPathResult, GraphQueryRequest,
    GraphQueryResponse, KnowledgeGraphSnapshot, MemoryItem, RagEvalCase, RagEvalReport,
    RagIndexStats, RagQueryRequest, RagQueryResponse, RecallQuery, RememberRequest, RetrievalMode,
};
use crate::config::StorePaths;
use crate::graphrag::graph::{UiGraphEdge, UiGraphNode};

use super::{ApiError, AppState};

const DEFAULT_TOP_K: usize = 10;
const MAX_TOP_K: usize = 100;
const DEFAULT_SIMILAR_TOP_K: usize = 5;
const DEFAULT_MIN_SIMILARITY: f64 = 0.0;
const DEFAULT_LOCAL_EMBEDDING_DIM: usize = 256;
const DEFAULT_HOPS: usize = 2;
const MAX_HOPS: usize = 4;
const MAX_GRAPH_NODES: usize = 500;
const DEFAULT_SNAPSHOT_MAX_NODES: usize = 150;
const DEFAULT_NEIGHBORS_MAX_NODES: usize = 50;
const DEFAULT_MERMAID_MAX_NODES: usize = 60;
const MAX_LIMIT: usize = 200;
const DEFAULT_TIMELINE_LIMIT: usize = 50;
const DEFAULT_DOCUMENTS_LIMIT: usize = 50;
const DEFAULT_COMMUNITIES_LIMIT: usize = 50;
const DEFAULT_AUTO_EVAL_CASES: usize = 10;
const MAX_EVAL_CASES: usize = 200;
const MAX_ID_LEN: usize = 128;
const MAX_TIMESTAMP_LEN: usize = 64;
const MAX_EMBEDDING_DIM: usize = 2_048;
const MAX_INGEST_PATHS: usize = 32;
const MAX_INGEST_FILES: usize = 100_000;
const MAX_INGEST_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_METADATA_ENTRIES: usize = 64;
const MAX_TTL_DAYS: u32 = crate::brain::memory::MAX_TTL_DAYS;
const MAX_EXPORT_EXAMPLES: usize = 50_000;
const DEFAULT_EXPORT_ALL_MAX_EXAMPLES: usize = 500;
const DEFAULT_MCP_SFT_MAX_EXAMPLES: usize = 500;
const DEFAULT_CONFLICT_THRESHOLD: f64 = 0.5;
const DEFAULT_BRIDGES_LIMIT: usize = 20;
const DEFAULT_GRAPH_SEARCH_LIMIT: usize = 20;
const DEFAULT_RAG_SUGGEST_LIMIT: usize = 10;
const DEFAULT_COMPARE_MODES_CASES: usize = 12;
const DEFAULT_RAG_HEALTH_TOP_TERMS: usize = 25;
const DEFAULT_MCP_PORT: u16 = 7860;

#[derive(Clone)]
struct BrainState(StorePaths);

impl FromRef<AppState> for BrainState {
    fn from_ref(state: &AppState) -> Self {
        Self(state.paths.clone())
    }
}

impl FromRef<Arc<AppState>> for BrainState {
    fn from_ref(state: &Arc<AppState>) -> Self {
        Self(state.paths.clone())
    }
}

/// Export all Second Brain, Hybrid RAG, Knowledge Graph, Bridge, MCP client,
/// and OpenAI-compatible RAG proxy routes keyed on `AppState`.
pub fn routes() -> Router<AppState> {
    build_routes()
}

/// Export the same route set keyed on `Arc<AppState>`, matching the sibling
/// route modules (`routes_data`, `routes_train`, `routes_hf`, `routes_deploy`).
pub fn router() -> Router<Arc<AppState>> {
    build_routes()
}

fn build_routes<S>() -> Router<S>
where
    S: Clone + Send + Sync + 'static,
    BrainState: FromRef<S>,
{
    Router::new()
        // Second Brain Vault
        .route("/api/brain/overview", get(get_overview))
        .route("/api/brain/readiness", get(get_brain_readiness))
        .route("/api/brain/memories", get(get_memories))
        .route("/api/brain/memories/markdown", get(get_memories_markdown))
        .route("/api/brain/memory-stats", get(get_memory_stats))
        .route("/api/brain/conflicts", get(get_brain_conflicts))
        .route("/api/brain/backup", post(post_brain_backup))
        .route("/api/brain/remember", post(post_remember))
        .route("/api/brain/recall", post(post_recall))
        .route("/api/brain/memories/:id/pin", post(post_pin_memory))
        .route(
            "/api/brain/memories/:id",
            patch(patch_memory).delete(delete_memory),
        )
        .route("/api/brain/ingest", post(post_ingest))
        .route("/api/brain/timeline", get(get_timeline))
        .route("/api/brain/documents", get(get_documents))
        // Hybrid RAG
        .route("/api/rag/index", post(post_rag_index))
        .route("/api/rag/query", post(post_rag_query))
        .route("/api/rag/similar/:chunk_id", get(get_rag_similar))
        .route("/api/rag/health", get(get_rag_health))
        .route("/api/rag/suggest", get(get_rag_suggest))
        // Knowledge Graph & GraphRAG
        .route("/api/graph/build", post(post_graph_build))
        .route("/api/graph/snapshot", get(get_graph_snapshot))
        .route("/api/graph/query", post(post_graph_query))
        .route("/api/graph/search", get(get_graph_search))
        .route("/api/graph/neighbors", get(get_graph_neighbors))
        .route("/api/graph/path", get(get_graph_path))
        .route("/api/graph/communities", get(get_graph_communities))
        .route("/api/graph/bridges", get(get_graph_bridges))
        .route("/api/graph/temporal", get(get_graph_temporal))
        .route("/api/graph/export/mermaid", get(get_graph_export_mermaid))
        .route("/api/graph/export/graphml", get(get_graph_export_graphml))
        // Second Brain <-> Data Factory Bridge & OpenAI RAG Proxy
        .route("/api/bridge/export-dataset", post(post_bridge_export_dataset))
        .route("/api/bridge/export-all", post(post_bridge_export_all))
        .route("/api/bridge/export-mcp-sft", post(post_bridge_export_mcp_sft))
        .route("/api/bridge/eval", post(post_bridge_eval))
        .route("/api/bridge/compare-modes", post(post_bridge_compare_modes))
        .route("/api/mcp/clients", get(get_mcp_clients))
        .route("/v1/models", get(get_v1_models))
        .route("/v1/chat/completions", post(post_v1_chat_completions))
        .route("/v1/embeddings", post(post_v1_embeddings))
}

// --- Request & Response DTOs ------------------------------------------------

fn default_true() -> bool {
    true
}

fn default_eval_top_k() -> usize {
    DEFAULT_TOP_K
}

fn default_auto_eval_cases() -> usize {
    DEFAULT_AUTO_EVAL_CASES
}

#[derive(Debug, Deserialize, Default)]
struct ListMemoriesQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    include_expired: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
struct MemoryConflictsQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    threshold: Option<f64>,
}

#[derive(Debug, Deserialize, Default)]
struct MemoriesMarkdownQuery {
    #[serde(default)]
    namespace: Option<String>,
}

#[derive(Debug, Deserialize)]
struct PinMemoryRequest {
    pinned: bool,
}

#[derive(Debug, Deserialize)]
struct BrainIngestApiRequest {
    #[serde(flatten)]
    config: BrainIngestConfig,
    #[serde(default = "default_true")]
    auto_index_rag: bool,
    #[serde(default = "default_true")]
    auto_build_graph: bool,
}

impl Default for BrainIngestApiRequest {
    fn default() -> Self {
        Self {
            config: BrainIngestConfig::default(),
            auto_index_rag: true,
            auto_build_graph: true,
        }
    }
}

#[derive(Debug, Serialize)]
struct BrainIngestApiResponse {
    report: BrainIngestReport,
    rag_stats: Option<RagIndexStats>,
    graph_report: Option<GraphBuildReport>,
}

#[derive(Debug, Deserialize, Default)]
struct TimelineQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct DocumentsQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct RagSimilarQuery {
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    min_similarity: Option<f64>,
}

#[derive(Debug, Deserialize, Default)]
struct RagSuggestQuery {
    #[serde(default)]
    prefix: String,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Serialize)]
struct SimilarChunkHit {
    chunk: BrainChunk,
    similarity: f64,
}

#[derive(Debug, Deserialize, Default)]
struct GraphSearchQuery {
    #[serde(default)]
    q: String,
    #[serde(default)]
    entity_type: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct GraphSnapshotQuery {
    #[serde(default)]
    max_nodes: Option<usize>,
    #[serde(default)]
    entity_type: Option<String>,
    #[serde(default)]
    community_id: Option<usize>,
}

#[derive(Debug, Serialize)]
struct GraphSnapshotResponse {
    version: u32,
    built_at: String,
    total_entities: usize,
    total_edges: usize,
    total_communities: usize,
    truncated: bool,
    nodes: Vec<UiGraphNode>,
    edges: Vec<UiGraphEdge>,
    communities: Vec<GraphCommunity>,
    health: Value,
}

#[derive(Debug, Deserialize)]
struct GraphNeighborsQuery {
    entity: String,
    #[serde(default)]
    max_hops: Option<usize>,
    #[serde(default)]
    max_nodes: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GraphPathQuery {
    from: String,
    to: String,
    #[serde(default)]
    max_hops: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct CommunitiesQuery {
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct GraphBridgesQuery {
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct GraphTemporalQuery {
    #[serde(default)]
    after: Option<String>,
    #[serde(default)]
    before: Option<String>,
    #[serde(default)]
    max_nodes: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct MermaidExportQuery {
    #[serde(default)]
    max_nodes: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct BridgeExportAllRequest {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    max_examples_per_format: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct BridgeExportMcpSftRequest {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    max_examples: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct BridgeCompareModesRequest {
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_cases: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct BridgeEvalRequest {
    #[serde(default)]
    mode: RetrievalMode,
    #[serde(default = "default_eval_top_k")]
    top_k: usize,
    #[serde(default = "default_auto_eval_cases")]
    max_auto_cases: usize,
    #[serde(default)]
    cases: Vec<RagEvalCase>,
}

impl Default for BridgeEvalRequest {
    fn default() -> Self {
        Self {
            mode: RetrievalMode::Hybrid,
            top_k: DEFAULT_TOP_K,
            max_auto_cases: DEFAULT_AUTO_EVAL_CASES,
            cases: Vec::new(),
        }
    }
}

#[derive(Debug, Deserialize, Default)]
struct McpClientsQuery {
    #[serde(default)]
    port: Option<u16>,
}

// --- Second Brain Vault Handlers --------------------------------------------

async fn get_overview(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<BrainOverview>, ApiError> {
    let overview = run_blocking(move || {
        crate::brain::brain_overview(&paths).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(overview))
}

async fn get_brain_readiness(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<Value>, ApiError> {
    let readiness = run_blocking(move || {
        let stats = crate::profile::load_or_compute_profile(&paths).map_err(ApiError::internal)?;
        Ok(crate::profile::build_second_brain_readiness(&paths, &stats))
    })
    .await?;
    Ok(Json(readiness))
}

async fn get_memories(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<ListMemoriesQuery>,
) -> Result<Json<Value>, ApiError> {
    let namespace = validate_optional_no_nul(params.namespace.as_deref(), "namespace")?;
    let include_expired = params.include_expired.unwrap_or(false);

    let (memories, namespaces) = run_blocking(move || {
        let memories = crate::brain::list_memories(&paths, namespace.as_deref(), include_expired)
            .map_err(ApiError::internal)?;
        let namespaces = crate::brain::list_namespaces(&paths).map_err(ApiError::internal)?;
        Ok((memories, namespaces))
    })
    .await?;

    Ok(Json(json!({
        "memories": memories,
        "namespaces": namespaces,
    })))
}

async fn get_memory_stats(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<Value>, ApiError> {
    let stats = run_blocking(move || {
        crate::brain::memory::memory_stats(&paths).map_err(ApiError::internal)
    })
    .await?;

    let total: usize = stats.iter().map(|s| s.total).sum();
    let active: usize = stats.iter().map(|s| s.active).sum();
    let pinned: usize = stats.iter().map(|s| s.pinned).sum();
    let superseded: usize = stats.iter().map(|s| s.superseded).sum();
    let expired: usize = stats.iter().map(|s| s.expired).sum();

    Ok(Json(json!({
        "namespaces": stats,
        "total": total,
        "active": active,
        "pinned": pinned,
        "superseded": superseded,
        "expired": expired,
    })))
}

async fn get_memories_markdown(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<MemoriesMarkdownQuery>,
) -> Result<([(HeaderName, HeaderValue); 1], String), ApiError> {
    let namespace = validate_optional_no_nul(params.namespace.as_deref(), "namespace")?;

    let markdown = run_blocking(move || {
        crate::brain::memory::export_memories_markdown(&paths, namespace.as_deref())
            .map_err(ApiError::internal)
    })
    .await?;

    Ok((
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/markdown; charset=utf-8"),
        )],
        markdown,
    ))
}

async fn get_brain_conflicts(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<MemoryConflictsQuery>,
) -> Result<Json<Value>, ApiError> {
    let namespace = validate_optional_no_nul(params.namespace.as_deref(), "namespace")?;
    let threshold = params.threshold.unwrap_or(DEFAULT_CONFLICT_THRESHOLD);
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(ApiError::bad_request(
            "threshold must be a finite number within 0.0..=1.0",
        ));
    }

    let conflicts = run_blocking(move || {
        crate::brain::memory::find_potential_conflicts(&paths, namespace.as_deref(), threshold)
            .map_err(ApiError::internal)
    })
    .await?;

    let count = conflicts.len();
    Ok(Json(json!({
        "threshold": threshold,
        "count": count,
        "conflicts": conflicts,
    })))
}

async fn post_brain_backup(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<Value>, ApiError> {
    let (out_path, bundle) = run_blocking(move || {
        let ts = Utc::now().format("%Y%m%dT%H%M%SZ");
        let out_path = paths
            .exports
            .join(format!("panyaforge_brain_backup_{ts}.json"));
        let bundle =
            crate::brain::export_brain_bundle(&paths, &out_path).map_err(ApiError::internal)?;
        Ok((out_path, bundle))
    })
    .await?;

    Ok(Json(json!({
        "path": out_path.display().to_string(),
        "memories": bundle.memories.len(),
        "documents": bundle.documents.len(),
        "version": bundle.version,
        "exported_at": bundle.exported_at,
    })))
}

async fn post_remember(
    State(BrainState(paths)): State<BrainState>,
    Json(req): Json<RememberRequest>,
) -> Result<Json<MemoryItem>, ApiError> {
    validate_remember_request(&req)?;

    let item = run_blocking(move || {
        let item = crate::brain::remember(&paths, req)
            .map_err(|err| ApiError::bad_request(err.to_string()))?;
        let synced_chunk = crate::brain::ingest::sync_memory_to_corpus(&paths, &item).ok();
        if crate::rag::bm25::bm25_index_path(&paths).is_file() {
            let chunk = synced_chunk.unwrap_or_else(|| crate::brain::chunker::chunk_memory(&item));
            let _ = crate::rag::upsert_chunks_into_indexes(&paths, &[chunk]);
        }
        Ok(item)
    })
    .await?;
    Ok(Json(item))
}

async fn post_recall(
    State(BrainState(paths)): State<BrainState>,
    Json(query): Json<RecallQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_recall_query(&query)?;

    let hits = run_blocking(move || {
        crate::brain::recall(&paths, &query).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(json!({ "hits": hits })))
}

async fn post_pin_memory(
    State(BrainState(paths)): State<BrainState>,
    Path(id): Path<String>,
    Json(req): Json<PinMemoryRequest>,
) -> Result<Json<MemoryItem>, ApiError> {
    let clean_id = validate_id(&id, "memory id")?;
    let pinned = req.pinned;

    let item = run_blocking(move || {
        crate::brain::set_pinned(&paths, &clean_id, pinned)
            .map_err(ApiError::internal)?
            .ok_or_else(|| ApiError::not_found(format!("memory not found: {clean_id}")))
    })
    .await?;
    Ok(Json(item))
}

async fn patch_memory(
    State(BrainState(paths)): State<BrainState>,
    Path(id): Path<String>,
    Json(patch): Json<UpdateMemoryRequest>,
) -> Result<Json<MemoryItem>, ApiError> {
    let clean_id = validate_id(&id, "memory id")?;
    validate_update_memory_request(&patch)?;

    let item = run_blocking(move || {
        let old_chunk_ids = collect_memory_chunk_ids(&paths, &clean_id);
        let updated = crate::brain::memory::update_memory(&paths, &clean_id, patch)
            .map_err(|err| {
                let msg = err.to_string();
                if msg.to_ascii_lowercase().contains("must not be empty") {
                    ApiError::bad_request(msg)
                } else {
                    ApiError::internal(msg)
                }
            })?
            .ok_or_else(|| ApiError::not_found(format!("memory not found: {clean_id}")))?;

        let synced_chunk = crate::brain::ingest::sync_memory_to_corpus(&paths, &updated).ok();
        let new_chunk =
            synced_chunk.unwrap_or_else(|| crate::brain::chunker::chunk_memory(&updated));
        for old_id in old_chunk_ids {
            if old_id != new_chunk.id {
                let _ = crate::rag::remove_chunk_from_indexes(&paths, &old_id);
            }
        }
        if crate::rag::bm25::bm25_index_path(&paths).is_file() {
            let _ = crate::rag::upsert_chunks_into_indexes(&paths, &[new_chunk]);
        }
        Ok(updated)
    })
    .await?;
    Ok(Json(item))
}

async fn delete_memory(
    State(BrainState(paths)): State<BrainState>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let clean_id = validate_id(&id, "memory id")?;
    let id_for_resp = clean_id.clone();

    run_blocking(move || {
        let chunk_ids = collect_memory_chunk_ids(&paths, &clean_id);
        let deleted = crate::brain::forget(&paths, &clean_id).map_err(ApiError::internal)?;
        if !deleted {
            return Err(ApiError::not_found(format!("memory not found: {clean_id}")));
        }
        let _ = crate::brain::ingest::remove_memory_from_corpus(&paths, &clean_id);
        for chunk_id in chunk_ids {
            let _ = crate::rag::remove_chunk_from_indexes(&paths, &chunk_id);
        }
        Ok(())
    })
    .await?;

    Ok(Json(json!({
        "deleted": true,
        "id": id_for_resp,
    })))
}

async fn post_ingest(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<BrainIngestApiResponse>, ApiError> {
    let req: BrainIngestApiRequest = parse_optional_json(&body)?;
    validate_ingest_config(&req.config)?;

    let resp = run_blocking(move || {
        let report =
            crate::brain::ingest_brain(&paths, &req.config).map_err(ApiError::internal)?;
        let rag_stats = if req.auto_index_rag {
            Some(crate::rag::index_brain(&paths).map_err(ApiError::internal)?)
        } else {
            None
        };
        let graph_report = if req.auto_build_graph {
            Some(crate::graphrag::build_graph_from_brain(&paths).map_err(ApiError::internal)?)
        } else {
            None
        };
        Ok(BrainIngestApiResponse {
            report,
            rag_stats,
            graph_report,
        })
    })
    .await?;

    Ok(Json(resp))
}

async fn get_timeline(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<TimelineQuery>,
) -> Result<Json<Value>, ApiError> {
    let namespace = validate_optional_no_nul(params.namespace.as_deref(), "namespace")?;
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_TIMELINE_LIMIT))?;

    let entries = run_blocking(move || {
        crate::brain::build_timeline(&paths, namespace.as_deref(), limit)
            .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(json!({ "entries": entries })))
}

async fn get_documents(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<DocumentsQuery>,
) -> Result<Json<Value>, ApiError> {
    let namespace = validate_optional_no_nul(params.namespace.as_deref(), "namespace")?;
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_DOCUMENTS_LIMIT))?;

    let (documents, total) = run_blocking(move || {
        let mut docs = crate::brain::load_documents(&paths).map_err(ApiError::internal)?;
        if let Some(ns) = namespace.as_deref() {
            docs.retain(|doc| doc.namespace.trim().eq_ignore_ascii_case(ns));
        }
        docs.sort_by(compare_documents_newest_first);
        let total = docs.len();
        docs.truncate(limit);
        Ok((docs, total))
    })
    .await?;

    Ok(Json(json!({
        "documents": documents,
        "total": total,
    })))
}

// --- Hybrid RAG Handlers ----------------------------------------------------

async fn post_rag_index(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<RagIndexStats>, ApiError> {
    let cfg_opt: Option<EmbeddingConfig> = parse_optional_json_opt(&body)?;
    if let Some(cfg) = cfg_opt {
        validate_embedding_config(&cfg)?;
        let is_default_local =
            cfg.provider.trim().eq_ignore_ascii_case("local_hash") && cfg.dim == 256;
        let stats = if is_default_local {
            run_blocking(move || crate::rag::index_brain(&paths).map_err(ApiError::internal))
                .await?
        } else {
            crate::rag::index_brain_with_config(&paths, &cfg)
                .await
                .map_err(ApiError::internal)?
        };
        Ok(Json(stats))
    } else {
        let stats =
            run_blocking(move || crate::rag::index_brain(&paths).map_err(ApiError::internal))
                .await?;
        Ok(Json(stats))
    }
}

async fn post_rag_query(
    State(BrainState(paths)): State<BrainState>,
    Json(req): Json<RagQueryRequest>,
) -> Result<Json<RagQueryResponse>, ApiError> {
    validate_rag_query(&req)?;

    let resp = run_blocking(move || {
        crate::rag::query_rag(&paths, &req).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(resp))
}

async fn get_rag_similar(
    State(BrainState(paths)): State<BrainState>,
    Path(chunk_id): Path<String>,
    Query(params): Query<RagSimilarQuery>,
) -> Result<Json<Value>, ApiError> {
    let clean_id = validate_id(&chunk_id, "chunk_id")?;
    let top_k = validate_top_k(params.top_k.unwrap_or(DEFAULT_SIMILAR_TOP_K))?;
    let min_similarity = params.min_similarity.unwrap_or(DEFAULT_MIN_SIMILARITY);
    if !min_similarity.is_finite() || !(-1.0..=1.0).contains(&min_similarity) {
        return Err(ApiError::bad_request(
            "min_similarity must be a finite number within -1.0..=1.0",
        ));
    }

    let id_for_resp = clean_id.clone();
    let hits = run_blocking(move || {
        let chunks = crate::brain::load_chunks(&paths).map_err(ApiError::internal)?;
        let chunk_map: HashMap<&str, &BrainChunk> =
            chunks.iter().map(|c| (c.id.as_str(), c)).collect();
        if !chunk_map.contains_key(clean_id.as_str()) {
            return Err(ApiError::not_found(format!("chunk not found: {clean_id}")));
        }

        let vector_index = match crate::rag::vector::VectorIndex::load(&paths)
            .map_err(ApiError::internal)?
        {
            Some(idx) if !idx.is_empty() && idx.vector_for(&clean_id).is_some() => idx,
            _ => {
                let idx = crate::rag::vector::VectorIndex::build_local(
                    &chunks,
                    DEFAULT_LOCAL_EMBEDDING_DIM,
                );
                let _ = idx.save(&paths);
                idx
            }
        };

        let similar_ids = vector_index.similar_chunks(&clean_id, top_k, min_similarity);
        let results: Vec<SimilarChunkHit> = similar_ids
            .into_iter()
            .filter_map(|(id, similarity)| {
                chunk_map.get(id.as_str()).map(|chunk| SimilarChunkHit {
                    chunk: (*chunk).clone(),
                    similarity,
                })
            })
            .collect();
        Ok(results)
    })
    .await?;

    Ok(Json(json!({
        "chunk_id": id_for_resp,
        "top_k": top_k,
        "min_similarity": min_similarity,
        "similar": hits,
    })))
}

async fn get_rag_health(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<Value>, ApiError> {
    let payload = run_blocking(move || {
        let bm25 = crate::rag::bm25::Bm25Index::load(&paths).map_err(ApiError::internal)?;
        let vector = crate::rag::vector::VectorIndex::load(&paths).map_err(ApiError::internal)?;
        let stats = crate::rag::load_stats(&paths);

        let bm25_loaded = bm25.is_some();
        let bm25_doc_count = bm25
            .as_ref()
            .map_or(0, crate::rag::bm25::Bm25Index::doc_count);
        let bm25_vocab_size = bm25
            .as_ref()
            .map_or(0, crate::rag::bm25::Bm25Index::vocab_size);
        let top_terms: Vec<Value> = bm25
            .as_ref()
            .map_or_else(Vec::new, |idx| idx.top_terms(DEFAULT_RAG_HEALTH_TOP_TERMS))
            .into_iter()
            .map(|(term, doc_freq)| json!({ "term": term, "doc_freq": doc_freq }))
            .collect();

        let vector_loaded = vector.is_some();
        let vector_health = vector.as_ref().map_or_else(
            || crate::rag::vector::VectorIndex::default().health(),
            crate::rag::vector::VectorIndex::health,
        );

        Ok(json!({
            "stats": stats,
            "bm25_loaded": bm25_loaded,
            "bm25_doc_count": bm25_doc_count,
            "bm25_vocab_size": bm25_vocab_size,
            "top_terms": top_terms,
            "vector_loaded": vector_loaded,
            "vector_health": vector_health,
        }))
    })
    .await?;

    Ok(Json(payload))
}

async fn get_rag_suggest(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<RagSuggestQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_no_nul(&params.prefix, "prefix")?;
    let prefix = params.prefix.trim().to_string();
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_RAG_SUGGEST_LIMIT))?;
    let prefix_for_resp = prefix.clone();

    let suggestions = run_blocking(move || {
        let bm25 = crate::rag::bm25::Bm25Index::load(&paths).map_err(ApiError::internal)?;
        let items: Vec<Value> = bm25
            .as_ref()
            .map_or_else(Vec::new, |idx| idx.suggest_terms(&prefix, limit))
            .into_iter()
            .map(|(term, doc_freq)| json!({ "term": term, "doc_freq": doc_freq }))
            .collect();
        Ok(items)
    })
    .await?;

    let count = suggestions.len();
    Ok(Json(json!({
        "prefix": prefix_for_resp,
        "limit": limit,
        "count": count,
        "suggestions": suggestions,
    })))
}

// --- Knowledge Graph & GraphRAG Handlers ------------------------------------

async fn post_graph_build(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<GraphBuildReport>, ApiError> {
    let report = run_blocking(move || {
        crate::graphrag::build_graph_from_brain(&paths).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(report))
}

async fn get_graph_snapshot(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<GraphSnapshotQuery>,
) -> Result<Json<GraphSnapshotResponse>, ApiError> {
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_SNAPSHOT_MAX_NODES))?;
    let entity_type = match params.entity_type.as_deref() {
        Some(raw) => parse_entity_type(raw)?,
        None => None,
    };
    let community_id = params.community_id;

    let resp = run_blocking(move || {
        let snapshot =
            crate::graphrag::load_or_build_graph(&paths).map_err(ApiError::internal)?;
        Ok(build_graph_snapshot_response(
            &snapshot,
            max_nodes,
            entity_type,
            community_id,
        ))
    })
    .await?;

    Ok(Json(resp))
}

async fn post_graph_query(
    State(BrainState(paths)): State<BrainState>,
    Json(req): Json<GraphQueryRequest>,
) -> Result<Json<GraphQueryResponse>, ApiError> {
    validate_graph_query(&req)?;

    let resp = run_blocking(move || {
        crate::graphrag::query_graphrag(&paths, &req).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(resp))
}

async fn get_graph_search(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<GraphSearchQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_no_nul(&params.q, "q")?;
    let query = params.q.trim().to_string();
    let entity_type = match params.entity_type.as_deref() {
        Some(raw) => parse_entity_type(raw)?,
        None => None,
    };
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_GRAPH_SEARCH_LIMIT))?;
    let query_for_resp = query.clone();
    let entity_type_for_resp = entity_type.as_ref().map(EntityType::as_str);

    let entities = run_blocking(move || {
        crate::graphrag::search_graph_entities(&paths, &query, entity_type, limit)
            .map_err(ApiError::internal)
    })
    .await?;

    let count = entities.len();
    Ok(Json(json!({
        "query": query_for_resp,
        "entity_type": entity_type_for_resp,
        "limit": limit,
        "count": count,
        "entities": entities,
    })))
}

async fn get_graph_neighbors(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<GraphNeighborsQuery>,
) -> Result<Json<Value>, ApiError> {
    validate_no_nul(&params.entity, "entity")?;
    let entity = params.entity.trim().to_string();
    if entity.is_empty() {
        return Err(ApiError::bad_request("entity must not be empty"));
    }
    let max_hops = validate_max_hops(params.max_hops.unwrap_or(DEFAULT_HOPS))?;
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_NEIGHBORS_MAX_NODES))?;

    let (entities, edges) = run_blocking(move || {
        crate::graphrag::get_entity_neighbors(&paths, &entity, max_hops, max_nodes)
            .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(json!({
        "entities": entities,
        "edges": edges,
    })))
}

async fn get_graph_path(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<GraphPathQuery>,
) -> Result<Json<GraphPathResult>, ApiError> {
    validate_no_nul(&params.from, "from")?;
    validate_no_nul(&params.to, "to")?;
    let from = params.from.trim().to_string();
    let to = params.to.trim().to_string();
    if from.is_empty() {
        return Err(ApiError::bad_request("from must not be empty"));
    }
    if to.is_empty() {
        return Err(ApiError::bad_request("to must not be empty"));
    }
    let max_hops = validate_max_hops(params.max_hops.unwrap_or(DEFAULT_HOPS))?;

    let result = run_blocking(move || {
        crate::graphrag::find_entity_path(&paths, &from, &to, max_hops).map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(result))
}

async fn get_graph_communities(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<CommunitiesQuery>,
) -> Result<Json<Value>, ApiError> {
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_COMMUNITIES_LIMIT))?;

    let communities = run_blocking(move || {
        crate::graphrag::list_communities(&paths, limit).map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(json!({ "communities": communities })))
}

async fn get_graph_bridges(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<GraphBridgesQuery>,
) -> Result<Json<Value>, ApiError> {
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_BRIDGES_LIMIT))?;

    let (built_at, bridges) = run_blocking(move || {
        let snapshot =
            crate::graphrag::load_or_build_graph(&paths).map_err(ApiError::internal)?;
        let bridges = crate::graphrag::graph::find_bridge_entities(&snapshot, limit);
        Ok((snapshot.built_at, bridges))
    })
    .await?;

    let count = bridges.len();
    Ok(Json(json!({
        "built_at": built_at,
        "limit": limit,
        "count": count,
        "bridges": bridges,
    })))
}

async fn get_graph_temporal(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<GraphTemporalQuery>,
) -> Result<Json<Value>, ApiError> {
    let (after, before) =
        validate_temporal_bounds(params.after.as_deref(), params.before.as_deref())?;
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_SNAPSHOT_MAX_NODES))?;

    let payload = run_blocking(move || {
        let snapshot =
            crate::graphrag::load_or_build_graph(&paths).map_err(ApiError::internal)?;
        let filtered = crate::graphrag::graph::filter_graph_by_time_range(
            &snapshot,
            after.as_deref(),
            before.as_deref(),
        );
        let ui = crate::graphrag::graph::build_ui_graph_payload(&filtered, max_nodes, None, None);
        let health = crate::graphrag::community::graph_health_metrics(&filtered);
        let truncated = filtered.entities.len() > ui.nodes.len();

        Ok(json!({
            "version": filtered.version,
            "built_at": filtered.built_at,
            "after": after,
            "before": before,
            "total_entities": ui.total_entities,
            "total_edges": ui.total_edges,
            "total_communities": filtered.communities.len(),
            "truncated": truncated,
            "nodes": ui.nodes,
            "edges": ui.edges,
            "communities": ui.communities,
            "health": health,
        }))
    })
    .await?;

    Ok(Json(payload))
}

async fn get_graph_export_mermaid(
    State(BrainState(paths)): State<BrainState>,
    Query(params): Query<MermaidExportQuery>,
) -> Result<([(HeaderName, HeaderValue); 1], String), ApiError> {
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_MERMAID_MAX_NODES))?;

    let diagram = run_blocking(move || {
        crate::graphrag::export_graph_mermaid(&paths, max_nodes).map_err(ApiError::internal)
    })
    .await?;

    Ok((
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("text/plain; charset=utf-8"),
        )],
        diagram,
    ))
}

async fn get_graph_export_graphml(
    State(BrainState(paths)): State<BrainState>,
) -> Result<([(HeaderName, HeaderValue); 1], String), ApiError> {
    let xml = run_blocking(move || {
        crate::graphrag::export_graph_graphml(&paths).map_err(ApiError::internal)
    })
    .await?;

    Ok((
        [(
            header::CONTENT_TYPE,
            HeaderValue::from_static("application/xml; charset=utf-8"),
        )],
        xml,
    ))
}

// --- Bridge & OpenAI RAG Proxy Handlers -------------------------------------

async fn post_bridge_export_dataset(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<BrainDatasetExportResult>, ApiError> {
    let cfg: BrainDatasetExportConfig = parse_optional_json(&body)?;
    validate_dataset_export_config(&cfg)?;

    let result = run_blocking(move || {
        crate::bridge::export_brain_dataset(&paths, &cfg).map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(result))
}

async fn post_bridge_export_all(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let req: BridgeExportAllRequest = parse_optional_json(&body)?;
    let namespace = validate_optional_no_nul(req.namespace.as_deref(), "namespace")?;
    let max_examples_per_format = req
        .max_examples_per_format
        .unwrap_or(DEFAULT_EXPORT_ALL_MAX_EXAMPLES);
    if max_examples_per_format > MAX_EXPORT_EXAMPLES {
        return Err(ApiError::bad_request(format!(
            "max_examples_per_format exceeds maximum of {MAX_EXPORT_EXAMPLES}"
        )));
    }

    let exports = run_blocking(move || {
        crate::bridge::datasets::export_all_brain_datasets(
            &paths,
            namespace,
            max_examples_per_format,
        )
        .map_err(ApiError::internal)
    })
    .await?;

    let total_train_examples: usize = exports.iter().map(|e| e.train_examples).sum();
    let total_val_examples: usize = exports.iter().map(|e| e.val_examples).sum();

    Ok(Json(json!({
        "exports": exports,
        "formats_exported": exports.len(),
        "total_train_examples": total_train_examples,
        "total_val_examples": total_val_examples,
    })))
}

async fn post_bridge_export_mcp_sft(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<BrainDatasetExportResult>, ApiError> {
    let req: BridgeExportMcpSftRequest = parse_optional_json(&body)?;
    let namespace = validate_optional_no_nul(req.namespace.as_deref(), "namespace")?;
    let max_examples = req.max_examples.unwrap_or(DEFAULT_MCP_SFT_MAX_EXAMPLES);
    if max_examples > MAX_EXPORT_EXAMPLES {
        return Err(ApiError::bad_request(format!(
            "max_examples exceeds maximum of {MAX_EXPORT_EXAMPLES}"
        )));
    }

    let result = run_blocking(move || {
        crate::bridge::datasets::export_mcp_tool_calling_dataset(
            &paths,
            namespace.as_deref(),
            max_examples,
            None,
        )
        .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(result))
}

async fn post_bridge_eval(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<RagEvalReport>, ApiError> {
    let req: BridgeEvalRequest = parse_optional_json(&body)?;
    validate_bridge_eval_request(&req)?;

    let report = run_blocking(move || {
        let cases = if req.cases.is_empty() {
            crate::bridge::generate_self_eval_cases(&paths, req.max_auto_cases)
                .map_err(ApiError::internal)?
        } else {
            req.cases
        };
        crate::bridge::evaluate_rag_cases(&paths, &cases, req.mode, req.top_k)
            .map_err(ApiError::internal)
    })
    .await?;
    Ok(Json(report))
}

async fn post_bridge_compare_modes(
    State(BrainState(paths)): State<BrainState>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let req: BridgeCompareModesRequest = parse_optional_json(&body)?;
    let top_k = validate_top_k(req.top_k.unwrap_or(DEFAULT_TOP_K))?;
    let max_cases = validate_limit(req.max_cases.unwrap_or(DEFAULT_COMPARE_MODES_CASES))?;

    let report = run_blocking(move || {
        let cases = crate::bridge::generate_self_eval_cases(&paths, max_cases)
            .map_err(ApiError::internal)?;
        crate::bridge::eval::compare_retrieval_modes(&paths, &cases, top_k)
            .map_err(ApiError::internal)
    })
    .await?;

    Ok(Json(report))
}

async fn get_mcp_clients(Query(params): Query<McpClientsQuery>) -> Result<Json<Value>, ApiError> {
    let port = params.port.unwrap_or(DEFAULT_MCP_PORT);
    if port == 0 {
        return Err(ApiError::bad_request("port must be between 1 and 65535"));
    }

    let exe_path = std::env::current_exe()
        .ok()
        .and_then(|p| p.into_os_string().into_string().ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "panyaforge".to_string());

    Ok(Json(build_mcp_clients_payload(port, &exe_path)))
}

async fn get_v1_models(
    State(BrainState(paths)): State<BrainState>,
) -> Result<Json<Value>, ApiError> {
    let payload = run_blocking(move || Ok(crate::bridge::proxy::list_proxy_models(&paths))).await?;
    Ok(Json(payload))
}

async fn post_v1_chat_completions(
    State(BrainState(paths)): State<BrainState>,
    Json(req): Json<BrainProxyChatRequest>,
) -> Result<Json<Value>, ApiError> {
    validate_proxy_chat_request(&req)?;

    let payload = crate::bridge::proxy::handle_chat_completions(&paths, req)
        .await
        .map_err(classify_proxy_error)?;
    Ok(Json(payload))
}

async fn post_v1_embeddings(
    State(BrainState(paths)): State<BrainState>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let payload = run_blocking(move || {
        crate::bridge::proxy::handle_embeddings_request(&paths, body)
            .map_err(|err| ApiError::bad_request(format!("{err:#}")))
    })
    .await?;
    Ok(Json(payload))
}

// --- Validation & Helper Functions ------------------------------------------

async fn run_blocking<F, T>(f: F) -> Result<T, ApiError>
where
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|err| ApiError::internal(format!("worker task failed: {err}")))?
}

fn parse_optional_json<T>(body: &[u8]) -> Result<T, ApiError>
where
    T: serde::de::DeserializeOwned + Default,
{
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    serde_json::from_slice(body)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}")))
}

fn parse_optional_json_opt<T>(body: &[u8]) -> Result<Option<T>, ApiError>
where
    T: serde::de::DeserializeOwned,
{
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(None);
    }
    serde_json::from_slice(body)
        .map(Some)
        .map_err(|err| ApiError::bad_request(format!("invalid JSON body: {err}")))
}

fn validate_no_nul(raw: &str, field: &str) -> Result<(), ApiError> {
    if raw.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    Ok(())
}

fn validate_optional_no_nul(raw: Option<&str>, field: &str) -> Result<Option<String>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    validate_no_nul(value, field)?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn validate_id(raw: &str, field: &str) -> Result<String, ApiError> {
    validate_no_nul(raw, field)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    if trimmed.len() > MAX_ID_LEN {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_ID_LEN} bytes"
        )));
    }
    if trimmed.contains(['/', '\\']) || trimmed.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} contains invalid characters"
        )));
    }
    Ok(trimmed.to_string())
}

fn validate_top_k(top_k: usize) -> Result<usize, ApiError> {
    if top_k == 0 || top_k > MAX_TOP_K {
        return Err(ApiError::bad_request(format!(
            "top_k must be between 1 and {MAX_TOP_K} (got {top_k})"
        )));
    }
    Ok(top_k)
}

fn validate_max_hops(max_hops: usize) -> Result<usize, ApiError> {
    if max_hops == 0 || max_hops > MAX_HOPS {
        return Err(ApiError::bad_request(format!(
            "max_hops must be between 1 and {MAX_HOPS} (got {max_hops})"
        )));
    }
    Ok(max_hops)
}

fn validate_max_nodes(max_nodes: usize) -> Result<usize, ApiError> {
    if max_nodes == 0 || max_nodes > MAX_GRAPH_NODES {
        return Err(ApiError::bad_request(format!(
            "max_nodes must be between 1 and {MAX_GRAPH_NODES} (got {max_nodes})"
        )));
    }
    Ok(max_nodes)
}

fn validate_limit(limit: usize) -> Result<usize, ApiError> {
    if limit == 0 || limit > MAX_LIMIT {
        return Err(ApiError::bad_request(format!(
            "limit must be between 1 and {MAX_LIMIT} (got {limit})"
        )));
    }
    Ok(limit)
}

fn validate_remember_request(req: &RememberRequest) -> Result<(), ApiError> {
    validate_no_nul(&req.content, "content")?;
    if req.content.trim().is_empty() {
        return Err(ApiError::bad_request("content must not be empty"));
    }
    validate_optional_no_nul(req.title.as_deref(), "title")?;
    validate_optional_no_nul(req.namespace.as_deref(), "namespace")?;
    validate_optional_no_nul(req.source_agent.as_deref(), "source_agent")?;
    validate_optional_no_nul(req.source_ref.as_deref(), "source_ref")?;
    if let Some(supersedes) = req.supersedes.as_deref() {
        if !supersedes.trim().is_empty() {
            validate_id(supersedes, "supersedes")?;
        } else {
            validate_no_nul(supersedes, "supersedes")?;
        }
    }
    if req.importance.is_some_and(|v| !v.is_finite()) {
        return Err(ApiError::bad_request("importance must be a finite number"));
    }
    if let Some(days) = req.ttl_days {
        if days == 0 || days > MAX_TTL_DAYS {
            return Err(ApiError::bad_request(format!(
                "ttl_days must be between 1 and {MAX_TTL_DAYS} (got {days})"
            )));
        }
    }
    if req.metadata.len() > MAX_METADATA_ENTRIES {
        return Err(ApiError::bad_request(format!(
            "metadata exceeds maximum of {MAX_METADATA_ENTRIES} entries"
        )));
    }
    for tag in &req.tags {
        validate_no_nul(tag, "tags")?;
    }
    for (k, v) in &req.metadata {
        validate_no_nul(k, "metadata key")?;
        validate_no_nul(v, "metadata value")?;
    }
    Ok(())
}

fn validate_update_memory_request(patch: &UpdateMemoryRequest) -> Result<(), ApiError> {
    if let Some(content) = patch.content.as_deref() {
        validate_no_nul(content, "content")?;
        if content.trim().is_empty() {
            return Err(ApiError::bad_request("content must not be empty"));
        }
    }
    validate_optional_no_nul(patch.title.as_deref(), "title")?;
    validate_optional_no_nul(patch.namespace.as_deref(), "namespace")?;
    if patch.importance.is_some_and(|v| !v.is_finite()) {
        return Err(ApiError::bad_request("importance must be a finite number"));
    }
    if let Some(tags) = &patch.tags {
        for tag in tags {
            validate_no_nul(tag, "tags")?;
        }
    }
    Ok(())
}

fn collect_memory_chunk_ids(paths: &StorePaths, memory_id: &str) -> Vec<String> {
    let mut ids = Vec::new();
    if let Some(existing) = crate::brain::load_all_memories(paths)
        .ok()
        .and_then(|items| items.into_iter().find(|item| item.id == memory_id))
    {
        ids.push(crate::brain::chunker::chunk_memory(&existing).id);
    }
    let doc_id = format!("memdoc:{memory_id}");
    if let Ok(chunks) = crate::brain::load_chunks(paths) {
        for chunk in chunks {
            let matches_memory = chunk.doc_id == doc_id
                || (chunk.kind == BrainDocKind::Memory && chunk.doc_id == memory_id);
            if matches_memory && !ids.contains(&chunk.id) {
                ids.push(chunk.id);
            }
        }
    }
    ids
}

fn validate_recall_query(query: &RecallQuery) -> Result<(), ApiError> {
    validate_no_nul(&query.query, "query")?;
    validate_optional_no_nul(query.namespace.as_deref(), "namespace")?;
    validate_optional_no_nul(query.source_agent.as_deref(), "source_agent")?;
    for tag in &query.tags {
        validate_no_nul(tag, "tags")?;
    }
    validate_top_k(query.top_k)?;
    Ok(())
}

fn validate_optional_timestamp(
    raw: Option<&str>,
    field: &str,
) -> Result<Option<String>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    validate_no_nul(value, field)?;
    if value.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    if value.len() > MAX_TIMESTAMP_LEN {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_TIMESTAMP_LEN} bytes"
        )));
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn validate_temporal_bounds(
    after: Option<&str>,
    before: Option<&str>,
) -> Result<(Option<String>, Option<String>), ApiError> {
    let after = validate_optional_timestamp(after, "after")?;
    let before = validate_optional_timestamp(before, "before")?;
    if let (Some(after_str), Some(before_str)) = (after.as_deref(), before.as_deref()) {
        let inverted = match (parse_rfc3339(after_str), parse_rfc3339(before_str)) {
            (Some(a), Some(b)) => a > b,
            _ => after_str > before_str,
        };
        if inverted {
            return Err(ApiError::bad_request(
                "after timestamp must not be later than before timestamp",
            ));
        }
    }
    Ok((after, before))
}

fn validate_ingest_config(cfg: &BrainIngestConfig) -> Result<(), ApiError> {
    validate_no_nul(&cfg.namespace, "namespace")?;
    if cfg.paths.len() > MAX_INGEST_PATHS {
        return Err(ApiError::bad_request(format!(
            "paths exceeds maximum of {MAX_INGEST_PATHS} entries (got {})",
            cfg.paths.len()
        )));
    }
    for path in &cfg.paths {
        validate_no_nul(path, "paths")?;
        if path.chars().any(char::is_control) {
            return Err(ApiError::bad_request(
                "paths entries must not contain control characters",
            ));
        }
        if path.trim().is_empty() {
            return Err(ApiError::bad_request("paths entries must not be empty"));
        }
    }
    if cfg.max_files > MAX_INGEST_FILES {
        return Err(ApiError::bad_request(format!(
            "max_files exceeds maximum of {MAX_INGEST_FILES}"
        )));
    }
    if cfg.max_file_bytes > MAX_INGEST_FILE_BYTES {
        return Err(ApiError::bad_request(format!(
            "max_file_bytes exceeds maximum of {MAX_INGEST_FILE_BYTES} bytes"
        )));
    }
    Ok(())
}

fn validate_embedding_config(cfg: &EmbeddingConfig) -> Result<(), ApiError> {
    validate_no_nul(&cfg.provider, "provider")?;
    validate_optional_no_nul(cfg.endpoint_url.as_deref(), "endpoint_url")?;
    validate_optional_no_nul(cfg.model.as_deref(), "model")?;
    validate_optional_no_nul(cfg.api_key_env.as_deref(), "api_key_env")?;
    if cfg.dim == 0 || cfg.dim > MAX_EMBEDDING_DIM {
        return Err(ApiError::bad_request(format!(
            "dim must be between 1 and {MAX_EMBEDDING_DIM} (got {})",
            cfg.dim
        )));
    }
    Ok(())
}

fn validate_rag_query(req: &RagQueryRequest) -> Result<(), ApiError> {
    validate_no_nul(&req.query, "query")?;
    if req.query.trim().is_empty() {
        return Err(ApiError::bad_request("query must not be empty"));
    }
    validate_top_k(req.top_k)?;
    validate_optional_no_nul(req.namespace.as_deref(), "namespace")?;
    validate_optional_no_nul(req.source.as_deref(), "source")?;
    validate_optional_no_nul(req.after.as_deref(), "after")?;
    validate_optional_no_nul(req.before.as_deref(), "before")?;
    for tag in &req.tags {
        validate_no_nul(tag, "tags")?;
    }
    if !req.alpha.is_finite() || !(0.0..=1.0).contains(&req.alpha) {
        return Err(ApiError::bad_request(
            "alpha must be a finite number within 0.0..=1.0",
        ));
    }
    if !req.mmr_lambda.is_finite() || !(0.0..=1.0).contains(&req.mmr_lambda) {
        return Err(ApiError::bad_request(
            "mmr_lambda must be a finite number within 0.0..=1.0",
        ));
    }
    Ok(())
}

fn validate_graph_query(req: &GraphQueryRequest) -> Result<(), ApiError> {
    validate_no_nul(&req.query, "query")?;
    if req.query.trim().is_empty() {
        return Err(ApiError::bad_request("query must not be empty"));
    }
    validate_no_nul(&req.mode, "mode")?;
    validate_top_k(req.top_k)?;
    validate_max_hops(req.max_hops)?;
    validate_optional_no_nul(req.namespace.as_deref(), "namespace")?;
    Ok(())
}

fn validate_dataset_export_config(cfg: &BrainDatasetExportConfig) -> Result<(), ApiError> {
    validate_optional_no_nul(cfg.namespace.as_deref(), "namespace")?;
    validate_optional_no_nul(cfg.output_dir.as_deref(), "output_dir")?;
    if cfg.max_examples > MAX_EXPORT_EXAMPLES {
        return Err(ApiError::bad_request(format!(
            "max_examples exceeds maximum of {MAX_EXPORT_EXAMPLES}"
        )));
    }
    if !cfg.val_ratio.is_finite() || !(0.0..1.0).contains(&cfg.val_ratio) {
        return Err(ApiError::bad_request(
            "val_ratio must be a finite number within 0.0..1.0",
        ));
    }
    Ok(())
}

fn validate_bridge_eval_request(req: &BridgeEvalRequest) -> Result<(), ApiError> {
    validate_top_k(req.top_k)?;
    if req.cases.is_empty() {
        validate_limit(req.max_auto_cases)?;
    } else {
        if req.cases.len() > MAX_EVAL_CASES {
            return Err(ApiError::bad_request(format!(
                "cases exceeds maximum of {MAX_EVAL_CASES} (got {})",
                req.cases.len()
            )));
        }
        for case in &req.cases {
            validate_no_nul(&case.query, "cases[].query")?;
            if case.query.trim().is_empty() {
                return Err(ApiError::bad_request("cases[].query must not be empty"));
            }
            for doc_id in &case.expected_doc_ids {
                validate_no_nul(doc_id, "cases[].expected_doc_ids")?;
            }
            for kw in &case.expected_keywords {
                validate_no_nul(kw, "cases[].expected_keywords")?;
            }
            validate_optional_no_nul(case.reference_answer.as_deref(), "cases[].reference_answer")?;
            validate_optional_no_nul(case.candidate_answer.as_deref(), "cases[].candidate_answer")?;
        }
    }
    Ok(())
}

fn validate_proxy_chat_request(req: &BrainProxyChatRequest) -> Result<(), ApiError> {
    validate_no_nul(&req.model, "model")?;
    validate_optional_no_nul(req.namespace.as_deref(), "namespace")?;
    validate_optional_no_nul(req.upstream_base_url.as_deref(), "upstream_base_url")?;
    if req.top_k > MAX_TOP_K {
        return Err(ApiError::bad_request(format!(
            "top_k must be at most {MAX_TOP_K} (got {})",
            req.top_k
        )));
    }
    if req.messages.is_empty() {
        return Err(ApiError::bad_request(
            "messages must contain at least one message",
        ));
    }
    for msg in &req.messages {
        validate_no_nul(&msg.role, "messages[].role")?;
        validate_no_nul(&msg.content, "messages[].content")?;
    }
    if req.temperature.is_some_and(|t| !t.is_finite()) {
        return Err(ApiError::bad_request("temperature must be a finite number"));
    }
    Ok(())
}

fn classify_proxy_error(err: anyhow::Error) -> ApiError {
    let msg = format!("{err:#}");
    let lower = msg.to_ascii_lowercase();
    if lower.contains("upstream base url")
        || lower.contains("upstream url")
        || lower.contains("no non-empty user message")
        || lower.contains("must contain at least one message")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn parse_entity_type(raw: &str) -> Result<Option<EntityType>, ApiError> {
    validate_no_nul(raw, "entity_type")?;
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.eq_ignore_ascii_case("all") {
        return Ok(None);
    }
    let normalized = trimmed.to_ascii_lowercase().replace('-', "_");
    let parsed = match normalized.as_str() {
        "concept" => EntityType::Concept,
        "project" => EntityType::Project,
        "file" => EntityType::File,
        "symbol" => EntityType::Symbol,
        "tool" => EntityType::Tool,
        "model" => EntityType::Model,
        "person" => EntityType::Person,
        "decision" => EntityType::Decision,
        "bug" => EntityType::Bug,
        "tag" => EntityType::Tag,
        "organization" | "org" => EntityType::Organization,
        "url" => EntityType::Url,
        _ => {
            return Err(ApiError::bad_request(format!(
                "unsupported entity_type: {trimmed}"
            )));
        }
    };
    Ok(Some(parsed))
}

fn build_graph_snapshot_response(
    snapshot: &KnowledgeGraphSnapshot,
    max_nodes: usize,
    entity_type: Option<EntityType>,
    community_id: Option<usize>,
) -> GraphSnapshotResponse {
    let matched_entities = snapshot
        .entities
        .iter()
        .filter(|e| {
            !entity_type.is_some_and(|et| e.entity_type != et)
                && !community_id.is_some_and(|cid| e.community_id != Some(cid))
        })
        .count();

    let payload = crate::graphrag::graph::build_ui_graph_payload(
        snapshot,
        max_nodes,
        entity_type,
        community_id,
    );
    let health = crate::graphrag::community::graph_health_metrics(snapshot);
    let truncated = matched_entities > payload.nodes.len();

    GraphSnapshotResponse {
        version: snapshot.version,
        built_at: snapshot.built_at.clone(),
        total_entities: payload.total_entities,
        total_edges: payload.total_edges,
        total_communities: snapshot.communities.len(),
        truncated,
        nodes: payload.nodes,
        edges: payload.edges,
        communities: payload.communities,
        health,
    }
}

fn doc_effective_ts(doc: &BrainDocument) -> &str {
    let updated = doc.updated_at.trim();
    if updated.is_empty() {
        doc.created_at.trim()
    } else {
        updated
    }
}

fn parse_rfc3339(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn compare_documents_newest_first(a: &BrainDocument, b: &BrainDocument) -> Ordering {
    let ts_a = doc_effective_ts(a);
    let ts_b = doc_effective_ts(b);
    let time_ord = match (parse_rfc3339(ts_a), parse_rfc3339(ts_b)) {
        (Some(dt_a), Some(dt_b)) => dt_b.cmp(&dt_a),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => ts_b.cmp(ts_a),
    };
    time_ord.then_with(|| a.id.cmp(&b.id))
}

fn build_mcp_clients_payload(port: u16, exe_path: &str) -> Value {
    let http_url = format!("http://127.0.0.1:{port}/mcp");
    let openai_proxy_url = format!("http://127.0.0.1:{port}/v1");
    let clients = crate::install::generate_mcp_client_configs(exe_path, port);

    json!({
        "port": port,
        "binary": exe_path,
        "http_endpoint": http_url,
        "openai_proxy_base_url": openai_proxy_url,
        "clients": clients,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::{BrainProxyMessage, GraphEdge, GraphEntity};
    use axum::http::StatusCode;
    use tempfile::tempdir;

    #[test]
    fn test_validate_id_accepts_valid_and_rejects_invalid() {
        assert_eq!(validate_id("mem-123abc", "id").unwrap(), "mem-123abc");
        assert_eq!(validate_id("  mem_01  ", "id").unwrap(), "mem_01");

        for bad in [
            "",
            "   ",
            "mem\0bad",
            "../etc/passwd",
            "a/b",
            "a\\b",
            "mem\nid",
        ] {
            let err = validate_id(bad, "id").unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        let too_long = "x".repeat(MAX_ID_LEN + 1);
        assert_eq!(
            validate_id(&too_long, "id").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_validate_numeric_bounds() {
        assert_eq!(validate_top_k(1).unwrap(), 1);
        assert_eq!(validate_top_k(MAX_TOP_K).unwrap(), MAX_TOP_K);
        assert_eq!(validate_top_k(0).unwrap_err().status, StatusCode::BAD_REQUEST);
        assert_eq!(
            validate_top_k(MAX_TOP_K + 1).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        assert_eq!(validate_max_hops(1).unwrap(), 1);
        assert_eq!(validate_max_hops(MAX_HOPS).unwrap(), MAX_HOPS);
        assert_eq!(
            validate_max_hops(0).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_max_hops(MAX_HOPS + 1).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        assert_eq!(validate_max_nodes(1).unwrap(), 1);
        assert_eq!(validate_max_nodes(MAX_GRAPH_NODES).unwrap(), MAX_GRAPH_NODES);
        assert_eq!(
            validate_max_nodes(0).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_max_nodes(MAX_GRAPH_NODES + 1).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        assert_eq!(validate_limit(1).unwrap(), 1);
        assert_eq!(validate_limit(MAX_LIMIT).unwrap(), MAX_LIMIT);
        assert_eq!(validate_limit(0).unwrap_err().status, StatusCode::BAD_REQUEST);
        assert_eq!(
            validate_limit(MAX_LIMIT + 1).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_validate_ingest_and_proxy_reject_nul_and_invalid_values() {
        let mut ingest_cfg = BrainIngestConfig::default();
        ingest_cfg.paths.push("/tmp/bad\0path".to_string());
        assert_eq!(
            validate_ingest_config(&ingest_cfg).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let mut ingest_empty_path = BrainIngestConfig::default();
        ingest_empty_path.paths.push("   ".to_string());
        assert_eq!(
            validate_ingest_config(&ingest_empty_path)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let proxy_req = BrainProxyChatRequest {
            model: "panyaforge-brain".to_string(),
            messages: vec![BrainProxyMessage {
                role: "user".to_string(),
                content: "hello".to_string(),
            }],
            temperature: None,
            max_tokens: None,
            upstream_base_url: Some("http://127.0.0.1:8000/v1\0".to_string()),
            retrieval_mode: RetrievalMode::Hybrid,
            namespace: None,
            top_k: 6,
            max_context_tokens: 2048,
            dry_run: true,
        };
        assert_eq!(
            validate_proxy_chat_request(&proxy_req).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        let proxy_over_top_k = BrainProxyChatRequest {
            upstream_base_url: None,
            top_k: MAX_TOP_K + 1,
            ..proxy_req
        };
        assert_eq!(
            validate_proxy_chat_request(&proxy_over_top_k)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_parse_optional_json_ingest_defaults_both_auto_flags_true() {
        let parsed: BrainIngestApiRequest = parse_optional_json(b"").unwrap();
        assert!(parsed.auto_index_rag);
        assert!(parsed.auto_build_graph);
        assert_eq!(parsed.config.namespace, "default");

        let from_empty_obj: BrainIngestApiRequest = parse_optional_json(b"{}").unwrap();
        assert!(from_empty_obj.auto_index_rag);
        assert!(from_empty_obj.auto_build_graph);

        let overridden: BrainIngestApiRequest = parse_optional_json(
            br#"{"namespace":"work","auto_index_rag":false,"auto_build_graph":false}"#,
        )
        .unwrap();
        assert_eq!(overridden.config.namespace, "work");
        assert!(!overridden.auto_index_rag);
        assert!(!overridden.auto_build_graph);
    }

    #[test]
    fn test_parse_entity_type_variants_and_errors() {
        assert_eq!(parse_entity_type("").unwrap(), None);
        assert_eq!(parse_entity_type("all").unwrap(), None);
        assert_eq!(parse_entity_type("Project").unwrap(), Some(EntityType::Project));
        assert_eq!(
            parse_entity_type("organization").unwrap(),
            Some(EntityType::Organization)
        );
        assert_eq!(parse_entity_type("org").unwrap(), Some(EntityType::Organization));
        assert_eq!(parse_entity_type("url").unwrap(), Some(EntityType::Url));
        assert_eq!(
            parse_entity_type("nonexistent_kind").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            parse_entity_type("bug\0").unwrap_err().status,
            StatusCode::BAD_REQUEST
        );
    }

    #[test]
    fn test_filter_graph_snapshot_bounds_nodes_edges_and_communities() {
        let mk_entity = |id: &str, ty: EntityType, pr: f64, cid: Option<usize>| GraphEntity {
            id: id.to_string(),
            name: id.to_string(),
            canonical_key: id.to_string(),
            entity_type: ty,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec!["default".to_string()],
            source_doc_ids: Vec::new(),
            source_chunk_ids: Vec::new(),
            mention_count: 1,
            degree: 1,
            pagerank: pr,
            community_id: cid,
            first_seen: String::new(),
            last_seen: String::new(),
        };
        let mk_edge = |id: &str, s: &str, t: &str, w: f64| GraphEdge {
            id: id.to_string(),
            source_id: s.to_string(),
            target_id: t.to_string(),
            relation: "uses".to_string(),
            weight: w,
            evidence: Vec::new(),
            source_chunk_ids: Vec::new(),
            first_seen: String::new(),
            last_seen: String::new(),
        };
        let mk_comm = |id: usize, rank: f64| GraphCommunity {
            id,
            level: 0,
            title: format!("C{id}"),
            summary_en: String::new(),
            summary_th: String::new(),
            entity_ids: Vec::new(),
            top_entities: Vec::new(),
            top_relations: Vec::new(),
            key_findings: Vec::new(),
            density: 1.0,
            rank_score: rank,
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                mk_entity("e1", EntityType::Project, 0.5, Some(1)),
                mk_entity("e2", EntityType::Tool, 0.3, Some(1)),
                mk_entity("e3", EntityType::Concept, 0.1, Some(2)),
            ],
            edges: vec![
                mk_edge("ed1", "e1", "e2", 2.0),
                mk_edge("ed2", "e2", "e3", 1.0),
            ],
            claims: Vec::new(),
            communities: vec![mk_comm(1, 0.9), mk_comm(2, 0.2)],
        };

        let bounded = build_graph_snapshot_response(&snapshot, 2, None, None);
        assert!(bounded.truncated);
        assert_eq!(bounded.total_entities, 3);
        assert_eq!(bounded.total_edges, 2);
        assert_eq!(bounded.total_communities, 2);
        assert_eq!(bounded.nodes.len(), 2);
        assert_eq!(bounded.nodes[0].id, "e1");
        assert_eq!(bounded.nodes[1].id, "e2");
        for node in &bounded.nodes {
            assert!((0.06..=0.94).contains(&node.x));
            assert!((0.06..=0.94).contains(&node.y));
            assert!(node.radius >= 6.0 && node.radius.is_finite());
        }
        assert_eq!(bounded.edges.len(), 1);
        assert_eq!(bounded.edges[0].id, "ed1");
        assert_eq!(bounded.edges[0].source, "e1");
        assert_eq!(bounded.edges[0].target, "e2");
        assert_eq!(bounded.communities.len(), 2);
        assert_eq!(bounded.communities[0].id, 1);
        assert_eq!(bounded.health["entities_count"], 3);
        assert_eq!(bounded.health["edges_count"], 2);
        assert_eq!(bounded.health["connected_components"], 1);
        assert!(bounded.health["modularity"].is_f64());

        let by_type =
            build_graph_snapshot_response(&snapshot, 10, Some(EntityType::Concept), None);
        assert!(!by_type.truncated);
        assert_eq!(by_type.nodes.len(), 1);
        assert_eq!(by_type.nodes[0].id, "e3");
        assert!(by_type.edges.is_empty());
        assert_eq!(by_type.health["entities_count"], 3);
    }

    #[test]
    fn test_build_mcp_clients_payload_contains_all_twelve_clients() {
        let payload = build_mcp_clients_payload(9123, "/usr/local/bin/panyaforge");
        assert_eq!(payload["port"], 9123);
        assert_eq!(payload["binary"], "/usr/local/bin/panyaforge");
        assert_eq!(payload["http_endpoint"], "http://127.0.0.1:9123/mcp");
        assert_eq!(payload["openai_proxy_base_url"], "http://127.0.0.1:9123/v1");

        let clients = payload["clients"].as_array().expect("clients array");
        assert_eq!(clients.len(), 12);

        let ids: Vec<&str> = clients
            .iter()
            .filter_map(|c| c["client_id"].as_str())
            .collect();
        for expected in [
            "claude_desktop",
            "claude_code",
            "codex",
            "cursor",
            "windsurf",
            "antigravity",
            "cline",
            "roo_code",
            "zed",
            "vscode_copilot",
            "gemini_cli",
            "opencode",
        ] {
            assert!(ids.contains(&expected), "missing MCP client {expected}");
        }

        for client in clients {
            let snippet = client["snippet"].as_str().unwrap_or_default();
            assert!(
                snippet.contains("/usr/local/bin/panyaforge"),
                "client {} snippet missing binary path",
                client["client_id"]
            );
            assert!(!client["name"].as_str().unwrap_or_default().is_empty());
            assert!(!client["notes_en"].as_str().unwrap_or_default().is_empty());
            assert!(!client["notes_th"].as_str().unwrap_or_default().is_empty());
        }

        let antigravity = clients
            .iter()
            .find(|c| c["client_id"] == "antigravity")
            .expect("antigravity config");
        assert!(antigravity["snippet"]
            .as_str()
            .unwrap_or_default()
            .contains("http://127.0.0.1:9123/mcp"));
    }

    #[test]
    fn test_routes_and_router_build_with_app_state() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let state = AppState::new(paths);

        let _r1: Router = routes().with_state(state.clone());
        let _r2: Router = router().with_state(Arc::new(state));
    }

    #[tokio::test]
    async fn test_memory_remember_pin_and_delete_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let Json(created) = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Always use hybrid BM25 + vector retrieval.".to_string(),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        assert!(!created.pinned);

        let Json(pinned) = post_pin_memory(
            State(state.clone()),
            Path(created.id.clone()),
            Json(PinMemoryRequest { pinned: true }),
        )
        .await
        .unwrap();
        assert!(pinned.pinned);

        let missing_pin = post_pin_memory(
            State(state.clone()),
            Path("mem-does-not-exist".to_string()),
            Json(PinMemoryRequest { pinned: true }),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_pin.status, StatusCode::NOT_FOUND);

        let Json(deleted) = delete_memory(State(state.clone()), Path(created.id.clone()))
            .await
            .unwrap();
        assert_eq!(deleted["deleted"], true);
        assert_eq!(deleted["id"], created.id);

        let missing_delete = delete_memory(State(state), Path(created.id))
            .await
            .unwrap_err();
        assert_eq!(missing_delete.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_get_memory_stats_and_export_all_and_rag_similar_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        // Populate two memories across namespaces.
        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Hybrid RAG combines Okapi BM25F lexical search with signed feature hashing vectors.".to_string(),
                namespace: Some("arch".to_string()),
                pinned: true,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Hybrid RAG retrieval uses BM25F and vector cosine similarity with RRF fusion.".to_string(),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        // 1. GET /api/brain/memory-stats
        let Json(stats_payload) = get_memory_stats(State(state.clone())).await.unwrap();
        assert_eq!(stats_payload["total"], 2);
        assert_eq!(stats_payload["active"], 2);
        assert_eq!(stats_payload["pinned"], 1);
        let ns_arr = stats_payload["namespaces"]
            .as_array()
            .expect("namespaces array");
        assert_eq!(ns_arr.len(), 1);
        assert_eq!(ns_arr[0]["namespace"], "arch");

        // 2. POST /api/bridge/export-all
        let bad_export = post_bridge_export_all(
            State(state.clone()),
            Bytes::from_static(br#"{"max_examples_per_format":999999}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_export.status, StatusCode::BAD_REQUEST);

        let Json(export_payload) = post_bridge_export_all(
            State(state.clone()),
            Bytes::from_static(br#"{"namespace":"arch","max_examples_per_format":20}"#),
        )
        .await
        .unwrap();
        assert!(export_payload["formats_exported"].as_u64().unwrap_or(0) >= 1);
        assert!(export_payload["exports"].is_array());

        // 3. GET /api/rag/similar/:chunk_id (ingest memories into chunks first)
        let ingest_cfg = BrainIngestConfig {
            namespace: "arch".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            paths: Vec::new(),
            ..BrainIngestConfig::default()
        };
        crate::brain::ingest_brain(&paths, &ingest_cfg).unwrap();
        let chunks = crate::brain::load_chunks(&paths).unwrap();
        assert!(chunks.len() >= 2);
        let first_chunk_id = chunks[0].id.clone();

        let Json(sim_payload) = get_rag_similar(
            State(state.clone()),
            Path(first_chunk_id.clone()),
            Query(RagSimilarQuery {
                top_k: Some(3),
                min_similarity: Some(-1.0),
            }),
        )
        .await
        .unwrap();
        assert_eq!(sim_payload["chunk_id"], first_chunk_id);
        let similar = sim_payload["similar"].as_array().expect("similar array");
        assert!(!similar.is_empty());
        assert_ne!(similar[0]["chunk"]["id"], first_chunk_id);
        assert!(similar[0]["similarity"].is_f64());

        let missing_chunk = get_rag_similar(
            State(state),
            Path("chk-does-not-exist".to_string()),
            Query(RagSimilarQuery::default()),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_chunk.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_brain_conflicts_markdown_and_backup_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Always use hybrid BM25 vector retrieval for search indexing".to_string(),
                kind: Some(crate::brain::types::MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Never use hybrid BM25 vector retrieval for search indexing".to_string(),
                kind: Some(crate::brain::types::MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        // 1. GET /api/brain/conflicts
        let bad_threshold = get_brain_conflicts(
            State(state.clone()),
            Query(MemoryConflictsQuery {
                namespace: None,
                threshold: Some(1.5),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_threshold.status, StatusCode::BAD_REQUEST);

        let Json(conflicts_payload) = get_brain_conflicts(
            State(state.clone()),
            Query(MemoryConflictsQuery {
                namespace: Some("arch".to_string()),
                threshold: Some(0.4),
            }),
        )
        .await
        .unwrap();
        assert_eq!(conflicts_payload["count"], 1);
        assert_eq!(
            conflicts_payload["conflicts"].as_array().unwrap().len(),
            1
        );

        // 2. GET /api/brain/memories/markdown
        let (headers, markdown) = get_memories_markdown(
            State(state.clone()),
            Query(MemoriesMarkdownQuery {
                namespace: Some("arch".to_string()),
            }),
        )
        .await
        .unwrap();
        assert_eq!(headers[0].0, header::CONTENT_TYPE);
        assert_eq!(headers[0].1, "text/markdown; charset=utf-8");
        assert!(markdown.starts_with("---\n"));
        assert!(markdown.contains("hybrid BM25 vector retrieval"));

        // 3. POST /api/brain/backup
        let Json(backup_payload) = post_brain_backup(State(state)).await.unwrap();
        let backup_path_str = backup_payload["path"].as_str().expect("backup path");
        let backup_path = std::path::Path::new(backup_path_str);
        assert!(backup_path.is_file());
        assert!(backup_path.starts_with(&paths.exports));
        let file_name = backup_path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or_default();
        assert!(file_name.starts_with("panyaforge_brain_backup_"));
        assert!(file_name.ends_with(".json"));
        assert_eq!(backup_payload["memories"], 2);
        assert_eq!(backup_payload["documents"], 2);
    }

    #[tokio::test]
    async fn test_graph_bridges_and_temporal_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let mk_entity = |id: &str, cid: usize, ts: &str| GraphEntity {
            id: id.to_string(),
            name: id.to_string(),
            canonical_key: id.to_string(),
            entity_type: EntityType::Concept,
            aliases: Vec::new(),
            description: String::new(),
            namespaces: vec!["default".to_string()],
            source_doc_ids: Vec::new(),
            source_chunk_ids: Vec::new(),
            mention_count: 1,
            degree: 1,
            pagerank: 0.3,
            community_id: Some(cid),
            first_seen: ts.to_string(),
            last_seen: ts.to_string(),
        };
        let mk_edge = |id: &str, s: &str, t: &str, ts: &str| GraphEdge {
            id: id.to_string(),
            source_id: s.to_string(),
            target_id: t.to_string(),
            relation: "links".to_string(),
            weight: 2.0,
            evidence: Vec::new(),
            source_chunk_ids: Vec::new(),
            first_seen: ts.to_string(),
            last_seen: ts.to_string(),
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                mk_entity("e1", 0, "2026-01-10T00:00:00Z"),
                mk_entity("e2", 0, "2026-06-15T00:00:00Z"),
                mk_entity("e3", 1, "2026-12-01T00:00:00Z"),
            ],
            edges: vec![
                mk_edge("ed1", "e1", "e2", "2026-06-15T00:00:00Z"),
                mk_edge("ed2", "e2", "e3", "2026-12-01T00:00:00Z"),
            ],
            claims: Vec::new(),
            communities: vec![
                GraphCommunity {
                    id: 0,
                    level: 0,
                    title: "C0".to_string(),
                    summary_en: String::new(),
                    summary_th: String::new(),
                    entity_ids: vec!["e1".to_string(), "e2".to_string()],
                    top_entities: Vec::new(),
                    top_relations: Vec::new(),
                    key_findings: Vec::new(),
                    density: 1.0,
                    rank_score: 0.8,
                },
                GraphCommunity {
                    id: 1,
                    level: 0,
                    title: "C1".to_string(),
                    summary_en: String::new(),
                    summary_th: String::new(),
                    entity_ids: vec!["e3".to_string()],
                    top_entities: Vec::new(),
                    top_relations: Vec::new(),
                    key_findings: Vec::new(),
                    density: 1.0,
                    rank_score: 0.5,
                },
            ],
        };
        crate::graphrag::graph::save_graph(&paths, &snapshot).unwrap();

        // 1. GET /api/graph/bridges
        let bad_limit = get_graph_bridges(
            State(state.clone()),
            Query(GraphBridgesQuery { limit: Some(0) }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_limit.status, StatusCode::BAD_REQUEST);

        let Json(bridges_payload) = get_graph_bridges(
            State(state.clone()),
            Query(GraphBridgesQuery { limit: Some(5) }),
        )
        .await
        .unwrap();
        let bridges = bridges_payload["bridges"].as_array().expect("bridges array");
        assert!(!bridges.is_empty());
        assert!(bridges.iter().any(|b| b["entity_id"] == "e2"));

        // 2. GET /api/graph/temporal
        let bad_nodes = get_graph_temporal(
            State(state.clone()),
            Query(GraphTemporalQuery {
                after: None,
                before: None,
                max_nodes: Some(0),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_nodes.status, StatusCode::BAD_REQUEST);

        let Json(temporal_payload) = get_graph_temporal(
            State(state),
            Query(GraphTemporalQuery {
                after: Some("2026-05-01T00:00:00Z".to_string()),
                before: Some("2026-07-01T00:00:00Z".to_string()),
                max_nodes: Some(20),
            }),
        )
        .await
        .unwrap();
        assert_eq!(temporal_payload["total_entities"], 1);
        let nodes = temporal_payload["nodes"].as_array().expect("nodes array");
        assert_eq!(nodes.len(), 1);
        assert_eq!(nodes[0]["id"], "e2");
    }

    #[tokio::test]
    async fn test_bridge_mcp_sft_compare_modes_rag_health_and_incremental_remember() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        // Empty-store GET /api/rag/health succeeds cleanly before indexing.
        let Json(empty_health) = get_rag_health(State(state.clone())).await.unwrap();
        assert_eq!(empty_health["bm25_loaded"], false);
        assert_eq!(empty_health["vector_loaded"], false);
        assert!(empty_health["stats"].is_null());
        assert_eq!(empty_health["vector_health"]["count"], 0);

        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Hybrid BM25F and dense vector indexing powers Second Brain search."
                    .to_string(),
                namespace: Some("work".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "GraphRAG extracts entities and communities from project documentation."
                    .to_string(),
                namespace: Some("work".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let ingest_cfg = BrainIngestConfig {
            namespace: "work".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: false,
            paths: Vec::new(),
            ..BrainIngestConfig::default()
        };
        crate::brain::ingest_brain(&paths, &ingest_cfg).unwrap();
        crate::rag::index_brain(&paths).unwrap();

        // 1. GET /api/rag/health after indexing
        let Json(health_before) = get_rag_health(State(state.clone())).await.unwrap();
        assert_eq!(health_before["bm25_loaded"], true);
        assert_eq!(health_before["vector_loaded"], true);
        assert!(health_before["stats"].is_object());
        assert!(
            !health_before["top_terms"]
                .as_array()
                .expect("top_terms array")
                .is_empty()
        );
        let docs_before = health_before["bm25_doc_count"].as_u64().unwrap();
        let vecs_before = health_before["vector_health"]["count"].as_u64().unwrap();
        assert!(docs_before >= 2);
        assert!(vecs_before >= 2);

        // 2. post_remember incrementally updates existing BM25 + vector indexes
        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Incremental upsert indexes quantumfluxwidget memories immediately."
                    .to_string(),
                namespace: Some("work".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let Json(health_after) = get_rag_health(State(state.clone())).await.unwrap();
        assert_eq!(health_after["bm25_doc_count"], docs_before + 1);
        assert_eq!(health_after["vector_health"]["count"], vecs_before + 1);

        // 3. POST /api/bridge/export-mcp-sft
        let bad_mcp_sft = post_bridge_export_mcp_sft(
            State(state.clone()),
            Bytes::from_static(br#"{"max_examples":999999}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_mcp_sft.status, StatusCode::BAD_REQUEST);

        let Json(mcp_sft) = post_bridge_export_mcp_sft(
            State(state.clone()),
            Bytes::from_static(br#"{"namespace":"work","max_examples":20}"#),
        )
        .await
        .unwrap();
        assert_eq!(mcp_sft.recommended_paradigm, "tool_calling");
        assert!(std::path::Path::new(&mcp_sft.train_path).is_file());

        // 4. POST /api/bridge/compare-modes
        let bad_compare = post_bridge_compare_modes(
            State(state.clone()),
            Bytes::from_static(br#"{"top_k":0}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_compare.status, StatusCode::BAD_REQUEST);

        let Json(compare_payload) = post_bridge_compare_modes(
            State(state),
            Bytes::from_static(br#"{"top_k":5,"max_cases":4}"#),
        )
        .await
        .unwrap();
        assert_eq!(compare_payload["top_k"], 5);
        assert!(compare_payload["best_mode"].is_string());
        assert_eq!(
            compare_payload["modes"]
                .as_array()
                .expect("modes array")
                .len(),
            6
        );
    }

    #[tokio::test]
    async fn test_patch_memory_and_realtime_corpus_rag_sync() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        // 1. post_remember immediately syncs into documents.jsonl and chunks.jsonl
        let Json(created) = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Prefer zephyroldtoken for initial staging indexing.".to_string(),
                title: Some("Staging Index Rule".to_string()),
                namespace: Some("arch".to_string()),
                tags: vec!["rag".to_string()],
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let docs_after_remember = crate::brain::load_documents(&paths).unwrap();
        let expected_doc_id = format!("memdoc:{}", created.id);
        assert!(docs_after_remember.iter().any(|d| d.id == expected_doc_id));
        let chunks_after_remember = crate::brain::load_chunks(&paths).unwrap();
        assert_eq!(chunks_after_remember.len(), 1);
        assert_eq!(chunks_after_remember[0].doc_id, expected_doc_id);

        // Build RAG indexes so incremental updates and removals are verified end-to-end.
        crate::rag::index_brain(&paths).unwrap();
        let bm25_before = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert!(!bm25_before.search("zephyroldtoken", 5).is_empty());

        // 2. PATCH /api/brain/memories/:id validation + 404 checks
        let empty_content_err = patch_memory(
            State(state.clone()),
            Path(created.id.clone()),
            Json(UpdateMemoryRequest {
                content: Some("   ".to_string()),
                ..UpdateMemoryRequest::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(empty_content_err.status, StatusCode::BAD_REQUEST);

        let missing_patch = patch_memory(
            State(state.clone()),
            Path("mem-does-not-exist".to_string()),
            Json(UpdateMemoryRequest {
                title: Some("Nope".to_string()),
                ..UpdateMemoryRequest::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_patch.status, StatusCode::NOT_FOUND);

        // 3. PATCH /api/brain/memories/:id updates memory, corpus, and RAG indexes
        let Json(updated) = patch_memory(
            State(state.clone()),
            Path(created.id.clone()),
            Json(UpdateMemoryRequest {
                content: Some("Prefer obsidiannewtoken for production indexing.".to_string()),
                title: Some("Production Index Rule".to_string()),
                tags: Some(vec!["rag".to_string(), "prod".to_string()]),
                importance: Some(0.95),
                pinned: Some(true),
                ..UpdateMemoryRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(updated.id, created.id);
        assert_eq!(updated.title, "Production Index Rule");
        assert!(updated.pinned);
        assert!(updated.tags.iter().any(|t| t == "prod"));

        let chunks_after_patch = crate::brain::load_chunks(&paths).unwrap();
        assert_eq!(chunks_after_patch.len(), 1);
        assert!(chunks_after_patch[0].text.contains("obsidiannewtoken"));

        let bm25_after_patch = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert!(bm25_after_patch.search("zephyroldtoken", 5).is_empty());
        assert!(!bm25_after_patch.search("obsidiannewtoken", 5).is_empty());

        // 4. DELETE /api/brain/memories/:id removes memory from corpus and RAG indexes
        let Json(deleted) = delete_memory(State(state), Path(created.id))
            .await
            .unwrap();
        assert_eq!(deleted["deleted"], true);
        assert!(crate::brain::load_documents(&paths).unwrap().is_empty());
        assert!(crate::brain::load_chunks(&paths).unwrap().is_empty());
        let bm25_after_delete = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25_after_delete.doc_count(), 0);
        let vec_after_delete = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert!(vec_after_delete.is_empty());
    }

    #[tokio::test]
    async fn test_get_brain_readiness_handler() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let Json(empty_readiness) = get_brain_readiness(State(state.clone())).await.unwrap();
        assert_eq!(empty_readiness["summary"]["total"], 5);
        assert_eq!(empty_readiness["summary"]["overall_status"], "missing");
        let recs = empty_readiness["recommendations"]
            .as_array()
            .expect("recommendations array");
        assert_eq!(recs.len(), 5);

        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Always run cargo clippy before merging.".to_string(),
                namespace: Some("dev".to_string()),
                pinned: true,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let Json(after_readiness) = get_brain_readiness(State(state)).await.unwrap();
        assert_eq!(after_readiness["summary"]["overview"]["memories_count"], 1);
        assert_eq!(after_readiness["summary"]["overview"]["documents_count"], 1);
    }

    #[tokio::test]
    async fn test_get_graph_search_handler() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let mk_entity = |id: &str, name: &str, ty: EntityType, pr: f64| GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: format!("{}:{}", ty.as_str(), name.to_ascii_lowercase()),
            entity_type: ty,
            aliases: Vec::new(),
            description: format!("{name} component"),
            namespaces: vec!["default".to_string()],
            source_doc_ids: Vec::new(),
            source_chunk_ids: Vec::new(),
            mention_count: 2,
            degree: 1,
            pagerank: pr,
            community_id: None,
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-02T00:00:00Z".to_string(),
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-12-26T00:00:00Z".to_string(),
            entities: vec![
                mk_entity("e1", "PanyaForge", EntityType::Project, 0.9),
                mk_entity("e2", "PanyaSearch", EntityType::Tool, 0.6),
                mk_entity("e3", "GraphRAG", EntityType::Concept, 0.5),
            ],
            edges: Vec::new(),
            claims: Vec::new(),
            communities: Vec::new(),
        };
        crate::graphrag::graph::save_graph(&paths, &snapshot).unwrap();

        let bad_type = get_graph_search(
            State(state.clone()),
            Query(GraphSearchQuery {
                q: "Panya".to_string(),
                entity_type: Some("not_a_type".to_string()),
                limit: Some(5),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_type.status, StatusCode::BAD_REQUEST);

        let bad_limit = get_graph_search(
            State(state.clone()),
            Query(GraphSearchQuery {
                q: "Panya".to_string(),
                entity_type: None,
                limit: Some(0),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_limit.status, StatusCode::BAD_REQUEST);

        let Json(all_hits) = get_graph_search(
            State(state.clone()),
            Query(GraphSearchQuery {
                q: "Panya".to_string(),
                entity_type: None,
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(all_hits["query"], "Panya");
        assert_eq!(all_hits["count"], 2);
        let entities = all_hits["entities"].as_array().expect("entities array");
        assert_eq!(entities[0]["id"], "e1");

        let Json(tool_hits) = get_graph_search(
            State(state),
            Query(GraphSearchQuery {
                q: "Panya".to_string(),
                entity_type: Some("tool".to_string()),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(tool_hits["entity_type"], "tool");
        assert_eq!(tool_hits["count"], 1);
        assert_eq!(tool_hits["entities"][0]["id"], "e2");
    }

    #[tokio::test]
    async fn test_get_rag_suggest_and_v1_embeddings_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        // Empty store returns zero suggestions cleanly.
        let Json(empty_suggest) = get_rag_suggest(
            State(state.clone()),
            Query(RagSuggestQuery {
                prefix: "quant".to_string(),
                limit: Some(5),
            }),
        )
        .await
        .unwrap();
        assert_eq!(empty_suggest["count"], 0);
        assert!(empty_suggest["suggestions"].as_array().unwrap().is_empty());

        let bad_limit = get_rag_suggest(
            State(state.clone()),
            Query(RagSuggestQuery {
                prefix: "quant".to_string(),
                limit: Some(0),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_limit.status, StatusCode::BAD_REQUEST);

        let _ = post_remember(
            State(state.clone()),
            Json(RememberRequest {
                content: "Quantization and quantized GGUF models accelerate local inference."
                    .to_string(),
                namespace: Some("ml".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        crate::rag::index_brain(&paths).unwrap();

        let Json(suggest_payload) = get_rag_suggest(
            State(state.clone()),
            Query(RagSuggestQuery {
                prefix: "quant".to_string(),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        let suggestions = suggest_payload["suggestions"]
            .as_array()
            .expect("suggestions array");
        assert!(!suggestions.is_empty());
        assert!(suggestions
            .iter()
            .all(|s| s["term"].as_str().unwrap_or_default().starts_with("quant")));

        // POST /v1/embeddings delegates cleanly to bridge::proxy::handle_embeddings_request.
        let bad_embed = post_v1_embeddings(State(state.clone()), Json(json!({})))
            .await
            .unwrap_err();
        assert_eq!(bad_embed.status, StatusCode::BAD_REQUEST);

        let Json(embed_payload) = post_v1_embeddings(
            State(state),
            Json(json!({
                "model": "panyaforge-embed",
                "input": "Hybrid RAG autocomplete",
                "dimensions": 64
            })),
        )
        .await
        .unwrap();
        assert_eq!(embed_payload["object"], "list");
        assert_eq!(
            embed_payload["data"][0]["embedding"]
                .as_array()
                .expect("embedding vector")
                .len(),
            64
        );
    }

    #[test]
    fn test_validate_ingest_paths_cap_and_control_chars() {
        let at_cap = BrainIngestConfig {
            paths: (0..MAX_INGEST_PATHS)
                .map(|i| format!("/tmp/ingest-{i}"))
                .collect(),
            ..BrainIngestConfig::default()
        };
        validate_ingest_config(&at_cap).unwrap();

        let mut over_cap = at_cap;
        over_cap.paths.push("/tmp/ingest-overflow".to_string());
        assert_eq!(
            validate_ingest_config(&over_cap).unwrap_err().status,
            StatusCode::BAD_REQUEST
        );

        for bad_path in [
            "/tmp/bad\0path",
            "/tmp/bad\npath",
            "/tmp/bad\rpath",
            "/tmp/bad\tpath",
            "/tmp/bad\x1bpath",
        ] {
            let cfg = BrainIngestConfig {
                paths: vec![bad_path.to_string()],
                ..BrainIngestConfig::default()
            };
            assert_eq!(
                validate_ingest_config(&cfg).unwrap_err().status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[test]
    fn test_validate_temporal_bounds_rejects_invalid_inputs() {
        assert_eq!(validate_temporal_bounds(None, None).unwrap(), (None, None));
        assert_eq!(
            validate_temporal_bounds(Some("   "), Some("")).unwrap(),
            (None, None)
        );
        assert_eq!(
            validate_temporal_bounds(Some("2026-05-01T00:00:00Z"), Some("2026-07-01T00:00:00Z"))
                .unwrap(),
            (
                Some("2026-05-01T00:00:00Z".to_string()),
                Some("2026-07-01T00:00:00Z".to_string()),
            )
        );
        assert!(validate_temporal_bounds(
            Some("2026-06-01T12:00:00+07:00"),
            Some("2026-06-01T06:00:00Z"),
        )
        .is_ok());

        let exact_max = "2".repeat(MAX_TIMESTAMP_LEN);
        assert!(validate_temporal_bounds(Some(&exact_max), None).is_ok());

        let too_long = "2".repeat(MAX_TIMESTAMP_LEN + 1);
        assert_eq!(
            validate_temporal_bounds(Some(&too_long), None)
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_temporal_bounds(None, Some(&too_long))
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        for bad_ts in ["2026-05-01\0", "2026-05-01\n", "2026-05-01\r", "2026-05-01\x1b"] {
            assert_eq!(
                validate_temporal_bounds(Some(bad_ts), None)
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
            assert_eq!(
                validate_temporal_bounds(None, Some(bad_ts))
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }

        assert_eq!(
            validate_temporal_bounds(Some("2026-07-01T00:00:00Z"), Some("2026-05-01T00:00:00Z"))
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_temporal_bounds(
                Some("2026-06-01T08:00:00Z"),
                Some("2026-06-01T12:00:00+07:00"),
            )
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_temporal_bounds(Some("2026-07-01"), Some("2026-05-01"))
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn test_post_ingest_and_graph_temporal_reject_hardened_invalid_inputs() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let too_many_paths_body = serde_json::to_vec(&json!({
            "paths": (0..=MAX_INGEST_PATHS)
                .map(|i| format!("/tmp/path-{i}"))
                .collect::<Vec<_>>(),
        }))
        .unwrap();
        let err_too_many = post_ingest(State(state.clone()), Bytes::from(too_many_paths_body))
            .await
            .unwrap_err();
        assert_eq!(err_too_many.status, StatusCode::BAD_REQUEST);

        let ctrl_path_body = serde_json::to_vec(&json!({
            "paths": ["/tmp/bad\npath"],
        }))
        .unwrap();
        let err_ctrl_path = post_ingest(State(state.clone()), Bytes::from(ctrl_path_body))
            .await
            .unwrap_err();
        assert_eq!(err_ctrl_path.status, StatusCode::BAD_REQUEST);

        let nul_path_body = serde_json::to_vec(&json!({
            "paths": ["/tmp/bad\0path"],
        }))
        .unwrap();
        let err_nul_path = post_ingest(State(state.clone()), Bytes::from(nul_path_body))
            .await
            .unwrap_err();
        assert_eq!(err_nul_path.status, StatusCode::BAD_REQUEST);

        let err_too_long_after = get_graph_temporal(
            State(state.clone()),
            Query(GraphTemporalQuery {
                after: Some("x".repeat(MAX_TIMESTAMP_LEN + 1)),
                before: None,
                max_nodes: Some(20),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err_too_long_after.status, StatusCode::BAD_REQUEST);

        let err_ctrl_before = get_graph_temporal(
            State(state.clone()),
            Query(GraphTemporalQuery {
                after: None,
                before: Some("2026-07-01T00:00:00Z\n".to_string()),
                max_nodes: Some(20),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err_ctrl_before.status, StatusCode::BAD_REQUEST);

        let err_inverted = get_graph_temporal(
            State(state),
            Query(GraphTemporalQuery {
                after: Some("2026-08-01T00:00:00Z".to_string()),
                before: Some("2026-05-01T00:00:00Z".to_string()),
                max_nodes: Some(20),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err_inverted.status, StatusCode::BAD_REQUEST);
    }
}
