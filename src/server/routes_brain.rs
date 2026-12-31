use std::cmp::Ordering;
use std::collections::HashMap;
use std::sync::Arc;

use axum::body::Bytes;
use axum::extract::{Extension, FromRef, Path, Query, State};
use axum::http::header::{self, HeaderName, HeaderValue};
use axum::routing::{get, patch, post};
use axum::{Json, Router};
use chrono::{DateTime, NaiveDate, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::brain::heal::{run_brain_heal_scoped, BrainHealConfig, BrainHealthReport};
use crate::brain::learn::LearnScanReport;
use crate::brain::memory::{QuoteAuditSummary, QuoteVerificationResult, UpdateMemoryRequest};
use crate::brain::start::{BrainStartBriefing, BrainStartRequest};
use crate::brain::sync_bundle::{
    export_sync_bundle, export_sync_delta_scoped, import_sync_bundle, import_sync_delta_scoped,
    verify_sync_delta_integrity, PortableSyncBundle, SyncBundleOptions, SyncDeltaBundle,
    SyncDeltaRequest, SyncMergeReport,
};
use crate::brain::tokens::{AuthContext, TokenPermission};
use crate::brain::types::{
    BrainChunk, BrainDatasetExportConfig, BrainDatasetExportResult, BrainDocKind, BrainDocument,
    BrainIngestConfig, BrainIngestReport, BrainOverviewExtended, BrainProxyChatRequest,
    EmbeddingConfig, EntityType, GraphBuildReport, GraphCommunity, GraphPathResult,
    GraphQueryRequest, GraphQueryResponse, IdeaStatus, KnowledgeGraphSnapshot, MemoryItem,
    MemoryKind, RagEvalCase, RagEvalReport, RagIndexStats, RagQueryRequest, RagQueryResponse,
    RecallQuery, RememberRequest, RetrievalMode,
};
use crate::brain::workflows::{detect_knowledge_gaps_scoped, mine_recurring_workflows_scoped};
use crate::brain::workspace::{
    check_topic_drift_scoped, checkpoint_task, clear_temp_memories, complete_agent, complete_task,
    get_task_stack_scoped, interrupt_task, promote_temp_memory, read_temp_memories_scoped,
    register_agent, resume_task, start_task, workspace_overview_scoped, write_temp_memory,
    AgentCompleteRequest, AgentRegisterRequest, AgentStatus, TaskCheckpointRequest,
    TaskCompleteRequest, TaskInterruptRequest, TaskPriority, TaskResumeRequest, TaskStartRequest,
    TaskStep, TempMemoryClearRequest, TempMemoryKind, TempMemoryPromoteRequest,
    TempMemoryReadQuery, TempMemoryVisibility, TempMemoryWriteRequest, TopicDriftRequest,
    WorkspaceOverview,
};
use crate::brain::{
    BlackboardEntry, BlackboardPostRequest, ConsolidationConfig, ConsolidationReport,
    NoseKnowsExportConfig, NoseKnowsExportReport, WatchConfig, WatchState, WatchSyncReport,
};
use crate::bridge::benchmark::{BenchmarkArchitecture, BenchmarkConfig};
use crate::bridge::flywheel::{FeedbackKind, FlywheelRunConfig, LogFeedbackRequest};
use crate::config::StorePaths;
use crate::graphrag::graph::{UiGraphEdge, UiGraphNode};
use crate::graphrag::{
    BiTemporalAnalysis, BlastRadiusReport, CodeImpactIndex, GraphPatchReport, TemporalDiffReport,
    WhyExplanation,
};
use crate::rag::budget::{
    pack_adaptive_budget_scoped, stratified_session_telemetry_snapshot, BudgetPackRequest,
    BudgetPackedResult,
};
use crate::rag::verifier::{verify_answer_scoped, VerifyAnswerRequest};
use crate::rag::{
    AgenticRagRequest, AgenticRagResponse, RaptorQueryResponse, RaptorTree, RerankConfig,
    RerankResult,
};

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
const MAX_EXPORT_DIR_LEN: usize = 1024;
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
const DEFAULT_LEARN_LIMIT: usize = 50;
const MAX_GRAPH_PATCH_DOC_IDS: usize = 500;
const MAX_WATCH_PATHS: usize = 64;
const DEFAULT_BLACKBOARD_LIMIT: usize = 50;
const DEFAULT_RAPTOR_TOP_K: usize = 6;
const DEFAULT_BLAST_RADIUS_HOPS: usize = 3;
const MAX_BLAST_RADIUS_HOPS: usize = 10;
const MAX_CODE_TARGET_LEN: usize = 512;
const DEFAULT_CODE_HOTSPOTS_TOP_K: usize = 20;
const MAX_CODE_HOTSPOTS_TOP_K: usize = 200;
const MAX_CHANGED_FILES: usize = 200;
const DEFAULT_DECISIONS_LIMIT: usize = 50;
const DEFAULT_FEEDBACK_LIMIT: usize = 50;
const MAX_FEEDBACK_LIMIT: usize = 500;
const DEFAULT_FLYWHEEL_LEDGER_LIMIT: usize = 20;
const MAX_FLYWHEEL_LEDGER_LIMIT: usize = 200;
const MAX_VERIFY_ANSWER_LEN: usize = 64 * 1024;
const MAX_VERIFY_PASSAGES: usize = 50;
const DEFAULT_WORKFLOWS_MIN_OCCURRENCES: usize = 2;
const MAX_WORKFLOWS_MIN_OCCURRENCES: usize = 50;
const DEFAULT_WORKFLOWS_LIMIT: usize = 20;
const MAX_WORKFLOWS_LIMIT: usize = 100;
const DEFAULT_KNOWLEDGE_GAPS_LIMIT: usize = 10;
const MAX_KNOWLEDGE_GAPS_LIMIT: usize = 100;
const MAX_NAMESPACE_LEN: usize = 128;
const MAX_QUERY_LEN: usize = 16 * 1024;
const MAX_SHORT_TEXT_LEN: usize = 256;
const MAX_TITLE_LEN: usize = 1024;
const MAX_CONTENT_LEN: usize = 256 * 1024;
const MAX_PASSAGE_TEXT_LEN: usize = 64 * 1024;
const MAX_FEEDBACK_CHUNK_IDS: usize = 100;
const MAX_TAGS: usize = 64;
const MAX_GUEST_SCOPES: usize = 64;
const MAX_PROXY_MESSAGES: usize = 256;
const MAX_EVAL_ITEMS_PER_CASE: usize = 100;
const MAX_SYNC_BUNDLE_MEMORIES: usize = 10_000;
const MAX_SYNC_BUNDLE_BLACKBOARD: usize = 2_000;
const MAX_SYNC_BUNDLE_SKILLS: usize = 2_000;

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
        .route("/api/brain/memories/{id}/pin", post(post_pin_memory))
        .route(
            "/api/brain/memories/{id}",
            patch(patch_memory).delete(delete_memory),
        )
        .route("/api/brain/ingest", post(post_ingest))
        .route("/api/brain/timeline", get(get_timeline))
        .route("/api/brain/documents", get(get_documents))
        // Round 3: Session Start, Self-Learning, Quote Verification, Exclusions & Guest Tokens
        .route("/api/brain/start", post(post_brain_start))
        .route("/api/brain/learn", post(post_brain_learn))
        .route("/api/brain/drafts", get(get_brain_drafts))
        .route("/api/brain/drafts/{id}/approve", post(post_approve_draft))
        .route("/api/brain/drafts/{id}/reject", post(post_reject_draft))
        .route("/api/brain/verify-quote", post(post_verify_quote))
        .route("/api/brain/quote-audit", get(get_quote_audit))
        .route(
            "/api/brain/exclude",
            get(get_excluded_folders)
                .post(post_excluded_folder)
                .delete(delete_excluded_folder),
        )
        .route("/api/brain/ingest-noseknows", post(post_ingest_noseknows))
        .route("/api/brain/export-noseknows", post(post_export_noseknows))
        .route(
            "/api/brain/tokens",
            get(get_guest_tokens).post(post_create_guest_token),
        )
        .route("/api/brain/tokens/{id}/revoke", post(post_revoke_guest_token))
        .route("/api/brain/tokens/{id}/rotate", post(post_rotate_guest_token))
        // Phase 25: Live Vault Watcher & Multi-Agent Blackboard
        .route("/api/brain/watch", get(get_watch_config))
        .route("/api/brain/watch/sync", post(post_watch_sync))
        .route(
            "/api/brain/blackboard",
            get(get_blackboard).post(post_blackboard_entry),
        )
        .route(
            "/api/brain/blackboard/{id}/resolve",
            post(post_resolve_blackboard),
        )
        // Phase 26: Sleep Consolidation & Procedural Skill Mining + v0.3 Evolving Brain & Video-to-Skill
        .route("/api/brain/consolidate", post(post_brain_consolidate))
        .route("/api/brain/skills", get(get_brain_skills))
        .route("/api/brain/skills/video", post(post_brain_skills_video))
        .route("/api/brain/skills/drafts", get(get_brain_skill_drafts))
        .route(
            "/api/brain/skills/drafts/{id}/approve",
            post(post_approve_brain_skill_draft),
        )
        .route(
            "/api/brain/skills/drafts/{id}/reject",
            post(post_reject_brain_skill_draft),
        )
        .route(
            "/api/brain/skills/{id}/outcome",
            post(post_brain_skill_outcome),
        )
        .route(
            "/api/brain/skills/{id}/export-md",
            get(get_brain_skill_export_md),
        )
        // Hybrid RAG
        .route("/api/rag/index", post(post_rag_index))
        .route("/api/rag/query", post(post_rag_query))
        .route("/api/rag/similar/{chunk_id}", get(get_rag_similar))
        .route("/api/rag/health", get(get_rag_health))
        .route("/api/rag/suggest", get(get_rag_suggest))
        // Phase 27: Agentic RAG, ColBERT MaxSim Reranker & RAPTOR Trees
        .route("/api/rag/agentic", post(post_rag_agentic))
        .route("/api/rag/rerank", post(post_rag_rerank))
        .route("/api/rag/raptor/build", post(post_raptor_build))
        .route("/api/rag/raptor/query", post(post_raptor_query))
        // Phase 46: Prospective Anticipatory Next-Hop Context Prefetch
        .route("/api/rag/prospective", post(post_rag_prospective))
        // Knowledge Graph & GraphRAG
        .route("/api/graph/build", post(post_graph_build))
        .route("/api/graph/patch", post(post_graph_patch))
        .route("/api/graph/hippo/build", post(post_graph_hippo_build))
        .route("/api/graph/hippo/stats", get(get_graph_hippo_stats))
        .route("/api/graph/hippo/query", post(post_graph_hippo_query))
        .route(
            "/api/graph/hippo/conductance",
            post(post_graph_hippo_conductance),
        )
        .route(
            "/api/graph/hippo/predict-links",
            post(post_graph_hippo_predict_links),
        )
        .route(
            "/api/graph/hippo/supernodes",
            get(get_graph_hippo_supernodes),
        )
        .route(
            "/api/graph/hippo/plasticity",
            get(get_graph_hippo_plasticity),
        )
        .route(
            "/api/graph/hippo/plasticity/train",
            post(post_graph_hippo_plasticity_train),
        )
        .route(
            "/api/graph/hippo/plasticity/reset",
            post(post_graph_hippo_plasticity_reset),
        )
        .route("/api/graph/hippo/wave2", post(post_graph_hippo_wave2))
        .route("/api/graph/snapshot", get(get_graph_snapshot))
        .route("/api/graph/query", post(post_graph_query))
        .route("/api/graph/search", get(get_graph_search))
        .route("/api/graph/neighbors", get(get_graph_neighbors))
        .route("/api/graph/path", get(get_graph_path))
        .route("/api/graph/communities", get(get_graph_communities))
        .route("/api/graph/bridges", get(get_graph_bridges))
        .route("/api/graph/temporal", get(get_graph_temporal))
        .route("/api/graph/bitemporal", get(get_graph_bitemporal))
        .route("/api/graph/time-travel", post(post_graph_time_travel))
        .route("/api/graph/belief-diff", get(get_graph_belief_diff))
        .route("/api/graph/export/mermaid", get(get_graph_export_mermaid))
        .route("/api/graph/export/graphml", get(get_graph_export_graphml))
        // Phase 28: Code Impact Graph & Decision Lineage ("Why?")
        .route("/api/code/impact/build", post(post_code_impact_build))
        .route(
            "/api/code/impact/blast-radius",
            post(post_code_blast_radius),
        )
        // Phase 33: Code Impact Intelligence (Hotspots, Test Selection & Call-Chain Trace)
        .route("/api/code/impact/hotspots", post(post_code_impact_hotspots))
        .route(
            "/api/code/impact/recommend-tests",
            post(post_code_impact_recommend_tests),
        )
        .route("/api/code/impact/trace", post(post_code_impact_trace))
        .route("/api/graph/explain-why", post(post_graph_explain_why))
        .route("/api/graph/decisions", get(get_graph_decisions))
        // Second Brain <-> Data Factory Bridge & OpenAI RAG Proxy
        .route("/api/bridge/export-dataset", post(post_bridge_export_dataset))
        .route("/api/bridge/export-all", post(post_bridge_export_all))
        .route("/api/bridge/export-mcp-sft", post(post_bridge_export_mcp_sft))
        .route("/api/bridge/eval", post(post_bridge_eval))
        .route("/api/bridge/compare-modes", post(post_bridge_compare_modes))
        // Phase 29: Retrieval Feedback & Self-Improving Flywheel
        .route(
            "/api/bridge/feedback",
            get(get_bridge_feedback).post(post_bridge_feedback),
        )
        .route("/api/bridge/flywheel/run", post(post_bridge_flywheel_run))
        .route(
            "/api/bridge/flywheel/ledger",
            get(get_bridge_flywheel_ledger),
        )
        // Phase 30: Beyond-Paper Benchmark Suite
        .route("/api/bridge/benchmark", post(post_bridge_benchmark))
        .route(
            "/api/bridge/benchmark/latest",
            get(get_bridge_benchmark_latest),
        )
        // Phase 31: Studio UI v4 Beyond-Paper Aggregated Summary
        .route(
            "/api/brain/beyond-paper/summary",
            get(get_beyond_paper_summary),
        )
        // Phase 32: Portable Sync Bundles & Adaptive Context-Budget Packer
        .route(
            "/api/brain/sync-bundle/export",
            post(post_sync_bundle_export),
        )
        .route(
            "/api/brain/sync-bundle/import",
            post(post_sync_bundle_import),
        )
        // v0.6: Live Telemetry, Autonomous Brain Self-Healing & Incremental Cursor Delta Sync
        .route("/api/brain/telemetry", get(get_brain_telemetry))
        .route("/api/brain/heal", post(post_brain_heal))
        .route("/api/brain/sync/delta", post(post_sync_delta))
        // Multi-Agent Workspace, Ephemeral Temp Memory & Interruptible Task Stack
        .route("/api/brain/workspace", get(get_brain_workspace))
        .route(
            "/api/brain/workspace/agents",
            post(post_brain_workspace_agents),
        )
        .route(
            "/api/brain/workspace/temp-memory",
            post(post_brain_workspace_temp_memory),
        )
        .route(
            "/api/brain/workspace/tasks",
            post(post_brain_workspace_tasks),
        )
        .route("/api/rag/budget-pack", post(post_rag_budget_pack))
        // Phase 34: RAG Answer Groundedness & Claim Verifier
        .route("/api/rag/verify-answer", post(post_rag_verify_answer))
        // Phase 35: Recurring Workflow Mining & Knowledge Gap Detection
        .route("/api/brain/workflows", get(get_brain_workflows))
        .route("/api/brain/knowledge-gaps", get(get_brain_knowledge_gaps))
        .route("/api/mcp/clients", get(get_mcp_clients))
        .route("/api/mcp/install", post(post_mcp_install))
        .route(
            "/api/brain/api-settings",
            get(get_brain_api_settings).post(post_brain_api_settings),
        )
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

#[derive(Debug, Deserialize, Default)]
struct BrainLearnRequest {
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    commit: bool,
}

#[derive(Debug, Deserialize, Default)]
struct ListDraftsQuery {
    #[serde(default)]
    scope: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct ApproveDraftRequest {
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    content: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct VerifyQuoteRequest {
    #[serde(default)]
    memory_id: Option<String>,
    #[serde(default)]
    quote: Option<String>,
    #[serde(default)]
    source_hint: Option<String>,
}

#[derive(Debug, Deserialize)]
struct AddExcludeRequest {
    path: String,
    #[serde(default)]
    purge: bool,
}

#[derive(Debug, Deserialize, Default)]
struct DeleteExcludeRequest {
    #[serde(default)]
    path: Option<String>,
}

#[derive(Debug, Deserialize)]
struct IngestNoseKnowsRequest {
    path: String,
    #[serde(default = "default_true")]
    redact_pii: bool,
}

#[derive(Debug, Deserialize)]
struct CreateGuestTokenRequest {
    label: String,
    scopes: Vec<String>,
    #[serde(default)]
    permission: TokenPermission,
    #[serde(default)]
    ttl_days: Option<u32>,
    #[serde(default)]
    base_url: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct RotateGuestTokenRequest {
    #[serde(default)]
    base_url: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct GraphPatchRequest {
    #[serde(default)]
    changed_doc_ids: Vec<String>,
    #[serde(default)]
    removed_doc_ids: Vec<String>,
}

#[derive(Debug, Deserialize, Default)]
struct HippoQueryApiRequest {
    query: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    passage_node_weight: Option<f64>,
    #[serde(default)]
    damping_alpha: Option<f64>,
    #[serde(default)]
    ppr_iterations: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct HippoConductanceApiRequest {
    query: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    passage_node_weight: Option<f64>,
    #[serde(default)]
    damping_alpha: Option<f64>,
    #[serde(default)]
    ppr_iterations: Option<usize>,
    #[serde(default)]
    intent: Option<String>,
    #[serde(default)]
    as_of: Option<String>,
    #[serde(default)]
    enable_typed_conductance: Option<bool>,
    #[serde(default)]
    enable_pattern_separation: Option<bool>,
    #[serde(default)]
    hub_inhibition_strength: Option<f64>,
    #[serde(default)]
    max_passages_per_doc: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct PlasticityResetPayload {
    #[serde(default)]
    namespace: Option<String>,
}

#[derive(Debug, Serialize)]
struct WatchConfigResponse {
    config: WatchConfig,
    state: WatchState,
}

#[derive(Debug, Deserialize, Default)]
struct WatchSyncRequest {
    #[serde(default)]
    paths: Option<Vec<String>>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    interval_secs: Option<u64>,
    #[serde(default)]
    redact_pii: Option<bool>,
    #[serde(default)]
    auto_patch_graph: Option<bool>,
    #[serde(default)]
    auto_patch_rag: Option<bool>,
    #[serde(default)]
    save_config: bool,
}

#[derive(Debug, Deserialize, Default)]
struct ListBlackboardQuery {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    include_resolved: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct ResolveBlackboardRequest {
    #[serde(default)]
    resolved_by: Option<String>,
}

#[derive(Debug, Deserialize)]
struct GraphTimeTravelRequest {
    query: String,
    #[serde(default)]
    mode: Option<String>,
    #[serde(default)]
    as_of: Option<String>,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    max_hops: Option<usize>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    max_context_tokens: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GraphBeliefDiffQuery {
    from: String,
    to: String,
}

#[derive(Debug, Deserialize, Default)]
struct BrainSkillsQuery {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    save: Option<bool>,
    #[serde(default)]
    include_drafts: Option<bool>,
}

#[derive(Debug, Deserialize, Default)]
struct BrainSkillDraftsQuery {
    #[serde(default)]
    scope: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct ApproveVideoSkillDraftRequest {
    #[serde(default)]
    provenance: Option<String>,
    #[serde(default)]
    confirm_safety_flags: Option<bool>,
}

#[derive(Debug, Deserialize)]
struct ReportSkillOutcomeRequest {
    outcome: String,
    #[serde(default)]
    session_id: Option<String>,
}

#[derive(Debug, Deserialize)]
struct RagRerankRequest {
    query: String,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    blend_alpha: Option<f64>,
    #[serde(default)]
    proximity_weight: Option<f64>,
    #[serde(default)]
    title_weight: Option<f64>,
}

#[derive(Debug, Deserialize)]
struct RaptorQueryRequest {
    query: String,
    #[serde(default)]
    top_k: Option<usize>,
    #[serde(default)]
    namespace: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct CodeImpactBuildRequest {
    #[serde(default)]
    repo_dir: Option<String>,
}

#[derive(Debug, Deserialize)]
struct CodeBlastRadiusRequest {
    target: String,
    #[serde(default)]
    max_hops: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct CodeImpactHotspotsRequest {
    #[serde(default)]
    top_k: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct CodeImpactRecommendTestsRequest {
    changed_files: Vec<String>,
    #[serde(default)]
    max_hops: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct CodeImpactTraceRequest {
    from: String,
    to: String,
    #[serde(default)]
    max_hops: Option<usize>,
}

#[derive(Debug, Deserialize)]
struct GraphExplainWhyRequest {
    topic: String,
    #[serde(default)]
    scope: Option<String>,
}

#[derive(Debug, Deserialize, Default)]
struct GraphDecisionsQuery {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct BridgeFeedbackQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    kind: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct BridgeFlywheelLedgerQuery {
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Deserialize)]
struct SyncBundleImportRequest {
    bundle: PortableSyncBundle,
    #[serde(default)]
    dry_run: bool,
}

#[derive(Debug, Deserialize, Default)]
struct BrainWorkflowsQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    min_occurrences: Option<usize>,
    #[serde(default)]
    limit: Option<usize>,
}

#[derive(Debug, Deserialize, Default)]
struct BrainKnowledgeGapsQuery {
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    limit: Option<usize>,
}

// --- Second Brain Vault Handlers --------------------------------------------

async fn get_overview(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<BrainOverviewExtended>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let overview = run_blocking(move || {
        crate::brain::brain_overview_extended(&paths, allowed_scopes.as_deref())
            .map_err(internal_error)
    })
    .await?;
    Ok(Json(overview))
}

async fn get_brain_readiness(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());

    let readiness = run_blocking(move || {
        if no_disk_write {
            let overview = crate::brain::brain_overview_scoped(&paths, allowed_scopes.as_deref())
                .map_err(internal_error)?;
            return Ok(build_scoped_brain_readiness(&overview));
        }
        let stats = crate::profile::load_or_compute_profile(&paths).map_err(internal_error)?;
        Ok(crate::profile::build_second_brain_readiness(&paths, &stats))
    })
    .await?;
    Ok(Json(readiness))
}

async fn get_memories(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<ListMemoriesQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let namespace = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;
    let include_expired = params.include_expired.unwrap_or(false);

    let (memories, namespaces) = run_blocking(move || {
        let mut memories =
            crate::brain::list_memories(&paths, namespace.as_deref(), include_expired)
                .map_err(internal_error)?;
        let mut namespaces = crate::brain::list_namespaces(&paths).map_err(internal_error)?;
        if allowed_scopes.is_some() {
            memories.retain(|m| scope_allows_namespace(allowed_scopes.as_deref(), &m.namespace));
            namespaces.retain(|ns| scope_allows_namespace(allowed_scopes.as_deref(), ns));
        }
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
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;

    let stats = run_blocking(move || {
        let mut stats = crate::brain::memory::memory_stats(&paths).map_err(internal_error)?;
        if allowed_scopes.is_some() {
            stats.retain(|s| scope_allows_namespace(allowed_scopes.as_deref(), &s.namespace));
        }
        Ok(stats)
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
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<MemoriesMarkdownQuery>,
) -> Result<([(HeaderName, HeaderValue); 1], String), ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let namespace = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;

    let markdown = run_blocking(move || {
        crate::brain::memory::export_memories_markdown_scoped(
            &paths,
            namespace.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_scoped_error)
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
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<MemoryConflictsQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let namespace = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;
    let threshold = params.threshold.unwrap_or(DEFAULT_CONFLICT_THRESHOLD);
    if !threshold.is_finite() || !(0.0..=1.0).contains(&threshold) {
        return Err(ApiError::bad_request(
            "threshold must be a finite number within 0.0..=1.0",
        ));
    }

    let conflicts = run_blocking(move || {
        if let Some(scopes) = allowed_scopes.as_deref() {
            if namespace.is_none() {
                let mut combined = Vec::new();
                for scope in dedup_scopes(scopes) {
                    let mut scoped = crate::brain::memory::find_potential_conflicts(
                        &paths,
                        Some(&scope),
                        threshold,
                    )
                    .map_err(internal_error)?;
                    combined.append(&mut scoped);
                }
                combined.sort_by(|a, b| {
                    b.similarity
                        .total_cmp(&a.similarity)
                        .then_with(|| a.namespace.cmp(&b.namespace))
                        .then_with(|| a.id_a.cmp(&b.id_a))
                        .then_with(|| a.id_b.cmp(&b.id_b))
                });
                combined.truncate(50);
                return Ok(combined);
            }
        }
        crate::brain::memory::find_potential_conflicts(&paths, namespace.as_deref(), threshold)
            .map_err(internal_error)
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
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let (out_path, bundle) = run_blocking(move || {
        let ts = Utc::now().format("%Y%m%dT%H%M%SZ");
        let out_path = paths
            .exports
            .join(format!("panyaforge_brain_backup_{ts}.json"));
        let bundle =
            crate::brain::export_brain_bundle(&paths, &out_path).map_err(internal_error)?;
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
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<RememberRequest>,
) -> Result<Json<MemoryItem>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_remember_request(&req)?;
    if let Some(Extension(ctx @ AuthContext::Guest { .. })) = auth.as_ref() {
        let target_ns = req
            .namespace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .unwrap_or("default");
        if !ctx.can_access_scope(target_ns) {
            return Err(ApiError::forbidden(
                "Forbidden scope: requested namespace is outside allowed token scopes",
            ));
        }
    }

    let item = run_blocking(move || {
        if let (Some(scopes), Some(supersedes_id)) = (
            allowed_scopes.as_deref(),
            req.supersedes
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty()),
        ) {
            let existing_items = crate::brain::load_all_memories(&paths).map_err(internal_error)?;
            if let Some(existing) = existing_items.iter().find(|m| m.id == supersedes_id) {
                if !scope_allows_namespace(Some(scopes), &existing.namespace) {
                    return Err(ApiError::forbidden(
                        "Forbidden scope: superseded memory is outside allowed token scopes",
                    ));
                }
            }
        }
        let item = crate::brain::remember(&paths, req)
            .map_err(|err| ApiError::bad_request(sanitize_error_message(&err.to_string())))?;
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
    auth: Option<Extension<AuthContext>>,
    Json(query): Json<RecallQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_recall_query(&query)?;

    let hits = run_blocking(move || {
        crate::brain::recall_scoped(&paths, &query, allowed_scopes.as_deref())
            .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(json!({ "hits": hits })))
}

async fn post_pin_memory(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    Json(req): Json<PinMemoryRequest>,
) -> Result<Json<MemoryItem>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_id = validate_id(&id, "memory id")?;
    let pinned = req.pinned;

    let item = run_blocking(move || {
        verify_existing_memory_scope(&paths, &clean_id, allowed_scopes.as_deref())?;
        crate::brain::set_pinned(&paths, &clean_id, pinned)
            .map_err(internal_error)?
            .ok_or_else(|| ApiError::not_found("memory not found"))
    })
    .await?;
    Ok(Json(item))
}

#[derive(Debug, Default, Deserialize)]
struct PatchMemoryQuery {
    #[serde(default)]
    repair: bool,
    #[serde(default)]
    source_agent: Option<String>,
}

#[derive(Debug, Default, Deserialize)]
struct DeleteMemoryQuery {
    #[serde(default)]
    cascade_quarantine: bool,
}

async fn patch_memory(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<PatchMemoryQuery>,
    Json(patch): Json<UpdateMemoryRequest>,
) -> Result<Json<MemoryItem>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_id = validate_id(&id, "memory id")?;
    validate_update_memory_request(&patch)?;
    if let (Some(Extension(ctx @ AuthContext::Guest { .. })), Some(raw_ns)) =
        (auth.as_ref(), patch.namespace.as_deref())
    {
        let target_ns = if raw_ns.trim().is_empty() {
            "default"
        } else {
            raw_ns.trim()
        };
        if !ctx.can_access_scope(target_ns) {
            return Err(ApiError::forbidden(
                "Forbidden scope: target namespace is outside allowed token scopes",
            ));
        }
    }

    let do_repair = query.repair;
    let repair_agent = query.source_agent;

    let item = run_blocking(move || {
        verify_existing_memory_scope(&paths, &clean_id, allowed_scopes.as_deref())?;
        let old_chunk_ids = collect_memory_chunk_ids(&paths, &clean_id);
        let has_non_content_patch = patch.title.is_some()
            || patch.kind.is_some()
            || patch.namespace.is_some()
            || patch.tags.is_some()
            || patch.importance.is_some()
            || patch.pinned.is_some()
            || patch.idea_status.is_some()
            || patch.derived_from.is_some()
            || patch.falsified_reason.is_some()
            || patch.benchmark_delta.is_some()
            || patch.concept_edges.is_some();

        let updated = if do_repair && !has_non_content_patch {
            crate::brain::memory::repair_derived_memory(
                &paths,
                &clean_id,
                patch.content.as_deref(),
                repair_agent.as_deref(),
            )
            .map_err(|err| {
                let msg = sanitize_error_message(&err.to_string());
                if msg.to_ascii_lowercase().contains("must not be empty") {
                    ApiError::bad_request(msg)
                } else {
                    ApiError::internal(msg)
                }
            })?
        } else {
            let patched = crate::brain::memory::update_memory(&paths, &clean_id, patch).map_err(
                |err| {
                    let msg = sanitize_error_message(&err.to_string());
                    if msg.to_ascii_lowercase().contains("must not be empty") {
                        ApiError::bad_request(msg)
                    } else {
                        ApiError::internal(msg)
                    }
                },
            )?;
            if do_repair && patched.is_some() {
                crate::brain::memory::repair_derived_memory(
                    &paths,
                    &clean_id,
                    None,
                    repair_agent.as_deref(),
                )
                .map_err(internal_error)?
            } else {
                patched
            }
        }
        .ok_or_else(|| ApiError::not_found("memory not found"))?;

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
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    axum::extract::Query(query): axum::extract::Query<DeleteMemoryQuery>,
) -> Result<Json<Value>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_id = validate_id(&id, "memory id")?;
    let id_for_resp = clean_id.clone();
    let cascade_quarantine = query.cascade_quarantine;

    let report = run_blocking(move || {
        verify_existing_memory_scope(&paths, &clean_id, allowed_scopes.as_deref())?;
        let chunk_ids = collect_memory_chunk_ids(&paths, &clean_id);
        let report =
            crate::brain::forget_with_correlation_audit(&paths, &clean_id, cascade_quarantine)
                .map_err(internal_error)?;
        if !report.deleted {
            return Err(ApiError::not_found("memory not found"));
        }
        let _ = crate::brain::ingest::remove_memory_from_corpus(&paths, &clean_id);
        for chunk_id in chunk_ids {
            let _ = crate::rag::remove_chunk_from_indexes(&paths, &chunk_id);
        }
        if cascade_quarantine {
            for cand in &report.correlated_leak_candidates {
                if !cand.quarantined {
                    continue;
                }
                let q_chunks = collect_memory_chunk_ids(&paths, &cand.memory_id);
                let _ = crate::brain::ingest::remove_memory_from_corpus(&paths, &cand.memory_id);
                for chunk_id in q_chunks {
                    let _ = crate::rag::remove_chunk_from_indexes(&paths, &chunk_id);
                }
            }
        }
        Ok(report)
    })
    .await?;

    Ok(Json(json!({
        "deleted": true,
        "id": id_for_resp,
        "cascade_quarantine": report.cascade_quarantine,
        "quarantined_count": report.quarantined_count,
        "correlated_leak_candidates": report.correlated_leak_candidates,
    })))
}

async fn post_ingest(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<BrainIngestApiResponse>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: BrainIngestApiRequest = parse_optional_json(&body)?;
    validate_ingest_config(&req.config)?;

    let resp = run_blocking(move || {
        let report =
            crate::brain::ingest_brain(&paths, &req.config).map_err(internal_error)?;
        let rag_stats = if req.auto_index_rag {
            Some(crate::rag::index_brain(&paths).map_err(internal_error)?)
        } else {
            None
        };
        let graph_report = if req.auto_build_graph {
            Some(crate::graphrag::build_graph_from_brain(&paths).map_err(internal_error)?)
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
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<TimelineQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let namespace = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_TIMELINE_LIMIT))?;

    let entries = run_blocking(move || {
        if let Some(scopes) = allowed_scopes.as_deref() {
            if namespace.is_none() {
                let mut combined = Vec::new();
                for scope in dedup_scopes(scopes) {
                    let mut scoped = crate::brain::build_timeline(&paths, Some(&scope), limit)
                        .map_err(internal_error)?;
                    combined.append(&mut scoped);
                }
                combined.sort_by(|a, b| {
                    let time_ord = match (parse_rfc3339(&a.timestamp), parse_rfc3339(&b.timestamp))
                    {
                        (Some(dt_a), Some(dt_b)) => dt_b.cmp(&dt_a),
                        (Some(_), None) => Ordering::Less,
                        (None, Some(_)) => Ordering::Greater,
                        (None, None) => b.timestamp.cmp(&a.timestamp),
                    };
                    time_ord.then_with(|| a.id.cmp(&b.id))
                });
                combined.truncate(limit);
                return Ok(combined);
            }
        }
        crate::brain::build_timeline(&paths, namespace.as_deref(), limit).map_err(internal_error)
    })
    .await?;

    Ok(Json(json!({ "entries": entries })))
}

async fn get_documents(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<DocumentsQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let namespace = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_DOCUMENTS_LIMIT))?;

    let (documents, total) = run_blocking(move || {
        let mut docs = crate::brain::load_documents(&paths).map_err(internal_error)?;
        if allowed_scopes.is_some() {
            docs.retain(|doc| scope_allows_namespace(allowed_scopes.as_deref(), &doc.namespace));
        }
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

// --- Round 3 Handlers: Start, Learn, Drafts, Quotes, Exclusions & Tokens ----

async fn post_brain_start(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<BrainStartBriefing>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let mut req: BrainStartRequest = parse_optional_json(&body)?;
    validate_brain_start_request(&req)?;
    if let Some(guest_scopes) = allowed_scopes {
        req.allowed_scopes = Some(guest_scopes);
    }

    let briefing = run_blocking(move || {
        crate::brain::build_brain_start(&paths, &req).map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(briefing))
}

async fn post_brain_learn(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<LearnScanReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: BrainLearnRequest = parse_optional_json(&body)?;
    let limit = validate_limit(req.limit.unwrap_or(DEFAULT_LEARN_LIMIT))?;
    let dry_run = !req.commit;

    let report = run_blocking(move || {
        crate::brain::draft_from_corrections_local(&paths, limit, dry_run)
            .map_err(internal_error)
    })
    .await?;
    Ok(Json(report))
}

async fn get_brain_drafts(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<ListDraftsQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let scope = validate_optional_namespace_field(params.scope.as_deref(), "scope")?;

    let drafts = run_blocking(move || {
        crate::brain::list_pending_drafts(&paths, scope.as_deref()).map_err(internal_error)
    })
    .await?;

    let count = drafts.len();
    Ok(Json(json!({
        "count": count,
        "drafts": drafts,
    })))
}

async fn post_approve_draft(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<MemoryItem>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_id = validate_id(&id, "draft id")?;
    let req: ApproveDraftRequest = parse_optional_json(&body)?;
    let title = validate_optional_text_field(req.title.as_deref(), MAX_TITLE_LEN, "title")?;
    let content = validate_optional_text_field(req.content.as_deref(), MAX_CONTENT_LEN, "content")?;

    let item = run_blocking(move || {
        let item =
            crate::brain::approve_draft(&paths, &clean_id, content.as_deref(), title.as_deref())
                .map_err(|err| {
                    let msg = sanitize_error_message(&format!("{err:#}"));
                    if msg.to_ascii_lowercase().contains("not found") {
                        ApiError::not_found(msg)
                    } else {
                        ApiError::internal(msg)
                    }
                })?;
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

async fn post_reject_draft(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_id = validate_id(&id, "draft id")?;
    let id_for_resp = clean_id.clone();

    run_blocking(move || {
        let rejected =
            crate::brain::reject_draft(&paths, &clean_id).map_err(internal_error)?;
        if !rejected {
            return Err(ApiError::not_found("learning draft not found"));
        }
        Ok(())
    })
    .await?;

    Ok(Json(json!({
        "rejected": true,
        "id": id_for_resp,
    })))
}

async fn post_verify_quote(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<VerifyQuoteRequest>,
) -> Result<Json<QuoteVerificationResult>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let memory_id =
        validate_optional_single_line_field(req.memory_id.as_deref(), MAX_ID_LEN, "memory_id")?;
    let quote = validate_optional_text_field(req.quote.as_deref(), MAX_QUERY_LEN, "quote")?;
    let source_hint = validate_optional_single_line_field(
        req.source_hint.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "source_hint",
    )?;
    let clean_memory_id = match memory_id {
        Some(raw) => Some(validate_id(&raw, "memory_id")?),
        None => None,
    };
    if clean_memory_id.is_none() && quote.is_none() {
        return Err(ApiError::bad_request(
            "either memory_id or quote must be provided",
        ));
    }

    let result = run_blocking(move || {
        if let Some(mem_id) = clean_memory_id {
            crate::brain::verify_memory_quote(&paths, &mem_id, allowed_scopes.as_deref()).map_err(
                |err| {
                    let msg = sanitize_error_message(&format!("{err:#}"));
                    let lower = msg.to_ascii_lowercase();
                    if is_forbidden_scope_error(&lower) {
                        ApiError::forbidden(msg)
                    } else if lower.contains("not found") {
                        ApiError::not_found(msg)
                    } else {
                        ApiError::internal(msg)
                    }
                },
            )
        } else {
            let quote_text = quote.unwrap_or_default();
            crate::brain::verify_quote_in_sources(
                &paths,
                &quote_text,
                source_hint.as_deref(),
                allowed_scopes.as_deref(),
            )
            .map_err(classify_scoped_error)
        }
    })
    .await?;

    Ok(Json(result))
}

async fn get_quote_audit(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<QuoteAuditSummary>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;

    let summary = run_blocking(move || {
        crate::brain::memory::audit_all_memory_quotes(&paths, allowed_scopes.as_deref())
            .map_err(classify_scoped_error)
    })
    .await?;

    Ok(Json(summary))
}

async fn get_excluded_folders(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;

    let folders = run_blocking(move || {
        crate::brain::exclude::list_excluded_folders(&paths).map_err(internal_error)
    })
    .await?;

    let count = folders.len();
    Ok(Json(json!({
        "count": count,
        "folders": folders,
    })))
}

async fn post_excluded_folder(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<AddExcludeRequest>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_path = validate_fs_path(&req.path, "path")?;
    let purge = req.purge;

    let payload = run_blocking(move || {
        let folder = std::path::Path::new(&clean_path);
        if purge {
            let report = crate::brain::exclude::purge_excluded_everywhere(&paths, folder)
                .map_err(classify_path_error)?;
            let folders = crate::brain::exclude::list_excluded_folders(&paths)
                .map_err(internal_error)?;
            let count = folders.len();
            Ok(json!({
                "purged": true,
                "count": count,
                "folders": folders,
                "report": report,
            }))
        } else {
            let folders = crate::brain::exclude::add_excluded_folder(&paths, folder)
                .map_err(classify_path_error)?;
            let count = folders.len();
            Ok(json!({
                "purged": false,
                "count": count,
                "folders": folders,
            }))
        }
    })
    .await?;

    Ok(Json(payload))
}

async fn delete_excluded_folder(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(query): Query<DeleteExcludeRequest>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let raw_path = if let Some(path) = query.path {
        path
    } else {
        let body_req: DeleteExcludeRequest = parse_optional_json(&body)?;
        body_req
            .path
            .ok_or_else(|| ApiError::bad_request("path must not be empty"))?
    };
    let clean_path = validate_fs_path(&raw_path, "path")?;
    let path_for_resp = clean_path.clone();

    let folders = run_blocking(move || {
        let removed = crate::brain::exclude::remove_excluded_folder(
            &paths,
            std::path::Path::new(&clean_path),
        )
        .map_err(classify_path_error)?;
        if !removed {
            return Err(ApiError::not_found("excluded folder not found"));
        }
        crate::brain::exclude::list_excluded_folders(&paths).map_err(internal_error)
    })
    .await?;

    let count = folders.len();
    Ok(Json(json!({
        "removed": true,
        "path": path_for_resp,
        "count": count,
        "folders": folders,
    })))
}

async fn post_ingest_noseknows(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<IngestNoseKnowsRequest>,
) -> Result<Json<BrainIngestReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_path = validate_fs_path(&req.path, "path")?;
    let redact_pii = req.redact_pii;

    let report = run_blocking(move || {
        crate::brain::ingest::ingest_noseknows_notes_dir(
            &paths,
            std::path::Path::new(&clean_path),
            redact_pii,
        )
        .map_err(classify_path_error)
    })
    .await?;

    Ok(Json(report))
}

async fn post_export_noseknows(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(mut cfg): Json<NoseKnowsExportConfig>,
) -> Result<Json<NoseKnowsExportReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    cfg.out_dir = validate_export_out_dir(&cfg.out_dir)?;
    cfg.scope = validate_optional_namespace_field(cfg.scope.as_deref(), "scope")?;

    let report = run_blocking(move || {
        crate::brain::export_panyaforge_to_noseknows_md(&paths, &cfg).map_err(classify_path_error)
    })
    .await?;

    Ok(Json(report))
}

async fn get_guest_tokens(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;

    let (tokens, active_count) = run_blocking(move || {
        let tokens = crate::brain::list_guest_tokens(&paths).map_err(internal_error)?;
        let active_count = crate::brain::tokens::active_guest_tokens_count(&paths);
        Ok((tokens, active_count))
    })
    .await?;

    let count = tokens.len();
    Ok(Json(json!({
        "count": count,
        "active_count": active_count,
        "tokens": tokens,
    })))
}

async fn post_create_guest_token(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<CreateGuestTokenRequest>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    validate_single_line_field(&req.label, MAX_SHORT_TEXT_LEN, "label")?;
    if req.label.trim().is_empty() {
        return Err(ApiError::bad_request("label must not be empty"));
    }
    if req.scopes.is_empty() {
        return Err(ApiError::bad_request(
            "scopes must contain at least one scope",
        ));
    }
    if req.scopes.len() > MAX_GUEST_SCOPES {
        return Err(ApiError::bad_request(format!(
            "scopes exceeds maximum of {MAX_GUEST_SCOPES} entries"
        )));
    }
    for scope in &req.scopes {
        validate_single_line_field(scope, MAX_NAMESPACE_LEN * 4, "scopes")?;
        if scope.trim().chars().count() > MAX_NAMESPACE_LEN {
            return Err(ApiError::bad_request(format!(
                "scopes entry exceeds maximum length of {MAX_NAMESPACE_LEN} characters"
            )));
        }
    }
    if let Some(days) = req.ttl_days {
        if !(crate::brain::tokens::MIN_TTL_DAYS..=crate::brain::tokens::MAX_TTL_DAYS)
            .contains(&days)
        {
            return Err(ApiError::bad_request(format!(
                "ttl_days must be between {} and {} (got {days})",
                crate::brain::tokens::MIN_TTL_DAYS,
                crate::brain::tokens::MAX_TTL_DAYS
            )));
        }
    }
    let base_url = validate_optional_single_line_field(
        req.base_url.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "base_url",
    )?;

    let created = run_blocking(move || {
        crate::brain::create_guest_token(
            &paths,
            &req.label,
            req.scopes,
            req.permission,
            req.ttl_days,
        )
        .map_err(|err| {
            let msg = sanitize_error_message(&format!("{err:#}"));
            let lower = msg.to_ascii_lowercase();
            if lower.contains("must not")
                || lower.contains("exceeds maximum")
                || lower.contains("at least one")
                || lower.contains("ttl_days")
                || lower.contains("invalid scope")
            {
                ApiError::bad_request(msg)
            } else {
                ApiError::internal(msg)
            }
        })
    })
    .await?;

    let vps_snippet = crate::brain::tokens::format_vps_client_snippet(
        base_url.as_deref().unwrap_or(""),
        &created.plaintext_token,
    );

    Ok(Json(json!({
        "record": created.record,
        "plaintext_token": created.plaintext_token,
        "vps_snippet": vps_snippet,
    })))
}

async fn post_revoke_guest_token(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_id = validate_id(&id, "token id")?;
    let id_for_resp = clean_id.clone();

    run_blocking(move || {
        let revoked =
            crate::brain::revoke_guest_token(&paths, &clean_id).map_err(internal_error)?;
        if !revoked {
            return Err(ApiError::not_found("active guest token not found"));
        }
        Ok(())
    })
    .await?;

    Ok(Json(json!({
        "revoked": true,
        "id": id_for_resp,
    })))
}

async fn post_rotate_guest_token(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_id = validate_id(&id, "token id")?;
    let req: RotateGuestTokenRequest = parse_optional_json(&body)?;
    let base_url = validate_optional_single_line_field(
        req.base_url.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "base_url",
    )?;
    let id_for_resp = clean_id.clone();

    let rotated = run_blocking(move || {
        crate::brain::tokens::rotate_guest_token(&paths, &clean_id).map_err(|err| {
            let msg = sanitize_error_message(&format!("{err:#}"));
            let lower = msg.to_ascii_lowercase();
            if lower.contains("no active guest token found") {
                ApiError::not_found(msg)
            } else if lower.contains("must not be empty") || lower.contains("no valid scopes") {
                ApiError::bad_request(msg)
            } else {
                ApiError::internal(msg)
            }
        })
    })
    .await?;

    let vps_snippet = crate::brain::tokens::format_vps_client_snippet(
        base_url.as_deref().unwrap_or(""),
        &rotated.plaintext_token,
    );

    Ok(Json(json!({
        "rotated_from": id_for_resp,
        "record": rotated.record,
        "plaintext_token": rotated.plaintext_token,
        "vps_snippet": vps_snippet,
    })))
}

// --- Phase 25 Handlers: Live Vault Watcher & Multi-Agent Blackboard ---------

async fn get_watch_config(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<WatchConfigResponse>, ApiError> {
    require_admin_auth(auth.as_ref())?;

    let resp = run_blocking(move || {
        let config = crate::brain::load_watch_config(&paths).map_err(internal_error)?;
        let state = crate::brain::load_watch_state(&paths).map_err(internal_error)?;
        Ok(WatchConfigResponse { config, state })
    })
    .await?;
    Ok(Json(resp))
}

async fn post_watch_sync(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<WatchSyncReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: WatchSyncRequest = parse_optional_json(&body)?;

    let clean_paths = match req.paths {
        Some(raw_paths) => {
            if raw_paths.len() > MAX_WATCH_PATHS {
                return Err(ApiError::bad_request(format!(
                    "paths exceeds maximum of {MAX_WATCH_PATHS} entries (got {})",
                    raw_paths.len()
                )));
            }
            let mut validated = Vec::with_capacity(raw_paths.len());
            for path in &raw_paths {
                validated.push(validate_fs_path(path, "paths")?);
            }
            Some(validated)
        }
        None => None,
    };

    let clean_namespace = validate_optional_namespace(req.namespace.as_deref())?;

    let interval_secs = req.interval_secs;
    let redact_pii = req.redact_pii;
    let auto_patch_graph = req.auto_patch_graph;
    let auto_patch_rag = req.auto_patch_rag;
    let save_config = req.save_config;

    let report = run_blocking(move || {
        let mut cfg = crate::brain::load_watch_config(&paths).map_err(classify_watch_error)?;
        if let Some(paths_override) = clean_paths {
            cfg.paths = paths_override;
        }
        if let Some(ns) = clean_namespace {
            cfg.namespace = ns;
        }
        if let Some(secs) = interval_secs.filter(|&s| s > 0) {
            cfg.interval_secs = secs;
        }
        if let Some(redact) = redact_pii {
            cfg.redact_pii = redact;
        }
        if let Some(patch_graph) = auto_patch_graph {
            cfg.auto_patch_graph = patch_graph;
        }
        if let Some(patch_rag) = auto_patch_rag {
            cfg.auto_patch_rag = patch_rag;
        }
        if save_config {
            crate::brain::save_watch_config(&paths, &cfg).map_err(classify_watch_error)?;
        }
        crate::brain::sync_watched_paths_once(&paths, &cfg).map_err(classify_watch_error)
    })
    .await?;
    Ok(Json(report))
}

async fn get_blackboard(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<ListBlackboardQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let scope = validate_optional_namespace_field(params.scope.as_deref(), "scope")?;
    let include_resolved = params.include_resolved.unwrap_or(false);
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_BLACKBOARD_LIMIT))?;

    let entries = run_blocking(move || {
        crate::brain::list_blackboard_scoped(
            &paths,
            scope.as_deref(),
            include_resolved,
            limit,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_blackboard_error)
    })
    .await?;

    let count = entries.len();
    Ok(Json(json!({
        "count": count,
        "entries": entries,
    })))
}

async fn post_blackboard_entry(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<BlackboardPostRequest>,
) -> Result<Json<BlackboardEntry>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_scope = validate_optional_namespace_field(req.scope.as_deref(), "scope")?;
    if let Some(Extension(ctx @ AuthContext::Guest { .. })) = auth.as_ref() {
        let target_scope = clean_scope.as_deref().unwrap_or("default");
        if !ctx.can_access_scope(target_scope) {
            return Err(ApiError::forbidden(
                "Forbidden scope: requested scope is outside allowed token scopes",
            ));
        }
    }
    validate_optional_single_line_field(req.agent.as_deref(), MAX_SHORT_TEXT_LEN, "agent")?;
    validate_text_field(&req.title, MAX_TITLE_LEN, "title")?;
    validate_text_field(&req.content, MAX_CONTENT_LEN, "content")?;
    if req.tags.len() > MAX_TAGS {
        return Err(ApiError::bad_request(format!(
            "tags exceeds maximum of {MAX_TAGS} entries"
        )));
    }
    for tag in &req.tags {
        validate_single_line_field(tag, MAX_SHORT_TEXT_LEN, "tags")?;
    }

    let entry = run_blocking(move || {
        crate::brain::post_blackboard(&paths, req).map_err(classify_blackboard_error)
    })
    .await?;
    Ok(Json(entry))
}

async fn post_resolve_blackboard(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<BlackboardEntry>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_id = validate_id(&id, "blackboard entry id")?;
    let req: ResolveBlackboardRequest = parse_optional_json(&body)?;
    let resolved_by = validate_optional_single_line_field(
        req.resolved_by.as_deref(),
        MAX_SHORT_TEXT_LEN,
        "resolved_by",
    )?;

    let entry = run_blocking(move || {
        crate::brain::resolve_blackboard_entry(
            &paths,
            &clean_id,
            resolved_by.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_blackboard_error)
    })
    .await?;
    Ok(Json(entry))
}

// --- Phase 26 Handlers: Sleep Consolidation & Procedural Skill Mining -------

async fn post_brain_consolidate(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<ConsolidationReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let mut cfg: ConsolidationConfig = parse_optional_json(&body)?;
    cfg.scope = validate_optional_namespace_field(cfg.scope.as_deref(), "scope")?;

    let report = run_blocking(move || {
        crate::brain::consolidate_memories_sleep(&paths, &cfg).map_err(classify_consolidate_error)
    })
    .await?;
    Ok(Json(report))
}

async fn get_brain_skills(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(q): Query<BrainSkillsQuery>,
) -> Result<Json<Value>, ApiError> {
    let save = q.save.unwrap_or(false);
    let include_drafts = q.include_drafts.unwrap_or(false);
    if save || include_drafts {
        require_admin_auth(auth.as_ref())?;
    }
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let scope = validate_optional_namespace_field(q.scope.as_deref(), "scope")?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
    let is_guest = is_guest_or_read_only(auth.as_ref());

    let payload = run_blocking(move || {
        let mined = crate::brain::mine_procedural_skills(
            &paths,
            scope.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_scoped_error)?;

        let mut skills = if save {
            crate::brain::upsert_merge_skills(&paths, &mined, allowed_scopes.as_deref())
                .map_err(classify_scoped_error)?
        } else {
            let persisted = crate::brain::load_mined_skills(&paths, allowed_scopes.as_deref())
                .map_err(classify_scoped_error)?;
            merge_skills_in_memory(persisted, mined)
        };

        skills.retain(|s| {
            s.level != crate::brain::SkillLevel::Lv0Quarantined
                && s.status != crate::brain::SkillStatus::Quarantined
        });
        if let Some(target_scope) = scope.as_deref() {
            skills.retain(|s| s.scope.trim().eq_ignore_ascii_case(target_scope));
        }

        let skill_nodes =
            crate::brain::build_skill_graph_nodes(&paths, &skills).map_err(internal_error)?;

        let (drafts_count, drafts, connected_local_ai) = if is_guest {
            (0usize, Vec::new(), Value::Null)
        } else {
            let loaded_drafts = crate::brain::load_video_skill_drafts(&paths, scope.as_deref())
                .map_err(internal_error)?;
            let count = loaded_drafts.len();
            let list = if include_drafts {
                loaded_drafts
            } else {
                Vec::new()
            };
            let local_ai = serde_json::to_value(crate::brain::resolve_connected_local_ai(&paths))
                .map_err(internal_error)?;
            (count, list, local_ai)
        };

        let tier1_tools = crate::brain::detect_tier1_media_tools();
        let paxa_defaults = json!({
            "audio_asr_model": crate::brain::PAXA_DEFAULT_ASR_MODEL,
            "frame_ocr_model": crate::brain::PAXA_DEFAULT_FRAME_OCR_MODEL,
        });

        Ok(json!({
            "count": skills.len(),
            "skills": skills,
            "skill_nodes": skill_nodes,
            "drafts_count": drafts_count,
            "drafts": drafts,
            "connected_local_ai": connected_local_ai,
            "paxa_defaults": paxa_defaults,
            "tier1_tools": tier1_tools,
        }))
    })
    .await?;

    Ok(Json(payload))
}

async fn post_brain_skills_video(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(mut req): Json<crate::brain::VideoIngestRequest>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    req.scope = validate_optional_namespace_field(req.scope.as_deref(), "scope")?;
    if let Some(uri) = req.source_uri.as_deref() {
        validate_single_line_field(uri, 2_048, "source_uri")?;
    }
    if let Some(title) = req.title_hint.as_deref() {
        validate_single_line_field(title, 512, "title_hint")?;
    }
    if let Some(ep) = req.llm_endpoint.as_deref() {
        validate_single_line_field(ep, 2_048, "llm_endpoint")?;
    }
    if let Some(mdl) = req.llm_model.as_deref() {
        validate_single_line_field(mdl, 256, "llm_model")?;
    }
    if let Some(sha) = req.video_sha256.as_deref() {
        validate_single_line_field(sha, 128, "video_sha256")?;
    }
    if let Some(transcript) = req.transcript.as_deref() {
        validate_no_nul(transcript, "transcript")?;
        if transcript.len() > 1_048_576 {
            return Err(ApiError::bad_request(
                "transcript exceeds maximum size of 1048576 bytes",
            ));
        }
    }
    if req.keyframes.len() > 12 {
        return Err(ApiError::bad_request(format!(
            "keyframes count {} exceeds maximum of 12",
            req.keyframes.len()
        )));
    }
    for (idx, kf) in req.keyframes.iter().enumerate() {
        let field = format!("keyframes[{idx}].data_url");
        validate_no_nul(&kf.data_url, &field)?;
        if kf.data_url.len() > 524_288 {
            return Err(ApiError::bad_request(format!(
                "{field} exceeds maximum size of 524288 bytes"
            )));
        }
        let valid_prefix = kf.data_url.starts_with("data:image/jpeg;base64,")
            || kf.data_url.starts_with("data:image/png;base64,")
            || kf.data_url.starts_with("data:image/webp;base64,");
        if !valid_prefix {
            return Err(ApiError::bad_request(format!(
                "{field} must start with data:image/{{jpeg,png,webp}};base64,"
            )));
        }
    }

    let draft = crate::brain::ingest_video_skill(&paths, &req)
        .await
        .map_err(classify_video_ingest_error)?;

    let llm_ep = req.llm_endpoint.clone();
    let (connected_local_ai, capabilities) = run_blocking(move || {
        Ok(crate::brain::resolve_ingestion_route_and_capabilities(
            &paths,
            None,
            None,
            None,
            llm_ep.as_deref(),
            false,
        ))
    })
    .await?;

    Ok(Json(json!({
        "draft": draft,
        "capabilities": capabilities,
        "connected_local_ai": connected_local_ai,
    })))
}

async fn get_brain_skill_drafts(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(q): Query<BrainSkillDraftsQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let scope = validate_optional_namespace_field(q.scope.as_deref(), "scope")?;

    let drafts = run_blocking(move || {
        crate::brain::load_video_skill_drafts(&paths, scope.as_deref()).map_err(internal_error)
    })
    .await?;

    Ok(Json(json!({
        "count": drafts.len(),
        "drafts": drafts,
    })))
}

async fn post_approve_brain_skill_draft(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_id = validate_id(&id, "draft id")?;
    let req: ApproveVideoSkillDraftRequest = parse_optional_json(&body)?;
    let provenance = match req.provenance.as_deref() {
        Some(raw) => {
            validate_single_line_field(raw, 64, "provenance")?;
            let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
            match normalized.as_str() {
                "first_party_sop" | "my_sop" => {
                    Some(crate::brain::SkillProvenance::FirstPartySop)
                }
                "external_video" => Some(crate::brain::SkillProvenance::ExternalVideo),
                "mined_session" => Some(crate::brain::SkillProvenance::MinedSession),
                _ => {
                    return Err(ApiError::bad_request(
                        "provenance must be first_party_sop, my_sop, external_video, or mined_session",
                    ));
                }
            }
        }
        None => None,
    };
    let confirm_safety_flags = req.confirm_safety_flags.unwrap_or(false);

    let (skill, skill_node) = run_blocking(move || {
        crate::brain::approve_video_skill_draft(
            &paths,
            &clean_id,
            provenance,
            confirm_safety_flags,
        )
        .map_err(|err| {
            let msg = sanitize_error_message(&format!("{err:#}"));
            let lower = msg.to_ascii_lowercase();
            if lower.contains("not found") {
                ApiError::not_found(msg)
            } else if lower.contains("safety_flags")
                || lower.contains("must not")
                || lower.contains("invalid")
            {
                ApiError::bad_request(msg)
            } else {
                ApiError::internal(msg)
            }
        })
    })
    .await?;

    Ok(Json(json!({
        "skill": skill,
        "skill_node": skill_node,
    })))
}

async fn post_reject_brain_skill_draft(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let clean_id = validate_id(&id, "draft id")?;
    let id_for_resp = clean_id.clone();

    run_blocking(move || {
        let rejected = crate::brain::reject_video_skill_draft(&paths, &clean_id)
            .map_err(internal_error)?;
        if !rejected {
            return Err(ApiError::not_found(format!(
                "video skill draft '{clean_id}' not found"
            )));
        }
        Ok(())
    })
    .await?;

    Ok(Json(json!({
        "rejected": true,
        "id": id_for_resp,
    })))
}

async fn post_brain_skill_outcome(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
    Json(req): Json<ReportSkillOutcomeRequest>,
) -> Result<Json<Value>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_id = validate_id(&id, "skill id")?;
    let normalized_outcome = req.outcome.trim().to_ascii_lowercase();
    if !matches!(normalized_outcome.as_str(), "worked" | "outdated") {
        return Err(ApiError::bad_request(
            "outcome must be 'worked' or 'outdated'",
        ));
    }
    let session_id = match validate_optional_single_line_field(
        req.session_id.as_deref(),
        MAX_ID_LEN,
        "session_id",
    )? {
        Some(s) => s,
        None => format!("ui:{}", uuid::Uuid::new_v4()),
    };

    let (skill, skill_node) = run_blocking(move || {
        let persisted = crate::brain::load_mined_skills(&paths, None).map_err(internal_error)?;
        let (existing, was_persisted) =
            if let Some(found) = persisted.into_iter().find(|s| s.id == clean_id) {
                (found, true)
            } else {
                let mined = crate::brain::mine_procedural_skills(&paths, None, None)
                    .map_err(internal_error)?;
                let found = mined
                    .into_iter()
                    .find(|s| s.id == clean_id)
                    .ok_or_else(|| ApiError::not_found(format!("skill '{clean_id}' not found")))?;
                (found, false)
            };
        require_guest_scope_access(auth.as_ref(), Some(&existing.scope))?;
        if existing.level == crate::brain::SkillLevel::Lv0Quarantined
            || existing.status == crate::brain::SkillStatus::Quarantined
        {
            return Err(ApiError::bad_request(format!(
                "cannot report outcome for quarantined skill '{clean_id}'"
            )));
        }
        if !was_persisted {
            crate::brain::upsert_merge_skills(
                &paths,
                std::slice::from_ref(&existing),
                allowed_scopes.as_deref(),
            )
            .map_err(classify_scoped_error)?;
        }
        crate::brain::report_skill_outcome(
            &paths,
            &clean_id,
            &normalized_outcome,
            Some(&session_id),
            allowed_scopes.as_deref(),
        )
        .map_err(|err| {
            let msg = sanitize_error_message(&format!("{err:#}"));
            let lower = msg.to_ascii_lowercase();
            if is_forbidden_scope_error(&lower) {
                ApiError::forbidden(msg)
            } else if lower.contains("not found") {
                ApiError::not_found(msg)
            } else if lower.contains("quarantined")
                || lower.contains("invalid")
                || lower.contains("unsupported")
            {
                ApiError::bad_request(msg)
            } else {
                ApiError::internal(msg)
            }
        })
    })
    .await?;

    Ok(Json(json!({
        "skill": skill,
        "skill_node": skill_node,
    })))
}

async fn get_brain_skill_export_md(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(id): Path<String>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_id = validate_id(&id, "skill id")?;

    let (skill_id, markdown) = run_blocking(move || {
        let persisted = crate::brain::load_mined_skills(&paths, None).map_err(internal_error)?;
        let found = if let Some(skill) = persisted.into_iter().find(|s| s.id == clean_id) {
            skill
        } else {
            let mined = crate::brain::mine_procedural_skills(&paths, None, None)
                .map_err(internal_error)?;
            mined
                .into_iter()
                .find(|s| s.id == clean_id)
                .ok_or_else(|| ApiError::not_found(format!("skill '{clean_id}' not found")))?
        };
        require_guest_scope_access(auth.as_ref(), Some(&found.scope))?;
        if found.level == crate::brain::SkillLevel::Lv0Quarantined
            || found.status == crate::brain::SkillStatus::Quarantined
        {
            return Err(ApiError::bad_request(format!(
                "cannot export quarantined Lv.0 skill '{clean_id}'"
            )));
        }
        let markdown = crate::brain::render_skill_markdown(&found);
        Ok((found.id, markdown))
    })
    .await?;

    Ok(Json(json!({
        "id": skill_id,
        "filename": "SKILL.md",
        "markdown": markdown,
    })))
}

fn merge_skills_in_memory(
    persisted: Vec<crate::brain::SkillPlaybook>,
    mined: Vec<crate::brain::SkillPlaybook>,
) -> Vec<crate::brain::SkillPlaybook> {
    let mut quarantined_ids = std::collections::HashSet::new();
    let mut quarantined_titles = std::collections::HashSet::new();
    for skill in &persisted {
        if skill.level == crate::brain::SkillLevel::Lv0Quarantined
            || skill.status == crate::brain::SkillStatus::Quarantined
        {
            quarantined_ids.insert(skill.id.clone());
            quarantined_titles.insert((
                skill.scope.trim().to_ascii_lowercase(),
                skill.title.trim().to_ascii_lowercase(),
            ));
        }
    }

    let mut merged = persisted;
    for inc in mined {
        let key = (
            inc.scope.trim().to_ascii_lowercase(),
            inc.title.trim().to_ascii_lowercase(),
        );
        if quarantined_ids.contains(&inc.id) || quarantined_titles.contains(&key) {
            continue;
        }
        let exists = merged.iter().any(|ex| {
            ex.id == inc.id
                || (ex.provenance == crate::brain::SkillProvenance::MinedSession
                    && inc.provenance == crate::brain::SkillProvenance::MinedSession
                    && !inc.title.trim().is_empty()
                    && ex.scope.trim().eq_ignore_ascii_case(inc.scope.trim())
                    && ex.title.trim().eq_ignore_ascii_case(inc.title.trim()))
        });
        if !exists {
            merged.push(inc);
        }
    }

    merged.sort_by(|a, b| {
        b.level
            .cmp(&a.level)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.scope.cmp(&b.scope))
            .then_with(|| a.id.cmp(&b.id))
    });
    merged
}

fn classify_video_ingest_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if lower.contains("exceeds maximum")
        || lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("provide a transcript")
        || lower.contains("network fetch disabled")
        || lower.contains("requires transcript")
        || lower.contains("keyframe")
        || lower.contains("blocked")
        || lower.contains("ssrf")
        || lower.contains("loopback")
        || lower.contains("private")
        || lower.contains("empty")
        || lower.contains("unsupported")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

// --- Hybrid RAG Handlers ----------------------------------------------------

async fn post_rag_index(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<RagIndexStats>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let cfg_opt: Option<EmbeddingConfig> = parse_optional_json_opt(&body)?;
    if let Some(cfg) = cfg_opt {
        validate_embedding_config(&cfg)?;
        let stats = crate::rag::index_brain_with_config(&paths, &cfg)
            .await
            .map_err(internal_error)?;
        Ok(Json(stats))
    } else {
        let stats =
            run_blocking(move || crate::rag::index_brain(&paths).map_err(internal_error)).await?;
        Ok(Json(stats))
    }
}

async fn post_rag_query(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<RagQueryRequest>,
) -> Result<Json<RagQueryResponse>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_rag_query(&req)?;
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());

    let resp = run_blocking(move || {
        if no_disk_write {
            return query_rag_in_memory_scoped(&paths, &req, allowed_scopes.as_deref());
        }
        crate::rag::query_rag_scoped(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(resp))
}

async fn get_rag_similar(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Path(chunk_id): Path<String>,
    Query(params): Query<RagSimilarQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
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
        let chunks = crate::brain::load_chunks(&paths).map_err(internal_error)?;
        let Some(source_chunk) = chunks.iter().find(|c| c.id == clean_id) else {
            return Err(ApiError::not_found("chunk not found"));
        };
        if let Some(scopes) = allowed_scopes.as_deref() {
            if !crate::rag::retriever::chunk_allowed_in_scopes(source_chunk, scopes) {
                return Err(ApiError::forbidden(
                    "Forbidden scope: requested chunk is outside allowed token scopes",
                ));
            }
        }
        if crate::rag::retriever::is_quarantined_skill_chunk(source_chunk) {
            return Ok(Vec::new());
        }

        let allowed_chunks: Vec<BrainChunk> = chunks
            .iter()
            .filter(|c| !crate::rag::retriever::is_quarantined_skill_chunk(c))
            .filter(|c| {
                allowed_scopes
                    .as_deref()
                    .is_none_or(|scopes| crate::rag::retriever::chunk_allowed_in_scopes(c, scopes))
            })
            .cloned()
            .collect();
        let chunk_map: HashMap<&str, &BrainChunk> =
            allowed_chunks.iter().map(|c| (c.id.as_str(), c)).collect();

        let vector_index = match crate::rag::vector::VectorIndex::load(&paths)
            .map_err(internal_error)?
        {
            Some(idx) if !idx.is_empty() => {
                if idx.vector_for(&clean_id).is_none() {
                    return Ok(Vec::new());
                }
                idx
            }
            Some(idx) if idx.is_openai_compat() => return Ok(Vec::new()),
            _ => {
                let idx = crate::rag::vector::VectorIndex::build_local(
                    &allowed_chunks,
                    DEFAULT_LOCAL_EMBEDDING_DIM,
                );
                if !no_disk_write {
                    let _ = idx.save(&paths);
                }
                idx
            }
        };

        let search_k = vector_index.len().max(top_k);
        let similar_ids = vector_index.similar_chunks(&clean_id, search_k, min_similarity);
        let results: Vec<SimilarChunkHit> = similar_ids
            .into_iter()
            .filter_map(|(id, similarity)| {
                chunk_map.get(id.as_str()).map(|chunk| SimilarChunkHit {
                    chunk: (*chunk).clone(),
                    similarity,
                })
            })
            .take(top_k)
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
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;

    let payload = run_blocking(move || {
        if let Some(scopes) = allowed_scopes.as_deref() {
            let chunks: Vec<BrainChunk> = crate::brain::load_chunks(&paths)
                .map_err(internal_error)?
                .into_iter()
                .filter(|c| crate::rag::retriever::chunk_allowed_in_scopes(c, scopes))
                .collect();
            let bm25 = crate::rag::bm25::Bm25Index::build(&chunks);
            let loaded_vector =
                crate::rag::vector::VectorIndex::load(&paths).map_err(internal_error)?;
            let bm25_loaded =
                crate::rag::bm25::bm25_index_path(&paths).is_file() && !chunks.is_empty();
            let vector_loaded = loaded_vector.is_some() && !chunks.is_empty();
            let allowed_ids: std::collections::HashSet<&str> =
                chunks.iter().map(|c| c.id.as_str()).collect();
            let vector_health = loaded_vector.as_ref().map_or_else(
                || crate::rag::vector::VectorIndex::default().health(),
                |idx| idx.health_for_chunk_ids(&allowed_ids),
            );
            let stats = if chunks.is_empty() {
                None
            } else {
                crate::rag::load_stats(&paths).map(|mut s| {
                    s.chunks_indexed = chunks.len();
                    s.vocab_size = bm25.vocab_size();
                    s.avg_doc_len = bm25.avg_doc_len();
                    s
                })
            };
            let top_terms: Vec<Value> = bm25
                .top_terms(DEFAULT_RAG_HEALTH_TOP_TERMS)
                .into_iter()
                .map(|(term, doc_freq)| json!({ "term": term, "doc_freq": doc_freq }))
                .collect();
            return Ok(json!({
                "stats": stats,
                "bm25_loaded": bm25_loaded,
                "bm25_doc_count": bm25.doc_count(),
                "bm25_vocab_size": bm25.vocab_size(),
                "top_terms": top_terms,
                "vector_loaded": vector_loaded,
                "vector_health": vector_health,
            }));
        }

        let bm25 = crate::rag::bm25::Bm25Index::load(&paths).map_err(internal_error)?;
        let vector = crate::rag::vector::VectorIndex::load(&paths).map_err(internal_error)?;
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
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<RagSuggestQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_single_line_field(&params.prefix, MAX_SHORT_TEXT_LEN, "prefix")?;
    let prefix = params.prefix.trim().to_string();
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_RAG_SUGGEST_LIMIT))?;
    let prefix_for_resp = prefix.clone();

    let suggestions = run_blocking(move || {
        if let Some(scopes) = allowed_scopes.as_deref() {
            let chunks: Vec<BrainChunk> = crate::brain::load_chunks(&paths)
                .map_err(internal_error)?
                .into_iter()
                .filter(|c| crate::rag::retriever::chunk_allowed_in_scopes(c, scopes))
                .collect();
            if chunks.is_empty() {
                return Ok(Vec::new());
            }
            let bm25 = crate::rag::bm25::Bm25Index::build(&chunks);
            let items: Vec<Value> = bm25
                .suggest_terms(&prefix, limit)
                .into_iter()
                .map(|(term, doc_freq)| json!({ "term": term, "doc_freq": doc_freq }))
                .collect();
            return Ok(items);
        }

        let bm25 = crate::rag::bm25::Bm25Index::load(&paths).map_err(internal_error)?;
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

// --- Phase 27 Handlers: Agentic RAG, MaxSim Reranker & RAPTOR Trees ---------

async fn post_rag_agentic(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(mut req): Json<AgenticRagRequest>,
) -> Result<Json<AgenticRagResponse>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    req.query = validate_required_query(&req.query, "query")?;
    req.namespace = validate_optional_namespace(req.namespace.as_deref())?;
    if req.top_k > MAX_TOP_K {
        return Err(ApiError::bad_request(format!(
            "top_k must be at most {MAX_TOP_K} (got {})",
            req.top_k
        )));
    }
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::rag::query_rag_agentic_scoped(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(resp))
}

async fn post_rag_rerank(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(body): Json<RagRerankRequest>,
) -> Result<Json<RerankResult>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_query = validate_required_query(&body.query, "query")?;
    let top_k = validate_top_k(body.top_k.unwrap_or(DEFAULT_TOP_K))?;
    let namespace = validate_optional_namespace(body.namespace.as_deref())?;
    if body
        .blend_alpha
        .is_some_and(|a| !a.is_finite() || !(0.0..=1.0).contains(&a))
    {
        return Err(ApiError::bad_request(
            "blend_alpha must be a finite number within 0.0..=1.0",
        ));
    }
    if body
        .proximity_weight
        .is_some_and(|w| !w.is_finite() || w < 0.0)
    {
        return Err(ApiError::bad_request(
            "proximity_weight must be a finite non-negative number",
        ));
    }
    if body
        .title_weight
        .is_some_and(|w| !w.is_finite() || w < 0.0)
    {
        return Err(ApiError::bad_request(
            "title_weight must be a finite non-negative number",
        ));
    }
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;

    let rag_req = RagQueryRequest {
        query: clean_query,
        top_k,
        namespace,
        ..RagQueryRequest::default()
    };
    let default_cfg = RerankConfig::default();
    let rerank_cfg = RerankConfig {
        blend_alpha: body.blend_alpha.unwrap_or(default_cfg.blend_alpha),
        proximity_weight: body.proximity_weight.unwrap_or(default_cfg.proximity_weight),
        title_weight: body.title_weight.unwrap_or(default_cfg.title_weight),
        top_k,
    };

    let result = run_blocking(move || {
        crate::rag::query_rag_reranked_scoped(
            &paths,
            &rag_req,
            &rerank_cfg,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(result))
}

async fn post_raptor_build(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<RaptorTree>, ApiError> {
    require_admin_auth(auth.as_ref())?;

    let tree =
        run_blocking(move || crate::rag::build_raptor_index(&paths).map_err(internal_error))
            .await?;
    Ok(Json(tree))
}

async fn post_raptor_query(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(body): Json<RaptorQueryRequest>,
) -> Result<Json<RaptorQueryResponse>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let query = validate_required_query(&body.query, "query")?;
    let top_k = validate_top_k(body.top_k.unwrap_or(DEFAULT_RAPTOR_TOP_K))?;
    let namespace = validate_optional_namespace(body.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::rag::query_raptor_scoped(
            &paths,
            &query,
            top_k,
            namespace.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(resp))
}

// --- Knowledge Graph & GraphRAG Handlers ------------------------------------

async fn post_graph_build(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<GraphBuildReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let report = run_blocking(move || {
        crate::graphrag::build_graph_from_brain(&paths).map_err(internal_error)
    })
    .await?;
    Ok(Json(report))
}

async fn post_graph_hippo_build(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let graph = run_blocking(move || {
        crate::graphrag::hippo::build_and_save_hippo_dual_graph(&paths).map_err(internal_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "stats": graph.stats,
    })))
}

async fn get_graph_hippo_stats(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let stats = run_blocking(move || {
        if allowed_scopes.is_some() || crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists()
        {
            crate::graphrag::hippo::hippo_dual_graph_stats_scoped(&paths, allowed_scopes.as_deref())
                .map_err(internal_error)
        } else {
            crate::graphrag::hippo::load_or_build_hippo_dual_graph_with_persist(&paths, false)
                .map(|graph| graph.stats)
                .map_err(internal_error)
        }
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "stats": stats,
    })))
}

async fn post_graph_hippo_query(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(payload): Json<HippoQueryApiRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let defaults = crate::graphrag::hippo::HippoQueryRequest::default();
    let raw_req = crate::graphrag::hippo::HippoQueryRequest {
        query: payload.query,
        mode: payload
            .mode
            .as_deref()
            .map(crate::graphrag::hippo::HippoRetrievalMode::parse_mode)
            .unwrap_or(defaults.mode),
        top_k: payload.top_k.unwrap_or(defaults.top_k),
        namespace: payload.namespace,
        passage_node_weight: payload
            .passage_node_weight
            .unwrap_or(defaults.passage_node_weight),
        damping_alpha: payload.damping_alpha.unwrap_or(defaults.damping_alpha),
        ppr_iterations: payload.ppr_iterations.unwrap_or(defaults.ppr_iterations),
        ..defaults
    };
    let req = raw_req
        .sanitized()
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::graphrag::hippo::query_hippo_scoped(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "response": resp,
    })))
}

async fn post_graph_hippo_conductance(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(payload): Json<HippoConductanceApiRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;

    let intent_override = match payload.intent.as_deref().map(str::trim) {
        None | Some("") => None,
        Some(raw) if raw.eq_ignore_ascii_case("auto") => None,
        Some(raw) => Some(
            crate::graphrag::hippo::HippoQueryIntent::parse_intent(raw).ok_or_else(|| {
                ApiError::bad_request(
                    "invalid intent: expected temporal, causal, multi_hop, thematic, code_impact, procedural, or balanced",
                )
            })?,
        ),
    };

    let base_defaults = crate::graphrag::hippo::HippoQueryRequest::default();
    let base = crate::graphrag::hippo::HippoQueryRequest {
        query: payload.query,
        mode: payload
            .mode
            .as_deref()
            .map(crate::graphrag::hippo::HippoRetrievalMode::parse_mode)
            .unwrap_or(base_defaults.mode),
        top_k: payload.top_k.unwrap_or(base_defaults.top_k),
        namespace: payload.namespace,
        passage_node_weight: payload
            .passage_node_weight
            .unwrap_or(base_defaults.passage_node_weight),
        damping_alpha: payload.damping_alpha.unwrap_or(base_defaults.damping_alpha),
        ppr_iterations: payload
            .ppr_iterations
            .unwrap_or(base_defaults.ppr_iterations),
        ..base_defaults
    };

    let ps_defaults = crate::graphrag::hippo::PatternSeparationConfig::default();
    let pattern_separation = crate::graphrag::hippo::PatternSeparationConfig {
        enabled: payload
            .enable_pattern_separation
            .unwrap_or(ps_defaults.enabled),
        hub_inhibition_strength: payload
            .hub_inhibition_strength
            .unwrap_or(ps_defaults.hub_inhibition_strength),
        max_passages_per_doc: payload
            .max_passages_per_doc
            .unwrap_or(ps_defaults.max_passages_per_doc),
        ..ps_defaults
    };

    let creq_defaults = crate::graphrag::hippo::ConductanceQueryRequest::default();
    let raw_creq = crate::graphrag::hippo::ConductanceQueryRequest {
        base,
        intent_override,
        as_of: payload.as_of,
        enable_typed_conductance: payload
            .enable_typed_conductance
            .unwrap_or(creq_defaults.enable_typed_conductance),
        pattern_separation,
    };

    let creq = raw_creq
        .sanitized()
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
    require_guest_scope_access(auth.as_ref(), creq.base.namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::graphrag::hippo::query_hippo_conductance_scoped(
            &paths,
            &creq,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "conductance": resp,
    })))
}

async fn post_graph_hippo_predict_links(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(raw_req): Json<crate::graphrag::hippo::LinkPredictionQueryRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req = raw_req
        .sanitized()
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::graphrag::hippo::predict_links_scoped(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "prediction": resp,
    })))
}

async fn get_graph_hippo_supernodes(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let supernodes = run_blocking(move || {
        let graph =
            crate::graphrag::hippo::load_or_build_hippo_dual_graph_with_persist(&paths, false)
                .map_err(internal_error)?;
        let scoped = crate::graphrag::hippo::filter_hippo_dual_graph_by_scopes(
            &graph,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_hippo_query_error)?;
        Ok(crate::graphrag::hippo::build_community_supernodes(
            &scoped,
            &crate::graphrag::hippo::SupernodeConfig::default(),
        ))
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "supernode_count": supernodes.len(),
        "supernodes": supernodes,
    })))
}

async fn get_graph_hippo_plasticity(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let stats = run_blocking(move || {
        crate::graphrag::hippo::get_plasticity_stats_scoped(&paths, allowed_scopes.as_deref())
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "plasticity": stats,
    })))
}

async fn post_graph_hippo_plasticity_train(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let raw_req: crate::graphrag::hippo::PlasticityTrainRequest = parse_optional_json(&body)?;
    let req = raw_req
        .sanitized()
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
    let summary = run_blocking(move || {
        crate::graphrag::hippo::train_plasticity_from_store(&paths, &req)
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "summary": summary,
    })))
}

async fn post_graph_hippo_plasticity_reset(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let payload: PlasticityResetPayload = parse_optional_json(&body)?;
    let ns = validate_optional_namespace(payload.namespace.as_deref())?;
    if ns.as_deref().is_some_and(|raw_ns| {
        raw_ns.contains('/') || raw_ns.contains('\\') || raw_ns.contains("..")
    }) {
        return Err(ApiError::bad_request(
            "namespace must not contain path separators or traversal sequences",
        ));
    }
    let summary = run_blocking(move || {
        crate::graphrag::hippo::reset_synaptic_store(&paths, ns.as_deref())
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "summary": summary,
    })))
}

async fn post_graph_hippo_wave2(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(raw_req): Json<crate::rag::Wave2PprRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req = raw_req
        .sanitized()
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
    if req
        .conductance
        .base
        .query
        .chars()
        .any(|c| c == '\0' || (c.is_control() && !matches!(c, '\n' | '\r' | '\t')))
    {
        return Err(ApiError::bad_request(
            "wave2 query must not contain NUL or control characters",
        ));
    }
    require_guest_scope_access(auth.as_ref(), req.conductance.base.namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::rag::query_wave2_hippo_scoped(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "wave2": resp,
    })))
}

async fn post_rag_prospective(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(raw_req): Json<crate::rag::ProspectiveContextRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req = raw_req
        .sanitized()
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;

    let resp = run_blocking(move || {
        crate::rag::predict_next_context_scoped(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_hippo_query_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "prospective": resp,
    })))
}

async fn post_graph_patch(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<GraphPatchReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: GraphPatchRequest = parse_optional_json(&body)?;
    if req.changed_doc_ids.len() > MAX_GRAPH_PATCH_DOC_IDS {
        return Err(ApiError::bad_request(format!(
            "changed_doc_ids exceeds maximum of {MAX_GRAPH_PATCH_DOC_IDS} entries (got {})",
            req.changed_doc_ids.len()
        )));
    }
    if req.removed_doc_ids.len() > MAX_GRAPH_PATCH_DOC_IDS {
        return Err(ApiError::bad_request(format!(
            "removed_doc_ids exceeds maximum of {MAX_GRAPH_PATCH_DOC_IDS} entries (got {})",
            req.removed_doc_ids.len()
        )));
    }
    for doc_id in &req.changed_doc_ids {
        validate_single_line_field(doc_id, MAX_EXPORT_DIR_LEN, "changed_doc_ids")?;
    }
    for doc_id in &req.removed_doc_ids {
        validate_single_line_field(doc_id, MAX_EXPORT_DIR_LEN, "removed_doc_ids")?;
    }

    let report = run_blocking(move || {
        crate::graphrag::patch_graph_incremental(
            &paths,
            &req.changed_doc_ids,
            &req.removed_doc_ids,
        )
        .map_err(internal_error)
    })
    .await?;
    Ok(Json(report))
}

async fn get_graph_snapshot(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphSnapshotQuery>,
) -> Result<Json<GraphSnapshotResponse>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_SNAPSHOT_MAX_NODES))?;
    let entity_type = match params.entity_type.as_deref() {
        Some(raw) => parse_entity_type(raw)?,
        None => None,
    };
    let community_id = params.community_id;

    let resp = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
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
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<GraphQueryRequest>,
) -> Result<Json<GraphQueryResponse>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_graph_query(&req)?;
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());

    let resp = run_blocking(move || {
        if no_disk_write {
            let snapshot = load_graph_snapshot_for_read(&paths, None, true)?;
            let chunks = crate::brain::load_chunks(&paths).map_err(internal_error)?;
            return query_graph_in_memory_scoped(
                &paths,
                &snapshot,
                &chunks,
                &req,
                allowed_scopes.as_deref(),
            );
        }
        crate::graphrag::query_graph_scoped_from_store(&paths, &req, allowed_scopes.as_deref())
            .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(resp))
}

async fn get_graph_search(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphSearchQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    validate_text_field(&params.q, MAX_QUERY_LEN, "q")?;
    let query = params.q.trim().to_string();
    let entity_type = match params.entity_type.as_deref() {
        Some(raw) => parse_entity_type(raw)?,
        None => None,
    };
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_GRAPH_SEARCH_LIMIT))?;
    let query_for_resp = query.clone();
    let entity_type_for_resp = entity_type.as_ref().map(EntityType::as_str);

    let entities = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
        Ok(crate::graphrag::graph::search_entities(
            &snapshot,
            &query,
            entity_type,
            limit,
        ))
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
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphNeighborsQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    validate_single_line_field(&params.entity, MAX_SHORT_TEXT_LEN, "entity")?;
    let entity = params.entity.trim().to_string();
    if entity.is_empty() {
        return Err(ApiError::bad_request("entity must not be empty"));
    }
    let max_hops = validate_max_hops(params.max_hops.unwrap_or(DEFAULT_HOPS))?;
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_NEIGHBORS_MAX_NODES))?;

    let (entities, edges) = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
        let seed_limit = max_nodes.clamp(1, 5);
        let seed_ids = crate::graphrag::graph::resolve_entity_ids(&snapshot, &entity, seed_limit);
        if seed_ids.is_empty() {
            return Ok((Vec::new(), Vec::new()));
        }
        Ok(crate::graphrag::graph::extract_khop_subgraph(
            &snapshot, &seed_ids, max_hops, max_nodes,
        ))
    })
    .await?;

    Ok(Json(json!({
        "entities": entities,
        "edges": edges,
    })))
}

async fn get_graph_path(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphPathQuery>,
) -> Result<Json<GraphPathResult>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    validate_single_line_field(&params.from, MAX_SHORT_TEXT_LEN, "from")?;
    validate_single_line_field(&params.to, MAX_SHORT_TEXT_LEN, "to")?;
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
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
        Ok(crate::graphrag::graph::find_shortest_path(
            &snapshot, &from, &to, max_hops,
        ))
    })
    .await?;

    Ok(Json(result))
}

async fn get_graph_communities(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<CommunitiesQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_COMMUNITIES_LIMIT))?;

    let communities = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
        let mut communities = snapshot.communities;
        communities.sort_by(|a, b| {
            b.rank_score
                .total_cmp(&a.rank_score)
                .then_with(|| b.entity_ids.len().cmp(&a.entity_ids.len()))
                .then_with(|| a.id.cmp(&b.id))
        });
        communities.truncate(limit);
        Ok(communities)
    })
    .await?;

    Ok(Json(json!({ "communities": communities })))
}

async fn get_graph_bridges(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphBridgesQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let limit = validate_limit(params.limit.unwrap_or(DEFAULT_BRIDGES_LIMIT))?;

    let (built_at, bridges) = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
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
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphTemporalQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let (after, before) =
        validate_temporal_bounds(params.after.as_deref(), params.before.as_deref())?;
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_SNAPSHOT_MAX_NODES))?;

    let payload = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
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

async fn get_graph_bitemporal(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<BiTemporalAnalysis>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());

    let analysis = run_blocking(move || {
        if no_disk_write {
            let snapshot = load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), true)?;
            return Ok(crate::graphrag::temporal::analyze_bitemporal_graph(
                &snapshot,
            ));
        }
        crate::graphrag::graph_bitemporal_report(&paths, allowed_scopes.as_deref())
            .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(analysis))
}

async fn post_graph_time_travel(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(body): Json<GraphTimeTravelRequest>,
) -> Result<Json<GraphQueryResponse>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let clean_query = validate_required_query(&body.query, "query")?;
    let clean_mode =
        validate_optional_single_line_field(body.mode.as_deref(), MAX_SHORT_TEXT_LEN, "mode")?;
    let as_of = validate_optional_bitemporal_timestamp(body.as_of.as_deref(), "as_of")?;
    let namespace = validate_optional_namespace(body.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;

    let defaults = GraphQueryRequest::default();
    let mode = clean_mode.unwrap_or(defaults.mode);
    let graph_req = GraphQueryRequest {
        query: clean_query,
        mode,
        top_k: body.top_k.unwrap_or(defaults.top_k),
        max_hops: body.max_hops.unwrap_or(defaults.max_hops),
        namespace,
        max_context_tokens: body
            .max_context_tokens
            .unwrap_or(defaults.max_context_tokens),
    };
    validate_graph_query(&graph_req)?;

    let resp = run_blocking(move || {
        if no_disk_write {
            let snapshot = load_graph_snapshot_for_read(&paths, None, true)?;
            let chunks = crate::brain::load_chunks(&paths).map_err(internal_error)?;
            let mode_norm = graph_req.mode.trim().to_ascii_lowercase().replace('-', "_");
            let is_local_or_global = matches!(
                mode_norm.as_str(),
                "local" | "graph_local" | "global" | "graph_global"
            );
            if is_local_or_global || persisted_rag_indexes_ready(&paths) {
                return crate::graphrag::search::query_graph_as_of(
                    &paths,
                    &snapshot,
                    &chunks,
                    &graph_req,
                    as_of.as_deref(),
                    allowed_scopes.as_deref(),
                )
                .map_err(classify_bitemporal_error);
            }
            if let Some(ts) = as_of.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let effective_snapshot =
                    crate::graphrag::temporal::filter_snapshot_as_of(&snapshot, ts)
                        .map_err(classify_bitemporal_error)?;
                let cutoff = parse_rfc3339(ts).or_else(|| {
                    NaiveDate::parse_from_str(ts, "%Y-%m-%d")
                        .ok()
                        .and_then(|d| d.and_hms_opt(23, 59, 59))
                        .map(|ndt| ndt.and_utc())
                });
                let effective_chunks: Vec<BrainChunk> = match cutoff {
                    Some(cut) => chunks
                        .into_iter()
                        .filter(|c| {
                            parse_rfc3339(&c.created_at)
                                .or_else(|| {
                                    NaiveDate::parse_from_str(c.created_at.trim(), "%Y-%m-%d")
                                        .ok()
                                        .and_then(|d| d.and_hms_opt(0, 0, 0))
                                        .map(|ndt| ndt.and_utc())
                                })
                                .is_none_or(|dt| dt <= cut)
                        })
                        .collect(),
                    None => chunks,
                };
                return query_graph_in_memory_scoped(
                    &paths,
                    &effective_snapshot,
                    &effective_chunks,
                    &graph_req,
                    allowed_scopes.as_deref(),
                );
            }
            return query_graph_in_memory_scoped(
                &paths,
                &snapshot,
                &chunks,
                &graph_req,
                allowed_scopes.as_deref(),
            );
        }
        crate::graphrag::query_graph_bitemporal(
            &paths,
            &graph_req,
            as_of.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_bitemporal_error)
    })
    .await?;
    Ok(Json(resp))
}

async fn get_graph_belief_diff(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(q): Query<GraphBeliefDiffQuery>,
) -> Result<Json<TemporalDiffReport>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let from = validate_required_bitemporal_timestamp(&q.from, "from")?;
    let to = validate_required_bitemporal_timestamp(&q.to, "to")?;

    let diff = run_blocking(move || {
        if no_disk_write {
            let snapshot = load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), true)?;
            return crate::graphrag::temporal::diff_beliefs_between(&snapshot, &from, &to)
                .map_err(classify_bitemporal_error);
        }
        crate::graphrag::graph_belief_diff_scoped(&paths, &from, &to, allowed_scopes.as_deref())
            .map_err(classify_bitemporal_error)
    })
    .await?;
    Ok(Json(diff))
}

async fn get_graph_export_mermaid(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<MermaidExportQuery>,
) -> Result<([(HeaderName, HeaderValue); 1], String), ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());
    let max_nodes = validate_max_nodes(params.max_nodes.unwrap_or(DEFAULT_MERMAID_MAX_NODES))?;

    let diagram = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
        Ok(crate::graphrag::graph::export_mermaid(
            &snapshot, max_nodes,
        ))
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
    auth: Option<Extension<AuthContext>>,
) -> Result<([(HeaderName, HeaderValue); 1], String), ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let no_disk_write = is_guest_or_read_only(auth.as_ref());

    let xml = run_blocking(move || {
        let snapshot =
            load_graph_snapshot_for_read(&paths, allowed_scopes.as_deref(), no_disk_write)?;
        Ok(crate::graphrag::graph::export_graphml(&snapshot))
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

// --- Phase 28 Handlers: Code Impact Graph & Decision Lineage ----------------

async fn post_code_impact_build(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<CodeImpactIndex>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: CodeImpactBuildRequest = parse_optional_json(&body)?;
    let repo_path = validate_optional_repo_dir(req.repo_dir.as_deref())?;

    let index = run_blocking(move || {
        crate::graphrag::build_and_save_code_impact(&paths, repo_path.as_deref())
            .map_err(classify_path_error)
    })
    .await?;
    Ok(Json(index))
}

async fn post_code_blast_radius(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(body): Json<CodeBlastRadiusRequest>,
) -> Result<Json<BlastRadiusReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let target = validate_code_impact_target(&body.target, "target")?;
    let max_hops = body
        .max_hops
        .unwrap_or(DEFAULT_BLAST_RADIUS_HOPS)
        .clamp(1, MAX_BLAST_RADIUS_HOPS);

    let report = run_blocking(move || {
        crate::graphrag::query_code_blast_radius(&paths, &target, max_hops)
            .map_err(classify_path_error)
    })
    .await?;
    Ok(Json(report))
}

fn validate_code_impact_target(raw: &str, field: &str) -> Result<String, ApiError> {
    validate_no_nul(raw, field)?;
    if raw.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    if trimmed.chars().count() > MAX_CODE_TARGET_LEN {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_CODE_TARGET_LEN} characters"
        )));
    }
    Ok(trimmed.to_string())
}

fn load_code_impact_or_empty(paths: &StorePaths) -> Result<CodeImpactIndex, ApiError> {
    crate::graphrag::code_impact::load_code_impact(paths)
        .map(Option::unwrap_or_default)
        .map_err(classify_path_error)
}

// --- Phase 33 Handlers: Code Impact Hotspots, Test Selection & Trace --------

async fn post_code_impact_hotspots(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: CodeImpactHotspotsRequest = parse_optional_json(&body)?;
    let top_k = req
        .top_k
        .unwrap_or(DEFAULT_CODE_HOTSPOTS_TOP_K)
        .clamp(1, MAX_CODE_HOTSPOTS_TOP_K);

    let report = run_blocking(move || {
        let index = load_code_impact_or_empty(&paths)?;
        Ok(crate::graphrag::code_impact::compute_repo_hotspots(
            &index, top_k,
        ))
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn post_code_impact_recommend_tests(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<CodeImpactRecommendTestsRequest>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    if req.changed_files.is_empty() {
        return Err(ApiError::bad_request("changed_files must not be empty"));
    }
    if req.changed_files.len() > MAX_CHANGED_FILES {
        return Err(ApiError::bad_request(format!(
            "changed_files exceeds maximum of {MAX_CHANGED_FILES} entries"
        )));
    }
    let mut changed_files = Vec::with_capacity(req.changed_files.len());
    for file in &req.changed_files {
        changed_files.push(validate_code_impact_target(file, "changed_files")?);
    }
    let max_hops = req
        .max_hops
        .unwrap_or(DEFAULT_BLAST_RADIUS_HOPS)
        .clamp(1, MAX_BLAST_RADIUS_HOPS);

    let report = run_blocking(move || {
        let index = load_code_impact_or_empty(&paths)?;
        Ok(
            crate::graphrag::code_impact::recommend_tests_for_changed_files(
                &index,
                &changed_files,
                max_hops,
            ),
        )
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn post_code_impact_trace(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<CodeImpactTraceRequest>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let from = validate_code_impact_target(&req.from, "from")?;
    let to = validate_code_impact_target(&req.to, "to")?;
    let max_hops = req
        .max_hops
        .unwrap_or(DEFAULT_BLAST_RADIUS_HOPS)
        .clamp(1, MAX_BLAST_RADIUS_HOPS);

    let report = run_blocking(move || {
        let index = load_code_impact_or_empty(&paths)?;
        Ok(crate::graphrag::code_impact::trace_symbol_call_chain(
            &index, &from, &to, max_hops,
        ))
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn post_graph_explain_why(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(body): Json<GraphExplainWhyRequest>,
) -> Result<Json<WhyExplanation>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let topic = validate_required_query(&body.topic, "topic")?;
    let scope = validate_optional_namespace_field(body.scope.as_deref(), "scope")?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;

    let explanation = run_blocking(move || {
        crate::graphrag::explain_decision_why_scoped(
            &paths,
            &topic,
            scope.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(explanation))
}

async fn get_graph_decisions(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<GraphDecisionsQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let scope = validate_optional_namespace_field(params.scope.as_deref(), "scope")?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
    let limit = params
        .limit
        .unwrap_or(DEFAULT_DECISIONS_LIMIT)
        .clamp(1, MAX_LIMIT);

    let decisions = run_blocking(move || {
        crate::graphrag::list_decision_timeline_scoped(
            &paths,
            scope.as_deref(),
            limit,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_scoped_error)
    })
    .await?;
    let count = decisions.len();
    Ok(Json(json!({
        "count": count,
        "decisions": decisions,
    })))
}

// --- Bridge & OpenAI RAG Proxy Handlers -------------------------------------

async fn post_bridge_export_dataset(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<BrainDatasetExportResult>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let cfg: BrainDatasetExportConfig = parse_optional_json(&body)?;
    validate_dataset_export_config(&cfg)?;

    let result = run_blocking(move || {
        crate::bridge::export_brain_dataset(&paths, &cfg).map_err(internal_error)
    })
    .await?;
    Ok(Json(result))
}

async fn post_bridge_export_all(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: BridgeExportAllRequest = parse_optional_json(&body)?;
    let namespace = validate_optional_namespace(req.namespace.as_deref())?;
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
        .map_err(internal_error)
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
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<BrainDatasetExportResult>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: BridgeExportMcpSftRequest = parse_optional_json(&body)?;
    let namespace = validate_optional_namespace(req.namespace.as_deref())?;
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
        .map_err(internal_error)
    })
    .await?;

    Ok(Json(result))
}

async fn post_bridge_eval(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<RagEvalReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: BridgeEvalRequest = parse_optional_json(&body)?;
    validate_bridge_eval_request(&req)?;

    let report = run_blocking(move || {
        let cases = if req.cases.is_empty() {
            crate::bridge::generate_self_eval_cases(&paths, req.max_auto_cases)
                .map_err(internal_error)?
        } else {
            req.cases
        };
        crate::bridge::evaluate_rag_cases(&paths, &cases, req.mode, req.top_k)
            .map_err(internal_error)
    })
    .await?;
    Ok(Json(report))
}

async fn post_bridge_compare_modes(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let req: BridgeCompareModesRequest = parse_optional_json(&body)?;
    let top_k = validate_top_k(req.top_k.unwrap_or(DEFAULT_TOP_K))?;
    let max_cases = validate_limit(req.max_cases.unwrap_or(DEFAULT_COMPARE_MODES_CASES))?;

    let report = run_blocking(move || {
        let cases = crate::bridge::generate_self_eval_cases(&paths, max_cases)
            .map_err(internal_error)?;
        crate::bridge::eval::compare_retrieval_modes(&paths, &cases, top_k)
            .map_err(internal_error)
    })
    .await?;

    Ok(Json(report))
}

// --- Phase 29 Handlers: Retrieval Feedback & Self-Improving Flywheel --------

async fn post_bridge_feedback(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<LogFeedbackRequest>,
) -> Result<Json<Value>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let clean_namespace = validate_optional_namespace(req.namespace.as_deref())?;
    if let Some(Extension(ctx @ AuthContext::Guest { .. })) = auth.as_ref() {
        let target_scope = clean_namespace.as_deref().unwrap_or("default");
        if !ctx.can_access_scope(target_scope) {
            return Err(ApiError::forbidden(
                "Forbidden scope: requested scope is outside allowed token scopes",
            ));
        }
    }
    validate_required_query(&req.query, "query")?;
    validate_optional_text_field(
        req.expected_answer.as_deref(),
        MAX_CONTENT_LEN,
        "expected_answer",
    )?;
    validate_optional_text_field(req.bad_answer.as_deref(), MAX_CONTENT_LEN, "bad_answer")?;
    validate_optional_single_line_field(req.agent_id.as_deref(), MAX_SHORT_TEXT_LEN, "agent_id")?;
    validate_optional_text_field(req.note.as_deref(), MAX_CONTENT_LEN, "note")?;
    if req.correct_chunk_ids.len() > MAX_FEEDBACK_CHUNK_IDS {
        return Err(ApiError::bad_request(format!(
            "correct_chunk_ids exceeds maximum of {MAX_FEEDBACK_CHUNK_IDS} entries"
        )));
    }
    if req.wrong_chunk_ids.len() > MAX_FEEDBACK_CHUNK_IDS {
        return Err(ApiError::bad_request(format!(
            "wrong_chunk_ids exceeds maximum of {MAX_FEEDBACK_CHUNK_IDS} entries"
        )));
    }
    for id in &req.correct_chunk_ids {
        validate_single_line_field(id, MAX_ID_LEN, "correct_chunk_ids")?;
    }
    for id in &req.wrong_chunk_ids {
        validate_single_line_field(id, MAX_ID_LEN, "wrong_chunk_ids")?;
    }
    if req.top_score.is_some_and(|s| !s.is_finite()) {
        return Err(ApiError::bad_request("top_score must be a finite number"));
    }

    let event = run_blocking(move || {
        crate::bridge::flywheel::log_retrieval_feedback_scoped(
            &paths,
            req,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_flywheel_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "event": event,
    })))
}

async fn get_bridge_feedback(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<BridgeFeedbackQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let namespace = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;
    let parsed_kind = match validate_optional_single_line_field(
        params.kind.as_deref(),
        MAX_SHORT_TEXT_LEN,
        "kind",
    )? {
        Some(raw) => Some(FeedbackKind::parse_kind(&raw).map_err(|_| {
            ApiError::bad_request(
                "invalid feedback kind (expected low_confidence_miss, user_correction, wrong_citation, or positive_signal)",
            )
        })?),
        None => None,
    };
    let limit = params
        .limit
        .unwrap_or(DEFAULT_FEEDBACK_LIMIT)
        .clamp(1, MAX_FEEDBACK_LIMIT);

    let events = run_blocking(move || {
        crate::bridge::flywheel::list_retrieval_feedback_scoped(
            &paths,
            namespace.as_deref(),
            parsed_kind,
            limit,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_flywheel_error)
    })
    .await?;
    let count = events.len();
    Ok(Json(json!({
        "ok": true,
        "count": count,
        "events": events,
    })))
}

async fn post_bridge_flywheel_run(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let cfg: FlywheelRunConfig = parse_optional_json(&body)?;
    validate_optional_namespace(cfg.namespace.as_deref())?;
    if !cfg.min_gain_threshold.is_finite() {
        return Err(ApiError::bad_request(
            "min_gain_threshold must be a finite number",
        ));
    }

    let report = run_blocking(move || {
        crate::bridge::flywheel::run_flywheel_cycle(&paths, cfg)
            .map_err(classify_flywheel_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn get_bridge_flywheel_ledger(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<BridgeFlywheelLedgerQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let limit = params
        .limit
        .unwrap_or(DEFAULT_FLYWHEEL_LEDGER_LIMIT)
        .clamp(1, MAX_FLYWHEEL_LEDGER_LIMIT);

    let entries = run_blocking(move || {
        crate::bridge::flywheel::list_flywheel_ledger_scoped(
            &paths,
            limit,
            allowed_scopes.as_deref(),
        )
        .map_err(classify_flywheel_error)
    })
    .await?;
    let count = entries.len();
    Ok(Json(json!({
        "ok": true,
        "count": count,
        "entries": entries,
    })))
}

// --- Phase 30 Handlers: Beyond-Paper Benchmark Suite ------------------------

async fn post_bridge_benchmark(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let cfg: BenchmarkConfig = parse_optional_json(&body)?;

    let report = run_blocking(move || {
        crate::bridge::benchmark::run_beyond_paper_benchmark(&paths, cfg)
            .map_err(internal_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn get_bridge_benchmark_latest(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;

    let report = run_blocking(move || {
        crate::bridge::benchmark::load_latest_benchmark(&paths).map_err(internal_error)
    })
    .await?;
    Ok(Json(json!({
        "ok": true,
        "has_report": report.is_some(),
        "report": report,
    })))
}

// --- Phase 31 Handlers: Studio UI v4 Beyond-Paper Aggregated Summary --------

async fn get_beyond_paper_summary(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let is_guest = allowed_scopes.is_some();

    let summary = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();

        let blackboard_open = crate::brain::blackboard::list_blackboard_scoped(
            &paths,
            None,
            false,
            usize::MAX,
            scopes_ref,
        )
        .map_err(classify_blackboard_error)?
        .len();

        let skills_count = crate::brain::consolidate::load_mined_skills(&paths, scopes_ref)
            .map_err(classify_scoped_error)?
            .len();

        let raptor_stats = if is_guest {
            None
        } else {
            crate::rag::raptor::raptor_tree_summary_stats(&paths).map(
                |(levels, summary_nodes, chunks_covered)| {
                    json!({
                        "levels": levels,
                        "summary_nodes": summary_nodes,
                        "chunks_covered": chunks_covered,
                    })
                },
            )
        };

        let code_impact = if is_guest {
            json!({
                "files": 0,
                "symbols": 0,
                "edges": 0,
                "restricted": true,
            })
        } else {
            let (files, symbols, edges) = crate::brain::code_impact_counts(&paths);
            json!({
                "files": files,
                "symbols": symbols,
                "edges": edges,
            })
        };

        let feedback_events = crate::bridge::flywheel::list_retrieval_feedback_scoped(
            &paths,
            None,
            None,
            usize::MAX,
            scopes_ref,
        )
        .map_err(classify_flywheel_error)?
        .len();

        let flywheel_cycles = crate::bridge::flywheel::list_flywheel_ledger_scoped(
            &paths,
            usize::MAX,
            scopes_ref,
        )
        .map_err(classify_flywheel_error)?
        .len();

        let latest_benchmark = if is_guest {
            None
        } else {
            crate::bridge::benchmark::load_latest_benchmark(&paths)
                .ok()
                .flatten()
                .map(|report| {
                    let panyaforge_overall = report
                        .architectures
                        .iter()
                        .find(|m| m.architecture == BenchmarkArchitecture::PanyaforgeFullStack)
                        .map_or(0.0, |m| m.overall_score);
                    json!({
                        "winner": report.winner,
                        "panyaforge_overall": panyaforge_overall,
                        "gain_vs_hybrid": report.panyaforge_vs_hybrid_gain,
                        "vs_hipporag_v1_gain": report.panyaforge_vs_hipporag_v1_gain,
                        "vs_hipporag_v2_gain": report.panyaforge_vs_hipporag_v2_gain,
                        "vs_hipporag_v3_gain": report.panyaforge_vs_hipporag_v3_gain,
                        "architectures_count": report.architectures.len(),
                        "total_cases": report.total_cases,
                    })
                })
        };

        let dual_graph_persisted = if is_guest {
            Value::Null
        } else {
            Value::Bool(crate::graphrag::hippo::hippo_dual_graph_path(&paths).is_file())
        };
        let synaptic_weights_persisted = if is_guest {
            Value::Null
        } else {
            Value::Bool(crate::graphrag::hippo::synaptic_weights_path(&paths).is_file())
        };
        let hippo_v5 = json!({
            "dual_graph_persisted": dual_graph_persisted,
            "synaptic_weights_persisted": synaptic_weights_persisted,
            "synaptic_tracked_edges": crate::graphrag::hippo::get_plasticity_stats_scoped(&paths, scopes_ref)
                .map_or(0, |s| s.total_tracked_edges),
            "wave2_ready": true,
            "prospective_ready": true,
        });

        Ok(json!({
            "blackboard_open": blackboard_open,
            "skills_count": skills_count,
            "raptor_stats": raptor_stats,
            "code_impact": code_impact,
            "feedback_events": feedback_events,
            "flywheel_cycles": flywheel_cycles,
            "latest_benchmark": latest_benchmark,
            "hippo_v5": hippo_v5,
        }))
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "summary": summary,
    })))
}

// --- Phase 32 Handlers: Portable Sync Bundles & Adaptive Budget Packer ------

fn ensure_non_empty_guest_scopes(allowed_scopes: Option<&[String]>) -> Result<(), ApiError> {
    if allowed_scopes.is_some_and(|scopes| scopes.iter().all(|s| s.trim().is_empty())) {
        return Err(ApiError::forbidden(
            "Forbidden: guest token has no allowed scopes",
        ));
    }
    Ok(())
}

async fn post_sync_bundle_export(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let mut opts: SyncBundleOptions = parse_optional_json(&body)?;
    opts.namespace = validate_optional_namespace(opts.namespace.as_deref())?;
    opts.since = validate_optional_rfc3339(opts.since.as_deref(), "since")?;
    require_guest_scope_access(auth.as_ref(), opts.namespace.as_deref())?;

    let bundle: PortableSyncBundle = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        export_sync_bundle(&paths, opts, scopes_ref).map_err(classify_sync_bundle_error)
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "bundle": bundle,
    })))
}

async fn post_sync_bundle_import(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(payload): Json<SyncBundleImportRequest>,
) -> Result<Json<Value>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_sync_bundle_import(&payload.bundle)?;

    let report: SyncMergeReport = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        import_sync_bundle(&paths, &payload.bundle, payload.dry_run, scopes_ref)
            .map_err(classify_sync_bundle_error)
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

#[derive(Debug, Default, Deserialize)]
struct BrainTelemetryQuery {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    probe_providers: Option<bool>,
}

async fn get_brain_telemetry(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(q): Query<BrainTelemetryQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let raw_scope = q.scope.as_deref().or(q.namespace.as_deref());
    let scope = validate_optional_namespace_field(raw_scope, "scope")?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
    let probe_providers = q.probe_providers.unwrap_or(true);

    let payload = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        let heal_cfg = BrainHealConfig {
            dry_run: true,
            scope: scope.clone(),
            ..BrainHealConfig::default()
        };
        let report =
            run_brain_heal_scoped(&paths, &heal_cfg, scopes_ref).map_err(classify_scoped_error)?;

        let effective_scopes = crate::brain::tokens::narrow_scopes(scope.as_deref(), scopes_ref)
            .map_err(classify_scoped_error)?;
        let kv_snapshot =
            stratified_session_telemetry_snapshot(&paths, effective_scopes.as_deref());

        let active_memories =
            crate::brain::memory::list_active_memories_scoped(&paths, effective_scopes.as_deref())
                .map_err(classify_scoped_error)?;
        let mut falsified_items: Vec<Value> = active_memories
            .into_iter()
            .filter(|m| {
                m.idea_status == Some(IdeaStatus::Falsified)
                    || m.falsified_reason
                        .as_deref()
                        .is_some_and(|r| !r.trim().is_empty())
            })
            .take(50)
            .map(|m| {
                let title = if m.title.trim().is_empty() {
                    m.id.clone()
                } else {
                    crate::redact::redact(&m.title)
                };
                let reason = m
                    .falsified_reason
                    .as_deref()
                    .map(crate::redact::redact)
                    .unwrap_or_default();
                json!({
                    "id": m.id,
                    "title": title,
                    "scope": m.namespace,
                    "falsified_reason": reason,
                })
            })
            .collect();
        falsified_items.sort_by(|a, b| a["id"].as_str().cmp(&b["id"].as_str()));

        let local_embedding_providers = if probe_providers {
            crate::rag::crosslingual::detect_local_embedding_providers(25)
        } else {
            Vec::new()
        };

        Ok::<Value, ApiError>(json!({
            "health_score": report.health_score,
            "health_grade": report.health_grade,
            "total_memories": report.total_memories,
            "active_memories": report.active_memories,
            "kv_cache": kv_snapshot,
            "stale_count": report.stale_count,
            "stale_items": report.stale_repair_briefs,
            "falsified_count": report.falsified_dead_ends_count,
            "falsified_items": falsified_items,
            "contradictions_count": report.contradictions.len(),
            "duplicate_clusters_count": report.duplicate_clusters_found,
            "expired_count": report.expired_found,
            "local_embedding_providers": local_embedding_providers,
            "recommendations": report.recommendations,
        }))
    })
    .await?;

    Ok(Json(payload))
}

async fn post_brain_heal(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<BrainHealthReport>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let mut cfg: BrainHealConfig = parse_optional_json(&body)?;
    cfg.scope = validate_optional_namespace_field(cfg.scope.as_deref(), "scope")?;
    if !cfg.duplicate_threshold.is_finite() {
        return Err(ApiError::bad_request(
            "duplicate_threshold must be a finite number",
        ));
    }

    let report = run_blocking(move || {
        run_brain_heal_scoped(&paths, &cfg, None).map_err(classify_scoped_error)
    })
    .await?;
    Ok(Json(report))
}

#[derive(Debug, Default, Deserialize)]
struct SyncDeltaHttpRequest {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    since_cursor: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    include_skills: Option<bool>,
    #[serde(default)]
    include_superseded: Option<bool>,
    #[serde(default)]
    redact_secrets: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    dry_run: Option<bool>,
    #[serde(default)]
    bundle: Option<SyncDeltaBundle>,
}

async fn post_sync_delta(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req: SyncDeltaHttpRequest = parse_optional_json(&body)?;
    let action = req
        .action
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "export".to_string());

    match action.as_str() {
        "export" => {
            let raw_scope = req.scope.as_deref().or(req.namespace.as_deref());
            let scope = validate_optional_namespace_field(raw_scope, "scope")?;
            let since_cursor =
                validate_optional_timestamp(req.since_cursor.as_deref(), "since_cursor")?;
            require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
            let delta_req = SyncDeltaRequest {
                since_cursor,
                scope,
                include_skills: req.include_skills.unwrap_or(true),
                include_superseded: req.include_superseded.unwrap_or(false),
                redact_secrets: req.redact_secrets.unwrap_or(true),
                limit: req.limit.map(|n| n.clamp(1, MAX_SYNC_BUNDLE_MEMORIES)),
            };
            let bundle = run_blocking(move || {
                export_sync_delta_scoped(&paths, &delta_req, allowed_scopes.as_deref())
                    .map_err(classify_sync_bundle_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "export",
                "bundle": bundle,
            })))
        }
        "verify" => {
            let bundle = req.bundle.ok_or_else(|| {
                ApiError::bad_request("bundle is required for action='verify'")
            })?;
            if bundle.memories.len() > MAX_SYNC_BUNDLE_MEMORIES {
                return Err(ApiError::bad_request(format!(
                    "bundle.memories exceeds maximum of {MAX_SYNC_BUNDLE_MEMORIES} entries"
                )));
            }
            if bundle.skills.len() > MAX_SYNC_BUNDLE_SKILLS {
                return Err(ApiError::bad_request(format!(
                    "bundle.skills exceeds maximum of {MAX_SYNC_BUNDLE_SKILLS} entries"
                )));
            }
            let valid = verify_sync_delta_integrity(&bundle).map_err(classify_sync_bundle_error)?;
            Ok(Json(json!({
                "ok": true,
                "action": "verify",
                "valid": valid,
                "next_cursor": bundle.next_cursor,
                "total_exported": bundle.total_exported,
                "sha256": bundle.sha256,
            })))
        }
        "import" => {
            require_write_auth(auth.as_ref())?;
            let bundle = req.bundle.ok_or_else(|| {
                ApiError::bad_request("bundle is required for action='import'")
            })?;
            if bundle.memories.len() > MAX_SYNC_BUNDLE_MEMORIES {
                return Err(ApiError::bad_request(format!(
                    "bundle.memories exceeds maximum of {MAX_SYNC_BUNDLE_MEMORIES} entries"
                )));
            }
            if bundle.skills.len() > MAX_SYNC_BUNDLE_SKILLS {
                return Err(ApiError::bad_request(format!(
                    "bundle.skills exceeds maximum of {MAX_SYNC_BUNDLE_SKILLS} entries"
                )));
            }
            let dry_run = req.dry_run.unwrap_or(false);
            let report = run_blocking(move || {
                import_sync_delta_scoped(&paths, &bundle, dry_run, allowed_scopes.as_deref())
                    .map_err(classify_sync_bundle_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "import",
                "dry_run": dry_run,
                "report": report,
            })))
        }
        other => Err(ApiError::bad_request(format!(
            "unknown sync delta action '{}'; valid values: export, import, verify",
            crate::redact::redact(other)
        ))),
    }
}

// --- Multi-Agent Workspace, Temp Memory & Interruptible Task Stack ----------

#[derive(Debug, Default, Deserialize)]
struct BrainWorkspaceQuery {
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    conversation_id: Option<String>,
}

async fn get_brain_workspace(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(q): Query<BrainWorkspaceQuery>,
) -> Result<Json<WorkspaceOverview>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let raw_scope = q.scope.as_deref().or(q.namespace.as_deref());
    let scope = validate_optional_namespace_field(raw_scope, "scope")?;
    let conversation_id = validate_optional_single_line_field(
        q.conversation_id.as_deref(),
        MAX_ID_LEN,
        "conversation_id",
    )?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;

    let overview = run_blocking(move || {
        workspace_overview_scoped(
            &paths,
            scope.as_deref(),
            conversation_id.as_deref(),
            allowed_scopes.as_deref(),
        )
        .map_err(classify_workspace_error)
    })
    .await?;

    Ok(Json(overview))
}

#[derive(Debug, Default, Deserialize)]
struct WorkspaceAgentsHttpRequest {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    parent_agent_id: Option<String>,
    #[serde(default)]
    role: Option<String>,
    #[serde(default)]
    worktree: Option<String>,
    #[serde(default)]
    owned_paths: Vec<String>,
    #[serde(default)]
    ttl_minutes: Option<u32>,
    #[serde(default)]
    handoff_summary: Option<String>,
    #[serde(default)]
    status: Option<AgentStatus>,
    #[serde(default)]
    transfer_temp_to_parent: Option<bool>,
    #[serde(default)]
    promote_temp_ids: Vec<String>,
}

async fn post_brain_workspace_agents(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    require_write_auth(auth.as_ref())?;
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req: WorkspaceAgentsHttpRequest = parse_optional_json(&body)?;
    let action = req
        .action
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .ok_or_else(|| {
            ApiError::bad_request(
                "action is required for /api/brain/workspace/agents; valid values: register, complete",
            )
        })?;
    let raw_scope = req.scope.as_deref().or(req.namespace.as_deref());
    let scope = validate_optional_namespace_field(raw_scope, "scope")?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;

    match action.as_str() {
        "register" => {
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let agent_id = req
                .agent_id
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("agent_id is required for action='register'"))?;
            validate_single_line_field(agent_id, MAX_ID_LEN, "agent_id")?;
            let agent_id = agent_id.trim().to_string();
            if agent_id.is_empty() {
                return Err(ApiError::bad_request("agent_id must not be empty"));
            }
            let conversation_id = validate_optional_single_line_field(
                req.conversation_id.as_deref(),
                MAX_ID_LEN,
                "conversation_id",
            )?;
            let parent_agent_id = validate_optional_single_line_field(
                req.parent_agent_id.as_deref(),
                MAX_ID_LEN,
                "parent_agent_id",
            )?;
            let role = validate_optional_single_line_field(
                req.role.as_deref(),
                MAX_SHORT_TEXT_LEN,
                "role",
            )?;
            let worktree = validate_optional_single_line_field(
                req.worktree.as_deref(),
                MAX_EXPORT_DIR_LEN,
                "worktree",
            )?;
            for owned in &req.owned_paths {
                validate_single_line_field(owned, MAX_EXPORT_DIR_LEN, "owned_paths")?;
            }
            let register_req = AgentRegisterRequest {
                scope,
                conversation_id,
                agent_id,
                parent_agent_id,
                role,
                worktree,
                owned_paths: req.owned_paths,
                ttl_minutes: req.ttl_minutes,
            };
            let result = run_blocking(move || {
                register_agent(&paths, register_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "register",
                "agent": result.agent,
                "ownership_conflicts": result.ownership_conflicts,
            })))
        }
        "complete" => {
            let agent_id = req
                .agent_id
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("agent_id is required for action='complete'"))?;
            validate_single_line_field(agent_id, MAX_ID_LEN, "agent_id")?;
            let agent_id = agent_id.trim().to_string();
            if agent_id.is_empty() {
                return Err(ApiError::bad_request("agent_id must not be empty"));
            }
            let handoff_summary = validate_optional_text_field(
                req.handoff_summary.as_deref(),
                MAX_CONTENT_LEN,
                "handoff_summary",
            )?;
            if req.promote_temp_ids.len() > MAX_TAGS {
                return Err(ApiError::bad_request(format!(
                    "promote_temp_ids exceeds maximum of {MAX_TAGS} entries"
                )));
            }
            for tid in &req.promote_temp_ids {
                validate_single_line_field(tid, MAX_ID_LEN, "promote_temp_ids")?;
            }
            let complete_req = AgentCompleteRequest {
                scope,
                agent_id,
                handoff_summary,
                status: req.status,
                transfer_temp_to_parent: req.transfer_temp_to_parent.unwrap_or(false),
                promote_temp_ids: req.promote_temp_ids,
            };
            let result = run_blocking(move || {
                complete_agent(&paths, complete_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "complete",
                "agent": result.agent,
                "transferred_temp_count": result.transferred_temp_count,
                "promoted_memory_ids": result.promoted_memory_ids,
            })))
        }
        other => Err(ApiError::bad_request(format!(
            "unknown workspace agents action '{}'; valid values: register, complete",
            crate::redact::redact(other)
        ))),
    }
}

#[derive(Debug, Default, Deserialize)]
struct WorkspaceTempMemoryHttpRequest {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    requester_agent_id: Option<String>,
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    temp_id: Option<String>,
    #[serde(default)]
    kind: Option<TempMemoryKind>,
    #[serde(default)]
    visibility: Option<TempMemoryVisibility>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    content: Option<String>,
    #[serde(default)]
    tags: Vec<String>,
    #[serde(default)]
    ttl_minutes: Option<u32>,
    #[serde(default)]
    include_promoted: Option<bool>,
    #[serde(default)]
    limit: Option<usize>,
    #[serde(default)]
    memory_kind: Option<MemoryKind>,
    #[serde(default)]
    pinned: Option<bool>,
    #[serde(default)]
    importance: Option<f32>,
}

async fn post_brain_workspace_temp_memory(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req: WorkspaceTempMemoryHttpRequest = parse_optional_json(&body)?;
    let action = req
        .action
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "read".to_string());

    match action.as_str() {
        "read" => {
            let raw_scope = req.scope.as_deref().or(req.namespace.as_deref());
            let scope = validate_optional_namespace_field(raw_scope, "scope")?;
            require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
            let conversation_id = validate_optional_single_line_field(
                req.conversation_id.as_deref(),
                MAX_ID_LEN,
                "conversation_id",
            )?;
            let agent_id = validate_optional_single_line_field(
                req.agent_id.as_deref(),
                MAX_ID_LEN,
                "agent_id",
            )?;
            let requester_agent_id = validate_optional_single_line_field(
                req.requester_agent_id.as_deref(),
                MAX_ID_LEN,
                "requester_agent_id",
            )?;
            let task_id = validate_optional_single_line_field(
                req.task_id.as_deref(),
                MAX_ID_LEN,
                "task_id",
            )?;
            let query = TempMemoryReadQuery {
                scope,
                conversation_id,
                agent_id,
                requester_agent_id,
                task_id,
                kind: req.kind,
                include_promoted: req.include_promoted.unwrap_or(false),
                limit: req.limit.map(|n| n.clamp(1, MAX_LIMIT)),
            };
            let items = run_blocking(move || {
                read_temp_memories_scoped(&paths, &query, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "read",
                "count": items.len(),
                "items": items,
            })))
        }
        "write" => {
            require_write_auth(auth.as_ref())?;
            let raw_scope = req.scope.as_deref().or(req.namespace.as_deref());
            let scope = validate_optional_namespace_field(raw_scope, "scope")?;
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let title = req
                .title
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("title is required for action='write'"))?;
            validate_text_field(title, MAX_TITLE_LEN, "title")?;
            let content = req
                .content
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("content is required for action='write'"))?;
            validate_text_field(content, MAX_CONTENT_LEN, "content")?;
            let conversation_id = validate_optional_single_line_field(
                req.conversation_id.as_deref(),
                MAX_ID_LEN,
                "conversation_id",
            )?;
            let agent_id = validate_optional_single_line_field(
                req.agent_id.as_deref(),
                MAX_ID_LEN,
                "agent_id",
            )?;
            let task_id = validate_optional_single_line_field(
                req.task_id.as_deref(),
                MAX_ID_LEN,
                "task_id",
            )?;
            if req.tags.len() > MAX_TAGS {
                return Err(ApiError::bad_request(format!(
                    "tags exceeds maximum of {MAX_TAGS} entries"
                )));
            }
            for tag in &req.tags {
                validate_single_line_field(tag, MAX_SHORT_TEXT_LEN, "tags")?;
            }
            let write_req = TempMemoryWriteRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                kind: req.kind,
                visibility: req.visibility,
                title: title.to_string(),
                content: content.to_string(),
                tags: req.tags,
                ttl_minutes: req.ttl_minutes,
            };
            let item = run_blocking(move || {
                write_temp_memory(&paths, write_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "write",
                "item": item,
            })))
        }
        "promote" => {
            require_write_auth(auth.as_ref())?;
            let temp_id = req
                .temp_id
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("temp_id is required for action='promote'"))?;
            let temp_id = validate_id(temp_id, "temp_id")?;
            let raw_ns = req.namespace.as_deref().or(req.scope.as_deref());
            let namespace = validate_optional_namespace_field(raw_ns, "namespace")?;
            require_guest_scope_access(auth.as_ref(), namespace.as_deref())?;
            if req.importance.is_some_and(|v| !v.is_finite()) {
                return Err(ApiError::bad_request("importance must be a finite number"));
            }
            let promote_req = TempMemoryPromoteRequest {
                temp_id,
                namespace,
                memory_kind: req.memory_kind,
                pinned: req.pinned,
                importance: req.importance,
            };
            let result = run_blocking(move || {
                promote_temp_memory(&paths, promote_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "promote",
                "temp_item": result.temp_item,
                "memory_id": result.memory_id,
                "namespace": result.namespace,
            })))
        }
        "clear" => {
            require_write_auth(auth.as_ref())?;
            let raw_scope = req.scope.as_deref().or(req.namespace.as_deref());
            let scope = validate_optional_namespace_field(raw_scope, "scope")?;
            require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
            let conversation_id = validate_optional_single_line_field(
                req.conversation_id.as_deref(),
                MAX_ID_LEN,
                "conversation_id",
            )?;
            let agent_id = validate_optional_single_line_field(
                req.agent_id.as_deref(),
                MAX_ID_LEN,
                "agent_id",
            )?;
            let task_id = validate_optional_single_line_field(
                req.task_id.as_deref(),
                MAX_ID_LEN,
                "task_id",
            )?;
            let temp_id = validate_optional_single_line_field(
                req.temp_id.as_deref(),
                MAX_ID_LEN,
                "temp_id",
            )?;
            let clear_req = TempMemoryClearRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                temp_id,
            };
            let result = run_blocking(move || {
                clear_temp_memories(&paths, clear_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "clear",
                "removed_count": result.removed_count,
            })))
        }
        other => Err(ApiError::bad_request(format!(
            "unknown temp memory action '{}'; valid values: write, read, promote, clear",
            crate::redact::redact(other)
        ))),
    }
}

#[derive(Debug, Default, Deserialize)]
struct WorkspaceTasksHttpRequest {
    #[serde(default)]
    action: Option<String>,
    #[serde(default)]
    scope: Option<String>,
    #[serde(default)]
    namespace: Option<String>,
    #[serde(default)]
    conversation_id: Option<String>,
    #[serde(default)]
    agent_id: Option<String>,
    #[serde(default)]
    task_id: Option<String>,
    #[serde(default)]
    parent_task_id: Option<String>,
    #[serde(default)]
    title: Option<String>,
    #[serde(default)]
    goal: Option<String>,
    #[serde(default)]
    steps: Option<Vec<TaskStep>>,
    #[serde(default)]
    priority: Option<TaskPriority>,
    #[serde(default)]
    checkpoint_summary: Option<String>,
    #[serde(default)]
    current_checkpoint_summary: Option<String>,
    #[serde(default)]
    pin_temp_memory_ids: Vec<String>,
    #[serde(default)]
    attach_subagent_ids: Vec<String>,
    #[serde(default)]
    interrupt_reason: Option<String>,
    #[serde(default)]
    new_title: Option<String>,
    #[serde(default)]
    new_goal: Option<String>,
    #[serde(default)]
    new_steps: Vec<TaskStep>,
    #[serde(default)]
    completion_summary: Option<String>,
    #[serde(default)]
    auto_pullback: Option<bool>,
    #[serde(default)]
    clear_task_temp_memory: Option<bool>,
    #[serde(default)]
    message: Option<String>,
    #[serde(default)]
    lang: Option<String>,
}

async fn post_brain_workspace_tasks(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    body: Bytes,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let req: WorkspaceTasksHttpRequest = parse_optional_json(&body)?;
    let action = req
        .action
        .as_deref()
        .map(|s| s.trim().to_ascii_lowercase())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "status".to_string());

    let raw_scope = req.scope.as_deref().or(req.namespace.as_deref());
    let scope = validate_optional_namespace_field(raw_scope, "scope")?;
    require_guest_scope_access(auth.as_ref(), scope.as_deref())?;
    let conversation_id = validate_optional_single_line_field(
        req.conversation_id.as_deref(),
        MAX_ID_LEN,
        "conversation_id",
    )?;
    let agent_id = validate_optional_single_line_field(
        req.agent_id.as_deref(),
        MAX_ID_LEN,
        "agent_id",
    )?;

    match action.as_str() {
        "status" => {
            let stack = run_blocking(move || {
                get_task_stack_scoped(
                    &paths,
                    scope.as_deref(),
                    conversation_id.as_deref(),
                    agent_id.as_deref(),
                    allowed_scopes.as_deref(),
                )
                .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "status",
                "stack": stack,
            })))
        }
        "check_drift" => {
            let message = req
                .message
                .as_deref()
                .ok_or_else(|| {
                    ApiError::bad_request("message is required for action='check_drift'")
                })?;
            validate_text_field(message, MAX_CONTENT_LEN, "message")?;
            let lang = validate_optional_single_line_field(
                req.lang.as_deref(),
                MAX_SHORT_TEXT_LEN,
                "lang",
            )?;
            let drift_req = TopicDriftRequest {
                scope,
                conversation_id,
                agent_id,
                message: message.to_string(),
                lang,
            };
            let assessment = run_blocking(move || {
                check_topic_drift_scoped(&paths, &drift_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "check_drift",
                "assessment": assessment,
            })))
        }
        "start" => {
            require_write_auth(auth.as_ref())?;
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let title = req
                .title
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("title is required for action='start'"))?;
            validate_text_field(title, MAX_TITLE_LEN, "title")?;
            let goal = req
                .goal
                .as_deref()
                .ok_or_else(|| ApiError::bad_request("goal is required for action='start'"))?;
            validate_text_field(goal, MAX_CONTENT_LEN, "goal")?;
            let parent_task_id = validate_optional_single_line_field(
                req.parent_task_id.as_deref(),
                MAX_ID_LEN,
                "parent_task_id",
            )?;
            let start_req = TaskStartRequest {
                scope,
                conversation_id,
                agent_id,
                parent_task_id,
                title: title.to_string(),
                goal: goal.to_string(),
                steps: req.steps.unwrap_or_default(),
                priority: req.priority,
            };
            let task = run_blocking(move || {
                start_task(&paths, start_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "start",
                "task": task,
            })))
        }
        "checkpoint" => {
            require_write_auth(auth.as_ref())?;
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let task_id = validate_optional_single_line_field(
                req.task_id.as_deref(),
                MAX_ID_LEN,
                "task_id",
            )?;
            let checkpoint_summary = validate_optional_text_field(
                req.checkpoint_summary.as_deref(),
                MAX_CONTENT_LEN,
                "checkpoint_summary",
            )?;
            for tid in &req.pin_temp_memory_ids {
                validate_single_line_field(tid, MAX_ID_LEN, "pin_temp_memory_ids")?;
            }
            for sid in &req.attach_subagent_ids {
                validate_single_line_field(sid, MAX_ID_LEN, "attach_subagent_ids")?;
            }
            let cp_req = TaskCheckpointRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                checkpoint_summary,
                steps: req.steps,
                pin_temp_memory_ids: req.pin_temp_memory_ids,
                attach_subagent_ids: req.attach_subagent_ids,
            };
            let task = run_blocking(move || {
                checkpoint_task(&paths, cp_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "checkpoint",
                "task": task,
            })))
        }
        "interrupt" => {
            require_write_auth(auth.as_ref())?;
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let new_title = req
                .new_title
                .as_deref()
                .or(req.title.as_deref())
                .ok_or_else(|| {
                    ApiError::bad_request("new_title is required for action='interrupt'")
                })?;
            validate_text_field(new_title, MAX_TITLE_LEN, "new_title")?;
            let new_goal = req
                .new_goal
                .as_deref()
                .or(req.goal.as_deref())
                .ok_or_else(|| {
                    ApiError::bad_request("new_goal is required for action='interrupt'")
                })?;
            validate_text_field(new_goal, MAX_CONTENT_LEN, "new_goal")?;
            let checkpoint_summary = validate_optional_text_field(
                req.checkpoint_summary.as_deref(),
                MAX_CONTENT_LEN,
                "checkpoint_summary",
            )?;
            let interrupt_reason = validate_optional_text_field(
                req.interrupt_reason.as_deref(),
                MAX_TITLE_LEN,
                "interrupt_reason",
            )?;
            for tid in &req.pin_temp_memory_ids {
                validate_single_line_field(tid, MAX_ID_LEN, "pin_temp_memory_ids")?;
            }
            let new_steps = if !req.new_steps.is_empty() {
                req.new_steps
            } else {
                req.steps.unwrap_or_default()
            };
            let interrupt_req = TaskInterruptRequest {
                scope,
                conversation_id,
                agent_id,
                checkpoint_summary,
                interrupt_reason,
                new_title: new_title.to_string(),
                new_goal: new_goal.to_string(),
                new_steps,
                priority: req.priority,
                pin_temp_memory_ids: req.pin_temp_memory_ids,
            };
            let result = run_blocking(move || {
                interrupt_task(&paths, interrupt_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "interrupt",
                "suspended_task": result.suspended_task,
                "active_task": result.active_task,
                "stack_depth": result.stack_depth,
            })))
        }
        "resume" => {
            require_write_auth(auth.as_ref())?;
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let task_id = validate_optional_single_line_field(
                req.task_id.as_deref(),
                MAX_ID_LEN,
                "task_id",
            )?;
            let current_checkpoint_summary = validate_optional_text_field(
                req.current_checkpoint_summary
                    .as_deref()
                    .or(req.checkpoint_summary.as_deref()),
                MAX_CONTENT_LEN,
                "current_checkpoint_summary",
            )?;
            let resume_req = TaskResumeRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                current_checkpoint_summary,
            };
            let briefing = run_blocking(move || {
                resume_task(&paths, resume_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "resume",
                "pullback": briefing,
            })))
        }
        "complete" => {
            require_write_auth(auth.as_ref())?;
            require_guest_scope_access(auth.as_ref(), Some(scope.as_deref().unwrap_or("default")))?;
            let task_id = validate_optional_single_line_field(
                req.task_id.as_deref(),
                MAX_ID_LEN,
                "task_id",
            )?;
            let completion_summary = validate_optional_text_field(
                req.completion_summary.as_deref(),
                MAX_CONTENT_LEN,
                "completion_summary",
            )?;
            let complete_req = TaskCompleteRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                completion_summary,
                auto_pullback: req.auto_pullback.unwrap_or(true),
                clear_task_temp_memory: req.clear_task_temp_memory.unwrap_or(false),
            };
            let result = run_blocking(move || {
                complete_task(&paths, complete_req, allowed_scopes.as_deref())
                    .map_err(classify_workspace_error)
            })
            .await?;
            Ok(Json(json!({
                "ok": true,
                "action": "complete",
                "completed_task": result.completed_task,
                "cleared_temp_count": result.cleared_temp_count,
                "pullback": result.pullback,
            })))
        }
        other => Err(ApiError::bad_request(format!(
            "unknown workspace tasks action '{}'; valid values: start, checkpoint, interrupt, resume, complete, status, check_drift",
            crate::redact::redact(other)
        ))),
    }
}

async fn post_rag_budget_pack(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(mut req): Json<BudgetPackRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    req.query = validate_required_query(&req.query, "query")?;
    req.namespace = validate_optional_namespace(req.namespace.as_deref())?;
    req.code_target = validate_optional_code_target(req.code_target.as_deref(), "code_target")?;
    req.profile = validate_optional_single_line_field(
        req.profile.as_deref(),
        MAX_SHORT_TEXT_LEN,
        "profile",
    )?;
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;

    let result: BudgetPackedResult = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        pack_adaptive_budget_scoped(&paths, req, scopes_ref).map_err(classify_budget_pack_error)
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "result": result,
    })))
}

async fn post_rag_verify_answer(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(mut req): Json<VerifyAnswerRequest>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    validate_text_field(&req.answer, MAX_VERIFY_ANSWER_LEN, "answer")?;
    let trimmed_answer = req.answer.trim();
    if trimmed_answer.is_empty() {
        return Err(ApiError::bad_request("answer must not be empty"));
    }
    req.answer = trimmed_answer.to_string();
    req.query = validate_optional_text_field(req.query.as_deref(), MAX_QUERY_LEN, "query")?;
    req.namespace = validate_optional_namespace(req.namespace.as_deref())?;
    if req.passages.len() > MAX_VERIFY_PASSAGES {
        return Err(ApiError::bad_request(format!(
            "passages exceeds maximum of {MAX_VERIFY_PASSAGES} items"
        )));
    }
    for passage in &req.passages {
        validate_text_field(&passage.text, MAX_PASSAGE_TEXT_LEN, "passages[].text")?;
        validate_optional_text_field(passage.title.as_deref(), MAX_TITLE_LEN, "passages[].title")?;
        validate_optional_single_line_field(
            passage.chunk_id.as_deref(),
            MAX_SHORT_TEXT_LEN,
            "passages[].chunk_id",
        )?;
    }
    require_guest_scope_access(auth.as_ref(), req.namespace.as_deref())?;

    let report = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        verify_answer_scoped(&paths, req, scopes_ref).map_err(classify_verify_answer_error)
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn get_brain_workflows(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<BrainWorkflowsQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let ns = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), ns.as_deref())?;
    let min_occurrences = params
        .min_occurrences
        .unwrap_or(DEFAULT_WORKFLOWS_MIN_OCCURRENCES)
        .clamp(1, MAX_WORKFLOWS_MIN_OCCURRENCES);
    let limit = params
        .limit
        .unwrap_or(DEFAULT_WORKFLOWS_LIMIT)
        .clamp(1, MAX_WORKFLOWS_LIMIT);

    let report = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        mine_recurring_workflows_scoped(&paths, ns.as_deref(), min_occurrences, limit, scopes_ref)
            .map_err(classify_workflows_error)
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

async fn get_brain_knowledge_gaps(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<BrainKnowledgeGapsQuery>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let ns = validate_optional_namespace(params.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), ns.as_deref())?;
    let limit = params
        .limit
        .unwrap_or(DEFAULT_KNOWLEDGE_GAPS_LIMIT)
        .clamp(1, MAX_KNOWLEDGE_GAPS_LIMIT);

    let report = run_blocking(move || {
        let scopes_ref = allowed_scopes.as_deref();
        detect_knowledge_gaps_scoped(&paths, ns.as_deref(), limit, scopes_ref)
            .map_err(classify_workflows_error)
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "report": report,
    })))
}

#[derive(Debug, Deserialize, Default)]
struct McpInstallRequest {
    #[serde(default)]
    clients: Vec<String>,
    #[serde(default = "default_true")]
    all_clients: bool,
    #[serde(default)]
    tag: Option<String>,
}

async fn get_mcp_clients(
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<McpClientsQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let port = params.port.unwrap_or(DEFAULT_MCP_PORT);
    if port == 0 {
        return Err(ApiError::bad_request("port must be between 1 and 65535"));
    }

    let exe_path = std::env::current_exe()
        .ok()
        .and_then(|p| p.into_os_string().into_string().ok())
        .filter(|s| !s.trim().is_empty())
        .unwrap_or_else(|| "panyaforge".to_string());

    let payload = run_blocking(move || Ok(build_mcp_clients_payload(port, &exe_path))).await?;
    Ok(Json(payload))
}

async fn post_mcp_install(
    auth: Option<Extension<AuthContext>>,
    Json(req): Json<McpInstallRequest>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    if req.clients.len() > 32 {
        return Err(ApiError::bad_request("too many client entries (max 32)"));
    }
    for c in &req.clients {
        if c.len() > 64 || c.chars().any(char::is_control) {
            return Err(ApiError::bad_request("invalid client identifier"));
        }
    }

    let clients = req.clients;
    let all_clients = req.all_clients;
    let tag = req.tag;

    let results = run_blocking(move || {
        crate::install::install_mcp_clients_structured(
            &clients,
            all_clients,
            None,
            None,
            None,
            tag.as_deref(),
        )
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))
    })
    .await?;

    let connected_count = results.iter().filter(|r| r.installed).count();
    let failed_count = results
        .iter()
        .filter(|r| !r.installed && r.message.to_ascii_lowercase().contains("failed"))
        .count();
    let skipped_count = results.len().saturating_sub(connected_count + failed_count);

    Ok(Json(json!({
        "ok": failed_count == 0,
        "connected_count": connected_count,
        "skipped_count": skipped_count,
        "failed_count": failed_count,
        "results": results,
    })))
}

async fn get_brain_api_settings(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Query(params): Query<McpClientsQuery>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let port = params.port.unwrap_or(DEFAULT_MCP_PORT);
    if port == 0 {
        return Err(ApiError::bad_request("port must be between 1 and 65535"));
    }
    let settings = run_blocking(move || {
        let s = crate::bridge::proxy::load_api_proxy_settings(&paths);
        Ok(crate::bridge::proxy::api_proxy_settings_public_json(&s))
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "mcp_http_url": format!("http://127.0.0.1:{port}/mcp"),
        "mcp_info_url": format!("http://127.0.0.1:{port}/mcp/info"),
        "openai_base_url": format!("http://127.0.0.1:{port}/v1"),
        "models_url": format!("http://127.0.0.1:{port}/v1/models"),
        "settings": settings,
        "presets": [
            { "id": "dry_run", "label_en": "Local Context Only (No LLM Key)", "label_th": "โหมดความจำล้วน (ไม่ต้องใช้ API Key)", "upstream_base_url": "", "upstream_model": "", "allow_remote_upstream": false },
            { "id": "auto_local", "label_en": "Auto Local Model (Deployed Engine)", "label_th": "เชื่อมโมเดลในเครื่องอัตโนมัติ", "upstream_base_url": "auto", "upstream_model": "", "allow_remote_upstream": false },
            { "id": "ollama", "label_en": "Ollama (127.0.0.1:11434)", "label_th": "Ollama ในเครื่อง (:11434)", "upstream_base_url": "http://127.0.0.1:11434/v1", "upstream_model": "qwen2.5:7b", "allow_remote_upstream": false },
            { "id": "lmstudio", "label_en": "LM Studio (127.0.0.1:1234)", "label_th": "LM Studio ในเครื่อง (:1234)", "upstream_base_url": "http://127.0.0.1:1234/v1", "upstream_model": "", "allow_remote_upstream": false },
            { "id": "vllm", "label_en": "vLLM / MLX / SGLang (:8000)", "label_th": "vLLM / MLX / SGLang (:8000)", "upstream_base_url": "http://127.0.0.1:8000/v1", "upstream_model": "", "allow_remote_upstream": false },
            { "id": "openai", "label_en": "OpenAI API (Remote)", "label_th": "OpenAI API (ภายนอก)", "upstream_base_url": "https://api.openai.com/v1", "upstream_model": "gpt-4o-mini", "allow_remote_upstream": true },
            { "id": "openrouter", "label_en": "OpenRouter (Remote)", "label_th": "OpenRouter (ภายนอก)", "upstream_base_url": "https://openrouter.ai/api/v1", "upstream_model": "google/gemini-2.5-flash", "allow_remote_upstream": true }
        ]
    })))
}

async fn post_brain_api_settings(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(update): Json<crate::bridge::proxy::ApiProxySettingsUpdate>,
) -> Result<Json<Value>, ApiError> {
    require_admin_auth(auth.as_ref())?;
    let saved = run_blocking(move || {
        let s = crate::bridge::proxy::save_api_proxy_settings(&paths, &update)
            .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))?;
        Ok(crate::bridge::proxy::api_proxy_settings_public_json(&s))
    })
    .await?;

    Ok(Json(json!({
        "ok": true,
        "settings": saved,
    })))
}

async fn get_v1_models(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
) -> Result<Json<Value>, ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    let payload = run_blocking(move || Ok(crate::bridge::proxy::list_proxy_models(&paths))).await?;
    Ok(Json(payload))
}

async fn post_v1_chat_completions(
    State(BrainState(paths)): State<BrainState>,
    auth: Option<Extension<AuthContext>>,
    Json(mut req): Json<BrainProxyChatRequest>,
) -> Result<(axum::http::HeaderMap, Json<Value>), ApiError> {
    let allowed_scopes = extract_allowed_scopes(auth.as_ref());
    ensure_non_empty_guest_scopes(allowed_scopes.as_deref())?;
    if req
        .upstream_base_url
        .as_deref()
        .is_some_and(|s| !s.trim().is_empty())
    {
        require_admin_auth(auth.as_ref())?;
    }
    validate_proxy_chat_request(&req)?;
    let normalized_ns = validate_optional_namespace(req.namespace.as_deref())?;
    require_guest_scope_access(auth.as_ref(), normalized_ns.as_deref())?;
    req.namespace = normalized_ns;

    let payload = crate::bridge::proxy::handle_chat_completions_scoped(
        &paths,
        req,
        allowed_scopes.as_deref(),
    )
    .await
    .map_err(classify_proxy_error)?;

    let mut headers = axum::http::HeaderMap::new();
    for (name, val) in crate::bridge::proxy::extract_kv_cache_response_headers(&payload) {
        if let (Ok(hname), Ok(hval)) = (
            HeaderName::from_bytes(name.as_bytes()),
            HeaderValue::from_str(&val),
        ) {
            headers.insert(hname, hval);
        }
    }

    Ok((headers, Json(payload)))
}

async fn post_v1_embeddings(
    State(BrainState(paths)): State<BrainState>,
    Json(body): Json<Value>,
) -> Result<Json<Value>, ApiError> {
    let payload = run_blocking(move || {
        crate::bridge::proxy::handle_embeddings_request(&paths, body)
            .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("{err:#}"))))
    })
    .await?;
    Ok(Json(payload))
}

// --- Validation & Helper Functions ------------------------------------------

fn sanitize_error_message(raw: &str) -> String {
    let redacted = crate::redact::redact(raw);
    scrub_short_secret_tokens(&redacted)
}

fn scrub_short_secret_tokens(input: &str) -> String {
    const PREFIXES: &[&str] = &[
        "sk-live-",
        "sk-test-",
        "sk-proj-",
        "sk_live_",
        "sk_test_",
        "rk_live_",
        "rk_test_",
    ];
    let mut out = String::with_capacity(input.len());
    let mut rest = input;
    while !rest.is_empty() {
        let next_hit = PREFIXES
            .iter()
            .filter_map(|prefix| rest.find(prefix).map(|pos| (pos, *prefix)))
            .min_by_key(|(pos, _)| *pos);
        let Some((pos, prefix)) = next_hit else {
            out.push_str(rest);
            break;
        };
        out.push_str(&rest[..pos]);
        let after_prefix = &rest[pos + prefix.len()..];
        let token_tail_len = after_prefix
            .find(|c: char| !(c.is_ascii_alphanumeric() || matches!(c, '_' | '-')))
            .unwrap_or(after_prefix.len());
        if token_tail_len > 0 {
            out.push_str("[REDACTED]");
            rest = &after_prefix[token_tail_len..];
        } else {
            out.push_str(prefix);
            rest = after_prefix;
        }
    }
    out
}

fn internal_error(err: impl std::fmt::Display) -> ApiError {
    ApiError::internal(sanitize_error_message(&err.to_string()))
}

async fn run_blocking<F, T>(f: F) -> Result<T, ApiError>
where
    F: FnOnce() -> Result<T, ApiError> + Send + 'static,
    T: Send + 'static,
{
    tokio::task::spawn_blocking(f)
        .await
        .map_err(|err| internal_error(format!("worker task failed: {err}")))?
}

fn parse_optional_json<T>(body: &[u8]) -> Result<T, ApiError>
where
    T: serde::de::DeserializeOwned + Default,
{
    if body.iter().all(u8::is_ascii_whitespace) {
        return Ok(T::default());
    }
    serde_json::from_slice(body)
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("invalid JSON body: {err}"))))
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
        .map_err(|err| ApiError::bad_request(sanitize_error_message(&format!("invalid JSON body: {err}"))))
}

fn validate_no_nul(raw: &str, field: &str) -> Result<(), ApiError> {
    if raw.contains('\0') {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain null bytes"
        )));
    }
    Ok(())
}

fn validate_text_field(raw: &str, max_bytes: usize, field: &str) -> Result<(), ApiError> {
    validate_no_nul(raw, field)?;
    if raw
        .chars()
        .any(|c| c.is_control() && !matches!(c, '\n' | '\r' | '\t'))
    {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    if raw.len() > max_bytes {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {max_bytes} bytes"
        )));
    }
    Ok(())
}

fn validate_optional_text_field(
    raw: Option<&str>,
    max_bytes: usize,
    field: &str,
) -> Result<Option<String>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    validate_text_field(value, max_bytes, field)?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn validate_single_line_field(raw: &str, max_bytes: usize, field: &str) -> Result<(), ApiError> {
    validate_no_nul(raw, field)?;
    if raw.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    if raw.len() > max_bytes {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {max_bytes} bytes"
        )));
    }
    Ok(())
}

fn validate_optional_single_line_field(
    raw: Option<&str>,
    max_bytes: usize,
    field: &str,
) -> Result<Option<String>, ApiError> {
    let Some(value) = raw else {
        return Ok(None);
    };
    validate_single_line_field(value, max_bytes, field)?;
    let trimmed = value.trim();
    if trimmed.is_empty() {
        Ok(None)
    } else {
        Ok(Some(trimmed.to_string()))
    }
}

fn validate_optional_namespace_field(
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
    if value.len() > MAX_NAMESPACE_LEN * 4 {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_NAMESPACE_LEN} characters"
        )));
    }
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_NAMESPACE_LEN {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_NAMESPACE_LEN} characters"
        )));
    }
    Ok(Some(trimmed.to_string()))
}

fn validate_optional_namespace(raw: Option<&str>) -> Result<Option<String>, ApiError> {
    validate_optional_namespace_field(raw, "namespace")
}

fn validate_required_query(raw: &str, field: &str) -> Result<String, ApiError> {
    validate_text_field(raw, MAX_QUERY_LEN, field)?;
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    Ok(trimmed.to_string())
}

fn validate_optional_code_target(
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
    let trimmed = value.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_CODE_TARGET_LEN {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_CODE_TARGET_LEN} characters"
        )));
    }
    Ok(Some(trimmed.to_string()))
}

fn validate_optional_rfc3339(raw: Option<&str>, field: &str) -> Result<Option<String>, ApiError> {
    let Some(ts) = validate_optional_timestamp(raw, field)? else {
        return Ok(None);
    };
    if parse_rfc3339(&ts).is_none() {
        return Err(ApiError::bad_request(format!(
            "invalid {field} timestamp (expected RFC-3339)"
        )));
    }
    Ok(Some(ts))
}

fn validate_sync_bundle_import(bundle: &PortableSyncBundle) -> Result<(), ApiError> {
    validate_single_line_field(&bundle.bundle_id, MAX_ID_LEN, "bundle.bundle_id")?;
    validate_single_line_field(&bundle.created_at, MAX_TIMESTAMP_LEN, "bundle.created_at")?;
    validate_single_line_field(&bundle.source_node, MAX_SHORT_TEXT_LEN, "bundle.source_node")?;
    validate_single_line_field(&bundle.sha256, MAX_ID_LEN, "bundle.sha256")?;
    validate_optional_namespace_field(bundle.namespace_filter.as_deref(), "bundle.namespace_filter")?;
    validate_optional_rfc3339(bundle.since.as_deref(), "bundle.since")?;

    if bundle.memories.len() > MAX_SYNC_BUNDLE_MEMORIES {
        return Err(ApiError::bad_request(format!(
            "bundle.memories exceeds maximum of {MAX_SYNC_BUNDLE_MEMORIES} entries"
        )));
    }
    if bundle.blackboard.len() > MAX_SYNC_BUNDLE_BLACKBOARD {
        return Err(ApiError::bad_request(format!(
            "bundle.blackboard exceeds maximum of {MAX_SYNC_BUNDLE_BLACKBOARD} entries"
        )));
    }
    if bundle.skills.len() > MAX_SYNC_BUNDLE_SKILLS {
        return Err(ApiError::bad_request(format!(
            "bundle.skills exceeds maximum of {MAX_SYNC_BUNDLE_SKILLS} entries"
        )));
    }

    for mem in &bundle.memories {
        validate_single_line_field(&mem.id, MAX_ID_LEN, "bundle.memories[].id")?;
        validate_optional_namespace_field(Some(&mem.namespace), "bundle.memories[].namespace")?;
        validate_text_field(&mem.title, MAX_TITLE_LEN, "bundle.memories[].title")?;
        validate_text_field(&mem.content, MAX_CONTENT_LEN, "bundle.memories[].content")?;
    }
    for entry in &bundle.blackboard {
        validate_single_line_field(&entry.id, MAX_ID_LEN, "bundle.blackboard[].id")?;
        validate_optional_namespace_field(Some(&entry.scope), "bundle.blackboard[].scope")?;
        validate_text_field(&entry.title, MAX_TITLE_LEN, "bundle.blackboard[].title")?;
        validate_text_field(&entry.content, MAX_CONTENT_LEN, "bundle.blackboard[].content")?;
    }
    for skill in &bundle.skills {
        validate_single_line_field(&skill.id, MAX_ID_LEN, "bundle.skills[].id")?;
        validate_optional_namespace_field(Some(&skill.scope), "bundle.skills[].scope")?;
        validate_text_field(&skill.title, MAX_TITLE_LEN, "bundle.skills[].title")?;
    }
    Ok(())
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
    validate_text_field(&req.content, MAX_CONTENT_LEN, "content")?;
    if req.content.trim().is_empty() {
        return Err(ApiError::bad_request("content must not be empty"));
    }
    validate_optional_text_field(req.title.as_deref(), MAX_TITLE_LEN, "title")?;
    validate_optional_namespace(req.namespace.as_deref())?;
    validate_optional_single_line_field(
        req.source_agent.as_deref(),
        MAX_SHORT_TEXT_LEN,
        "source_agent",
    )?;
    validate_optional_single_line_field(
        req.source_ref.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "source_ref",
    )?;
    if let Some(supersedes) = req.supersedes.as_deref() {
        if !supersedes.trim().is_empty() {
            validate_id(supersedes, "supersedes")?;
        } else {
            validate_single_line_field(supersedes, MAX_ID_LEN, "supersedes")?;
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
    if req.tags.len() > MAX_TAGS {
        return Err(ApiError::bad_request(format!(
            "tags exceeds maximum of {MAX_TAGS} entries"
        )));
    }
    if req.metadata.len() > MAX_METADATA_ENTRIES {
        return Err(ApiError::bad_request(format!(
            "metadata exceeds maximum of {MAX_METADATA_ENTRIES} entries"
        )));
    }
    for tag in &req.tags {
        validate_single_line_field(tag, MAX_SHORT_TEXT_LEN, "tags")?;
    }
    for (k, v) in &req.metadata {
        validate_single_line_field(k, MAX_SHORT_TEXT_LEN, "metadata key")?;
        validate_text_field(v, MAX_QUERY_LEN, "metadata value")?;
    }
    Ok(())
}

fn validate_update_memory_request(patch: &UpdateMemoryRequest) -> Result<(), ApiError> {
    if let Some(content) = patch.content.as_deref() {
        validate_text_field(content, MAX_CONTENT_LEN, "content")?;
        if content.trim().is_empty() {
            return Err(ApiError::bad_request("content must not be empty"));
        }
    }
    validate_optional_text_field(patch.title.as_deref(), MAX_TITLE_LEN, "title")?;
    validate_optional_namespace(patch.namespace.as_deref())?;
    if patch.importance.is_some_and(|v| !v.is_finite()) {
        return Err(ApiError::bad_request("importance must be a finite number"));
    }
    if let Some(tags) = &patch.tags {
        if tags.len() > MAX_TAGS {
            return Err(ApiError::bad_request(format!(
                "tags exceeds maximum of {MAX_TAGS} entries"
            )));
        }
        for tag in tags {
            validate_single_line_field(tag, MAX_SHORT_TEXT_LEN, "tags")?;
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
    validate_text_field(&query.query, MAX_QUERY_LEN, "query")?;
    validate_optional_namespace(query.namespace.as_deref())?;
    validate_optional_single_line_field(
        query.source_agent.as_deref(),
        MAX_SHORT_TEXT_LEN,
        "source_agent",
    )?;
    if query.tags.len() > MAX_TAGS {
        return Err(ApiError::bad_request(format!(
            "tags exceeds maximum of {MAX_TAGS} entries"
        )));
    }
    for tag in &query.tags {
        validate_single_line_field(tag, MAX_SHORT_TEXT_LEN, "tags")?;
    }
    validate_top_k(query.top_k)?;
    validate_optional_timestamp(query.as_of.as_deref(), "as_of")?;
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
    validate_optional_namespace(Some(&cfg.namespace))?;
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
        if path.trim().chars().count() > MAX_EXPORT_DIR_LEN {
            return Err(ApiError::bad_request(format!(
                "paths entries exceed maximum length of {MAX_EXPORT_DIR_LEN} characters"
            )));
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
    validate_single_line_field(&cfg.provider, MAX_SHORT_TEXT_LEN, "provider")?;
    let provider = cfg.provider.trim();
    if !provider.eq_ignore_ascii_case("local_hash")
        && !provider.eq_ignore_ascii_case("openai_compat")
    {
        return Err(ApiError::bad_request(
            "provider must be either \"local_hash\" or \"openai_compat\"",
        ));
    }
    validate_optional_single_line_field(
        cfg.endpoint_url.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "endpoint_url",
    )?;
    validate_optional_single_line_field(cfg.model.as_deref(), MAX_SHORT_TEXT_LEN, "model")?;
    validate_optional_single_line_field(
        cfg.api_key_env.as_deref(),
        MAX_SHORT_TEXT_LEN,
        "api_key_env",
    )?;
    if let Some(raw_env) = cfg
        .api_key_env
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        crate::rag::vector::validate_api_key_env(raw_env)
            .map_err(|e| ApiError::bad_request(e.to_string()))?;
    }
    if let Some(raw_url) = cfg
        .endpoint_url
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        crate::rag::vector::validate_embedding_endpoint(
            raw_url,
            crate::rag::vector::allow_remote_embeddings_from_env(),
        )
        .map_err(|e| ApiError::bad_request(e.to_string()))?;
    }
    let max_dim = if provider.eq_ignore_ascii_case("openai_compat") {
        crate::rag::vector::MAX_OPENAI_COMPAT_DIM
    } else {
        MAX_EMBEDDING_DIM
    };
    if cfg.dim == 0 || cfg.dim > max_dim {
        return Err(ApiError::bad_request(format!(
            "dim must be between 1 and {max_dim} (got {})",
            cfg.dim
        )));
    }
    Ok(())
}

fn validate_rag_query(req: &RagQueryRequest) -> Result<(), ApiError> {
    validate_required_query(&req.query, "query")?;
    validate_top_k(req.top_k)?;
    validate_optional_namespace(req.namespace.as_deref())?;
    validate_optional_single_line_field(req.source.as_deref(), MAX_EXPORT_DIR_LEN, "source")?;
    validate_optional_timestamp(req.after.as_deref(), "after")?;
    validate_optional_timestamp(req.before.as_deref(), "before")?;
    if req.tags.len() > MAX_TAGS {
        return Err(ApiError::bad_request(format!(
            "tags exceeds maximum of {MAX_TAGS} entries"
        )));
    }
    for tag in &req.tags {
        validate_single_line_field(tag, MAX_SHORT_TEXT_LEN, "tags")?;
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
    validate_required_query(&req.query, "query")?;
    validate_single_line_field(&req.mode, MAX_SHORT_TEXT_LEN, "mode")?;
    validate_top_k(req.top_k)?;
    validate_max_hops(req.max_hops)?;
    validate_optional_namespace(req.namespace.as_deref())?;
    Ok(())
}

fn validate_dataset_export_config(cfg: &BrainDatasetExportConfig) -> Result<(), ApiError> {
    validate_optional_namespace(cfg.namespace.as_deref())?;
    validate_optional_single_line_field(
        cfg.output_dir.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "output_dir",
    )?;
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
            validate_required_query(&case.query, "cases[].query")?;
            if case.expected_doc_ids.len() > MAX_EVAL_ITEMS_PER_CASE {
                return Err(ApiError::bad_request(format!(
                    "cases[].expected_doc_ids exceeds maximum of {MAX_EVAL_ITEMS_PER_CASE} entries"
                )));
            }
            if case.expected_keywords.len() > MAX_EVAL_ITEMS_PER_CASE {
                return Err(ApiError::bad_request(format!(
                    "cases[].expected_keywords exceeds maximum of {MAX_EVAL_ITEMS_PER_CASE} entries"
                )));
            }
            for doc_id in &case.expected_doc_ids {
                validate_single_line_field(doc_id, MAX_EXPORT_DIR_LEN, "cases[].expected_doc_ids")?;
            }
            for kw in &case.expected_keywords {
                validate_single_line_field(kw, MAX_SHORT_TEXT_LEN, "cases[].expected_keywords")?;
            }
            validate_optional_text_field(
                case.reference_answer.as_deref(),
                MAX_CONTENT_LEN,
                "cases[].reference_answer",
            )?;
            validate_optional_text_field(
                case.candidate_answer.as_deref(),
                MAX_CONTENT_LEN,
                "cases[].candidate_answer",
            )?;
        }
    }
    Ok(())
}

fn validate_proxy_chat_request(req: &BrainProxyChatRequest) -> Result<(), ApiError> {
    validate_single_line_field(&req.model, MAX_SHORT_TEXT_LEN, "model")?;
    validate_optional_namespace(req.namespace.as_deref())?;
    validate_optional_single_line_field(
        req.upstream_base_url.as_deref(),
        MAX_EXPORT_DIR_LEN,
        "upstream_base_url",
    )?;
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
    if req.messages.len() > MAX_PROXY_MESSAGES {
        return Err(ApiError::bad_request(format!(
            "messages exceeds maximum of {MAX_PROXY_MESSAGES} entries"
        )));
    }
    for msg in &req.messages {
        validate_single_line_field(&msg.role, MAX_SHORT_TEXT_LEN, "messages[].role")?;
        validate_text_field(&msg.content, MAX_CONTENT_LEN, "messages[].content")?;
    }
    if req.temperature.is_some_and(|t| !t.is_finite()) {
        return Err(ApiError::bad_request("temperature must be a finite number"));
    }
    Ok(())
}

fn extract_allowed_scopes(auth: Option<&Extension<AuthContext>>) -> Option<Vec<String>> {
    auth.and_then(|Extension(ctx)| ctx.allowed_scopes().map(<[String]>::to_vec))
}

fn is_guest_or_read_only(auth: Option<&Extension<AuthContext>>) -> bool {
    matches!(auth, Some(Extension(AuthContext::Guest { .. })))
}

fn scope_allows_namespace(allowed_scopes: Option<&[String]>, namespace: &str) -> bool {
    let Some(scopes) = allowed_scopes else {
        return true;
    };
    let ns = namespace.trim();
    if ns.is_empty() {
        return false;
    }
    scopes.iter().any(|scope| {
        let trimmed = scope.trim();
        !trimmed.is_empty() && trimmed.eq_ignore_ascii_case(ns)
    })
}

fn dedup_scopes(scopes: &[String]) -> Vec<String> {
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for raw in scopes {
        let trimmed = raw.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_ascii_lowercase()) {
            out.push(trimmed.to_string());
        }
    }
    out
}

fn verify_existing_memory_scope(
    paths: &StorePaths,
    memory_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<(), ApiError> {
    let Some(scopes) = allowed_scopes else {
        return Ok(());
    };
    let items = crate::brain::load_all_memories(paths).map_err(internal_error)?;
    let Some(existing) = items.iter().find(|item| item.id == memory_id) else {
        return Err(ApiError::not_found("memory not found"));
    };
    if !scope_allows_namespace(Some(scopes), &existing.namespace) {
        return Err(ApiError::forbidden(
            "Forbidden scope: memory is outside allowed token scopes",
        ));
    }
    Ok(())
}

fn load_graph_snapshot_for_read(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
    no_disk_write: bool,
) -> Result<KnowledgeGraphSnapshot, ApiError> {
    let snapshot = if no_disk_write {
        match crate::graphrag::graph::load_graph(paths).map_err(internal_error)? {
            Some(existing) => existing,
            None => {
                let docs = crate::brain::load_documents(paths).map_err(internal_error)?;
                let chunks = crate::brain::load_chunks(paths).map_err(internal_error)?;
                let mut built = crate::graphrag::graph::build_graph_snapshot(&docs, &chunks);
                crate::graphrag::community::build_hierarchical_communities(&mut built, 20);
                built
            }
        }
    } else {
        crate::graphrag::load_or_build_graph(paths).map_err(internal_error)?
    };

    let Some(scopes) = allowed_scopes else {
        return Ok(snapshot);
    };
    let chunks = crate::brain::load_chunks(paths).map_err(internal_error)?;
    Ok(crate::graphrag::search::filter_snapshot_by_scopes(
        &snapshot, &chunks, scopes,
    ))
}

fn persisted_rag_indexes_ready(paths: &StorePaths) -> bool {
    crate::rag::rag_stats_path(paths).exists()
        && crate::rag::bm25::Bm25Index::load(paths)
            .ok()
            .flatten()
            .is_some_and(|b| b.doc_count() > 0)
        && crate::rag::vector::VectorIndex::load(paths)
            .ok()
            .flatten()
            .is_some_and(|v| !v.is_empty())
}

fn query_graph_in_memory_scoped(
    paths: &StorePaths,
    snapshot: &KnowledgeGraphSnapshot,
    chunks: &[BrainChunk],
    req: &GraphQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<GraphQueryResponse, ApiError> {
    let mode_norm = req.mode.trim().to_ascii_lowercase().replace('-', "_");
    let is_local_or_global = matches!(
        mode_norm.as_str(),
        "local" | "graph_local" | "global" | "graph_global"
    );
    if is_local_or_global || persisted_rag_indexes_ready(paths) {
        return crate::graphrag::search::query_graph_scoped(
            paths,
            snapshot,
            chunks,
            req,
            allowed_scopes,
        )
        .map_err(classify_scoped_error);
    }

    let effective_scopes: Option<Vec<String>> = match allowed_scopes {
        Some(scopes) => {
            if let Some(req_ns) = req
                .namespace
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                if !scope_allows_namespace(Some(scopes), req_ns) {
                    return Err(ApiError::forbidden(
                        "Forbidden scope: requested namespace is outside allowed token scopes",
                    ));
                }
                Some(vec![req_ns.to_string()])
            } else {
                Some(scopes.to_vec())
            }
        }
        None => None,
    };

    let (scoped_snapshot, scoped_chunks): (KnowledgeGraphSnapshot, Vec<BrainChunk>) =
        if let Some(ref scopes) = effective_scopes {
            let snap = crate::graphrag::search::filter_snapshot_by_scopes(snapshot, chunks, scopes);
            let ch: Vec<BrainChunk> = chunks
                .iter()
                .filter(|c| crate::rag::retriever::chunk_allowed_in_scopes(c, scopes))
                .cloned()
                .collect();
            (snap, ch)
        } else {
            (snapshot.clone(), chunks.to_vec())
        };

    let mut resp =
        crate::graphrag::search::query_graph_local(&scoped_snapshot, &scoped_chunks, req);
    resp.mode = "hybrid".to_string();

    if !scoped_chunks.is_empty() && req.top_k > 0 {
        let bm25 = crate::rag::bm25::Bm25Index::build(&scoped_chunks);
        let vectors = crate::rag::vector::VectorIndex::build_local(
            &scoped_chunks,
            DEFAULT_LOCAL_EMBEDDING_DIM,
        );
        let rag_req = RagQueryRequest {
            query: req.query.clone(),
            mode: RetrievalMode::Hybrid,
            top_k: req.top_k,
            namespace: req.namespace.clone(),
            max_context_tokens: req.max_context_tokens,
            ..RagQueryRequest::default()
        };
        if let Ok(rag_resp) = crate::rag::retriever::retrieve_scoped(
            &rag_req,
            &scoped_chunks,
            &bm25,
            &vectors,
            effective_scopes.as_deref(),
        ) {
            let mut seen: std::collections::HashSet<String> = resp
                .supporting_chunks
                .iter()
                .map(|h| h.chunk.id.clone())
                .collect();
            for hit in rag_resp.hits {
                if seen.insert(hit.chunk.id.clone()) {
                    resp.supporting_chunks.push(hit);
                }
            }
            resp.supporting_chunks.truncate(req.top_k);
            for (idx, hit) in resp.supporting_chunks.iter_mut().enumerate() {
                hit.rank = idx + 1;
                hit.citation_id = format!("[{}]", idx + 1);
            }
        }
    }
    Ok(resp)
}

fn query_rag_in_memory_scoped(
    paths: &StorePaths,
    req: &RagQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<RagQueryResponse, ApiError> {
    if let (Some(scopes), Some(req_ns)) = (
        allowed_scopes,
        req.namespace
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty()),
    ) {
        if !scope_allows_namespace(Some(scopes), req_ns) {
            return Err(ApiError::forbidden(
                "Forbidden scope: requested namespace is outside allowed token scopes",
            ));
        }
    }

    let chunks = crate::brain::load_chunks(paths).map_err(internal_error)?;

    let graph_mode = match req.mode {
        RetrievalMode::GraphLocal => Some("local"),
        RetrievalMode::GraphGlobal => Some("global"),
        RetrievalMode::GraphHybrid => Some("hybrid"),
        RetrievalMode::Bm25 | RetrievalMode::Vector | RetrievalMode::Hybrid => None,
    };

    if let Some(mode_str) = graph_mode {
        let snapshot = if chunks.is_empty() {
            crate::graphrag::graph::load_graph(paths)
                .map_err(internal_error)?
                .unwrap_or_default()
        } else {
            load_graph_snapshot_for_read(paths, None, true)?
        };
        let graph_req = GraphQueryRequest {
            query: req.query.clone(),
            mode: mode_str.to_string(),
            top_k: req.top_k,
            namespace: req.namespace.clone(),
            max_context_tokens: req.max_context_tokens,
            ..GraphQueryRequest::default()
        };
        let graph_resp =
            query_graph_in_memory_scoped(paths, &snapshot, &chunks, &graph_req, allowed_scopes)?;
        let hits = match allowed_scopes {
            Some(scopes) => graph_resp
                .supporting_chunks
                .into_iter()
                .filter(|hit| crate::rag::retriever::chunk_allowed_in_scopes(&hit.chunk, scopes))
                .collect(),
            None => graph_resp.supporting_chunks,
        };
        let total_candidates = hits.len();
        let calibration = Some(crate::rag::retriever::calibrate_retrieval_evidence(
            &req.query, &hits,
        ));
        return Ok(RagQueryResponse {
            query: req.query.clone(),
            mode: req.mode,
            hits,
            packed_context: graph_resp.packed_context,
            total_candidates,
            elapsed_ms: graph_resp.elapsed_ms,
            calibration,
        });
    }

    let scoped_chunks: Vec<BrainChunk> = match allowed_scopes {
        Some(scopes) => chunks
            .iter()
            .filter(|c| crate::rag::retriever::chunk_allowed_in_scopes(c, scopes))
            .cloned()
            .collect(),
        None => chunks.clone(),
    };

    if scoped_chunks.is_empty() {
        let bm25 = crate::rag::bm25::Bm25Index::default();
        let vectors = crate::rag::vector::VectorIndex::default();
        return crate::rag::retriever::retrieve_scoped(
            req,
            &chunks,
            &bm25,
            &vectors,
            allowed_scopes,
        )
        .map_err(classify_scoped_error);
    }

    let bm25 = match crate::rag::bm25::Bm25Index::load(paths).map_err(internal_error)? {
        Some(idx) if idx.doc_count() > 0 => idx,
        _ => crate::rag::bm25::Bm25Index::build(&scoped_chunks),
    };
    let vectors = match crate::rag::vector::VectorIndex::load(paths).map_err(internal_error)? {
        Some(idx) if !idx.is_empty() => idx,
        Some(idx) if idx.is_openai_compat() => idx,
        _ => crate::rag::vector::VectorIndex::build_local(
            &scoped_chunks,
            DEFAULT_LOCAL_EMBEDDING_DIM,
        ),
    };

    let query_vec =
        crate::rag::vector::resolve_query_vector(paths, &vectors, &req.query, req.mode)
            .map_err(internal_error)?;
    crate::rag::retriever::retrieve_scoped_with_query_vector(
        req,
        &chunks,
        &bm25,
        &vectors,
        query_vec.as_deref(),
        allowed_scopes,
    )
    .map_err(classify_scoped_error)
}

fn build_scoped_brain_readiness(overview: &crate::brain::types::BrainOverview) -> Value {
    let status_for = |have: usize, target: usize, needs_prep: bool| -> &'static str {
        if have == 0 {
            "missing"
        } else if have >= target {
            if needs_prep {
                "prep"
            } else {
                "ready"
            }
        } else {
            "more"
        }
    };

    let rag_have = overview.chunks_count.max(overview.documents_count);
    let rag_status = status_for(rag_have, 100, overview.rag_indexed_chunks == 0);

    let graph_have = overview.graph_entities + overview.graph_edges;
    let graph_status = status_for(
        graph_have,
        60,
        overview.graph_edges == 0 || overview.graph_communities == 0,
    );

    let triplet_have = overview.chunks_count;
    let triplet_status = status_for(
        triplet_have,
        200,
        overview.chunks_count == 0 || overview.documents_count < 2,
    );

    let memory_have = overview.memories_count;
    let memory_status = status_for(memory_have, 50, false);

    let mcp_have = overview.connected_sources.len();
    let has_activity =
        overview.memories_count > 0 || overview.documents_count > 0 || overview.chunks_count > 0;
    let mcp_status = if mcp_have == 0 && has_activity {
        "prep"
    } else {
        status_for(mcp_have, 2, overview.rag_indexed_chunks == 0)
    };

    let statuses = [
        rag_status,
        graph_status,
        triplet_status,
        memory_status,
        mcp_status,
    ];
    let ready_count = statuses.iter().filter(|&&s| s == "ready").count();
    let prep_count = statuses.iter().filter(|&&s| s == "prep").count();
    let more_count = statuses.iter().filter(|&&s| s == "more").count();
    let missing_count = statuses.iter().filter(|&&s| s == "missing").count();
    let total = statuses.len();
    let overall_status = if ready_count == total {
        "ready"
    } else if missing_count == total {
        "missing"
    } else if ready_count > 0 || prep_count > 0 {
        "prep"
    } else {
        "more"
    };

    json!({
        "summary": {
            "ready_count": ready_count,
            "prep_count": prep_count,
            "more_count": more_count,
            "missing_count": missing_count,
            "total": total,
            "overall_status": overall_status,
            "overview": overview,
            "store_sessions": 0,
            "store_messages": 0,
            "store_pairs": 0,
            "restricted": true,
        },
        "recommendations": [
            { "id": "rag_sft", "have": rag_have, "target": 100, "status": rag_status },
            { "id": "graph_sft", "have": graph_have, "target": 60, "status": graph_status },
            { "id": "embedding_triplets", "have": triplet_have, "target": 200, "status": triplet_status },
            { "id": "memory_sft", "have": memory_have, "target": 50, "status": memory_status },
            { "id": "mcp_hub", "have": mcp_have, "target": 2, "status": mcp_status },
        ],
    })
}

fn require_admin_auth(auth: Option<&Extension<AuthContext>>) -> Result<(), ApiError> {
    match auth {
        None | Some(Extension(AuthContext::LocalOpen | AuthContext::Master)) => Ok(()),
        Some(Extension(AuthContext::Guest { .. })) => Err(ApiError::forbidden(
            "Forbidden: this endpoint requires local or master admin authorization",
        )),
    }
}

fn require_write_auth(auth: Option<&Extension<AuthContext>>) -> Result<(), ApiError> {
    match auth {
        Some(Extension(ctx @ AuthContext::Guest { .. })) if !ctx.can_write() => {
            Err(ApiError::forbidden(
                "Forbidden: read-only guest tokens cannot modify this resource",
            ))
        }
        _ => Ok(()),
    }
}

fn require_guest_scope_access(
    auth: Option<&Extension<AuthContext>>,
    scope: Option<&str>,
) -> Result<(), ApiError> {
    let (Some(Extension(ctx @ AuthContext::Guest { .. })), Some(target_scope)) = (auth, scope)
    else {
        return Ok(());
    };
    if !ctx.can_access_scope(target_scope) {
        return Err(ApiError::forbidden(
            "Forbidden scope: requested scope is outside allowed token scopes",
        ));
    }
    Ok(())
}

fn is_valid_bitemporal_timestamp(ts: &str) -> bool {
    parse_rfc3339(ts).is_some() || NaiveDate::parse_from_str(ts, "%Y-%m-%d").is_ok()
}

fn validate_optional_bitemporal_timestamp(
    raw: Option<&str>,
    field: &str,
) -> Result<Option<String>, ApiError> {
    let Some(ts) = validate_optional_timestamp(raw, field)? else {
        return Ok(None);
    };
    if !is_valid_bitemporal_timestamp(&ts) {
        return Err(ApiError::bad_request(format!(
            "invalid {field} date/timestamp (expected RFC-3339 or YYYY-MM-DD)"
        )));
    }
    Ok(Some(ts))
}

fn validate_required_bitemporal_timestamp(raw: &str, field: &str) -> Result<String, ApiError> {
    let Some(ts) = validate_optional_bitemporal_timestamp(Some(raw), field)? else {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    };
    Ok(ts)
}

fn classify_bitemporal_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) {
        ApiError::forbidden(msg)
    } else if lower.contains("invalid")
        || lower.contains("rfc3339")
        || lower.contains("rfc-3339")
        || lower.contains("timestamp")
        || lower.contains("as_of")
        || lower.contains("date")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_consolidate_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) {
        ApiError::forbidden(msg)
    } else if lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("out of range")
        || lower.contains("exceeds maximum")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn is_forbidden_scope_error(lower: &str) -> bool {
    lower.contains("forbidden scope")
        || lower.contains("outside allowed")
        || lower.contains("not permitted by token")
        || lower.contains("outside token allowlist")
}

fn classify_scoped_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) {
        ApiError::forbidden(msg)
    } else if lower.contains("invalid scope") || lower.contains("token scope") {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_workspace_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) || lower.contains("forbidden") {
        ApiError::forbidden(msg)
    } else if lower.contains("not found")
        || lower.contains("no matching active task")
        || lower.contains("no suspended task available")
    {
        ApiError::not_found(msg)
    } else if lower.contains("must not")
        || lower.contains("cannot be its own parent")
        || lower.contains("cycle detected")
        || lower.contains("nesting depth exceeds")
        || lower.contains("exceeds maximum")
        || lower.contains("has expired")
        || lower.contains("at least one filter")
        || lower.contains("invalid")
        || lower.contains("out of range")
        || lower.contains("overflow")
        || lower.contains("nul")
        || lower.contains("empty")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_hippo_query_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) || lower.contains("forbidden") {
        ApiError::forbidden(msg)
    } else if lower.contains("must not")
        || lower.contains("exceeds maximum")
        || lower.contains("invalid")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("empty")
        || lower.contains("scope")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_sync_bundle_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) || lower.contains("forbidden") {
        ApiError::forbidden(msg)
    } else if lower.contains("sha256 mismatch")
        || lower.contains("sha-256 mismatch")
        || lower.contains("checksum")
        || lower.contains("digest")
        || lower.contains("integrity")
        || lower.contains("tamper")
        || lower.contains("unsupported schema")
        || lower.contains("unsupported version")
        || lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("exceeds maximum")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("control characters")
        || lower.contains("empty")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_budget_pack_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) || lower.contains("forbidden") {
        ApiError::forbidden(msg)
    } else if lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("exceeds maximum")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("control characters")
        || lower.contains("empty")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_verify_answer_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower)
        || lower.contains("forbidden")
        || lower.contains("not allowed")
        || lower.contains("unauthorized scope")
    {
        ApiError::forbidden(msg)
    } else if lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("exceeds maximum")
        || lower.contains("too long")
        || lower.contains("too many")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("control characters")
        || lower.contains("empty")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_workflows_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower)
        || lower.contains("forbidden")
        || lower.contains("not allowed")
        || lower.contains("unauthorized scope")
    {
        ApiError::forbidden(msg)
    } else if lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("exceeds maximum")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("control characters")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_flywheel_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) {
        ApiError::forbidden(msg)
    } else if lower.contains("must not")
        || lower.contains("invalid")
        || lower.contains("exceeds maximum")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("control characters")
        || lower.contains("empty")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_watch_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if lower.contains("must not")
        || lower.contains("exceeds maximum")
        || lower.contains("nul")
        || lower.contains("control characters")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_blackboard_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower) {
        ApiError::forbidden(msg)
    } else if lower.contains("not found") {
        ApiError::not_found(msg)
    } else if lower.contains("must not")
        || lower.contains("exceeds maximum")
        || lower.contains("invalid scope")
        || lower.contains("out of range")
        || lower.contains("overflows")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn classify_path_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if lower.contains("must not be empty")
        || lower.contains("must be non-empty")
        || lower.contains("nul byte")
        || lower.contains("control characters")
        || lower.contains("path traversal")
        || lower.contains("not valid utf-8")
        || lower.contains("does not exist")
        || lower.contains("not a directory")
        || lower.contains("refusing to ingest")
        || lower.contains("refusing to export")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(msg)
    }
}

fn validate_fs_path(raw: &str, field: &str) -> Result<String, ApiError> {
    validate_no_nul(raw, field)?;
    if raw.chars().any(char::is_control) {
        return Err(ApiError::bad_request(format!(
            "{field} must not contain control characters"
        )));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Err(ApiError::bad_request(format!("{field} must not be empty")));
    }
    if trimmed.chars().count() > MAX_EXPORT_DIR_LEN {
        return Err(ApiError::bad_request(format!(
            "{field} exceeds maximum length of {MAX_EXPORT_DIR_LEN} characters"
        )));
    }
    Ok(trimmed.to_string())
}

fn validate_export_out_dir(raw: &str) -> Result<String, ApiError> {
    let clean = validate_fs_path(raw, "out_dir")?;
    if std::path::Path::new(&clean)
        .components()
        .any(|c| c == std::path::Component::ParentDir)
        || clean.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(ApiError::bad_request(
            "out_dir must not contain parent-directory traversal ('..')",
        ));
    }
    Ok(clean)
}

fn validate_optional_repo_dir(
    raw: Option<&str>,
) -> Result<Option<std::path::PathBuf>, ApiError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    validate_no_nul(raw, "repo_dir")?;
    if raw.chars().any(char::is_control) {
        return Err(ApiError::bad_request(
            "repo_dir must not contain control characters",
        ));
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_EXPORT_DIR_LEN {
        return Err(ApiError::bad_request(format!(
            "repo_dir exceeds maximum length of {MAX_EXPORT_DIR_LEN} characters"
        )));
    }
    if std::path::Path::new(trimmed)
        .components()
        .any(|c| c == std::path::Component::ParentDir)
        || trimmed.split(['/', '\\']).any(|segment| segment == "..")
    {
        return Err(ApiError::bad_request(
            "repo_dir must not contain parent-directory traversal ('..')",
        ));
    }
    Ok(Some(std::path::PathBuf::from(trimmed)))
}

fn validate_brain_start_request(req: &BrainStartRequest) -> Result<(), ApiError> {
    validate_optional_text_field(req.task.as_deref(), MAX_QUERY_LEN, "task")?;
    validate_optional_namespace_field(req.scope.as_deref(), "scope")?;
    validate_optional_single_line_field(req.lang.as_deref(), MAX_SHORT_TEXT_LEN, "lang")?;
    if let Some(scopes) = &req.allowed_scopes {
        if scopes.len() > MAX_GUEST_SCOPES {
            return Err(ApiError::bad_request(format!(
                "allowed_scopes exceeds maximum of {MAX_GUEST_SCOPES} entries"
            )));
        }
        for scope in scopes {
            validate_optional_namespace_field(Some(scope), "allowed_scopes")?;
        }
    }
    if let Some(max_rules) = req.max_rules {
        validate_limit(max_rules)?;
    }
    Ok(())
}

fn is_known_unix_root_prefix(token: &str) -> bool {
    const PREFIXES: &[&str] = &[
        "/Users/",
        "/home/",
        "/tmp/",
        "/var/",
        "/private/",
        "/Volumes/",
        "/etc/",
        "/opt/",
        "/usr/",
        "/root/",
        "/mnt/",
        "/srv/",
        "/proc/",
        "/sys/",
        "/dev/",
        "/Library/",
        "/Applications/",
        "/bin/",
        "/sbin/",
    ];
    PREFIXES.iter().any(|p| token.starts_with(p))
        || matches!(
            token,
            "/Users"
                | "/home"
                | "/tmp"
                | "/var"
                | "/private"
                | "/Volumes"
                | "/etc"
                | "/opt"
                | "/usr"
                | "/root"
                | "/mnt"
                | "/srv"
                | "/proc"
                | "/sys"
                | "/dev"
                | "/Library"
                | "/Applications"
        )
}

fn looks_like_host_path(token: &str) -> bool {
    if token.is_empty() {
        return false;
    }
    if token.starts_with("~/") || token.starts_with("file://") {
        return true;
    }
    if token.starts_with("\\\\") && token.len() > 2 {
        return true;
    }
    let bytes = token.as_bytes();
    if bytes.len() >= 3
        && bytes[0].is_ascii_alphabetic()
        && bytes[1] == b':'
        && (bytes[2] == b'\\' || bytes[2] == b'/')
    {
        return true;
    }
    if token.starts_with('/') && !token.starts_with("//") {
        if token.starts_with("/api/")
            || token.starts_with("/v1/")
            || token == "/mcp"
            || token.starts_with("/mcp/")
        {
            return false;
        }
        if is_known_unix_root_prefix(token) {
            return true;
        }
        let segments = token.split('/').filter(|s| !s.is_empty()).count();
        return segments >= 2;
    }
    false
}

fn strip_host_paths(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut idx = 0usize;
    let bytes = input.as_bytes();

    while idx < input.len() {
        let rest = &input[idx..];
        let ch = rest.chars().next().unwrap();

        if matches!(ch, '\'' | '"' | '`') {
            let quote = ch;
            let inner_start = idx + quote.len_utf8();
            if let Some(rel_end) = input[inner_start..].find(quote) {
                let inner = &input[inner_start..inner_start + rel_end];
                if !inner.contains('\n') && !inner.contains('\r') && looks_like_host_path(inner) {
                    out.push(quote);
                    out.push_str("[PATH]");
                    out.push(quote);
                    idx = inner_start + rel_end + quote.len_utf8();
                    continue;
                }
            }
            out.push(quote);
            idx += quote.len_utf8();
            continue;
        }

        let at_boundary = idx == 0
            || matches!(
                bytes[idx - 1],
                b' ' | b'\t'
                    | b'\n'
                    | b'\r'
                    | b'('
                    | b'['
                    | b'{'
                    | b':'
                    | b'='
                    | b','
                    | b';'
                    | b'\''
                    | b'"'
                    | b'`'
            );

        if at_boundary {
            let token_end = rest
                .find(|c: char| {
                    c.is_whitespace()
                        || matches!(c, '\'' | '"' | '`' | ')' | ']' | '}' | ';' | ',')
                })
                .map_or(input.len(), |rel| idx + rel);
            let raw_token = &input[idx..token_end];
            let trimmed_token = raw_token.trim_end_matches([':', '.']);
            if looks_like_host_path(trimmed_token) {
                out.push_str("[PATH]");
                out.push_str(&raw_token[trimmed_token.len()..]);
                idx = token_end;
                continue;
            }
        }

        out.push(ch);
        idx += ch.len_utf8();
    }

    out
}

fn classify_proxy_error(err: anyhow::Error) -> ApiError {
    let msg = sanitize_error_message(&format!("{err:#}"));
    let lower = msg.to_ascii_lowercase();
    if is_forbidden_scope_error(&lower)
        || lower.contains("forbidden")
        || lower.contains("scope")
    {
        ApiError::forbidden(msg)
    } else if lower.contains("upstream base url")
        || lower.contains("upstream url")
        || lower.contains("no non-empty user message")
        || lower.contains("must contain at least one message")
        || lower.contains("must not")
        || lower.contains("exceeds")
        || lower.contains("invalid")
        || lower.contains("out of range")
        || lower.contains("nul")
        || lower.contains("empty")
    {
        ApiError::bad_request(msg)
    } else {
        ApiError::internal(strip_host_paths(&msg))
    }
}

fn parse_entity_type(raw: &str) -> Result<Option<EntityType>, ApiError> {
    validate_single_line_field(raw, MAX_SHORT_TEXT_LEN, "entity_type")?;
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
            return Err(ApiError::bad_request("unsupported entity_type"));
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
    let detected_clients = crate::install::detect_all_mcp_clients(None, None);

    json!({
        "port": port,
        "binary": exe_path,
        "http_endpoint": http_url,
        "openai_proxy_base_url": openai_proxy_url,
        "clients": clients,
        "detected_clients": detected_clients,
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
            ..Default::default()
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
            State(state.clone()), None,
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
            State(state.clone()), None,
            Path(created.id.clone()),
            Json(PinMemoryRequest { pinned: true }),
        )
        .await
        .unwrap();
        assert!(pinned.pinned);

        let missing_pin = post_pin_memory(
            State(state.clone()), None,
            Path("mem-does-not-exist".to_string()),
            Json(PinMemoryRequest { pinned: true }),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_pin.status, StatusCode::NOT_FOUND);

        let Json(deleted) = delete_memory(
            State(state.clone()),
            None,
            Path(created.id.clone()),
            axum::extract::Query(DeleteMemoryQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(deleted["deleted"], true);
        assert_eq!(deleted["id"], created.id);

        let missing_delete = delete_memory(
            State(state),
            None,
            Path(created.id),
            axum::extract::Query(DeleteMemoryQuery::default()),
        )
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
            State(state.clone()), None,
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
            State(state.clone()), None,
            Json(RememberRequest {
                content: "Hybrid RAG retrieval uses BM25F and vector cosine similarity with RRF fusion.".to_string(),
                namespace: Some("arch".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        // 1. GET /api/brain/memory-stats
        let Json(stats_payload) = get_memory_stats(State(state.clone()), None).await.unwrap();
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
            State(state.clone()), None,
            Bytes::from_static(br#"{"max_examples_per_format":999999}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_export.status, StatusCode::BAD_REQUEST);

        let Json(export_payload) = post_bridge_export_all(
            State(state.clone()), None,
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
            State(state.clone()), None,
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
            None,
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
            State(state.clone()), None,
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
            State(state.clone()), None,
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
            State(state.clone()), None,
            Query(MemoryConflictsQuery {
                namespace: None,
                threshold: Some(1.5),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_threshold.status, StatusCode::BAD_REQUEST);

        let Json(conflicts_payload) = get_brain_conflicts(
            State(state.clone()), None,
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
            State(state.clone()), None,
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
        let Json(backup_payload) = post_brain_backup(State(state), None).await.unwrap();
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
            State(state.clone()), None,
            Query(GraphBridgesQuery { limit: Some(0) }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_limit.status, StatusCode::BAD_REQUEST);

        let Json(bridges_payload) = get_graph_bridges(
            State(state.clone()), None,
            Query(GraphBridgesQuery { limit: Some(5) }),
        )
        .await
        .unwrap();
        let bridges = bridges_payload["bridges"].as_array().expect("bridges array");
        assert!(!bridges.is_empty());
        assert!(bridges.iter().any(|b| b["entity_id"] == "e2"));

        // 2. GET /api/graph/temporal
        let bad_nodes = get_graph_temporal(
            State(state.clone()), None,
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
            None,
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
        let Json(empty_health) = get_rag_health(State(state.clone()), None).await.unwrap();
        assert_eq!(empty_health["bm25_loaded"], false);
        assert_eq!(empty_health["vector_loaded"], false);
        assert!(empty_health["stats"].is_null());
        assert_eq!(empty_health["vector_health"]["count"], 0);

        let _ = post_remember(
            State(state.clone()), None,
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
            State(state.clone()), None,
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
        let Json(health_before) = get_rag_health(State(state.clone()), None).await.unwrap();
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
            State(state.clone()), None,
            Json(RememberRequest {
                content: "Incremental upsert indexes quantumfluxwidget memories immediately."
                    .to_string(),
                namespace: Some("work".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let Json(health_after) = get_rag_health(State(state.clone()), None).await.unwrap();
        assert_eq!(health_after["bm25_doc_count"], docs_before + 1);
        assert_eq!(health_after["vector_health"]["count"], vecs_before + 1);

        // 3. POST /api/bridge/export-mcp-sft
        let bad_mcp_sft = post_bridge_export_mcp_sft(
            State(state.clone()), None,
            Bytes::from_static(br#"{"max_examples":999999}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_mcp_sft.status, StatusCode::BAD_REQUEST);

        let Json(mcp_sft) = post_bridge_export_mcp_sft(
            State(state.clone()), None,
            Bytes::from_static(br#"{"namespace":"work","max_examples":20}"#),
        )
        .await
        .unwrap();
        assert_eq!(mcp_sft.recommended_paradigm, "tool_calling");
        assert!(std::path::Path::new(&mcp_sft.train_path).is_file());

        // 4. POST /api/bridge/compare-modes
        let bad_compare = post_bridge_compare_modes(
            State(state.clone()), None,
            Bytes::from_static(br#"{"top_k":0}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_compare.status, StatusCode::BAD_REQUEST);

        let Json(compare_payload) = post_bridge_compare_modes(
            State(state),
            None,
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
            State(state.clone()), None,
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
            None,
            Path(created.id.clone()),
            axum::extract::Query(PatchMemoryQuery::default()),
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
            None,
            Path("mem-does-not-exist".to_string()),
            axum::extract::Query(PatchMemoryQuery::default()),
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
            None,
            Path(created.id.clone()),
            axum::extract::Query(PatchMemoryQuery::default()),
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
        let Json(deleted) = delete_memory(
            State(state),
            None,
            Path(created.id),
            axum::extract::Query(DeleteMemoryQuery::default()),
        )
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

        let Json(empty_readiness) = get_brain_readiness(State(state.clone()), None).await.unwrap();
        assert_eq!(empty_readiness["summary"]["total"], 5);
        assert_eq!(empty_readiness["summary"]["overall_status"], "missing");
        let recs = empty_readiness["recommendations"]
            .as_array()
            .expect("recommendations array");
        assert_eq!(recs.len(), 5);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                content: "Always run cargo clippy before merging.".to_string(),
                namespace: Some("dev".to_string()),
                pinned: true,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let Json(after_readiness) = get_brain_readiness(State(state), None).await.unwrap();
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
            State(state.clone()), None,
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
            State(state.clone()), None,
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
            State(state.clone()), None,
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
            None,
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
            State(state.clone()), None,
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
            State(state.clone()), None,
            Query(RagSuggestQuery {
                prefix: "quant".to_string(),
                limit: Some(0),
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_limit.status, StatusCode::BAD_REQUEST);

        let _ = post_remember(
            State(state.clone()), None,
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
            State(state.clone()), None,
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
        let err_too_many = post_ingest(State(state.clone()), None, Bytes::from(too_many_paths_body))
            .await
            .unwrap_err();
        assert_eq!(err_too_many.status, StatusCode::BAD_REQUEST);

        let ctrl_path_body = serde_json::to_vec(&json!({
            "paths": ["/tmp/bad\npath"],
        }))
        .unwrap();
        let err_ctrl_path = post_ingest(State(state.clone()), None, Bytes::from(ctrl_path_body))
            .await
            .unwrap_err();
        assert_eq!(err_ctrl_path.status, StatusCode::BAD_REQUEST);

        let nul_path_body = serde_json::to_vec(&json!({
            "paths": ["/tmp/bad\0path"],
        }))
        .unwrap();
        let err_nul_path = post_ingest(State(state.clone()), None, Bytes::from(nul_path_body))
            .await
            .unwrap_err();
        assert_eq!(err_nul_path.status, StatusCode::BAD_REQUEST);

        let err_too_long_after = get_graph_temporal(
            State(state.clone()), None,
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
            State(state.clone()), None,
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
            None,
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

    fn guest_auth(scopes: &[&str], permission: TokenPermission) -> Option<Extension<AuthContext>> {
        Some(Extension(AuthContext::Guest {
            token_id: "tok-test-guest".to_string(),
            label: "guest-test".to_string(),
            scopes: scopes.iter().map(|s| (*s).to_string()).collect(),
            permission,
        }))
    }

    #[tokio::test]
    async fn test_round3_brain_start_handler_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Rule".to_string()),
                content: "Always keep alpha deployments reproducible.".to_string(),
                kind: Some(crate::brain::types::MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                pinned: true,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Secret Rule".to_string()),
                content: "Always rotate beta staging credentials weekly.".to_string(),
                kind: Some(crate::brain::types::MemoryKind::Decision),
                namespace: Some("beta".to_string()),
                pinned: true,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        // Unrestricted local call sees standing rules across scopes.
        let Json(local_briefing) = post_brain_start(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();
        assert_eq!(local_briefing.standing_rules.len(), 2);

        // Guest scoped to "alpha" only sees "alpha", even if attempting to smuggle allowed_scopes=["beta"].
        let alpha_guest = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let smuggled_body = Bytes::from_static(br#"{"allowed_scopes":["beta"]}"#);
        let Json(guest_briefing) =
            post_brain_start(State(state.clone()), alpha_guest.clone(), smuggled_body)
                .await
                .unwrap();
        assert_eq!(guest_briefing.scope, "alpha");
        assert_eq!(guest_briefing.standing_rules.len(), 1);
        assert_eq!(guest_briefing.standing_rules[0].namespace, "alpha");

        // Guest explicitly requesting disallowed scope "beta" gets 403 Forbidden.
        let forbidden = post_brain_start(
            State(state),
            alpha_guest,
            Bytes::from_static(br#"{"scope":"beta"}"#),
        )
        .await
        .unwrap_err();
        assert_eq!(forbidden.status, StatusCode::FORBIDDEN);
    }

    #[tokio::test]
    async fn test_round3_learn_and_drafts_approve_reject_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        // Seed a session containing two user corrections (one rule, one lesson).
        let session_dir = paths.sessions.join("claude");
        std::fs::create_dir_all(&session_dir).unwrap();
        let records = [
            json!({
                "source": "claude",
                "session": "sess-learn-1",
                "role": "assistant",
                "text": "I will run git push --force to update the branch.",
                "ts": "2026-12-26T10:00:00Z",
                "cwd": "/tmp/alpha_project"
            }),
            json!({
                "source": "claude",
                "session": "sess-learn-1",
                "role": "user",
                "text": "No, never use git push --force on shared branches.",
                "ts": "2026-12-26T10:01:00Z",
                "cwd": "/tmp/alpha_project"
            }),
            json!({
                "source": "claude",
                "session": "sess-learn-1",
                "role": "assistant",
                "text": "I parsed the CSV without trimming headers.",
                "ts": "2026-12-26T10:02:00Z",
                "cwd": "/tmp/alpha_project"
            }),
            json!({
                "source": "claude",
                "session": "sess-learn-1",
                "role": "user",
                "text": "Wrong, next time trim UTF-8 BOM and whitespace before parsing CSV headers.",
                "ts": "2026-12-26T10:03:00Z",
                "cwd": "/tmp/alpha_project"
            }),
        ];
        let jsonl = records
            .iter()
            .map(|r| serde_json::to_string(r).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        std::fs::write(session_dir.join("sess-learn-1.jsonl"), jsonl).unwrap();

        // 1. Dry-run learn scan finds candidates without writing drafts.
        let Json(dry_report) = post_brain_learn(
            State(state.clone()),
            None,
            Bytes::from_static(br#"{"limit":10,"commit":false}"#),
        )
        .await
        .unwrap();
        assert_eq!(dry_report.total_candidates, 2);
        assert_eq!(dry_report.new_drafts_created, 0);
        assert_eq!(dry_report.pending_drafts_total, 0);

        // 2. Commit learn scan persists pending drafts.
        let Json(commit_report) = post_brain_learn(
            State(state.clone()),
            None,
            Bytes::from_static(br#"{"limit":10,"commit":true}"#),
        )
        .await
        .unwrap();
        assert_eq!(commit_report.new_drafts_created, 2);
        assert_eq!(commit_report.pending_drafts_total, 2);

        // 3. GET /api/brain/drafts lists both pending drafts.
        let Json(drafts_payload) =
            get_brain_drafts(State(state.clone()), None, Query(ListDraftsQuery::default()))
                .await
                .unwrap();
        assert_eq!(drafts_payload["count"], 2);
        let drafts = drafts_payload["drafts"].as_array().expect("drafts array");
        let first_id = drafts[0]["id"].as_str().unwrap().to_string();
        let second_id = drafts[1]["id"].as_str().unwrap().to_string();

        // 4. Approve first draft with custom title.
        let Json(approved) = post_approve_draft(
            State(state.clone()),
            None,
            Path(first_id),
            Bytes::from_static(br#"{"title":"Never Force Push Shared Branches"}"#),
        )
        .await
        .unwrap();
        assert_eq!(approved.title, "Never Force Push Shared Branches");

        // 5. Reject second draft.
        let Json(rejected) = post_reject_draft(State(state.clone()), None, Path(second_id.clone()))
            .await
            .unwrap();
        assert_eq!(rejected["rejected"], true);
        assert_eq!(rejected["id"], second_id);

        // 6. Missing draft returns 404 on approve & reject.
        let missing_approve = post_approve_draft(
            State(state.clone()),
            None,
            Path("draft-does-not-exist".to_string()),
            Bytes::new(),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_approve.status, StatusCode::NOT_FOUND);

        let missing_reject = post_reject_draft(
            State(state),
            None,
            Path("draft-does-not-exist".to_string()),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_reject.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_round3_verify_quote_and_quote_audit_handlers_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        // Ingest NoseKnows notes into "alpha" and "beta" namespaces as source documents.
        let nk_home = dir.path().join("nk_quote_src");
        let alpha_dir = nk_home.join("brain").join("notes").join("alpha");
        let beta_dir = nk_home.join("brain").join("notes").join("beta");
        std::fs::create_dir_all(&alpha_dir).unwrap();
        std::fs::create_dir_all(&beta_dir).unwrap();
        std::fs::write(
            alpha_dir.join("alpha_spec.md"),
            "Alpha architecture requires deterministic atomic writes for every vault update.\n",
        )
        .unwrap();
        std::fs::write(
            beta_dir.join("beta_spec.md"),
            "Beta private vault uses rotating envelope keys every midnight.\n",
        )
        .unwrap();
        let _ = post_ingest_noseknows(
            State(state.clone()),
            None,
            Json(IngestNoseKnowsRequest {
                path: nk_home.display().to_string(),
                redact_pii: true,
            }),
        )
        .await
        .unwrap();

        let mut alpha_meta = std::collections::BTreeMap::new();
        alpha_meta.insert(
            "quote".to_string(),
            "deterministic atomic writes for every vault update".to_string(),
        );
        let Json(alpha_mem) = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Atomic Rule".to_string()),
                content: "Alpha requires atomic writes.".to_string(),
                namespace: Some("alpha".to_string()),
                metadata: alpha_meta,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let mut beta_meta = std::collections::BTreeMap::new();
        beta_meta.insert(
            "quote".to_string(),
            "rotating envelope keys every midnight".to_string(),
        );
        let Json(beta_mem) = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Key Rule".to_string()),
                content: "Beta rotates envelope keys.".to_string(),
                namespace: Some("beta".to_string()),
                metadata: beta_meta,
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        // Missing both memory_id and quote returns 400.
        let bad_req = post_verify_quote(
            State(state.clone()),
            None,
            Json(VerifyQuoteRequest::default()),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_req.status, StatusCode::BAD_REQUEST);

        // Direct quote verification succeeds for alpha quote.
        let alpha_guest = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(direct_ok) = post_verify_quote(
            State(state.clone()),
            alpha_guest.clone(),
            Json(VerifyQuoteRequest {
                memory_id: None,
                quote: Some("deterministic atomic writes for every vault update".to_string()),
                source_hint: None,
            }),
        )
        .await
        .unwrap();
        assert!(direct_ok.verified);
        assert_eq!(direct_ok.match_kind, "exact");

        // Guest scoped to "alpha" cannot verify a "beta" quote via direct quote search.
        let Json(beta_quote_as_alpha) = post_verify_quote(
            State(state.clone()),
            alpha_guest.clone(),
            Json(VerifyQuoteRequest {
                memory_id: None,
                quote: Some("rotating envelope keys every midnight".to_string()),
                source_hint: None,
            }),
        )
        .await
        .unwrap();
        assert!(!beta_quote_as_alpha.verified);

        // Verify by memory_id succeeds for allowed memory and returns 403 for out-of-scope memory.
        let Json(mem_ok) = post_verify_quote(
            State(state.clone()),
            alpha_guest.clone(),
            Json(VerifyQuoteRequest {
                memory_id: Some(alpha_mem.id.clone()),
                quote: None,
                source_hint: None,
            }),
        )
        .await
        .unwrap();
        assert!(mem_ok.verified);

        let mem_forbidden = post_verify_quote(
            State(state.clone()),
            alpha_guest.clone(),
            Json(VerifyQuoteRequest {
                memory_id: Some(beta_mem.id),
                quote: None,
                source_hint: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(mem_forbidden.status, StatusCode::FORBIDDEN);

        // GET /api/brain/quote-audit: unscoped sees 2, alpha guest sees only 1 (alpha).
        let Json(admin_audit) = get_quote_audit(State(state.clone()), None).await.unwrap();
        assert_eq!(admin_audit.total_checked, 2);
        assert_eq!(admin_audit.verified_exact, 2);

        let Json(guest_audit) = get_quote_audit(State(state), alpha_guest).await.unwrap();
        assert_eq!(guest_audit.total_checked, 1);
        assert_eq!(guest_audit.results.len(), 1);
        assert_eq!(guest_audit.results[0].0, alpha_mem.id);
    }

    #[tokio::test]
    async fn test_round3_exclude_and_ingest_noseknows_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let nk_home = dir.path().join("noseknows_home");
        let keep_dir = nk_home.join("brain").join("notes").join("team_a");
        let secret_dir = nk_home.join("brain").join("notes").join("secret_client");
        std::fs::create_dir_all(&keep_dir).unwrap();
        std::fs::create_dir_all(&secret_dir).unwrap();
        std::fs::write(
            keep_dir.join("guide.md"),
            "Team A uses Rust and Axum for local services.\n",
        )
        .unwrap();
        std::fs::write(
            secret_dir.join("confidential.md"),
            "Confidential client deal notes for project Z.\n",
        )
        .unwrap();

        // Missing path returns 400 on ingest-noseknows.
        let bad_ingest = post_ingest_noseknows(
            State(state.clone()),
            None,
            Json(IngestNoseKnowsRequest {
                path: dir.path().join("does_not_exist").display().to_string(),
                redact_pii: true,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_ingest.status, StatusCode::BAD_REQUEST);

        // Ingest NoseKnows notes directory.
        let Json(report) = post_ingest_noseknows(
            State(state.clone()),
            None,
            Json(IngestNoseKnowsRequest {
                path: nk_home.display().to_string(),
                redact_pii: true,
            }),
        )
        .await
        .unwrap();
        assert_eq!(report.files_ingested, 2);

        // Add excluded folder without purge.
        let extra_dir = dir.path().join("extra_private");
        std::fs::create_dir_all(&extra_dir).unwrap();
        let Json(added) = post_excluded_folder(
            State(state.clone()),
            None,
            Json(AddExcludeRequest {
                path: extra_dir.display().to_string(),
                purge: false,
            }),
        )
        .await
        .unwrap();
        assert_eq!(added["purged"], false);
        assert_eq!(added["count"], 1);

        // Add excluded folder with purge: true evicts ingested docs/chunks.
        let Json(purged) = post_excluded_folder(
            State(state.clone()),
            None,
            Json(AddExcludeRequest {
                path: secret_dir.display().to_string(),
                purge: true,
            }),
        )
        .await
        .unwrap();
        assert_eq!(purged["purged"], true);
        assert_eq!(purged["count"], 2);
        assert!(purged["report"]["docs_removed"].as_u64().unwrap_or(0) >= 1);

        // GET /api/brain/exclude lists both folders.
        let Json(listed) = get_excluded_folders(State(state.clone()), None)
            .await
            .unwrap();
        assert_eq!(listed["count"], 2);

        // DELETE via query parameter removes extra_dir.
        let Json(del_query) = delete_excluded_folder(
            State(state.clone()),
            None,
            Query(DeleteExcludeRequest {
                path: Some(extra_dir.display().to_string()),
            }),
            Bytes::new(),
        )
        .await
        .unwrap();
        assert_eq!(del_query["removed"], true);
        assert_eq!(del_query["count"], 1);

        // DELETE via JSON body removes secret_dir.
        let body = serde_json::to_vec(&json!({ "path": secret_dir.display().to_string() })).unwrap();
        let Json(del_body) = delete_excluded_folder(
            State(state.clone()),
            None,
            Query(DeleteExcludeRequest::default()),
            Bytes::from(body),
        )
        .await
        .unwrap();
        assert_eq!(del_body["removed"], true);
        assert_eq!(del_body["count"], 0);

        // Deleting an absent folder returns 404.
        let missing_del = delete_excluded_folder(
            State(state),
            None,
            Query(DeleteExcludeRequest {
                path: Some(secret_dir.display().to_string()),
            }),
            Bytes::new(),
        )
        .await
        .unwrap_err();
        assert_eq!(missing_del.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_round3_guest_tokens_lifecycle_handlers() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        // Validation rejects empty scopes and zero TTL.
        let empty_scopes = post_create_guest_token(
            State(state.clone()),
            None,
            Json(CreateGuestTokenRequest {
                label: "bad".to_string(),
                scopes: Vec::new(),
                permission: TokenPermission::ReadOnly,
                ttl_days: None,
                base_url: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(empty_scopes.status, StatusCode::BAD_REQUEST);

        let zero_ttl = post_create_guest_token(
            State(state.clone()),
            None,
            Json(CreateGuestTokenRequest {
                label: "bad-ttl".to_string(),
                scopes: vec!["alpha".to_string()],
                permission: TokenPermission::ReadOnly,
                ttl_days: Some(0),
                base_url: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(zero_ttl.status, StatusCode::BAD_REQUEST);

        // Create guest token: returns plaintext once + VPS snippet.
        let Json(created) = post_create_guest_token(
            State(state.clone()),
            None,
            Json(CreateGuestTokenRequest {
                label: "partner-alpha".to_string(),
                scopes: vec!["alpha".to_string()],
                permission: TokenPermission::ReadOnly,
                ttl_days: Some(30),
                base_url: Some("https://brain.example.com".to_string()),
            }),
        )
        .await
        .unwrap();
        let first_plaintext = created["plaintext_token"]
            .as_str()
            .expect("plaintext_token")
            .to_string();
        assert!(first_plaintext.starts_with("pf_tok_"));
        let first_id = created["record"]["id"]
            .as_str()
            .expect("record id")
            .to_string();
        assert_eq!(
            created["vps_snippet"]["mcpServers"]["panyaforge"]["url"],
            "https://brain.example.com/mcp"
        );
        assert_eq!(
            created["vps_snippet"]["mcpServers"]["panyaforge"]["headers"]["Authorization"],
            format!("Bearer {first_plaintext}")
        );

        // GET /api/brain/tokens NEVER returns plaintext secret.
        let Json(listed) = get_guest_tokens(State(state.clone()), None).await.unwrap();
        assert_eq!(listed["count"], 1);
        assert_eq!(listed["active_count"], 1);
        let listed_json = serde_json::to_string(&listed).unwrap();
        assert!(!listed_json.contains(&first_plaintext));

        // Rotate token: mints new plaintext, revokes old record, returns snippet.
        let Json(rotated) = post_rotate_guest_token(
            State(state.clone()),
            None,
            Path(first_id.clone()),
            Bytes::from_static(br#"{"base_url":"https://brain.example.com"}"#),
        )
        .await
        .unwrap();
        assert_eq!(rotated["rotated_from"], first_id);
        let second_plaintext = rotated["plaintext_token"]
            .as_str()
            .expect("rotated plaintext_token")
            .to_string();
        let second_id = rotated["record"]["id"]
            .as_str()
            .expect("rotated record id")
            .to_string();
        assert_ne!(second_plaintext, first_plaintext);
        assert_ne!(second_id, first_id);
        assert_eq!(
            rotated["vps_snippet"]["mcpServers"]["panyaforge"]["headers"]["Authorization"],
            format!("Bearer {second_plaintext}")
        );

        // GET /api/brain/tokens still never exposes either plaintext secret.
        let Json(listed_after_rotate) =
            get_guest_tokens(State(state.clone()), None).await.unwrap();
        assert_eq!(listed_after_rotate["count"], 2);
        assert_eq!(listed_after_rotate["active_count"], 1);
        let listed_after_json = serde_json::to_string(&listed_after_rotate).unwrap();
        assert!(!listed_after_json.contains(&first_plaintext));
        assert!(!listed_after_json.contains(&second_plaintext));

        // Revoke active rotated token, then revoking again returns 404.
        let Json(revoked) =
            post_revoke_guest_token(State(state.clone()), None, Path(second_id.clone()))
                .await
                .unwrap();
        assert_eq!(revoked["revoked"], true);
        assert_eq!(revoked["id"], second_id);

        let revoke_again = post_revoke_guest_token(State(state.clone()), None, Path(second_id))
            .await
            .unwrap_err();
        assert_eq!(revoke_again.status, StatusCode::NOT_FOUND);

        let rotate_missing = post_rotate_guest_token(
            State(state),
            None,
            Path("tok-does-not-exist".to_string()),
            Bytes::new(),
        )
        .await
        .unwrap_err();
        assert_eq!(rotate_missing.status, StatusCode::NOT_FOUND);
    }

    #[tokio::test]
    async fn test_round3_scoped_core_routes_and_admin_403_guards() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        // Populate alpha and beta memories, RAG indexes, graph, excluded folder, and a guest token.
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Engine".to_string()),
                content: "AlphaPhotonEngine powers alpha analytics pipelines.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Vault".to_string()),
                content: "BetaNebulaSecret stores confidential beta keys.".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        crate::rag::index_brain(&paths).unwrap();
        crate::graphrag::build_graph_from_brain(&paths).unwrap();

        let excl_dir = dir.path().join("private_dir");
        std::fs::create_dir_all(&excl_dir).unwrap();
        crate::brain::exclude::add_excluded_folder(&paths, &excl_dir).unwrap();
        crate::brain::create_guest_token(
            &paths,
            "alpha-guest",
            vec!["alpha".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .unwrap();

        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);

        // 1. GET /api/brain/overview: admin sees governance & both namespaces; guest is scoped & governance zeroed.
        let Json(admin_overview) = get_overview(State(state.clone()), None).await.unwrap();
        assert_eq!(admin_overview.overview.memories_count, 2);
        assert_eq!(admin_overview.governance.excluded_folders_count, 1);
        assert_eq!(admin_overview.governance.active_guest_tokens_count, 1);

        let Json(guest_overview) = get_overview(State(state.clone()), alpha_ro.clone())
            .await
            .unwrap();
        assert_eq!(guest_overview.overview.memories_count, 1);
        assert_eq!(guest_overview.governance.excluded_folders_count, 0);
        assert_eq!(guest_overview.governance.pending_drafts_count, 0);
        assert_eq!(guest_overview.governance.active_guest_tokens_count, 0);

        // 2. POST /api/brain/recall: scoped to alpha, 403 on beta.
        let Json(recall_alpha) = post_recall(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RecallQuery {
                query: "BetaNebulaSecret".to_string(),
                namespace: None,
                kind: None,
                tags: Vec::new(),
                source_agent: None,
                pinned_only: false,
                top_k: 5,
                include_expired: false,
                as_of: None,
            }),
        )
        .await
        .unwrap();
        assert!(recall_alpha["hits"].as_array().unwrap().is_empty());

        let recall_forbidden = post_recall(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RecallQuery {
                query: "BetaNebulaSecret".to_string(),
                namespace: Some("beta".to_string()),
                kind: None,
                tags: Vec::new(),
                source_agent: None,
                pinned_only: false,
                top_k: 5,
                include_expired: false,
                as_of: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(recall_forbidden.status, StatusCode::FORBIDDEN);

        // 3. POST /api/rag/query: scoped to alpha, 403 on beta.
        let Json(rag_alpha) = post_rag_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RagQueryRequest {
                query: "AlphaPhotonEngine BetaNebulaSecret".to_string(),
                ..RagQueryRequest::default()
            }),
        )
        .await
        .unwrap();
        assert!(rag_alpha
            .hits
            .iter()
            .all(|h| h.chunk.namespace.eq_ignore_ascii_case("alpha")));

        let rag_forbidden = post_rag_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RagQueryRequest {
                query: "BetaNebulaSecret".to_string(),
                namespace: Some("beta".to_string()),
                ..RagQueryRequest::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(rag_forbidden.status, StatusCode::FORBIDDEN);

        // 4. POST /api/graph/query: scoped to alpha, 403 on beta.
        let Json(graph_alpha) = post_graph_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(GraphQueryRequest {
                query: "AlphaPhotonEngine".to_string(),
                ..GraphQueryRequest::default()
            }),
        )
        .await
        .unwrap();
        assert!(graph_alpha
            .supporting_chunks
            .iter()
            .all(|h| h.chunk.namespace.eq_ignore_ascii_case("alpha")));

        let graph_forbidden = post_graph_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(GraphQueryRequest {
                query: "BetaNebulaSecret".to_string(),
                namespace: Some("beta".to_string()),
                ..GraphQueryRequest::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(graph_forbidden.status, StatusCode::FORBIDDEN);

        // 5. POST /v1/chat/completions (dry_run): allowed for alpha, 403 on beta.
        let proxy_ok = post_v1_chat_completions(
            State(state.clone()),
            alpha_ro.clone(),
            Json(BrainProxyChatRequest {
                model: "panyaforge-brain".to_string(),
                messages: vec![BrainProxyMessage {
                    role: "user".to_string(),
                    content: "What powers alpha analytics?".to_string(),
                }],
                temperature: None,
                max_tokens: None,
                upstream_base_url: None,
                retrieval_mode: RetrievalMode::Hybrid,
                namespace: Some("alpha".to_string()),
                top_k: 5,
                max_context_tokens: 1024,
                dry_run: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(proxy_ok.1 .0.is_object());
        assert!(proxy_ok.0.contains_key("x-panyaforge-prefix-hash"));

        let proxy_forbidden = post_v1_chat_completions(
            State(state.clone()),
            alpha_ro.clone(),
            Json(BrainProxyChatRequest {
                model: "panyaforge-brain".to_string(),
                messages: vec![BrainProxyMessage {
                    role: "user".to_string(),
                    content: "Show beta secrets".to_string(),
                }],
                temperature: None,
                max_tokens: None,
                upstream_base_url: None,
                retrieval_mode: RetrievalMode::Hybrid,
                namespace: Some("beta".to_string()),
                top_k: 5,
                max_context_tokens: 1024,
                dry_run: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(proxy_forbidden.status, StatusCode::FORBIDDEN);

        // 6. All admin-only Round 3 endpoints enforce 403 Forbidden for guests (both ReadOnly & ReadWrite).
        for guest in [alpha_ro, alpha_rw] {
            assert_eq!(
                post_brain_learn(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_brain_drafts(
                    State(state.clone()),
                    guest.clone(),
                    Query(ListDraftsQuery::default())
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_approve_draft(
                    State(state.clone()),
                    guest.clone(),
                    Path("draft-1".to_string()),
                    Bytes::new()
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_reject_draft(
                    State(state.clone()),
                    guest.clone(),
                    Path("draft-1".to_string())
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_excluded_folders(State(state.clone()), guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_excluded_folder(
                    State(state.clone()),
                    guest.clone(),
                    Json(AddExcludeRequest {
                        path: excl_dir.display().to_string(),
                        purge: false,
                    })
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                delete_excluded_folder(
                    State(state.clone()),
                    guest.clone(),
                    Query(DeleteExcludeRequest {
                        path: Some(excl_dir.display().to_string()),
                    }),
                    Bytes::new()
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_ingest_noseknows(
                    State(state.clone()),
                    guest.clone(),
                    Json(IngestNoseKnowsRequest {
                        path: excl_dir.display().to_string(),
                        redact_pii: true,
                    })
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_guest_tokens(State(state.clone()), guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_create_guest_token(
                    State(state.clone()),
                    guest.clone(),
                    Json(CreateGuestTokenRequest {
                        label: "illegal".to_string(),
                        scopes: vec!["alpha".to_string()],
                        permission: TokenPermission::ReadOnly,
                        ttl_days: None,
                        base_url: None,
                    })
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_revoke_guest_token(
                    State(state.clone()),
                    guest.clone(),
                    Path("tok-1".to_string())
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_rotate_guest_token(
                    State(state.clone()),
                    guest,
                    Path("tok-1".to_string()),
                    Bytes::new()
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
        }
    }

    #[tokio::test]
    async fn test_round3_export_noseknows_handler_and_guest_rejection() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Rust Architecture".to_string()),
                content: "Use Axum handlers with spawn_blocking for disk IO.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let export_dir = tempdir().unwrap();
        let out_dir_str = export_dir.path().display().to_string();

        // Valid export in tempdir succeeds for local/admin auth.
        let Json(report) = post_export_noseknows(
            State(state.clone()),
            None,
            Json(NoseKnowsExportConfig {
                out_dir: out_dir_str.clone(),
                scope: Some("alpha".to_string()),
                include_docs: false,
                redact_secrets: true,
            }),
        )
        .await
        .unwrap();
        assert_eq!(report.memories_exported, 1);
        assert_eq!(report.docs_exported, 0);
        assert!(!report.out_dir.is_empty());
        assert!(!report.notes_dir.is_empty());
        assert!(!report.files_written.is_empty());
        assert!(std::path::Path::new(&report.notes_dir).exists());

        // Empty, traversal, NUL, control chars, and >1024 char out_dir return 400.
        for bad_out_dir in [
            String::new(),
            "   ".to_string(),
            format!("{out_dir_str}/../escape"),
            "../escape".to_string(),
            r"nested\..\escape".to_string(),
            format!("{out_dir_str}\0bad"),
            format!("{out_dir_str}\nbad"),
            "a".repeat(MAX_EXPORT_DIR_LEN + 1),
        ] {
            let err = post_export_noseknows(
                State(state.clone()),
                None,
                Json(NoseKnowsExportConfig {
                    out_dir: bad_out_dir,
                    scope: None,
                    include_docs: false,
                    redact_secrets: true,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Guest tokens (ReadOnly and ReadWrite) are rejected with 403 Forbidden.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["alpha"], perm);
            let err = post_export_noseknows(
                State(state.clone()),
                guest,
                Json(NoseKnowsExportConfig {
                    out_dir: out_dir_str.clone(),
                    scope: Some("alpha".to_string()),
                    include_docs: true,
                    redact_secrets: true,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase25_graph_patch_handler_validation_and_guest_rejection() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Service".to_string()),
                content: "Rust Axum service connects PostgreSQL pool.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_graph_build(State(state.clone()), None).await.unwrap();

        let Json(mem2) = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Cache Layer".to_string()),
                content: "Redis Cluster caches GraphQL query outputs.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let mem2_doc_id = format!("memdoc:{}", mem2.id);

        // Incremental patch for newly added memory doc succeeds without full rebuild fallback.
        let patch_body = Bytes::from(
            serde_json::to_vec(&json!({
                "changed_doc_ids": [&mem2_doc_id],
                "removed_doc_ids": [],
            }))
            .unwrap(),
        );
        let Json(patch_report) = post_graph_patch(State(state.clone()), None, patch_body)
            .await
            .unwrap();
        assert!(!patch_report.full_rebuild_fallback);
        assert_eq!(patch_report.docs_patched, 1);
        assert_eq!(patch_report.docs_removed, 0);

        // Incremental removal succeeds cleanly.
        let remove_body = Bytes::from(
            serde_json::to_vec(&json!({
                "removed_doc_ids": [&mem2_doc_id],
            }))
            .unwrap(),
        );
        let Json(remove_report) = post_graph_patch(State(state.clone()), None, remove_body)
            .await
            .unwrap();
        assert!(!remove_report.full_rebuild_fallback);
        assert_eq!(remove_report.docs_removed, 1);

        // NUL bytes and >500 doc IDs return 400 Bad Request.
        let nul_changed = Bytes::from(
            serde_json::to_vec(&json!({ "changed_doc_ids": ["doc\0bad"] })).unwrap(),
        );
        assert_eq!(
            post_graph_patch(State(state.clone()), None, nul_changed)
                .await
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let nul_removed = Bytes::from(
            serde_json::to_vec(&json!({ "removed_doc_ids": ["doc\0bad"] })).unwrap(),
        );
        assert_eq!(
            post_graph_patch(State(state.clone()), None, nul_removed)
                .await
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        let oversized_ids: Vec<String> = (0..=MAX_GRAPH_PATCH_DOC_IDS)
            .map(|i| format!("doc-{i}"))
            .collect();
        let too_many_changed = Bytes::from(
            serde_json::to_vec(&json!({ "changed_doc_ids": &oversized_ids })).unwrap(),
        );
        assert_eq!(
            post_graph_patch(State(state.clone()), None, too_many_changed)
                .await
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        let too_many_removed = Bytes::from(
            serde_json::to_vec(&json!({ "removed_doc_ids": &oversized_ids })).unwrap(),
        );
        assert_eq!(
            post_graph_patch(State(state.clone()), None, too_many_removed)
                .await
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );

        // Both ReadOnly and ReadWrite guests are rejected with 403 Forbidden.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["alpha"], perm);
            let err = post_graph_patch(State(state.clone()), guest, Bytes::from_static(b"{}"))
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase25_watch_config_and_sync_handlers_with_guards() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let vault_dir = dir.path().join("vault");
        std::fs::create_dir_all(&vault_dir).unwrap();
        std::fs::write(
            vault_dir.join("architecture.md"),
            "# Vault Watch\n\nPanyaForge watcher syncs Rust notes incrementally.\n",
        )
        .unwrap();
        let vault_str = vault_dir.display().to_string();

        // Initial GET /api/brain/watch returns empty default config and state.
        let Json(initial) = get_watch_config(State(state.clone()), None).await.unwrap();
        assert!(initial.config.paths.is_empty());
        assert!(initial.state.files.is_empty());

        // First POST /api/brain/watch/sync with save_config=true persists config and ingests note.
        let sync_body = Bytes::from(
            serde_json::to_vec(&json!({
                "paths": [&vault_str],
                "namespace": "proj",
                "redact_pii": true,
                "auto_patch_graph": true,
                "auto_patch_rag": true,
                "save_config": true,
            }))
            .unwrap(),
        );
        let Json(first_report) = post_watch_sync(State(state.clone()), None, sync_body)
            .await
            .unwrap();
        assert!(first_report.docs_updated >= 1);
        assert_eq!(first_report.delta.added.len(), 1);

        // GET /api/brain/watch reflects persisted config and tracked file fingerprint state.
        let Json(saved) = get_watch_config(State(state.clone()), None).await.unwrap();
        assert_eq!(saved.config.paths, [vault_str.as_str()]);
        assert_eq!(saved.config.namespace, "proj");
        assert_eq!(saved.state.files.len(), 1);

        // Second POST /api/brain/watch/sync omitting paths loads saved config and is a no-op.
        let Json(second_report) = post_watch_sync(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();
        assert_eq!(second_report.docs_updated, 0);
        assert!(second_report.delta.added.is_empty());
        assert!(second_report.delta.modified.is_empty());
        assert_eq!(second_report.delta.unchanged, 1);

        // NUL and control characters in paths return 400 Bad Request.
        for bad_path in [format!("{vault_str}\0bad"), format!("{vault_str}\nbad")] {
            let bad_body =
                Bytes::from(serde_json::to_vec(&json!({ "paths": [bad_path] })).unwrap());
            let err = post_watch_sync(State(state.clone()), None, bad_body)
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Guests (ReadOnly & ReadWrite) are rejected with 403 Forbidden on both watch endpoints.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["proj"], perm);
            assert_eq!(
                get_watch_config(State(state.clone()), guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_watch_sync(State(state.clone()), guest, Bytes::from_static(b"{}"))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }
    }

    #[tokio::test]
    async fn test_phase25_blackboard_scoped_crud_and_auth_guards() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        // Admin posts entries into both "alpha" and "beta" scopes.
        let Json(alpha_admin) = post_blackboard_entry(
            State(state.clone()),
            None,
            Json(BlackboardPostRequest {
                scope: Some("alpha".to_string()),
                agent: Some("admin".to_string()),
                kind: Some(crate::brain::BlackboardKind::Finding),
                title: "Alpha WAL".to_string(),
                content: "Enable SQLite WAL mode on alpha.".to_string(),
                ..BlackboardPostRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(alpha_admin.scope, "alpha");

        let Json(beta_admin) = post_blackboard_entry(
            State(state.clone()),
            None,
            Json(BlackboardPostRequest {
                scope: Some("beta".to_string()),
                agent: Some("admin".to_string()),
                kind: Some(crate::brain::BlackboardKind::Warning),
                title: "Beta Landmine".to_string(),
                content: "Confidential beta deployment lock.".to_string(),
                ..BlackboardPostRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(beta_admin.scope, "beta");

        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);

        // ReadOnly alpha guest sees only alpha entries; requesting beta scope returns 403.
        let Json(ro_list) = get_blackboard(
            State(state.clone()),
            alpha_ro.clone(),
            Query(ListBlackboardQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(ro_list["count"], 1);
        assert_eq!(ro_list["entries"][0]["id"], alpha_admin.id);

        assert_eq!(
            get_blackboard(
                State(state.clone()),
                alpha_ro.clone(),
                Query(ListBlackboardQuery {
                    scope: Some("beta".to_string()),
                    include_resolved: None,
                    limit: None,
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // ReadOnly guest cannot post or resolve entries (403).
        assert_eq!(
            post_blackboard_entry(
                State(state.clone()),
                alpha_ro.clone(),
                Json(BlackboardPostRequest {
                    scope: Some("alpha".to_string()),
                    title: "Blocked RO Post".to_string(),
                    content: "ReadOnly must be rejected.".to_string(),
                    ..BlackboardPostRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_resolve_blackboard(
                State(state.clone()),
                alpha_ro,
                Path(alpha_admin.id),
                Bytes::new(),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // ReadWrite alpha guest cannot post to beta or omitted default scope (403).
        for disallowed_scope in [Some("beta".to_string()), None] {
            assert_eq!(
                post_blackboard_entry(
                    State(state.clone()),
                    alpha_rw.clone(),
                    Json(BlackboardPostRequest {
                        scope: disallowed_scope,
                        title: "Cross-scope write".to_string(),
                        content: "Should be forbidden.".to_string(),
                        ..BlackboardPostRequest::default()
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
        }

        // ReadWrite alpha guest can post to alpha and resolve alpha entries, but not beta entries.
        let Json(rw_posted) = post_blackboard_entry(
            State(state.clone()),
            alpha_rw.clone(),
            Json(BlackboardPostRequest {
                scope: Some("alpha".to_string()),
                agent: Some("codex".to_string()),
                title: "Alpha Follow-up".to_string(),
                content: "Claimed WAL benchmark task.".to_string(),
                ..BlackboardPostRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(rw_posted.scope, "alpha");

        assert_eq!(
            post_resolve_blackboard(
                State(state.clone()),
                alpha_rw.clone(),
                Path(beta_admin.id),
                Bytes::from_static(br#"{"resolved_by":"codex"}"#),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        let Json(resolved) = post_resolve_blackboard(
            State(state.clone()),
            alpha_rw.clone(),
            Path(rw_posted.id),
            Bytes::from_static(br#"{"resolved_by":"codex"}"#),
        )
        .await
        .unwrap();
        assert!(resolved.resolved);
        assert_eq!(resolved.resolved_by.as_deref(), Some("codex"));

        // Unresolved listing hides resolved entry; include_resolved=true shows both alpha entries.
        let Json(active_alpha) = get_blackboard(
            State(state.clone()),
            alpha_rw.clone(),
            Query(ListBlackboardQuery {
                scope: Some("alpha".to_string()),
                include_resolved: Some(false),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(active_alpha["count"], 1);

        let Json(all_alpha) = get_blackboard(
            State(state.clone()),
            alpha_rw,
            Query(ListBlackboardQuery {
                scope: Some("alpha".to_string()),
                include_resolved: Some(true),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(all_alpha["count"], 2);

        // Resolving a non-existent entry returns 404 Not Found.
        assert_eq!(
            post_resolve_blackboard(
                State(state),
                None,
                Path("bb-missing-id".to_string()),
                Bytes::new(),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::NOT_FOUND
        );
    }

    #[tokio::test]
    async fn test_phase26_bitemporal_time_travel_and_belief_diff_routes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Database Choice".to_string()),
                content: "AlphaService uses PostgreSQL for primary storage.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Secret Engine".to_string()),
                content: "BetaVault uses ConfidentialLedger exclusively.".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_graph_build(State(state.clone()), None).await.unwrap();

        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);

        // 1. GET /api/graph/bitemporal succeeds for admin and ReadOnly scoped guest.
        let Json(admin_bt) = get_graph_bitemporal(State(state.clone()), None)
            .await
            .unwrap();
        let admin_bt_json = serde_json::to_value(&admin_bt).unwrap();
        assert!(admin_bt_json["total_facts"].is_u64());
        assert!(admin_bt_json["contradictions"].is_array());

        let Json(guest_bt) = get_graph_bitemporal(State(state.clone()), alpha_ro.clone())
            .await
            .unwrap();
        let guest_bt_json = serde_json::to_value(&guest_bt).unwrap();
        assert!(guest_bt_json["contradictions"].is_array());

        // 2. POST /api/graph/time-travel allows ReadOnly guests on allowed scope, rejects
        //    disallowed namespace with 403, and rejects invalid query/NUL/date with 400.
        let Json(tt_resp) = post_graph_time_travel(
            State(state.clone()),
            alpha_ro.clone(),
            Json(GraphTimeTravelRequest {
                query: "PostgreSQL".to_string(),
                mode: Some("hybrid".to_string()),
                as_of: Some("2099-01-01T00:00:00Z".to_string()),
                top_k: Some(5),
                max_hops: Some(2),
                namespace: Some("alpha".to_string()),
                max_context_tokens: Some(1024),
            }),
        )
        .await
        .unwrap();
        assert_eq!(tt_resp.query, "PostgreSQL");

        assert_eq!(
            post_graph_time_travel(
                State(state.clone()),
                alpha_ro.clone(),
                Json(GraphTimeTravelRequest {
                    query: "BetaVault".to_string(),
                    mode: None,
                    as_of: Some("2099-01-01".to_string()),
                    top_k: None,
                    max_hops: None,
                    namespace: Some("beta".to_string()),
                    max_context_tokens: None,
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        for bad_req in [
            GraphTimeTravelRequest {
                query: "   ".to_string(),
                mode: None,
                as_of: None,
                top_k: None,
                max_hops: None,
                namespace: None,
                max_context_tokens: None,
            },
            GraphTimeTravelRequest {
                query: "bad\0query".to_string(),
                mode: None,
                as_of: None,
                top_k: None,
                max_hops: None,
                namespace: None,
                max_context_tokens: None,
            },
            GraphTimeTravelRequest {
                query: "PostgreSQL".to_string(),
                mode: None,
                as_of: Some("2026-01-01\0bad".to_string()),
                top_k: None,
                max_hops: None,
                namespace: None,
                max_context_tokens: None,
            },
            GraphTimeTravelRequest {
                query: "PostgreSQL".to_string(),
                mode: None,
                as_of: Some("not-a-date".to_string()),
                top_k: None,
                max_hops: None,
                namespace: None,
                max_context_tokens: None,
            },
            GraphTimeTravelRequest {
                query: "PostgreSQL".to_string(),
                mode: None,
                as_of: None,
                top_k: None,
                max_hops: None,
                namespace: Some("alpha\0bad".to_string()),
                max_context_tokens: None,
            },
        ] {
            assert_eq!(
                post_graph_time_travel(State(state.clone()), None, Json(bad_req))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }

        // 3. GET /api/graph/belief-diff succeeds for admin & scoped guest, rejects empty/NUL/bad dates.
        let Json(admin_diff) = get_graph_belief_diff(
            State(state.clone()),
            None,
            Query(GraphBeliefDiffQuery {
                from: "2020-01-01T00:00:00Z".to_string(),
                to: "2099-01-01T00:00:00Z".to_string(),
            }),
        )
        .await
        .unwrap();
        assert!(serde_json::to_value(&admin_diff).unwrap().is_object());

        let Json(guest_diff) = get_graph_belief_diff(
            State(state.clone()),
            alpha_ro,
            Query(GraphBeliefDiffQuery {
                from: "2020-01-01".to_string(),
                to: "2099-01-01".to_string(),
            }),
        )
        .await
        .unwrap();
        assert!(serde_json::to_value(&guest_diff).unwrap().is_object());

        for (from, to) in [
            ("", "2099-01-01"),
            ("2020-01-01", "   "),
            ("2020-01-01\0", "2099-01-01"),
            ("2020-01-01", "2099-01-01\0"),
            ("not-a-date", "2099-01-01"),
            ("2020-01-01", "not-a-date"),
        ] {
            assert_eq!(
                get_graph_belief_diff(
                    State(state.clone()),
                    None,
                    Query(GraphBeliefDiffQuery {
                        from: from.to_string(),
                        to: to.to_string(),
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[tokio::test]
    async fn test_phase26_consolidate_dry_run_and_guest_rejection() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        for (title, content) in [
            (
                "Postgres Pool Exhaustion",
                "Fixed Postgres connection pool exhaustion by setting max_connections=16 and idle_timeout=30s.",
            ),
            (
                "Postgres Pool Failover",
                "Fixed Postgres connection pool timeout on replica failover with pool health checks and retry backoff.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    kind: Some(crate::brain::types::MemoryKind::BugFix),
                    namespace: Some("ops".to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        // Default empty body runs dry-run (commit: false) for admin.
        let Json(default_report) =
            post_brain_consolidate(State(state.clone()), None, Bytes::new())
                .await
                .unwrap();
        assert!(default_report.dry_run);
        assert!(default_report.total_active_memories >= 2);

        // Explicit scoped JSON body also defaults to dry-run.
        let Json(scoped_report) = post_brain_consolidate(
            State(state.clone()),
            None,
            Bytes::from_static(br#"{"scope":"ops"}"#),
        )
        .await
        .unwrap();
        assert!(scoped_report.dry_run);
        assert_eq!(scoped_report.total_active_memories, 2);

        // NUL byte in scope and malformed JSON return 400 Bad Request.
        for bad_body in [
            Bytes::from_static(br#"{"scope":"ops\u0000bad"}"#),
            Bytes::from_static(b"{not-valid-json"),
        ] {
            assert_eq!(
                post_brain_consolidate(State(state.clone()), None, bad_body)
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }

        // Both ReadOnly and ReadWrite guests are rejected with 403 Forbidden.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["ops"], perm);
            assert_eq!(
                post_brain_consolidate(State(state.clone()), guest, Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }
    }

    #[tokio::test]
    async fn test_phase26_skills_scoped_access_and_save_guard() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Migration Playbook 1",
                "Run sqlite backup then apply schema migration and verify WAL checksum.",
            ),
            (
                "alpha",
                "Alpha Migration Playbook 2",
                "Run sqlite backup then verify schema migration rollback and WAL checksum.",
            ),
            (
                "beta",
                "Beta Secret Playbook 1",
                "Rotate beta_secret_sentinel_xyz credential before deploying beta worker.",
            ),
            (
                "beta",
                "Beta Secret Playbook 2",
                "Verify beta_secret_sentinel_xyz credential rotation on beta staging worker.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    kind: Some(crate::brain::types::MemoryKind::BugFix),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        // Admin read + save=true succeeds and persists skills.json.
        let Json(admin_payload) = get_brain_skills(
            State(state.clone()),
            None,
            Query(BrainSkillsQuery {
                scope: Some("alpha".to_string()),
                save: Some(true),
                ..BrainSkillsQuery::default()
            }),
        )
        .await
        .unwrap();
        let admin_skills = admin_payload["skills"].as_array().expect("skills array");
        assert_eq!(admin_payload["count"], admin_skills.len());
        assert!(crate::brain::skills_file_path(&paths).is_file());

        // ReadOnly alpha guest sees only alpha skills and never leaks beta content.
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(guest_payload) = get_brain_skills(
            State(state.clone()),
            alpha_ro.clone(),
            Query(BrainSkillsQuery::default()),
        )
        .await
        .unwrap();
        let guest_skills = guest_payload["skills"].as_array().expect("skills array");
        assert_eq!(guest_payload["count"], guest_skills.len());
        let guest_serialized = serde_json::to_string(&guest_payload).unwrap();
        assert!(!guest_serialized.contains("beta_secret_sentinel_xyz"));

        // Guest requesting disallowed scope returns 403 Forbidden.
        assert_eq!(
            get_brain_skills(
                State(state.clone()),
                alpha_ro,
                Query(BrainSkillsQuery {
                    scope: Some("beta".to_string()),
                    save: None,
                    ..BrainSkillsQuery::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // Both ReadOnly and ReadWrite guests are rejected with 403 when save=true.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["alpha"], perm);
            assert_eq!(
                get_brain_skills(
                    State(state.clone()),
                    guest,
                    Query(BrainSkillsQuery {
                        scope: Some("alpha".to_string()),
                        save: Some(true),
                        ..BrainSkillsQuery::default()
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
        }

        // NUL byte in scope returns 400 Bad Request.
        assert_eq!(
            get_brain_skills(
                State(state),
                None,
                Query(BrainSkillsQuery {
                    scope: Some("alpha\0bad".to_string()),
                    save: None,
                    ..BrainSkillsQuery::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
    }

    #[tokio::test]
    async fn test_phase27_rag_agentic_scoped_and_validation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Photon Engine".to_string()),
                content: "AlphaPhotonEngine routes hybrid retrieval through LocalCacheShard."
                    .to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Secret Engine".to_string()),
                content: "BetaNebulaSecret stores confidential credentials exclusively in beta."
                    .to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_rag_index(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();

        // Admin agentic query succeeds.
        let Json(admin_resp) = post_rag_agentic(
            State(state.clone()),
            None,
            Json(AgenticRagRequest {
                query: "AlphaPhotonEngine".to_string(),
                ..AgenticRagRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(admin_resp.query, "AlphaPhotonEngine");
        assert!(!admin_resp.hits.is_empty());

        // ReadOnly guest scoped to "alpha" succeeds without leaking "beta".
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(guest_resp) = post_rag_agentic(
            State(state.clone()),
            alpha_ro.clone(),
            Json(AgenticRagRequest {
                query: "AlphaPhotonEngine BetaNebulaSecret".to_string(),
                ..AgenticRagRequest::default()
            }),
        )
        .await
        .unwrap();
        assert!(guest_resp
            .hits
            .iter()
            .all(|h| h.chunk.namespace.eq_ignore_ascii_case("alpha")));
        let hits_serialized = serde_json::to_string(&guest_resp.hits).unwrap();
        assert!(!hits_serialized.contains("BetaNebulaSecret"));
        assert!(!guest_resp.packed_context.text.contains("BetaNebulaSecret"));

        // Explicit in-scope namespace succeeds; out-of-scope namespace returns 403.
        let Json(in_scope_resp) = post_rag_agentic(
            State(state.clone()),
            alpha_ro.clone(),
            Json(AgenticRagRequest {
                query: "AlphaPhotonEngine".to_string(),
                namespace: Some("alpha".to_string()),
                ..AgenticRagRequest::default()
            }),
        )
        .await
        .unwrap();
        assert!(in_scope_resp
            .hits
            .iter()
            .all(|h| h.chunk.namespace.eq_ignore_ascii_case("alpha")));

        assert_eq!(
            post_rag_agentic(
                State(state.clone()),
                alpha_ro,
                Json(AgenticRagRequest {
                    query: "BetaNebulaSecret".to_string(),
                    namespace: Some("beta".to_string()),
                    ..AgenticRagRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // Empty query and NUL bytes return 400 Bad Request.
        for bad_req in [
            AgenticRagRequest {
                query: "   ".to_string(),
                ..AgenticRagRequest::default()
            },
            AgenticRagRequest {
                query: "bad\0query".to_string(),
                ..AgenticRagRequest::default()
            },
            AgenticRagRequest {
                query: "AlphaPhotonEngine".to_string(),
                namespace: Some("alpha\0bad".to_string()),
                ..AgenticRagRequest::default()
            },
        ] {
            assert_eq!(
                post_rag_agentic(State(state.clone()), None, Json(bad_req))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[tokio::test]
    async fn test_phase27_rag_rerank_scoped_and_validation() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Vector Cache".to_string()),
                content: "AlphaVectorCache accelerates MaxSim late interaction reranking."
                    .to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Secret Vault".to_string()),
                content: "BetaNebulaSecret must never appear in alpha rerank responses."
                    .to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_rag_index(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();

        // Admin rerank query with explicit weights succeeds.
        let Json(admin_res) = post_rag_rerank(
            State(state.clone()),
            None,
            Json(RagRerankRequest {
                query: "Alpha Vector Cache".to_string(),
                top_k: Some(5),
                namespace: None,
                blend_alpha: Some(0.6),
                proximity_weight: Some(0.2),
                title_weight: Some(0.3),
            }),
        )
        .await
        .unwrap();
        assert_eq!(admin_res.query, "Alpha Vector Cache");
        assert!(!admin_res.hits.is_empty());
        assert!(serde_json::to_value(&admin_res).unwrap()["signals"].is_array());

        // ReadOnly guest scoped to "alpha" succeeds without leaking "beta".
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(guest_res) = post_rag_rerank(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RagRerankRequest {
                query: "AlphaVectorCache BetaNebulaSecret".to_string(),
                top_k: Some(5),
                namespace: None,
                blend_alpha: None,
                proximity_weight: None,
                title_weight: None,
            }),
        )
        .await
        .unwrap();
        assert!(guest_res
            .hits
            .iter()
            .all(|h| h.chunk.namespace.eq_ignore_ascii_case("alpha")));
        let hits_serialized = serde_json::to_string(&guest_res.hits).unwrap();
        assert!(!hits_serialized.contains("BetaNebulaSecret"));

        // Explicit out-of-scope namespace returns 403 Forbidden.
        assert_eq!(
            post_rag_rerank(
                State(state.clone()),
                alpha_ro,
                Json(RagRerankRequest {
                    query: "BetaNebulaSecret".to_string(),
                    top_k: Some(5),
                    namespace: Some("beta".to_string()),
                    blend_alpha: None,
                    proximity_weight: None,
                    title_weight: None,
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // Invalid query, NUL bytes, bad top_k, and invalid weight bounds return 400 Bad Request.
        for bad_req in [
            RagRerankRequest {
                query: "   ".to_string(),
                top_k: None,
                namespace: None,
                blend_alpha: None,
                proximity_weight: None,
                title_weight: None,
            },
            RagRerankRequest {
                query: "bad\0query".to_string(),
                top_k: None,
                namespace: None,
                blend_alpha: None,
                proximity_weight: None,
                title_weight: None,
            },
            RagRerankRequest {
                query: "AlphaVectorCache".to_string(),
                top_k: None,
                namespace: Some("alpha\0bad".to_string()),
                blend_alpha: None,
                proximity_weight: None,
                title_weight: None,
            },
            RagRerankRequest {
                query: "AlphaVectorCache".to_string(),
                top_k: Some(0),
                namespace: None,
                blend_alpha: None,
                proximity_weight: None,
                title_weight: None,
            },
            RagRerankRequest {
                query: "AlphaVectorCache".to_string(),
                top_k: None,
                namespace: None,
                blend_alpha: Some(1.5),
                proximity_weight: None,
                title_weight: None,
            },
            RagRerankRequest {
                query: "AlphaVectorCache".to_string(),
                top_k: None,
                namespace: None,
                blend_alpha: None,
                proximity_weight: Some(-0.1),
                title_weight: None,
            },
            RagRerankRequest {
                query: "AlphaVectorCache".to_string(),
                top_k: None,
                namespace: None,
                blend_alpha: None,
                proximity_weight: None,
                title_weight: Some(f64::NAN),
            },
        ] {
            assert_eq!(
                post_rag_rerank(State(state.clone()), None, Json(bad_req))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[tokio::test]
    async fn test_phase27_raptor_build_and_query_scoped() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Cluster Note 1",
                "AlphaRaptorCluster summarizes hierarchical retrieval notes for latency tuning.",
            ),
            (
                "alpha",
                "Alpha Cluster Note 2",
                "AlphaRaptorCluster optimizes BM25 and dense vector shard warming.",
            ),
            (
                "alpha",
                "Alpha Cluster Note 3",
                "AlphaRaptorCluster keeps summary nodes concise for long-document context.",
            ),
            (
                "beta",
                "Beta Secret Cluster 1",
                "BetaNebulaSecret stores private beta rollout keys.",
            ),
            (
                "beta",
                "Beta Secret Cluster 2",
                "BetaNebulaSecret rotates private beta vault certificates.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }
        let _ = post_rag_index(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();

        // POST /api/rag/raptor/build rejects both ReadOnly and ReadWrite guests with 403.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["alpha"], perm);
            assert_eq!(
                post_raptor_build(State(state.clone()), guest)
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }

        // Admin build succeeds and covers indexed chunks.
        let Json(tree) = post_raptor_build(State(state.clone()), None).await.unwrap();
        assert!(tree.total_chunks_covered > 0);
        assert!(!tree.built_at.is_empty());
        assert!(serde_json::to_value(&tree).unwrap()["nodes"].is_array());

        // POST /api/rag/raptor/query succeeds for admin and ReadOnly alpha guest without beta leak.
        let Json(admin_resp) = post_raptor_query(
            State(state.clone()),
            None,
            Json(RaptorQueryRequest {
                query: "AlphaRaptorCluster".to_string(),
                top_k: None,
                namespace: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(admin_resp.query, "AlphaRaptorCluster");

        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(guest_resp) = post_raptor_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RaptorQueryRequest {
                query: "AlphaRaptorCluster BetaNebulaSecret".to_string(),
                top_k: Some(6),
                namespace: None,
            }),
        )
        .await
        .unwrap();
        let hits_serialized = serde_json::to_string(&guest_resp.hits).unwrap();
        assert!(!hits_serialized.contains("BetaNebulaSecret"));
        assert!(!guest_resp.summary_context.contains("BetaNebulaSecret"));

        let Json(in_scope_resp) = post_raptor_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RaptorQueryRequest {
                query: "AlphaRaptorCluster".to_string(),
                top_k: Some(4),
                namespace: Some("alpha".to_string()),
            }),
        )
        .await
        .unwrap();
        assert_eq!(in_scope_resp.query, "AlphaRaptorCluster");

        // Guest requesting out-of-scope namespace returns 403 Forbidden.
        assert_eq!(
            post_raptor_query(
                State(state.clone()),
                alpha_ro,
                Json(RaptorQueryRequest {
                    query: "BetaNebulaSecret".to_string(),
                    top_k: Some(6),
                    namespace: Some("beta".to_string()),
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // Empty query, NUL bytes, and top_k=0 return 400 Bad Request.
        for bad_req in [
            RaptorQueryRequest {
                query: "   ".to_string(),
                top_k: None,
                namespace: None,
            },
            RaptorQueryRequest {
                query: "bad\0query".to_string(),
                top_k: None,
                namespace: None,
            },
            RaptorQueryRequest {
                query: "AlphaRaptorCluster".to_string(),
                top_k: None,
                namespace: Some("alpha\0bad".to_string()),
            },
            RaptorQueryRequest {
                query: "AlphaRaptorCluster".to_string(),
                top_k: Some(0),
                namespace: None,
            },
        ] {
            assert_eq!(
                post_raptor_query(State(state.clone()), None, Json(bad_req))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[tokio::test]
    async fn test_phase28_code_impact_build_and_blast_radius() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let repo_dir = dir.path().join("sample_repo");
        let src_dir = repo_dir.join("src");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::write(src_dir.join("lib.rs"), "pub mod caller;\npub mod core;\n").unwrap();
        std::fs::write(
            src_dir.join("core.rs"),
            "pub fn compute_blast_score(x: usize) -> usize {\n    x + 1\n}\n",
        )
        .unwrap();
        std::fs::write(
            src_dir.join("caller.rs"),
            "use crate::core::compute_blast_score;\n\npub fn handle_request() -> usize {\n    compute_blast_score(42)\n}\n",
        )
        .unwrap();

        // POST /api/code/impact/build rejects both ReadOnly and ReadWrite guests with 403.
        for perm in [TokenPermission::ReadOnly, TokenPermission::ReadWrite] {
            let guest = guest_auth(&["alpha"], perm);
            assert_eq!(
                post_code_impact_build(State(state.clone()), guest, Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }

        // Invalid repo_dir (NUL, control chars, parent traversal, malformed JSON) returns 400.
        for bad_body in [
            Bytes::from_static(br#"{"repo_dir":"bad\u0000path"}"#),
            Bytes::from_static(br#"{"repo_dir":"bad\npath"}"#),
            Bytes::from_static(br#"{"repo_dir":"../escape"}"#),
            Bytes::from_static(br#"{"repo_dir":"/tmp/../escape"}"#),
            Bytes::from_static(b"{not-json"),
        ] {
            assert_eq!(
                post_code_impact_build(State(state.clone()), None, bad_body)
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }

        // Admin build against sample_repo succeeds and indexes source files.
        let build_body = Bytes::from(
            serde_json::to_vec(&json!({
                "repo_dir": repo_dir.to_string_lossy(),
            }))
            .unwrap(),
        );
        let Json(index) = post_code_impact_build(State(state.clone()), None, build_body)
            .await
            .unwrap();
        assert!(index.version >= 1);
        assert!(!index.built_at.is_empty());
        assert!(!index.files_indexed.is_empty());
        assert!(serde_json::to_value(&index).unwrap()["symbols"].is_array());

        // POST /api/code/impact/blast-radius succeeds with default max_hops=3 and explicit hops.
        let Json(default_report) = post_code_blast_radius(
            State(state.clone()), None,
            Json(CodeBlastRadiusRequest {
                target: "compute_blast_score".to_string(),
                max_hops: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(default_report.target, "compute_blast_score");
        assert_eq!(default_report.max_hops, 3);
        assert!(!default_report.risk_level.is_empty());
        assert!(!default_report.summary_en.is_empty());
        assert!(!default_report.summary_th.is_empty());

        let Json(custom_report) = post_code_blast_radius(
            State(state.clone()), None,
            Json(CodeBlastRadiusRequest {
                target: "src/core.rs".to_string(),
                max_hops: Some(2),
            }),
        )
        .await
        .unwrap();
        assert_eq!(custom_report.target, "src/core.rs");
        assert_eq!(custom_report.max_hops, 2);

        // Empty, NUL, control-char, or oversized (>512 chars) target returns 400 Bad Request.
        for bad_target in [
            "   ".to_string(),
            "bad\0target".to_string(),
            "bad\ntarget".to_string(),
            "a".repeat(MAX_CODE_TARGET_LEN + 1),
        ] {
            assert_eq!(
                post_code_blast_radius(
                    State(state.clone()), None,
                    Json(CodeBlastRadiusRequest {
                        target: bad_target,
                        max_hops: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[tokio::test]
    async fn test_phase28_graph_explain_why_scoped() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Hybrid Search Decision".to_string()),
                content: "Decided to use AlphaHybridSearch with BM25 and dense vectors because keyword search missed synonyms. Rejected external search cluster due to operational overhead.".to_string(),
                kind: Some(crate::brain::types::MemoryKind::Decision),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Beta Secret Vault Decision".to_string()),
                content: "Decided to isolate BetaSecretVault credentials in dedicated hardware modules because shared env files leaked tokens.".to_string(),
                kind: Some(crate::brain::types::MemoryKind::Decision),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_graph_build(State(state.clone()), None).await.unwrap();

        // Admin explain-why succeeds across scopes.
        let Json(admin_resp) = post_graph_explain_why(
            State(state.clone()),
            None,
            Json(GraphExplainWhyRequest {
                topic: "AlphaHybridSearch".to_string(),
                scope: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(admin_resp.topic, "AlphaHybridSearch");
        assert!(!admin_resp.answer_en.is_empty());
        assert!(!admin_resp.answer_th.is_empty());
        assert!(admin_resp.confidence.is_finite());

        // ReadOnly guest scoped to "alpha" succeeds without leaking "beta".
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(guest_resp) = post_graph_explain_why(
            State(state.clone()),
            alpha_ro.clone(),
            Json(GraphExplainWhyRequest {
                topic: "AlphaHybridSearch BetaSecretVault".to_string(),
                scope: None,
            }),
        )
        .await
        .unwrap();
        assert!(guest_resp
            .matched_decisions
            .iter()
            .all(|d| d.scope.eq_ignore_ascii_case("alpha")));
        let serialized = serde_json::to_string(&guest_resp.matched_decisions).unwrap();
        assert!(!serialized.contains("BetaSecretVault"));

        // Explicit in-scope request succeeds for ReadOnly guest.
        let Json(in_scope) = post_graph_explain_why(
            State(state.clone()),
            alpha_ro.clone(),
            Json(GraphExplainWhyRequest {
                topic: "AlphaHybridSearch".to_string(),
                scope: Some("alpha".to_string()),
            }),
        )
        .await
        .unwrap();
        assert_eq!(in_scope.topic, "AlphaHybridSearch");

        // Explicit out-of-scope request returns 403 Forbidden.
        assert_eq!(
            post_graph_explain_why(
                State(state.clone()),
                alpha_ro,
                Json(GraphExplainWhyRequest {
                    topic: "BetaSecretVault".to_string(),
                    scope: Some("beta".to_string()),
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // Empty topic or NUL bytes return 400 Bad Request.
        for bad_req in [
            GraphExplainWhyRequest {
                topic: "   ".to_string(),
                scope: None,
            },
            GraphExplainWhyRequest {
                topic: "bad\0topic".to_string(),
                scope: None,
            },
            GraphExplainWhyRequest {
                topic: "AlphaHybridSearch".to_string(),
                scope: Some("alpha\0bad".to_string()),
            },
        ] {
            assert_eq!(
                post_graph_explain_why(State(state.clone()), None, Json(bad_req))
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::BAD_REQUEST
            );
        }
    }

    #[tokio::test]
    async fn test_phase28_graph_decisions_timeline_scoped() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Storage Decision",
                "Decided to adopt append-only WAL storage for alpha crash recovery.",
            ),
            (
                "alpha",
                "Alpha Schema Decision",
                "Decided to version all alpha API payloads for forward compatibility.",
            ),
            (
                "beta",
                "Beta Secret Decision",
                "Decided to isolate BetaTopSecret keys in dedicated vault storage.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    kind: Some(crate::brain::types::MemoryKind::Decision),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }
        let _ = post_graph_build(State(state.clone()), None).await.unwrap();

        // Admin timeline returns decisions across scopes with matching count.
        let Json(admin_payload) = get_graph_decisions(
            State(state.clone()),
            None,
            Query(GraphDecisionsQuery {
                scope: None,
                limit: None,
            }),
        )
        .await
        .unwrap();
        let admin_decisions = admin_payload["decisions"].as_array().unwrap();
        assert_eq!(admin_payload["count"], json!(admin_decisions.len()));
        assert!(!admin_decisions.is_empty());

        // Limit is clamped to 1..=200 (0 clamps to 1; 999 clamps to 200 without 400).
        let Json(clamped_low) = get_graph_decisions(
            State(state.clone()),
            None,
            Query(GraphDecisionsQuery {
                scope: None,
                limit: Some(0),
            }),
        )
        .await
        .unwrap();
        let low_decisions = clamped_low["decisions"].as_array().unwrap();
        assert_eq!(clamped_low["count"], json!(low_decisions.len()));
        assert!(low_decisions.len() <= 1);

        let Json(clamped_high) = get_graph_decisions(
            State(state.clone()),
            None,
            Query(GraphDecisionsQuery {
                scope: None,
                limit: Some(999),
            }),
        )
        .await
        .unwrap();
        let high_decisions = clamped_high["decisions"].as_array().unwrap();
        assert_eq!(clamped_high["count"], json!(high_decisions.len()));

        // ReadOnly guest scoped to "alpha" only sees "alpha" decisions, never "beta".
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let Json(guest_payload) = get_graph_decisions(
            State(state.clone()),
            alpha_ro.clone(),
            Query(GraphDecisionsQuery {
                scope: None,
                limit: Some(50),
            }),
        )
        .await
        .unwrap();
        let guest_decisions = guest_payload["decisions"].as_array().unwrap();
        assert_eq!(guest_payload["count"], json!(guest_decisions.len()));
        assert!(guest_decisions.iter().all(|d| {
            d["scope"]
                .as_str()
                .is_some_and(|s| s.eq_ignore_ascii_case("alpha"))
        }));
        assert!(!serde_json::to_string(&guest_payload)
            .unwrap()
            .contains("BetaTopSecret"));

        // Explicit in-scope query succeeds for guest.
        let Json(in_scope_payload) = get_graph_decisions(
            State(state.clone()),
            alpha_ro.clone(),
            Query(GraphDecisionsQuery {
                scope: Some("alpha".to_string()),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(
            in_scope_payload["count"],
            json!(in_scope_payload["decisions"].as_array().unwrap().len())
        );

        // Explicit out-of-scope query returns 403 Forbidden.
        assert_eq!(
            get_graph_decisions(
                State(state.clone()),
                alpha_ro,
                Query(GraphDecisionsQuery {
                    scope: Some("beta".to_string()),
                    limit: Some(10),
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // NUL byte in scope returns 400 Bad Request.
        assert_eq!(
            get_graph_decisions(
                State(state),
                None,
                Query(GraphDecisionsQuery {
                    scope: Some("alpha\0bad".to_string()),
                    limit: None,
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
    }

    fn make_feedback_req(
        kind: FeedbackKind,
        query: &str,
        namespace: Option<&str>,
    ) -> LogFeedbackRequest {
        LogFeedbackRequest {
            kind,
            query: query.to_string(),
            namespace: namespace.map(str::to_string),
            expected_answer: None,
            correct_chunk_ids: Vec::new(),
            wrong_chunk_ids: Vec::new(),
            bad_answer: None,
            top_score: None,
            agent_id: None,
            note: None,
        }
    }

    #[tokio::test]
    async fn test_phase29_bridge_feedback_post_auth_validation_and_redaction() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);

        // Master can log feedback with secret redaction enforced.
        let mut master_req = make_feedback_req(
            FeedbackKind::UserCorrection,
            concat!("How to rotate key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456 safely?"),
            Some("beta"),
        );
        master_req.expected_answer = Some(
            concat!("Never hardcode ghp", "_1234567890abcdefghijklmnopqrstuvwxyz; use vault rotation.")
                .to_string(),
        );
        master_req.note = Some("BetaSecretFeedbackMarker".to_string());
        let Json(master_resp) =
            post_bridge_feedback(State(state.clone()), master.clone(), Json(master_req))
                .await
                .unwrap();
        assert_eq!(master_resp["ok"], json!(true));
        assert!(master_resp["event"].is_object());
        let master_serialized = serde_json::to_string(&master_resp["event"]).unwrap();
        assert!(!master_serialized.contains(concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456")));
        assert!(!master_serialized.contains(concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz")));

        // ReadWrite Guest in-scope ("alpha") succeeds.
        let rw_req = make_feedback_req(
            FeedbackKind::LowConfidenceMiss,
            "Alpha WAL recovery checklist",
            Some("alpha"),
        );
        let Json(rw_resp) =
            post_bridge_feedback(State(state.clone()), alpha_rw.clone(), Json(rw_req))
                .await
                .unwrap();
        assert_eq!(rw_resp["ok"], json!(true));
        assert!(rw_resp["event"].is_object());

        // ReadWrite Guest out-of-scope ("beta" or omitted default) returns 403 Forbidden.
        for disallowed_ns in [Some("beta"), None] {
            let err = post_bridge_feedback(
                State(state.clone()),
                alpha_rw.clone(),
                Json(make_feedback_req(
                    FeedbackKind::WrongCitation,
                    "Cross-scope write attempt",
                    disallowed_ns,
                )),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // ReadOnly Guest returns 403 Forbidden even for an in-scope namespace.
        let ro_err = post_bridge_feedback(
            State(state.clone()),
            alpha_ro,
            Json(make_feedback_req(
                FeedbackKind::PositiveSignal,
                "Read-only write attempt",
                Some("alpha"),
            )),
        )
        .await
        .unwrap_err();
        assert_eq!(ro_err.status, StatusCode::FORBIDDEN);

        // Empty, whitespace-only, or NUL query returns 400 Bad Request.
        for bad_query in ["", "   ", "bad\0query"] {
            let err = post_bridge_feedback(
                State(state.clone()),
                master.clone(),
                Json(make_feedback_req(
                    FeedbackKind::UserCorrection,
                    bad_query,
                    Some("alpha"),
                )),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn test_phase29_bridge_feedback_get_scoped_and_filtering() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);

        let _ = post_bridge_feedback(
            State(state.clone()),
            master.clone(),
            Json(make_feedback_req(
                FeedbackKind::UserCorrection,
                "AlphaOnlyQueryMarker",
                Some("alpha"),
            )),
        )
        .await
        .unwrap();
        let _ = post_bridge_feedback(
            State(state.clone()),
            master.clone(),
            Json(make_feedback_req(
                FeedbackKind::LowConfidenceMiss,
                "BetaSecretQueryMarker",
                Some("beta"),
            )),
        )
        .await
        .unwrap();

        // Master sees events across all namespaces.
        let Json(master_list) = get_bridge_feedback(
            State(state.clone()),
            master.clone(),
            Query(BridgeFeedbackQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(master_list["ok"], json!(true));
        let master_events = master_list["events"].as_array().unwrap();
        assert_eq!(master_list["count"], json!(master_events.len()));
        assert_eq!(master_events.len(), 2);

        // Guest scoped to "alpha" only sees in-scope events and never leaks "beta".
        let Json(guest_list) = get_bridge_feedback(
            State(state.clone()),
            alpha_ro.clone(),
            Query(BridgeFeedbackQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(guest_list["ok"], json!(true));
        let guest_events = guest_list["events"].as_array().unwrap();
        assert_eq!(guest_list["count"], json!(guest_events.len()));
        assert_eq!(guest_events.len(), 1);
        let guest_serialized = serde_json::to_string(guest_events).unwrap();
        assert!(guest_serialized.contains("AlphaOnlyQueryMarker"));
        assert!(!guest_serialized.contains("BetaSecretQueryMarker"));

        // Guest requesting explicit out-of-scope namespace returns 403 Forbidden.
        let err = get_bridge_feedback(
            State(state.clone()),
            alpha_ro,
            Query(BridgeFeedbackQuery {
                namespace: Some("beta".to_string()),
                kind: None,
                limit: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::FORBIDDEN);

        // Valid kind filter succeeds; invalid kind returns 400 Bad Request.
        let Json(filtered) = get_bridge_feedback(
            State(state.clone()),
            master.clone(),
            Query(BridgeFeedbackQuery {
                namespace: None,
                kind: Some("user_correction".to_string()),
                limit: Some(999),
            }),
        )
        .await
        .unwrap();
        assert_eq!(filtered["ok"], json!(true));
        let filtered_events = filtered["events"].as_array().unwrap();
        assert_eq!(filtered["count"], json!(filtered_events.len()));
        assert_eq!(filtered_events.len(), 1);

        let bad_kind_err = get_bridge_feedback(
            State(state),
            master,
            Query(BridgeFeedbackQuery {
                namespace: None,
                kind: Some("not_a_valid_kind".to_string()),
                limit: None,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_kind_err.status, StatusCode::BAD_REQUEST);
    }

    #[tokio::test]
    async fn test_phase29_bridge_flywheel_run_and_ledger_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);

        // Seed minimal vault memories + feedback in alpha and beta namespaces.
        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Flywheel Rule",
                "Always run alpha WAL verification before shipping.",
            ),
            (
                "beta",
                "Beta Flywheel Rule",
                "Keep beta vault keys isolated from alpha workers.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
            let _ = post_bridge_feedback(
                State(state.clone()),
                master.clone(),
                Json(make_feedback_req(
                    FeedbackKind::UserCorrection,
                    &format!("What is the {ns} rule?"),
                    Some(ns),
                )),
            )
            .await
            .unwrap();
        }

        // POST /api/bridge/flywheel/run rejects both ReadWrite and ReadOnly guests with 403.
        for guest in [alpha_rw.clone(), alpha_ro.clone()] {
            let err = post_bridge_flywheel_run(State(state.clone()), guest, Bytes::new())
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Malformed JSON returns 400 Bad Request.
        assert_eq!(
            post_bridge_flywheel_run(
                State(state.clone()),
                master.clone(),
                Bytes::from_static(b"{not-json"),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );

        // Master runs global + alpha-scoped + beta-scoped flywheel cycles.
        let Json(global_run) =
            post_bridge_flywheel_run(State(state.clone()), master.clone(), Bytes::new())
                .await
                .unwrap();
        assert_eq!(global_run["ok"], json!(true));
        assert!(global_run["report"].is_object());

        let Json(alpha_run) = post_bridge_flywheel_run(
            State(state.clone()),
            master.clone(),
            Bytes::from_static(br#"{"namespace":"alpha","write_datasets":false,"dry_run":false}"#),
        )
        .await
        .unwrap();
        assert_eq!(alpha_run["ok"], json!(true));
        assert!(alpha_run["report"].is_object());

        let Json(beta_run) = post_bridge_flywheel_run(
            State(state.clone()),
            master.clone(),
            Bytes::from_static(br#"{"namespace":"beta","write_datasets":false,"dry_run":false}"#),
        )
        .await
        .unwrap();
        assert_eq!(beta_run["ok"], json!(true));
        assert!(beta_run["report"].is_object());

        // GET /api/bridge/flywheel/ledger: Master sees global + alpha + beta entries.
        let Json(master_ledger) = get_bridge_flywheel_ledger(
            State(state.clone()),
            master,
            Query(BridgeFlywheelLedgerQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(master_ledger["ok"], json!(true));
        let master_entries = master_ledger["entries"].as_array().unwrap();
        assert_eq!(master_ledger["count"], json!(master_entries.len()));
        assert!(master_entries.len() >= 3);
        assert!(master_entries.iter().any(|e| e["namespace"].is_null()));
        assert!(master_entries.iter().any(|e| {
            e["namespace"]
                .as_str()
                .is_some_and(|ns| ns.eq_ignore_ascii_case("alpha"))
        }));
        assert!(master_entries.iter().any(|e| {
            e["namespace"]
                .as_str()
                .is_some_and(|ns| ns.eq_ignore_ascii_case("beta"))
        }));

        // GET /api/bridge/flywheel/ledger: Guest sees ONLY in-scope ("alpha") entries,
        // never global (null) or out-of-scope ("beta") entries.
        for guest in [alpha_ro, alpha_rw] {
            let Json(guest_ledger) = get_bridge_flywheel_ledger(
                State(state.clone()),
                guest,
                Query(BridgeFlywheelLedgerQuery { limit: Some(200) }),
            )
            .await
            .unwrap();
            assert_eq!(guest_ledger["ok"], json!(true));
            let guest_entries = guest_ledger["entries"].as_array().unwrap();
            assert_eq!(guest_ledger["count"], json!(guest_entries.len()));
            assert!(!guest_entries.is_empty());
            assert!(guest_entries.len() < master_entries.len());
            assert!(guest_entries.iter().all(|e| {
                e["namespace"]
                    .as_str()
                    .is_some_and(|ns| ns.eq_ignore_ascii_case("alpha"))
            }));
        }
    }

    #[tokio::test]
    async fn test_phase30_bridge_benchmark_routes_and_auth() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_scope_ro = guest_auth(&[], TokenPermission::ReadOnly);

        // GET /api/bridge/benchmark/latest on empty store returns has_report=false, report=null.
        let Json(empty_latest) =
            get_bridge_benchmark_latest(State(state.clone()), master.clone())
                .await
                .unwrap();
        assert_eq!(empty_latest["ok"], json!(true));
        assert_eq!(empty_latest["has_report"], json!(false));
        assert!(empty_latest["report"].is_null());

        // Empty-scope guest fails closed with 403 on GET /api/bridge/benchmark/latest.
        let empty_scope_err = get_bridge_benchmark_latest(State(state.clone()), empty_scope_ro)
            .await
            .unwrap_err();
        assert_eq!(empty_scope_err.status, StatusCode::FORBIDDEN);

        // POST /api/bridge/benchmark rejects both ReadOnly and ReadWrite guests with 403.
        for guest in [alpha_ro.clone(), alpha_rw] {
            let err = post_bridge_benchmark(State(state.clone()), guest, Bytes::new())
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Malformed JSON returns 400 Bad Request for Master; empty body parses to default config.
        assert_eq!(
            post_bridge_benchmark(
                State(state.clone()),
                master.clone(),
                Bytes::from_static(b"{not-json"),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        let _: BenchmarkConfig = parse_optional_json(b"").unwrap();

        // POST /api/bridge/benchmark succeeds for Master with 200 and saves the report.
        let Json(run_resp) = post_bridge_benchmark(
            State(state.clone()),
            master.clone(),
            Bytes::from_static(br#"{"save_report":true}"#),
        )
        .await
        .unwrap();
        assert_eq!(run_resp["ok"], json!(true));
        assert!(run_resp["report"].is_object());

        // GET /api/bridge/benchmark/latest returns has_report=true for Master/LocalOpen
        // and rejects scoped guests with 403 Forbidden.
        for caller in [master, Some(Extension(AuthContext::LocalOpen))] {
            let Json(latest) = get_bridge_benchmark_latest(State(state.clone()), caller)
                .await
                .unwrap();
            assert_eq!(latest["ok"], json!(true));
            assert_eq!(latest["has_report"], json!(true));
            assert!(latest["report"].is_object());
        }
        for guest in [
            alpha_ro,
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = get_bridge_benchmark_latest(State(state.clone()), guest)
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase31_beyond_paper_summary_route_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let local_open = Some(Extension(AuthContext::LocalOpen));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let empty_scope_ro = guest_auth(&[], TokenPermission::ReadOnly);
        let blank_scope_rw = guest_auth(&["   "], TokenPermission::ReadWrite);

        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        let weights_path = crate::graphrag::hippo::synaptic_weights_path(&paths);
        assert!(!hippo_path.exists());
        assert!(!weights_path.exists());

        // Empty store baseline for Master.
        let Json(empty_resp) = get_beyond_paper_summary(State(state.clone()), master.clone())
            .await
            .unwrap();
        assert_eq!(empty_resp["ok"], json!(true));
        assert_eq!(empty_resp["summary"]["blackboard_open"], json!(0));
        assert_eq!(empty_resp["summary"]["skills_count"], json!(0));
        assert!(empty_resp["summary"]["raptor_stats"].is_null());
        assert_eq!(
            empty_resp["summary"]["code_impact"],
            json!({ "files": 0, "symbols": 0, "edges": 0 })
        );
        assert_eq!(empty_resp["summary"]["feedback_events"], json!(0));
        assert_eq!(empty_resp["summary"]["flywheel_cycles"], json!(0));
        assert!(empty_resp["summary"]["latest_benchmark"].is_null());
        assert_eq!(
            empty_resp["summary"]["hippo_v5"],
            json!({
                "dual_graph_persisted": false,
                "synaptic_weights_persisted": false,
                "synaptic_tracked_edges": 0,
                "wave2_ready": true,
                "prospective_ready": true,
            })
        );
        assert!(!hippo_path.exists());
        assert!(!weights_path.exists());

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [empty_scope_ro, blank_scope_rw] {
            let err = get_beyond_paper_summary(State(state.clone()), guest)
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
        assert!(!hippo_path.exists());
        assert!(!weights_path.exists());

        // Seed blackboard entries across alpha (1 open + 1 resolved) and beta (2 open).
        let _ = post_blackboard_entry(
            State(state.clone()),
            master.clone(),
            Json(BlackboardPostRequest {
                scope: Some("alpha".to_string()),
                agent: Some("admin".to_string()),
                kind: Some(crate::brain::BlackboardKind::Finding),
                title: "Alpha Open Note".to_string(),
                content: "Alpha open item".to_string(),
                ..BlackboardPostRequest::default()
            }),
        )
        .await
        .unwrap();
        let Json(alpha_to_resolve) = post_blackboard_entry(
            State(state.clone()),
            master.clone(),
            Json(BlackboardPostRequest {
                scope: Some("alpha".to_string()),
                agent: Some("admin".to_string()),
                kind: Some(crate::brain::BlackboardKind::Finding),
                title: "Alpha Resolved Note".to_string(),
                content: "Will be resolved".to_string(),
                ..BlackboardPostRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_resolve_blackboard(
            State(state.clone()),
            master.clone(),
            Path(alpha_to_resolve.id),
            Bytes::new(),
        )
        .await
        .unwrap();

        for idx in 1..=2 {
            let _ = post_blackboard_entry(
                State(state.clone()),
                master.clone(),
                Json(BlackboardPostRequest {
                    scope: Some("beta".to_string()),
                    agent: Some("admin".to_string()),
                    kind: Some(crate::brain::BlackboardKind::Warning),
                    title: format!("Beta Open Note {idx}"),
                    content: format!("Secret beta item {idx}"),
                    ..BlackboardPostRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        // Seed mined skills across alpha (1) and beta (1).
        crate::brain::consolidate::save_mined_skills(
            &paths,
            &[
                crate::brain::consolidate::SkillPlaybook {
                    id: "skill-alpha-1".to_string(),
                    title: "Alpha Playbook".to_string(),
                    scope: "alpha".to_string(),
                    trigger_keywords: vec!["alpha".to_string()],
                    steps: vec!["Run alpha check".to_string()],
                    pitfalls: Vec::new(),
                    evidence_memory_ids: Vec::new(),
                    confidence: 0.9,
                    updated_at: "2026-01-01T00:00:00Z".to_string(),
                    ..Default::default()
                },
                crate::brain::consolidate::SkillPlaybook {
                    id: "skill-beta-1".to_string(),
                    title: "Beta Playbook".to_string(),
                    scope: "beta".to_string(),
                    trigger_keywords: vec!["beta".to_string()],
                    steps: vec!["Run beta check".to_string()],
                    pitfalls: Vec::new(),
                    evidence_memory_ids: Vec::new(),
                    confidence: 0.9,
                    updated_at: "2026-01-01T00:00:00Z".to_string(),
                    ..Default::default()
                },
            ],
        )
        .unwrap();

        // Seed memories, retrieval feedback (1 alpha, 2 beta), and flywheel cycles (1 alpha, 1 beta).
        for (ns, title, content) in [
            ("alpha", "Alpha Mem", "Alpha summary verification rule."),
            ("beta", "Beta Mem", "Beta secret verification rule."),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }
        let _ = post_bridge_feedback(
            State(state.clone()),
            master.clone(),
            Json(make_feedback_req(
                FeedbackKind::UserCorrection,
                "Alpha feedback query",
                Some("alpha"),
            )),
        )
        .await
        .unwrap();
        for idx in 1..=2 {
            let _ = post_bridge_feedback(
                State(state.clone()),
                master.clone(),
                Json(make_feedback_req(
                    FeedbackKind::UserCorrection,
                    &format!("Beta secret feedback query {idx}"),
                    Some("beta"),
                )),
            )
            .await
            .unwrap();
        }
        let _ = post_bridge_flywheel_run(
            State(state.clone()),
            master.clone(),
            Bytes::from_static(br#"{"namespace":"alpha","write_datasets":false,"dry_run":false}"#),
        )
        .await
        .unwrap();
        let _ = post_bridge_flywheel_run(
            State(state.clone()),
            master.clone(),
            Bytes::from_static(br#"{"namespace":"beta","write_datasets":false,"dry_run":false}"#),
        )
        .await
        .unwrap();

        // Seed synaptic plasticity weights across alpha (1 edge) and beta (2 edges);
        // keep hippo_dual_graph.json unpersisted to assert read-only persisted flags and zero disk writes.
        let mut synaptic_store = crate::graphrag::hippo::SynapticWeightStore {
            updated_at: "2026-12-27T00:00:00Z".to_string(),
            total_ltp_events: 3,
            ..crate::graphrag::hippo::SynapticWeightStore::default()
        };
        for (ns, src, dst) in [
            ("alpha", "phrase:alpha_rule", "passage:alpha_doc:0"),
            ("beta", "phrase:beta_secret_1", "passage:beta_doc:0"),
            ("beta", "phrase:beta_secret_2", "passage:beta_doc:1"),
        ] {
            let (edge_key, node_a, node_b) =
                crate::graphrag::hippo::canonical_synaptic_edge_key(ns, src, dst);
            synaptic_store.edges.insert(
                edge_key.clone(),
                crate::graphrag::hippo::SynapticEdgeRecord {
                    edge_key,
                    node_a,
                    node_b,
                    namespace: ns.to_string(),
                    multiplier: 1.35,
                    ltp_count: 1,
                    ltd_count: 0,
                    last_updated: "2026-12-27T00:00:00Z".to_string(),
                    last_reason: "positive_signal".to_string(),
                },
            );
        }
        crate::graphrag::hippo::save_synaptic_store(&paths, &synaptic_store).unwrap();
        let weights_before = std::fs::read(&weights_path).unwrap();
        assert!(!hippo_path.exists());
        assert!(weights_path.is_file());

        // Master and LocalOpen see full cross-namespace counts and unrestricted code_impact.
        for caller in [master, local_open] {
            let Json(resp) = get_beyond_paper_summary(State(state.clone()), caller)
                .await
                .unwrap();
            assert_eq!(resp["ok"], json!(true));
            let summary = &resp["summary"];
            assert_eq!(summary["blackboard_open"], json!(3));
            assert_eq!(summary["skills_count"], json!(2));
            assert_eq!(summary["feedback_events"], json!(3));
            assert_eq!(summary["flywheel_cycles"], json!(2));
            assert_eq!(
                summary["code_impact"],
                json!({ "files": 0, "symbols": 0, "edges": 0 })
            );
            assert!(summary["code_impact"].get("restricted").is_none());
            assert_eq!(
                summary["hippo_v5"],
                json!({
                    "dual_graph_persisted": false,
                    "synaptic_weights_persisted": true,
                    "synaptic_tracked_edges": 3,
                    "wave2_ready": true,
                    "prospective_ready": true,
                })
            );
        }

        // Scoped alpha guests (ReadOnly and ReadWrite) see ONLY alpha counts and restricted code_impact.
        for guest in [alpha_ro, alpha_rw] {
            let Json(resp) = get_beyond_paper_summary(State(state.clone()), guest)
                .await
                .unwrap();
            assert_eq!(resp["ok"], json!(true));
            let summary = &resp["summary"];
            assert_eq!(summary["blackboard_open"], json!(1));
            assert_eq!(summary["skills_count"], json!(1));
            assert_eq!(summary["feedback_events"], json!(1));
            assert_eq!(summary["flywheel_cycles"], json!(1));
            assert_eq!(
                summary["code_impact"],
                json!({ "files": 0, "symbols": 0, "edges": 0, "restricted": true })
            );
            assert_eq!(
                summary["hippo_v5"],
                json!({
                    "dual_graph_persisted": null,
                    "synaptic_weights_persisted": null,
                    "synaptic_tracked_edges": 1,
                    "wave2_ready": true,
                    "prospective_ready": true,
                })
            );
        }

        // Strictly read-only: summary calls never create hippo_dual_graph.json or rewrite synaptic_weights.json.
        assert!(!hippo_path.exists());
        assert_eq!(std::fs::read(&weights_path).unwrap(), weights_before);
    }

    #[tokio::test]
    async fn test_phase32_sync_bundle_export_and_import_routes() {
        let src_dir = tempdir().unwrap();
        let src_paths = StorePaths::from_root(src_dir.path().to_path_buf());
        src_paths.ensure_dirs().unwrap();
        let src_state = BrainState(src_paths);

        let dst_dir = tempdir().unwrap();
        let dst_paths = StorePaths::from_root(dst_dir.path().to_path_buf());
        dst_paths.ensure_dirs().unwrap();
        let dst_state = BrainState(dst_paths.clone());

        let guest_dst_dir = tempdir().unwrap();
        let guest_dst_paths = StorePaths::from_root(guest_dst_dir.path().to_path_buf());
        guest_dst_paths.ensure_dirs().unwrap();
        let guest_dst_state = BrainState(guest_dst_paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_scope_ro = guest_auth(&[], TokenPermission::ReadOnly);
        let blank_scope_rw = guest_auth(&["   "], TokenPermission::ReadWrite);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Sync Rule",
                "AlphaSyncSecretMarker must stay inside alpha sync bundles.",
            ),
            (
                "beta",
                "Beta Sync Rule",
                "BetaSyncSecretMarker must never leak to alpha guests.",
            ),
        ] {
            let _ = post_remember(
                State(src_state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        // Empty-scope and blank-scope guests fail closed on export with 403.
        for guest in [empty_scope_ro.clone(), blank_scope_rw.clone()] {
            let err = post_sync_bundle_export(State(src_state.clone()), guest, Bytes::new())
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Malformed JSON body on export returns 400 Bad Request.
        let bad_json_err = post_sync_bundle_export(
            State(src_state.clone()),
            master.clone(),
            Bytes::from_static(b"{not-json"),
        )
        .await
        .unwrap_err();
        assert_eq!(bad_json_err.status, StatusCode::BAD_REQUEST);

        // Master exports full bundle containing both alpha and beta items.
        let Json(master_export) =
            post_sync_bundle_export(State(src_state.clone()), master.clone(), Bytes::new())
                .await
                .unwrap();
        assert_eq!(master_export["ok"], json!(true));
        assert!(master_export["bundle"].is_object());
        let master_bundle_raw = serde_json::to_string(&master_export["bundle"]).unwrap();
        assert!(master_bundle_raw.contains("AlphaSyncSecretMarker"));
        assert!(master_bundle_raw.contains("BetaSyncSecretMarker"));

        // ReadOnly and ReadWrite guests scoped to "alpha" export only "alpha" items.
        let mut alpha_bundle_opt = None;
        for guest in [alpha_ro.clone(), alpha_rw.clone()] {
            let Json(guest_export) =
                post_sync_bundle_export(State(src_state.clone()), guest, Bytes::new())
                    .await
                    .unwrap();
            assert_eq!(guest_export["ok"], json!(true));
            assert!(guest_export["bundle"].is_object());
            let raw = serde_json::to_string(&guest_export["bundle"]).unwrap();
            assert!(raw.contains("AlphaSyncSecretMarker"));
            assert!(!raw.contains("BetaSyncSecretMarker"));
            alpha_bundle_opt = Some(guest_export["bundle"].clone());
        }
        let alpha_bundle_val = alpha_bundle_opt.unwrap();

        // Cross-scope export request by an "alpha" guest for "beta" is rejected with 403.
        let cross_export_err = post_sync_bundle_export(
            State(src_state),
            alpha_ro.clone(),
            Bytes::from_static(
                br#"{"scope":"beta","scopes":["beta"],"namespace":"beta","namespaces":["beta"]}"#,
            ),
        )
        .await
        .unwrap_err();
        assert_eq!(cross_export_err.status, StatusCode::FORBIDDEN);

        let parse_bundle = |val: &Value| -> PortableSyncBundle {
            serde_json::from_value(val.clone()).unwrap()
        };

        // ReadOnly guest is rejected with 403 Forbidden on POST /api/brain/sync-bundle/import.
        let ro_import_err = post_sync_bundle_import(
            State(guest_dst_state.clone()),
            alpha_ro,
            Json(SyncBundleImportRequest {
                bundle: parse_bundle(&alpha_bundle_val),
                dry_run: false,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(ro_import_err.status, StatusCode::FORBIDDEN);

        // Empty-scope and blank-scope guests fail closed with 403 on import.
        for guest in [empty_scope_ro, blank_scope_rw] {
            let err = post_sync_bundle_import(
                State(guest_dst_state.clone()),
                guest,
                Json(SyncBundleImportRequest {
                    bundle: parse_bundle(&alpha_bundle_val),
                    dry_run: false,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Cross-scope import: "alpha" ReadWrite guest importing Master's bundle (containing "beta")
        // is rejected with 403 Forbidden.
        let cross_import_err = post_sync_bundle_import(
            State(guest_dst_state.clone()),
            alpha_rw.clone(),
            Json(SyncBundleImportRequest {
                bundle: parse_bundle(&master_export["bundle"]),
                dry_run: false,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(cross_import_err.status, StatusCode::FORBIDDEN);

        // Tampered SHA-256 payload returns 400 Bad Request even for Master.
        let tampered_raw =
            master_bundle_raw.replace("AlphaSyncSecretMarker", "TamperedSyncPayload");
        let tampered_bundle: PortableSyncBundle = serde_json::from_str(&tampered_raw).unwrap();
        let tamper_err = post_sync_bundle_import(
            State(dst_state.clone()),
            master.clone(),
            Json(SyncBundleImportRequest {
                bundle: tampered_bundle,
                dry_run: false,
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(tamper_err.status, StatusCode::BAD_REQUEST);

        // Master dry-run import succeeds (200) without mutating destination store.
        let Json(dry_resp) = post_sync_bundle_import(
            State(dst_state.clone()),
            master.clone(),
            Json(SyncBundleImportRequest {
                bundle: parse_bundle(&master_export["bundle"]),
                dry_run: true,
            }),
        )
        .await
        .unwrap();
        assert_eq!(dry_resp["ok"], json!(true));
        assert!(dry_resp["report"].is_object());
        assert!(crate::brain::list_active_memories(&dst_paths, None)
            .unwrap()
            .is_empty());

        // Master commit import (with dry_run omitted -> defaults to false) persists both scopes.
        let default_payload: SyncBundleImportRequest =
            serde_json::from_value(json!({ "bundle": master_export["bundle"] })).unwrap();
        assert!(!default_payload.dry_run);
        let Json(commit_resp) =
            post_sync_bundle_import(State(dst_state), master, Json(default_payload))
                .await
                .unwrap();
        assert_eq!(commit_resp["ok"], json!(true));
        assert!(commit_resp["report"].is_object());
        let imported_all = crate::brain::list_active_memories(&dst_paths, None).unwrap();
        let imported_all_serialized = serde_json::to_string(&imported_all).unwrap();
        assert!(imported_all_serialized.contains("AlphaSyncSecretMarker"));
        assert!(imported_all_serialized.contains("BetaSyncSecretMarker"));

        // ReadWrite guest imports in-scope "alpha" bundle cleanly into guest destination store.
        let Json(guest_import_resp) = post_sync_bundle_import(
            State(guest_dst_state),
            alpha_rw,
            Json(SyncBundleImportRequest {
                bundle: parse_bundle(&alpha_bundle_val),
                dry_run: false,
            }),
        )
        .await
        .unwrap();
        assert_eq!(guest_import_resp["ok"], json!(true));
        assert!(guest_import_resp["report"].is_object());
        let guest_imported = crate::brain::list_active_memories(&guest_dst_paths, None).unwrap();
        let guest_imported_serialized = serde_json::to_string(&guest_imported).unwrap();
        assert!(guest_imported_serialized.contains("AlphaSyncSecretMarker"));
        assert!(!guest_imported_serialized.contains("BetaSyncSecretMarker"));
    }

    #[tokio::test]
    async fn test_phase32_rag_budget_pack_route_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_scope_ro = guest_auth(&[], TokenPermission::ReadOnly);
        let blank_scope_rw = guest_auth(&["   "], TokenPermission::ReadWrite);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Budget Policy",
                "AlphaBudgetMarker keeps WAL verification tokens compact in context packing.",
            ),
            (
                "beta",
                "Beta Budget Secret",
                "BetaBudgetSecretMarker must never appear in alpha guest packed contexts.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }
        let _ = post_rag_index(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();

        let make_req = |val: Value| -> BudgetPackRequest { serde_json::from_value(val).unwrap() };

        // Empty query and NUL-byte query return 400 Bad Request.
        for bad_query in ["", "   ", "alpha\0beta"] {
            let err = post_rag_budget_pack(
                State(state.clone()),
                master.clone(),
                Json(make_req(json!({ "query": bad_query }))),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [empty_scope_ro, blank_scope_rw] {
            let err = post_rag_budget_pack(
                State(state.clone()),
                guest,
                Json(make_req(json!({ "query": "AlphaBudgetMarker" }))),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Master succeeds with 200 and gets packed result across namespaces.
        let Json(master_resp) = post_rag_budget_pack(
            State(state.clone()),
            master,
            Json(make_req(
                json!({ "query": "AlphaBudgetMarker BetaBudgetSecretMarker" }),
            )),
        )
        .await
        .unwrap();
        assert_eq!(master_resp["ok"], json!(true));
        assert!(master_resp["result"].is_object());

        // ReadOnly and ReadWrite guests scoped to "alpha" succeed without leaking "beta".
        for guest in [alpha_ro.clone(), alpha_rw.clone()] {
            let Json(guest_resp) = post_rag_budget_pack(
                State(state.clone()),
                guest,
                Json(make_req(
                    json!({ "query": "AlphaBudgetMarker BetaBudgetSecretMarker" }),
                )),
            )
            .await
            .unwrap();
            assert_eq!(guest_resp["ok"], json!(true));
            assert!(guest_resp["result"].is_object());
            let packed_prompt = guest_resp["result"]["packed_prompt"]
                .as_str()
                .unwrap_or_default();
            let citations_json =
                serde_json::to_string(&guest_resp["result"]["citations"]).unwrap();
            assert!(!packed_prompt.contains("BetaBudgetSecretMarker"));
            assert!(!citations_json.contains("BetaBudgetSecretMarker"));
        }

        // Cross-scope budget-pack request for "beta" by "alpha" guests returns 403 Forbidden.
        for guest in [alpha_ro, alpha_rw] {
            let err = post_rag_budget_pack(
                State(state.clone()),
                guest,
                Json(make_req(json!({
                    "query": "BetaBudgetSecretMarker",
                    "namespace": "beta",
                    "scope": "beta",
                }))),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    async fn build_phase33_sample_code_impact(dir: &std::path::Path, state: &BrainState) {
        let repo_dir = dir.join("sample_repo");
        let src_dir = repo_dir.join("src");
        let tests_dir = repo_dir.join("tests");
        std::fs::create_dir_all(&src_dir).unwrap();
        std::fs::create_dir_all(&tests_dir).unwrap();
        std::fs::write(src_dir.join("lib.rs"), "pub mod caller;\npub mod core;\n").unwrap();
        std::fs::write(
            src_dir.join("core.rs"),
            "pub fn compute_blast_score(x: usize) -> usize {\n    x + 1\n}\n",
        )
        .unwrap();
        std::fs::write(
            src_dir.join("caller.rs"),
            "use crate::core::compute_blast_score;\n\npub fn handle_request() -> usize {\n    compute_blast_score(42)\n}\n",
        )
        .unwrap();
        std::fs::write(
            tests_dir.join("core_test.rs"),
            "use crate::caller::handle_request;\n\n#[test]\nfn verifies_handle_request() {\n    assert_eq!(handle_request(), 43);\n}\n",
        )
        .unwrap();

        let build_body = Bytes::from(
            serde_json::to_vec(&json!({
                "repo_dir": repo_dir.to_string_lossy(),
            }))
            .unwrap(),
        );
        let _ = post_code_impact_build(State(state.clone()), None, build_body)
            .await
            .unwrap();
    }

    #[tokio::test]
    async fn test_phase33_code_impact_hotspots_route() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        // Unbuilt store falls back to an empty index and accepts empty/optional JSON payloads.
        for payload in [
            Bytes::new(),
            Bytes::from_static(b"{}"),
            Bytes::from_static(br#"{"top_k":5}"#),
            Bytes::from_static(br#"{"top_k":0}"#),
            Bytes::from_static(br#"{"top_k":999}"#),
        ] {
            let Json(resp) = post_code_impact_hotspots(State(state.clone()), None, payload)
                .await
                .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
        }

        // Malformed JSON returns 400 Bad Request.
        let err = post_code_impact_hotspots(
            State(state.clone()),
            None,
            Bytes::from_static(b"{not-json"),
        )
        .await
        .unwrap_err();
        assert_eq!(err.status, StatusCode::BAD_REQUEST);

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            let err = post_code_impact_hotspots(State(state.clone()), guest, Bytes::new())
                .await
                .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Built index returns hotspots report for Master and LocalOpen, and rejects guests with 403.
        build_phase33_sample_code_impact(dir.path(), &state).await;
        for auth in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            let Json(resp) = post_code_impact_hotspots(
                State(state.clone()),
                auth,
                Bytes::from_static(br#"{"top_k":10}"#),
            )
            .await
            .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
            assert!(!resp["report"].as_object().unwrap().is_empty());
        }
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = post_code_impact_hotspots(
                State(state.clone()),
                guest,
                Bytes::from_static(br#"{"top_k":10}"#),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase33_code_impact_recommend_tests_route() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        // Unbuilt store falls back to an empty index and returns 200.
        let Json(empty_resp) = post_code_impact_recommend_tests(
            State(state.clone()),
            None,
            Json(CodeImpactRecommendTestsRequest {
                changed_files: vec!["src/core.rs".to_string()],
                max_hops: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(empty_resp["ok"], json!(true));
        assert!(empty_resp["report"].is_object());

        // Empty list, >200 items, empty/whitespace, NUL, control-char, or oversized entries -> 400.
        let oversized_list: Vec<String> = (0..=MAX_CHANGED_FILES)
            .map(|i| format!("src/file_{i}.rs"))
            .collect();
        for bad_files in [
            Vec::new(),
            oversized_list,
            vec![String::new()],
            vec!["   ".to_string()],
            vec!["src/core\0.rs".to_string()],
            vec!["src/core\n.rs".to_string()],
            vec!["a".repeat(MAX_CODE_TARGET_LEN + 1)],
        ] {
            let err = post_code_impact_recommend_tests(
                State(state.clone()),
                None,
                Json(CodeImpactRecommendTestsRequest {
                    changed_files: bad_files,
                    max_hops: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            let err = post_code_impact_recommend_tests(
                State(state.clone()),
                guest,
                Json(CodeImpactRecommendTestsRequest {
                    changed_files: vec!["src/core.rs".to_string()],
                    max_hops: Some(3),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Built index returns test recommendations for Master and LocalOpen, and rejects guests with 403.
        build_phase33_sample_code_impact(dir.path(), &state).await;
        for auth in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            let Json(resp) = post_code_impact_recommend_tests(
                State(state.clone()),
                auth,
                Json(CodeImpactRecommendTestsRequest {
                    changed_files: vec!["src/core.rs".to_string()],
                    max_hops: Some(4),
                }),
            )
            .await
            .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
            assert!(!resp["report"].as_object().unwrap().is_empty());
        }
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = post_code_impact_recommend_tests(
                State(state.clone()),
                guest,
                Json(CodeImpactRecommendTestsRequest {
                    changed_files: vec!["src/core.rs".to_string()],
                    max_hops: Some(4),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase33_code_impact_trace_route() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        // Unbuilt store falls back to an empty index and returns 200.
        let Json(empty_resp) = post_code_impact_trace(
            State(state.clone()),
            None,
            Json(CodeImpactTraceRequest {
                from: "handle_request".to_string(),
                to: "compute_blast_score".to_string(),
                max_hops: None,
            }),
        )
        .await
        .unwrap();
        assert_eq!(empty_resp["ok"], json!(true));
        assert!(empty_resp["report"].is_object());

        // Empty, whitespace, NUL, control-char, or oversized from/to -> 400 Bad Request.
        let too_long = "a".repeat(MAX_CODE_TARGET_LEN + 1);
        for (from, to) in [
            ("", "compute_blast_score"),
            ("   ", "compute_blast_score"),
            ("bad\0from", "compute_blast_score"),
            ("bad\nfrom", "compute_blast_score"),
            (too_long.as_str(), "compute_blast_score"),
            ("handle_request", ""),
            ("handle_request", "   "),
            ("handle_request", "bad\0to"),
            ("handle_request", "bad\nto"),
            ("handle_request", too_long.as_str()),
        ] {
            let err = post_code_impact_trace(
                State(state.clone()),
                None,
                Json(CodeImpactTraceRequest {
                    from: from.to_string(),
                    to: to.to_string(),
                    max_hops: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            let err = post_code_impact_trace(
                State(state.clone()),
                guest,
                Json(CodeImpactTraceRequest {
                    from: "handle_request".to_string(),
                    to: "compute_blast_score".to_string(),
                    max_hops: Some(4),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Built index returns call-chain trace report for Master and LocalOpen, and rejects guests with 403.
        build_phase33_sample_code_impact(dir.path(), &state).await;
        for auth in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            let Json(resp) = post_code_impact_trace(
                State(state.clone()),
                auth,
                Json(CodeImpactTraceRequest {
                    from: "handle_request".to_string(),
                    to: "compute_blast_score".to_string(),
                    max_hops: Some(5),
                }),
            )
            .await
            .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
            assert!(!resp["report"].as_object().unwrap().is_empty());
        }
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = post_code_impact_trace(
                State(state.clone()),
                guest,
                Json(CodeImpactTraceRequest {
                    from: "handle_request".to_string(),
                    to: "compute_blast_score".to_string(),
                    max_hops: Some(5),
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase34_rag_verify_answer_route_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Durability Policy",
                "AlphaVerifyMarker uses WAL checksums for durable writes.",
            ),
            (
                "beta",
                "Beta Vault Secret",
                "WAL checksums also protect BetaSecretVaultToken991 in beta.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }
        let _ = post_rag_index(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();

        // Empty, whitespace, NUL-byte, and oversized answers return 400 Bad Request.
        let oversized = "a".repeat(MAX_VERIFY_ANSWER_LEN + 1);
        for bad_answer in ["", "   ", "alpha\0beta", oversized.as_str()] {
            let err = post_rag_verify_answer(
                State(state.clone()),
                Some(Extension(AuthContext::Master)),
                Json(VerifyAnswerRequest {
                    answer: bad_answer.to_string(),
                    ..VerifyAnswerRequest::default()
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            let err = post_rag_verify_answer(
                State(state.clone()),
                guest,
                Json(VerifyAnswerRequest {
                    answer: "WAL checksums ensure durable writes.".to_string(),
                    ..VerifyAnswerRequest::default()
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Master and LocalOpen succeed with 200 and return a verification report.
        for auth in [
            Some(Extension(AuthContext::Master)),
            Some(Extension(AuthContext::LocalOpen)),
        ] {
            let Json(resp) = post_rag_verify_answer(
                State(state.clone()),
                auth,
                Json(VerifyAnswerRequest {
                    answer: "AlphaVerifyMarker uses WAL checksums for durable writes.".to_string(),
                    query: Some("WAL checksums".to_string()),
                    ..VerifyAnswerRequest::default()
                }),
            )
            .await
            .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
            assert!(!resp["report"].as_object().unwrap().is_empty());
        }

        // ReadOnly and ReadWrite guests scoped to "alpha" succeed without leaking "beta".
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let Json(guest_resp) = post_rag_verify_answer(
                State(state.clone()),
                guest,
                Json(VerifyAnswerRequest {
                    answer: "WAL checksums ensure durable writes.".to_string(),
                    query: Some("WAL checksums".to_string()),
                    ..VerifyAnswerRequest::default()
                }),
            )
            .await
            .unwrap();
            assert_eq!(guest_resp["ok"], json!(true));
            assert!(guest_resp["report"].is_object());
            assert!(!guest_resp["report"].as_object().unwrap().is_empty());
            let report_json = serde_json::to_string(&guest_resp["report"]).unwrap();
            assert!(!report_json.contains("BetaSecretVaultToken991"));
        }

        // Cross-scope namespace request for "beta" by "alpha" guests returns 403 Forbidden.
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = post_rag_verify_answer(
                State(state.clone()),
                guest,
                Json(VerifyAnswerRequest {
                    answer: "WAL checksums ensure durable writes.".to_string(),
                    namespace: Some("beta".to_string()),
                    ..VerifyAnswerRequest::default()
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
    }

    #[tokio::test]
    async fn test_phase35_brain_workflows_route_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Release Workflow Run 1",
                "Step 1: run cargo test. Step 2: run clippy. Step 3: publish alpha release tag.",
            ),
            (
                "alpha",
                "Alpha Release Workflow Run 2",
                "Step 1: run cargo test. Step 2: run clippy. Step 3: publish alpha release tag.",
            ),
            (
                "beta",
                "Beta Secret Workflow Run 1",
                "BetaSecretWorkflowToken991 rotate keys then restart beta gateway.",
            ),
            (
                "beta",
                "Beta Secret Workflow Run 2",
                "BetaSecretWorkflowToken991 rotate keys then restart beta gateway.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        // Master and LocalOpen succeed with 200 and clamp min_occurrences/limit safely.
        for (auth, query) in [
            (
                Some(Extension(AuthContext::Master)),
                BrainWorkflowsQuery::default(),
            ),
            (
                Some(Extension(AuthContext::LocalOpen)),
                BrainWorkflowsQuery {
                    namespace: Some("alpha".to_string()),
                    min_occurrences: Some(0),
                    limit: Some(500),
                },
            ),
        ] {
            let Json(resp) = get_brain_workflows(State(state.clone()), auth, Query(query))
                .await
                .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
            assert!(!resp["report"].as_object().unwrap().is_empty());
        }

        // ReadOnly guest scoped to "alpha" succeeds without leaking "beta" data.
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        for query in [
            BrainWorkflowsQuery::default(),
            BrainWorkflowsQuery {
                namespace: Some("alpha".to_string()),
                min_occurrences: Some(2),
                limit: Some(20),
            },
        ] {
            let Json(guest_resp) =
                get_brain_workflows(State(state.clone()), alpha_ro.clone(), Query(query))
                    .await
                    .unwrap();
            assert_eq!(guest_resp["ok"], json!(true));
            assert!(guest_resp["report"].is_object());
            assert!(!guest_resp["report"].as_object().unwrap().is_empty());
            let report_json = serde_json::to_string(&guest_resp["report"]).unwrap();
            assert!(!report_json.contains("BetaSecretWorkflowToken991"));
        }

        // Cross-scope namespace request for "beta" by "alpha" guests returns 403 Forbidden.
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = get_brain_workflows(
                State(state.clone()),
                guest,
                Query(BrainWorkflowsQuery {
                    namespace: Some("beta".to_string()),
                    min_occurrences: None,
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            let err = get_brain_workflows(
                State(state.clone()),
                guest,
                Query(BrainWorkflowsQuery::default()),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // NUL or control characters in namespace return 400 Bad Request.
        for bad_ns in ["alpha\0bad", "alpha\nbad"] {
            let err = get_brain_workflows(
                State(state.clone()),
                Some(Extension(AuthContext::Master)),
                Query(BrainWorkflowsQuery {
                    namespace: Some(bad_ns.to_string()),
                    min_occurrences: None,
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn test_phase35_brain_knowledge_gaps_route_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        for (ns, title, content) in [
            (
                "alpha",
                "Alpha Cache Architecture",
                "AlphaCacheShard handles eviction retries and fallback paths.",
            ),
            (
                "beta",
                "Beta Secret Vault Note",
                "BetaSecretGapToken991 stores confidential beta credentials.",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()), None,
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        // Master and LocalOpen succeed with 200 and clamp limit safely.
        for (auth, query) in [
            (
                Some(Extension(AuthContext::Master)),
                BrainKnowledgeGapsQuery::default(),
            ),
            (
                Some(Extension(AuthContext::LocalOpen)),
                BrainKnowledgeGapsQuery {
                    namespace: Some("alpha".to_string()),
                    limit: Some(500),
                },
            ),
        ] {
            let Json(resp) = get_brain_knowledge_gaps(State(state.clone()), auth, Query(query))
                .await
                .unwrap();
            assert_eq!(resp["ok"], json!(true));
            assert!(resp["report"].is_object());
            assert!(!resp["report"].as_object().unwrap().is_empty());
        }

        // ReadOnly guest scoped to "alpha" succeeds without leaking "beta" data.
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        for query in [
            BrainKnowledgeGapsQuery::default(),
            BrainKnowledgeGapsQuery {
                namespace: Some("alpha".to_string()),
                limit: Some(0),
            },
        ] {
            let Json(guest_resp) =
                get_brain_knowledge_gaps(State(state.clone()), alpha_ro.clone(), Query(query))
                    .await
                    .unwrap();
            assert_eq!(guest_resp["ok"], json!(true));
            assert!(guest_resp["report"].is_object());
            assert!(!guest_resp["report"].as_object().unwrap().is_empty());
            let report_json = serde_json::to_string(&guest_resp["report"]).unwrap();
            assert!(!report_json.contains("BetaSecretGapToken991"));
        }

        // Cross-scope namespace request for "beta" by "alpha" guests returns 403 Forbidden.
        for guest in [
            guest_auth(&["alpha"], TokenPermission::ReadOnly),
            guest_auth(&["alpha"], TokenPermission::ReadWrite),
        ] {
            let err = get_brain_knowledge_gaps(
                State(state.clone()),
                guest,
                Query(BrainKnowledgeGapsQuery {
                    namespace: Some("beta".to_string()),
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // Empty-scope and blank-scope guests fail closed with 403 Forbidden.
        for guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            let err = get_brain_knowledge_gaps(
                State(state.clone()),
                guest,
                Query(BrainKnowledgeGapsQuery::default()),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // NUL or control characters in namespace return 400 Bad Request.
        for bad_ns in ["alpha\0bad", "alpha\nbad"] {
            let err = get_brain_knowledge_gaps(
                State(state.clone()),
                Some(Extension(AuthContext::Master)),
                Query(BrainKnowledgeGapsQuery {
                    namespace: Some(bad_ns.to_string()),
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }
    }

    #[tokio::test]
    async fn test_phase38_adversarial_inputs_and_error_redaction_across_brain_routes() {
        use axum::response::IntoResponse;

        async fn assert_rejected_without_leaking_secrets(
            err: ApiError,
            expected_status: StatusCode,
            secrets: &[&str],
        ) {
            assert_eq!(err.status, expected_status);
            for secret in secrets {
                assert!(
                    !err.message.contains(secret),
                    "ApiError.message leaked secret: {}",
                    err.message
                );
            }
            let resp = err.into_response();
            assert_eq!(resp.status(), expected_status);
            let body = axum::body::to_bytes(resp.into_body(), usize::MAX)
                .await
                .unwrap();
            let raw_json = String::from_utf8_lossy(&body);
            let parsed: Value = serde_json::from_slice(&body).unwrap();
            assert!(parsed["error"].as_str().is_some_and(|s| !s.is_empty()));
            for secret in secrets {
                assert!(
                    !raw_json.contains(secret),
                    "HTTP error JSON leaked secret: {raw_json}"
                );
            }
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);
        let master = Some(Extension(AuthContext::Master));

        // Seed one memory + export one valid bundle to build adversarial bundle mutations.
        let Json(seed_mem) = post_remember(
            State(state.clone()), None,
            Json(RememberRequest {
                title: Some("Alpha Seed".to_string()),
                content: "Alpha seed memory for Phase 38 security test.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let Json(exported_val) =
            post_sync_bundle_export(State(state.clone()), master.clone(), Bytes::new())
                .await
                .unwrap();
        let base_bundle: PortableSyncBundle =
            serde_json::from_value(exported_val["bundle"].clone()).unwrap();

        let fake_long_secret = concat!("sk-", "live-secret99887766554433221100");
        let fake_short_secret = "sk-live-short99";
        let secrets = [fake_long_secret, fake_short_secret];
        let oversized_query = "q".repeat(MAX_QUERY_LEN + 1);
        let oversized_ns = "n".repeat(MAX_NAMESPACE_LEN + 1);
        let oversized_target = "t".repeat(MAX_CODE_TARGET_LEN + 1);

        // 1. Fake `sk-live-...` secrets in invalid params return 400 and are NEVER echoed raw.
        for secret in secrets {
            let err = get_bridge_feedback(
                State(state.clone()),
                master.clone(),
                Query(BridgeFeedbackQuery {
                    namespace: None,
                    kind: Some(secret.to_string()),
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

            let err = get_graph_snapshot(
                State(state.clone()), None,
                Query(GraphSnapshotQuery {
                    entity_type: Some(secret.to_string()),
                    ..GraphSnapshotQuery::default()
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

            let err = get_graph_belief_diff(
                State(state.clone()),
                master.clone(),
                Query(GraphBeliefDiffQuery {
                    from: secret.to_string(),
                    to: "2026-01-01".to_string(),
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

            let err = post_graph_time_travel(
                State(state.clone()),
                master.clone(),
                Json(GraphTimeTravelRequest {
                    query: "WAL durability".to_string(),
                    mode: None,
                    as_of: Some(secret.to_string()),
                    top_k: None,
                    max_hops: None,
                    namespace: None,
                    max_context_tokens: None,
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

            let err = post_sync_bundle_export(
                State(state.clone()),
                master.clone(),
                Bytes::from(serde_json::to_vec(&json!({ "since": secret })).unwrap()),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

            // Malformed JSON carrying a fake secret must also redact the error body.
            let err = post_sync_bundle_export(
                State(state.clone()),
                master.clone(),
                Bytes::from(format!(r#"{{"include_memories":"{secret}"}}"#)),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

            // Nonexistent repo_dir containing a fake secret must not echo raw secret.
            let missing_repo = dir.path().join(format!("missing_{secret}"));
            let err = post_code_impact_build(
                State(state.clone()),
                master.clone(),
                Bytes::from(
                    serde_json::to_vec(&json!({ "repo_dir": missing_repo.to_string_lossy() }))
                        .unwrap(),
                ),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;
        }

        // 2. NUL bytes, control chars, and oversized queries/strings/arrays -> 400 without leaking secrets.
        // post_rag_verify_answer
        for bad_req in [
            VerifyAnswerRequest {
                answer: format!("ok\0{fake_long_secret}"),
                ..VerifyAnswerRequest::default()
            },
            VerifyAnswerRequest {
                answer: "Valid answer.".to_string(),
                query: Some(oversized_query.clone()),
                ..VerifyAnswerRequest::default()
            },
            VerifyAnswerRequest {
                answer: "Valid answer.".to_string(),
                query: Some(format!("bad\x1b{fake_short_secret}")),
                ..VerifyAnswerRequest::default()
            },
            VerifyAnswerRequest {
                answer: "Valid answer.".to_string(),
                namespace: Some(oversized_ns.clone()),
                ..VerifyAnswerRequest::default()
            },
            VerifyAnswerRequest {
                answer: "Valid answer.".to_string(),
                passages: vec![crate::rag::verifier::EvidencePassage {
                    index: 1,
                    chunk_id: Some(format!("chk\0{fake_long_secret}")),
                    title: None,
                    text: "Evidence text.".to_string(),
                }],
                ..VerifyAnswerRequest::default()
            },
            VerifyAnswerRequest {
                answer: "Valid answer.".to_string(),
                passages: vec![crate::rag::verifier::EvidencePassage {
                    index: 1,
                    chunk_id: None,
                    title: None,
                    text: "p".repeat(MAX_PASSAGE_TEXT_LEN + 1),
                }],
                ..VerifyAnswerRequest::default()
            },
        ] {
            let err = post_rag_verify_answer(State(state.clone()), master.clone(), Json(bad_req))
                .await
                .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;
        }

        // post_rag_budget_pack
        for bad_req in [
            BudgetPackRequest {
                query: format!("query\0{fake_long_secret}"),
                ..BudgetPackRequest::default()
            },
            BudgetPackRequest {
                query: oversized_query.clone(),
                ..BudgetPackRequest::default()
            },
            BudgetPackRequest {
                query: "WAL query".to_string(),
                namespace: Some(oversized_ns.clone()),
                ..BudgetPackRequest::default()
            },
            BudgetPackRequest {
                query: "WAL query".to_string(),
                code_target: Some(format!("src/lib.rs\n{fake_short_secret}")),
                ..BudgetPackRequest::default()
            },
            BudgetPackRequest {
                query: "WAL query".to_string(),
                code_target: Some(oversized_target.clone()),
                ..BudgetPackRequest::default()
            },
            BudgetPackRequest {
                query: "WAL query".to_string(),
                profile: Some(format!("coding\x1b{fake_long_secret}")),
                ..BudgetPackRequest::default()
            },
        ] {
            let err = post_rag_budget_pack(State(state.clone()), master.clone(), Json(bad_req))
                .await
                .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;
        }

        // post_sync_bundle_import (NUL/control, invalid since, oversized memories array)
        let mut nul_bundle = base_bundle.clone();
        nul_bundle.bundle_id = format!("sync\0{fake_long_secret}");
        let mut bad_since_bundle = base_bundle.clone();
        bad_since_bundle.since = Some(fake_long_secret.to_string());
        let mut huge_bundle = base_bundle;
        huge_bundle.memories = vec![seed_mem; MAX_SYNC_BUNDLE_MEMORIES + 1];
        for bad_bundle in [nul_bundle, bad_since_bundle, huge_bundle] {
            let err = post_sync_bundle_import(
                State(state.clone()),
                master.clone(),
                Json(SyncBundleImportRequest {
                    bundle: bad_bundle,
                    dry_run: true,
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;
        }

        // get_brain_workflows & get_brain_knowledge_gaps (oversized and NUL+secret namespace)
        for bad_ns in [oversized_ns.clone(), format!("alpha\0{fake_long_secret}")] {
            let wf_err = get_brain_workflows(
                State(state.clone()),
                master.clone(),
                Query(BrainWorkflowsQuery {
                    namespace: Some(bad_ns.clone()),
                    min_occurrences: None,
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(wf_err, StatusCode::BAD_REQUEST, &secrets)
                .await;

            let gap_err = get_brain_knowledge_gaps(
                State(state.clone()),
                master.clone(),
                Query(BrainKnowledgeGapsQuery {
                    namespace: Some(bad_ns),
                    limit: None,
                }),
            )
            .await
            .unwrap_err();
            assert_rejected_without_leaking_secrets(gap_err, StatusCode::BAD_REQUEST, &secrets)
                .await;
        }

        // post_bridge_feedback (oversized query, oversized chunk_ids array, control-char agent_id)
        let mut huge_chunk_ids_req =
            make_feedback_req(FeedbackKind::WrongCitation, "WAL query", Some("alpha"));
        huge_chunk_ids_req.correct_chunk_ids = (0..=MAX_FEEDBACK_CHUNK_IDS)
            .map(|i| format!("chunk-{i}"))
            .collect();
        let mut ctrl_agent_req =
            make_feedback_req(FeedbackKind::UserCorrection, "WAL query", Some("alpha"));
        ctrl_agent_req.agent_id = Some(format!("agent\n{fake_short_secret}"));
        for bad_req in [
            make_feedback_req(
                FeedbackKind::UserCorrection,
                &oversized_query,
                Some("alpha"),
            ),
            make_feedback_req(
                FeedbackKind::UserCorrection,
                "WAL query",
                Some(&oversized_ns),
            ),
            huge_chunk_ids_req,
            ctrl_agent_req,
        ] {
            let err = post_bridge_feedback(State(state.clone()), master.clone(), Json(bad_req))
                .await
                .unwrap_err();
            assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;
        }

        // post_code_blast_radius, post_code_impact_recommend_tests, post_code_impact_trace
        let err = post_code_blast_radius(
            State(state.clone()), None,
            Json(CodeBlastRadiusRequest {
                target: format!("src/core.rs\0{fake_long_secret}"),
                max_hops: None,
            }),
        )
        .await
        .unwrap_err();
        assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

        let err = post_code_impact_recommend_tests(
            State(state.clone()),
            master.clone(),
            Json(CodeImpactRecommendTestsRequest {
                changed_files: vec![format!("src/core.rs\x1b{fake_short_secret}")],
                max_hops: None,
            }),
        )
        .await
        .unwrap_err();
        assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

        let err = post_code_impact_trace(
            State(state.clone()),
            master.clone(),
            Json(CodeImpactTraceRequest {
                from: format!("fn_a\0{fake_long_secret}"),
                to: oversized_target,
                max_hops: None,
            }),
        )
        .await
        .unwrap_err();
        assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

        // post_graph_explain_why (oversized topic)
        let err = post_graph_explain_why(
            State(state.clone()),
            master,
            Json(GraphExplainWhyRequest {
                topic: oversized_query,
                scope: None,
            }),
        )
        .await
        .unwrap_err();
        assert_rejected_without_leaking_secrets(err, StatusCode::BAD_REQUEST, &secrets).await;

        // 3. Consistent fail-closed `ensure_non_empty_guest_scopes` (403) + no secret echo on 403.
        for empty_guest in [
            guest_auth(&[], TokenPermission::ReadOnly),
            guest_auth(&["   "], TokenPermission::ReadWrite),
        ] {
            assert_eq!(
                get_overview(State(state.clone()), empty_guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_recall(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(RecallQuery {
                        query: "alpha".to_string(),
                        namespace: None,
                        kind: None,
                        tags: Vec::new(),
                        source_agent: None,
                        pinned_only: false,
                        top_k: 5,
                        include_expired: false,
                        as_of: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_rag_query(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(RagQueryRequest {
                        query: "alpha".to_string(),
                        ..RagQueryRequest::default()
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_rag_agentic(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(AgenticRagRequest {
                        query: "alpha".to_string(),
                        ..AgenticRagRequest::default()
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_rag_rerank(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(RagRerankRequest {
                        query: "alpha".to_string(),
                        top_k: None,
                        namespace: None,
                        blend_alpha: None,
                        proximity_weight: None,
                        title_weight: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_raptor_query(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(RaptorQueryRequest {
                        query: "alpha".to_string(),
                        top_k: None,
                        namespace: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_graph_query(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(GraphQueryRequest {
                        query: "alpha".to_string(),
                        ..GraphQueryRequest::default()
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_graph_explain_why(
                    State(state.clone()),
                    empty_guest.clone(),
                    Json(GraphExplainWhyRequest {
                        topic: "alpha".to_string(),
                        scope: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_graph_decisions(
                    State(state.clone()),
                    empty_guest.clone(),
                    Query(GraphDecisionsQuery::default()),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_bridge_feedback(
                    State(state.clone()),
                    empty_guest.clone(),
                    Query(BridgeFeedbackQuery::default()),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                get_bridge_flywheel_ledger(
                    State(state.clone()),
                    empty_guest,
                    Query(BridgeFlywheelLedgerQuery::default()),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
        }

        // Forbidden cross-scope request containing a fake secret as namespace never echoes it.
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let err = get_brain_workflows(
            State(state),
            alpha_ro,
            Query(BrainWorkflowsQuery {
                namespace: Some(fake_long_secret.to_string()),
                min_occurrences: None,
                limit: None,
            }),
        )
        .await
        .unwrap_err();
        assert_rejected_without_leaking_secrets(err, StatusCode::FORBIDDEN, &secrets).await;
    }

    #[tokio::test]
    async fn test_phase40_scoped_auth_and_guest_zero_disk_write_invariants() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        // Seed memories in alpha and beta (without building RAG/graph/profile disk artifacts yet).
        let Json(alpha_mem) = post_remember(
            State(state.clone()),
            None,
            Json(RememberRequest {
                title: Some("Alpha Quantum Policy".to_string()),
                content: "AlphaQuantumToken enables reproducible local builds.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let Json(beta_mem) = post_remember(
            State(state.clone()),
            None,
            Json(RememberRequest {
                title: Some("Beta Confidential Key".to_string()),
                content: "BetaSecretKey9988 must never leak across scopes.".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let chunks = crate::brain::load_chunks(&paths).unwrap();
        let alpha_chunk_id = chunks
            .iter()
            .find(|c| c.namespace.eq_ignore_ascii_case("alpha"))
            .unwrap()
            .id
            .clone();
        let beta_chunk_id = chunks
            .iter()
            .find(|c| c.namespace.eq_ignore_ascii_case("beta"))
            .unwrap()
            .id
            .clone();

        // 1. Zero-disk-write invariant on read endpoints for Guest callers.
        assert!(!paths.profile_json.exists());
        assert!(!crate::rag::bm25::bm25_index_path(&paths).exists());
        assert!(!crate::rag::vector::vector_index_path(&paths).exists());
        assert!(!crate::rag::rag_stats_path(&paths).exists());
        assert!(!crate::graphrag::graph::graph_file_path(&paths).exists());

        let Json(readiness) = get_brain_readiness(State(state.clone()), alpha_ro.clone())
            .await
            .unwrap();
        assert_eq!(readiness["summary"]["overview"]["memories_count"], 1);
        assert_eq!(readiness["summary"]["restricted"], true);
        assert!(!paths.profile_json.exists());

        let Json(rag_resp) = post_rag_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RagQueryRequest {
                query: "AlphaQuantumToken BetaSecretKey9988".to_string(),
                mode: RetrievalMode::Hybrid,
                ..RagQueryRequest::default()
            }),
        )
        .await
        .unwrap();
        assert!(rag_resp
            .hits
            .iter()
            .all(|h| h.chunk.namespace.eq_ignore_ascii_case("alpha")));
        let _ = post_rag_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(RagQueryRequest {
                query: "AlphaQuantumToken".to_string(),
                mode: RetrievalMode::GraphHybrid,
                ..RagQueryRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = get_rag_similar(
            State(state.clone()),
            alpha_ro.clone(),
            Path(alpha_chunk_id.clone()),
            Query(RagSimilarQuery::default()),
        )
        .await
        .unwrap();
        let _ = get_graph_snapshot(
            State(state.clone()),
            alpha_ro.clone(),
            Query(GraphSnapshotQuery::default()),
        )
        .await
        .unwrap();
        let _ = get_graph_search(
            State(state.clone()),
            alpha_ro.clone(),
            Query(GraphSearchQuery {
                q: "Alpha".to_string(),
                ..GraphSearchQuery::default()
            }),
        )
        .await
        .unwrap();
        let _ = get_graph_export_mermaid(
            State(state.clone()),
            alpha_ro.clone(),
            Query(MermaidExportQuery::default()),
        )
        .await
        .unwrap();
        let _ = get_graph_export_graphml(State(state.clone()), alpha_ro.clone())
            .await
            .unwrap();

        // Confirm ZERO disk index/graph/profile files were created by guest reads.
        assert!(!paths.profile_json.exists());
        assert!(!crate::rag::bm25::bm25_index_path(&paths).exists());
        assert!(!crate::rag::vector::vector_index_path(&paths).exists());
        assert!(!crate::rag::rag_stats_path(&paths).exists());
        assert!(!crate::graphrag::graph::graph_file_path(&paths).exists());

        // 2. Scoped reads isolate beta data & reject unauthorized namespaces/chunks and empty scopes.
        let Json(mems) = get_memories(
            State(state.clone()),
            alpha_ro.clone(),
            Query(ListMemoriesQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(mems["memories"].as_array().unwrap().len(), 1);
        assert_eq!(mems["namespaces"], json!(["alpha"]));

        let Json(stats) = get_memory_stats(State(state.clone()), alpha_ro.clone())
            .await
            .unwrap();
        assert_eq!(stats["total"], 1);

        let (_, md) = get_memories_markdown(
            State(state.clone()),
            alpha_ro.clone(),
            Query(MemoriesMarkdownQuery::default()),
        )
        .await
        .unwrap();
        assert!(md.contains("AlphaQuantumToken"));
        assert!(!md.contains("BetaSecretKey9988"));

        let Json(docs) = get_documents(
            State(state.clone()),
            alpha_ro.clone(),
            Query(DocumentsQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(docs["total"], 1);

        let Json(timeline) = get_timeline(
            State(state.clone()),
            alpha_ro.clone(),
            Query(TimelineQuery::default()),
        )
        .await
        .unwrap();
        assert!(timeline["entries"]
            .as_array()
            .unwrap()
            .iter()
            .all(|e| e["namespace"] == "alpha"));

        let Json(suggest) = get_rag_suggest(
            State(state.clone()),
            alpha_ro.clone(),
            Query(RagSuggestQuery {
                prefix: "betasecret".to_string(),
                limit: Some(10),
            }),
        )
        .await
        .unwrap();
        assert_eq!(suggest["count"], 0);

        assert_eq!(
            get_rag_similar(
                State(state.clone()),
                alpha_ro.clone(),
                Path(beta_chunk_id),
                Query(RagSimilarQuery::default()),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            get_memories(
                State(state.clone()),
                empty_guest.clone(),
                Query(ListMemoriesQuery::default()),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // 3. Scoped memory mutations enforce can_write() and namespace bounds.
        assert_eq!(
            post_remember(
                State(state.clone()),
                alpha_ro.clone(),
                Json(RememberRequest {
                    content: "ReadOnly cannot write".to_string(),
                    namespace: Some("alpha".to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_remember(
                State(state.clone()),
                alpha_rw.clone(),
                Json(RememberRequest {
                    content: "Cross-scope write denied".to_string(),
                    namespace: Some("beta".to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_pin_memory(
                State(state.clone()),
                alpha_rw.clone(),
                Path(beta_mem.id.clone()),
                Json(PinMemoryRequest { pinned: true }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            patch_memory(
                State(state.clone()),
                alpha_rw.clone(),
                Path(alpha_mem.id.clone()),
                axum::extract::Query(PatchMemoryQuery::default()),
                Json(UpdateMemoryRequest {
                    namespace: Some("beta".to_string()),
                    ..UpdateMemoryRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            delete_memory(
                State(state.clone()),
                alpha_rw.clone(),
                Path(beta_mem.id),
                axum::extract::Query(DeleteMemoryQuery::default()),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // 4. Admin-gated ops reject both ReadOnly and ReadWrite guests with 403.
        for guest in [alpha_ro.clone(), alpha_rw.clone()] {
            assert_eq!(
                post_brain_backup(State(state.clone()), guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_ingest(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_rag_index(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_graph_build(State(state.clone()), guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_code_blast_radius(
                    State(state.clone()),
                    guest.clone(),
                    Json(CodeBlastRadiusRequest {
                        target: "src/lib.rs".to_string(),
                        max_hops: None,
                    }),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_bridge_export_dataset(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_bridge_export_all(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_bridge_export_mcp_sft(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_bridge_eval(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_bridge_compare_modes(State(state.clone()), guest.clone(), Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }

        // 5. get_beyond_paper_summary omits unscoped raptor_stats and latest_benchmark for guests.
        let _ = post_rag_index(State(state.clone()), None, Bytes::new())
            .await
            .unwrap();
        let _ = post_raptor_build(State(state.clone()), None).await.unwrap();
        let _ = post_bridge_benchmark(
            State(state.clone()),
            None,
            Bytes::from_static(br#"{"save_report":true}"#),
        )
        .await
        .unwrap();
        let Json(admin_summary) = get_beyond_paper_summary(State(state.clone()), None)
            .await
            .unwrap();
        let latest_bench = &admin_summary["summary"]["latest_benchmark"];
        assert!(latest_bench.is_object());
        assert!(latest_bench["winner"].is_string());
        assert!(latest_bench["panyaforge_overall"]
            .as_f64()
            .is_some_and(f64::is_finite));
        assert!(latest_bench["gain_vs_hybrid"]
            .as_f64()
            .is_some_and(f64::is_finite));
        assert!(latest_bench["vs_hipporag_v1_gain"]
            .as_f64()
            .is_some_and(f64::is_finite));
        assert!(latest_bench["vs_hipporag_v2_gain"]
            .as_f64()
            .is_some_and(f64::is_finite));
        assert!(latest_bench["vs_hipporag_v3_gain"]
            .as_f64()
            .is_some_and(f64::is_finite));
        assert_eq!(latest_bench["architectures_count"], json!(8));
        assert_eq!(latest_bench["total_cases"], json!(28));
        let Json(guest_summary) = get_beyond_paper_summary(State(state), alpha_ro)
            .await
            .unwrap();
        assert!(guest_summary["summary"]["raptor_stats"].is_null());
        assert!(guest_summary["summary"]["latest_benchmark"].is_null());
    }

    #[tokio::test]
    async fn test_phase41_hippo_dual_graph_routes_auth_scoping_and_zero_disk_write() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        let _ = post_remember(
            State(state.clone()),
            master.clone(),
            Json(RememberRequest {
                title: Some("Alpha Routing Plan".to_string()),
                content: "AlphaRouter connects to PrimaryCache for local retrieval.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()),
            master.clone(),
            Json(RememberRequest {
                title: Some("Beta Archive Plan".to_string()),
                content: "BetaLedger tracks ArchivePipeline in isolated storage.".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        let kg_path = crate::graphrag::graph::graph_file_path(&paths);
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // ReadOnly & ReadWrite guests: 403 on build, 200 scoped with zero disk writes on stats.
        for guest in [alpha_ro.clone(), alpha_rw.clone()] {
            assert_eq!(
                post_graph_hippo_build(State(state.clone()), guest.clone())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
            let Json(scoped) = get_graph_hippo_stats(State(state.clone()), guest)
                .await
                .unwrap();
            assert_eq!(scoped["ok"], true);
            assert_eq!(scoped["stats"]["passage_count"], 1);
            assert_eq!(scoped["stats"]["namespaces"], json!(["alpha"]));
            assert!(!hippo_path.exists());
            assert!(!kg_path.exists());
        }

        // Empty-scope guest fails closed with 403 and zero disk writes.
        assert_eq!(
            get_graph_hippo_stats(State(state.clone()), empty_guest)
                .await
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        assert!(!hippo_path.exists());

        // Master read before build computes stats in memory with zero disk writes.
        let Json(pre_build_stats) = get_graph_hippo_stats(State(state.clone()), master.clone())
            .await
            .unwrap();
        assert_eq!(pre_build_stats["ok"], true);
        assert_eq!(pre_build_stats["stats"]["passage_count"], 2);
        assert!(!hippo_path.exists());

        // Master build succeeds (200) and persists hippo_dual_graph.json.
        let Json(built) = post_graph_hippo_build(State(state.clone()), master.clone())
            .await
            .unwrap();
        assert_eq!(built["ok"], true);
        assert_eq!(built["stats"]["passage_count"], 2);
        assert!(hippo_path.exists());

        // Master stats after build sees both namespaces; guest stats stays scoped to alpha.
        let Json(post_build_stats) = get_graph_hippo_stats(State(state.clone()), master)
            .await
            .unwrap();
        assert_eq!(post_build_stats["ok"], true);
        assert_eq!(post_build_stats["stats"]["passage_count"], 2);

        let Json(guest_after_build) = get_graph_hippo_stats(State(state), alpha_ro)
            .await
            .unwrap();
        assert_eq!(guest_after_build["ok"], true);
        assert_eq!(guest_after_build["stats"]["passage_count"], 1);
        assert_eq!(guest_after_build["stats"]["namespaces"], json!(["alpha"]));
    }

    #[tokio::test]
    async fn test_phase42_hippo_query_route_auth_scoping_validation_and_zero_disk_write() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        let _ = post_remember(
            State(state.clone()),
            master.clone(),
            Json(RememberRequest {
                title: Some("Alpha Routing Plan".to_string()),
                content: "AlphaRouter connects to PrimaryCache for local retrieval.".to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()),
            master.clone(),
            Json(RememberRequest {
                title: Some("Beta Archive Plan".to_string()),
                content: "BetaLedger tracks ArchivePipeline in isolated storage.".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        let kg_path = crate::graphrag::graph::graph_file_path(&paths);
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // Empty and NUL queries return 400 Bad Request with zero disk writes.
        for bad_query in ["", "   ", "AlphaRouter\0PrimaryCache"] {
            let err = post_graph_hippo_query(
                State(state.clone()),
                master.clone(),
                Json(HippoQueryApiRequest {
                    query: bad_query.to_string(),
                    ..HippoQueryApiRequest::default()
                }),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::BAD_REQUEST);
        }

        // Empty-scope guest and out-of-scope namespace return 403 Forbidden with zero disk writes.
        assert_eq!(
            post_graph_hippo_query(
                State(state.clone()),
                empty_guest,
                Json(HippoQueryApiRequest {
                    query: "AlphaRouter".to_string(),
                    ..HippoQueryApiRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_graph_hippo_query(
                State(state.clone()),
                alpha_ro.clone(),
                Json(HippoQueryApiRequest {
                    query: "BetaLedger".to_string(),
                    namespace: Some("beta".to_string()),
                    ..HippoQueryApiRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // ReadOnly scoped guest gets 200 with zero cross-scope leakage and zero disk writes.
        let Json(guest_resp) = post_graph_hippo_query(
            State(state.clone()),
            alpha_ro.clone(),
            Json(HippoQueryApiRequest {
                query: "AlphaRouter PrimaryCache".to_string(),
                top_k: Some(5),
                ..HippoQueryApiRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(guest_resp["ok"], true);
        let guest_hits = guest_resp["response"]["hits"].as_array().unwrap();
        assert!(!guest_hits.is_empty());
        assert!(guest_hits.iter().all(|h| h["namespace"] == "alpha"));
        let guest_json = guest_resp.to_string();
        assert!(!guest_json.contains("BetaLedger"));
        assert!(!guest_json.contains("ArchivePipeline"));
        assert!(!guest_json.contains("Beta Archive Plan"));
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        let Json(foreign_probe) = post_graph_hippo_query(
            State(state.clone()),
            alpha_ro,
            Json(HippoQueryApiRequest {
                query: "BetaLedger ArchivePipeline".to_string(),
                ..HippoQueryApiRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(foreign_probe["ok"], true);
        let probe_hits = foreign_probe["response"]["hits"].as_array().unwrap();
        assert!(probe_hits.iter().all(|h| h["namespace"] == "alpha"));
        let probe_triples = foreign_probe["response"]["recognition"]["kept_triples"]
            .as_array()
            .unwrap();
        assert!(probe_triples.iter().all(|t| t["namespace"] == "alpha"));
        assert!(!foreign_probe["response"]["hits"]
            .to_string()
            .contains("isolated storage"));
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // Master query returns 200 across namespaces.
        let Json(master_resp) = post_graph_hippo_query(
            State(state),
            master,
            Json(HippoQueryApiRequest {
                query: "BetaLedger ArchivePipeline".to_string(),
                mode: Some("hippo_v2".to_string()),
                top_k: Some(5),
                passage_node_weight: Some(0.25),
                damping_alpha: Some(0.5),
                ppr_iterations: Some(20),
                ..HippoQueryApiRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(master_resp["ok"], true);
        assert_eq!(master_resp["response"]["mode"], "hippo_v2_faithful");
        let master_hits = master_resp["response"]["hits"].as_array().unwrap();
        assert!(!master_hits.is_empty());
        assert!(master_hits.iter().any(|h| h["namespace"] == "beta"));
    }

    #[tokio::test]
    async fn test_phase43_hippo_conductance_route_auth_scoping_validation_and_zero_disk_write() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        let _ = post_remember(
            State(state.clone()),
            master.clone(),
            Json(RememberRequest {
                title: Some("Alpha Routing Decision".to_string()),
                content: "AlphaRouter connects to PrimaryCache because local latency matters."
                    .to_string(),
                namespace: Some("alpha".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();
        let _ = post_remember(
            State(state.clone()),
            master.clone(),
            Json(RememberRequest {
                title: Some("Beta Archive Decision".to_string()),
                content: "BetaLedger tracks ArchivePipeline in isolated storage.".to_string(),
                namespace: Some("beta".to_string()),
                ..RememberRequest::default()
            }),
        )
        .await
        .unwrap();

        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        let kg_path = crate::graphrag::graph::graph_file_path(&paths);
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // Invalid as_of and empty query return 400 Bad Request with zero disk writes.
        assert_eq!(
            post_graph_hippo_conductance(
                State(state.clone()),
                master.clone(),
                Json(HippoConductanceApiRequest {
                    query: "AlphaRouter".to_string(),
                    as_of: Some("not-a-valid-date".to_string()),
                    ..HippoConductanceApiRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            post_graph_hippo_conductance(
                State(state.clone()),
                master.clone(),
                Json(HippoConductanceApiRequest {
                    query: "   ".to_string(),
                    ..HippoConductanceApiRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );

        // Empty-scope guest and out-of-scope namespace return 403 Forbidden with zero disk writes.
        assert_eq!(
            post_graph_hippo_conductance(
                State(state.clone()),
                empty_guest,
                Json(HippoConductanceApiRequest {
                    query: "AlphaRouter".to_string(),
                    ..HippoConductanceApiRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_graph_hippo_conductance(
                State(state.clone()),
                alpha_ro.clone(),
                Json(HippoConductanceApiRequest {
                    query: "BetaLedger".to_string(),
                    namespace: Some("beta".to_string()),
                    ..HippoConductanceApiRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // ReadOnly scoped guest gets 200 with zero cross-scope leakage and zero disk writes.
        let Json(guest_resp) = post_graph_hippo_conductance(
            State(state.clone()),
            alpha_ro.clone(),
            Json(HippoConductanceApiRequest {
                query: "AlphaRouter PrimaryCache".to_string(),
                top_k: Some(5),
                ..HippoConductanceApiRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(guest_resp["ok"], true);
        let guest_hits = guest_resp["conductance"]["response"]["hits"]
            .as_array()
            .unwrap();
        assert!(!guest_hits.is_empty());
        assert!(guest_hits.iter().all(|h| h["namespace"] == "alpha"));
        let guest_json = guest_resp.to_string();
        assert!(!guest_json.contains("BetaLedger"));
        assert!(!guest_json.contains("ArchivePipeline"));
        assert!(!guest_json.contains("Beta Archive Decision"));
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        let Json(foreign_probe) = post_graph_hippo_conductance(
            State(state.clone()),
            alpha_ro,
            Json(HippoConductanceApiRequest {
                query: "BetaLedger ArchivePipeline".to_string(),
                ..HippoConductanceApiRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(foreign_probe["ok"], true);
        let probe_hits = foreign_probe["conductance"]["response"]["hits"]
            .as_array()
            .unwrap();
        assert!(probe_hits.iter().all(|h| h["namespace"] == "alpha"));
        assert!(!foreign_probe["conductance"]["response"]["hits"]
            .to_string()
            .contains("isolated storage"));
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // Master conductance query returns 200 across namespaces.
        let Json(master_resp) = post_graph_hippo_conductance(
            State(state),
            master,
            Json(HippoConductanceApiRequest {
                query: "Why does BetaLedger track ArchivePipeline?".to_string(),
                mode: Some("hippo_v2".to_string()),
                top_k: Some(5),
                passage_node_weight: Some(0.25),
                damping_alpha: Some(0.5),
                ppr_iterations: Some(20),
                intent: Some("causal".to_string()),
                as_of: Some("2099-12-31".to_string()),
                enable_typed_conductance: Some(true),
                enable_pattern_separation: Some(true),
                hub_inhibition_strength: Some(0.5),
                max_passages_per_doc: Some(2),
                ..HippoConductanceApiRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(master_resp["ok"], true);
        assert_eq!(master_resp["conductance"]["detected_intent"], "causal");
        assert!(master_resp["conductance"]["as_of"]
            .as_str()
            .unwrap()
            .starts_with("2099-12-31"));
        assert_eq!(
            master_resp["conductance"]["pattern_separation"]["enabled"],
            true
        );
        let master_hits = master_resp["conductance"]["response"]["hits"]
            .as_array()
            .unwrap();
        assert!(!master_hits.is_empty());
        assert!(master_hits.iter().any(|h| h["namespace"] == "beta"));
    }

    #[tokio::test]
    async fn test_phase44_hippo_predict_links_and_supernodes_routes_auth_scoping_and_zero_disk_write(
    ) {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        for (title, content, ns) in [
            (
                "Alpha Gateway Design",
                "AlphaGateway routes traffic through SharedRouter using AlphaCache for low latency.",
                "alpha",
            ),
            (
                "Alpha Failover Plan",
                "AlphaFailover relies on SharedRouter and AlphaCache during regional outages.",
                "alpha",
            ),
            (
                "Beta Archive Ledger",
                "BetaLedger records checkpoints in BetaArchive via BetaPipeline.",
                "beta",
            ),
            (
                "Beta Audit Pipeline",
                "BetaAudit inspects BetaArchive through BetaPipeline daily.",
                "beta",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()),
                master.clone(),
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        let kg_path = crate::graphrag::graph::graph_file_path(&paths);
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // Control character in target returns 400 Bad Request with zero disk writes.
        assert_eq!(
            post_graph_hippo_predict_links(
                State(state.clone()),
                master.clone(),
                Json(crate::graphrag::hippo::LinkPredictionQueryRequest {
                    target: Some("Alpha\x07Gateway".to_string()),
                    top_k: 10,
                    ..crate::graphrag::hippo::LinkPredictionQueryRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );

        // Empty-scope guest and out-of-scope namespace return 403 Forbidden with zero disk writes.
        assert_eq!(
            post_graph_hippo_predict_links(
                State(state.clone()),
                empty_guest.clone(),
                Json(crate::graphrag::hippo::LinkPredictionQueryRequest {
                    top_k: 10,
                    ..crate::graphrag::hippo::LinkPredictionQueryRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            get_graph_hippo_supernodes(State(state.clone()), empty_guest)
                .await
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_graph_hippo_predict_links(
                State(state.clone()),
                alpha_ro.clone(),
                Json(crate::graphrag::hippo::LinkPredictionQueryRequest {
                    namespace: Some("beta".to_string()),
                    top_k: 10,
                    ..crate::graphrag::hippo::LinkPredictionQueryRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // ReadOnly scoped guest gets 200 on both routes with zero cross-scope leakage and zero disk writes.
        let Json(guest_pred) = post_graph_hippo_predict_links(
            State(state.clone()),
            alpha_ro.clone(),
            Json(crate::graphrag::hippo::LinkPredictionQueryRequest {
                top_k: 10,
                min_score: Some(0.1),
                ..crate::graphrag::hippo::LinkPredictionQueryRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(guest_pred["ok"], true);
        let guest_links = guest_pred["prediction"]["predicted_links"]
            .as_array()
            .unwrap();
        assert!(guest_links.iter().all(|edge| {
            edge["namespaces"]
                .as_array()
                .unwrap()
                .iter()
                .all(|ns| ns == "alpha")
        }));
        let guest_pred_json = guest_pred.to_string();
        for forbidden in ["BetaLedger", "BetaArchive", "BetaPipeline", "BetaAudit"] {
            assert!(!guest_pred_json.contains(forbidden));
        }

        let Json(guest_sn) = get_graph_hippo_supernodes(State(state.clone()), alpha_ro)
            .await
            .unwrap();
        assert_eq!(guest_sn["ok"], true);
        let guest_nodes = guest_sn["supernodes"].as_array().unwrap();
        assert_eq!(guest_sn["supernode_count"], guest_nodes.len());
        assert!(guest_nodes.iter().all(|node| node["namespace"] == "alpha"));
        let guest_sn_json = guest_sn.to_string();
        for forbidden in ["BetaLedger", "BetaArchive", "BetaPipeline", "BetaAudit"] {
            assert!(!guest_sn_json.contains(forbidden));
        }
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        // Master gets 200 on both endpoints.
        let Json(master_sn) = get_graph_hippo_supernodes(State(state.clone()), master.clone())
            .await
            .unwrap();
        assert_eq!(master_sn["ok"], true);
        let master_nodes = master_sn["supernodes"].as_array().unwrap();
        assert_eq!(master_sn["supernode_count"], master_nodes.len());
        assert!(!hippo_path.exists());
        assert!(!kg_path.exists());

        let Json(master_pred) = post_graph_hippo_predict_links(
            State(state),
            master,
            Json(crate::graphrag::hippo::LinkPredictionQueryRequest {
                target: Some("AlphaGateway".to_string()),
                top_k: 10,
                min_score: Some(0.1),
                ..crate::graphrag::hippo::LinkPredictionQueryRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(master_pred["ok"], true);
        assert!(master_pred["prediction"]["predicted_links"].is_array());
        assert!(master_pred["prediction"]["trace_en"].is_string());
        assert!(master_pred["prediction"]["trace_th"].is_string());
    }

    #[tokio::test]
    async fn test_phase45_hippo_plasticity_routes_auth_scoping_and_zero_disk_write() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        let weights_path = crate::graphrag::hippo::synaptic_weights_path(&paths);
        assert!(!weights_path.exists());

        // Empty-scope guest gets 403 on GET /api/graph/hippo/plasticity with zero disk writes.
        assert_eq!(
            get_graph_hippo_plasticity(State(state.clone()), empty_guest)
                .await
                .unwrap_err()
                .status,
            StatusCode::FORBIDDEN
        );

        // ReadOnly scoped guest gets 200 on GET /api/graph/hippo/plasticity with zero disk writes.
        let Json(initial_guest_stats) =
            get_graph_hippo_plasticity(State(state.clone()), alpha_ro.clone())
                .await
                .unwrap();
        assert_eq!(initial_guest_stats["ok"], true);
        assert_eq!(initial_guest_stats["plasticity"]["total_tracked_edges"], 0);
        assert!(!weights_path.exists());

        // Any guest (ReadOnly or ReadWrite) gets 403 on train and reset with zero disk writes.
        for guest in [alpha_ro.clone(), alpha_rw] {
            assert_eq!(
                post_graph_hippo_plasticity_train(
                    State(state.clone()),
                    guest.clone(),
                    Bytes::new(),
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::FORBIDDEN
            );
            assert_eq!(
                post_graph_hippo_plasticity_reset(State(state.clone()), guest, Bytes::new())
                    .await
                    .unwrap_err()
                    .status,
                StatusCode::FORBIDDEN
            );
        }
        assert!(!weights_path.exists());

        // Invalid train & reset payloads return 400 Bad Request with zero disk writes.
        let bad_train_body = Bytes::from(
            serde_json::to_vec(&crate::graphrag::hippo::PlasticityTrainRequest {
                namespace: Some("../escape".to_string()),
                ..crate::graphrag::hippo::PlasticityTrainRequest::default()
            })
            .unwrap(),
        );
        assert_eq!(
            post_graph_hippo_plasticity_train(State(state.clone()), master.clone(), bad_train_body)
                .await
                .unwrap_err()
                .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            post_graph_hippo_plasticity_train(
                State(state.clone()),
                master.clone(),
                Bytes::from_static(b"{invalid"),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        for bad_ns in ["../escape", "alpha/beta", "alpha\\beta", "alpha\x07beta"] {
            let bad_reset_body =
                Bytes::from(serde_json::to_vec(&json!({ "namespace": bad_ns })).unwrap());
            assert_eq!(
                post_graph_hippo_plasticity_reset(
                    State(state.clone()),
                    master.clone(),
                    bad_reset_body,
                )
                .await
                .unwrap_err()
                .status,
                StatusCode::BAD_REQUEST
            );
        }
        assert_eq!(
            post_graph_hippo_plasticity_reset(
                State(state.clone()),
                master.clone(),
                Bytes::from_static(b"{invalid"),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        assert!(!weights_path.exists());

        // Master trains explicit LTP signals in two namespaces (alpha & beta).
        let train_req = crate::graphrag::hippo::PlasticityTrainRequest {
            signals: vec![
                crate::graphrag::hippo::PlasticitySignal {
                    src_id: "phrase:alpha_gateway".to_string(),
                    dst_id: "passage:alpha_doc:0".to_string(),
                    direction: crate::graphrag::hippo::PlasticityDirection::Ltp,
                    strength: 0.9,
                    namespace: "alpha".to_string(),
                    reason: "positive_signal".to_string(),
                },
                crate::graphrag::hippo::PlasticitySignal {
                    src_id: "phrase:beta_secret_ledger".to_string(),
                    dst_id: "passage:beta_doc:0".to_string(),
                    direction: crate::graphrag::hippo::PlasticityDirection::Ltp,
                    strength: 0.9,
                    namespace: "beta".to_string(),
                    reason: "positive_signal".to_string(),
                },
            ],
            ..crate::graphrag::hippo::PlasticityTrainRequest::default()
        };
        let train_body = Bytes::from(serde_json::to_vec(&train_req).unwrap());
        let Json(trained) =
            post_graph_hippo_plasticity_train(State(state.clone()), master.clone(), train_body)
                .await
                .unwrap();
        assert_eq!(trained["ok"], true);
        assert_eq!(trained["summary"]["signals_applied"], 2);
        assert_eq!(trained["summary"]["ltp_updates"], 2);
        assert_eq!(trained["summary"]["total_tracked_edges"], 2);
        assert_eq!(trained["summary"]["persisted"], true);
        assert!(weights_path.exists());

        // ReadOnly scoped guest gets 200 with zero cross-scope leakage and zero disk writes.
        let weights_before_guest_get = std::fs::read(&weights_path).unwrap();
        let Json(guest_stats) = get_graph_hippo_plasticity(State(state.clone()), alpha_ro)
            .await
            .unwrap();
        assert_eq!(guest_stats["ok"], true);
        assert_eq!(guest_stats["plasticity"]["total_tracked_edges"], 1);
        assert_eq!(guest_stats["plasticity"]["potentiated_edges"], 1);
        let guest_top = guest_stats["plasticity"]["top_potentiated"]
            .as_array()
            .unwrap();
        assert_eq!(guest_top.len(), 1);
        assert_eq!(guest_top[0]["namespace"], "alpha");
        assert!(guest_top[0]["multiplier"].as_f64().unwrap() > 1.0);
        let guest_stats_json = guest_stats.to_string();
        assert!(guest_stats_json.contains("phrase:alpha_gateway"));
        for forbidden in ["beta_secret_ledger", "beta_doc", "\"beta\""] {
            assert!(!guest_stats_json.contains(forbidden));
        }
        assert_eq!(
            std::fs::read(&weights_path).unwrap(),
            weights_before_guest_get
        );

        // Master sees both learned edges via GET /api/graph/hippo/plasticity.
        let Json(master_stats) = get_graph_hippo_plasticity(State(state.clone()), master.clone())
            .await
            .unwrap();
        assert_eq!(master_stats["ok"], true);
        assert_eq!(master_stats["plasticity"]["total_tracked_edges"], 2);
        assert_eq!(master_stats["plasticity"]["potentiated_edges"], 2);
        let master_top = master_stats["plasticity"]["top_potentiated"]
            .as_array()
            .unwrap();
        assert_eq!(master_top.len(), 2);
        assert!(master_top
            .iter()
            .all(|edge| edge["multiplier"].as_f64().unwrap() > 1.0));

        // Master resets only the beta namespace, then resets all remaining edges.
        let reset_beta_body =
            Bytes::from(serde_json::to_vec(&json!({ "namespace": "beta" })).unwrap());
        let Json(reset_beta) = post_graph_hippo_plasticity_reset(
            State(state.clone()),
            master.clone(),
            reset_beta_body,
        )
        .await
        .unwrap();
        assert_eq!(reset_beta["ok"], true);
        assert_eq!(reset_beta["summary"]["total_tracked_edges"], 1);

        let Json(after_beta_reset) =
            get_graph_hippo_plasticity(State(state.clone()), master.clone())
                .await
                .unwrap();
        assert_eq!(after_beta_reset["plasticity"]["total_tracked_edges"], 1);
        assert!(!after_beta_reset.to_string().contains("beta_secret_ledger"));

        let Json(reset_all) =
            post_graph_hippo_plasticity_reset(State(state.clone()), master.clone(), Bytes::new())
                .await
                .unwrap();
        assert_eq!(reset_all["ok"], true);
        assert_eq!(reset_all["summary"]["total_tracked_edges"], 0);

        let Json(after_full_reset) = get_graph_hippo_plasticity(State(state), master)
            .await
            .unwrap();
        assert_eq!(after_full_reset["ok"], true);
        assert_eq!(after_full_reset["plasticity"]["total_tracked_edges"], 0);
        assert_eq!(after_full_reset["plasticity"]["potentiated_edges"], 0);
    }

    #[tokio::test]
    async fn test_phase46_wave2_and_prospective_routes_auth_scoping_and_zero_disk_write() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths.clone());

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);

        for (title, content, ns) in [
            (
                "Alpha Gateway Design",
                "AlphaGateway routes traffic through SharedRouter using AlphaCache for low latency.",
                "alpha",
            ),
            (
                "Alpha Failover Plan",
                "AlphaFailover relies on SharedRouter and AlphaCache during regional outages.",
                "alpha",
            ),
            (
                "Beta Archive Ledger",
                "BetaLedger records checkpoints in BetaArchive via BetaPipeline.",
                "beta",
            ),
            (
                "Beta Audit Pipeline",
                "BetaAudit inspects BetaArchive through BetaPipeline daily.",
                "beta",
            ),
        ] {
            let _ = post_remember(
                State(state.clone()),
                master.clone(),
                Json(RememberRequest {
                    title: Some(title.to_string()),
                    content: content.to_string(),
                    namespace: Some(ns.to_string()),
                    ..RememberRequest::default()
                }),
            )
            .await
            .unwrap();
        }

        let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(&paths);
        let kg_path = crate::graphrag::graph::graph_file_path(&paths);
        let weights_path = crate::graphrag::hippo::synaptic_weights_path(&paths);
        let bm25_path = crate::rag::bm25::bm25_index_path(&paths);
        let vector_path = crate::rag::vector::vector_index_path(&paths);
        let rag_stats_path = crate::rag::rag_stats_path(&paths);
        let assert_zero_disk_writes = || {
            assert!(!hippo_path.exists());
            assert!(!kg_path.exists());
            assert!(!weights_path.exists());
            assert!(!bm25_path.exists());
            assert!(!vector_path.exists());
            assert!(!rag_stats_path.exists());
            assert!(!paths.profile_json.exists());
        };
        assert_zero_disk_writes();

        // Invalid control-char query returns 400 Bad Request on both routes with zero disk writes.
        assert_eq!(
            post_graph_hippo_wave2(
                State(state.clone()),
                master.clone(),
                Json(crate::rag::Wave2PprRequest {
                    conductance: crate::graphrag::hippo::ConductanceQueryRequest {
                        base: crate::graphrag::hippo::HippoQueryRequest {
                            query: "Alpha\x07Gateway".to_string(),
                            ..crate::graphrag::hippo::HippoQueryRequest::default()
                        },
                        ..crate::graphrag::hippo::ConductanceQueryRequest::default()
                    },
                    ..crate::rag::Wave2PprRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            post_rag_prospective(
                State(state.clone()),
                master.clone(),
                Json(crate::rag::ProspectiveContextRequest {
                    query: "Alpha\x07Gateway".to_string(),
                    ..crate::rag::ProspectiveContextRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );

        // Empty-scope guest and out-of-scope namespace return 403 Forbidden on both routes.
        assert_eq!(
            post_graph_hippo_wave2(
                State(state.clone()),
                empty_guest.clone(),
                Json(crate::rag::Wave2PprRequest {
                    conductance: crate::graphrag::hippo::ConductanceQueryRequest {
                        base: crate::graphrag::hippo::HippoQueryRequest {
                            query: "AlphaGateway".to_string(),
                            ..crate::graphrag::hippo::HippoQueryRequest::default()
                        },
                        ..crate::graphrag::hippo::ConductanceQueryRequest::default()
                    },
                    ..crate::rag::Wave2PprRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_rag_prospective(
                State(state.clone()),
                empty_guest,
                Json(crate::rag::ProspectiveContextRequest {
                    query: "AlphaGateway".to_string(),
                    ..crate::rag::ProspectiveContextRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_graph_hippo_wave2(
                State(state.clone()),
                alpha_ro.clone(),
                Json(crate::rag::Wave2PprRequest {
                    conductance: crate::graphrag::hippo::ConductanceQueryRequest {
                        base: crate::graphrag::hippo::HippoQueryRequest {
                            query: "BetaLedger".to_string(),
                            namespace: Some("beta".to_string()),
                            ..crate::graphrag::hippo::HippoQueryRequest::default()
                        },
                        ..crate::graphrag::hippo::ConductanceQueryRequest::default()
                    },
                    ..crate::rag::Wave2PprRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_rag_prospective(
                State(state.clone()),
                alpha_ro.clone(),
                Json(crate::rag::ProspectiveContextRequest {
                    query: "BetaLedger".to_string(),
                    namespace: Some("beta".to_string()),
                    ..crate::rag::ProspectiveContextRequest::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_zero_disk_writes();

        // ReadOnly scoped guest gets 200 on both endpoints with zero cross-scope leakage,
        // omitted_for_scope == true when active_file is supplied, and zero disk writes.
        let Json(guest_wave2) = post_graph_hippo_wave2(
            State(state.clone()),
            alpha_ro.clone(),
            Json(crate::rag::Wave2PprRequest {
                conductance: crate::graphrag::hippo::ConductanceQueryRequest {
                    base: crate::graphrag::hippo::HippoQueryRequest {
                        query: "AlphaGateway AlphaCache".to_string(),
                        top_k: 5,
                        ..crate::graphrag::hippo::HippoQueryRequest::default()
                    },
                    ..crate::graphrag::hippo::ConductanceQueryRequest::default()
                },
                ..crate::rag::Wave2PprRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(guest_wave2["ok"], true);
        let guest_wave2_hits = guest_wave2["wave2"]["hits"].as_array().unwrap();
        assert!(!guest_wave2_hits.is_empty());
        assert!(guest_wave2_hits.iter().all(|h| h["namespace"] == "alpha"));
        let guest_wave2_json = guest_wave2.to_string();
        for forbidden in ["BetaLedger", "BetaArchive", "BetaPipeline", "BetaAudit"] {
            assert!(!guest_wave2_json.contains(forbidden));
        }

        let Json(guest_prosp) = post_rag_prospective(
            State(state.clone()),
            alpha_ro,
            Json(crate::rag::ProspectiveContextRequest {
                query: "AlphaGateway AlphaCache".to_string(),
                active_file: Some("src/server/routes_brain.rs".to_string()),
                top_k: 5,
                ..crate::rag::ProspectiveContextRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(guest_prosp["ok"], true);
        assert_eq!(
            guest_prosp["prospective"]["code_blast_hint"]["omitted_for_scope"],
            true
        );
        assert!(
            guest_prosp["prospective"]["code_blast_hint"]["direct_dependents"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(
            guest_prosp["prospective"]["code_blast_hint"]["transitive_dependents"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        assert!(
            guest_prosp["prospective"]["code_blast_hint"]["recommended_tests"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        let guest_prosp_hits = guest_prosp["prospective"]["next_hop_passages"]
            .as_array()
            .unwrap();
        assert!(guest_prosp_hits.iter().all(|h| h["namespace"] == "alpha"));
        let guest_prosp_links = guest_prosp["prospective"]["predicted_latent_links"]
            .as_array()
            .unwrap();
        assert!(guest_prosp_links.iter().all(|edge| {
            edge["namespaces"]
                .as_array()
                .unwrap()
                .iter()
                .all(|ns| ns == "alpha")
        }));
        let guest_prosp_workflows = guest_prosp["prospective"]["workflow_and_rule_hints"]
            .as_array()
            .unwrap();
        assert!(guest_prosp_workflows
            .iter()
            .all(|hint| hint["namespace"] == "alpha"));
        let guest_prosp_json = guest_prosp.to_string();
        for forbidden in ["BetaLedger", "BetaArchive", "BetaPipeline", "BetaAudit"] {
            assert!(!guest_prosp_json.contains(forbidden));
        }
        assert_zero_disk_writes();

        // Master gets 200 on both endpoints with cross-namespace visibility and zero disk writes.
        let Json(master_wave2) = post_graph_hippo_wave2(
            State(state.clone()),
            master.clone(),
            Json(crate::rag::Wave2PprRequest {
                conductance: crate::graphrag::hippo::ConductanceQueryRequest {
                    base: crate::graphrag::hippo::HippoQueryRequest {
                        query: "BetaLedger BetaArchive".to_string(),
                        top_k: 5,
                        ..crate::graphrag::hippo::HippoQueryRequest::default()
                    },
                    ..crate::graphrag::hippo::ConductanceQueryRequest::default()
                },
                ..crate::rag::Wave2PprRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(master_wave2["ok"], true);
        let master_wave2_hits = master_wave2["wave2"]["hits"].as_array().unwrap();
        assert!(!master_wave2_hits.is_empty());
        assert!(master_wave2_hits.iter().any(|h| h["namespace"] == "beta"));
        assert!(master_wave2["wave2"]["trace_en"].is_string());
        assert!(master_wave2["wave2"]["trace_th"].is_string());

        let Json(master_prosp) = post_rag_prospective(
            State(state),
            master,
            Json(crate::rag::ProspectiveContextRequest {
                query: "BetaLedger BetaArchive".to_string(),
                active_file: Some("src/server/routes_brain.rs".to_string()),
                top_k: 5,
                ..crate::rag::ProspectiveContextRequest::default()
            }),
        )
        .await
        .unwrap();
        assert_eq!(master_prosp["ok"], true);
        let master_prosp_hits = master_prosp["prospective"]["next_hop_passages"]
            .as_array()
            .unwrap();
        assert!(!master_prosp_hits.is_empty());
        assert!(master_prosp_hits.iter().any(|h| h["namespace"] == "beta"));
        assert!(master_prosp["prospective"]["anticipatory_brief_en"].is_string());
        assert!(master_prosp["prospective"]["anticipatory_brief_th"].is_string());
        if let Some(hint) = master_prosp["prospective"]["code_blast_hint"].as_object() {
            assert_eq!(hint["omitted_for_scope"], false);
        }
        assert_zero_disk_writes();
    }

    #[tokio::test]
    async fn test_phase50_fix12_proxy_and_summary_hardening() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let empty_guest = guest_auth(&[], TokenPermission::ReadOnly);
        let blank_guest = guest_auth(&["   "], TokenPermission::ReadWrite);

        // 1. get_v1_models fails closed for empty/blank-scope guests and succeeds for scoped/master.
        for guest in [empty_guest, blank_guest] {
            let err = get_v1_models(State(state.clone()), guest).await.unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
        let Json(guest_models) = get_v1_models(State(state.clone()), alpha_ro.clone())
            .await
            .unwrap();
        assert_eq!(guest_models["object"], "list");
        let Json(master_models) = get_v1_models(State(state.clone()), master)
            .await
            .unwrap();
        assert_eq!(master_models["object"], "list");

        // 2. post_v1_chat_completions blocks guest upstream_base_url override and enforces normalized namespace scope.
        let guest_upstream_err = post_v1_chat_completions(
            State(state.clone()),
            alpha_ro.clone(),
            Json(BrainProxyChatRequest {
                model: "panyaforge-brain".to_string(),
                messages: vec![BrainProxyMessage {
                    role: "user".to_string(),
                    content: "Hello".to_string(),
                }],
                temperature: None,
                max_tokens: None,
                upstream_base_url: Some("http://127.0.0.1:9999".to_string()),
                retrieval_mode: RetrievalMode::Hybrid,
                namespace: Some("alpha".to_string()),
                top_k: 5,
                max_context_tokens: 1024,
                dry_run: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(guest_upstream_err.status, StatusCode::FORBIDDEN);

        let guest_ns_forbidden = post_v1_chat_completions(
            State(state.clone()),
            alpha_ro.clone(),
            Json(BrainProxyChatRequest {
                model: "panyaforge-brain".to_string(),
                messages: vec![BrainProxyMessage {
                    role: "user".to_string(),
                    content: "Hello".to_string(),
                }],
                temperature: None,
                max_tokens: None,
                upstream_base_url: None,
                retrieval_mode: RetrievalMode::Hybrid,
                namespace: Some("  beta  ".to_string()),
                top_k: 5,
                max_context_tokens: 1024,
                dry_run: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap_err();
        assert_eq!(guest_ns_forbidden.status, StatusCode::FORBIDDEN);

        let guest_ns_ok = post_v1_chat_completions(
            State(state),
            alpha_ro,
            Json(BrainProxyChatRequest {
                model: "panyaforge-brain".to_string(),
                messages: vec![BrainProxyMessage {
                    role: "user".to_string(),
                    content: "Hello".to_string(),
                }],
                temperature: None,
                max_tokens: None,
                upstream_base_url: None,
                retrieval_mode: RetrievalMode::Hybrid,
                namespace: Some("  alpha  ".to_string()),
                top_k: 5,
                max_context_tokens: 1024,
                dry_run: true,
                ..Default::default()
            }),
        )
        .await
        .unwrap();
        assert!(guest_ns_ok.1 .0.is_object());
        assert!(guest_ns_ok.0.contains_key("x-panyaforge-prefix-hash"));

        // 3. classify_proxy_error aligns 403/400 and strips host paths on 500.
        assert_eq!(
            classify_proxy_error(anyhow::anyhow!("Forbidden access")).status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            classify_proxy_error(anyhow::anyhow!("scope mismatch")).status,
            StatusCode::FORBIDDEN
        );
        for msg in [
            "invalid parameter",
            "field must not contain control chars",
            "payload exceeds limit",
        ] {
            assert_eq!(
                classify_proxy_error(anyhow::anyhow!("{msg}")).status,
                StatusCode::BAD_REQUEST
            );
        }
        let err500 = classify_proxy_error(anyhow::anyhow!(
            "failed to read /Users/alice/vault/deployments/serve_0.json: permission denied"
        ));
        assert_eq!(err500.status, StatusCode::INTERNAL_SERVER_ERROR);
        assert!(!err500.message.contains("/Users/alice"));
        assert!(err500.message.contains("[PATH]"));
        assert!(err500.message.contains("permission denied"));
    }

    #[tokio::test]
    async fn test_workspace_http_routes_scoped_and_fail_closed() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();
        let state = BrainState(paths);

        let master = Some(Extension(AuthContext::Master));
        let alpha_ro = guest_auth(&["alpha"], TokenPermission::ReadOnly);
        let alpha_rw = guest_auth(&["alpha"], TokenPermission::ReadWrite);
        let empty_guest = guest_auth(&[], TokenPermission::ReadWrite);

        let json_bytes = |v: Value| Bytes::from(serde_json::to_vec(&v).unwrap());

        // 1. Seed a secret record in `beta` via master so we can verify cross-scope isolation.
        let Json(beta_agent) = post_brain_workspace_agents(
            State(state.clone()),
            master.clone(),
            json_bytes(json!({
                "action": "register",
                "scope": "beta",
                "conversation_id": "conv-beta",
                "agent_id": "beta-root",
                "role": "coordinator",
                "owned_paths": ["src/beta.rs"]
            })),
        )
        .await
        .unwrap();
        assert_eq!(beta_agent["ok"], true);
        assert_eq!(beta_agent["action"], "register");

        let Json(beta_tmp) = post_brain_workspace_temp_memory(
            State(state.clone()),
            master.clone(),
            json_bytes(json!({
                "action": "write",
                "scope": "beta",
                "conversation_id": "conv-beta",
                "agent_id": "beta-root",
                "title": "Beta Secret",
                "content": "Confidential beta scratchpad"
            })),
        )
        .await
        .unwrap();
        let beta_temp_id = beta_tmp["item"]["id"].as_str().unwrap().to_string();

        // 2. Empty-scope guest fails closed with 403 on all 4 routes.
        assert_eq!(
            get_brain_workspace(
                State(state.clone()),
                empty_guest.clone(),
                Query(BrainWorkspaceQuery::default()),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_agents(
                State(state.clone()),
                empty_guest.clone(),
                json_bytes(json!({ "action": "register", "agent_id": "x" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_temp_memory(
                State(state.clone()),
                empty_guest.clone(),
                json_bytes(json!({ "action": "read" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_tasks(
                State(state.clone()),
                empty_guest,
                json_bytes(json!({ "action": "status" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );

        // 3. ReadWrite guest in `alpha` runs full lifecycle (agents, temp-memory, task stack + pullback).
        let Json(reg) = post_brain_workspace_agents(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "register",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "role": "lead",
                "owned_paths": ["src/alpha.rs"]
            })),
        )
        .await
        .unwrap();
        assert_eq!(reg["ok"], true);
        assert_eq!(reg["agent"]["agent_id"], "alpha-root");

        let Json(started) = post_brain_workspace_tasks(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "start",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "title": "Build OAuth login",
                "goal": "Implement OAuth login flow and token verification"
            })),
        )
        .await
        .unwrap();
        assert_eq!(started["ok"], true);
        assert_eq!(started["action"], "start");

        let Json(cp) = post_brain_workspace_tasks(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "checkpoint",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "checkpoint_summary": "Finished PKCE verifier"
            })),
        )
        .await
        .unwrap();
        assert_eq!(cp["task"]["checkpoint_summary"], "Finished PKCE verifier");

        let Json(written_tmp) = post_brain_workspace_temp_memory(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "write",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "title": "OAuth Redirect Note",
                "content": "Callback must use exact loopback URI"
            })),
        )
        .await
        .unwrap();
        let alpha_temp_id = written_tmp["item"]["id"].as_str().unwrap().to_string();

        let Json(interrupted) = post_brain_workspace_tasks(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "interrupt",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "interrupt_reason": "Urgent hotfix",
                "new_title": "Fix Docker port",
                "new_goal": "Repair nginx upstream port mismatch"
            })),
        )
        .await
        .unwrap();
        assert_eq!(interrupted["stack_depth"], 2);
        assert_eq!(interrupted["suspended_task"]["title"], "Build OAuth login");

        let Json(completed) = post_brain_workspace_tasks(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "complete",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "completion_summary": "Updated port to 7860",
                "auto_pullback": true
            })),
        )
        .await
        .unwrap();
        assert_eq!(completed["completed_task"]["title"], "Fix Docker port");
        assert_eq!(
            completed["pullback"]["resumed_task"]["title"],
            "Build OAuth login"
        );

        let Json(promoted) = post_brain_workspace_temp_memory(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "promote",
                "temp_id": alpha_temp_id,
                "namespace": "alpha"
            })),
        )
        .await
        .unwrap();
        assert_eq!(promoted["ok"], true);
        assert_eq!(promoted["namespace"], "alpha");

        let Json(cleared) = post_brain_workspace_temp_memory(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "clear",
                "scope": "alpha",
                "conversation_id": "conv-1"
            })),
        )
        .await
        .unwrap();
        assert_eq!(cleared["ok"], true);

        let Json(done_agent) = post_brain_workspace_agents(
            State(state.clone()),
            alpha_rw.clone(),
            json_bytes(json!({
                "action": "complete",
                "scope": "alpha",
                "agent_id": "alpha-root",
                "handoff_summary": "All done"
            })),
        )
        .await
        .unwrap();
        assert_eq!(done_agent["agent"]["status"], "completed");

        // 4. ReadOnly guest in `alpha` is allowed on read/status/check_drift/overview and sees ONLY `alpha`.
        let Json(overview) = get_brain_workspace(
            State(state.clone()),
            alpha_ro.clone(),
            Query(BrainWorkspaceQuery::default()),
        )
        .await
        .unwrap();
        assert_eq!(overview.total_agents_count, 1);
        assert_eq!(overview.agent_tree[0].agent.scope, "alpha");

        let Json(read_res) = post_brain_workspace_temp_memory(
            State(state.clone()),
            alpha_ro.clone(),
            json_bytes(json!({ "action": "read" })),
        )
        .await
        .unwrap();
        assert_eq!(read_res["ok"], true);
        assert_eq!(read_res["count"], 0);

        let Json(status_res) = post_brain_workspace_tasks(
            State(state.clone()),
            alpha_ro.clone(),
            json_bytes(json!({ "action": "status", "scope": "alpha", "conversation_id": "conv-1" })),
        )
        .await
        .unwrap();
        assert_eq!(status_res["stack"]["active_task"]["title"], "Build OAuth login");

        let Json(drift_res) = post_brain_workspace_tasks(
            State(state.clone()),
            alpha_ro.clone(),
            json_bytes(json!({
                "action": "check_drift",
                "scope": "alpha",
                "conversation_id": "conv-1",
                "agent_id": "alpha-root",
                "message": "by the way what should we eat for dinner tonight"
            })),
        )
        .await
        .unwrap();
        assert_eq!(drift_res["ok"], true);
        assert_eq!(drift_res["assessment"]["on_topic"], false);

        // 5. ReadOnly guest is rejected with 403 on ALL mutating actions.
        for payload in [
            json!({ "action": "register", "scope": "alpha", "agent_id": "ro-agent" }),
            json!({ "action": "complete", "scope": "alpha", "agent_id": "alpha-root" }),
        ] {
            let err = post_brain_workspace_agents(
                State(state.clone()),
                alpha_ro.clone(),
                json_bytes(payload),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
        for payload in [
            json!({ "action": "write", "scope": "alpha", "title": "t", "content": "c" }),
            json!({ "action": "promote", "temp_id": beta_temp_id }),
            json!({ "action": "clear", "scope": "alpha", "conversation_id": "conv-1" }),
        ] {
            let err = post_brain_workspace_temp_memory(
                State(state.clone()),
                alpha_ro.clone(),
                json_bytes(payload),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }
        for payload in [
            json!({ "action": "start", "scope": "alpha", "title": "t", "goal": "g" }),
            json!({ "action": "checkpoint", "scope": "alpha", "checkpoint_summary": "x" }),
            json!({ "action": "interrupt", "scope": "alpha", "new_title": "t", "new_goal": "g" }),
            json!({ "action": "resume", "scope": "alpha" }),
            json!({ "action": "complete", "scope": "alpha" }),
        ] {
            let err = post_brain_workspace_tasks(
                State(state.clone()),
                alpha_ro.clone(),
                json_bytes(payload),
            )
            .await
            .unwrap_err();
            assert_eq!(err.status, StatusCode::FORBIDDEN);
        }

        // 6. Cross-scope requests are rejected with 403 for both ReadOnly and ReadWrite guests.
        assert_eq!(
            get_brain_workspace(
                State(state.clone()),
                alpha_ro.clone(),
                Query(BrainWorkspaceQuery {
                    scope: Some("beta".to_string()),
                    ..Default::default()
                }),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_agents(
                State(state.clone()),
                alpha_rw.clone(),
                json_bytes(json!({ "action": "register", "scope": "beta", "agent_id": "x" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_agents(
                State(state.clone()),
                alpha_rw.clone(),
                json_bytes(json!({ "action": "complete", "agent_id": "beta-root" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_temp_memory(
                State(state.clone()),
                alpha_rw.clone(),
                json_bytes(json!({ "action": "promote", "temp_id": beta_temp_id })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_tasks(
                State(state.clone()),
                alpha_rw.clone(),
                json_bytes(json!({ "action": "start", "scope": "beta", "title": "t", "goal": "g" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::FORBIDDEN
        );
        assert_eq!(
            post_brain_workspace_tasks(
                State(state),
                alpha_rw,
                json_bytes(json!({ "action": "unknown_op", "scope": "alpha" })),
            )
            .await
            .unwrap_err()
            .status,
            StatusCode::BAD_REQUEST
        );
    }
}
