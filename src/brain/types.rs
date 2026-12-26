use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;

/// Kind of explicit or extracted memory stored in the Second Brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MemoryKind {
    #[default]
    Semantic,
    Episodic,
    Procedural,
    Decision,
    Preference,
    ProjectFact,
    BugFix,
    Bookmark,
}

impl MemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Semantic => "semantic",
            Self::Episodic => "episodic",
            Self::Procedural => "procedural",
            Self::Decision => "decision",
            Self::Preference => "preference",
            Self::ProjectFact => "project_fact",
            Self::BugFix => "bug_fix",
            Self::Bookmark => "bookmark",
        }
    }

    pub fn parse_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "episodic" | "event" | "session" => Self::Episodic,
            "procedural" | "howto" | "workflow" | "skill" => Self::Procedural,
            "decision" | "adr" | "choice" => Self::Decision,
            "preference" | "pref" | "style" | "rule" => Self::Preference,
            "project_fact" | "project" | "architecture" => Self::ProjectFact,
            "bug_fix" | "bug" | "fix" | "postmortem" => Self::BugFix,
            "bookmark" | "link" | "reference" => Self::Bookmark,
            _ => Self::Semantic,
        }
    }
}

/// Source type for any document ingested into the Second Brain.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BrainDocKind {
    #[default]
    Memory,
    Session,
    Markdown,
    ObsidianNote,
    CodeFile,
    OcrNote,
    AsrTranscript,
    PlainText,
    JsonData,
    HtmlPage,
}

impl BrainDocKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Memory => "memory",
            Self::Session => "session",
            Self::Markdown => "markdown",
            Self::ObsidianNote => "obsidian_note",
            Self::CodeFile => "code_file",
            Self::OcrNote => "ocr_note",
            Self::AsrTranscript => "asr_transcript",
            Self::PlainText => "plain_text",
            Self::JsonData => "json_data",
            Self::HtmlPage => "html_page",
        }
    }
}

/// An explicit memory written by a user or any connected AI agent via MCP/CLI/API.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryItem {
    pub id: String,
    pub content: String,
    #[serde(default)]
    pub title: String,
    #[serde(default)]
    pub kind: MemoryKind,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub source_agent: String,
    #[serde(default)]
    pub source_ref: Option<String>,
    /// Importance score in `[0.0, 1.0]`.
    #[serde(default = "default_importance")]
    pub importance: f32,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub last_accessed_at: Option<String>,
    #[serde(default)]
    pub access_count: u64,
    #[serde(default)]
    pub expires_at: Option<String>,
    #[serde(default)]
    pub supersedes: Option<String>,
    #[serde(default)]
    pub content_hash: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

fn default_namespace() -> String {
    "default".to_string()
}

fn default_importance() -> f32 {
    0.7
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RememberRequest {
    pub content: String,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub kind: Option<MemoryKind>,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub source_agent: Option<String>,
    #[serde(default)]
    pub source_ref: Option<String>,
    #[serde(default)]
    pub importance: Option<f32>,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub ttl_days: Option<u32>,
    #[serde(default)]
    pub supersedes: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RecallQuery {
    pub query: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub kind: Option<MemoryKind>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub source_agent: Option<String>,
    #[serde(default)]
    pub pinned_only: bool,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub include_expired: bool,
}

fn default_top_k() -> usize {
    10
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryRecallHit {
    pub item: MemoryItem,
    pub score: f64,
    pub matched_terms: Vec<String>,
}

/// Normalized document stored in the Second Brain corpus (ready for chunking, RAG, and GraphRAG).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainDocument {
    pub id: String,
    pub title: String,
    pub content: String,
    pub kind: BrainDocKind,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub source: String,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub wikilinks: Vec<String>,
    #[serde(default)]
    pub symbols: Vec<String>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub updated_at: String,
    #[serde(default)]
    pub content_hash: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// A structure-aware chunk produced from a `BrainDocument` or `MemoryItem`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainChunk {
    pub id: String,
    pub doc_id: String,
    pub doc_title: String,
    pub kind: BrainDocKind,
    pub namespace: String,
    pub source: String,
    #[serde(default)]
    pub source_path: Option<String>,
    #[serde(default)]
    pub section: String,
    pub chunk_index: usize,
    pub total_chunks: usize,
    pub text: String,
    pub token_estimate: usize,
    pub char_start: usize,
    pub char_end: usize,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub created_at: String,
    #[serde(default)]
    pub content_hash: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainIngestConfig {
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default = "default_true")]
    pub include_sessions: bool,
    #[serde(default = "default_true")]
    pub include_memories: bool,
    #[serde(default = "default_true")]
    pub include_ocr_asr: bool,
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default = "default_max_files")]
    pub max_files: usize,
    #[serde(default = "default_max_file_bytes")]
    pub max_file_bytes: u64,
    #[serde(default = "default_true")]
    pub redact_pii: bool,
    #[serde(default)]
    pub force_reindex: bool,
}

fn default_true() -> bool {
    true
}

fn default_max_files() -> usize {
    2_000
}

fn default_max_file_bytes() -> u64 {
    2 * 1024 * 1024
}

impl Default for BrainIngestConfig {
    fn default() -> Self {
        Self {
            namespace: default_namespace(),
            include_sessions: true,
            include_memories: true,
            include_ocr_asr: true,
            paths: Vec::new(),
            max_files: default_max_files(),
            max_file_bytes: default_max_file_bytes(),
            redact_pii: true,
            force_reindex: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BrainIngestReport {
    pub documents_total: usize,
    pub documents_added: usize,
    pub documents_updated: usize,
    pub documents_skipped_unchanged: usize,
    pub chunks_total: usize,
    pub sessions_ingested: usize,
    pub memories_ingested: usize,
    pub files_ingested: usize,
    pub ocr_asr_ingested: usize,
    pub pii_redactions: usize,
    pub warnings: Vec<String>,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BrainTimelineEntry {
    pub id: String,
    pub timestamp: String,
    pub entry_type: String,
    pub namespace: String,
    pub source: String,
    pub title: String,
    pub snippet: String,
    pub tags: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BrainOverview {
    pub memories_count: usize,
    pub pinned_memories: usize,
    pub documents_count: usize,
    pub chunks_count: usize,
    pub namespaces: Vec<String>,
    pub connected_sources: Vec<String>,
    pub rag_indexed_chunks: usize,
    pub rag_vocab_size: usize,
    pub rag_embedding_dim: usize,
    pub rag_embedding_provider: String,
    pub graph_entities: usize,
    pub graph_edges: usize,
    pub graph_communities: usize,
    pub last_indexed_at: Option<String>,
    pub last_graph_built_at: Option<String>,
}

// ============================================================================
// Hybrid RAG Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RetrievalMode {
    Bm25,
    Vector,
    #[default]
    Hybrid,
    GraphLocal,
    GraphGlobal,
    GraphHybrid,
}

impl RetrievalMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Bm25 => "bm25",
            Self::Vector => "vector",
            Self::Hybrid => "hybrid",
            Self::GraphLocal => "graph_local",
            Self::GraphGlobal => "graph_global",
            Self::GraphHybrid => "graph_hybrid",
        }
    }

    pub fn parse_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "bm25" | "keyword" | "lexical" => Self::Bm25,
            "vector" | "dense" | "semantic" => Self::Vector,
            "graph_local" | "local" => Self::GraphLocal,
            "graph_global" | "global" => Self::GraphGlobal,
            "graph_hybrid" | "drift" | "graphrag" | "graph" => Self::GraphHybrid,
            _ => Self::Hybrid,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingConfig {
    /// `"local_hash"` (pure Rust offline) or `"openai_compat"` (Ollama/vLLM/OpenAI `/v1/embeddings`).
    #[serde(default = "default_embedding_provider")]
    pub provider: String,
    #[serde(default = "default_embedding_dim")]
    pub dim: usize,
    #[serde(default)]
    pub endpoint_url: Option<String>,
    #[serde(default)]
    pub model: Option<String>,
    #[serde(default)]
    pub api_key_env: Option<String>,
}

fn default_embedding_provider() -> String {
    "local_hash".to_string()
}

fn default_embedding_dim() -> usize {
    256
}

impl Default for EmbeddingConfig {
    fn default() -> Self {
        Self {
            provider: default_embedding_provider(),
            dim: default_embedding_dim(),
            endpoint_url: None,
            model: None,
            api_key_env: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagQueryRequest {
    pub query: String,
    #[serde(default)]
    pub mode: RetrievalMode,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub kind: Option<BrainDocKind>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
    /// RRF alpha weighting: `[0.0..1.0]` favoring vector over BM25 (default `0.5`).
    #[serde(default = "default_alpha")]
    pub alpha: f64,
    /// MMR diversity lambda in `[0.0..1.0]` (1.0 = pure relevance, 0.7 = balanced diversity).
    #[serde(default = "default_mmr")]
    pub mmr_lambda: f64,
    #[serde(default = "default_true")]
    pub recency_boost: bool,
    /// Optional token budget for packed context output.
    #[serde(default = "default_context_budget")]
    pub max_context_tokens: usize,
}

fn default_alpha() -> f64 {
    0.5
}

fn default_mmr() -> f64 {
    0.75
}

fn default_context_budget() -> usize {
    2_048
}

impl Default for RagQueryRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            mode: RetrievalMode::Hybrid,
            top_k: default_top_k(),
            namespace: None,
            source: None,
            kind: None,
            tags: Vec::new(),
            after: None,
            before: None,
            alpha: default_alpha(),
            mmr_lambda: default_mmr(),
            recency_boost: true,
            max_context_tokens: default_context_budget(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagHit {
    pub rank: usize,
    pub chunk: BrainChunk,
    pub score: f64,
    pub bm25_score: f64,
    pub vector_score: f64,
    pub graph_score: f64,
    pub citation_id: String,
    pub matched_terms: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PackedCitation {
    pub citation_id: String,
    pub chunk_id: String,
    pub doc_id: String,
    pub title: String,
    pub source: String,
    pub section: String,
    pub score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct PackedContext {
    pub text: String,
    pub token_estimate: usize,
    pub budget_tokens: usize,
    pub chunks_included: usize,
    pub citations: Vec<PackedCitation>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RagQueryResponse {
    pub query: String,
    pub mode: RetrievalMode,
    pub hits: Vec<RagHit>,
    pub packed_context: PackedContext,
    pub total_candidates: usize,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RagIndexStats {
    pub chunks_indexed: usize,
    pub vocab_size: usize,
    pub avg_doc_len: f64,
    pub embedding_dim: usize,
    pub embedding_provider: String,
    pub indexed_at: String,
    pub elapsed_ms: u64,
}

// ============================================================================
// Knowledge Graph & GraphRAG Types
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EntityType {
    #[default]
    Concept,
    Project,
    File,
    Symbol,
    Tool,
    Model,
    Person,
    Decision,
    Bug,
    Tag,
    Organization,
    Url,
}

impl EntityType {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Concept => "concept",
            Self::Project => "project",
            Self::File => "file",
            Self::Symbol => "symbol",
            Self::Tool => "tool",
            Self::Model => "model",
            Self::Person => "person",
            Self::Decision => "decision",
            Self::Bug => "bug",
            Self::Tag => "tag",
            Self::Organization => "organization",
            Self::Url => "url",
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEntity {
    pub id: String,
    pub name: String,
    pub canonical_key: String,
    pub entity_type: EntityType,
    #[serde(default)]
    pub aliases: Vec<String>,
    #[serde(default)]
    pub description: String,
    #[serde(default)]
    pub namespaces: Vec<String>,
    #[serde(default)]
    pub source_doc_ids: Vec<String>,
    #[serde(default)]
    pub source_chunk_ids: Vec<String>,
    #[serde(default)]
    pub mention_count: usize,
    #[serde(default)]
    pub degree: usize,
    #[serde(default)]
    pub pagerank: f64,
    #[serde(default)]
    pub community_id: Option<usize>,
    #[serde(default)]
    pub first_seen: String,
    #[serde(default)]
    pub last_seen: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphEdge {
    pub id: String,
    pub source_id: String,
    pub target_id: String,
    pub relation: String,
    #[serde(default = "default_weight")]
    pub weight: f64,
    #[serde(default)]
    pub evidence: Vec<String>,
    #[serde(default)]
    pub source_chunk_ids: Vec<String>,
    #[serde(default)]
    pub first_seen: String,
    #[serde(default)]
    pub last_seen: String,
}

fn default_weight() -> f64 {
    1.0
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphClaim {
    pub id: String,
    pub subject_id: String,
    pub predicate: String,
    pub object_text: String,
    pub confidence: f64,
    pub source_chunk_id: String,
    pub timestamp: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphCommunity {
    pub id: usize,
    pub level: usize,
    pub title: String,
    pub summary_en: String,
    pub summary_th: String,
    pub entity_ids: Vec<String>,
    pub top_entities: Vec<String>,
    pub top_relations: Vec<String>,
    pub key_findings: Vec<String>,
    pub density: f64,
    pub rank_score: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct KnowledgeGraphSnapshot {
    pub version: u32,
    pub built_at: String,
    pub entities: Vec<GraphEntity>,
    pub edges: Vec<GraphEdge>,
    pub claims: Vec<GraphClaim>,
    pub communities: Vec<GraphCommunity>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GraphBuildReport {
    pub entities_count: usize,
    pub edges_count: usize,
    pub claims_count: usize,
    pub communities_count: usize,
    pub docs_processed: usize,
    pub chunks_processed: usize,
    pub built_at: String,
    pub elapsed_ms: u64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphPathResult {
    pub from_query: String,
    pub to_query: String,
    pub found: bool,
    pub hops: usize,
    pub entities: Vec<GraphEntity>,
    pub edges: Vec<GraphEdge>,
    pub explanation_en: String,
    pub explanation_th: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphQueryRequest {
    pub query: String,
    /// `"local"`, `"global"`, or `"hybrid"` (DRIFT).
    #[serde(default = "default_graph_mode")]
    pub mode: String,
    #[serde(default = "default_top_k")]
    pub top_k: usize,
    #[serde(default = "default_hops")]
    pub max_hops: usize,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default = "default_context_budget")]
    pub max_context_tokens: usize,
}

fn default_graph_mode() -> String {
    "hybrid".to_string()
}

fn default_hops() -> usize {
    2
}

impl Default for GraphQueryRequest {
    fn default() -> Self {
        Self {
            query: String::new(),
            mode: default_graph_mode(),
            top_k: default_top_k(),
            max_hops: default_hops(),
            namespace: None,
            max_context_tokens: default_context_budget(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GraphQueryResponse {
    pub query: String,
    pub mode: String,
    pub matched_entities: Vec<GraphEntity>,
    pub subgraph_edges: Vec<GraphEdge>,
    pub matched_communities: Vec<GraphCommunity>,
    pub claims: Vec<GraphClaim>,
    pub supporting_chunks: Vec<RagHit>,
    pub synthesis_en: String,
    pub synthesis_th: String,
    pub packed_context: PackedContext,
    pub elapsed_ms: u64,
}

// ============================================================================
// Bridge: Second Brain <-> Data Factory Fine-Tuning, Eval & Local RAG Proxy
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BrainDatasetFormat {
    #[default]
    RagSft,
    GraphSft,
    EmbeddingTriplets,
    RagDpo,
    MemorySft,
}

impl BrainDatasetFormat {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::RagSft => "rag_sft",
            Self::GraphSft => "graph_sft",
            Self::EmbeddingTriplets => "embedding_triplets",
            Self::RagDpo => "rag_dpo",
            Self::MemorySft => "memory_sft",
        }
    }

    pub fn parse_loose(s: &str) -> Self {
        match s.trim().to_ascii_lowercase().replace('-', "_").as_str() {
            "graph_sft" | "graph" | "graphrag" => Self::GraphSft,
            "embedding_triplets" | "embedding" | "triplets" => Self::EmbeddingTriplets,
            "rag_dpo" | "dpo" | "preference" => Self::RagDpo,
            "memory_sft" | "memory" => Self::MemorySft,
            _ => Self::RagSft,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainDatasetExportConfig {
    #[serde(default)]
    pub format: BrainDatasetFormat,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default = "default_max_examples")]
    pub max_examples: usize,
    #[serde(default = "default_val_ratio")]
    pub val_ratio: f64,
    #[serde(default = "default_true")]
    pub include_abstention_negatives: bool,
    #[serde(default)]
    pub output_dir: Option<String>,
}

fn default_max_examples() -> usize {
    500
}

fn default_val_ratio() -> f64 {
    0.1
}

impl Default for BrainDatasetExportConfig {
    fn default() -> Self {
        Self {
            format: BrainDatasetFormat::RagSft,
            namespace: None,
            max_examples: default_max_examples(),
            val_ratio: default_val_ratio(),
            include_abstention_negatives: true,
            output_dir: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BrainDatasetExportResult {
    pub format: BrainDatasetFormat,
    pub train_path: String,
    pub val_path: String,
    pub train_examples: usize,
    pub val_examples: usize,
    pub recommended_paradigm: String,
    pub notes_en: Vec<String>,
    pub notes_th: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RagEvalCase {
    pub query: String,
    #[serde(default)]
    pub expected_doc_ids: Vec<String>,
    #[serde(default)]
    pub expected_keywords: Vec<String>,
    #[serde(default)]
    pub reference_answer: Option<String>,
    #[serde(default)]
    pub candidate_answer: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RagEvalCaseScore {
    pub query: String,
    pub recall_at_k: f64,
    pub precision_at_k: f64,
    pub mrr: f64,
    pub ndcg_at_k: f64,
    pub faithfulness: f64,
    pub answer_relevance: f64,
    pub citation_accuracy: f64,
    pub graph_entity_coverage: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RagEvalReport {
    pub mode: RetrievalMode,
    pub top_k: usize,
    pub total_cases: usize,
    pub mean_recall_at_k: f64,
    pub mean_precision_at_k: f64,
    pub mean_mrr: f64,
    pub mean_ndcg_at_k: f64,
    pub mean_faithfulness: f64,
    pub mean_answer_relevance: f64,
    pub mean_citation_accuracy: f64,
    pub mean_graph_entity_coverage: f64,
    pub cases: Vec<RagEvalCaseScore>,
    pub evaluated_at: String,
}

/// OpenAI-compatible RAG/GraphRAG Proxy Request (`/v1/chat/completions`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainProxyChatRequest {
    #[serde(default = "default_proxy_model")]
    pub model: String,
    pub messages: Vec<BrainProxyMessage>,
    #[serde(default)]
    pub temperature: Option<f32>,
    #[serde(default)]
    pub max_tokens: Option<usize>,
    /// Upstream OpenAI-compatible base URL (e.g. `http://127.0.0.1:8000/v1`).
    /// When omitted or `dry_run == true`, returns the augmented context + citations directly.
    #[serde(default)]
    pub upstream_base_url: Option<String>,
    #[serde(default)]
    pub retrieval_mode: RetrievalMode,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default = "default_proxy_top_k")]
    pub top_k: usize,
    #[serde(default = "default_context_budget")]
    pub max_context_tokens: usize,
    #[serde(default)]
    pub dry_run: bool,
}

fn default_proxy_model() -> String {
    "panyaforge-brain".to_string()
}

fn default_proxy_top_k() -> usize {
    6
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainProxyMessage {
    pub role: String,
    pub content: String,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn memory_kind_serde_roundtrip_as_str_and_parse_loose() {
        assert_eq!(MemoryKind::default(), MemoryKind::Semantic);

        let variants = [
            (MemoryKind::Semantic, "semantic"),
            (MemoryKind::Episodic, "episodic"),
            (MemoryKind::Procedural, "procedural"),
            (MemoryKind::Decision, "decision"),
            (MemoryKind::Preference, "preference"),
            (MemoryKind::ProjectFact, "project_fact"),
            (MemoryKind::BugFix, "bug_fix"),
            (MemoryKind::Bookmark, "bookmark"),
        ];

        for (kind, expected) in variants {
            assert_eq!(kind.as_str(), expected);
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let parsed: MemoryKind = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, kind);
            assert_eq!(MemoryKind::parse_loose(expected), kind);
        }

        let aliases = [
            ("event", MemoryKind::Episodic),
            ("session", MemoryKind::Episodic),
            ("  EPISODIC ", MemoryKind::Episodic),
            ("howto", MemoryKind::Procedural),
            ("workflow", MemoryKind::Procedural),
            ("skill", MemoryKind::Procedural),
            ("WorkFlow", MemoryKind::Procedural),
            ("adr", MemoryKind::Decision),
            ("choice", MemoryKind::Decision),
            ("  ADR  ", MemoryKind::Decision),
            ("pref", MemoryKind::Preference),
            ("style", MemoryKind::Preference),
            ("rule", MemoryKind::Preference),
            ("PREF", MemoryKind::Preference),
            ("project", MemoryKind::ProjectFact),
            ("architecture", MemoryKind::ProjectFact),
            ("  Project-Fact  ", MemoryKind::ProjectFact),
            ("bug", MemoryKind::BugFix),
            ("fix", MemoryKind::BugFix),
            ("postmortem", MemoryKind::BugFix),
            ("BUG-FIX", MemoryKind::BugFix),
            ("PostMortem", MemoryKind::BugFix),
            ("link", MemoryKind::Bookmark),
            ("reference", MemoryKind::Bookmark),
            ("Reference", MemoryKind::Bookmark),
            ("SEMANTIC", MemoryKind::Semantic),
            ("", MemoryKind::Semantic),
            ("   ", MemoryKind::Semantic),
            ("unknown-kind", MemoryKind::Semantic),
        ];

        for (input, expected) in aliases {
            assert_eq!(
                MemoryKind::parse_loose(input),
                expected,
                "failed for alias input {input:?}"
            );
        }

        assert!(serde_json::from_str::<MemoryKind>(r#""unknown_kind""#).is_err());
    }

    #[test]
    fn brain_doc_kind_serde_roundtrip_and_as_str() {
        assert_eq!(BrainDocKind::default(), BrainDocKind::Memory);

        let variants = [
            (BrainDocKind::Memory, "memory"),
            (BrainDocKind::Session, "session"),
            (BrainDocKind::Markdown, "markdown"),
            (BrainDocKind::ObsidianNote, "obsidian_note"),
            (BrainDocKind::CodeFile, "code_file"),
            (BrainDocKind::OcrNote, "ocr_note"),
            (BrainDocKind::AsrTranscript, "asr_transcript"),
            (BrainDocKind::PlainText, "plain_text"),
            (BrainDocKind::JsonData, "json_data"),
            (BrainDocKind::HtmlPage, "html_page"),
        ];

        for (kind, expected) in variants {
            assert_eq!(kind.as_str(), expected);
            let json = serde_json::to_string(&kind).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let parsed: BrainDocKind = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, kind);
        }

        assert!(serde_json::from_str::<BrainDocKind>(r#""not_a_doc_kind""#).is_err());
    }

    #[test]
    fn retrieval_mode_serde_roundtrip_as_str_and_parse_loose() {
        assert_eq!(RetrievalMode::default(), RetrievalMode::Hybrid);

        let variants = [
            (RetrievalMode::Bm25, "bm25"),
            (RetrievalMode::Vector, "vector"),
            (RetrievalMode::Hybrid, "hybrid"),
            (RetrievalMode::GraphLocal, "graph_local"),
            (RetrievalMode::GraphGlobal, "graph_global"),
            (RetrievalMode::GraphHybrid, "graph_hybrid"),
        ];

        for (mode, expected) in variants {
            assert_eq!(mode.as_str(), expected);
            let json = serde_json::to_string(&mode).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let parsed: RetrievalMode = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, mode);
            assert_eq!(RetrievalMode::parse_loose(expected), mode);
        }

        let aliases = [
            ("keyword", RetrievalMode::Bm25),
            ("lexical", RetrievalMode::Bm25),
            ("  BM25  ", RetrievalMode::Bm25),
            ("dense", RetrievalMode::Vector),
            ("semantic", RetrievalMode::Vector),
            ("Dense", RetrievalMode::Vector),
            ("local", RetrievalMode::GraphLocal),
            ("  Graph-Local  ", RetrievalMode::GraphLocal),
            ("global", RetrievalMode::GraphGlobal),
            ("GRAPH-GLOBAL", RetrievalMode::GraphGlobal),
            ("drift", RetrievalMode::GraphHybrid),
            ("graphrag", RetrievalMode::GraphHybrid),
            ("graph", RetrievalMode::GraphHybrid),
            ("Graph-Hybrid", RetrievalMode::GraphHybrid),
            ("DRIFT", RetrievalMode::GraphHybrid),
            ("GraphRAG", RetrievalMode::GraphHybrid),
            ("HYBRID", RetrievalMode::Hybrid),
            ("", RetrievalMode::Hybrid),
            ("   ", RetrievalMode::Hybrid),
            ("unknown-mode", RetrievalMode::Hybrid),
        ];

        for (input, expected) in aliases {
            assert_eq!(
                RetrievalMode::parse_loose(input),
                expected,
                "failed for alias input {input:?}"
            );
        }

        assert!(serde_json::from_str::<RetrievalMode>(r#""invalid_mode""#).is_err());
    }

    #[test]
    fn entity_type_serde_roundtrip_and_as_str() {
        assert_eq!(EntityType::default(), EntityType::Concept);

        let variants = [
            (EntityType::Concept, "concept"),
            (EntityType::Project, "project"),
            (EntityType::File, "file"),
            (EntityType::Symbol, "symbol"),
            (EntityType::Tool, "tool"),
            (EntityType::Model, "model"),
            (EntityType::Person, "person"),
            (EntityType::Decision, "decision"),
            (EntityType::Bug, "bug"),
            (EntityType::Tag, "tag"),
            (EntityType::Organization, "organization"),
            (EntityType::Url, "url"),
        ];

        for (entity_type, expected) in variants {
            assert_eq!(entity_type.as_str(), expected);
            let json = serde_json::to_string(&entity_type).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let parsed: EntityType = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, entity_type);
        }

        assert!(serde_json::from_str::<EntityType>(r#""not_an_entity""#).is_err());
    }

    #[test]
    fn brain_dataset_format_serde_roundtrip_as_str_and_parse_loose() {
        assert_eq!(BrainDatasetFormat::default(), BrainDatasetFormat::RagSft);

        let variants = [
            (BrainDatasetFormat::RagSft, "rag_sft"),
            (BrainDatasetFormat::GraphSft, "graph_sft"),
            (BrainDatasetFormat::EmbeddingTriplets, "embedding_triplets"),
            (BrainDatasetFormat::RagDpo, "rag_dpo"),
            (BrainDatasetFormat::MemorySft, "memory_sft"),
        ];

        for (fmt, expected) in variants {
            assert_eq!(fmt.as_str(), expected);
            let json = serde_json::to_string(&fmt).unwrap();
            assert_eq!(json, format!("\"{expected}\""));
            let parsed: BrainDatasetFormat = serde_json::from_str(&json).unwrap();
            assert_eq!(parsed, fmt);
            assert_eq!(BrainDatasetFormat::parse_loose(expected), fmt);
        }

        let aliases = [
            ("graph", BrainDatasetFormat::GraphSft),
            ("graphrag", BrainDatasetFormat::GraphSft),
            ("  Graph-SFT  ", BrainDatasetFormat::GraphSft),
            ("GraphRAG", BrainDatasetFormat::GraphSft),
            ("embedding", BrainDatasetFormat::EmbeddingTriplets),
            ("triplets", BrainDatasetFormat::EmbeddingTriplets),
            (
                "EMBEDDING-TRIPLETS",
                BrainDatasetFormat::EmbeddingTriplets,
            ),
            ("dpo", BrainDatasetFormat::RagDpo),
            ("preference", BrainDatasetFormat::RagDpo),
            ("Rag-Dpo", BrainDatasetFormat::RagDpo),
            ("memory", BrainDatasetFormat::MemorySft),
            ("MEMORY-SFT", BrainDatasetFormat::MemorySft),
            ("Rag-Sft", BrainDatasetFormat::RagSft),
            ("", BrainDatasetFormat::RagSft),
            ("   ", BrainDatasetFormat::RagSft),
            ("unknown-format", BrainDatasetFormat::RagSft),
        ];

        for (input, expected) in aliases {
            assert_eq!(
                BrainDatasetFormat::parse_loose(input),
                expected,
                "failed for alias input {input:?}"
            );
        }

        assert!(serde_json::from_str::<BrainDatasetFormat>(r#""invalid_fmt""#).is_err());
    }

    #[test]
    fn brain_ingest_config_default_and_empty_json() {
        let def = BrainIngestConfig::default();
        let from_empty: BrainIngestConfig = serde_json::from_str("{}").unwrap();
        let serialized = serde_json::to_string(&def).unwrap();
        let roundtrip: BrainIngestConfig = serde_json::from_str(&serialized).unwrap();

        for cfg in [&def, &from_empty, &roundtrip] {
            assert_eq!(cfg.namespace, "default");
            assert!(cfg.include_sessions);
            assert!(cfg.include_memories);
            assert!(cfg.include_ocr_asr);
            assert!(cfg.paths.is_empty());
            assert_eq!(cfg.max_files, 2_000);
            assert_eq!(cfg.max_file_bytes, 2 * 1024 * 1024);
            assert!(cfg.redact_pii);
            assert!(!cfg.force_reindex);
        }
    }

    #[test]
    fn embedding_config_default_and_empty_json() {
        let def = EmbeddingConfig::default();
        let from_empty: EmbeddingConfig = serde_json::from_str("{}").unwrap();
        let serialized = serde_json::to_string(&def).unwrap();
        let roundtrip: EmbeddingConfig = serde_json::from_str(&serialized).unwrap();

        for cfg in [&def, &from_empty, &roundtrip] {
            assert_eq!(cfg.provider, "local_hash");
            assert_eq!(cfg.dim, 256);
            assert!(cfg.endpoint_url.is_none());
            assert!(cfg.model.is_none());
            assert!(cfg.api_key_env.is_none());
        }
    }

    #[test]
    fn rag_query_request_default_and_minimal_json() {
        // `query` is required when deserializing from JSON.
        assert!(serde_json::from_str::<RagQueryRequest>("{}").is_err());

        let def = RagQueryRequest::default();
        let from_minimal: RagQueryRequest = serde_json::from_str(r#"{"query":""}"#).unwrap();
        let serialized = serde_json::to_string(&def).unwrap();
        let roundtrip: RagQueryRequest = serde_json::from_str(&serialized).unwrap();

        for req in [&def, &from_minimal, &roundtrip] {
            assert!(req.query.is_empty());
            assert_eq!(req.mode, RetrievalMode::Hybrid);
            assert_eq!(req.top_k, 10);
            assert!(req.namespace.is_none());
            assert!(req.source.is_none());
            assert!(req.kind.is_none());
            assert!(req.tags.is_empty());
            assert!(req.after.is_none());
            assert!(req.before.is_none());
            assert!((req.alpha - 0.5).abs() < f64::EPSILON);
            assert!((req.mmr_lambda - 0.75).abs() < f64::EPSILON);
            assert!(req.recency_boost);
            assert_eq!(req.max_context_tokens, 2_048);
        }
    }

    #[test]
    fn graph_query_request_default_and_minimal_json() {
        // `query` is required when deserializing from JSON.
        assert!(serde_json::from_str::<GraphQueryRequest>("{}").is_err());

        let def = GraphQueryRequest::default();
        let from_minimal: GraphQueryRequest = serde_json::from_str(r#"{"query":""}"#).unwrap();
        let serialized = serde_json::to_string(&def).unwrap();
        let roundtrip: GraphQueryRequest = serde_json::from_str(&serialized).unwrap();

        for req in [&def, &from_minimal, &roundtrip] {
            assert!(req.query.is_empty());
            assert_eq!(req.mode, "hybrid");
            assert_eq!(req.top_k, 10);
            assert_eq!(req.max_hops, 2);
            assert!(req.namespace.is_none());
            assert_eq!(req.max_context_tokens, 2_048);
        }
    }

    #[test]
    fn brain_dataset_export_config_default_and_empty_json() {
        let def = BrainDatasetExportConfig::default();
        let from_empty: BrainDatasetExportConfig = serde_json::from_str("{}").unwrap();
        let serialized = serde_json::to_string(&def).unwrap();
        let roundtrip: BrainDatasetExportConfig = serde_json::from_str(&serialized).unwrap();

        for cfg in [&def, &from_empty, &roundtrip] {
            assert_eq!(cfg.format, BrainDatasetFormat::RagSft);
            assert!(cfg.namespace.is_none());
            assert_eq!(cfg.max_examples, 500);
            assert!((cfg.val_ratio - 0.1).abs() < f64::EPSILON);
            assert!(cfg.include_abstention_negatives);
            assert!(cfg.output_dir.is_none());
        }
    }

    #[test]
    fn brain_proxy_chat_request_minimal_json_defaults_and_roundtrip() {
        // `messages` is required on OpenAI-compatible chat completion requests.
        assert!(serde_json::from_str::<BrainProxyChatRequest>("{}").is_err());

        let from_minimal: BrainProxyChatRequest =
            serde_json::from_str(r#"{"messages":[]}"#).unwrap();
        assert_eq!(from_minimal.model, "panyaforge-brain");
        assert!(from_minimal.messages.is_empty());
        assert!(from_minimal.temperature.is_none());
        assert!(from_minimal.max_tokens.is_none());
        assert!(from_minimal.upstream_base_url.is_none());
        assert_eq!(from_minimal.retrieval_mode, RetrievalMode::Hybrid);
        assert!(from_minimal.namespace.is_none());
        assert_eq!(from_minimal.top_k, 6);
        assert_eq!(from_minimal.max_context_tokens, 2_048);
        assert!(!from_minimal.dry_run);

        let serialized = serde_json::to_string(&from_minimal).unwrap();
        let roundtrip: BrainProxyChatRequest = serde_json::from_str(&serialized).unwrap();
        assert_eq!(roundtrip.model, "panyaforge-brain");
        assert!(roundtrip.messages.is_empty());
        assert_eq!(roundtrip.retrieval_mode, RetrievalMode::Hybrid);
        assert_eq!(roundtrip.top_k, 6);
        assert_eq!(roundtrip.max_context_tokens, 2_048);
        assert!(!roundtrip.dry_run);

        let populated: BrainProxyChatRequest = serde_json::from_str(
            r#"{"messages":[{"role":"user","content":"hello"}],"dry_run":true,"retrieval_mode":"graph_local"}"#,
        )
        .unwrap();
        assert_eq!(populated.model, "panyaforge-brain");
        assert_eq!(populated.messages.len(), 1);
        assert_eq!(populated.messages[0].role, "user");
        assert_eq!(populated.messages[0].content, "hello");
        assert_eq!(populated.retrieval_mode, RetrievalMode::GraphLocal);
        assert!(populated.dry_run);
    }

    #[test]
    fn supporting_types_serde_defaults() {
        let item: MemoryItem =
            serde_json::from_str(r#"{"id":"mem-1","content":"remember this"}"#).unwrap();
        assert_eq!(item.id, "mem-1");
        assert_eq!(item.content, "remember this");
        assert_eq!(item.kind, MemoryKind::Semantic);
        assert_eq!(item.namespace, "default");
        assert!((item.importance - 0.7).abs() < f32::EPSILON);
        assert!(!item.pinned);
        assert!(item.tags.is_empty());
        assert!(item.metadata.is_empty());

        let recall: RecallQuery = serde_json::from_str(r#"{"query":"rust"}"#).unwrap();
        assert_eq!(recall.query, "rust");
        assert_eq!(recall.top_k, 10);
        assert!(!recall.pinned_only);
        assert!(!recall.include_expired);

        let edge: GraphEdge = serde_json::from_str(
            r#"{"id":"e1","source_id":"a","target_id":"b","relation":"uses"}"#,
        )
        .unwrap();
        assert!((edge.weight - 1.0).abs() < f64::EPSILON);
        assert!(edge.evidence.is_empty());
    }
}
