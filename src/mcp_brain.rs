//! MCP Tool Definitions & Handlers for PanyaForge Universal Second Brain,
//! Hybrid RAG, Knowledge Graph / GraphRAG, and Brain-to-Factory Bridge.
//!
//! Designed to plug directly into `crate::mcp` (stdio and Streamable HTTP `/mcp`)
//! so any MCP-capable AI client (Claude Code, Codex, Cursor, Antigravity,
//! Gemini CLI, Windsurf, etc.) can read/write cross-AI memory, retrieve cited
//! token-budgeted context, traverse knowledge graphs, synthesize fine-tuning
//! datasets, and run RAG/GraphRAG evaluations.

use crate::brain::blackboard::{
    BlackboardKind, BlackboardPostRequest, DEFAULT_TTL_MINUTES, MAX_TTL_MINUTES, MIN_TTL_MINUTES,
};
use crate::brain::workspace::{
    AgentCompleteRequest, AgentRegisterRequest, AgentStatus, TaskCheckpointRequest,
    TaskCompleteRequest, TaskInterruptRequest, TaskPriority, TaskResumeRequest, TaskStartRequest,
    TaskStep, TaskStepStatus, TempMemoryClearRequest, TempMemoryKind, TempMemoryPromoteRequest,
    TempMemoryReadQuery, TempMemoryVisibility, TempMemoryWriteRequest, TopicDriftRequest,
};
use crate::brain::heal::{run_brain_heal_scoped, BrainHealConfig};
use crate::brain::start::BrainStartRequest;
use crate::brain::sync_bundle::{
    export_sync_bundle, export_sync_delta_scoped, import_sync_bundle, import_sync_delta_scoped,
    verify_sync_bundle_integrity, verify_sync_delta_integrity, PortableSyncBundle,
    SyncBundleOptions, SyncDeltaBundle, SyncDeltaRequest,
};
use crate::brain::tokens::{AuthContext, TokenPermission};
use crate::brain::types::{
    BrainChunk, BrainDatasetExportConfig, BrainDatasetFormat, BrainDocKind, BrainIngestConfig,
    ConceptEdge, ConceptEdgeKind, GraphQueryRequest, GraphQueryResponse, IdeaStatus,
    KnowledgeGraphSnapshot, MemoryKind, RagEvalCase, RagEvalReport, RagHit, RagQueryRequest,
    RagQueryResponse, RecallQuery, RememberRequest, RetrievalMode,
};
use crate::bridge::benchmark::{BenchmarkConfig, BeyondPaperBenchmarkReport};
use crate::bridge::flywheel::{FeedbackKind, FlywheelRunConfig, LogFeedbackRequest};
use crate::config::StorePaths;
use crate::corpus::catalog::CatalogSearchFilter;
use crate::corpus::license_gate::{LicenseCheckRequest, LicenseTier};
use crate::rag::budget::{
    pack_adaptive_budget_scoped, pack_stratified_budget_scoped, BudgetPackRequest,
    StratifiedBudgetRequest,
};
use crate::rag::verifier::{verify_answer_scoped, EvidencePassage, VerifyAnswerRequest};
use serde_json::{json, Map, Value};
use std::borrow::Cow;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::path::{Component, Path};

const READ_ONLY_LOCAL_EMBEDDING_DIM: usize = 256;
const READ_ONLY_COMMUNITY_ITERATIONS: usize = 20;

const MIN_TOP_K: usize = 1;
const MAX_TOP_K: usize = 50;
const DEFAULT_TOP_K: usize = 10;
const DEFAULT_EVAL_TOP_K: usize = 5;

const MAX_REMEMBER_BATCH_ITEMS: usize = 100;
const MAX_INGEST_PATHS: usize = 32;
const MAX_TAGS: usize = 64;
const MAX_METADATA_ENTRIES: usize = 64;
const MAX_TTL_DAYS: u32 = 3_650;
const DEFAULT_SIMILAR_TOP_K: usize = 5;
const DEFAULT_MIN_SIMILARITY: f64 = 0.1;

const MIN_MAX_HOPS: usize = 1;
const MAX_MAX_HOPS: usize = 4;
const DEFAULT_MAX_HOPS: usize = 2;

const MIN_CONTEXT_TOKENS: usize = 128;
const MAX_CONTEXT_TOKENS: usize = 32_000;
const DEFAULT_CONTEXT_TOKENS: usize = 2_048;

const DEFAULT_TIMELINE_LIMIT: usize = 30;
const MAX_TIMELINE_LIMIT: usize = 200;

const DEFAULT_NEIGHBOR_MAX_NODES: usize = 30;
const MAX_NEIGHBOR_MAX_NODES: usize = 200;

const DEFAULT_COMMUNITIES_LIMIT: usize = 20;
const MAX_COMMUNITIES_LIMIT: usize = 100;

const DEFAULT_INGEST_MAX_FILES: usize = 2_000;
const MAX_INGEST_MAX_FILES: usize = 50_000;
const MIN_INGEST_FILE_BYTES: u64 = 1_024;
const DEFAULT_INGEST_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_INGEST_FILE_BYTES: u64 = 50 * 1024 * 1024;

const DEFAULT_EXPORT_MAX_EXAMPLES: usize = 500;
const MAX_EXPORT_MAX_EXAMPLES: usize = 10_000;
const DEFAULT_VAL_RATIO: f64 = 0.1;
const MAX_VAL_RATIO: f64 = 0.5;

const DEFAULT_EVAL_MAX_CASES: usize = 15;
const MAX_EVAL_MAX_CASES: usize = 100;

const MIN_CONFLICT_THRESHOLD: f64 = 0.25;
const MAX_CONFLICT_THRESHOLD: f64 = 0.99;
const DEFAULT_CONFLICT_THRESHOLD: f64 = 0.55;

const DEFAULT_BRIDGES_LIMIT: usize = 10;
const MAX_BRIDGES_LIMIT: usize = 50;
const DEFAULT_REASONING_SEED_LIMIT: usize = 6;

const DEFAULT_COMPARE_MAX_CASES: usize = 12;
const MAX_COMPARE_MAX_CASES: usize = 30;

const DEFAULT_MCP_SFT_MAX_EXAMPLES: usize = 300;
const MAX_MCP_SFT_MAX_EXAMPLES: usize = 2_000;

const DEFAULT_ALPHA: f64 = 0.5;
const DEFAULT_MMR_LAMBDA: f64 = 0.75;

const MIN_START_MAX_RULES: usize = 1;
const MAX_START_MAX_RULES: usize = 30;
const DEFAULT_START_MAX_RULES: usize = 12;
const MIN_COMPACT_PROMPT_TOKENS: usize = 128;
const MAX_COMPACT_PROMPT_TOKENS: usize = 2_000;

const DEFAULT_LEARN_LIMIT: usize = 50;
const MAX_LEARN_LIMIT: usize = 200;

const MAX_TOKEN_SCOPES: usize = 32;

const DEFAULT_CATALOG_LIMIT: usize = 50;
const MAX_CATALOG_LIMIT: usize = 200;
const MAX_CATALOG_QUALITY: f64 = 100.0;

const DEFAULT_BLACKBOARD_LIMIT: usize = 50;
const MAX_BLACKBOARD_LIMIT: usize = 200;
const MAX_BLACKBOARD_TAGS: usize = 32;
const MAX_BLACKBOARD_TITLE_CHARS: usize = 240;
const MAX_BLACKBOARD_CONTENT_BYTES: usize = 16 * 1024;
const MAX_BLACKBOARD_SCOPE_CHARS: usize = 128;
const MAX_BLACKBOARD_AGENT_CHARS: usize = 128;

const MAX_WATCH_PATHS: usize = 64;
const MAX_WATCH_PATH_BYTES: usize = 4_096;
const MAX_WATCH_NAMESPACE_CHARS: usize = 128;

const MAX_TIME_TRAVEL_QUERY_CHARS: usize = 4_096;
const MAX_TIME_TRAVEL_TIMESTAMP_CHARS: usize = 64;
const MAX_PHASE26_SCOPE_CHARS: usize = 128;

const MIN_CONSOLIDATION_CLUSTER_SIZE: usize = 2;
const MAX_CONSOLIDATION_CLUSTER_SIZE: usize = 20;
const DEFAULT_CONSOLIDATION_CLUSTER_SIZE: usize = 2;
const MIN_CONSOLIDATION_SIMILARITY: f64 = 0.15;
const MAX_CONSOLIDATION_SIMILARITY: f64 = 0.95;
const DEFAULT_CONSOLIDATION_SIMILARITY: f64 = 0.35;
const MIN_WORKFLOW_MIN_OCCURRENCES: usize = 1;
const MAX_WORKFLOW_MIN_OCCURRENCES: usize = 50;
const DEFAULT_WORKFLOW_MIN_OCCURRENCES: usize = 2;
const MIN_WORKFLOW_LIMIT: usize = 1;
const MAX_WORKFLOW_LIMIT: usize = 100;
const DEFAULT_WORKFLOW_LIMIT: usize = 20;

const DEFAULT_AGENTIC_TOP_K: usize = 6;
const MIN_AGENTIC_MAX_HOPS: usize = 1;
const MAX_AGENTIC_MAX_HOPS: usize = 3;
const DEFAULT_AGENTIC_MAX_HOPS: usize = 2;
const MIN_AGENTIC_CONTEXT_TOKENS: usize = 256;
const MAX_AGENTIC_CONTEXT_TOKENS: usize = 16_000;
const DEFAULT_AGENTIC_CONTEXT_TOKENS: usize = 2_048;
const DEFAULT_RAPTOR_TOP_K: usize = 6;
const MAX_PHASE27_QUERY_CHARS: usize = 4_096;
const MAX_PHASE27_NAMESPACE_CHARS: usize = 128;

const MIN_CODE_IMPACT_MAX_HOPS: usize = 1;
const MAX_CODE_IMPACT_MAX_HOPS: usize = 6;
const DEFAULT_CODE_IMPACT_MAX_HOPS: usize = 3;
const MIN_CODE_IMPACT_LIMIT: usize = 1;
const MAX_CODE_IMPACT_LIMIT: usize = 200;
const DEFAULT_CODE_IMPACT_LIMIT: usize = 50;
const MIN_CODE_IMPACT_TOP_K: usize = 1;
const MAX_CODE_IMPACT_TOP_K: usize = 100;
const DEFAULT_CODE_IMPACT_TOP_K: usize = 10;
const MAX_CODE_IMPACT_CHANGED_FILES: usize = 128;
const MAX_PHASE28_TARGET_CHARS: usize = 1_024;
const MAX_PHASE28_REPO_DIR_BYTES: usize = 4_096;
const MAX_PHASE28_TOPIC_CHARS: usize = 4_096;
const MAX_PHASE28_SCOPE_CHARS: usize = 128;

const DEFAULT_FEEDBACK_LIST_LIMIT: usize = 50;
const MIN_FEEDBACK_LIST_LIMIT: usize = 1;
const MAX_FEEDBACK_LIST_LIMIT: usize = 200;
const DEFAULT_FLYWHEEL_EVAL_CASES: usize = 16;
const MIN_FLYWHEEL_EVAL_CASES: usize = 1;
const MAX_FLYWHEEL_EVAL_CASES: usize = 100;
const DEFAULT_FLYWHEEL_MIN_GAIN: f64 = -0.02;
const MIN_FLYWHEEL_MIN_GAIN: f64 = -1.0;
const MAX_FLYWHEEL_MIN_GAIN: f64 = 1.0;
const DEFAULT_FLYWHEEL_LEDGER_LIMIT: usize = 50;
const MIN_FLYWHEEL_LEDGER_LIMIT: usize = 1;
const MAX_FLYWHEEL_LEDGER_LIMIT: usize = 200;
const MAX_PHASE29_QUERY_CHARS: usize = 4_096;
const MAX_PHASE29_ANSWER_CHARS: usize = 16_384;
const MAX_PHASE29_NOTE_CHARS: usize = 4_096;
const MAX_PHASE29_NAMESPACE_CHARS: usize = 128;
const MAX_PHASE29_AGENT_CHARS: usize = 128;
const MAX_PHASE29_CHUNK_IDS: usize = 64;
const MAX_PHASE29_CHUNK_ID_CHARS: usize = 256;

const DEFAULT_BENCHMARK_TOP_K: usize = 5;
const MIN_BENCHMARK_TOP_K: usize = 1;
const MAX_BENCHMARK_TOP_K: usize = 20;

const DEFAULT_BUDGET_PACK_TOKENS: usize = 8_192;
const MIN_BUDGET_PACK_TOKENS: usize = 256;
const MAX_BUDGET_PACK_TOKENS: usize = 262_144;
const MAX_PHASE32_QUERY_CHARS: usize = 4_096;
const MAX_PHASE32_NAMESPACE_CHARS: usize = 128;
const MAX_PHASE32_SINCE_CHARS: usize = 64;
const MAX_PHASE32_CODE_TARGET_CHARS: usize = 1_024;

const DEFAULT_VERIFY_TOP_K: usize = 6;
const MIN_VERIFY_TOP_K: usize = 1;
const MAX_VERIFY_TOP_K: usize = 20;
const MAX_VERIFY_ANSWER_CHARS: usize = 32_768;
const MAX_VERIFY_QUERY_CHARS: usize = 4_096;
const MAX_VERIFY_NAMESPACE_CHARS: usize = 128;
const MAX_VERIFY_PASSAGES: usize = 64;
const MAX_VERIFY_PASSAGE_TEXT_CHARS: usize = 16_384;
const MAX_VERIFY_PASSAGE_META_CHARS: usize = 512;

const BUDGET_PROFILE_ENUM: &[&str] = &["balanced", "coding", "research", "compact"];

const FEEDBACK_KIND_ENUM: &[&str] = &[
    "low_confidence_miss",
    "user_correction",
    "wrong_citation",
    "positive_signal",
];

const BLACKBOARD_POST_ACTION_ENUM: &[&str] = &[
    "post",
    "register_agent",
    "complete_agent",
    "temp_write",
    "temp_promote",
    "temp_clear",
    "task_start",
    "task_checkpoint",
    "task_interrupt",
    "task_resume",
    "task_complete",
];
const BLACKBOARD_READ_ACTION_ENUM: &[&str] = &[
    "read",
    "workspace_status",
    "agent_tree",
    "temp_read",
    "task_status",
    "check_drift",
];
const BLACKBOARD_POST_KIND_ENUM: &[&str] = &[
    "finding",
    "task_claim",
    "warning",
    "artifact",
    "question",
    "scratch",
    "hypothesis",
    "observation",
    "constraint",
    "checkpoint_note",
    "partial_result",
];
const TEMP_MEMORY_KIND_ENUM: &[&str] = &[
    "scratch",
    "hypothesis",
    "observation",
    "constraint",
    "checkpoint_note",
    "partial_result",
];
const TEMP_MEMORY_VISIBILITY_ENUM: &[&str] = &["private", "subtree", "shared"];
const AGENT_STATUS_ENUM: &[&str] = &["active", "paused", "completed", "cancelled"];
const TASK_PRIORITY_ENUM: &[&str] = &["normal", "high", "urgent"];
const MAX_WORKSPACE_STEPS: usize = 64;
const MAX_WORKSPACE_OWNED_PATHS: usize = 128;
const MAX_WORKSPACE_PINNED_IDS: usize = 64;

const MEMORY_KIND_ENUM: &[&str] = &[
    "semantic",
    "episodic",
    "procedural",
    "decision",
    "preference",
    "project_fact",
    "bug_fix",
    "bookmark",
];

const DOC_KIND_ENUM: &[&str] = &[
    "memory",
    "session",
    "markdown",
    "obsidian_note",
    "code_file",
    "ocr_note",
    "asr_transcript",
    "plain_text",
    "json_data",
    "html_page",
];

/// Returns JSON-Schema MCP tool definitions for all 50 Universal Second Brain,
/// Hybrid RAG, Agentic RAG, Deterministic Answer Verification, Adaptive
/// Context-Budget Packing, Hierarchical RAPTOR, GraphRAG, HippoRAG Dual-Graph,
/// Evidence-Sufficiency Wave-2 Inhibitory PPR & Prospective Prefetch,
/// Code Impact, Decision Lineage (Explain-Why), Closed-Loop Retrieval Feedback
/// & Self-Improving Flywheel, Beyond-Paper Benchmark, Signed Portable Sync
/// Bundles, Bi-Temporal Time-Travel, Sleep Consolidation, Procedural Skill
/// Mining, Unified Search, Governance, Multi-Agent Blackboard, Live Vault
/// Watcher, Corpus Factory, and Brain-to-Factory Bridge tools.
pub fn brain_tool_definitions() -> Vec<Value> {
    vec![
        json!({
            "name": "panyaforge_brain_remember",
            "description": "Write an explicit memory (fact, architectural decision, user preference, workflow, project fact, bug fix, or bookmark) into PanyaForge's Universal Second Brain with automatic secret redaction and SHA-256 deduplication.",
            "inputSchema": {
                "type": "object",
                "required": ["content"],
                "properties": {
                    "content": {
                        "type": "string",
                        "description": "Memory text to remember (supports Thai, English, and code). Secrets are redacted automatically."
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional short title summarizing this memory"
                    },
                    "kind": {
                        "type": "string",
                        "enum": MEMORY_KIND_ENUM,
                        "default": "semantic",
                        "description": "Memory category: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, or bookmark"
                    },
                    "namespace": {
                        "type": "string",
                        "default": "default",
                        "description": "Logical namespace / project scope (e.g. default, panyaforge, work, personal)"
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional list of tags for filtering and organization"
                    },
                    "source_agent": {
                        "type": "string",
                        "description": "Originating AI agent or user (e.g. claude-code, codex, cursor, antigravity, gemini-cli, user)"
                    },
                    "source_ref": {
                        "type": "string",
                        "description": "Optional provenance reference (session ID, file path, commit SHA, or URL)"
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.7,
                        "description": "Importance weight in [0.0, 1.0]"
                    },
                    "pinned": {
                        "type": "boolean",
                        "default": false,
                        "description": "Pin this memory so it receives a recall boost and never decays over time"
                    },
                    "ttl_days": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TTL_DAYS,
                        "description": "Optional time-to-live in days before automatic expiration (clamped to 1..=3650)"
                    },
                    "supersedes": {
                        "type": "string",
                        "description": "Optional ID of an older memory superseded by this entry"
                    },
                    "metadata": {
                        "type": "object",
                        "additionalProperties": { "type": "string" },
                        "description": "Optional string key-value metadata attached to this memory"
                    },
                    "idea_status": {
                        "type": "string",
                        "enum": ["hypothesis", "exploring", "benchmarked", "proven", "falsified", "evolved"],
                        "description": "Optional concept/idea/algorithm lifecycle status"
                    },
                    "derived_from": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional ancestor memory/concept IDs from which this idea evolved"
                    },
                    "falsified_reason": {
                        "type": "string",
                        "description": "Optional exact reason why this idea/algorithm was falsified (powers Dead-End Prevention Guard)"
                    },
                    "benchmark_delta": {
                        "type": "string",
                        "description": "Optional measured benchmark delta (e.g. '+18% recall@5, -40% p95 latency')"
                    },
                    "concept_edges": {
                        "type": "array",
                        "description": "Optional typed concept lineage edges (refines, falsifies, analogous_to, benchmarked_against)",
                        "items": {
                            "type": "object",
                            "required": ["target_id", "kind"],
                            "properties": {
                                "target_id": { "type": "string" },
                                "kind": { "type": "string", "enum": ["refines", "falsifies", "analogous_to", "benchmarked_against"] },
                                "note": { "type": "string" }
                            }
                        }
                    },
                    "surprise_gate": {
                        "type": "boolean",
                        "default": false,
                        "description": "Enable deterministic Pure-Rust Surprise-Gated memory write (reinforces near-duplicates instead of bloating context; elevates salience for breakthroughs/contradictions/postmortems)"
                    },
                    "valid_from": {
                        "type": "string",
                        "description": "Optional ISO-8601/RFC-3339 or YYYY-MM-DD timestamp when this fact becomes valid (defaults to created_at)"
                    },
                    "valid_until": {
                        "type": "string",
                        "description": "Optional ISO-8601/RFC-3339 or YYYY-MM-DD timestamp when this fact ceases to be valid (enables point-in-time as_of time-travel)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_remember_batch",
            "description": "Atomically write a batch of up to 100 explicit memories into PanyaForge's Universal Second Brain in a single disk write with automatic secret redaction and SHA-256 deduplication.",
            "inputSchema": {
                "type": "object",
                "required": ["items"],
                "properties": {
                    "items": {
                        "type": "array",
                        "minItems": 1,
                        "maxItems": 100,
                        "description": "List of explicit memory items to store atomically (1..=100 items per call)",
                        "items": {
                            "type": "object",
                            "required": ["content"],
                            "properties": {
                                "content": {
                                    "type": "string",
                                    "description": "Memory text to remember (supports Thai, English, and code). Secrets are redacted automatically."
                                },
                                "title": {
                                    "type": "string",
                                    "description": "Optional short title summarizing this memory"
                                },
                                "kind": {
                                    "type": "string",
                                    "enum": MEMORY_KIND_ENUM,
                                    "default": "semantic",
                                    "description": "Memory category: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, or bookmark"
                                },
                                "namespace": {
                                    "type": "string",
                                    "default": "default",
                                    "description": "Logical namespace / project scope (e.g. default, panyaforge, work, personal)"
                                },
                                "tags": {
                                    "type": "array",
                                    "items": { "type": "string" },
                                    "description": "Optional list of tags for filtering and organization"
                                },
                                "source_agent": {
                                    "type": "string",
                                    "description": "Originating AI agent or user (e.g. claude-code, codex, cursor, antigravity, gemini-cli, user)"
                                },
                                "source_ref": {
                                    "type": "string",
                                    "description": "Optional provenance reference (session ID, file path, commit SHA, or URL)"
                                },
                                "importance": {
                                    "type": "number",
                                    "minimum": 0.0,
                                    "maximum": 1.0,
                                    "default": 0.7,
                                    "description": "Importance weight in [0.0, 1.0]"
                                },
                                "pinned": {
                                    "type": "boolean",
                                    "default": false,
                                    "description": "Pin this memory so it receives a recall boost and never decays over time"
                                },
                                "ttl_days": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "maximum": MAX_TTL_DAYS,
                                    "description": "Optional time-to-live in days before automatic expiration (clamped to 1..=3650)"
                                },
                                "supersedes": {
                                    "type": "string",
                                    "description": "Optional ID of an older memory superseded by this entry"
                                },
                                "metadata": {
                                    "type": "object",
                                    "additionalProperties": { "type": "string" },
                                    "description": "Optional string key-value metadata attached to this memory"
                                }
                            }
                        }
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_recall",
            "description": "Recall explicit memories from PanyaForge's Universal Second Brain using Thai+English lexical matching, importance weighting, pinned boost, and recency decay.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query (Thai, English, or code terms). Omit or leave empty to list top memories by importance, pinned state, and recency."
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "kind": {
                        "type": "string",
                        "enum": MEMORY_KIND_ENUM,
                        "description": "Optional memory kind filter"
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional tags filter (memory must include all specified tags)"
                    },
                    "source_agent": {
                        "type": "string",
                        "description": "Optional originating agent filter"
                    },
                    "pinned_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, return only pinned memories"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum number of memories to return (clamped to 1..=50)"
                    },
                    "include_expired": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, include expired TTL memories"
                    },
                    "as_of": {
                        "type": "string",
                        "description": "Optional ISO-8601/RFC-3339 or YYYY-MM-DD point-in-time timestamp for temporal time-travel recall (returns memories valid at as_of, including superseded historical facts)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_forget",
            "description": "Delete an explicit memory from PanyaForge's Universal Second Brain by its ID, with MemLeak-style correlated leak auditing and optional cascade quarantine.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Exact ID of the memory item to delete"
                    },
                    "cascade_quarantine": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, also remove correlated derived memories and sleep summaries in the same scope that indirectly leak the forgotten fact"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_update",
            "description": "Update an existing explicit memory in PanyaForge's Universal Second Brain by ID (partial patch of content, title, kind, namespace, tags, importance, pinned state, or explicit MemShift derived-memory repair) with automatic secret redaction and real-time corpus/RAG synchronization.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Exact ID of the memory item to update"
                    },
                    "content": {
                        "type": "string",
                        "description": "Optional replacement memory text (must be non-empty when provided; secrets are redacted automatically)"
                    },
                    "title": {
                        "type": "string",
                        "description": "Optional replacement short title (pass empty string to re-derive from content)"
                    },
                    "kind": {
                        "type": "string",
                        "enum": MEMORY_KIND_ENUM,
                        "description": "Optional replacement memory category: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, or bookmark"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional replacement logical namespace / project scope"
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional replacement list of tags (pass empty array to clear tags)"
                    },
                    "importance": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Optional replacement importance weight in [0.0, 1.0]"
                    },
                    "pinned": {
                        "type": "boolean",
                        "description": "Optional replacement pinned state"
                    },
                    "idea_status": {
                        "type": "string",
                        "enum": ["hypothesis", "exploring", "benchmarked", "proven", "falsified", "evolved"],
                        "description": "Optional concept/idea lifecycle status"
                    },
                    "derived_from": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional replacement ancestor memory/concept IDs"
                    },
                    "falsified_reason": {
                        "type": "string",
                        "description": "Optional falsification reason (empty string clears it)"
                    },
                    "benchmark_delta": {
                        "type": "string",
                        "description": "Optional benchmark delta summary (empty string clears it)"
                    },
                    "concept_edges": {
                        "type": "array",
                        "description": "Optional replacement typed concept lineage edges",
                        "items": {
                            "type": "object",
                            "required": ["target_id", "kind"],
                            "properties": {
                                "target_id": { "type": "string" },
                                "kind": { "type": "string", "enum": ["refines", "falsifies", "analogous_to", "benchmarked_against"] },
                                "note": { "type": "string" }
                            }
                        }
                    },
                    "repair": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, perform an explicit MemShift repair pass: recompute dependency_key, reset repair_state to fresh, clear stale_reasons, and record repair audit metadata"
                    },
                    "source_agent": {
                        "type": "string",
                        "description": "Optional writer agent name when repairing or attributing ownership of a derived memory"
                    },
                    "valid_from": {
                        "type": "string",
                        "description": "Optional ISO-8601/RFC-3339 or YYYY-MM-DD validity start timestamp"
                    },
                    "valid_until": {
                        "type": "string",
                        "description": "Optional ISO-8601/RFC-3339 or YYYY-MM-DD validity end timestamp"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_ingest",
            "description": "Ingest AI sessions, explicit memories, OCR/ASR records, and/or local folders, Obsidian vaults, Markdown notes, or codebases into the Universal Second Brain, with optional automatic Hybrid RAG indexing and Knowledge Graph construction (both enabled by default).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "default": "default",
                        "description": "Target namespace for newly ingested documents"
                    },
                    "include_sessions": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include collected cross-AI chat sessions"
                    },
                    "include_memories": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include explicit Second Brain memories"
                    },
                    "include_ocr_asr": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include OCR notes and ASR transcripts from the store"
                    },
                    "paths": {
                        "type": "array",
                        "maxItems": MAX_INGEST_PATHS,
                        "items": { "type": "string" },
                        "description": "Optional list of local file or directory paths (Obsidian vaults, docs, codebases) to ingest (max 32 paths)"
                    },
                    "max_files": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50000,
                        "default": 2000,
                        "description": "Maximum number of local files to scan"
                    },
                    "max_file_bytes": {
                        "type": "integer",
                        "minimum": 1024,
                        "maximum": 52428800,
                        "default": 2097152,
                        "description": "Maximum single file size in bytes"
                    },
                    "redact_pii": {
                        "type": "boolean",
                        "default": true,
                        "description": "Redact secrets and scrub common PII during ingestion"
                    },
                    "force_reindex": {
                        "type": "boolean",
                        "default": false,
                        "description": "Force re-chunking of unchanged documents"
                    },
                    "auto_index_rag": {
                        "type": "boolean",
                        "default": true,
                        "description": "Automatically rebuild the Hybrid BM25 + Vector RAG index after ingestion"
                    },
                    "auto_build_graph": {
                        "type": "boolean",
                        "default": true,
                        "description": "Automatically rebuild the Knowledge Graph and communities after ingestion"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_timeline",
            "description": "Return a newest-first chronological timeline of recent cross-AI memories and ingested documents in the Second Brain.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 30,
                        "description": "Maximum number of timeline entries to return"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_overview",
            "description": "Return complete Universal Second Brain, Hybrid RAG, and Knowledge Graph statistics, namespaces, connected AI sources, and last build timestamps.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "panyaforge_brain_conflicts",
            "description": "Detect near-duplicate and potentially contradictory active memories within the same namespace in PanyaForge's Universal Second Brain.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter (omit to scan all namespaces independently)"
                    },
                    "threshold": {
                        "type": "number",
                        "minimum": 0.25,
                        "maximum": 0.99,
                        "default": 0.55,
                        "description": "Minimum Thai+English token Jaccard similarity threshold in [0.25, 0.99] (default 0.55)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_rag_index",
            "description": "Build or rebuild the Hybrid BM25F + Vector RAG index from all ingested Second Brain chunks and return index statistics.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "panyaforge_rag_query",
            "description": "Query the Hybrid RAG engine supporting bm25, vector, and hybrid (RRF + MMR) retrieval with metadata filters, returning ranked hits and token-budgeted cited context.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Question or search query (supports Thai, English, and code identifiers)"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["bm25", "vector", "hybrid"],
                        "default": "hybrid",
                        "description": "Retrieval mode: bm25 (lexical), vector (semantic/hash), or hybrid (RRF fusion)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum ranked chunks to return (clamped to 1..=50)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "source": {
                        "type": "string",
                        "description": "Optional source filter (e.g. claude-code, obsidian, memory)"
                    },
                    "kind": {
                        "type": "string",
                        "enum": DOC_KIND_ENUM,
                        "description": "Optional document kind filter"
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional tags filter"
                    },
                    "after": {
                        "type": "string",
                        "description": "Optional lower bound ISO-8601 date/timestamp (e.g. 2026-01-01)"
                    },
                    "before": {
                        "type": "string",
                        "description": "Optional upper bound ISO-8601 date/timestamp (e.g. 2026-12-31)"
                    },
                    "alpha": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.5,
                        "description": "RRF weighting favoring vector over BM25 in [0.0, 1.0]"
                    },
                    "mmr_lambda": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.75,
                        "description": "MMR diversity parameter in [0.0, 1.0] (1.0 = pure relevance)"
                    },
                    "recency_boost": {
                        "type": "boolean",
                        "default": true,
                        "description": "Apply gentle temporal recency boost to newer chunks"
                    },
                    "max_context_tokens": {
                        "type": "integer",
                        "minimum": 128,
                        "maximum": 32000,
                        "default": 2048,
                        "description": "Token budget for packed cited context (clamped to 128..=32000)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_rag_pack",
            "description": "Pack optimal token-budgeted cited context combining Hybrid RAG passages and optional Knowledge Graph / GraphRAG synthesis, plus an injection-safe <panyaforge_second_brain_context> mcp_xml block ready to inject into any AI prompt.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Prompt or question to pack grounding context for"
                    },
                    "max_context_tokens": {
                        "type": "integer",
                        "minimum": 128,
                        "maximum": 32000,
                        "default": 2048,
                        "description": "Strict token budget for packed context (clamped to 128..=32000)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum candidate chunks per retriever (clamped to 1..=50)"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["bm25", "vector", "hybrid"],
                        "default": "hybrid",
                        "description": "Hybrid RAG channel mode"
                    },
                    "include_graph": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include Knowledge Graph summary preamble and GraphRAG supporting chunks when available"
                    },
                    "graph_mode": {
                        "type": "string",
                        "enum": ["local", "global", "hybrid", "drift"],
                        "default": "hybrid",
                        "description": "GraphRAG retrieval strategy when include_graph is true"
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "default": 2,
                        "description": "Maximum graph traversal hops when include_graph is true (clamped to 1..=4)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "source": {
                        "type": "string",
                        "description": "Optional source filter"
                    },
                    "kind": {
                        "type": "string",
                        "enum": DOC_KIND_ENUM,
                        "description": "Optional document kind filter"
                    },
                    "tags": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Optional tags filter"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_rag_similar",
            "description": "Find semantically similar chunks and related notes (semantic backlinks) across PanyaForge's Second Brain given an existing chunk ID.",
            "inputSchema": {
                "type": "object",
                "required": ["chunk_id"],
                "properties": {
                    "chunk_id": {
                        "type": "string",
                        "description": "ID of the reference chunk to find semantic backlinks / related notes for"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 5,
                        "description": "Maximum number of similar chunks to return (clamped to 1..=50)"
                    },
                    "min_similarity": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "default": 0.1,
                        "description": "Minimum cosine similarity threshold in [0.0, 1.0]"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_graph_build",
            "description": "Build or rebuild the Knowledge Graph (entities, directed relations, claims, PageRank, and detected communities) from the Second Brain corpus.",
            "inputSchema": {
                "type": "object",
                "properties": {}
            }
        }),
        json!({
            "name": "panyaforge_graph_query",
            "description": "Run a GraphRAG query in local, global, or hybrid/drift mode returning matched entities, subgraph edges, communities, claims, bilingual EN/TH synthesis, and packed cited context.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Entity, theme, or multi-hop reasoning question"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["local", "global", "hybrid", "drift"],
                        "default": "hybrid",
                        "description": "GraphRAG mode: local (entity neighborhood), global (community summaries), or hybrid/drift (combined)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum entities/chunks/communities to retrieve (clamped to 1..=50)"
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "default": 2,
                        "description": "Maximum graph expansion hops (clamped to 1..=4)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "max_context_tokens": {
                        "type": "integer",
                        "minimum": 128,
                        "maximum": 32000,
                        "default": 2048,
                        "description": "Token budget for packed context (clamped to 128..=32000)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_graph_neighbors",
            "description": "Inspect the k-hop Knowledge Graph neighborhood (entities and connecting edges) around a named entity, alias, or entity ID.",
            "inputSchema": {
                "type": "object",
                "required": ["entity"],
                "properties": {
                    "entity": {
                        "type": "string",
                        "description": "Entity name, alias, or entity ID to inspect"
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "default": 2,
                        "description": "Neighborhood radius in hops (clamped to 1..=4)"
                    },
                    "max_nodes": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 30,
                        "description": "Maximum number of entities to include in the subgraph"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_graph_path",
            "description": "Find and explain (in English and Thai) the shortest multi-hop Knowledge Graph path connecting entity A to entity B.",
            "inputSchema": {
                "type": "object",
                "required": ["from", "to"],
                "properties": {
                    "from": {
                        "type": "string",
                        "description": "Starting entity name, alias, or ID"
                    },
                    "to": {
                        "type": "string",
                        "description": "Destination entity name, alias, or ID"
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 4,
                        "default": 4,
                        "description": "Maximum path length in hops (clamped to 1..=4)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_graph_communities",
            "description": "List top-ranked Knowledge Graph communities with English/Thai summaries, key entities, relations, and findings.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 20,
                        "description": "Maximum number of communities to return"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_graph_bridges",
            "description": "Identify structural bridge entities connecting distinct Knowledge Graph communities and optionally extract multi-hop reasoning chains starting from a seed entity query.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum number of bridge entities (and reasoning chains when seed_query is set) to return (clamped to 1..=50)"
                    },
                    "seed_query": {
                        "type": "string",
                        "description": "Optional seed entity name, alias, or query to extract multi-hop reasoning chains from"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_bridge_export_dataset",
            "description": "Synthesize training-ready Fine-Tuning JSONL datasets (train.jsonl + val.jsonl) directly from the Second Brain in rag_sft, graph_sft, embedding_triplets, rag_dpo, or memory_sft format.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "format": {
                        "type": "string",
                        "enum": [
                            "rag_sft",
                            "graph_sft",
                            "embedding_triplets",
                            "rag_dpo",
                            "memory_sft"
                        ],
                        "default": "rag_sft",
                        "description": "Target dataset synthesis format"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "max_examples": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10000,
                        "default": 500,
                        "description": "Maximum number of synthesized examples"
                    },
                    "val_ratio": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": 0.5,
                        "default": 0.1,
                        "description": "Validation split fraction in [0.0, 0.5]"
                    },
                    "include_abstention_negatives": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include grounded abstention examples when synthesizing RAG datasets"
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Optional output directory for train.jsonl and val.jsonl (defaults to <store>/exports/brain_<format>)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_bridge_export_mcp_sft",
            "description": "Synthesize and export a validated agentic MCP tool-calling fine-tuning dataset (train.jsonl + val.jsonl) teaching local LLMs when and how to invoke PanyaForge Second Brain, RAG, and GraphRAG MCP tools.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace filter"
                    },
                    "max_examples": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 2000,
                        "default": 300,
                        "description": "Maximum number of synthesized MCP tool-calling examples (clamped to 1..=2000)"
                    },
                    "output_dir": {
                        "type": "string",
                        "description": "Optional output directory for train.jsonl and val.jsonl (defaults to <store>/exports/brain_mcp_tool_calling)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_bridge_eval",
            "description": "Evaluate Hybrid RAG or GraphRAG retrieval and grounding metrics (Recall@k, Precision@k, MRR, NDCG@k, Faithfulness, Answer Relevance, Citation Accuracy, Graph Entity Coverage) using custom evaluation cases or an automatic self-eval benchmark.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "mode": {
                        "type": "string",
                        "enum": [
                            "bm25",
                            "vector",
                            "hybrid",
                            "graph_local",
                            "graph_global",
                            "graph_hybrid"
                        ],
                        "default": "hybrid",
                        "description": "Retrieval mode to evaluate"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 5,
                        "description": "Evaluation cutoff k (clamped to 1..=50)"
                    },
                    "max_cases": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 100,
                        "default": 15,
                        "description": "Number of auto-generated self-eval cases when custom cases are not supplied"
                    },
                    "cases": {
                        "type": "array",
                        "maxItems": MAX_EVAL_MAX_CASES,
                        "description": "Optional custom evaluation cases (max 100). Omit or pass an empty array to run an automatic zero-label self-eval benchmark.",
                        "items": {
                            "type": "object",
                            "required": ["query"],
                            "properties": {
                                "query": { "type": "string" },
                                "expected_doc_ids": {
                                    "type": "array",
                                    "items": { "type": "string" }
                                },
                                "expected_keywords": {
                                    "type": "array",
                                    "items": { "type": "string" }
                                },
                                "reference_answer": { "type": "string" },
                                "candidate_answer": { "type": "string" }
                            }
                        }
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_bridge_compare_modes",
            "description": "Benchmark and compare all 6 retrieval modes (bm25, vector, hybrid, graph_local, graph_global, graph_hybrid) on the same self-eval suite, rank by composite score, and run bilingual diagnostics on the winning mode.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 5,
                        "description": "Evaluation cutoff k (clamped to 1..=50)"
                    },
                    "max_cases": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 30,
                        "default": 12,
                        "description": "Maximum number of auto-generated self-eval cases to benchmark across all modes (clamped to 1..=30)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_unified_search",
            "description": "Search classic AI conversation transcripts (sessions), Second Brain explicit memories, and Second Brain Hybrid RAG chunks in a single unified call, returning structured hits and packed context with automatic secret redaction.",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Search query across sessions, memories, and Hybrid RAG chunks (supports Thai, English, and code)"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 50,
                        "default": 10,
                        "description": "Maximum hits returned per store (sessions, memories, rag_hits; clamped to 1..=50)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_start",
            "description": "Bootstrap an AI session with a concise, injection-safe bilingual (EN/TH) Second Brain briefing: scoped standing rules, highest-value task-matched lesson, recent bug fixes, quote-verification status, pending drafts count, conflicts count, MCP guidance, and optional token-budgeted compact_system_prompt.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "task": {
                        "type": "string",
                        "description": "Optional current task or question used to rank the best matching lesson and bug fixes (and auto-detect Thai vs English when lang is omitted)"
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional namespace / project scope to prioritize (e.g. default, panyaforge, work)"
                    },
                    "lang": {
                        "type": "string",
                        "description": "Optional output language ('en' or 'th'; auto-detected from task when omitted)"
                    },
                    "max_rules": {
                        "type": "integer",
                        "minimum": MIN_START_MAX_RULES,
                        "maximum": MAX_START_MAX_RULES,
                        "default": DEFAULT_START_MAX_RULES,
                        "description": "Maximum number of standing rules to include (clamped to 1..=30)"
                    },
                    "compact_prompt_tokens": {
                        "type": "integer",
                        "minimum": MIN_COMPACT_PROMPT_TOKENS,
                        "maximum": MAX_COMPACT_PROMPT_TOKENS,
                        "description": "Optional token budget (128..=2000) to also render a tight injection-safe compact_system_prompt preamble"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_learn",
            "description": "Admin-only 100%-offline local scan of collected AI conversation sessions for user corrections, drafting candidate standing rules and procedural lessons with verbatim quotes. Runs in dry-run preview mode by default (commit=false) and never sends data externally.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_LEARN_LIMIT,
                        "default": DEFAULT_LEARN_LIMIT,
                        "description": "Maximum unseen correction candidates to scan (clamped to 1..=200)"
                    },
                    "commit": {
                        "type": "boolean",
                        "default": false,
                        "description": "When false (default), runs a read-only dry-run preview. When true, writes new pending drafts to brain/drafts.jsonl for review."
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_review",
            "description": "Admin-only manager for pending self-learning rule and lesson drafts in brain/drafts.jsonl: list pending drafts, approve a draft into the Memory Vault (optionally editing title/content), reject a draft, export an EN/TH Markdown review checklist, or clear pending drafts.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "approve", "reject", "export_markdown", "clear"],
                        "default": "list",
                        "description": "Review operation: list, approve, reject, export_markdown, or clear"
                    },
                    "draft_id": {
                        "type": "string",
                        "description": "Pending draft ID (required for approve and reject)"
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional namespace/scope filter for list, export_markdown, or clear"
                    },
                    "edited_title": {
                        "type": "string",
                        "description": "Optional replacement title when approving a draft"
                    },
                    "edited_content": {
                        "type": "string",
                        "description": "Optional replacement content when approving a draft"
                    },
                    "thai": {
                        "type": "boolean",
                        "default": false,
                        "description": "Render export_markdown review checklist in Thai when true (default false = English)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_verify_quote",
            "description": "Verify a verbatim quote or stored memory citation against local Second Brain documents and collected session transcripts (with Thai NFC/Sara Am and whitespace normalization), or audit all quoted active memories within allowed scopes.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "memory_id": {
                        "type": "string",
                        "description": "ID of an explicit memory whose metadata.quote (or opening sentence) should be verified against local sources"
                    },
                    "quote": {
                        "type": "string",
                        "description": "Verbatim quote text to verify directly against local documents and sessions"
                    },
                    "source_hint": {
                        "type": "string",
                        "description": "Optional source path, document title, or session identifier to inspect first when verifying quote"
                    },
                    "audit_all": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, audit all active memories carrying metadata.quote within allowed scopes (capped at 200 items)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_exclude",
            "description": "Admin-only manager for excluded local folders skipped by collection, ingestion, and learning: list excluded folders, add or remove a folder, or deeply purge a folder's documents, chunks, RAG entries, and pending drafts while preserving explicit user memories.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "add", "remove", "purge"],
                        "default": "list",
                        "description": "Exclusion operation: list, add, remove, or purge"
                    },
                    "folder": {
                        "type": "string",
                        "description": "Local directory path to exclude, remove, or deeply purge (required for add, remove, and purge)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_token_manage",
            "description": "Admin-only scoped guest Bearer token manager (list, create, revoke, rotate). Persists only SHA-256 digests with 0o600 permissions; returns plaintext pf_tok_... secrets once upon create or rotate.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["list", "create", "revoke", "rotate"],
                        "default": "list",
                        "description": "Token management operation: list, create, revoke, or rotate"
                    },
                    "label": {
                        "type": "string",
                        "description": "Human-readable token label (required for create)"
                    },
                    "scopes": {
                        "type": "array",
                        "maxItems": MAX_TOKEN_SCOPES,
                        "items": { "type": "string" },
                        "description": "Namespace allowlist granted to the guest token (required for create; 1..=32 scopes)"
                    },
                    "permission": {
                        "type": "string",
                        "enum": ["read_only", "read_write"],
                        "default": "read_only",
                        "description": "Access level for created guest token: read_only (default) or read_write"
                    },
                    "ttl_days": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_TTL_DAYS,
                        "description": "Optional token expiration in days (clamped to 1..=3650)"
                    },
                    "id_or_label": {
                        "type": "string",
                        "description": "Exact token ID (tok-...) or case-insensitive label to revoke or rotate (required for revoke and rotate)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_corpus_catalog",
            "description": "Browse, search, or export an Obsidian/Second Brain Markdown snapshot of PanyaForge's upstream 500k+ zero-taint corpus catalog (STATS.json, MEGA_STATS.json, RECENT_APPROVED.jsonl, DISTILLATION_AUDIT.md).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["overview", "search", "export_markdown"],
                        "default": "overview",
                        "description": "Catalog operation: overview, search, or export_markdown"
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional Thai or English search query across dataset name, title, category, license, tier, and notes"
                    },
                    "category": {
                        "type": "string",
                        "description": "Optional category filter (e.g. thai_ocr, thai_text, code)"
                    },
                    "license_tier": {
                        "type": "string",
                        "description": "Optional license tier / bucket filter (e.g. free_commercial, free_sharealike)"
                    },
                    "min_quality": {
                        "type": "number",
                        "minimum": 0.0,
                        "maximum": MAX_CATALOG_QUALITY,
                        "description": "Optional minimum dataset quality score filter in [0.0, 100.0]"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_CATALOG_LIMIT,
                        "default": DEFAULT_CATALOG_LIMIT,
                        "description": "Maximum matching datasets to return or export (clamped to 1..=200)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_corpus_license_check",
            "description": "Run PanyaForge's Pure-Rust zero-taint License & Distillation Safety Gate before fine-tuning or dataset ingestion. Evaluates either a Hugging Face repo_id (+ optional card_tags/license) or an explicit dataset_name + license + notes and returns a bilingual EN/TH decision.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "dataset_name": {
                        "type": "string",
                        "description": "Dataset name to evaluate (required when repo_id is not provided)"
                    },
                    "license": {
                        "type": "string",
                        "description": "Raw license string (e.g. MIT, Apache-2.0, CC-BY-4.0, CC-BY-SA-4.0, CC-BY-NC-4.0, Llama-3)"
                    },
                    "notes": {
                        "type": "string",
                        "description": "Optional provenance notes or model card excerpt scanned for distillation taint or weight-trap markers"
                    },
                    "repo_id": {
                        "type": "string",
                        "description": "Optional Hugging Face repository ID (e.g. org/thai-corpus) evaluated with HF card_tags and distillation taint scanning"
                    },
                    "card_tags": {
                        "type": "array",
                        "maxItems": MAX_TAGS,
                        "items": { "type": "string" },
                        "description": "Optional Hugging Face dataset card tags (e.g. ['license:apache-2.0', 'language:th'])"
                    },
                    "allow_share_alike": {
                        "type": "boolean",
                        "default": false,
                        "description": "Permit ShareAlike / copyleft licenses for weight fine-tuning (default false = RAG-only)"
                    },
                    "allow_non_commercial": {
                        "type": "boolean",
                        "default": false,
                        "description": "Permit Non-Commercial / research-only licenses (default false)"
                    },
                    "target_use": {
                        "type": "string",
                        "enum": ["finetune_weights", "rag_only"],
                        "default": "finetune_weights",
                        "description": "Intended usage context: finetune_weights (default) or rag_only"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_blackboard_post",
            "description": "Coordinate multi-agent workspaces and shared working memory. Default action='post' posts a temporary finding, task claim, warning, artifact pointer, or question to the shared blackboard. Additional workspace actions: 'register_agent' (register/update agent or nested subagent with file ownership & conflict detection), 'complete_agent' (handoff + optional temp transfer/promotion), 'temp_write' / 'temp_promote' / 'temp_clear' (ephemeral scratchpad with private|subtree|shared visibility & promotion to permanent memory), and 'task_start' / 'task_checkpoint' / 'task_interrupt' / 'task_resume' / 'task_complete' (interruptible LIFO task stack with automatic pullback).",
            "inputSchema": {
                "type": "object",
                "properties": blackboard_post_input_properties()
            }
        }),
        json!({
            "name": "panyaforge_blackboard_read",
            "description": "Read active live entries from the multi-agent shared working-memory blackboard (default action='read', optionally resolving via resolve_id) or inspect the multi-agent workspace via action='workspace_status' (full overview), 'agent_tree' (hierarchical subagent tree & ownership conflicts), 'temp_read' (visibility-aware ephemeral temp memories), 'task_status' (active + suspended LIFO task stack), or 'check_drift' (bilingual EN/TH off-topic drift detector & pullback advisor).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": BLACKBOARD_READ_ACTION_ENUM,
                        "default": "read",
                        "description": "Read operation: 'read' (default blackboard entries), 'workspace_status', 'agent_tree', 'temp_read', 'task_status', or 'check_drift'"
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional namespace / project scope filter"
                    },
                    "conversation_id": {
                        "type": "string",
                        "description": "Optional conversation/session filter for workspace actions"
                    },
                    "agent_id": {
                        "type": "string",
                        "description": "Optional agent filter for 'temp_read', 'task_status', or 'check_drift'"
                    },
                    "requester_agent_id": {
                        "type": "string",
                        "description": "Optional requesting agent ID for enforcing private|subtree|shared visibility in action='temp_read'"
                    },
                    "task_id": {
                        "type": "string",
                        "description": "Optional task ID filter for action='temp_read'"
                    },
                    "kind": {
                        "type": "string",
                        "enum": TEMP_MEMORY_KIND_ENUM,
                        "description": "Optional temp memory kind filter for action='temp_read'"
                    },
                    "include_promoted": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, include already-promoted temp memories in action='temp_read'"
                    },
                    "include_resolved": {
                        "type": "boolean",
                        "default": false,
                        "description": "If true, include already-resolved blackboard entries (action='read')"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": MAX_BLACKBOARD_LIMIT,
                        "default": DEFAULT_BLACKBOARD_LIMIT,
                        "description": "Maximum number of blackboard or temp memory entries to return (clamped to 1..=200)"
                    },
                    "resolve_id": {
                        "type": "string",
                        "description": "Optional blackboard entry ID to mark as resolved when action='read' (requires write permission)"
                    },
                    "resolved_by": {
                        "type": "string",
                        "description": "Optional agent identifier recorded as the resolver when resolve_id is passed (action='read')"
                    },
                    "message": {
                        "type": "string",
                        "description": "Incoming user or agent message to evaluate for topic drift / return signals (required for action='check_drift')"
                    },
                    "lang": {
                        "type": "string",
                        "enum": ["auto", "en", "th"],
                        "default": "auto",
                        "description": "Optional response language for pullback prompts in action='check_drift' (auto, en, or th)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_watch_sync",
            "description": "Trigger an instant incremental live-vault delta scan across watched folders (or explicit paths), updating only modified/added/deleted documents in RAG and patching the Knowledge Graph incrementally in milliseconds without a full rebuild.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "paths": {
                        "type": "array",
                        "maxItems": MAX_WATCH_PATHS,
                        "items": { "type": "string" },
                        "description": "Optional explicit list of local directories or files to scan (defaults to saved watch_config.json paths; max 64 roots)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional target namespace override for newly scanned documents (defaults to saved watch config or 'default')"
                    },
                    "redact_pii": {
                        "type": "boolean",
                        "default": true,
                        "description": "Redact secrets and scrub common PII during incremental sync (default true)"
                    },
                    "auto_patch_graph": {
                        "type": "boolean",
                        "default": true,
                        "description": "Incrementally patch the Knowledge Graph for changed/deleted documents (default true)"
                    },
                    "auto_patch_rag": {
                        "type": "boolean",
                        "default": true,
                        "description": "Incrementally update Hybrid RAG BM25 + vector indexes for changed/deleted chunks (default true)"
                    },
                    "save_config": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, persist the effective watch paths and options to watch_config.json (default false)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_graph_time_travel",
            "description": "Query PanyaForge's Bi-Temporal Knowledge Graph at a historical point in time (as_of), inspect active/superseded/disputed facts and contradictions, or diff how beliefs changed between diff_from and diff_to.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["query", "contradictions", "diff"],
                        "default": "query",
                        "description": "Bi-temporal operation: 'query' (historical point-in-time GraphRAG query), 'contradictions' (active/superseded/disputed facts and belief contradictions), or 'diff' (epistemic belief diff between diff_from and diff_to)"
                    },
                    "query": {
                        "type": "string",
                        "description": "Natural-language question for action='query' (required when action is 'query'; max 4096 chars)"
                    },
                    "as_of": {
                        "type": "string",
                        "description": "Optional ISO-8601 date or RFC-3339 timestamp (e.g. '2026-02-01' or '2026-02-01T00:00:00Z') for point-in-time query"
                    },
                    "diff_from": {
                        "type": "string",
                        "description": "Start ISO-8601 date or RFC-3339 timestamp for action='diff' (required when action is 'diff')"
                    },
                    "diff_to": {
                        "type": "string",
                        "description": "End ISO-8601 date or RFC-3339 timestamp for action='diff' (required when action is 'diff')"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["local", "global", "hybrid"],
                        "default": "hybrid",
                        "description": "GraphRAG retrieval mode for action='query': local, global, or hybrid (default hybrid)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (max 128 chars; for guest tokens must be within allowed_scopes)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": MIN_TOP_K,
                        "maximum": MAX_TOP_K,
                        "default": DEFAULT_TOP_K,
                        "description": "Maximum number of matched entities/chunks to return for action='query' (1..50, default 10)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_consolidate",
            "description": "Run sleep-time active memory consolidation and Ebbinghaus retention analysis (action: \"consolidate\", default; admin/local only, dry-run by default), autonomous brain health & self-healing audit/repair (action: \"heal\"; dry-run by default, live mutation admin/local only), mine recurring workflows and error-fix patterns (action: \"mine_workflows\"; read-only scoped), or detect knowledge gaps (action: \"detect_gaps\"; read-only scoped).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["consolidate", "mine_workflows", "detect_gaps", "heal"],
                        "default": "consolidate",
                        "description": "Operation to perform: 'consolidate' (default; admin/local only), 'heal' (autonomous health audit & self-healing; dry_run=true by default), 'mine_workflows' (read-only scoped recurring workflow & error-fix mining), or 'detect_gaps' (read-only scoped knowledge gap detection)"
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (defaults to all active namespaces; max 128 chars; for guest tokens on 'mine_workflows'/'detect_gaps'/'heal'(dry_run) must be within allowed_scopes)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope alias for 'scope' (max 128 chars; for guest tokens on 'mine_workflows'/'detect_gaps'/'heal'(dry_run) must be within allowed_scopes)"
                    },
                    "commit": {
                        "type": "boolean",
                        "default": false,
                        "description": "For action='consolidate': when true, persist distilled knowledge cards to memories.jsonl and sync to corpus; default false (dry-run)"
                    },
                    "dry_run": {
                        "type": "boolean",
                        "default": true,
                        "description": "For action='heal': when true (default), perform zero disk writes and return full BrainHealthReport diagnostics; when false (admin/local only), execute self-healing mutations"
                    },
                    "auto_compact_duplicates": {
                        "type": "boolean",
                        "default": true,
                        "description": "For action='heal': compact near-duplicate clusters while protecting Falsified dead-ends, standing rules, and pinned memories (default true)"
                    },
                    "auto_prune_expired": {
                        "type": "boolean",
                        "default": true,
                        "description": "For action='heal': prune expired TTL memories and evict them from RAM sessions (default true)"
                    },
                    "auto_compile_skills": {
                        "type": "boolean",
                        "default": true,
                        "description": "For action='heal': compile recurring procedures into skills.json when dry_run=false (default true)"
                    },
                    "duplicate_threshold": {
                        "type": "number",
                        "minimum": 0.5,
                        "maximum": 0.99,
                        "default": 0.78,
                        "description": "For action='heal': lexical similarity threshold for near-duplicate clustering (0.50..0.99, default 0.78)"
                    },
                    "max_repair_briefs": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 200,
                        "default": 50,
                        "description": "For action='heal': maximum number of MemShift stale repair briefs to include (1..200, default 50)"
                    },
                    "min_cluster_size": {
                        "type": "integer",
                        "minimum": MIN_CONSOLIDATION_CLUSTER_SIZE,
                        "maximum": MAX_CONSOLIDATION_CLUSTER_SIZE,
                        "default": DEFAULT_CONSOLIDATION_CLUSTER_SIZE,
                        "description": "For action='consolidate': minimum number of related memories required to form a consolidated knowledge card (2..20, default 2)"
                    },
                    "min_similarity": {
                        "type": "number",
                        "minimum": MIN_CONSOLIDATION_SIMILARITY,
                        "maximum": MAX_CONSOLIDATION_SIMILARITY,
                        "default": DEFAULT_CONSOLIDATION_SIMILARITY,
                        "description": "For action='consolidate': minimum Jaccard token similarity threshold to cluster memory fragments (0.15..0.95, default 0.35)"
                    },
                    "supersede_fragments": {
                        "type": "boolean",
                        "default": false,
                        "description": "For action='consolidate': when commit is true, link each consolidated card to supersede its primary source fragment (default false)"
                    },
                    "min_occurrences": {
                        "type": "integer",
                        "minimum": MIN_WORKFLOW_MIN_OCCURRENCES,
                        "maximum": MAX_WORKFLOW_MIN_OCCURRENCES,
                        "default": DEFAULT_WORKFLOW_MIN_OCCURRENCES,
                        "description": "For action='mine_workflows': minimum number of occurrences required to emit a recurring workflow or error-fix pattern (clamped to 1..=50, default 2)"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": MIN_WORKFLOW_LIMIT,
                        "maximum": MAX_WORKFLOW_LIMIT,
                        "default": DEFAULT_WORKFLOW_LIMIT,
                        "description": "For action='mine_workflows' or 'detect_gaps': maximum number of recurring workflows or knowledge gaps to return (clamped to 1..=100, default 20)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_skills",
            "description": "Manage evolving procedural skills and Video-to-Skill workflows: mine playbooks, list skills/graph nodes/drafts, ingest video/transcripts (reusing connected MCP host AI, local AI, or Paxa), approve Lv.0 drafts with provenance/safety gates, record worked/outdated plasticity outcomes, and export SKILL.md in-memory.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["mine", "list", "approve", "report_outcome", "export_md", "ingest_video"],
                        "default": "mine",
                        "description": "Operation to perform (default 'mine' when omitted)"
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (max 128 chars; for guest tokens must be within allowed_scopes)"
                    },
                    "save": {
                        "type": "boolean",
                        "default": false,
                        "description": "For action='mine': when true, upsert-merge mined playbooks into brain/skills.json (admin/local only; rejected for guest tokens; default false)"
                    },
                    "draft_id": {
                        "type": "string",
                        "description": "For action='approve': quarantined Lv.0 video skill draft ID to approve"
                    },
                    "skill_id": {
                        "type": "string",
                        "description": "For action='report_outcome' or 'export_md': target skill ID"
                    },
                    "provenance": {
                        "type": "string",
                        "enum": ["first_party_sop", "external_video", "mined_session"],
                        "description": "For action='approve' or 'ingest_video': skill provenance (also accepts 'my_sop' -> 'first_party_sop')"
                    },
                    "confirm_safety_flags": {
                        "type": "boolean",
                        "default": false,
                        "description": "For action='approve': must be true when the draft has triggered safety_flags"
                    },
                    "outcome": {
                        "type": "string",
                        "enum": ["worked", "outdated"],
                        "description": "For action='report_outcome': execution outcome feedback ('worked' strengthens plasticity; 'outdated' triggers asymmetric LTD)"
                    },
                    "session_id": {
                        "type": "string",
                        "description": "For action='report_outcome': optional session key for distinct-session Lv.3 verification (defaults to 'mcp-default')"
                    },
                    "include_drafts": {
                        "type": "boolean",
                        "default": false,
                        "description": "For action='list': include quarantined Lv.0 video skill drafts (admin/local only; rejected for guest tokens; default false)"
                    },
                    "source_uri": {
                        "type": "string",
                        "description": "For action='ingest_video': video URL, local media path, or logical source label"
                    },
                    "transcript": {
                        "type": "string",
                        "description": "For action='ingest_video': raw text, SRT, or WebVTT transcript (max 1 MiB)"
                    },
                    "keyframes": {
                        "type": "array",
                        "maxItems": 12,
                        "items": {
                            "type": "object",
                            "required": ["t_sec", "data_url"],
                            "properties": {
                                "t_sec": { "type": "integer", "minimum": 0 },
                                "data_url": { "type": "string" }
                            }
                        },
                        "description": "For action='ingest_video': up to 12 in-memory base64 image keyframes (never written to disk)"
                    },
                    "allow_network": {
                        "type": "boolean",
                        "default": false,
                        "description": "For action='ingest_video': explicit opt-in required to fetch YouTube captions or call remote endpoints"
                    },
                    "title": {
                        "type": "string",
                        "description": "For action='ingest_video': skill title hint or MCP-host-distilled title"
                    },
                    "steps": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "For action='ingest_video': optional MCP-host-distilled procedural steps"
                    },
                    "pitfalls": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "For action='ingest_video': optional MCP-host-distilled pitfalls"
                    },
                    "preconditions": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "For action='ingest_video': optional MCP-host-distilled preconditions"
                    },
                    "verification_checks": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "For action='ingest_video': optional MCP-host-distilled verification checks"
                    },
                    "trigger_keywords": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "For action='ingest_video': optional MCP-host-distilled trigger keywords"
                    },
                    "client_name": {
                        "type": "string",
                        "description": "Optional MCP host client name (e.g. 'claude', 'gemini', 'codex', 'cursor', 'antigravity')"
                    },
                    "client_supports_video": {
                        "type": "boolean",
                        "description": "Optional explicit flag indicating whether the MCP host supports native video input"
                    },
                    "client_supports_images": {
                        "type": "boolean",
                        "description": "Optional explicit flag indicating whether the MCP host supports image frame input"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_rag_agentic",
            "description": "Run PanyaForge's multi-step agentic query decomposition, PRF multi-hop evidence accumulation, ColBERT-style MaxSim late-interaction reranking, and optional RAPTOR macro context synthesis (strictly scoped for guest tokens).",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Complex or multi-hop question to decompose and retrieve evidence for (supports Thai, English, and code identifiers; max 4096 chars)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": MIN_TOP_K,
                        "maximum": MAX_TOP_K,
                        "default": DEFAULT_AGENTIC_TOP_K,
                        "description": "Maximum ranked evidence chunks to return (clamped to 1..=50, default 6)"
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": MIN_AGENTIC_MAX_HOPS,
                        "maximum": MAX_AGENTIC_MAX_HOPS,
                        "default": DEFAULT_AGENTIC_MAX_HOPS,
                        "description": "Maximum multi-hop PRF retrieval rounds (clamped to 1..=3, default 2)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (max 128 chars; for guest tokens must be within allowed_scopes)"
                    },
                    "max_context_tokens": {
                        "type": "integer",
                        "minimum": MIN_AGENTIC_CONTEXT_TOKENS,
                        "maximum": MAX_AGENTIC_CONTEXT_TOKENS,
                        "default": DEFAULT_AGENTIC_CONTEXT_TOKENS,
                        "description": "Token budget for packed cited context (clamped to 256..=16000, default 2048)"
                    },
                    "use_maxsim_rerank": {
                        "type": "boolean",
                        "default": true,
                        "description": "Enable ColBERT-style MaxSim late-interaction reranking (default true)"
                    },
                    "use_raptor_context": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include hierarchical RAPTOR macro context synthesis when available (default true)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_raptor_query",
            "description": "Build (admin-only action: \"build\") or query (action: \"query\", default) PanyaForge's hierarchical RAPTOR multi-resolution summary pyramid (Level-1 document summaries + Level-2 cluster executive summaries) for broad thematic questions.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["query", "build"],
                        "default": "query",
                        "description": "RAPTOR operation: 'query' (default; retrieve hierarchical Level-1/Level-2 summaries) or 'build' (admin-only; build and persist the RAPTOR summary pyramid)"
                    },
                    "query": {
                        "type": "string",
                        "description": "Broad thematic or summary question (required when action is 'query'; max 4096 chars)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": MIN_TOP_K,
                        "maximum": MAX_TOP_K,
                        "default": DEFAULT_RAPTOR_TOP_K,
                        "description": "Maximum RAPTOR summary nodes to return for action='query' (clamped to 1..=50, default 6)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter for action='query' (max 128 chars; for guest tokens must be within allowed_scopes)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_code_impact",
            "description": "Analyze multi-language (Rust/Python/TS/JS/Go) code dependencies: pre-edit blast radius (direct callers, transitive impacted files, impacted tests, routes, MCP tools, risk level), orphan symbols, repository architectural hotspots and cycles, changed-file test recommendations, and shortest symbol call-chain traces.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": [
                            "blast_radius",
                            "orphans",
                            "hotspots",
                            "recommend_tests",
                            "trace",
                            "build"
                        ],
                        "default": "blast_radius",
                        "description": "Code impact operation: 'blast_radius' (default; compute pre-edit blast radius for target symbol/file), 'orphans' (list unreferenced orphan symbols before refactoring), 'hotspots' (rank architectural hotspot files and detect dependency cycles), 'recommend_tests' (recommend prioritized tests for changed_files), 'trace' (find shortest call chain from 'from' to 'to'), or 'build' (admin-only; scan repository and persist code impact index)"
                    },
                    "target": {
                        "type": "string",
                        "description": "Target symbol name or file path for action='blast_radius' (required when action is 'blast_radius'; max 1024 chars)"
                    },
                    "repo_dir": {
                        "type": "string",
                        "description": "Optional repository root directory for action='build' (admin-only; must not contain '..' path traversal or NUL bytes; max 4096 bytes)"
                    },
                    "max_hops": {
                        "type": "integer",
                        "minimum": MIN_CODE_IMPACT_MAX_HOPS,
                        "maximum": MAX_CODE_IMPACT_MAX_HOPS,
                        "default": DEFAULT_CODE_IMPACT_MAX_HOPS,
                        "description": "Maximum transitive caller/dependency hops for action='blast_radius', 'recommend_tests', or 'trace' (clamped to 1..=6, default 3)"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": MIN_CODE_IMPACT_LIMIT,
                        "maximum": MAX_CODE_IMPACT_LIMIT,
                        "default": DEFAULT_CODE_IMPACT_LIMIT,
                        "description": "Maximum orphan symbols to return for action='orphans' (clamped to 1..=200, default 50)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": MIN_CODE_IMPACT_TOP_K,
                        "maximum": MAX_CODE_IMPACT_TOP_K,
                        "default": DEFAULT_CODE_IMPACT_TOP_K,
                        "description": "Maximum hotspot files to return for action='hotspots' (clamped to 1..=100, default 10)"
                    },
                    "changed_files": {
                        "type": "array",
                        "items": { "type": "string" },
                        "maxItems": MAX_CODE_IMPACT_CHANGED_FILES,
                        "description": "Non-empty list of changed file paths for action='recommend_tests' (required when action is 'recommend_tests'; max 128 files, each max 1024 chars)"
                    },
                    "from": {
                        "type": "string",
                        "description": "Source symbol name or file path for action='trace' (required when action is 'trace'; max 1024 chars)"
                    },
                    "to": {
                        "type": "string",
                        "description": "Destination symbol name or file path for action='trace' (required when action is 'trace'; max 1024 chars)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_explain_why",
            "description": "Reconstruct causal decision lineage (Problem -> Evidence -> Decision -> Rejected Alternatives -> Outcome/Superseded Status) answering WHY an architecture or rule was chosen (EN + TH, strictly scoped for guest tokens).",
            "inputSchema": {
                "type": "object",
                "required": ["topic"],
                "properties": {
                    "topic": {
                        "type": "string",
                        "description": "Architecture choice, rule, module, or question to trace causal decision lineage for (supports English and Thai; max 4096 chars)"
                    },
                    "scope": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (max 128 chars; for guest tokens must be within allowed_scopes)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_feedback_log",
            "description": "Log or inspect retrieval misses, user corrections, wrong citations, or positive signals to feed the closed-loop self-improving fine-tuning flywheel (scoped fail-closed, secret-redacted).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["log", "list"],
                        "default": "log",
                        "description": "Feedback operation: 'log' (default; record a feedback event; requires write permission) or 'list' (inspect logged feedback events; read-only safe, strictly scoped)"
                    },
                    "kind": {
                        "type": "string",
                        "enum": FEEDBACK_KIND_ENUM,
                        "description": "Feedback signal category: low_confidence_miss, user_correction, wrong_citation, or positive_signal (required when action='log'; optional filter when action='list')"
                    },
                    "query": {
                        "type": "string",
                        "description": "User query that triggered retrieval (required when action='log'; max 4096 chars)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope (max 128 chars; required and must be within allowed_scopes for guest writes, filtered within allowed_scopes for guest reads)"
                    },
                    "expected_answer": {
                        "type": "string",
                        "description": "Expected or corrected answer text for action='log' (max 16384 chars; secrets redacted)"
                    },
                    "bad_answer": {
                        "type": "string",
                        "description": "Incorrect or low-quality answer produced by retrieval for action='log' (max 16384 chars; secrets redacted)"
                    },
                    "correct_chunk_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Chunk IDs that should have been retrieved/cited (max 64 items)"
                    },
                    "wrong_chunk_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "description": "Chunk IDs that were wrongly retrieved or cited as hard negatives (max 64 items)"
                    },
                    "top_score": {
                        "type": "number",
                        "description": "Top retrieval similarity/ranking score observed for the query"
                    },
                    "agent_id": {
                        "type": "string",
                        "description": "Identifier of the agent or client reporting feedback (max 128 chars)"
                    },
                    "note": {
                        "type": "string",
                        "description": "Optional diagnostic note or context (max 4096 chars; secrets redacted)"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": MIN_FEEDBACK_LIST_LIMIT,
                        "maximum": MAX_FEEDBACK_LIST_LIMIT,
                        "default": DEFAULT_FEEDBACK_LIST_LIMIT,
                        "description": "Maximum feedback events to return for action='list' (clamped to 1..=200, default 50)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_flywheel_run",
            "description": "Run the closed-loop self-improving flywheel (action: \"run\" for full mine + A/B regression gate + ledger, \"mine\" to mine hard-negative triplets/DPO/SFT, \"ledger\" to inspect historical cycles).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "mine", "ledger"],
                        "default": "run",
                        "description": "Flywheel operation: 'run' (default; master-only full mine + A/B regression gate + ledger), 'mine' (mine hard-negative triplets/DPO/SFT; persisting datasets requires master privileges), or 'ledger' (inspect historical flywheel cycle ledger; read-only safe, strictly scoped)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (max 128 chars; for guest tokens must be within allowed_scopes)"
                    },
                    "max_eval_cases": {
                        "type": "integer",
                        "minimum": MIN_FLYWHEEL_EVAL_CASES,
                        "maximum": MAX_FLYWHEEL_EVAL_CASES,
                        "default": DEFAULT_FLYWHEEL_EVAL_CASES,
                        "description": "Maximum A/B regression evaluation cases for action='run' (clamped to 1..=100, default 16)"
                    },
                    "min_gain_threshold": {
                        "type": "number",
                        "minimum": MIN_FLYWHEEL_MIN_GAIN,
                        "maximum": MAX_FLYWHEEL_MIN_GAIN,
                        "default": DEFAULT_FLYWHEEL_MIN_GAIN,
                        "description": "Minimum allowed A/B quality delta threshold for the regression gate (clamped to -1.0..=1.0, default -0.02)"
                    },
                    "write_datasets": {
                        "type": "boolean",
                        "default": true,
                        "description": "Persist mined hard-negative/DPO/SFT datasets to disk (default true for action='run', default false for action='mine'; writing datasets on action='mine' requires master privileges unless dry_run=true)"
                    },
                    "dry_run": {
                        "type": "boolean",
                        "default": false,
                        "description": "Preview without writing datasets or appending to the flywheel ledger (default false)"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": MIN_FLYWHEEL_LEDGER_LIMIT,
                        "maximum": MAX_FLYWHEEL_LEDGER_LIMIT,
                        "default": DEFAULT_FLYWHEEL_LEDGER_LIMIT,
                        "description": "Maximum ledger entries to return for action='ledger' (clamped to 1..=200, default 50)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_run_benchmark",
            "description": "Run or read the reproducible 8-Architecture × 7-Category (28-case) Neuro-Hippocampal Benchmark Arena comparing BM25, Dense Vector, Naive Hybrid RRF, GraphRAG Standard, HippoRAG v1 PPR, HippoRAG v2 (ICML'25), Predicted HippoRAG v3, and PanyaForge v5 Full-Stack.",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["run", "latest"],
                        "default": "latest",
                        "description": "Benchmark operation: 'latest' (default; read the latest persisted benchmark report, allowed for Master and valid scoped guests) or 'run' (master-only; run the reproducible 8-Architecture × 7-Category (28-case) Neuro-Hippocampal Benchmark Arena)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": MIN_BENCHMARK_TOP_K,
                        "maximum": MAX_BENCHMARK_TOP_K,
                        "default": DEFAULT_BENCHMARK_TOP_K,
                        "description": "Retrieval top-k cutoff for action='run' (clamped to 1..=20, default 5)"
                    },
                    "save_report": {
                        "type": "boolean",
                        "default": true,
                        "description": "Persist the benchmark report to disk when action='run' (default true)"
                    },
                    "include_case_details": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include per-case details in the benchmark report when action='run' (default false)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_sync_bundle",
            "description": "Export, verify, or CRDT-merge a signed SHA-256 portable Second Brain delta bundle or cursor-based incremental delta across machines (fail-closed scoped, secret-redacted).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["export", "import", "verify", "delta_export", "delta_import", "delta_verify"],
                        "default": "export",
                        "description": "Sync bundle operation: 'export' (default), 'verify', 'import', or cursor-based 'delta_export' / 'delta_verify' / 'delta_import'"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter for action='export' or 'delta_export' (fail-closed against guest token allowed_scopes)"
                    },
                    "since": {
                        "type": "string",
                        "description": "Optional RFC3339 timestamp cutoff for incremental delta export when action='export'"
                    },
                    "since_cursor": {
                        "type": "string",
                        "description": "Optional RFC3339 cursor timestamp for action='delta_export' (or alias for 'since' on action='export')"
                    },
                    "include_superseded": {
                        "type": "boolean",
                        "default": false,
                        "description": "Include superseded historical memories when action='delta_export' (default false)"
                    },
                    "redact_secrets": {
                        "type": "boolean",
                        "default": true,
                        "description": "Redact secrets during action='delta_export' (default true)"
                    },
                    "limit": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": 10000,
                        "description": "Optional max memory page size for action='delta_export'"
                    },
                    "include_memories": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include Second Brain explicit memories when action='export' (default true)"
                    },
                    "include_blackboard": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include multi-agent blackboard entries when action='export' (default true)"
                    },
                    "include_skills": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include mined procedural skill playbooks when action='export' (default true)"
                    },
                    "bundle": {
                        "type": "object",
                        "description": "Signed PortableSyncBundle JSON object (required for action='import' and action='verify')"
                    },
                    "dry_run": {
                        "type": "boolean",
                        "default": false,
                        "description": "Preview CRDT/LWW merge counts without writing to disk when action='import' (default false)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_budget_pack",
            "description": "Adaptively pack Second Brain Standing Rules, Blackboard, Causal Decisions, RAPTOR summaries, Code Impact, and MaxSim Evidence Chunks within an exact token budget (4K–128K).",
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Query or task description to retrieve and pack multi-stratum Second Brain context for"
                    },
                    "token_budget": {
                        "type": "integer",
                        "minimum": MIN_BUDGET_PACK_TOKENS,
                        "maximum": MAX_BUDGET_PACK_TOKENS,
                        "default": DEFAULT_BUDGET_PACK_TOKENS,
                        "description": "Target token window for adaptive multi-stratum context packing (4K-128K recommended; clamped to 256..=262144, default 8192)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (fail-closed against guest token allowed_scopes)"
                    },
                    "code_target": {
                        "type": "string",
                        "description": "Optional source file path or symbol name to include Code Impact blast-radius context"
                    },
                    "profile": {
                        "type": "string",
                        "enum": BUDGET_PROFILE_ENUM,
                        "default": "balanced",
                        "description": "Strata allocation profile: balanced (default), coding, research, or compact"
                    },
                    "session_id": {
                        "type": "string",
                        "description": "Optional multi-turn session ID enabling Stratified KV-Cache-Stable packing (Stratum 0 Frozen Prefix + Stratum 1 Append-Only Working Memory + Stratum 2 Hot Delta)"
                    },
                    "kv_cache_stable": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, pack using the 3-stratum KV-cache-stable layout with deterministic SHA-256 prefix_hash and KV-cache telemetry"
                    },
                    "include_timeline": {
                        "type": "boolean",
                        "default": false,
                        "description": "When true, include a FlexA-Mem two-level chronological 1-line Timeline-of-Notes index in Stratum 1 to prevent context rot"
                    },
                    "expand_ids": {
                        "type": "array",
                        "items": { "type": "string" },
                        "maxItems": 16,
                        "description": "Optional memory IDs to expand verbatim in Stratum 2 (strictly fail-closed against allowed scopes)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_verify_answer",
            "description": "Deterministically verify every atomic claim, inline [n] citation attribution, numeric/symbol fidelity, and standing-rule contradiction in a candidate AI answer (sub-millisecond, zero LLM calls, fail-closed scoped).",
            "inputSchema": {
                "type": "object",
                "required": ["answer"],
                "properties": {
                    "answer": {
                        "type": "string",
                        "description": "Candidate AI answer text to verify claim-by-claim (supports inline [1], [2] citations, numbers, symbols, and Thai/English text)"
                    },
                    "query": {
                        "type": "string",
                        "description": "Optional originating query used to retrieve scoped Second Brain evidence passages when explicit passages are omitted"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (fail-closed against guest token allowed_scopes)"
                    },
                    "passages": {
                        "type": "array",
                        "description": "Optional explicit evidence passages to verify against instead of (or alongside) auto-retrieved Second Brain chunks",
                        "items": {
                            "type": "object",
                            "required": ["text"],
                            "properties": {
                                "index": {
                                    "type": "integer",
                                    "minimum": 1,
                                    "description": "Optional 1-based citation index matching inline [n] markers (defaults to 1-based array position)"
                                },
                                "chunk_id": {
                                    "type": "string",
                                    "description": "Optional chunk or document identifier for attribution"
                                },
                                "title": {
                                    "type": "string",
                                    "description": "Optional passage title or source label"
                                },
                                "text": {
                                    "type": "string",
                                    "description": "Evidence passage text"
                                }
                            }
                        }
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": MIN_VERIFY_TOP_K,
                        "maximum": MAX_VERIFY_TOP_K,
                        "default": DEFAULT_VERIFY_TOP_K,
                        "description": "Maximum number of Second Brain evidence passages to auto-retrieve when passages are omitted (clamped to 1..=20, default 6)"
                    },
                    "check_standing_rules": {
                        "type": "boolean",
                        "default": true,
                        "description": "Whether to check candidate claims against pinned Second Brain standing rules for contradictions (default true)"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_hippo_graph",
            "description": "Build, inspect, or query PanyaForge's Bipartite Phrase+Passage+Synonymy Dual-Graph (HippoRAG v2/v3-grade). Actions: 'stats' (read-only, scoped, zero disk writes), 'query' (read-only, scoped, zero disk writes; Recognition Memory + Dual-Seeded PPR retrieval), 'conductance' (read-only, scoped, zero disk writes; Relation-Typed Bi-Temporal Conductance + Pattern Separation PPR), 'wave2' (read-only, scoped, zero disk writes; Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR), 'predict_links' (read-only, scoped, zero disk writes; CA3 Pattern Completion latent link prediction), 'analogical_bridges' (read-only, scoped, zero disk writes; verifiable cross-domain concept/algorithm synthesis with explicit graph evidence paths), 'supernodes' (read-only, scoped, zero disk writes; Multi-Resolution Community Supernodes), 'plasticity' (read-only, scoped, zero disk writes; Hebbian Synaptic Plasticity LTP/LTD weights & stats), 'plasticity_train' (admin-only; apply Hebbian LTP/LTD training or Ebbinghaus homeostatic decay and persist), 'plasticity_reset' (admin-only; reset synaptic edge weights globally or for a namespace), or 'build' (admin-only full build & persist).",
            "inputSchema": {
                "type": "object",
                "properties": {
                    "action": {
                        "type": "string",
                        "enum": ["stats", "query", "conductance", "wave2", "predict_links", "analogical_bridges", "supernodes", "plasticity", "plasticity_train", "plasticity_reset", "build"],
                        "default": "stats",
                        "description": "Hippo dual-graph operation: 'stats' (default; read-only, scoped, zero disk writes), 'query' (read-only, scoped, zero disk writes; Recognition Memory + Dual-Seeded PPR retrieval), 'conductance' (read-only, scoped, zero disk writes; Relation-Typed Bi-Temporal Conductance + Dentate-Gyrus Pattern Separation PPR), 'wave2' (read-only, scoped, zero disk writes; Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR), 'predict_links' (read-only, scoped, zero disk writes; CA3 Pattern Completion latent link prediction), 'analogical_bridges' (read-only, scoped, zero disk writes; verifiable cross-domain concept synthesis with graph evidence paths), 'supernodes' (read-only, scoped, zero disk writes; Multi-Resolution Community Supernodes), 'plasticity' (read-only, scoped, zero disk writes; Hebbian Synaptic Plasticity LTP/LTD weights & stats), 'plasticity_train' (admin-only; apply Hebbian LTP/LTD training or Ebbinghaus homeostatic decay and persist to graph/synaptic_weights.json), 'plasticity_reset' (admin-only; reset synaptic edge weights globally or for a namespace), or 'build' (admin-only; full build and persist to graph/hippo_dual_graph.json)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter for action='stats', action='query', action='conductance', action='wave2', action='predict_links', action='analogical_bridges', action='supernodes', action='plasticity', action='plasticity_train', or action='plasticity_reset' (max 128 chars; fail-closed against guest token allowed_scopes)"
                    },
                    "decay_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When action='plasticity_train', apply Ebbinghaus homeostatic decay only."
                    },
                    "query": {
                        "type": "string",
                        "description": "Query text required when action='query', action='conductance', or action='wave2' (non-empty; max 4096 bytes)"
                    },
                    "mode": {
                        "type": "string",
                        "enum": ["enhanced", "v2"],
                        "default": "enhanced",
                        "description": "Retrieval mode for action='query', action='conductance', or action='wave2': 'enhanced' (default; PanyaForge bi-temporal + hub-damped dual-graph) or 'v2' (faithful HippoRAG v2)"
                    },
                    "top_k": {
                        "type": "integer",
                        "default": 8,
                        "minimum": 1,
                        "maximum": crate::graphrag::hippo::MAX_HIPPO_TOP_K,
                        "description": "Maximum ranked passages or predicted links to return for action='query', action='conductance', action='wave2', action='predict_links', or action='analogical_bridges' (1..=50 for query/conductance/predict_links/analogical_bridges, 1..=30 for wave2; default 8 for retrieval / 15 for predict_links)"
                    },
                    "passage_weight": {
                        "type": "number",
                        "default": 0.22,
                        "minimum": 0.0,
                        "maximum": 1.0,
                        "description": "Direct query-to-passage seed weight relative to phrase/triple seeds for action='query', action='conductance', or action='wave2' (0.0..=1.0, default 0.22)"
                    },
                    "intent": {
                        "type": "string",
                        "enum": ["temporal", "causal", "multi_hop", "thematic", "code_impact", "procedural", "balanced"],
                        "description": "Optional explicit query intent override for action='conductance' or action='wave2' (temporal, causal, multi_hop, thematic, code_impact, procedural, balanced); auto-classified when omitted"
                    },
                    "as_of": {
                        "type": "string",
                        "description": "Optional ISO-8601 date (YYYY-MM-DD) or RFC3339 timestamp for bi-temporal time-travel filtering in action='conductance' or action='wave2'"
                    },
                    "enable_pattern_separation": {
                        "type": "boolean",
                        "default": true,
                        "description": "Enable Dentate-Gyrus Pattern Separation (hub inhibition + near-duplicate orthogonalization) for action='conductance' or action='wave2' (default true)"
                    },
                    "hub_inhibition_strength": {
                        "type": "number",
                        "default": 0.65,
                        "minimum": 0.0,
                        "maximum": 0.9,
                        "description": "GABAergic-style hub inhibition strength in [0.0, 0.9] for action='conductance' or action='wave2' when pattern separation is enabled (default 0.65)"
                    },
                    "target": {
                        "type": "string",
                        "description": "Optional phrase, entity, or query focus for action='predict_links' or action='analogical_bridges' (max 512 bytes)"
                    },
                    "min_score": {
                        "type": "number",
                        "minimum": 0.05,
                        "maximum": 0.99,
                        "description": "Optional minimum normalized prediction score threshold in [0.05, 0.99] for action='predict_links' or action='analogical_bridges'"
                    },
                    "cross_domain_only": {
                        "type": "boolean",
                        "default": false,
                        "description": "When action='analogical_bridges', return only cross-domain concept syntheses"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_prospective_prefetch",
            "description": "Anticipatory Next-Hop Context Prefetch combining Evidence-Sufficiency Wave-2 Inhibitory Dual-Graph PPR, predicted latent bridges, historical decision warnings, standing rules/workflows, and optional code blast-radius hints (read-only, fail-closed scoped, zero disk writes).",
            "annotations": {
                "readOnlyHint": true,
                "idempotentHint": true
            },
            "inputSchema": {
                "type": "object",
                "required": ["query"],
                "properties": {
                    "query": {
                        "type": "string",
                        "maxLength": crate::rag::MAX_PROSPECTIVE_QUERY_BYTES,
                        "description": "Current question, task, or focus query for anticipatory next-hop context prefetch (non-empty; max 4096 bytes)"
                    },
                    "active_file": {
                        "type": "string",
                        "maxLength": crate::rag::MAX_ACTIVE_FILE_BYTES,
                        "description": "Optional active file path or code symbol currently being edited/inspected (max 512 bytes; repository blast-radius is emitted only for unscoped/admin callers and marked omitted_for_scope for scoped guests)"
                    },
                    "namespace": {
                        "type": "string",
                        "description": "Optional namespace/scope filter (max 128 chars; fail-closed against guest token allowed_scopes)"
                    },
                    "top_k": {
                        "type": "integer",
                        "minimum": 1,
                        "maximum": crate::rag::MAX_PROSPECTIVE_TOP_K,
                        "default": crate::rag::DEFAULT_PROSPECTIVE_TOP_K,
                        "description": "Maximum number of next-hop passages to prefetch (1..=30, default 8)"
                    },
                    "include_code_impact": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include repository code blast-radius & test recommendations when active_file is supplied (admin/unscoped only; omitted_for_scope for scoped guests; default true)"
                    },
                    "include_workflows": {
                        "type": "boolean",
                        "default": true,
                        "description": "Include recurring operational workflows & standing rules (default true)"
                    },
                    "as_of": {
                        "type": "string",
                        "description": "Optional ISO-8601 date (YYYY-MM-DD) or RFC3339 timestamp for bi-temporal time-travel cutoff forwarded to Wave-2 Dual-Graph PPR"
                    }
                }
            }
        }),
    ]
}

fn blackboard_post_input_properties() -> Value {
    let mut props = Map::new();
    props.insert(
        "action".to_string(),
        json!({
            "type": "string",
            "enum": BLACKBOARD_POST_ACTION_ENUM,
            "default": "post",
            "description": "Operation to perform: 'post' (default blackboard entry), 'register_agent', 'complete_agent', 'temp_write', 'temp_promote', 'temp_clear', 'task_start', 'task_checkpoint', 'task_interrupt', 'task_resume', or 'task_complete'"
        }),
    );
    props.insert(
        "title".to_string(),
        json!({
            "type": "string",
            "description": "Summary title (required for action='post', 'temp_write', 'task_start'; max 240 chars; secrets are redacted automatically)"
        }),
    );
    props.insert(
        "content".to_string(),
        json!({
            "type": "string",
            "description": "Detailed finding/note body (required for action='post' and 'temp_write'; max 16 KiB; secrets are redacted automatically)"
        }),
    );
    props.insert(
        "scope".to_string(),
        json!({
            "type": "string",
            "default": "default",
            "description": "Logical namespace / project scope (e.g. default, panyaforge, work)"
        }),
    );
    props.insert(
        "conversation_id".to_string(),
        json!({
            "type": "string",
            "description": "Optional conversation or session identifier for workspace agents, temp memories, and task stacks (default 'default')"
        }),
    );
    props.insert(
        "agent".to_string(),
        json!({
            "type": "string",
            "description": "Originating AI agent identifier for action='post' (e.g. claude-code, codex, cursor, windsurf, gemini-cli)"
        }),
    );
    props.insert(
        "agent_id".to_string(),
        json!({
            "type": "string",
            "description": "Agent or subagent identifier (required for 'register_agent'/'complete_agent'; optional for temp memory & task actions, defaults to 'main')"
        }),
    );
    props.insert(
        "parent_agent_id".to_string(),
        json!({
            "type": "string",
            "description": "Optional parent agent ID for hierarchical subagent registration (action='register_agent')"
        }),
    );
    props.insert(
        "role".to_string(),
        json!({
            "type": "string",
            "description": "Agent role label for action='register_agent' (e.g. coordinator, mcp-wirer, reviewer)"
        }),
    );
    props.insert(
        "worktree".to_string(),
        json!({
            "type": "string",
            "description": "Optional git worktree path or branch for action='register_agent'"
        }),
    );
    props.insert(
        "owned_paths".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_WORKSPACE_OWNED_PATHS,
            "items": { "type": "string" },
            "description": "Optional file/directory ownership paths for action='register_agent' (checked for overlap conflicts against live sibling agents)"
        }),
    );
    props.insert(
        "handoff_summary".to_string(),
        json!({
            "type": "string",
            "description": "Optional handoff summary recorded when completing or cancelling an agent (action='complete_agent')"
        }),
    );
    props.insert(
        "status".to_string(),
        json!({
            "type": "string",
            "enum": AGENT_STATUS_ENUM,
            "description": "Target agent status for action='complete_agent' (default 'completed')"
        }),
    );
    props.insert(
        "transfer_temp_to_parent".to_string(),
        json!({
            "type": "boolean",
            "default": false,
            "description": "When action='complete_agent', transfer unpromoted temp memories to the parent agent"
        }),
    );
    props.insert(
        "promote_temp_ids".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_WORKSPACE_PINNED_IDS,
            "items": { "type": "string" },
            "description": "Optional list of temp memory IDs to promote into permanent memories during action='complete_agent'"
        }),
    );
    props.insert(
        "kind".to_string(),
        json!({
            "type": "string",
            "enum": BLACKBOARD_POST_KIND_ENUM,
            "default": "finding",
            "description": "Entry category: for action='post' use finding|task_claim|warning|artifact|question; for action='temp_write' use scratch|hypothesis|observation|constraint|checkpoint_note|partial_result"
        }),
    );
    props.insert(
        "visibility".to_string(),
        json!({
            "type": "string",
            "enum": TEMP_MEMORY_VISIBILITY_ENUM,
            "default": "subtree",
            "description": "Visibility scope for action='temp_write': private, subtree (default), or shared"
        }),
    );
    props.insert(
        "tags".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_BLACKBOARD_TAGS,
            "items": { "type": "string" },
            "description": "Optional list of tags for categorization and filtering (max 32 tags)"
        }),
    );
    props.insert(
        "ttl_minutes".to_string(),
        json!({
            "type": "integer",
            "minimum": MIN_TTL_MINUTES,
            "maximum": MAX_TTL_MINUTES,
            "default": DEFAULT_TTL_MINUTES,
            "description": "Optional lease time-to-live in minutes before automatic expiration (clamped to 1..=10080)"
        }),
    );
    props.insert(
        "temp_id".to_string(),
        json!({
            "type": "string",
            "description": "Temp memory ID (required for action='temp_promote'; optional filter for action='temp_clear')"
        }),
    );
    props.insert(
        "namespace".to_string(),
        json!({
            "type": "string",
            "description": "Optional target permanent memory namespace for action='temp_promote' (defaults to temp item's scope)"
        }),
    );
    props.insert(
        "memory_kind".to_string(),
        json!({
            "type": "string",
            "enum": MEMORY_KIND_ENUM,
            "description": "Optional permanent memory kind for action='temp_promote' (default 'project_fact')"
        }),
    );
    props.insert(
        "pinned".to_string(),
        json!({
            "type": "boolean",
            "description": "Optional pinned flag for the promoted permanent memory (action='temp_promote')"
        }),
    );
    props.insert(
        "importance".to_string(),
        json!({
            "type": "number",
            "minimum": 0.0,
            "maximum": 1.0,
            "description": "Optional importance score in [0.0, 1.0] for the promoted permanent memory (action='temp_promote')"
        }),
    );
    props.insert(
        "task_id".to_string(),
        json!({
            "type": "string",
            "description": "Optional task frame ID for 'temp_write', 'temp_clear', 'task_checkpoint', 'task_resume', or 'task_complete'"
        }),
    );
    props.insert(
        "parent_task_id".to_string(),
        json!({
            "type": "string",
            "description": "Optional explicit parent task ID for action='task_start'"
        }),
    );
    props.insert(
        "goal".to_string(),
        json!({
            "type": "string",
            "description": "Detailed task goal (required for action='task_start')"
        }),
    );
    props.insert(
        "steps".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_WORKSPACE_STEPS,
            "description": "Task step checklist for 'task_start' or 'task_checkpoint'; each item may be a string or { title, status?, owner_agent_id?, note? }"
        }),
    );
    props.insert(
        "priority".to_string(),
        json!({
            "type": "string",
            "enum": TASK_PRIORITY_ENUM,
            "description": "Task priority for 'task_start' or 'task_interrupt': normal, high, or urgent"
        }),
    );
    props.insert(
        "checkpoint_summary".to_string(),
        json!({
            "type": "string",
            "description": "Progress checkpoint saved on the task for 'task_checkpoint' or the suspended task during 'task_interrupt'"
        }),
    );
    props.insert(
        "pin_temp_memory_ids".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_WORKSPACE_PINNED_IDS,
            "items": { "type": "string" },
            "description": "Temp memory IDs to pin to the task for pullback restoration ('task_checkpoint' / 'task_interrupt')"
        }),
    );
    props.insert(
        "attach_subagent_ids".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_WORKSPACE_PINNED_IDS,
            "items": { "type": "string" },
            "description": "Subagent IDs to attach to the task ('task_checkpoint')"
        }),
    );
    props.insert(
        "new_title".to_string(),
        json!({
            "type": "string",
            "description": "Title of the new interrupting side-quest task (required for action='task_interrupt')"
        }),
    );
    props.insert(
        "new_goal".to_string(),
        json!({
            "type": "string",
            "description": "Goal of the new interrupting side-quest task (required for action='task_interrupt')"
        }),
    );
    props.insert(
        "new_steps".to_string(),
        json!({
            "type": "array",
            "maxItems": MAX_WORKSPACE_STEPS,
            "description": "Optional checklist for the interrupting task in action='task_interrupt' (array of strings or { title, status?, owner_agent_id?, note? } objects)"
        }),
    );
    props.insert(
        "interrupt_reason".to_string(),
        json!({
            "type": "string",
            "description": "Optional reason why the active task is being interrupted (action='task_interrupt')"
        }),
    );
    props.insert(
        "current_checkpoint_summary".to_string(),
        json!({
            "type": "string",
            "description": "Optional checkpoint saved onto any currently active task before resuming another task (action='task_resume')"
        }),
    );
    props.insert(
        "completion_summary".to_string(),
        json!({
            "type": "string",
            "description": "Optional completion summary recorded on the completed task (action='task_complete')"
        }),
    );
    props.insert(
        "auto_pullback".to_string(),
        json!({
            "type": "boolean",
            "default": true,
            "description": "When action='task_complete', automatically pull back the most recently suspended task (default true)"
        }),
    );
    props.insert(
        "clear_task_temp_memory".to_string(),
        json!({
            "type": "boolean",
            "default": false,
            "description": "When action='task_complete', discard unpromoted temp memories tied to the completed task (default false)"
        }),
    );

    Value::Object(props)
}

fn is_admin_only_tool(name: &str) -> bool {
    matches!(
        name,
        "panyaforge_token_manage"
            | "panyaforge_brain_exclude"
            | "panyaforge_brain_learn"
            | "panyaforge_brain_review"
            | "panyaforge_brain_backup"
            | "panyaforge_brain_ingest"
            | "panyaforge_brain_sync"
            | "panyaforge_brain_watch_sync"
            | "panyaforge_graph_build"
            | "panyaforge_rag_index"
    )
}

fn is_mutating_brain_tool(name: &str) -> bool {
    matches!(
        name,
        "panyaforge_brain_remember"
            | "panyaforge_brain_remember_batch"
            | "panyaforge_brain_update"
            | "panyaforge_brain_forget"
            | "panyaforge_blackboard_post"
            | "panyaforge_bridge_export_dataset"
            | "panyaforge_bridge_export_mcp_sft"
    )
}

fn is_known_brain_tool(name: &str) -> bool {
    matches!(
        name,
        "panyaforge_brain_remember"
            | "panyaforge_brain_remember_batch"
            | "panyaforge_brain_recall"
            | "panyaforge_brain_forget"
            | "panyaforge_brain_update"
            | "panyaforge_brain_ingest"
            | "panyaforge_brain_timeline"
            | "panyaforge_brain_overview"
            | "panyaforge_brain_conflicts"
            | "panyaforge_rag_index"
            | "panyaforge_rag_query"
            | "panyaforge_rag_pack"
            | "panyaforge_rag_similar"
            | "panyaforge_graph_build"
            | "panyaforge_graph_query"
            | "panyaforge_graph_neighbors"
            | "panyaforge_graph_path"
            | "panyaforge_graph_communities"
            | "panyaforge_graph_bridges"
            | "panyaforge_graph_time_travel"
            | "panyaforge_bridge_export_dataset"
            | "panyaforge_bridge_export_mcp_sft"
            | "panyaforge_bridge_eval"
            | "panyaforge_bridge_compare_modes"
            | "panyaforge_unified_search"
            | "panyaforge_brain_start"
            | "panyaforge_brain_learn"
            | "panyaforge_brain_review"
            | "panyaforge_brain_verify_quote"
            | "panyaforge_brain_exclude"
            | "panyaforge_token_manage"
            | "panyaforge_corpus_catalog"
            | "panyaforge_corpus_license_check"
            | "panyaforge_blackboard_post"
            | "panyaforge_blackboard_read"
            | "panyaforge_brain_watch_sync"
            | "panyaforge_brain_consolidate"
            | "panyaforge_brain_skills"
            | "panyaforge_rag_agentic"
            | "panyaforge_raptor_query"
            | "panyaforge_code_impact"
            | "panyaforge_explain_why"
            | "panyaforge_feedback_log"
            | "panyaforge_flywheel_run"
            | "panyaforge_run_benchmark"
            | "panyaforge_sync_bundle"
            | "panyaforge_budget_pack"
            | "panyaforge_verify_answer"
            | "panyaforge_hippo_graph"
            | "panyaforge_prospective_prefetch"
    )
}

fn normalized_action_arg(args: &Map<String, Value>, default_action: &str) -> Option<String> {
    match args.get("action") {
        None | Some(Value::Null) => Some(default_action.to_string()),
        Some(Value::String(s)) => {
            if s.contains('\0') {
                return None;
            }
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Some(default_action.to_string())
            } else {
                Some(trimmed.to_ascii_lowercase().replace('-', "_"))
            }
        }
        Some(_) => None,
    }
}

fn guest_admin_only_action_error(name: &str, args: &Map<String, Value>) -> Option<&'static str> {
    match name {
        "panyaforge_brain_consolidate" => match normalized_action_arg(args, "consolidate").as_deref() {
            Some("consolidate") => {
                Some("forbidden: admin-only tool cannot be called with a guest token")
            }
            Some("heal") => {
                let dry_run = args
                    .get("dry_run")
                    .and_then(Value::as_bool)
                    .unwrap_or(true);
                if !dry_run {
                    Some("forbidden: live self-heal (dry_run=false) cannot be called with a guest token")
                } else {
                    None
                }
            }
            _ => None,
        },
        "panyaforge_brain_skills" => match normalized_action_arg(args, "mine").as_deref() {
            Some("ingest_video") => Some(
                "forbidden: action 'ingest_video' on panyaforge_brain_skills requires master or local access",
            ),
            Some("approve") => Some(
                "forbidden: action 'approve' on panyaforge_brain_skills requires master or local access",
            ),
            Some("list") if args.get("include_drafts") == Some(&Value::Bool(true)) => Some(
                "forbidden: include_drafts=true on panyaforge_brain_skills requires master or local access",
            ),
            _ if args.get("save") == Some(&Value::Bool(true)) => {
                Some("forbidden: guest token cannot save mined skills (save: true is admin-only)")
            }
            _ => None,
        },
        "panyaforge_raptor_query" => {
            if normalized_action_arg(args, "query").as_deref() == Some("build") {
                Some("forbidden: admin-only action cannot be called with a guest token")
            } else {
                None
            }
        }
        "panyaforge_code_impact" => {
            if normalized_action_arg(args, "blast_radius").as_deref() == Some("build") {
                Some("forbidden: admin-only action cannot be called with a guest token")
            } else {
                None
            }
        }
        "panyaforge_flywheel_run" => match normalized_action_arg(args, "run").as_deref() {
            Some("run") => Some("forbidden: admin-only action cannot be called with a guest token"),
            Some("mine") => {
                let write_datasets = args.get("write_datasets") == Some(&Value::Bool(true));
                let dry_run = args.get("dry_run") == Some(&Value::Bool(true));
                if write_datasets && !dry_run {
                    Some("forbidden: admin-only action cannot be called with a guest token")
                } else {
                    None
                }
            }
            _ => None,
        },
        "panyaforge_run_benchmark" => {
            if normalized_action_arg(args, "latest").as_deref() == Some("run") {
                Some("forbidden: admin-only action cannot be called with a guest token")
            } else {
                None
            }
        }
        "panyaforge_hippo_graph" => match normalized_action_arg(args, "stats").as_deref() {
            Some("build") => Some(
                "forbidden: action 'build' on panyaforge_hippo_graph requires master or local access",
            ),
            Some("plasticity_train") => Some(
                "forbidden: action 'plasticity_train' on panyaforge_hippo_graph requires master or local access",
            ),
            Some("plasticity_reset") => Some(
                "forbidden: action 'plasticity_reset' on panyaforge_hippo_graph requires master or local access",
            ),
            _ => None,
        },
        _ => None,
    }
}

fn is_mutating_brain_action(name: &str, args: &Map<String, Value>) -> bool {
    match name {
        "panyaforge_brain_skills" => matches!(
            normalized_action_arg(args, "mine").as_deref(),
            Some("ingest_video" | "approve" | "report_outcome")
        ),
        "panyaforge_blackboard_read" => {
            normalized_action_arg(args, "read").as_deref() == Some("read")
                && args
                    .get("resolve_id")
                    .and_then(Value::as_str)
                    .is_some_and(|id| !id.contains('\0') && !id.trim().is_empty())
        }
        "panyaforge_feedback_log" => normalized_action_arg(args, "log").as_deref() == Some("log"),
        "panyaforge_sync_bundle" => matches!(
            normalized_action_arg(args, "export").as_deref(),
            Some("import" | "delta_import")
        ),
        _ => false,
    }
}

fn check_guest_tool_access(
    name: &str,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<(), String> {
    let AuthContext::Guest { scopes, .. } = auth else {
        return Ok(());
    };
    if let Some(admin_err) = guest_admin_only_action_error(name, args) {
        return Err(admin_err.to_string());
    }
    if !auth.can_write() && (is_mutating_brain_tool(name) || is_mutating_brain_action(name, args)) {
        return Err(
            "forbidden: read-only guest token cannot modify brain data".to_string(),
        );
    }
    crate::brain::tokens::narrow_scopes(None, Some(scopes)).map_err(|e| e.to_string())?;
    Ok(())
}

/// Dispatches an MCP `tools/call` invocation if `name` is one of the 50
/// Second Brain / Hybrid RAG / Agentic RAG / Deterministic Answer Verification /
/// Adaptive Context-Budget Packing / RAPTOR / GraphRAG / HippoRAG Dual-Graph /
/// Wave-2 Inhibitory PPR & Prospective Prefetch /
/// Code Impact / Decision Lineage (Explain-Why) / Retrieval Feedback & Flywheel /
/// Beyond-Paper Benchmark / Portable Sync Bundles / Bi-Temporal / Consolidation /
/// Skills / Governance / Blackboard / Watcher / Corpus / Unified Search / Bridge
/// tools, running with unrestricted local open authorization.
///
/// - Returns `None` when `name` is not handled by this module.
/// - Returns `Some(Ok(result))` formatted with standard MCP `content` + `structuredContent`.
/// - Returns `Some(Err(message))` on invalid arguments or runtime failures, with any
///   secret patterns automatically redacted from both responses and error messages.
pub fn try_handle_brain_tool(
    paths: &StorePaths,
    name: &str,
    args: &Map<String, Value>,
) -> Option<Result<Value, String>> {
    try_handle_brain_tool_scoped(paths, name, args, &AuthContext::LocalOpen)
}

/// Auth-aware scoped MCP `tools/call` dispatcher for all 50 Second Brain,
/// Hybrid RAG, Agentic RAG, Deterministic Answer Verification, Adaptive
/// Context-Budget Packing, Hierarchical RAPTOR, GraphRAG, HippoRAG Dual-Graph,
/// Evidence-Sufficiency Wave-2 Inhibitory PPR & Prospective Prefetch,
/// Code Impact, Decision Lineage (Explain-Why), Retrieval Feedback & Flywheel,
/// Beyond-Paper Benchmark, Signed Portable Sync Bundles, Bi-Temporal,
/// Consolidation, Procedural Skills, Governance, Blackboard, Live Vault Watcher,
/// Corpus Factory, Unified Search, and Bridge tools.
///
/// Enforces fail-closed guest token rules when `auth` is [`AuthContext::Guest`]:
/// - Rejects admin-only tools (`token_manage`, `exclude`, `learn`, `review`, `backup`,
///   `ingest`, `sync`, `watch_sync`, `graph_build`, `rag_index`) and admin-only actions
///   (such as `panyaforge_brain_consolidate` `action='consolidate'`).
/// - Rejects mutating tools for read-only guests (`!auth.can_write()`).
/// - Validates target namespaces on write operations and narrows all read operations
///   strictly to `auth.allowed_scopes()`.
pub fn try_handle_brain_tool_scoped(
    paths: &StorePaths,
    name: &str,
    args: &Map<String, Value>,
    auth: &crate::brain::tokens::AuthContext,
) -> Option<std::result::Result<Value, String>> {
    if matches!(auth, AuthContext::Guest { .. }) && is_admin_only_tool(name) {
        return Some(Err(
            "forbidden: admin-only tool cannot be called with a guest token".to_string(),
        ));
    }
    if !is_known_brain_tool(name) {
        return None;
    }
    if let Err(err) = check_guest_tool_access(name, args, auth) {
        return Some(Err(redact_tool_error(&err)));
    }

    let outcome = match name {
        "panyaforge_brain_remember" => handle_brain_remember(paths, args, auth),
        "panyaforge_brain_remember_batch" => handle_brain_remember_batch(paths, args, auth),
        "panyaforge_brain_recall" => handle_brain_recall(paths, args, auth),
        "panyaforge_brain_forget" => handle_brain_forget(paths, args, auth),
        "panyaforge_brain_update" => handle_brain_update(paths, args, auth),
        "panyaforge_brain_ingest" => handle_brain_ingest(paths, args),
        "panyaforge_brain_timeline" => handle_brain_timeline(paths, args, auth),
        "panyaforge_brain_overview" => handle_brain_overview(paths, auth),
        "panyaforge_brain_conflicts" => handle_brain_conflicts(paths, args, auth),
        "panyaforge_rag_index" => handle_rag_index(paths),
        "panyaforge_rag_query" => handle_rag_query(paths, args, auth),
        "panyaforge_rag_pack" => handle_rag_pack(paths, args, auth),
        "panyaforge_rag_similar" => handle_rag_similar(paths, args, auth),
        "panyaforge_graph_build" => handle_graph_build(paths),
        "panyaforge_graph_query" => handle_graph_query(paths, args, auth),
        "panyaforge_graph_neighbors" => handle_graph_neighbors(paths, args, auth),
        "panyaforge_graph_path" => handle_graph_path(paths, args, auth),
        "panyaforge_graph_communities" => handle_graph_communities(paths, args, auth),
        "panyaforge_graph_bridges" => handle_graph_bridges(paths, args, auth),
        "panyaforge_graph_time_travel" => handle_graph_time_travel(paths, args, auth),
        "panyaforge_bridge_export_dataset" => handle_bridge_export_dataset(paths, args, auth),
        "panyaforge_bridge_export_mcp_sft" => handle_bridge_export_mcp_sft(paths, args, auth),
        "panyaforge_bridge_eval" => handle_bridge_eval(paths, args, auth),
        "panyaforge_bridge_compare_modes" => handle_bridge_compare_modes(paths, args, auth),
        "panyaforge_unified_search" => handle_unified_search(paths, args, auth),
        "panyaforge_brain_start" => handle_brain_start(paths, args, auth),
        "panyaforge_brain_learn" => handle_brain_learn(paths, args),
        "panyaforge_brain_review" => handle_brain_review(paths, args),
        "panyaforge_brain_verify_quote" => handle_brain_verify_quote(paths, args, auth),
        "panyaforge_brain_exclude" => handle_brain_exclude(paths, args),
        "panyaforge_token_manage" => handle_token_manage(paths, args),
        "panyaforge_corpus_catalog" => handle_corpus_catalog(args),
        "panyaforge_corpus_license_check" => handle_corpus_license_check(args),
        "panyaforge_blackboard_post" => handle_blackboard_post(paths, args, auth),
        "panyaforge_blackboard_read" => handle_blackboard_read(paths, args, auth),
        "panyaforge_brain_watch_sync" => handle_brain_watch_sync(paths, args),
        "panyaforge_brain_consolidate" => handle_brain_consolidate(paths, args, auth),
        "panyaforge_brain_skills" => handle_brain_skills(paths, args, auth),
        "panyaforge_rag_agentic" => handle_rag_agentic(paths, args, auth),
        "panyaforge_raptor_query" => handle_raptor_query(paths, args, auth),
        "panyaforge_code_impact" => handle_code_impact(paths, args, auth),
        "panyaforge_explain_why" => handle_explain_why(paths, args, auth),
        "panyaforge_feedback_log" => handle_feedback_log(paths, args, auth),
        "panyaforge_flywheel_run" => handle_flywheel_run(paths, args, auth),
        "panyaforge_run_benchmark" => handle_run_benchmark(paths, args, auth),
        "panyaforge_sync_bundle" => handle_sync_bundle(paths, args, auth),
        "panyaforge_budget_pack" => handle_budget_pack(paths, args, auth),
        "panyaforge_verify_answer" => handle_verify_answer(paths, args, auth),
        "panyaforge_hippo_graph" => handle_hippo_graph(paths, args, auth),
        "panyaforge_prospective_prefetch" => handle_prospective_prefetch(paths, args, auth),
        _ => return None,
    };

    Some(outcome.map_err(|err| redact_tool_error(&err)))
}

// ============================================================================
// Tool Handlers
// ============================================================================

fn parse_idea_status_strict(raw: &str) -> Result<IdeaStatus, String> {
    IdeaStatus::parse_loose(raw).ok_or_else(|| {
        format!(
            "unknown idea_status '{}'; valid values: hypothesis, exploring, benchmarked, proven, falsified, evolved",
            crate::redact::redact(raw.trim())
        )
    })
}

fn parse_optional_concept_edges(
    args: &Map<String, Value>,
) -> Result<Option<Vec<ConceptEdge>>, String> {
    match args.get("concept_edges") {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            if items.len() > 32 {
                return Err(format!(
                    "argument 'concept_edges' exceeds maximum of 32 items (got {})",
                    items.len()
                ));
            }
            let mut edges = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let Some(obj) = item.as_object() else {
                    return Err(format!("argument 'concept_edges[{idx}]' must be an object"));
                };
                let target_id = require_non_empty_string(obj, "target_id")
                    .map_err(|e| format!("concept_edges[{idx}]: {e}"))?
                    .to_string();
                let kind_raw = require_non_empty_string(obj, "kind")
                    .map_err(|e| format!("concept_edges[{idx}]: {e}"))?;
                let kind = ConceptEdgeKind::parse_loose(kind_raw).ok_or_else(|| {
                    format!(
                        "concept_edges[{idx}]: unknown kind '{}'; valid values: refines, falsifies, analogous_to, benchmarked_against",
                        crate::redact::redact(kind_raw.trim())
                    )
                })?;
                let note = optional_string(obj, "note")
                    .map_err(|e| format!("concept_edges[{idx}]: {e}"))?
                    .map(str::to_string);
                edges.push(ConceptEdge {
                    target_id,
                    kind,
                    note,
                });
            }
            Ok(Some(edges))
        }
        Some(_) => Err("argument 'concept_edges' must be an array of edge objects".to_string()),
    }
}

fn parse_remember_request(args: &Map<String, Value>) -> Result<RememberRequest, String> {
    let content = require_non_empty_string(args, "content")?.to_string();
    let title = optional_string(args, "title")?.map(str::to_string);
    let kind = match optional_string(args, "kind")? {
        Some(raw) => Some(parse_memory_kind(raw)?),
        None => None,
    };
    let namespace = optional_string(args, "namespace")?.map(str::to_string);
    let tags = optional_string_vec(args, "tags")?;
    let source_agent = optional_string(args, "source_agent")?.map(str::to_string);
    let source_ref = optional_string(args, "source_ref")?.map(str::to_string);
    let importance = optional_f32_clamped(args, "importance", 0.0, 1.0)?;
    let pinned = optional_bool(args, "pinned", false)?;
    let ttl_days = optional_positive_u32_clamped(args, "ttl_days", MAX_TTL_DAYS)?;
    let supersedes = optional_string(args, "supersedes")?.map(str::to_string);
    let metadata = optional_string_map(args, "metadata")?;
    let idea_status = match optional_string(args, "idea_status")? {
        Some(raw) => Some(parse_idea_status_strict(raw)?),
        None => None,
    };
    let derived_from = optional_string_vec(args, "derived_from")?;
    let falsified_reason = optional_string(args, "falsified_reason")?.map(str::to_string);
    let benchmark_delta = optional_string(args, "benchmark_delta")?.map(str::to_string);
    let concept_edges = parse_optional_concept_edges(args)?.unwrap_or_default();
    let surprise_gate = optional_bool(args, "surprise_gate", false)?;
    let valid_from = optional_string(args, "valid_from")?.map(str::to_string);
    if let Some(ref ts) = valid_from {
        check_max_chars(ts, "valid_from", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }
    let valid_until = optional_string(args, "valid_until")?.map(str::to_string);
    if let Some(ref ts) = valid_until {
        check_max_chars(ts, "valid_until", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }

    Ok(RememberRequest {
        content,
        title,
        kind,
        namespace,
        tags,
        source_agent,
        source_ref,
        importance,
        pinned,
        ttl_days,
        supersedes,
        metadata,
        idea_status,
        derived_from,
        falsified_reason,
        benchmark_delta,
        concept_edges,
        surprise_gate,
        valid_from,
        valid_until,
    })
}

fn collect_memory_chunk_ids(paths: &StorePaths, memory_id: &str) -> Vec<String> {
    let bare_id = memory_id.trim();
    if bare_id.is_empty() {
        return Vec::new();
    }
    let doc_id = format!("memdoc:{bare_id}");
    let mut ids = Vec::new();

    if let Some(item) = crate::brain::memory::load_all_memories(paths)
        .ok()
        .and_then(|items| items.into_iter().find(|m| m.id == bare_id))
    {
        ids.push(crate::brain::chunker::chunk_memory(&item).id);
    }

    if let Ok(chunks) = crate::brain::ingest::load_chunks(paths) {
        for chunk in chunks {
            let matches_doc = chunk.doc_id == doc_id
                || (chunk.kind == BrainDocKind::Memory && chunk.doc_id == bare_id);
            if matches_doc && !ids.contains(&chunk.id) {
                ids.push(chunk.id);
            }
        }
    }

    ids
}

fn validate_guest_write_namespace(
    namespace: Option<&str>,
    auth: &AuthContext,
    context_label: &str,
) -> Result<(), String> {
    if !matches!(auth, AuthContext::Guest { .. }) {
        return Ok(());
    }
    let Some(ns) = namespace.map(str::trim).filter(|s| !s.is_empty()) else {
        return Err(format!(
            "forbidden: guest token must specify an allowed 'namespace' for {context_label}"
        ));
    };
    if !auth.can_access_scope(ns) {
        return Err(format!(
            "forbidden: namespace '{}' is outside allowed token scopes",
            crate::redact::redact(ns)
        ));
    }
    Ok(())
}

fn load_graph_snapshot_in_memory(
    paths: &StorePaths,
) -> Result<(KnowledgeGraphSnapshot, Vec<BrainChunk>), String> {
    let chunks = crate::brain::ingest::load_chunks(paths)
        .map_err(|e| format!("failed to load corpus chunks: {e}"))?;
    let snapshot = match crate::graphrag::graph::load_graph(paths)
        .map_err(|e| format!("failed to load knowledge graph: {e}"))?
    {
        Some(existing) => existing,
        None => {
            let docs = crate::brain::ingest::load_documents(paths)
                .map_err(|e| format!("failed to load brain documents: {e}"))?;
            let mut built = crate::graphrag::graph::build_graph_snapshot(&docs, &chunks);
            let _ = crate::graphrag::community::build_hierarchical_communities(
                &mut built,
                READ_ONLY_COMMUNITY_ITERATIONS,
            );
            built
        }
    };
    Ok((snapshot, chunks))
}

fn load_scoped_graph_for_auth(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<KnowledgeGraphSnapshot, String> {
    let Some(scopes) = allowed_scopes else {
        return crate::graphrag::load_or_build_graph(paths)
            .map_err(|e| format!("failed to load knowledge graph: {e}"));
    };
    crate::brain::tokens::narrow_scopes(None, Some(scopes))
        .map_err(|e| format!("failed to load knowledge graph: {e}"))?;
    let (snapshot, chunks) = load_graph_snapshot_in_memory(paths)?;
    Ok(crate::graphrag::search::filter_snapshot_by_scopes(
        &snapshot, &chunks, scopes,
    ))
}

fn query_rag_scoped_in_memory(
    paths: &StorePaths,
    req: &RagQueryRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<RagQueryResponse, String> {
    crate::brain::tokens::narrow_scopes(req.namespace.as_deref(), allowed_scopes)
        .map_err(|e| format!("rag query failed: {e}"))?;
    let chunks = crate::brain::ingest::load_chunks(paths)
        .map_err(|e| format!("rag query failed: {e}"))?;
    let has_accessible = match allowed_scopes {
        Some(scopes) => chunks
            .iter()
            .any(|chunk| crate::rag::retriever::chunk_allowed_in_scopes(chunk, scopes)),
        None => !chunks.is_empty(),
    };
    if chunks.is_empty() || !has_accessible {
        let bm25 = crate::rag::bm25::Bm25Index::default();
        let vectors = crate::rag::vector::VectorIndex::default();
        return crate::rag::retriever::retrieve_scoped(req, &chunks, &bm25, &vectors, allowed_scopes)
            .map_err(|e| format!("rag query failed: {e}"));
    }
    let bm25 = match crate::rag::bm25::Bm25Index::load(paths)
        .map_err(|e| format!("rag query failed: {e}"))?
    {
        Some(idx) if idx.doc_count() > 0 => idx,
        _ => crate::rag::bm25::Bm25Index::build(&chunks),
    };
    let vectors = match crate::rag::vector::VectorIndex::load(paths)
        .map_err(|e| format!("rag query failed: {e}"))?
    {
        Some(idx) if !idx.is_empty() => idx,
        Some(idx) if idx.is_openai_compat() => idx,
        _ => crate::rag::vector::VectorIndex::build_local(&chunks, READ_ONLY_LOCAL_EMBEDDING_DIM),
    };
    let query_vec =
        crate::rag::vector::resolve_query_vector(paths, &vectors, &req.query, req.mode)
            .map_err(|e| format!("rag query failed: {e}"))?;
    crate::rag::retriever::retrieve_scoped_with_query_vector(
        req,
        &chunks,
        &bm25,
        &vectors,
        query_vec.as_deref(),
        allowed_scopes,
    )
    .map_err(|e| format!("rag query failed: {e}"))
}

fn similar_chunks_scoped_in_memory(
    paths: &StorePaths,
    chunk_id: &str,
    top_k: usize,
    min_similarity: f64,
    scopes: &[String],
) -> Result<Vec<RagHit>, String> {
    crate::brain::tokens::narrow_scopes(None, Some(scopes))
        .map_err(|e| format!("rag similar failed: {e}"))?;
    let chunks = crate::brain::ingest::load_chunks(paths)
        .map_err(|e| format!("rag similar failed: {e}"))?;
    let source_chunk = chunks.iter().find(|chunk| chunk.id == chunk_id);
    let Some(source) = source_chunk else {
        return Err(format!(
            "chunk '{}' is not accessible in allowed token scopes",
            crate::redact::redact(chunk_id)
        ));
    };
    if !crate::rag::retriever::chunk_allowed_in_scopes(source, scopes)
        || crate::rag::retriever::is_quarantined_skill_chunk(source)
    {
        return Err(format!(
            "chunk '{}' is not accessible in allowed token scopes",
            crate::redact::redact(chunk_id)
        ));
    }
    let vectors = match crate::rag::vector::VectorIndex::load(paths)
        .map_err(|e| format!("rag similar failed: {e}"))?
    {
        Some(idx) if !idx.is_empty() => {
            if idx.vector_for(chunk_id).is_none() {
                return Ok(Vec::new());
            }
            idx
        }
        Some(idx) if idx.is_openai_compat() => return Ok(Vec::new()),
        _ => crate::rag::vector::VectorIndex::build_local(&chunks, READ_ONLY_LOCAL_EMBEDDING_DIM),
    };
    let effective_top_k = top_k.clamp(MIN_TOP_K, MAX_TOP_K);
    let search_k = vectors.len().max(effective_top_k);
    let matches = vectors.similar_chunks(chunk_id, search_k, min_similarity);
    if matches.is_empty() {
        return Ok(Vec::new());
    }
    let mut chunks_by_id: HashMap<String, BrainChunk> = chunks
        .into_iter()
        .filter(|chunk| {
            !crate::rag::retriever::is_quarantined_skill_chunk(chunk)
                && crate::rag::retriever::chunk_allowed_in_scopes(chunk, scopes)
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

fn generate_scoped_self_eval_cases(
    paths: &StorePaths,
    allowed_scopes: &[String],
    max_cases: usize,
) -> Result<Vec<RagEvalCase>, String> {
    let chunks = crate::brain::ingest::load_chunks(paths)
        .map_err(|e| format!("failed to load scoped chunks for self-eval: {e}"))?;
    let mut seen_docs = HashSet::new();
    let mut cases = Vec::new();
    for chunk in chunks {
        if !crate::rag::retriever::chunk_allowed_in_scopes(&chunk, allowed_scopes) {
            continue;
        }
        if !seen_docs.insert(chunk.doc_id.clone()) {
            continue;
        }
        let title = chunk.doc_title.trim();
        let query = if !title.is_empty() {
            title.to_string()
        } else {
            chunk
                .text
                .split_whitespace()
                .take(8)
                .collect::<Vec<_>>()
                .join(" ")
        };
        if query.trim().is_empty() {
            continue;
        }
        let keywords: Vec<String> = crate::rag::tokenizer::tokenize(&query)
            .into_iter()
            .take(6)
            .collect();
        cases.push(RagEvalCase {
            query,
            expected_doc_ids: vec![chunk.doc_id],
            expected_keywords: keywords,
            reference_answer: None,
            candidate_answer: None,
        });
        if cases.len() >= max_cases {
            break;
        }
    }
    Ok(cases)
}

const ALL_EVAL_MODES: [RetrievalMode; 6] = [
    RetrievalMode::Bm25,
    RetrievalMode::Vector,
    RetrievalMode::Hybrid,
    RetrievalMode::GraphLocal,
    RetrievalMode::GraphGlobal,
    RetrievalMode::GraphHybrid,
];

fn compare_retrieval_modes_scoped(
    paths: &StorePaths,
    cases: &[RagEvalCase],
    top_k: usize,
    allowed_scopes: &[String],
) -> Result<(Value, RagEvalReport), String> {
    let mut ranked: Vec<(usize, f64, RagEvalReport)> = Vec::with_capacity(ALL_EVAL_MODES.len());
    for (order, mode) in ALL_EVAL_MODES.into_iter().enumerate() {
        let report = crate::bridge::eval::evaluate_rag_cases_scoped(
            paths,
            cases,
            mode,
            top_k,
            Some(allowed_scopes),
        )
        .map_err(|e| format!("bridge compare modes failed: {e}"))?;
        let raw_score = 0.35 * report.mean_ndcg_at_k
            + 0.25 * report.mean_mrr
            + 0.20 * report.mean_recall_at_k
            + 0.20 * report.mean_faithfulness;
        let composite_score = if raw_score.is_finite() {
            raw_score.clamp(0.0, 1.0)
        } else {
            0.0
        };
        ranked.push((order, composite_score, report));
    }

    ranked.sort_by(|a, b| b.1.total_cmp(&a.1).then_with(|| a.0.cmp(&b.0)));

    let best_report = ranked[0].2.clone();
    let best_mode = best_report.mode.as_str();

    let modes_json: Vec<Value> = ranked
        .into_iter()
        .map(|(_, composite_score, report)| {
            json!({
                "mode": report.mode.as_str(),
                "composite_score": composite_score,
                "mean_recall_at_k": report.mean_recall_at_k,
                "mean_precision_at_k": report.mean_precision_at_k,
                "mean_mrr": report.mean_mrr,
                "mean_ndcg_at_k": report.mean_ndcg_at_k,
                "mean_faithfulness": report.mean_faithfulness,
                "mean_citation_accuracy": report.mean_citation_accuracy,
                "mean_graph_entity_coverage": report.mean_graph_entity_coverage,
            })
        })
        .collect();

    let comparison = json!({
        "top_k": top_k,
        "total_cases": cases.len(),
        "best_mode": best_mode,
        "modes": modes_json,
    });

    Ok((comparison, best_report))
}

fn handle_brain_remember(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let req = parse_remember_request(args)?;
    validate_guest_write_namespace(req.namespace.as_deref(), auth, "remember")?;
    let use_surprise_gate = req.surprise_gate;
    if use_surprise_gate {
        let result = crate::brain::memory::remember_with_surprise_gate(
            paths,
            req,
            &crate::brain::memory::SurpriseGateConfig::default(),
        )
            .map_err(|e| format!("remember failed: {e}"))?;
        let item = result.memory;
        let synced_chunk = crate::brain::ingest::sync_memory_to_corpus(paths, &item).ok();
        let corpus_synced = synced_chunk.is_some();
        let rag_upserted = if crate::rag::bm25::bm25_index_path(paths).is_file() {
            let chunk = synced_chunk.unwrap_or_else(|| crate::brain::chunker::chunk_memory(&item));
            crate::rag::upsert_chunks_into_indexes(paths, &[chunk]).is_ok()
        } else {
            false
        };
        return tool_structured_result(json!({
            "saved": true,
            "corpus_synced": corpus_synced,
            "rag_upserted": rag_upserted,
            "surprise_action": result.action,
            "surprise_assessment": result.assessment,
            "salience_boost_applied": result.salience_boost_applied,
            "memory": item,
        }));
    }
    let item = crate::brain::remember(paths, req).map_err(|e| format!("remember failed: {e}"))?;
    let synced_chunk = crate::brain::ingest::sync_memory_to_corpus(paths, &item).ok();
    let corpus_synced = synced_chunk.is_some();
    let rag_upserted = if crate::rag::bm25::bm25_index_path(paths).is_file() {
        let chunk = synced_chunk.unwrap_or_else(|| crate::brain::chunker::chunk_memory(&item));
        crate::rag::upsert_chunks_into_indexes(paths, &[chunk]).is_ok()
    } else {
        false
    };
    tool_structured_result(json!({
        "saved": true,
        "corpus_synced": corpus_synced,
        "rag_upserted": rag_upserted,
        "memory": item,
    }))
}

fn handle_brain_remember_batch(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let raw_items = match args.get("items") {
        Some(Value::Array(items)) => items,
        None | Some(Value::Null) => return Err("missing required argument: items".to_string()),
        Some(_) => return Err("argument 'items' must be an array of memory objects".to_string()),
    };

    if raw_items.is_empty() {
        return Err("argument 'items' must contain at least 1 memory item".to_string());
    }
    if raw_items.len() > MAX_REMEMBER_BATCH_ITEMS {
        return Err(format!(
            "argument 'items' exceeds maximum batch size of {MAX_REMEMBER_BATCH_ITEMS} (got {})",
            raw_items.len()
        ));
    }

    let mut reqs = Vec::with_capacity(raw_items.len());
    for (idx, item) in raw_items.iter().enumerate() {
        let Some(obj) = item.as_object() else {
            return Err(format!("argument 'items[{idx}]' must be a JSON object"));
        };
        let req = parse_remember_request(obj)
            .map_err(|e| format!("invalid memory item at items[{idx}]: {e}"))?;
        validate_guest_write_namespace(
            req.namespace.as_deref(),
            auth,
            &format!("items[{idx}]"),
        )?;
        reqs.push(req);
    }

    let memories = crate::brain::memory::remember_many(paths, reqs)
        .map_err(|e| format!("remember batch failed: {e}"))?;
    tool_structured_result(json!({
        "saved": true,
        "count": memories.len(),
        "memories": memories,
    }))
}

fn handle_brain_recall(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query_text = optional_string(args, "query")?.unwrap_or("").to_string();
    let namespace = optional_string(args, "namespace")?.map(str::to_string);
    let kind = match optional_string(args, "kind")? {
        Some(raw) => Some(parse_memory_kind(raw)?),
        None => None,
    };
    let tags = optional_string_vec(args, "tags")?;
    let source_agent = optional_string(args, "source_agent")?.map(str::to_string);
    let pinned_only = optional_bool(args, "pinned_only", false)?;
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let include_expired = optional_bool(args, "include_expired", false)?;
    let as_of = optional_string(args, "as_of")?.map(str::to_string);
    if let Some(ref ts) = as_of {
        check_max_chars(ts, "as_of", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }

    let query = RecallQuery {
        query: query_text,
        namespace,
        kind,
        tags,
        source_agent,
        pinned_only,
        top_k,
        include_expired,
        as_of,
    };

    let hits = crate::brain::memory::recall_scoped(paths, &query, auth.allowed_scopes())
        .map_err(|e| format!("recall failed: {e}"))?;
    let dead_end_warnings = if !query.query.trim().is_empty() {
        crate::graphrag::find_falsified_dead_ends_scoped(
            paths,
            &query.query,
            query.namespace.as_deref(),
            5,
            auth.allowed_scopes(),
        )
        .unwrap_or_default()
    } else {
        Vec::new()
    };
    let stale_derived_warnings = crate::brain::memory::detect_stale_derived_memories_scoped(
        paths,
        query.namespace.as_deref(),
        auth.allowed_scopes(),
    )
    .unwrap_or_default();
    let calibration = if !query.query.trim().is_empty() {
        let projected: Vec<crate::brain::types::RagHit> = hits
            .iter()
            .enumerate()
            .map(|(idx, hit)| {
                let norm_score = hit.score.clamp(0.0, 1.0);
                let bm25 = if hit.matched_terms.is_empty() {
                    0.0
                } else {
                    norm_score
                };
                crate::brain::types::RagHit {
                    rank: idx + 1,
                    chunk: crate::brain::chunker::chunk_memory(&hit.item),
                    score: norm_score,
                    bm25_score: bm25,
                    vector_score: 0.0,
                    graph_score: 0.0,
                    citation_id: format!("[{}]", idx + 1),
                    matched_terms: hit.matched_terms.clone(),
                }
            })
            .collect();
        Some(crate::rag::calibrate_retrieval_evidence(
            &query.query,
            &projected,
        ))
    } else {
        None
    };
    tool_structured_result(json!({
        "query": query.query,
        "top_k": top_k,
        "total_hits": hits.len(),
        "hits": hits,
        "dead_end_warnings": dead_end_warnings,
        "stale_derived_warnings": stale_derived_warnings,
        "calibration": calibration,
    }))
}

fn handle_brain_forget(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let id = require_non_empty_string(args, "id")?;
    let cascade_quarantine = optional_bool(args, "cascade_quarantine", false)?;
    if matches!(auth, AuthContext::Guest { .. }) {
        let items = crate::brain::memory::load_all_memories(paths)
            .map_err(|e| format!("forget scope check failed: {e}"))?;
        if let Some(existing) = items.into_iter().find(|m| m.id == id) {
            if !auth.can_access_scope(&existing.namespace) {
                return Err(format!(
                    "forbidden: memory '{}' in namespace '{}' is outside allowed token scopes",
                    crate::redact::redact(id),
                    crate::redact::redact(&existing.namespace)
                ));
            }
        }
    }
    let chunk_ids = collect_memory_chunk_ids(paths, id);
    let report = crate::brain::forget_with_correlation_audit(paths, id, cascade_quarantine)
        .map_err(|e| format!("forget failed: {e}"))?;
    let mut corpus_removed = false;
    let mut rag_removed = false;
    if report.deleted {
        corpus_removed =
            crate::brain::ingest::remove_memory_from_corpus(paths, id).unwrap_or(false);
        for chunk_id in chunk_ids {
            if crate::rag::remove_chunk_from_indexes(paths, &chunk_id).unwrap_or(false) {
                rag_removed = true;
            }
        }
        if cascade_quarantine {
            for cand in &report.correlated_leak_candidates {
                if !cand.quarantined {
                    continue;
                }
                let q_chunk_ids = collect_memory_chunk_ids(paths, &cand.memory_id);
                if crate::brain::ingest::remove_memory_from_corpus(paths, &cand.memory_id)
                    .unwrap_or(false)
                {
                    corpus_removed = true;
                }
                for chunk_id in q_chunk_ids {
                    if crate::rag::remove_chunk_from_indexes(paths, &chunk_id).unwrap_or(false) {
                        rag_removed = true;
                    }
                }
            }
        }
    }
    tool_structured_result(json!({
        "id": id,
        "deleted": report.deleted,
        "corpus_removed": corpus_removed,
        "rag_removed": rag_removed,
        "cascade_quarantine": report.cascade_quarantine,
        "quarantined_count": report.quarantined_count,
        "correlated_leak_candidates": report.correlated_leak_candidates,
    }))
}

fn handle_brain_update(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let id = require_non_empty_string(args, "id")?;

    let content = match args.get("content") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            reject_nul_bytes(s, "content")?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                return Err("argument 'content' must not be empty".to_string());
            }
            Some(trimmed.to_string())
        }
        Some(_) => return Err("argument 'content' must be a string".to_string()),
    };

    let title = match args.get("title") {
        None | Some(Value::Null) => None,
        Some(Value::String(s)) => {
            reject_nul_bytes(s, "title")?;
            Some(s.trim().to_string())
        }
        Some(_) => return Err("argument 'title' must be a string".to_string()),
    };

    let kind = match optional_string(args, "kind")? {
        Some(raw) => Some(parse_memory_kind(raw)?),
        None => None,
    };

    let namespace = optional_string(args, "namespace")?.map(str::to_string);

    let tags = match args.get("tags") {
        None | Some(Value::Null) => None,
        Some(Value::Array(_)) => Some(optional_string_vec(args, "tags")?),
        Some(_) => return Err("argument 'tags' must be an array of strings".to_string()),
    };

    let importance = optional_f32_clamped(args, "importance", 0.0, 1.0)?;

    let pinned = match args.get("pinned") {
        None | Some(Value::Null) => None,
        Some(Value::Bool(b)) => Some(*b),
        Some(_) => return Err("argument 'pinned' must be a boolean".to_string()),
    };

    let idea_status = match optional_string(args, "idea_status")? {
        Some(raw) => Some(parse_idea_status_strict(raw)?),
        None => None,
    };

    let derived_from = match args.get("derived_from") {
        None | Some(Value::Null) => None,
        Some(Value::Array(_)) => Some(optional_string_vec(args, "derived_from")?),
        Some(_) => return Err("argument 'derived_from' must be an array of strings".to_string()),
    };

    let falsified_reason = optional_string(args, "falsified_reason")?.map(str::to_string);
    let benchmark_delta = optional_string(args, "benchmark_delta")?.map(str::to_string);
    let concept_edges = parse_optional_concept_edges(args)?;
    let repair = optional_bool(args, "repair", false)?;
    let source_agent = optional_string(args, "source_agent")?.map(str::to_string);
    let valid_from = optional_string(args, "valid_from")?.map(str::to_string);
    if let Some(ref ts) = valid_from {
        check_max_chars(ts, "valid_from", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }
    let valid_until = optional_string(args, "valid_until")?.map(str::to_string);
    if let Some(ref ts) = valid_until {
        check_max_chars(ts, "valid_until", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }

    if matches!(auth, AuthContext::Guest { .. }) {
        if let Some(ref target_ns) = namespace {
            validate_guest_write_namespace(Some(target_ns.as_str()), auth, "update")?;
        }
        let items = crate::brain::memory::load_all_memories(paths)
            .map_err(|e| format!("update scope check failed: {e}"))?;
        if let Some(existing) = items.into_iter().find(|m| m.id == id) {
            if !auth.can_access_scope(&existing.namespace) {
                return Err(format!(
                    "forbidden: memory '{}' in namespace '{}' is outside allowed token scopes",
                    crate::redact::redact(id),
                    crate::redact::redact(&existing.namespace)
                ));
            }
        }
    }

    let old_chunk_ids = collect_memory_chunk_ids(paths, id);

    let has_non_repair_patch = title.is_some()
        || kind.is_some()
        || namespace.is_some()
        || tags.is_some()
        || importance.is_some()
        || pinned.is_some()
        || idea_status.is_some()
        || derived_from.is_some()
        || falsified_reason.is_some()
        || benchmark_delta.is_some()
        || concept_edges.is_some()
        || valid_from.is_some()
        || valid_until.is_some();

    let updated = if repair && !has_non_repair_patch {
        crate::brain::memory::repair_derived_memory(
            paths,
            id,
            content.as_deref(),
            source_agent.as_deref(),
        )
        .map_err(|e| format!("repair memory failed: {e}"))?
    } else {
        let patch = crate::brain::memory::UpdateMemoryRequest {
            content,
            title,
            kind,
            namespace,
            tags,
            importance,
            pinned,
            idea_status,
            derived_from,
            falsified_reason,
            benchmark_delta,
            concept_edges,
            valid_from,
            valid_until,
        };
        let patched = crate::brain::memory::update_memory(paths, id, patch)
            .map_err(|e| format!("update memory failed: {e}"))?;
        if repair && patched.is_some() {
            crate::brain::memory::repair_derived_memory(paths, id, None, source_agent.as_deref())
                .map_err(|e| format!("repair memory failed: {e}"))?
        } else {
            patched
        }
    };

    let Some(item) = updated else {
        return tool_structured_result(json!({
            "id": id,
            "updated": false,
            "repaired": false,
            "corpus_synced": false,
            "rag_upserted": false,
            "memory": Value::Null,
        }));
    };

    let synced_chunk = crate::brain::ingest::sync_memory_to_corpus(paths, &item).ok();
    let corpus_synced = synced_chunk.is_some();
    let rag_upserted = if crate::rag::bm25::bm25_index_path(paths).is_file() {
        let chunk = synced_chunk.unwrap_or_else(|| crate::brain::chunker::chunk_memory(&item));
        for old_id in old_chunk_ids {
            if old_id != chunk.id {
                let _ = crate::rag::remove_chunk_from_indexes(paths, &old_id);
            }
        }
        crate::rag::upsert_chunks_into_indexes(paths, &[chunk]).is_ok()
    } else {
        false
    };

    tool_structured_result(json!({
        "id": item.id,
        "updated": true,
        "repaired": repair,
        "corpus_synced": corpus_synced,
        "rag_upserted": rag_upserted,
        "memory": item,
    }))
}

fn handle_brain_ingest(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let namespace = optional_string(args, "namespace")?
        .unwrap_or("default")
        .to_string();
    let include_sessions = optional_bool(args, "include_sessions", true)?;
    let include_memories = optional_bool(args, "include_memories", true)?;
    let include_ocr_asr = optional_bool(args, "include_ocr_asr", true)?;
    let ingest_paths = optional_string_vec_capped(args, "paths", MAX_INGEST_PATHS)?;
    let max_files = optional_usize_clamped(
        args,
        "max_files",
        DEFAULT_INGEST_MAX_FILES,
        1,
        MAX_INGEST_MAX_FILES,
    )?;
    let max_file_bytes = optional_u64_clamped(
        args,
        "max_file_bytes",
        DEFAULT_INGEST_FILE_BYTES,
        MIN_INGEST_FILE_BYTES,
        MAX_INGEST_FILE_BYTES,
    )?;
    let redact_pii = optional_bool(args, "redact_pii", true)?;
    let force_reindex = optional_bool(args, "force_reindex", false)?;
    let auto_index_rag = optional_bool(args, "auto_index_rag", true)?;
    let auto_build_graph = optional_bool(args, "auto_build_graph", true)?;

    let cfg = BrainIngestConfig {
        namespace,
        include_sessions,
        include_memories,
        include_ocr_asr,
        paths: ingest_paths,
        max_files,
        max_file_bytes,
        redact_pii,
        force_reindex,
    };

    let ingest_report =
        crate::brain::ingest_brain(paths, &cfg).map_err(|e| format!("brain ingest failed: {e}"))?;

    let rag_index = if auto_index_rag {
        Some(
            crate::rag::index_brain(paths)
                .map_err(|e| format!("auto RAG indexing failed after ingest: {e}"))?,
        )
    } else {
        None
    };

    let graph_build = if auto_build_graph {
        Some(
            crate::graphrag::build_graph_from_brain(paths)
                .map_err(|e| format!("auto Knowledge Graph build failed after ingest: {e}"))?,
        )
    } else {
        None
    };

    tool_structured_result(json!({
        "ingest": ingest_report,
        "auto_index_rag": auto_index_rag,
        "auto_build_graph": auto_build_graph,
        "rag_index": rag_index,
        "graph_build": graph_build,
    }))
}

fn handle_brain_timeline(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let namespace = optional_string(args, "namespace")?;
    let limit = optional_usize_clamped(args, "limit", DEFAULT_TIMELINE_LIMIT, 1, MAX_TIMELINE_LIMIT)?;

    let entries = if let Some(allowed) = auth.allowed_scopes() {
        let narrowed = crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("timeline failed: {e}"))?
            .unwrap_or_default();
        let mut seen_scopes = HashSet::new();
        let mut seen_entries = HashSet::new();
        let mut combined = Vec::new();
        for scope in narrowed {
            if !seen_scopes.insert(scope.to_ascii_lowercase()) {
                continue;
            }
            let batch = crate::brain::build_timeline(paths, Some(&scope), limit)
                .map_err(|e| format!("timeline failed: {e}"))?;
            for entry in batch {
                if seen_entries.insert((entry.entry_type.clone(), entry.id.clone())) {
                    combined.push(entry);
                }
            }
        }
        combined.sort_by(|a, b| {
            b.timestamp
                .cmp(&a.timestamp)
                .then_with(|| a.id.cmp(&b.id))
        });
        combined.truncate(limit);
        combined
    } else {
        crate::brain::build_timeline(paths, namespace, limit)
            .map_err(|e| format!("timeline failed: {e}"))?
    };

    tool_structured_result(json!({
        "namespace": namespace,
        "limit": limit,
        "count": entries.len(),
        "entries": entries,
    }))
}

fn handle_brain_overview(paths: &StorePaths, auth: &AuthContext) -> Result<Value, String> {
    let overview = crate::brain::brain_overview_scoped(paths, auth.allowed_scopes())
        .map_err(|e| format!("brain overview failed: {e}"))?;
    let value =
        serde_json::to_value(&overview).map_err(|e| format!("serialize overview failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_brain_conflicts(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let namespace = optional_string(args, "namespace")?;
    let threshold = optional_f64_clamped(
        args,
        "threshold",
        DEFAULT_CONFLICT_THRESHOLD,
        MIN_CONFLICT_THRESHOLD,
        MAX_CONFLICT_THRESHOLD,
    )?;

    let conflicts = if let Some(allowed) = auth.allowed_scopes() {
        let narrowed = crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("brain conflicts failed: {e}"))?
            .unwrap_or_default();
        let mut seen_scopes = HashSet::new();
        let mut combined = Vec::new();
        for scope in narrowed {
            if !seen_scopes.insert(scope.to_ascii_lowercase()) {
                continue;
            }
            let found =
                crate::brain::memory::find_potential_conflicts(paths, Some(&scope), threshold)
                    .map_err(|e| format!("brain conflicts failed: {e}"))?;
            combined.extend(found);
        }
        combined.sort_by(|a, b| b.similarity.total_cmp(&a.similarity));
        combined.truncate(50);
        combined
    } else {
        crate::brain::memory::find_potential_conflicts(paths, namespace, threshold)
            .map_err(|e| format!("brain conflicts failed: {e}"))?
    };

    tool_structured_result(json!({
        "namespace": namespace,
        "threshold": threshold,
        "count": conflicts.len(),
        "conflicts": conflicts,
    }))
}

fn handle_rag_index(paths: &StorePaths) -> Result<Value, String> {
    let stats = crate::rag::index_brain(paths).map_err(|e| format!("rag index failed: {e}"))?;
    let value =
        serde_json::to_value(&stats).map_err(|e| format!("serialize rag stats failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_rag_query(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let req = parse_rag_query_request(args)?;
    let resp = if !auth.can_write() {
        query_rag_scoped_in_memory(paths, &req, auth.allowed_scopes())?
    } else {
        crate::rag::query_rag_scoped(paths, &req, auth.allowed_scopes())
            .map_err(|e| format!("rag query failed: {e}"))?
    };
    let value =
        serde_json::to_value(&resp).map_err(|e| format!("serialize rag query failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_rag_pack(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?.to_string();
    let max_context_tokens = optional_usize_clamped(
        args,
        "max_context_tokens",
        DEFAULT_CONTEXT_TOKENS,
        MIN_CONTEXT_TOKENS,
        MAX_CONTEXT_TOKENS,
    )?;
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let mode = match optional_string(args, "mode")? {
        Some(raw) => parse_rag_mode(raw)?,
        None => RetrievalMode::Hybrid,
    };
    let include_graph = optional_bool(args, "include_graph", true)?;
    let graph_mode = match optional_string(args, "graph_mode")? {
        Some(raw) => parse_graph_mode(raw)?,
        None => "hybrid",
    };
    let max_hops = optional_usize_clamped(
        args,
        "max_hops",
        DEFAULT_MAX_HOPS,
        MIN_MAX_HOPS,
        MAX_MAX_HOPS,
    )?;
    let namespace = optional_string(args, "namespace")?.map(str::to_string);
    let source = optional_string(args, "source")?.map(str::to_string);
    let kind = match optional_string(args, "kind")? {
        Some(raw) => Some(parse_brain_doc_kind(raw)?),
        None => None,
    };
    let tags = optional_string_vec(args, "tags")?;

    let rag_req = RagQueryRequest {
        query: query.clone(),
        mode,
        top_k,
        namespace: namespace.clone(),
        source,
        kind,
        tags,
        max_context_tokens,
        ..RagQueryRequest::default()
    };
    let rag_resp = if !auth.can_write() {
        query_rag_scoped_in_memory(paths, &rag_req, auth.allowed_scopes())
            .map_err(|e| format!("rag pack query failed: {e}"))?
    } else {
        crate::rag::query_rag_scoped(paths, &rag_req, auth.allowed_scopes())
            .map_err(|e| format!("rag pack query failed: {e}"))?
    };

    if !include_graph {
        let mcp_xml = crate::rag::packer::pack_for_mcp(&rag_resp.hits, None, max_context_tokens);
        return tool_structured_result(json!({
            "query": query,
            "mode": mode,
            "include_graph": false,
            "top_k": top_k,
            "max_context_tokens": max_context_tokens,
            "packed_context": rag_resp.packed_context,
            "mcp_xml": mcp_xml,
            "graph_summary": Value::Null,
        }));
    }

    let graph_req = GraphQueryRequest {
        query: query.clone(),
        mode: graph_mode.to_string(),
        top_k,
        max_hops,
        namespace,
        max_context_tokens,
    };
    let graph_resp = if auth.allowed_scopes().is_some() {
        let (snapshot, chunks) = load_graph_snapshot_in_memory(paths)?;
        crate::graphrag::search::query_graph_scoped(
            paths,
            &snapshot,
            &chunks,
            &graph_req,
            auth.allowed_scopes(),
        )
        .map_err(|e| format!("rag pack graph query failed: {e}"))?
    } else {
        crate::graphrag::query_graph_scoped_from_store(paths, &graph_req, auth.allowed_scopes())
            .map_err(|e| format!("rag pack graph query failed: {e}"))?
    };

    let graph_preamble = build_graph_preamble(&graph_resp);
    let merged_hits = merge_rag_and_graph_hits(rag_resp.hits, graph_resp.supporting_chunks);
    let packed = crate::rag::packer::pack_hits_with_graph_summary(
        &merged_hits,
        graph_preamble.as_deref(),
        max_context_tokens,
    );
    let mcp_xml = crate::rag::packer::pack_for_mcp(
        &merged_hits,
        graph_preamble.as_deref(),
        max_context_tokens,
    );

    tool_structured_result(json!({
        "query": query,
        "mode": mode,
        "include_graph": true,
        "graph_mode": graph_resp.mode,
        "top_k": top_k,
        "max_hops": max_hops,
        "max_context_tokens": max_context_tokens,
        "packed_context": packed,
        "mcp_xml": mcp_xml,
        "graph_summary": {
            "matched_entities_count": graph_resp.matched_entities.len(),
            "matched_communities_count": graph_resp.matched_communities.len(),
            "claims_count": graph_resp.claims.len(),
            "synthesis_en": graph_resp.synthesis_en,
            "synthesis_th": graph_resp.synthesis_th,
        },
    }))
}

fn handle_rag_similar(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let chunk_id = require_non_empty_string(args, "chunk_id")?;
    let top_k = optional_usize_clamped(
        args,
        "top_k",
        DEFAULT_SIMILAR_TOP_K,
        MIN_TOP_K,
        MAX_TOP_K,
    )?;
    let min_similarity = optional_f64_clamped(
        args,
        "min_similarity",
        DEFAULT_MIN_SIMILARITY,
        0.0,
        1.0,
    )?;

    let results: Vec<Value> = if let Some(scopes) = auth.allowed_scopes() {
        let hits = if !auth.can_write() {
            similar_chunks_scoped_in_memory(paths, chunk_id, top_k, min_similarity, scopes)?
        } else {
            crate::rag::similar_chunks_scoped(paths, chunk_id, top_k, min_similarity, Some(scopes))
                .map_err(|e| format!("rag similar failed: {e}"))?
        };
        hits.into_iter()
            .map(|hit| {
                json!({
                    "chunk": hit.chunk,
                    "similarity": hit.score,
                })
            })
            .collect()
    } else {
        let matches = crate::rag::similar_chunks(paths, chunk_id, top_k, min_similarity)
            .map_err(|e| format!("rag similar failed: {e}"))?;
        matches
            .into_iter()
            .map(|(chunk, similarity)| {
                json!({
                    "chunk": chunk,
                    "similarity": similarity,
                })
            })
            .collect()
    };

    tool_structured_result(json!({
        "chunk_id": chunk_id,
        "top_k": top_k,
        "min_similarity": min_similarity,
        "count": results.len(),
        "similar": results,
    }))
}

fn handle_graph_build(paths: &StorePaths) -> Result<Value, String> {
    let report = crate::graphrag::build_graph_from_brain(paths)
        .map_err(|e| format!("graph build failed: {e}"))?;
    let value =
        serde_json::to_value(&report).map_err(|e| format!("serialize graph build failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_graph_query(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?.to_string();
    let mode = match optional_string(args, "mode")? {
        Some(raw) => parse_graph_mode(raw)?.to_string(),
        None => "hybrid".to_string(),
    };
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let max_hops = optional_usize_clamped(
        args,
        "max_hops",
        DEFAULT_MAX_HOPS,
        MIN_MAX_HOPS,
        MAX_MAX_HOPS,
    )?;
    let namespace = optional_string(args, "namespace")?.map(str::to_string);
    let max_context_tokens = optional_usize_clamped(
        args,
        "max_context_tokens",
        DEFAULT_CONTEXT_TOKENS,
        MIN_CONTEXT_TOKENS,
        MAX_CONTEXT_TOKENS,
    )?;

    let req = GraphQueryRequest {
        query,
        mode,
        top_k,
        max_hops,
        namespace,
        max_context_tokens,
    };

    let resp = if auth.allowed_scopes().is_some() {
        let (snapshot, chunks) = load_graph_snapshot_in_memory(paths)?;
        crate::graphrag::search::query_graph_scoped(
            paths,
            &snapshot,
            &chunks,
            &req,
            auth.allowed_scopes(),
        )
        .map_err(|e| format!("graph query failed: {e}"))?
    } else {
        crate::graphrag::query_graph_scoped_from_store(paths, &req, auth.allowed_scopes())
            .map_err(|e| format!("graph query failed: {e}"))?
    };
    let value =
        serde_json::to_value(&resp).map_err(|e| format!("serialize graph query failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_graph_neighbors(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let entity = require_non_empty_string(args, "entity")?;
    let max_hops = optional_usize_clamped(
        args,
        "max_hops",
        DEFAULT_MAX_HOPS,
        MIN_MAX_HOPS,
        MAX_MAX_HOPS,
    )?;
    let max_nodes = optional_usize_clamped(
        args,
        "max_nodes",
        DEFAULT_NEIGHBOR_MAX_NODES,
        1,
        MAX_NEIGHBOR_MAX_NODES,
    )?;

    let (entities, edges) = if let Some(scopes) = auth.allowed_scopes() {
        let snapshot = load_scoped_graph_for_auth(paths, Some(scopes))?;
        let seed_limit = max_nodes.clamp(1, 5);
        let seed_ids = crate::graphrag::graph::resolve_entity_ids(&snapshot, entity, seed_limit);
        if seed_ids.is_empty() {
            (Vec::new(), Vec::new())
        } else {
            crate::graphrag::graph::extract_khop_subgraph(&snapshot, &seed_ids, max_hops, max_nodes)
        }
    } else {
        crate::graphrag::get_entity_neighbors(paths, entity, max_hops, max_nodes)
            .map_err(|e| format!("graph neighbors failed: {e}"))?
    };

    tool_structured_result(json!({
        "entity": entity,
        "max_hops": max_hops,
        "max_nodes": max_nodes,
        "entities_count": entities.len(),
        "edges_count": edges.len(),
        "entities": entities,
        "edges": edges,
    }))
}

fn handle_graph_path(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let from = require_non_empty_string(args, "from")?;
    let to = require_non_empty_string(args, "to")?;
    let max_hops = optional_usize_clamped(
        args,
        "max_hops",
        MAX_MAX_HOPS,
        MIN_MAX_HOPS,
        MAX_MAX_HOPS,
    )?;

    let result = if let Some(scopes) = auth.allowed_scopes() {
        let snapshot = load_scoped_graph_for_auth(paths, Some(scopes))?;
        crate::graphrag::graph::find_shortest_path(&snapshot, from, to, max_hops)
    } else {
        crate::graphrag::find_entity_path(paths, from, to, max_hops)
            .map_err(|e| format!("graph path failed: {e}"))?
    };
    let value =
        serde_json::to_value(&result).map_err(|e| format!("serialize graph path failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_graph_communities(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let limit = optional_usize_clamped(
        args,
        "limit",
        DEFAULT_COMMUNITIES_LIMIT,
        1,
        MAX_COMMUNITIES_LIMIT,
    )?;

    let communities = if let Some(scopes) = auth.allowed_scopes() {
        let mut snapshot = load_scoped_graph_for_auth(paths, Some(scopes))?;
        snapshot.communities.sort_by(|a, b| {
            b.rank_score
                .total_cmp(&a.rank_score)
                .then_with(|| b.entity_ids.len().cmp(&a.entity_ids.len()))
                .then_with(|| a.id.cmp(&b.id))
        });
        snapshot.communities.truncate(limit);
        snapshot.communities
    } else {
        crate::graphrag::list_communities(paths, limit)
            .map_err(|e| format!("graph communities failed: {e}"))?
    };
    tool_structured_result(json!({
        "limit": limit,
        "count": communities.len(),
        "communities": communities,
    }))
}

fn handle_graph_bridges(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let limit =
        optional_usize_clamped(args, "limit", DEFAULT_BRIDGES_LIMIT, 1, MAX_BRIDGES_LIMIT)?;
    let seed_query = optional_string(args, "seed_query")?;

    let snapshot = load_scoped_graph_for_auth(paths, auth.allowed_scopes())?;
    let bridges = crate::graphrag::graph::find_bridge_entities(&snapshot, limit);

    let (seed_entity_ids, reasoning_chains) = match seed_query {
        Some(query) => {
            let seeds = crate::graphrag::graph::resolve_entity_ids(
                &snapshot,
                query,
                DEFAULT_REASONING_SEED_LIMIT,
            );
            let chains =
                crate::graphrag::search::build_reasoning_chains(&snapshot, &seeds, limit);
            (seeds, chains)
        }
        None => (Vec::new(), Vec::new()),
    };

    tool_structured_result(json!({
        "limit": limit,
        "seed_query": seed_query,
        "bridges_count": bridges.len(),
        "bridges": bridges,
        "seed_entity_ids": seed_entity_ids,
        "reasoning_chains_count": reasoning_chains.len(),
        "reasoning_chains": reasoning_chains,
    }))
}

fn handle_bridge_export_dataset(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let format = match optional_string(args, "format")? {
        Some(raw) => parse_dataset_format(raw)?,
        None => BrainDatasetFormat::RagSft,
    };
    let namespace = optional_string(args, "namespace")?.map(str::to_string);
    let max_examples = optional_usize_clamped(
        args,
        "max_examples",
        DEFAULT_EXPORT_MAX_EXAMPLES,
        1,
        MAX_EXPORT_MAX_EXAMPLES,
    )?;
    let val_ratio = optional_f64_clamped(args, "val_ratio", DEFAULT_VAL_RATIO, 0.0, MAX_VAL_RATIO)?;
    let include_abstention_negatives =
        optional_bool(args, "include_abstention_negatives", true)?;
    let output_dir = match optional_string(args, "output_dir")? {
        Some(raw) => Some(validate_output_dir(raw, auth)?),
        None => None,
    };

    let cfg = BrainDatasetExportConfig {
        format,
        namespace,
        max_examples,
        val_ratio,
        include_abstention_negatives,
        output_dir,
    };

    let result =
        crate::bridge::datasets::export_brain_dataset_scoped(paths, &cfg, auth.allowed_scopes())
            .map_err(|e| format!("bridge dataset export failed: {e}"))?;
    let value = serde_json::to_value(&result)
        .map_err(|e| format!("serialize bridge dataset export failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_bridge_export_mcp_sft(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let namespace = optional_string(args, "namespace")?;
    let max_examples = optional_usize_clamped(
        args,
        "max_examples",
        DEFAULT_MCP_SFT_MAX_EXAMPLES,
        1,
        MAX_MCP_SFT_MAX_EXAMPLES,
    )?;
    let output_dir = match optional_string(args, "output_dir")? {
        Some(raw) => Some(validate_output_dir(raw, auth)?),
        None => None,
    };

    let scoped_namespace: Option<String> = if let Some(allowed) = auth.allowed_scopes() {
        let narrowed = crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("bridge MCP SFT export failed: {e}"))?
            .unwrap_or_default();
        if narrowed.is_empty() {
            return Err("forbidden: allowed_scopes is empty for MCP SFT export".to_string());
        }
        if narrowed.len() > 1 {
            return Err(
                "cross-scope MCP SFT export requires selecting a specific namespace from allowed_scopes"
                    .to_string(),
            );
        }
        Some(narrowed[0].clone())
    } else {
        namespace.map(str::to_string)
    };

    let result = crate::bridge::datasets::export_mcp_tool_calling_dataset(
        paths,
        scoped_namespace.as_deref(),
        max_examples,
        output_dir.as_deref().map(Path::new),
    )
    .map_err(|e| format!("bridge MCP SFT export failed: {e}"))?;
    let value = serde_json::to_value(&result)
        .map_err(|e| format!("serialize bridge MCP SFT export failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_bridge_eval(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let mode = match optional_string(args, "mode")? {
        Some(raw) => parse_retrieval_mode(raw)?,
        None => RetrievalMode::Hybrid,
    };
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_EVAL_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let max_cases = optional_usize_clamped(
        args,
        "max_cases",
        DEFAULT_EVAL_MAX_CASES,
        1,
        MAX_EVAL_MAX_CASES,
    )?;

    let (cases, used_self_eval) = match args.get("cases") {
        Some(Value::Array(items)) if !items.is_empty() => {
            if items.len() > MAX_EVAL_MAX_CASES {
                return Err(format!(
                    "argument 'cases' exceeds maximum of {MAX_EVAL_MAX_CASES} items (got {})",
                    items.len()
                ));
            }
            let mut parsed = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let case: RagEvalCase = serde_json::from_value(item.clone()).map_err(|e| {
                    format!(
                        "invalid evaluation case at index {idx}: {}",
                        crate::redact::redact(&e.to_string())
                    )
                })?;
                validate_eval_case(&case, idx)?;
                parsed.push(case);
            }
            (parsed, false)
        }
        None | Some(Value::Null) | Some(Value::Array(_)) => {
            let generated = if let Some(scopes) = auth.allowed_scopes() {
                generate_scoped_self_eval_cases(paths, scopes, max_cases)?
            } else {
                crate::bridge::generate_self_eval_cases(paths, max_cases)
                    .map_err(|e| format!("failed to generate self-eval cases: {e}"))?
            };
            (generated, true)
        }
        Some(_) => {
            return Err("argument 'cases' must be an array of evaluation case objects".to_string());
        }
    };

    let report = crate::bridge::eval::evaluate_rag_cases_scoped(
        paths,
        &cases,
        mode,
        top_k,
        auth.allowed_scopes(),
    )
    .map_err(|e| format!("bridge eval failed: {e}"))?;
    tool_structured_result(json!({
        "used_self_eval": used_self_eval,
        "cases_evaluated": report.total_cases,
        "report": report,
    }))
}

fn handle_bridge_compare_modes(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_EVAL_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let max_cases = optional_usize_clamped(
        args,
        "max_cases",
        DEFAULT_COMPARE_MAX_CASES,
        1,
        MAX_COMPARE_MAX_CASES,
    )?;

    let (comparison, diagnosed_mode, best_report) = if let Some(scopes) = auth.allowed_scopes() {
        let cases = generate_scoped_self_eval_cases(paths, scopes, max_cases)?;
        let (comp, best) = compare_retrieval_modes_scoped(paths, &cases, top_k, scopes)?;
        let mode = best.mode;
        (comp, mode, best)
    } else {
        let cases = crate::bridge::generate_self_eval_cases(paths, max_cases)
            .map_err(|e| format!("failed to generate self-eval cases: {e}"))?;
        let comparison = crate::bridge::eval::compare_retrieval_modes(paths, &cases, top_k)
            .map_err(|e| format!("bridge compare modes failed: {e}"))?;
        let best_mode_str = comparison
            .get("best_mode")
            .and_then(Value::as_str)
            .unwrap_or("hybrid");
        let diagnosed_mode = parse_retrieval_mode(best_mode_str).unwrap_or(RetrievalMode::Hybrid);
        let best_report = crate::bridge::evaluate_rag_cases(paths, &cases, diagnosed_mode, top_k)
            .map_err(|e| format!("bridge compare modes diagnostic eval failed: {e}"))?;
        (comparison, diagnosed_mode, best_report)
    };

    let diagnostics = crate::bridge::eval::diagnose_eval_report(&best_report);

    tool_structured_result(json!({
        "top_k": top_k,
        "max_cases": max_cases,
        "comparison": comparison,
        "diagnosed_mode": diagnosed_mode.as_str(),
        "diagnostics_count": diagnostics.len(),
        "diagnostics": diagnostics,
    }))
}

fn handle_unified_search(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?;
    let limit = optional_usize_clamped(args, "limit", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;

    let payload = crate::search::unified_search_scoped(paths, query, limit, auth.allowed_scopes())
        .map_err(|e| format!("unified search failed: {e}"))?;

    tool_structured_result(payload)
}

// ============================================================================
// Round 3 Tool Handlers (Start, Learn, Review, Verify, Exclude, Tokens, Corpus)
// ============================================================================

fn handle_brain_start(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let task = optional_string(args, "task")?.map(str::to_string);
    let scope = optional_string(args, "scope")?.map(str::to_string);
    let lang = optional_string(args, "lang")?.map(str::to_string);
    let max_rules = optional_usize_clamped(
        args,
        "max_rules",
        DEFAULT_START_MAX_RULES,
        MIN_START_MAX_RULES,
        MAX_START_MAX_RULES,
    )?;
    let compact_prompt_tokens = optional_opt_usize_clamped(
        args,
        "compact_prompt_tokens",
        MIN_COMPACT_PROMPT_TOKENS,
        MAX_COMPACT_PROMPT_TOKENS,
    )?;

    let req = BrainStartRequest {
        task,
        scope,
        allowed_scopes: auth.allowed_scopes().map(<[String]>::to_vec),
        lang,
        max_rules: Some(max_rules),
    };

    let briefing = crate::brain::start::build_brain_start(paths, &req)
        .map_err(|e| format!("brain start failed: {e}"))?;

    let compact_system_prompt = compact_prompt_tokens.map(|budget| {
        crate::brain::start::render_compact_system_prompt(&briefing, budget)
    });

    let mut value = serde_json::to_value(&briefing)
        .map_err(|e| format!("serialize brain start briefing failed: {e}"))?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("max_rules".to_string(), json!(max_rules));
        obj.insert(
            "compact_system_prompt".to_string(),
            compact_system_prompt.map_or(Value::Null, Value::String),
        );
        if let Some(budget) = compact_prompt_tokens {
            obj.insert("compact_prompt_tokens".to_string(), json!(budget));
        }
    }
    tool_structured_result(value)
}

fn handle_brain_learn(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let limit = optional_usize_clamped(args, "limit", DEFAULT_LEARN_LIMIT, 1, MAX_LEARN_LIMIT)?;
    let commit = optional_bool(args, "commit", false)?;
    let dry_run = !commit;

    let report = crate::brain::learn::draft_from_corrections_local(paths, limit, dry_run)
        .map_err(|e| format!("brain learn failed: {e}"))?;

    let mut value = serde_json::to_value(&report)
        .map_err(|e| format!("serialize brain learn report failed: {e}"))?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("limit".to_string(), json!(limit));
        obj.insert("commit".to_string(), json!(commit));
        obj.insert("dry_run".to_string(), json!(dry_run));
    }
    tool_structured_result(value)
}

fn handle_brain_review(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let action_raw = optional_string(args, "action")?.unwrap_or("list");
    let _ = optional_string(args, "draft_id")?;
    let scope = optional_string(args, "scope")?;
    let edited_title = optional_string(args, "edited_title")?;
    let edited_content = optional_string(args, "edited_content")?;
    let thai = optional_bool(args, "thai", false)?;

    match action_raw
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "list" => {
            let drafts = crate::brain::learn::list_pending_drafts(paths, scope)
                .map_err(|e| format!("list pending drafts failed: {e}"))?;
            tool_structured_result(json!({
                "action": "list",
                "scope": scope,
                "count": drafts.len(),
                "drafts": drafts,
            }))
        }
        "approve" => {
            let draft_id = require_non_empty_string(args, "draft_id")?;
            let item = crate::brain::learn::approve_draft(
                paths,
                draft_id,
                edited_content,
                edited_title,
            )
            .map_err(|e| format!("approve draft failed: {e}"))?;
            let synced_chunk = crate::brain::ingest::sync_memory_to_corpus(paths, &item).ok();
            let corpus_synced = synced_chunk.is_some();
            let rag_upserted = if crate::rag::bm25::bm25_index_path(paths).is_file() {
                let chunk =
                    synced_chunk.unwrap_or_else(|| crate::brain::chunker::chunk_memory(&item));
                crate::rag::upsert_chunks_into_indexes(paths, &[chunk]).is_ok()
            } else {
                false
            };
            tool_structured_result(json!({
                "action": "approve",
                "approved": true,
                "draft_id": draft_id,
                "corpus_synced": corpus_synced,
                "rag_upserted": rag_upserted,
                "memory": item,
            }))
        }
        "reject" => {
            let draft_id = require_non_empty_string(args, "draft_id")?;
            let rejected = crate::brain::learn::reject_draft(paths, draft_id)
                .map_err(|e| format!("reject draft failed: {e}"))?;
            tool_structured_result(json!({
                "action": "reject",
                "draft_id": draft_id,
                "rejected": rejected,
            }))
        }
        "export_markdown" => {
            let markdown = crate::brain::learn::export_drafts_review_markdown(paths, scope, thai)
                .map_err(|e| format!("export drafts markdown failed: {e}"))?;
            tool_structured_result(json!({
                "action": "export_markdown",
                "scope": scope,
                "thai": thai,
                "markdown": markdown,
            }))
        }
        "clear" => {
            let cleared_count = crate::brain::learn::clear_pending_drafts(paths, scope)
                .map_err(|e| format!("clear pending drafts failed: {e}"))?;
            tool_structured_result(json!({
                "action": "clear",
                "scope": scope,
                "cleared_count": cleared_count,
            }))
        }
        _ => Err(format!(
            "unknown review action '{}'; valid values: list, approve, reject, export_markdown, clear",
            crate::redact::redact(action_raw.trim())
        )),
    }
}

fn handle_brain_verify_quote(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let audit_all = optional_bool(args, "audit_all", false)?;
    let memory_id = optional_string(args, "memory_id")?;
    let quote = optional_string(args, "quote")?;
    let source_hint = optional_string(args, "source_hint")?;

    if audit_all {
        let summary = crate::brain::memory::audit_all_memory_quotes(paths, auth.allowed_scopes())
            .map_err(|e| format!("quote audit failed: {e}"))?;
        let mut value = serde_json::to_value(&summary)
            .map_err(|e| format!("serialize quote audit failed: {e}"))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("mode".to_string(), json!("audit_all"));
        }
        return tool_structured_result(value);
    }

    if let Some(mem_id) = memory_id {
        let result =
            crate::brain::memory::verify_memory_quote(paths, mem_id, auth.allowed_scopes())
                .map_err(|e| format!("verify memory quote failed: {e}"))?;
        let mut value = serde_json::to_value(&result)
            .map_err(|e| format!("serialize quote verification failed: {e}"))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("mode".to_string(), json!("memory_id"));
            obj.insert("memory_id".to_string(), json!(mem_id));
        }
        return tool_structured_result(value);
    }

    if let Some(q) = quote {
        let result = crate::brain::memory::verify_quote_in_sources(
            paths,
            q,
            source_hint,
            auth.allowed_scopes(),
        )
        .map_err(|e| format!("verify quote failed: {e}"))?;
        let mut value = serde_json::to_value(&result)
            .map_err(|e| format!("serialize quote verification failed: {e}"))?;
        if let Some(obj) = value.as_object_mut() {
            obj.insert("mode".to_string(), json!("quote"));
        }
        return tool_structured_result(value);
    }

    Err("missing required argument: provide 'audit_all': true, 'memory_id', or 'quote'".to_string())
}

fn handle_brain_exclude(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let action_raw = optional_string(args, "action")?.unwrap_or("list");
    let _ = optional_string(args, "folder")?;

    match action_raw
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "list" => {
            let folders = crate::brain::exclude::list_excluded_folders(paths)
                .map_err(|e| format!("list excluded folders failed: {e}"))?;
            tool_structured_result(json!({
                "action": "list",
                "count": folders.len(),
                "folders": folders,
            }))
        }
        "add" => {
            let folder = require_non_empty_string(args, "folder")?;
            let folders = crate::brain::exclude::add_excluded_folder(paths, Path::new(folder))
                .map_err(|e| format!("add excluded folder failed: {e}"))?;
            tool_structured_result(json!({
                "action": "add",
                "folder": folder,
                "count": folders.len(),
                "folders": folders,
            }))
        }
        "remove" => {
            let folder = require_non_empty_string(args, "folder")?;
            let removed = crate::brain::exclude::remove_excluded_folder(paths, Path::new(folder))
                .map_err(|e| format!("remove excluded folder failed: {e}"))?;
            let folders = crate::brain::exclude::list_excluded_folders(paths)
                .map_err(|e| format!("list excluded folders failed: {e}"))?;
            tool_structured_result(json!({
                "action": "remove",
                "folder": folder,
                "removed": removed,
                "count": folders.len(),
                "folders": folders,
            }))
        }
        "purge" => {
            let folder = require_non_empty_string(args, "folder")?;
            let report =
                crate::brain::exclude::purge_excluded_everywhere(paths, Path::new(folder))
                    .map_err(|e| format!("purge excluded folder failed: {e}"))?;
            let mut value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize purge report failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("purge"));
            }
            tool_structured_result(value)
        }
        _ => Err(format!(
            "unknown exclude action '{}'; valid values: list, add, remove, purge",
            crate::redact::redact(action_raw.trim())
        )),
    }
}

fn handle_token_manage(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let action_raw = optional_string(args, "action")?.unwrap_or("list");
    let _ = optional_string(args, "label")?;
    let _ = optional_string(args, "id_or_label")?;

    match action_raw
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "list" => {
            let tokens = crate::brain::tokens::list_guest_tokens(paths)
                .map_err(|e| format!("list guest tokens failed: {e}"))?;
            let active_count = crate::brain::tokens::active_guest_tokens_count(paths);
            tool_structured_result(json!({
                "action": "list",
                "count": tokens.len(),
                "active_count": active_count,
                "tokens": tokens,
            }))
        }
        "create" => {
            let label = require_non_empty_string(args, "label")?;
            let scopes = optional_string_vec_capped(args, "scopes", MAX_TOKEN_SCOPES)?;
            if scopes.is_empty() {
                return Err(
                    "argument 'scopes' must contain at least 1 namespace scope".to_string(),
                );
            }
            let permission = match optional_string(args, "permission")? {
                Some(raw) => parse_token_permission(raw)?,
                None => TokenPermission::ReadOnly,
            };
            let ttl_days = optional_positive_u32_clamped(args, "ttl_days", MAX_TTL_DAYS)?;
            let created = crate::brain::tokens::create_guest_token(
                paths, label, scopes, permission, ttl_days,
            )
            .map_err(|e| format!("create guest token failed: {e}"))?;
            tool_structured_result(json!({
                "action": "create",
                "record": created.record,
                "plaintext_token": created.plaintext_token,
                "note": "Store plaintext_token now; only its SHA-256 hash is persisted on disk.",
            }))
        }
        "revoke" => {
            let id_or_label = require_non_empty_string(args, "id_or_label")?;
            let revoked = crate::brain::tokens::revoke_guest_token(paths, id_or_label)
                .map_err(|e| format!("revoke guest token failed: {e}"))?;
            tool_structured_result(json!({
                "action": "revoke",
                "id_or_label": id_or_label,
                "revoked": revoked,
            }))
        }
        "rotate" => {
            let id_or_label = require_non_empty_string(args, "id_or_label")?;
            let rotated = crate::brain::tokens::rotate_guest_token(paths, id_or_label)
                .map_err(|e| format!("rotate guest token failed: {e}"))?;
            tool_structured_result(json!({
                "action": "rotate",
                "id_or_label": id_or_label,
                "record": rotated.record,
                "plaintext_token": rotated.plaintext_token,
                "note": "Previous token revoked; store the new plaintext_token now.",
            }))
        }
        _ => Err(format!(
            "unknown token_manage action '{}'; valid values: list, create, revoke, rotate",
            crate::redact::redact(action_raw.trim())
        )),
    }
}

fn handle_corpus_catalog(args: &Map<String, Value>) -> Result<Value, String> {
    let action_raw = optional_string(args, "action")?.unwrap_or("overview");
    let query = optional_string(args, "query")?.map(str::to_string);
    let category = optional_string(args, "category")?.map(str::to_string);
    let license_tier = optional_string(args, "license_tier")?.map(str::to_string);
    let min_quality = optional_opt_f64_clamped(args, "min_quality", 0.0, MAX_CATALOG_QUALITY)?;
    let limit = optional_usize_clamped(
        args,
        "limit",
        DEFAULT_CATALOG_LIMIT,
        1,
        MAX_CATALOG_LIMIT,
    )?;

    match action_raw
        .trim()
        .to_ascii_lowercase()
        .replace('-', "_")
        .as_str()
    {
        "overview" => {
            let mut value = crate::corpus::corpus_overview(None);
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("overview"));
            }
            tool_structured_result(value)
        }
        "search" => {
            let filter = CatalogSearchFilter {
                query,
                category,
                license_tier,
                min_quality,
                limit,
            };
            let resolved = crate::corpus::catalog::resolve_catalog_dir(None);
            let (available, catalog_dir, datasets) = match resolved {
                Some(dir) => {
                    let found = crate::corpus::catalog::search_approved_datasets(&dir, &filter)
                        .map_err(|e| format!("corpus catalog search failed: {e}"))?;
                    (true, dir.display().to_string(), found)
                }
                None => (false, String::new(), Vec::new()),
            };
            tool_structured_result(json!({
                "action": "search",
                "available": available,
                "catalog_dir": catalog_dir,
                "limit": limit,
                "count": datasets.len(),
                "datasets": datasets,
            }))
        }
        "export_markdown" => {
            let filter = CatalogSearchFilter {
                query,
                category,
                license_tier,
                min_quality,
                limit,
            };
            let resolved = crate::corpus::catalog::resolve_catalog_dir(None);
            let (available, catalog_dir, markdown) = match resolved {
                Some(dir) => {
                    let md =
                        crate::corpus::catalog::export_catalog_as_brain_markdown(&dir, &filter)
                            .map_err(|e| format!("corpus catalog export failed: {e}"))?;
                    (true, dir.display().to_string(), md)
                }
                None => {
                    let fallback = Path::new("catalog");
                    let md =
                        crate::corpus::catalog::export_catalog_as_brain_markdown(fallback, &filter)
                            .map_err(|e| format!("corpus catalog export failed: {e}"))?;
                    (false, fallback.display().to_string(), md)
                }
            };
            tool_structured_result(json!({
                "action": "export_markdown",
                "available": available,
                "catalog_dir": catalog_dir,
                "limit": limit,
                "markdown": markdown,
            }))
        }
        _ => Err(format!(
            "unknown corpus catalog action '{}'; valid values: overview, search, export_markdown",
            crate::redact::redact(action_raw.trim())
        )),
    }
}

fn handle_corpus_license_check(args: &Map<String, Value>) -> Result<Value, String> {
    let dataset_name = optional_string(args, "dataset_name")?;
    let license = optional_string(args, "license")?;
    let notes = optional_string(args, "notes")?;
    let repo_id = optional_string(args, "repo_id")?;
    let card_tags = optional_string_vec(args, "card_tags")?;
    let allow_share_alike = optional_bool(args, "allow_share_alike", false)?;
    let allow_non_commercial = optional_bool(args, "allow_non_commercial", false)?;
    let target_use = match optional_string(args, "target_use")? {
        Some(raw) => parse_license_target_use(raw)?,
        None => "finetune_weights",
    };

    let decision = if let Some(rid) = repo_id {
        let hf_decision = crate::corpus::license_gate::check_hf_repo_license_safety(
            rid,
            license,
            &card_tags,
            allow_share_alike,
            allow_non_commercial,
        );
        if notes.is_none() && target_use == "finetune_weights" {
            hf_decision
        } else {
            let mut combined_notes: Vec<String> = Vec::new();
            if hf_decision.distillation_taint_risk {
                if hf_decision.tier == LicenseTier::RagOnly {
                    combined_notes.push("no-distillation".to_string());
                } else {
                    combined_notes.push("quarantined".to_string());
                }
            }
            if let Some(extra_notes) = notes {
                combined_notes.push(extra_notes.to_string());
            }
            let merged_notes = if combined_notes.is_empty() {
                None
            } else {
                Some(combined_notes.join("; "))
            };
            let req = LicenseCheckRequest {
                dataset_name: dataset_name.unwrap_or(rid).to_string(),
                license: hf_decision.normalized_license,
                notes: merged_notes,
                allow_share_alike,
                allow_non_commercial,
                target_use: target_use.to_string(),
            };
            crate::corpus::license_gate::evaluate_license_gate(&req)
        }
    } else {
        if dataset_name.is_none() && license.is_none() {
            return Err(
                "missing required argument: provide 'repo_id' or 'dataset_name' and 'license'"
                    .to_string(),
            );
        }
        let req = LicenseCheckRequest {
            dataset_name: dataset_name.unwrap_or("unnamed_dataset").to_string(),
            license: license.unwrap_or("unknown").to_string(),
            notes: notes.map(str::to_string),
            allow_share_alike,
            allow_non_commercial,
            target_use: target_use.to_string(),
        };
        crate::corpus::license_gate::evaluate_license_gate(&req)
    };

    let value = serde_json::to_value(&decision)
        .map_err(|e| format!("serialize license check decision failed: {e}"))?;
    tool_structured_result(value)
}

// ============================================================================
// Phase 25 Tool Handlers (Multi-Agent Blackboard & Live Vault Watch Sync)
// ============================================================================

fn handle_blackboard_post(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_blackboard_post_action(raw)?,
        None => "post",
    };

    match action {
        "post" => {
            let title = require_non_empty_string(args, "title")?;
            if title.chars().count() > MAX_BLACKBOARD_TITLE_CHARS {
                return Err(format!(
                    "argument 'title' exceeds maximum length of {MAX_BLACKBOARD_TITLE_CHARS} characters"
                ));
            }
            let content = require_non_empty_string(args, "content")?;
            if content.len() > MAX_BLACKBOARD_CONTENT_BYTES {
                return Err(format!(
                    "argument 'content' exceeds maximum size of {MAX_BLACKBOARD_CONTENT_BYTES} bytes"
                ));
            }
            let scope = optional_string(args, "scope")?.map(str::to_string);
            if scope
                .as_deref()
                .is_some_and(|s| s.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS)
            {
                return Err(format!(
                    "argument 'scope' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }
            let agent = optional_string(args, "agent")?.map(str::to_string);
            if agent
                .as_deref()
                .is_some_and(|a| a.chars().count() > MAX_BLACKBOARD_AGENT_CHARS)
            {
                return Err(format!(
                    "argument 'agent' exceeds maximum length of {MAX_BLACKBOARD_AGENT_CHARS} characters"
                ));
            }
            let kind = match optional_string(args, "kind")? {
                Some(raw) => Some(parse_blackboard_kind(raw)?),
                None => None,
            };
            let tags = optional_string_vec_capped(args, "tags", MAX_BLACKBOARD_TAGS)?;
            let ttl_minutes = optional_positive_u32_clamped(args, "ttl_minutes", MAX_TTL_MINUTES)?;

            if matches!(auth, AuthContext::Guest { .. }) {
                let target_scope = scope.as_deref().unwrap_or("default");
                if !auth.can_access_scope(target_scope) {
                    return Err(format!(
                        "forbidden: scope '{}' is outside allowed token scopes",
                        crate::redact::redact(target_scope)
                    ));
                }
            }

            let req = BlackboardPostRequest {
                scope,
                agent,
                kind,
                title: title.to_string(),
                content: content.to_string(),
                tags,
                ttl_minutes,
            };

            let entry = crate::brain::post_blackboard(paths, req)
                .map_err(|e| format!("blackboard post failed: {e}"))?;

            tool_structured_result(json!({
                "posted": true,
                "entry": entry,
            }))
        }
        "register_agent" => {
            let agent_id = require_non_empty_string(args, "agent_id")?.to_string();
            let parent_agent_id = optional_string(args, "parent_agent_id")?.map(str::to_string);
            let role = optional_string(args, "role")?.map(str::to_string);
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let worktree = optional_string(args, "worktree")?.map(str::to_string);
            let owned_paths =
                optional_string_vec_capped(args, "owned_paths", MAX_WORKSPACE_OWNED_PATHS)?;
            let ttl_minutes = optional_positive_u32_clamped(args, "ttl_minutes", MAX_TTL_MINUTES)?;

            let req = AgentRegisterRequest {
                scope,
                conversation_id,
                agent_id,
                parent_agent_id,
                role,
                worktree,
                owned_paths,
                ttl_minutes,
            };

            let result = crate::brain::register_agent(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("register_agent failed: {e}"))?;

            tool_structured_result(json!({
                "action": "register_agent",
                "agent": result.agent,
                "ownership_conflicts": result.ownership_conflicts,
            }))
        }
        "complete_agent" => {
            let agent_id = require_non_empty_string(args, "agent_id")?.to_string();
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let handoff_summary = optional_string(args, "handoff_summary")?.map(str::to_string);
            let status = match optional_string(args, "status")? {
                Some(raw) => Some(parse_agent_status(raw)?),
                None => None,
            };
            let transfer_temp_to_parent = optional_bool(args, "transfer_temp_to_parent", false)?;
            let promote_temp_ids =
                optional_string_vec_capped(args, "promote_temp_ids", MAX_WORKSPACE_PINNED_IDS)?;

            let req = AgentCompleteRequest {
                scope,
                agent_id,
                handoff_summary,
                status,
                transfer_temp_to_parent,
                promote_temp_ids,
            };

            let result = crate::brain::complete_agent(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("complete_agent failed: {e}"))?;

            tool_structured_result(json!({
                "action": "complete_agent",
                "agent": result.agent,
                "transferred_temp_count": result.transferred_temp_count,
                "promoted_memory_ids": result.promoted_memory_ids,
            }))
        }
        "temp_write" => {
            let title = require_non_empty_string(args, "title")?.to_string();
            let content = require_non_empty_string(args, "content")?.to_string();
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = match optional_string(args, "agent_id")? {
                Some(a) => Some(a.to_string()),
                None => optional_string(args, "agent")?.map(str::to_string),
            };
            let task_id = optional_string(args, "task_id")?.map(str::to_string);
            let kind = match optional_string(args, "kind")? {
                Some(raw) => Some(parse_temp_memory_kind(raw)?),
                None => None,
            };
            let visibility = match optional_string(args, "visibility")? {
                Some(raw) => Some(parse_temp_memory_visibility(raw)?),
                None => None,
            };
            let tags = optional_string_vec_capped(args, "tags", MAX_BLACKBOARD_TAGS)?;
            let ttl_minutes = optional_positive_u32_clamped(args, "ttl_minutes", MAX_TTL_MINUTES)?;

            let req = TempMemoryWriteRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                kind,
                visibility,
                title,
                content,
                tags,
                ttl_minutes,
            };

            let item = crate::brain::write_temp_memory(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("temp_write failed: {e}"))?;

            tool_structured_result(json!({
                "action": "temp_write",
                "item": item,
            }))
        }
        "temp_promote" => {
            let temp_id = require_non_empty_string(args, "temp_id")?.to_string();
            let namespace = optional_string(args, "namespace")?.map(str::to_string);
            let memory_kind = match optional_string(args, "memory_kind")? {
                Some(raw) => Some(parse_memory_kind(raw)?),
                None => None,
            };
            let pinned = optional_opt_bool(args, "pinned")?;
            let importance = optional_f32_clamped(args, "importance", 0.0, 1.0)?;

            let req = TempMemoryPromoteRequest {
                temp_id,
                namespace,
                memory_kind,
                pinned,
                importance,
            };

            let result = crate::brain::promote_temp_memory(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("temp_promote failed: {e}"))?;

            tool_structured_result(json!({
                "action": "temp_promote",
                "temp_item": result.temp_item,
                "memory_id": result.memory_id,
                "namespace": result.namespace,
            }))
        }
        "temp_clear" => {
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);
            let task_id = optional_string(args, "task_id")?.map(str::to_string);
            let temp_id = optional_string(args, "temp_id")?.map(str::to_string);

            let req = TempMemoryClearRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                temp_id,
            };

            let result = crate::brain::clear_temp_memories(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("temp_clear failed: {e}"))?;

            tool_structured_result(json!({
                "action": "temp_clear",
                "removed_count": result.removed_count,
            }))
        }
        "task_start" => {
            let title = require_non_empty_string(args, "title")?.to_string();
            let goal = require_non_empty_string(args, "goal")?.to_string();
            let steps = parse_task_steps_arg(args, "steps")?.unwrap_or_default();
            let priority = match optional_string(args, "priority")? {
                Some(raw) => Some(parse_task_priority(raw)?),
                None => None,
            };
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);
            let parent_task_id = optional_string(args, "parent_task_id")?.map(str::to_string);

            let req = TaskStartRequest {
                scope,
                conversation_id,
                agent_id,
                parent_task_id,
                title,
                goal,
                steps,
                priority,
            };

            let task = crate::brain::start_task(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("task_start failed: {e}"))?;

            tool_structured_result(json!({
                "action": "task_start",
                "task": task,
            }))
        }
        "task_checkpoint" => {
            let task_id = optional_string(args, "task_id")?.map(str::to_string);
            let checkpoint_summary =
                optional_string(args, "checkpoint_summary")?.map(str::to_string);
            let steps = parse_task_steps_arg(args, "steps")?;
            let pin_temp_memory_ids =
                optional_string_vec_capped(args, "pin_temp_memory_ids", MAX_WORKSPACE_PINNED_IDS)?;
            let attach_subagent_ids =
                optional_string_vec_capped(args, "attach_subagent_ids", MAX_WORKSPACE_PINNED_IDS)?;
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);

            let req = TaskCheckpointRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                checkpoint_summary,
                steps,
                pin_temp_memory_ids,
                attach_subagent_ids,
            };

            let task = crate::brain::checkpoint_task(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("task_checkpoint failed: {e}"))?;

            tool_structured_result(json!({
                "action": "task_checkpoint",
                "task": task,
            }))
        }
        "task_interrupt" => {
            let new_title = require_non_empty_string(args, "new_title")?.to_string();
            let new_goal = require_non_empty_string(args, "new_goal")?.to_string();
            let new_steps = match parse_task_steps_arg(args, "new_steps")? {
                Some(s) => s,
                None => parse_task_steps_arg(args, "steps")?.unwrap_or_default(),
            };
            let priority = match optional_string(args, "priority")? {
                Some(raw) => Some(parse_task_priority(raw)?),
                None => None,
            };
            let checkpoint_summary =
                optional_string(args, "checkpoint_summary")?.map(str::to_string);
            let interrupt_reason = optional_string(args, "interrupt_reason")?.map(str::to_string);
            let pin_temp_memory_ids =
                optional_string_vec_capped(args, "pin_temp_memory_ids", MAX_WORKSPACE_PINNED_IDS)?;
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);

            let req = TaskInterruptRequest {
                scope,
                conversation_id,
                agent_id,
                checkpoint_summary,
                interrupt_reason,
                new_title,
                new_goal,
                new_steps,
                priority,
                pin_temp_memory_ids,
            };

            let result = crate::brain::interrupt_task(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("task_interrupt failed: {e}"))?;

            tool_structured_result(json!({
                "action": "task_interrupt",
                "suspended_task": result.suspended_task,
                "active_task": result.active_task,
                "stack_depth": result.stack_depth,
            }))
        }
        "task_resume" => {
            let task_id = optional_string(args, "task_id")?.map(str::to_string);
            let current_checkpoint_summary =
                optional_string(args, "current_checkpoint_summary")?.map(str::to_string);
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);

            let req = TaskResumeRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                current_checkpoint_summary,
            };

            let briefing = crate::brain::resume_task(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("task_resume failed: {e}"))?;

            tool_structured_result(json!({
                "action": "task_resume",
                "resumed_task": briefing.resumed_task,
                "remaining_steps": briefing.remaining_steps,
                "restored_temp_memories": briefing.restored_temp_memories,
                "related_subagents": briefing.related_subagents,
                "still_suspended_count": briefing.still_suspended_count,
                "pullback_prompt_en": briefing.pullback_prompt_en,
                "pullback_prompt_th": briefing.pullback_prompt_th,
            }))
        }
        "task_complete" => {
            let task_id = optional_string(args, "task_id")?.map(str::to_string);
            let completion_summary =
                optional_string(args, "completion_summary")?.map(str::to_string);
            let auto_pullback = optional_bool(args, "auto_pullback", true)?;
            let clear_task_temp_memory = optional_bool(args, "clear_task_temp_memory", false)?;
            let scope = optional_string(args, "scope")?.map(str::to_string);
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);

            let req = TaskCompleteRequest {
                scope,
                conversation_id,
                agent_id,
                task_id,
                completion_summary,
                auto_pullback,
                clear_task_temp_memory,
            };

            let result = crate::brain::complete_task(paths, req, auth.allowed_scopes())
                .map_err(|e| format!("task_complete failed: {e}"))?;

            tool_structured_result(json!({
                "action": "task_complete",
                "completed_task": result.completed_task,
                "cleared_temp_count": result.cleared_temp_count,
                "pullback": result.pullback,
            }))
        }
        _ => Err(format!(
            "unknown panyaforge_blackboard_post action '{}'",
            crate::redact::redact(action)
        )),
    }
}

fn handle_blackboard_read(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_blackboard_read_action(raw)?,
        None => "read",
    };

    let scope = optional_string(args, "scope")?;
    if scope.is_some_and(|s| s.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS) {
        return Err(format!(
            "argument 'scope' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
        ));
    }

    match action {
        "read" => {
            let include_resolved = optional_bool(args, "include_resolved", false)?;
            let limit = optional_usize_clamped(
                args,
                "limit",
                DEFAULT_BLACKBOARD_LIMIT,
                1,
                MAX_BLACKBOARD_LIMIT,
            )?;
            let resolve_id = optional_string(args, "resolve_id")?;
            if resolve_id.is_some_and(|id| id.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS) {
                return Err(format!(
                    "argument 'resolve_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }
            let resolved_by = optional_string(args, "resolved_by")?;
            if resolved_by.is_some_and(|a| a.chars().count() > MAX_BLACKBOARD_AGENT_CHARS) {
                return Err(format!(
                    "argument 'resolved_by' exceeds maximum length of {MAX_BLACKBOARD_AGENT_CHARS} characters"
                ));
            }

            if resolve_id.is_some() && !auth.can_write() {
                return Err("forbidden: read-only guest token cannot modify brain data".to_string());
            }
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(scope, Some(allowed))
                    .map_err(|e| format!("blackboard read failed: {e}"))?;
            }

            let resolved_entry = if let Some(target_id) = resolve_id {
                let resolved = crate::brain::resolve_blackboard_entry(
                    paths,
                    target_id,
                    resolved_by,
                    auth.allowed_scopes(),
                )
                .map_err(|e| format!("blackboard resolve failed: {e}"))?;
                Some(resolved)
            } else {
                None
            };

            let entries = crate::brain::list_blackboard_scoped(
                paths,
                scope,
                include_resolved,
                limit,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("blackboard read failed: {e}"))?;

            tool_structured_result(json!({
                "scope": scope,
                "include_resolved": include_resolved,
                "limit": limit,
                "count": entries.len(),
                "entries": entries,
                "resolved_entry": resolved_entry,
            }))
        }
        "workspace_status" => {
            let conversation_id = optional_string(args, "conversation_id")?;
            if conversation_id.is_some_and(|c| c.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS) {
                return Err(format!(
                    "argument 'conversation_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }

            let overview = crate::brain::workspace_overview_scoped(
                paths,
                scope,
                conversation_id,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("workspace_status failed: {e}"))?;

            tool_structured_result(json!({
                "action": "workspace_status",
                "scope": overview.scope,
                "conversation_id": overview.conversation_id,
                "active_agents_count": overview.active_agents_count,
                "total_agents_count": overview.total_agents_count,
                "ownership_conflicts": overview.ownership_conflicts,
                "agent_tree": overview.agent_tree,
                "active_tasks": overview.active_tasks,
                "suspended_tasks": overview.suspended_tasks,
                "live_temp_memories_count": overview.live_temp_memories_count,
            }))
        }
        "agent_tree" => {
            let conversation_id = optional_string(args, "conversation_id")?;
            if conversation_id.is_some_and(|c| c.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS) {
                return Err(format!(
                    "argument 'conversation_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }

            let overview = crate::brain::workspace_overview_scoped(
                paths,
                scope,
                conversation_id,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("agent_tree failed: {e}"))?;

            tool_structured_result(json!({
                "action": "agent_tree",
                "scope": overview.scope,
                "conversation_id": overview.conversation_id,
                "agent_tree": overview.agent_tree,
                "ownership_conflicts": overview.ownership_conflicts,
                "active_agents_count": overview.active_agents_count,
                "total_agents_count": overview.total_agents_count,
            }))
        }
        "temp_read" => {
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            if conversation_id
                .as_deref()
                .is_some_and(|c| c.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS)
            {
                return Err(format!(
                    "argument 'conversation_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);
            if agent_id
                .as_deref()
                .is_some_and(|a| a.chars().count() > MAX_BLACKBOARD_AGENT_CHARS)
            {
                return Err(format!(
                    "argument 'agent_id' exceeds maximum length of {MAX_BLACKBOARD_AGENT_CHARS} characters"
                ));
            }
            let requester_agent_id =
                optional_string(args, "requester_agent_id")?.map(str::to_string);
            if requester_agent_id
                .as_deref()
                .is_some_and(|a| a.chars().count() > MAX_BLACKBOARD_AGENT_CHARS)
            {
                return Err(format!(
                    "argument 'requester_agent_id' exceeds maximum length of {MAX_BLACKBOARD_AGENT_CHARS} characters"
                ));
            }
            let task_id = optional_string(args, "task_id")?.map(str::to_string);
            if task_id
                .as_deref()
                .is_some_and(|t| t.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS)
            {
                return Err(format!(
                    "argument 'task_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }
            let kind = match optional_string(args, "kind")? {
                Some(raw) => Some(parse_temp_memory_kind(raw)?),
                None => None,
            };
            let include_promoted = optional_bool(args, "include_promoted", false)?;
            let limit = optional_opt_usize_clamped(args, "limit", 1, MAX_BLACKBOARD_LIMIT)?;

            let query = TempMemoryReadQuery {
                scope: scope.map(str::to_string),
                conversation_id: conversation_id.clone(),
                agent_id,
                requester_agent_id,
                task_id,
                kind,
                include_promoted,
                limit,
            };

            let items =
                crate::brain::read_temp_memories_scoped(paths, &query, auth.allowed_scopes())
                    .map_err(|e| format!("temp_read failed: {e}"))?;

            tool_structured_result(json!({
                "action": "temp_read",
                "scope": scope,
                "conversation_id": conversation_id,
                "count": items.len(),
                "items": items,
            }))
        }
        "task_status" => {
            let conversation_id = optional_string(args, "conversation_id")?;
            if conversation_id.is_some_and(|c| c.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS) {
                return Err(format!(
                    "argument 'conversation_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }
            let agent_id = optional_string(args, "agent_id")?;
            if agent_id.is_some_and(|a| a.chars().count() > MAX_BLACKBOARD_AGENT_CHARS) {
                return Err(format!(
                    "argument 'agent_id' exceeds maximum length of {MAX_BLACKBOARD_AGENT_CHARS} characters"
                ));
            }

            let stack = crate::brain::get_task_stack_scoped(
                paths,
                scope,
                conversation_id,
                agent_id,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("task_status failed: {e}"))?;

            tool_structured_result(json!({
                "action": "task_status",
                "scope": stack.scope,
                "conversation_id": stack.conversation_id,
                "agent_id": stack.agent_id,
                "active_task": stack.active_task,
                "suspended_stack": stack.suspended_stack,
                "completed_recent": stack.completed_recent,
            }))
        }
        "check_drift" => {
            let message = require_non_empty_string(args, "message")?;
            if message.len() > MAX_BLACKBOARD_CONTENT_BYTES {
                return Err(format!(
                    "argument 'message' exceeds maximum size of {MAX_BLACKBOARD_CONTENT_BYTES} bytes"
                ));
            }
            let conversation_id = optional_string(args, "conversation_id")?.map(str::to_string);
            if conversation_id
                .as_deref()
                .is_some_and(|c| c.chars().count() > MAX_BLACKBOARD_SCOPE_CHARS)
            {
                return Err(format!(
                    "argument 'conversation_id' exceeds maximum length of {MAX_BLACKBOARD_SCOPE_CHARS} characters"
                ));
            }
            let agent_id = optional_string(args, "agent_id")?.map(str::to_string);
            if agent_id
                .as_deref()
                .is_some_and(|a| a.chars().count() > MAX_BLACKBOARD_AGENT_CHARS)
            {
                return Err(format!(
                    "argument 'agent_id' exceeds maximum length of {MAX_BLACKBOARD_AGENT_CHARS} characters"
                ));
            }
            let lang = match optional_string(args, "lang")? {
                Some(raw) => parse_drift_lang(raw)?,
                None => None,
            };

            let req = TopicDriftRequest {
                scope: scope.map(str::to_string),
                conversation_id,
                agent_id,
                message: message.to_string(),
                lang,
            };

            let assessment =
                crate::brain::check_topic_drift_scoped(paths, &req, auth.allowed_scopes())
                    .map_err(|e| format!("check_drift failed: {e}"))?;

            tool_structured_result(json!({
                "action": "check_drift",
                "on_topic": assessment.on_topic,
                "similarity_score": assessment.similarity_score,
                "drift_level": assessment.drift_level,
                "recommended_action": assessment.recommended_action,
                "active_task": assessment.active_task,
                "suspended_stack": assessment.suspended_stack,
                "matched_suspended_task_id": assessment.matched_suspended_task_id,
                "reason": assessment.reason,
                "pullback_prompt": assessment.pullback_prompt,
            }))
        }
        _ => Err(format!(
            "unknown panyaforge_blackboard_read action '{}'",
            crate::redact::redact(action)
        )),
    }
}

fn handle_brain_watch_sync(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let explicit_paths = match args.get("paths") {
        None | Some(Value::Null) => None,
        Some(Value::Array(_)) => {
            let parsed = optional_string_vec_capped(args, "paths", MAX_WATCH_PATHS)?;
            for (idx, p) in parsed.iter().enumerate() {
                if p.len() > MAX_WATCH_PATH_BYTES {
                    return Err(format!(
                        "argument 'paths[{idx}]' exceeds maximum length of {MAX_WATCH_PATH_BYTES} bytes"
                    ));
                }
            }
            Some(parsed)
        }
        Some(_) => return Err("argument 'paths' must be an array of strings".to_string()),
    };

    let namespace = optional_string(args, "namespace")?;
    if namespace.is_some_and(|ns| ns.chars().count() > MAX_WATCH_NAMESPACE_CHARS) {
        return Err(format!(
            "argument 'namespace' exceeds maximum length of {MAX_WATCH_NAMESPACE_CHARS} characters"
        ));
    }

    let mut cfg = crate::brain::load_watch_config(paths)
        .map_err(|e| format!("failed to load watch config: {e}"))?;
    if let Some(watch_paths) = explicit_paths {
        cfg.paths = watch_paths;
    }
    if let Some(ns) = namespace {
        cfg.namespace = ns.to_string();
    }
    cfg.redact_pii = optional_bool(args, "redact_pii", cfg.redact_pii)?;
    cfg.auto_patch_graph = optional_bool(args, "auto_patch_graph", cfg.auto_patch_graph)?;
    cfg.auto_patch_rag = optional_bool(args, "auto_patch_rag", cfg.auto_patch_rag)?;
    let save_config = optional_bool(args, "save_config", false)?;

    let report = crate::brain::sync_watched_paths_once(paths, &cfg)
        .map_err(|e| format!("brain watch sync failed: {e}"))?;

    if save_config {
        crate::brain::save_watch_config(paths, &cfg)
            .map_err(|e| format!("failed to save watch config: {e}"))?;
    }

    tool_structured_result(json!({
        "saved_config": save_config,
        "config": cfg,
        "report": report,
    }))
}

fn handle_graph_time_travel(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_time_travel_action(raw)?,
        None => "query",
    };
    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_PHASE26_SCOPE_CHARS)?;
    }

    let scoped_allowlist: Option<Vec<String>> = if let Some(allowed) = auth.allowed_scopes() {
        crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("graph time travel failed: {e}"))?
    } else {
        namespace.map(|ns| vec![ns.to_string()])
    };

    match action {
        "query" => {
            let query = require_non_empty_string(args, "query")?;
            check_max_chars(query, "query", MAX_TIME_TRAVEL_QUERY_CHARS)?;
            let as_of = optional_string(args, "as_of")?;
            if let Some(ts) = as_of {
                check_max_chars(ts, "as_of", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
            }
            let mode = match optional_string(args, "mode")? {
                Some(raw) => parse_graph_mode(raw)?.to_string(),
                None => "hybrid".to_string(),
            };
            let top_k =
                optional_usize_clamped(args, "top_k", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;

            let req = GraphQueryRequest {
                query: query.to_string(),
                mode,
                top_k,
                max_hops: DEFAULT_MAX_HOPS,
                namespace: namespace.map(str::to_string),
                max_context_tokens: DEFAULT_CONTEXT_TOKENS,
            };

            let resp = if auth.allowed_scopes().is_some() {
                let (snapshot, chunks) = load_graph_snapshot_in_memory(paths)?;
                crate::graphrag::search::query_graph_as_of(
                    paths,
                    &snapshot,
                    &chunks,
                    &req,
                    as_of,
                    auth.allowed_scopes(),
                )
                .map_err(|e| format!("graph time travel query failed: {e}"))?
            } else {
                crate::graphrag::query_graph_bitemporal(paths, &req, as_of, auth.allowed_scopes())
                    .map_err(|e| format!("graph time travel query failed: {e}"))?
            };
            let result_value = serde_json::to_value(&resp)
                .map_err(|e| format!("serialize graph time travel query failed: {e}"))?;
            tool_structured_result(json!({
                "action": "query",
                "as_of": as_of,
                "namespace": namespace,
                "result": result_value,
            }))
        }
        "contradictions" => {
            let report = if auth.allowed_scopes().is_some() {
                let snapshot = load_scoped_graph_for_auth(paths, scoped_allowlist.as_deref())?;
                crate::graphrag::temporal::analyze_bitemporal_graph(&snapshot)
            } else {
                crate::graphrag::graph_bitemporal_report(paths, scoped_allowlist.as_deref())
                    .map_err(|e| format!("graph bi-temporal report failed: {e}"))?
            };
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize graph bi-temporal report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "contradictions",
                "namespace": namespace,
                "report": report_value,
            }))
        }
        "diff" => {
            let diff_from = require_non_empty_string(args, "diff_from")?;
            check_max_chars(diff_from, "diff_from", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
            let diff_to = require_non_empty_string(args, "diff_to")?;
            check_max_chars(diff_to, "diff_to", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;

            let diff = if auth.allowed_scopes().is_some() {
                let snapshot = load_scoped_graph_for_auth(paths, scoped_allowlist.as_deref())?;
                crate::graphrag::temporal::diff_beliefs_between(&snapshot, diff_from, diff_to)
                    .map_err(|e| format!("graph belief diff failed: {e}"))?
            } else {
                crate::graphrag::graph_belief_diff_scoped(
                    paths,
                    diff_from,
                    diff_to,
                    scoped_allowlist.as_deref(),
                )
                .map_err(|e| format!("graph belief diff failed: {e}"))?
            };
            let diff_value = serde_json::to_value(&diff)
                .map_err(|e| format!("serialize graph belief diff failed: {e}"))?;
            tool_structured_result(json!({
                "action": "diff",
                "diff_from": diff_from,
                "diff_to": diff_to,
                "namespace": namespace,
                "diff": diff_value,
            }))
        }
        _ => Err(format!("unknown time-travel action '{action}'")),
    }
}

fn handle_brain_consolidate(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_consolidate_action(raw)?,
        None => "consolidate",
    };

    if action == "consolidate" && matches!(auth, AuthContext::Guest { .. }) {
        return Err("forbidden: admin-only tool cannot be called with a guest token".to_string());
    }

    let scope = optional_string(args, "scope")?;
    if let Some(s) = scope {
        check_max_chars(s, "scope", MAX_PHASE26_SCOPE_CHARS)?;
    }
    let namespace_arg = optional_string(args, "namespace")?;
    if let Some(ns) = namespace_arg {
        check_max_chars(ns, "namespace", MAX_PHASE26_SCOPE_CHARS)?;
    }
    let effective_scope = match (scope, namespace_arg) {
        (Some(s), Some(ns)) if s != ns => {
            return Err(
                "conflicting arguments: 'scope' and 'namespace' must match when both are provided"
                    .to_string(),
            );
        }
        (Some(s), _) => Some(s),
        (None, Some(ns)) => Some(ns),
        (None, None) => None,
    };

    match action {
        "consolidate" => {
            let commit = optional_bool(args, "commit", false)?;
            let min_cluster_size = optional_usize_clamped(
                args,
                "min_cluster_size",
                DEFAULT_CONSOLIDATION_CLUSTER_SIZE,
                MIN_CONSOLIDATION_CLUSTER_SIZE,
                MAX_CONSOLIDATION_CLUSTER_SIZE,
            )?;
            let min_similarity = optional_f64_clamped(
                args,
                "min_similarity",
                DEFAULT_CONSOLIDATION_SIMILARITY,
                MIN_CONSOLIDATION_SIMILARITY,
                MAX_CONSOLIDATION_SIMILARITY,
            )?;
            let supersede_fragments = optional_bool(args, "supersede_fragments", false)?;

            let cfg = crate::brain::ConsolidationConfig {
                scope: effective_scope.map(str::to_string),
                commit,
                min_cluster_size,
                min_similarity,
                supersede_fragments,
                ..Default::default()
            };

            let report = crate::brain::consolidate_memories_sleep(paths, &cfg)
                .map_err(|e| format!("brain consolidation failed: {e}"))?;
            let value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize brain consolidation report failed: {e}"))?;
            tool_structured_result(value)
        }
        "mine_workflows" => {
            let min_occurrences = optional_usize_clamped(
                args,
                "min_occurrences",
                DEFAULT_WORKFLOW_MIN_OCCURRENCES,
                MIN_WORKFLOW_MIN_OCCURRENCES,
                MAX_WORKFLOW_MIN_OCCURRENCES,
            )?;
            let limit = optional_usize_clamped(
                args,
                "limit",
                DEFAULT_WORKFLOW_LIMIT,
                MIN_WORKFLOW_LIMIT,
                MAX_WORKFLOW_LIMIT,
            )?;

            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(effective_scope, Some(allowed))
                    .map_err(|e| format!("workflow mining failed: {e}"))?;
            }

            let report = crate::brain::workflows::mine_recurring_workflows_scoped(
                paths,
                effective_scope,
                min_occurrences,
                limit,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("workflow mining failed: {e}"))?;
            let mut value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize workflow mining report failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("mine_workflows"));
                obj.insert("min_occurrences".to_string(), json!(min_occurrences));
                obj.insert("limit".to_string(), json!(limit));
            }
            tool_structured_result(value)
        }
        "detect_gaps" => {
            let limit = optional_usize_clamped(
                args,
                "limit",
                DEFAULT_WORKFLOW_LIMIT,
                MIN_WORKFLOW_LIMIT,
                MAX_WORKFLOW_LIMIT,
            )?;

            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(effective_scope, Some(allowed))
                    .map_err(|e| format!("knowledge gap detection failed: {e}"))?;
            }

            let report = crate::brain::workflows::detect_knowledge_gaps_scoped(
                paths,
                effective_scope,
                limit,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("knowledge gap detection failed: {e}"))?;
            let mut value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize knowledge gap report failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("detect_gaps"));
                obj.insert("limit".to_string(), json!(limit));
            }
            tool_structured_result(value)
        }
        "heal" => {
            let dry_run = optional_bool(args, "dry_run", true)?;
            if !dry_run && matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: live self-heal (dry_run=false) cannot be called with a guest token"
                        .to_string(),
                );
            }
            let auto_compact_duplicates = optional_bool(args, "auto_compact_duplicates", true)?;
            let auto_prune_expired = optional_bool(args, "auto_prune_expired", true)?;
            let auto_compile_skills = optional_bool(args, "auto_compile_skills", true)?;
            let duplicate_threshold =
                optional_f64_clamped(args, "duplicate_threshold", 0.78, 0.5, 0.99)?;
            let max_repair_briefs =
                optional_usize_clamped(args, "max_repair_briefs", 50, 1, 200)?;

            let cfg = BrainHealConfig {
                dry_run,
                scope: effective_scope.map(str::to_string),
                auto_compact_duplicates,
                auto_prune_expired,
                auto_compile_skills,
                duplicate_threshold,
                max_repair_briefs,
            };

            let report = run_brain_heal_scoped(paths, &cfg, auth.allowed_scopes())
                .map_err(|e| format!("brain self-heal failed: {e}"))?;
            let mut value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize brain health report failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("heal"));
            }
            tool_structured_result(value)
        }
        _ => Err(format!("unknown brain consolidate action '{action}'")),
    }
}

fn handle_brain_skills(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_brain_skills_action(raw)?,
        None => "mine",
    };
    let scope = optional_string(args, "scope")?;
    if let Some(s) = scope {
        check_max_chars(s, "scope", MAX_PHASE26_SCOPE_CHARS)?;
    }
    let client_name = optional_string(args, "client_name")?;
    if let Some(cn) = client_name {
        check_max_chars(cn, "client_name", MAX_PHASE26_SCOPE_CHARS)?;
    }
    let client_supports_video = optional_opt_bool(args, "client_supports_video")?;
    let client_supports_images = optional_opt_bool(args, "client_supports_images")?;

    let is_guest = matches!(auth, AuthContext::Guest { .. });
    let (local_ai, capabilities) = crate::brain::resolve_ingestion_route_and_capabilities(
        paths,
        client_name,
        client_supports_video,
        client_supports_images,
        None,
        true,
    );
    let connected_ai_val = if is_guest {
        Value::Null
    } else {
        serde_json::to_value(&local_ai)
            .map_err(|e| format!("serialize connected_local_ai failed: {e}"))?
    };
    let capabilities_val = serde_json::to_value(&capabilities)
        .map_err(|e| format!("serialize capabilities failed: {e}"))?;

    match action {
        "mine" => {
            let save = optional_bool(args, "save", false)?;
            if save && is_guest {
                return Err(
                    "forbidden: guest token cannot save mined skills (save: true is admin-only)"
                        .to_string(),
                );
            }
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(scope, Some(allowed))
                    .map_err(|e| format!("brain skills failed: {e}"))?;
            }

            let mined = crate::brain::mine_procedural_skills(paths, scope, auth.allowed_scopes())
                .map_err(|e| format!("brain skills mining failed: {e}"))?;

            let (skills, saved_path) = if save {
                let mut merged =
                    crate::brain::upsert_merge_skills(paths, &mined, auth.allowed_scopes())
                        .map_err(|e| format!("failed to save mined skills: {e}"))?;
                merged.retain(|s| {
                    s.level != crate::brain::SkillLevel::Lv0Quarantined
                        && s.status != crate::brain::SkillStatus::Quarantined
                });
                if let Some(target_scope) = scope {
                    merged.retain(|s| s.scope.trim().eq_ignore_ascii_case(target_scope));
                }
                (
                    merged,
                    Some(crate::brain::skills_file_path(paths).display().to_string()),
                )
            } else {
                (mined, None)
            };

            let skills_value = serde_json::to_value(&skills)
                .map_err(|e| format!("serialize mined skills failed: {e}"))?;
            tool_structured_result(json!({
                "action": "mine",
                "scope": scope,
                "saved": save,
                "saved_path": saved_path,
                "count": skills.len(),
                "skills": skills_value,
                "ai_route_used": capabilities.ai_route_used,
                "connected_local_ai": connected_ai_val,
                "capabilities": capabilities_val,
                "capability_notice": capabilities.capability_notice,
            }))
        }
        "list" => {
            let include_drafts = optional_bool(args, "include_drafts", false)?;
            if include_drafts && is_guest {
                return Err(
                    "forbidden: include_drafts=true on panyaforge_brain_skills requires master or local access"
                        .to_string(),
                );
            }
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(scope, auth.allowed_scopes())
                    .map_err(|e| format!("brain skills failed: {e}"))?;

            let persisted = crate::brain::load_mined_skills(paths, effective_scopes.as_deref())
                .map_err(|e| format!("failed to load persisted skills: {e}"))?;
            let mined = crate::brain::mine_procedural_skills(paths, scope, auth.allowed_scopes())
                .map_err(|e| format!("brain skills mining failed: {e}"))?;
            let skills = merge_skills_in_memory(persisted, mined, scope);
            let skill_nodes = crate::brain::build_skill_graph_nodes(paths, &skills)
                .map_err(|e| format!("failed to build skill graph nodes: {e}"))?;
            let drafts = if include_drafts && !is_guest {
                crate::brain::load_video_skill_drafts(paths, scope)
                    .map_err(|e| format!("failed to load video skill drafts: {e}"))?
            } else {
                Vec::new()
            };

            let skills_value = serde_json::to_value(&skills)
                .map_err(|e| format!("serialize skills failed: {e}"))?;
            let nodes_value = serde_json::to_value(&skill_nodes)
                .map_err(|e| format!("serialize skill nodes failed: {e}"))?;
            let drafts_value = serde_json::to_value(&drafts)
                .map_err(|e| format!("serialize video skill drafts failed: {e}"))?;
            tool_structured_result(json!({
                "action": "list",
                "scope": scope,
                "count": skills.len(),
                "skills": skills_value,
                "skill_nodes": nodes_value,
                "drafts_count": drafts.len(),
                "drafts": drafts_value,
                "ai_route_used": capabilities.ai_route_used,
                "connected_local_ai": connected_ai_val,
                "capabilities": capabilities_val,
                "capability_notice": capabilities.capability_notice,
            }))
        }
        "ingest_video" => {
            if is_guest {
                return Err(
                    "forbidden: action 'ingest_video' on panyaforge_brain_skills requires master or local access"
                        .to_string(),
                );
            }
            let source_uri = optional_string(args, "source_uri")?.map(str::to_string);
            if let Some(uri) = source_uri.as_deref() {
                check_max_chars(uri, "source_uri", 2048)?;
            }
            let transcript = optional_string(args, "transcript")?.map(str::to_string);
            if transcript.as_deref().is_some_and(|t| t.len() > 1_048_576) {
                return Err(
                    "argument 'transcript' exceeds maximum size of 1048576 bytes".to_string(),
                );
            }
            let title = optional_string(args, "title")?.map(str::to_string);
            if let Some(t) = title.as_deref() {
                check_max_chars(t, "title", 512)?;
            }
            let allow_network = optional_bool(args, "allow_network", false)?;
            let provenance = match optional_string(args, "provenance")? {
                Some(raw) => Some(parse_skill_provenance(raw)?),
                None => None,
            };
            let keyframes = parse_mcp_keyframes(args)?;
            crate::brain::video_skill::validate_video_keyframes(&keyframes)
                .map_err(|e| format!("invalid keyframes: {e}"))?;
            let keyframe_count = keyframes.len();
            let normalized_scope = scope
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("default")
                .to_string();
            let steps = optional_string_vec_capped(args, "steps", 16)?;
            let pitfalls = optional_string_vec_capped(args, "pitfalls", 16)?;
            let preconditions = optional_string_vec_capped(args, "preconditions", 16)?;
            let verification_checks =
                optional_string_vec_capped(args, "verification_checks", 16)?;
            let trigger_keywords = optional_string_vec_capped(args, "trigger_keywords", 16)?;

            let redacted_transcript = transcript
                .as_deref()
                .map(|t| crate::redact::redact_secrets(t).0);

            let draft = if steps.is_empty() {
                let req = crate::brain::VideoIngestRequest {
                    source_uri: source_uri.clone(),
                    transcript: transcript.clone(),
                    keyframes,
                    provenance,
                    scope: Some(normalized_scope.clone()),
                    title_hint: title.clone(),
                    allow_network,
                    ..Default::default()
                };
                let mut draft = crate::brain::ingest_video_skill_blocking(paths, &req)
                    .map_err(|e| format!("video skill ingest failed: {e}"))?;

                let mut modified = false;
                if !pitfalls.is_empty() {
                    draft.pitfalls = pitfalls.into_iter().take(5).collect();
                    modified = true;
                }
                if !preconditions.is_empty() {
                    draft.preconditions = preconditions.into_iter().take(4).collect();
                    modified = true;
                }
                if !verification_checks.is_empty() {
                    draft.verification_checks =
                        verification_checks.into_iter().take(4).collect();
                    modified = true;
                }
                if !trigger_keywords.is_empty() {
                    draft.trigger_keywords = trigger_keywords.into_iter().take(6).collect();
                    modified = true;
                }
                if modified {
                    draft.redaction_hits += redact_video_draft_in_place(&mut draft);
                    let mut flags: std::collections::BTreeSet<String> =
                        draft.safety_flags.iter().cloned().collect();
                    flags.extend(lint_video_draft_with_transcript(
                        &draft,
                        redacted_transcript.as_deref(),
                    ));
                    draft.safety_flags = flags.into_iter().collect();
                    draft.level = crate::brain::SkillLevel::Lv0Quarantined;
                    crate::brain::save_video_skill_draft(paths, &draft)
                        .map_err(|e| format!("failed to save video skill draft: {e}"))?;
                }
                draft
            } else {
                let raw_uri = source_uri.as_deref().unwrap_or("").trim();
                if raw_uri.chars().any(char::is_control) {
                    return Err("argument 'source_uri' must not contain control characters".to_string());
                }
                let (clean_uri, uri_hits) = crate::redact::redact_secrets(raw_uri);
                let transcript_hits = transcript
                    .as_deref()
                    .map(|t| crate::redact::redact_secrets(t).1)
                    .unwrap_or(0);
                let effective_provenance = match provenance
                    .unwrap_or(crate::brain::SkillProvenance::ExternalVideo)
                {
                    crate::brain::SkillProvenance::MinedSession => {
                        crate::brain::SkillProvenance::ExternalVideo
                    }
                    other => other,
                };
                let mut proof_refs = Vec::new();
                if let Some(ref rt) = redacted_transcript {
                    for (t_sec, text) in crate::brain::parse_timed_transcript_lines(rt)
                        .into_iter()
                        .take(8)
                    {
                        proof_refs.push(crate::brain::ProofRef {
                            t_sec,
                            source_uri: clean_uri.clone(),
                            caption: crate::config::truncate_chars(&text, 240),
                        });
                    }
                }
                if proof_refs.is_empty() {
                    for kf in keyframes.iter().take(8) {
                        proof_refs.push(crate::brain::ProofRef {
                            t_sec: kf.t_sec,
                            source_uri: clean_uri.clone(),
                            caption: format!(
                                "Keyframe at {:02}:{:02}",
                                kf.t_sec / 60,
                                kf.t_sec % 60
                            ),
                        });
                    }
                }
                let raw_title = title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| {
                        (!clean_uri.is_empty()).then(|| clean_uri.clone())
                    })
                    .unwrap_or_else(|| "Distilled Video Skill".to_string());

                let mut draft = crate::brain::VideoSkillDraft {
                    id: format!(
                        "vskill-{}",
                        &uuid::Uuid::new_v4().simple().to_string()[..12]
                    ),
                    title: crate::config::truncate_chars(&raw_title, 80),
                    scope: normalized_scope,
                    provenance: effective_provenance,
                    source_uri: clean_uri,
                    source_published_at: None,
                    video_sha256: None,
                    domain_lobe: 0,
                    trigger_keywords: trigger_keywords.into_iter().take(6).collect(),
                    preconditions: preconditions.into_iter().take(4).collect(),
                    steps: steps.into_iter().take(8).collect(),
                    pitfalls: pitfalls.into_iter().take(5).collect(),
                    verification_checks: verification_checks.into_iter().take(4).collect(),
                    proof_refs,
                    tool_versions: Vec::new(),
                    redaction_hits: uri_hits + transcript_hits,
                    safety_flags: Vec::new(),
                    level: crate::brain::SkillLevel::Lv0Quarantined,
                    created_at: chrono::Utc::now().to_rfc3339(),
                };
                draft.redaction_hits += redact_video_draft_in_place(&mut draft);
                draft.safety_flags =
                    lint_video_draft_with_transcript(&draft, redacted_transcript.as_deref());
                draft.level = crate::brain::SkillLevel::Lv0Quarantined;
                crate::brain::save_video_skill_draft(paths, &draft)
                    .map_err(|e| format!("failed to save video skill draft: {e}"))?;
                draft
            };

            let untrusted_media_prompt = crate::brain::build_untrusted_media_prompt(
                &draft,
                redacted_transcript.as_deref(),
                keyframe_count,
            );
            let draft_val = serde_json::to_value(&draft)
                .map_err(|e| format!("serialize video skill draft failed: {e}"))?;
            tool_structured_result(json!({
                "action": "ingest_video",
                "draft": draft_val,
                "untrusted_media_prompt": untrusted_media_prompt,
                "ai_route_used": capabilities.ai_route_used,
                "connected_local_ai": connected_ai_val,
                "capabilities": capabilities_val,
                "capability_notice": capabilities.capability_notice,
            }))
        }
        "approve" => {
            if is_guest {
                return Err(
                    "forbidden: action 'approve' on panyaforge_brain_skills requires master or local access"
                        .to_string(),
                );
            }
            let draft_id = require_non_empty_string(args, "draft_id")?;
            check_max_chars(draft_id, "draft_id", MAX_PHASE26_SCOPE_CHARS)?;
            let provenance = match optional_string(args, "provenance")? {
                Some(raw) => Some(parse_skill_provenance(raw)?),
                None => None,
            };
            let confirm_safety_flags = optional_bool(args, "confirm_safety_flags", false)?;
            let (skill, skill_node) = crate::brain::approve_video_skill_draft(
                paths,
                draft_id,
                provenance,
                confirm_safety_flags,
            )
            .map_err(|e| format!("approve video skill draft failed: {e}"))?;

            tool_structured_result(json!({
                "action": "approve",
                "skill": skill,
                "skill_node": skill_node,
            }))
        }
        "report_outcome" => {
            if is_guest && !auth.can_write() {
                return Err("forbidden: read-only guest token cannot modify brain data".to_string());
            }
            let skill_id = require_non_empty_string(args, "skill_id")?;
            check_max_chars(skill_id, "skill_id", MAX_PHASE26_SCOPE_CHARS)?;
            let outcome = require_non_empty_string(args, "outcome")?;
            let normalized_outcome = outcome.to_ascii_lowercase();
            if !matches!(normalized_outcome.as_str(), "worked" | "outdated") {
                return Err(format!(
                    "unknown skill outcome '{}'; valid values: worked, outdated",
                    crate::redact::redact(outcome)
                ));
            }
            let session_id = match optional_string(args, "session_id")? {
                Some(s) => {
                    check_max_chars(s, "session_id", MAX_PHASE26_SCOPE_CHARS)?;
                    s
                }
                None => "mcp-default",
            };
            let (skill, skill_node) = crate::brain::report_skill_outcome(
                paths,
                skill_id,
                &normalized_outcome,
                Some(session_id),
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("report skill outcome failed: {e}"))?;

            tool_structured_result(json!({
                "action": "report_outcome",
                "skill": skill,
                "skill_node": skill_node,
            }))
        }
        "export_md" => {
            let skill_id = require_non_empty_string(args, "skill_id")?;
            check_max_chars(skill_id, "skill_id", MAX_PHASE26_SCOPE_CHARS)?;
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(scope, Some(allowed))
                    .map_err(|e| format!("export_md failed: {e}"))?;
            }

            let persisted_all = crate::brain::load_mined_skills(paths, None)
                .map_err(|e| format!("failed to load skills: {e}"))?;
            let target_skill = if let Some(found) =
                persisted_all.into_iter().find(|s| s.id == skill_id)
            {
                if let Some(allowed) = auth.allowed_scopes() {
                    crate::brain::tokens::narrow_scopes(Some(&found.scope), Some(allowed))
                        .map_err(|e| format!("export_md failed: {e}"))?;
                }
                found
            } else {
                let mined =
                    crate::brain::mine_procedural_skills(paths, None, auth.allowed_scopes())
                        .map_err(|e| format!("failed to mine skills: {e}"))?;
                mined
                    .into_iter()
                    .find(|s| s.id == skill_id)
                    .ok_or_else(|| format!("skill '{skill_id}' not found"))?
            };

            if target_skill.level == crate::brain::SkillLevel::Lv0Quarantined
                || target_skill.status == crate::brain::SkillStatus::Quarantined
            {
                return Err(format!(
                    "cannot export quarantined Lv.0 skill '{skill_id}'"
                ));
            }

            let markdown = crate::brain::render_skill_markdown(&target_skill);
            let mut structured = json!({
                "action": "export_md",
                "skill_id": target_skill.id,
                "filename": "SKILL.md",
                "markdown": markdown,
            });
            redact_json_value(&mut structured);
            let safe_md = structured["markdown"]
                .as_str()
                .unwrap_or_default()
                .to_string();
            Ok(json!({
                "content": [
                    {
                        "type": "text",
                        "text": safe_md
                    }
                ],
                "structuredContent": structured
            }))
        }
        other => Err(format!("unknown brain skills action '{other}'")),
    }
}

fn merge_skills_in_memory(
    persisted: Vec<crate::brain::SkillPlaybook>,
    mined: Vec<crate::brain::SkillPlaybook>,
    scope: Option<&str>,
) -> Vec<crate::brain::SkillPlaybook> {
    let mut quarantined_ids = HashSet::new();
    let mut quarantined_titles = HashSet::new();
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

    merged.retain(|s| {
        s.level != crate::brain::SkillLevel::Lv0Quarantined
            && s.status != crate::brain::SkillStatus::Quarantined
    });
    if let Some(target_scope) = scope.map(str::trim).filter(|s| !s.is_empty()) {
        merged.retain(|s| s.scope.trim().eq_ignore_ascii_case(target_scope));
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

fn redact_video_draft_in_place(draft: &mut crate::brain::VideoSkillDraft) -> usize {
    let mut hits = 0usize;
    let (t, c) = crate::redact::redact_secrets(&draft.title);
    draft.title = t;
    hits += c;
    let (u, c) = crate::redact::redact_secrets(&draft.source_uri);
    draft.source_uri = u;
    hits += c;
    for vec_field in [
        &mut draft.trigger_keywords,
        &mut draft.preconditions,
        &mut draft.steps,
        &mut draft.pitfalls,
        &mut draft.verification_checks,
        &mut draft.tool_versions,
    ] {
        for item in vec_field.iter_mut() {
            let (clean, c) = crate::redact::redact_secrets(item);
            *item = clean;
            hits += c;
        }
    }
    for pr in &mut draft.proof_refs {
        let (su, c1) = crate::redact::redact_secrets(&pr.source_uri);
        let (cap, c2) = crate::redact::redact_secrets(&pr.caption);
        pr.source_uri = su;
        pr.caption = cap;
        hits += c1 + c2;
    }
    hits
}

fn lint_video_draft_with_transcript(
    draft: &crate::brain::VideoSkillDraft,
    transcript: Option<&str>,
) -> Vec<String> {
    let mut slices: Vec<&str> = Vec::new();
    slices.push(&draft.title);
    for s in &draft.preconditions {
        slices.push(s);
    }
    for s in &draft.steps {
        slices.push(s);
    }
    for s in &draft.pitfalls {
        slices.push(s);
    }
    for s in &draft.verification_checks {
        slices.push(s);
    }
    for pr in &draft.proof_refs {
        slices.push(&pr.caption);
    }
    if let Some(raw) = transcript {
        slices.push(raw);
    }
    crate::brain::lint_skill_safety_flags(&slices)
}

fn parse_mcp_keyframes(args: &Map<String, Value>) -> Result<Vec<crate::brain::VideoKeyframeInput>, String> {
    match args.get("keyframes") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            if items.len() > 12 {
                return Err(format!(
                    "argument 'keyframes' exceeds maximum of 12 items (got {})",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let obj = item.as_object().ok_or_else(|| {
                    format!("argument 'keyframes[{idx}]' must be an object with t_sec and data_url")
                })?;
                let t_sec = obj
                    .get("t_sec")
                    .and_then(Value::as_u64)
                    .ok_or_else(|| format!("argument 'keyframes[{idx}].t_sec' must be a non-negative integer"))?;
                let data_url = obj
                    .get("data_url")
                    .and_then(Value::as_str)
                    .ok_or_else(|| format!("argument 'keyframes[{idx}].data_url' must be a string"))?;
                if data_url.contains('\0') {
                    return Err(format!("argument 'keyframes[{idx}].data_url' must not contain NUL bytes"));
                }
                if data_url.len() > 524_288 {
                    return Err(format!(
                        "argument 'keyframes[{idx}].data_url' exceeds maximum size of 524288 bytes"
                    ));
                }
                let valid_prefix = data_url.starts_with("data:image/jpeg;base64,")
                    || data_url.starts_with("data:image/png;base64,")
                    || data_url.starts_with("data:image/webp;base64,");
                if !valid_prefix {
                    return Err(format!(
                        "argument 'keyframes[{idx}].data_url' must start with data:image/{{jpeg,png,webp}};base64,"
                    ));
                }
                out.push(crate::brain::VideoKeyframeInput {
                    t_sec,
                    data_url: data_url.to_string(),
                });
            }
            Ok(out)
        }
        Some(_) => Err("argument 'keyframes' must be an array of {t_sec, data_url} objects".to_string()),
    }
}

fn handle_rag_agentic(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?;
    check_max_chars(query, "query", MAX_PHASE27_QUERY_CHARS)?;
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_AGENTIC_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let max_hops = optional_usize_clamped(
        args,
        "max_hops",
        DEFAULT_AGENTIC_MAX_HOPS,
        MIN_AGENTIC_MAX_HOPS,
        MAX_AGENTIC_MAX_HOPS,
    )?;
    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_PHASE27_NAMESPACE_CHARS)?;
    }
    let max_context_tokens = optional_usize_clamped(
        args,
        "max_context_tokens",
        DEFAULT_AGENTIC_CONTEXT_TOKENS,
        MIN_AGENTIC_CONTEXT_TOKENS,
        MAX_AGENTIC_CONTEXT_TOKENS,
    )?;
    let use_maxsim_rerank = optional_bool(args, "use_maxsim_rerank", true)?;
    let use_raptor_context = optional_bool(args, "use_raptor_context", true)?;

    if let Some(allowed) = auth.allowed_scopes() {
        crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("agentic rag query failed: {e}"))?;
    }

    let req = crate::rag::AgenticRagRequest {
        query: query.to_string(),
        top_k,
        max_hops,
        namespace: namespace.map(str::to_string),
        max_context_tokens,
        use_maxsim_rerank,
        use_raptor_context,
    };

    let resp = crate::rag::query_rag_agentic_scoped(paths, &req, auth.allowed_scopes())
        .map_err(|e| format!("agentic rag query failed: {e}"))?;
    let value = serde_json::to_value(&resp)
        .map_err(|e| format!("serialize agentic rag response failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_raptor_query(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_raptor_action(raw)?,
        None => "query",
    };
    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_PHASE27_NAMESPACE_CHARS)?;
    }

    match action {
        "build" => {
            if matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: admin-only action cannot be called with a guest token".to_string(),
                );
            }
            let tree = crate::rag::build_raptor_index(paths)
                .map_err(|e| format!("raptor build failed: {e}"))?;
            let total_nodes = tree.nodes.len();
            let mut value = serde_json::to_value(&tree)
                .map_err(|e| format!("serialize raptor tree failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("build"));
                obj.insert("total_nodes".to_string(), json!(total_nodes));
            }
            tool_structured_result(value)
        }
        "query" => {
            let query = require_non_empty_string(args, "query")?;
            check_max_chars(query, "query", MAX_PHASE27_QUERY_CHARS)?;
            let top_k =
                optional_usize_clamped(args, "top_k", DEFAULT_RAPTOR_TOP_K, MIN_TOP_K, MAX_TOP_K)?;

            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
                    .map_err(|e| format!("raptor query failed: {e}"))?;
            }

            let resp = crate::rag::query_raptor_scoped(
                paths,
                query,
                top_k,
                namespace,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("raptor query failed: {e}"))?;
            let mut value = serde_json::to_value(&resp)
                .map_err(|e| format!("serialize raptor query failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("query"));
                obj.insert("namespace".to_string(), json!(namespace));
                obj.insert("top_k".to_string(), json!(top_k));
            }
            tool_structured_result(value)
        }
        _ => Err(format!("unknown raptor action '{action}'")),
    }
}

fn load_code_impact_or_empty(
    paths: &StorePaths,
) -> Result<(bool, crate::graphrag::code_impact::CodeImpactIndex), String> {
    let index_opt = crate::graphrag::load_code_impact(paths)
        .map_err(|e| format!("code impact index load failed: {e}"))?;
    Ok(match index_opt {
        Some(index) => (true, index),
        None => (false, crate::graphrag::code_impact::CodeImpactIndex::default()),
    })
}

fn handle_code_impact(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_code_impact_action(raw)?,
        None => "blast_radius",
    };

    if action == "build" {
        if matches!(auth, AuthContext::Guest { .. }) {
            return Err(
                "forbidden: admin-only action cannot be called with a guest token".to_string(),
            );
        }
    } else if let Some(allowed) = auth.allowed_scopes() {
        crate::brain::tokens::narrow_scopes(None, Some(allowed))
            .map_err(|e| format!("code impact failed: {e}"))?;
    }

    match action {
        "build" => {
            let validated_repo_dir = match optional_string(args, "repo_dir")? {
                Some(raw) => Some(validate_repo_dir(raw)?),
                None => None,
            };
            let repo_path = validated_repo_dir.as_deref().map(Path::new);
            let index = crate::graphrag::build_and_save_code_impact(paths, repo_path)
                .map_err(|e| format!("code impact build failed: {e}"))?;
            let index_value = serde_json::to_value(&index)
                .map_err(|e| format!("serialize code impact index failed: {e}"))?;
            tool_structured_result(json!({
                "action": "build",
                "repo_dir": validated_repo_dir,
                "index": index_value,
            }))
        }
        "blast_radius" => {
            let target = require_non_empty_string(args, "target")?;
            check_max_chars(target, "target", MAX_PHASE28_TARGET_CHARS)?;
            let max_hops = optional_usize_clamped(
                args,
                "max_hops",
                DEFAULT_CODE_IMPACT_MAX_HOPS,
                MIN_CODE_IMPACT_MAX_HOPS,
                MAX_CODE_IMPACT_MAX_HOPS,
            )?;
            let report = crate::graphrag::query_code_blast_radius(paths, target, max_hops)
                .map_err(|e| format!("code blast radius query failed: {e}"))?;
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize code blast radius report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "blast_radius",
                "target": target,
                "max_hops": max_hops,
                "report": report_value,
            }))
        }
        "orphans" => {
            let limit = optional_usize_clamped(
                args,
                "limit",
                DEFAULT_CODE_IMPACT_LIMIT,
                MIN_CODE_IMPACT_LIMIT,
                MAX_CODE_IMPACT_LIMIT,
            )?;
            let index_opt = crate::graphrag::load_code_impact(paths)
                .map_err(|e| format!("code impact index load failed: {e}"))?;
            let (indexed, orphans) = match index_opt {
                Some(index) => {
                    let found = crate::graphrag::find_orphan_symbols(&index, limit);
                    (true, found)
                }
                None => (false, Vec::new()),
            };
            let orphans_value = serde_json::to_value(&orphans)
                .map_err(|e| format!("serialize orphan symbols failed: {e}"))?;
            tool_structured_result(json!({
                "action": "orphans",
                "indexed": indexed,
                "limit": limit,
                "count": orphans.len(),
                "orphans": orphans_value,
            }))
        }
        "hotspots" => {
            let top_k = optional_usize_clamped(
                args,
                "top_k",
                DEFAULT_CODE_IMPACT_TOP_K,
                MIN_CODE_IMPACT_TOP_K,
                MAX_CODE_IMPACT_TOP_K,
            )?;
            let (indexed, index) = load_code_impact_or_empty(paths)?;
            let report = crate::graphrag::code_impact::compute_repo_hotspots(&index, top_k);
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize repo hotspots report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "hotspots",
                "indexed": indexed,
                "top_k": top_k,
                "report": report_value,
            }))
        }
        "recommend_tests" => {
            let changed_files = require_non_empty_string_vec(
                args,
                "changed_files",
                MAX_CODE_IMPACT_CHANGED_FILES,
                MAX_PHASE28_TARGET_CHARS,
            )?;
            let max_hops = optional_usize_clamped(
                args,
                "max_hops",
                DEFAULT_CODE_IMPACT_MAX_HOPS,
                MIN_CODE_IMPACT_MAX_HOPS,
                MAX_CODE_IMPACT_MAX_HOPS,
            )?;
            let (indexed, index) = load_code_impact_or_empty(paths)?;
            let report = crate::graphrag::code_impact::recommend_tests_for_changed_files(
                &index,
                &changed_files,
                max_hops,
            );
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize test selection report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "recommend_tests",
                "indexed": indexed,
                "changed_files": changed_files,
                "max_hops": max_hops,
                "report": report_value,
            }))
        }
        "trace" => {
            let from = require_non_empty_string(args, "from")?;
            check_max_chars(from, "from", MAX_PHASE28_TARGET_CHARS)?;
            let to = require_non_empty_string(args, "to")?;
            check_max_chars(to, "to", MAX_PHASE28_TARGET_CHARS)?;
            let max_hops = optional_usize_clamped(
                args,
                "max_hops",
                DEFAULT_CODE_IMPACT_MAX_HOPS,
                MIN_CODE_IMPACT_MAX_HOPS,
                MAX_CODE_IMPACT_MAX_HOPS,
            )?;
            let (indexed, index) = load_code_impact_or_empty(paths)?;
            let report =
                crate::graphrag::code_impact::trace_symbol_call_chain(&index, from, to, max_hops);
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize call chain report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "trace",
                "indexed": indexed,
                "from": from,
                "to": to,
                "max_hops": max_hops,
                "report": report_value,
            }))
        }
        _ => Err(format!("unknown code impact action '{action}'")),
    }
}

fn handle_explain_why(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let topic = require_non_empty_string(args, "topic")?;
    check_max_chars(topic, "topic", MAX_PHASE28_TOPIC_CHARS)?;
    let scope = optional_string(args, "scope")?;
    if let Some(s) = scope {
        check_max_chars(s, "scope", MAX_PHASE28_SCOPE_CHARS)?;
    }

    if let Some(allowed) = auth.allowed_scopes() {
        crate::brain::tokens::narrow_scopes(scope, Some(allowed))
            .map_err(|e| format!("explain why failed: {e}"))?;
    }

    let explanation =
        crate::graphrag::explain_decision_why_scoped(paths, topic, scope, auth.allowed_scopes())
            .map_err(|e| format!("explain why failed: {e}"))?;
    let value = serde_json::to_value(&explanation)
        .map_err(|e| format!("serialize why explanation failed: {e}"))?;
    tool_structured_result(value)
}

// ============================================================================
// Phase 29 Tool Handlers (Closed-Loop Retrieval Feedback & Self-Improving Flywheel)
// ============================================================================

fn handle_feedback_log(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_feedback_log_action(raw)?,
        None => "log",
    };
    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_PHASE29_NAMESPACE_CHARS)?;
    }

    match action {
        "log" => {
            if !auth.can_write() {
                return Err(
                    "forbidden: read-only guest token cannot modify brain data".to_string(),
                );
            }
            validate_guest_write_namespace(namespace, auth, "feedback_log")?;

            let kind_raw = require_non_empty_string(args, "kind")?;
            let kind = parse_feedback_kind(kind_raw)?;
            let query = require_non_empty_string(args, "query")?;
            check_max_chars(query, "query", MAX_PHASE29_QUERY_CHARS)?;

            let expected_answer = optional_string(args, "expected_answer")?;
            if let Some(ans) = expected_answer {
                check_max_chars(ans, "expected_answer", MAX_PHASE29_ANSWER_CHARS)?;
            }
            let bad_answer = optional_string(args, "bad_answer")?;
            if let Some(ans) = bad_answer {
                check_max_chars(ans, "bad_answer", MAX_PHASE29_ANSWER_CHARS)?;
            }
            let correct_chunk_ids =
                optional_string_vec_capped(args, "correct_chunk_ids", MAX_PHASE29_CHUNK_IDS)?;
            for (idx, cid) in correct_chunk_ids.iter().enumerate() {
                check_max_chars(
                    cid,
                    &format!("correct_chunk_ids[{idx}]"),
                    MAX_PHASE29_CHUNK_ID_CHARS,
                )?;
            }
            let wrong_chunk_ids =
                optional_string_vec_capped(args, "wrong_chunk_ids", MAX_PHASE29_CHUNK_IDS)?;
            for (idx, cid) in wrong_chunk_ids.iter().enumerate() {
                check_max_chars(
                    cid,
                    &format!("wrong_chunk_ids[{idx}]"),
                    MAX_PHASE29_CHUNK_ID_CHARS,
                )?;
            }
            let top_score =
                optional_opt_f64_clamped(args, "top_score", -1_000.0, 1_000_000.0)?;
            let agent_id = optional_string(args, "agent_id")?;
            if let Some(aid) = agent_id {
                check_max_chars(aid, "agent_id", MAX_PHASE29_AGENT_CHARS)?;
            }
            let note = optional_string(args, "note")?;
            if let Some(n) = note {
                check_max_chars(n, "note", MAX_PHASE29_NOTE_CHARS)?;
            }

            let req = LogFeedbackRequest {
                kind,
                query: query.to_string(),
                namespace: namespace.map(str::to_string),
                expected_answer: expected_answer.map(str::to_string),
                correct_chunk_ids,
                wrong_chunk_ids,
                bad_answer: bad_answer.map(str::to_string),
                top_score,
                agent_id: agent_id.map(str::to_string),
                note: note.map(str::to_string),
            };

            let event = crate::bridge::flywheel::log_retrieval_feedback_scoped(
                paths,
                req,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("feedback log failed: {e}"))?;

            tool_structured_result(json!({
                "action": "log",
                "logged": true,
                "event": event,
            }))
        }
        "list" => {
            let kind = match optional_string(args, "kind")? {
                Some(raw) => Some(parse_feedback_kind(raw)?),
                None => None,
            };
            let kind_label = kind.as_ref().map(FeedbackKind::as_str);
            let limit = optional_usize_clamped(
                args,
                "limit",
                DEFAULT_FEEDBACK_LIST_LIMIT,
                MIN_FEEDBACK_LIST_LIMIT,
                MAX_FEEDBACK_LIST_LIMIT,
            )?;

            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
                    .map_err(|e| format!("feedback list failed: {e}"))?;
            }

            let events = crate::bridge::flywheel::list_retrieval_feedback_scoped(
                paths,
                namespace,
                kind,
                limit,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("feedback list failed: {e}"))?;

            tool_structured_result(json!({
                "action": "list",
                "namespace": namespace,
                "kind": kind_label,
                "limit": limit,
                "count": events.len(),
                "events": events,
            }))
        }
        _ => Err(format!("unknown feedback log action '{action}'")),
    }
}

fn handle_flywheel_run(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_flywheel_action(raw)?,
        None => "run",
    };
    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_PHASE29_NAMESPACE_CHARS)?;
    }

    match action {
        "run" => {
            if matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: admin-only action cannot be called with a guest token".to_string(),
                );
            }
            let max_eval_cases = optional_usize_clamped(
                args,
                "max_eval_cases",
                DEFAULT_FLYWHEEL_EVAL_CASES,
                MIN_FLYWHEEL_EVAL_CASES,
                MAX_FLYWHEEL_EVAL_CASES,
            )?;
            let min_gain_threshold = optional_f64_clamped(
                args,
                "min_gain_threshold",
                DEFAULT_FLYWHEEL_MIN_GAIN,
                MIN_FLYWHEEL_MIN_GAIN,
                MAX_FLYWHEEL_MIN_GAIN,
            )?;
            let write_datasets = optional_bool(args, "write_datasets", true)?;
            let dry_run = optional_bool(args, "dry_run", false)?;

            let cfg = FlywheelRunConfig {
                namespace: namespace.map(str::to_string),
                max_eval_cases,
                min_gain_threshold,
                write_datasets,
                dry_run,
            };
            let report = crate::bridge::flywheel::run_flywheel_cycle(paths, cfg)
                .map_err(|e| format!("flywheel run failed: {e}"))?;
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize flywheel report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "run",
                "namespace": namespace,
                "max_eval_cases": max_eval_cases,
                "min_gain_threshold": min_gain_threshold,
                "write_datasets": write_datasets,
                "dry_run": dry_run,
                "report": report_value,
            }))
        }
        "mine" => {
            let write_datasets = optional_bool(args, "write_datasets", false)?;
            let dry_run = optional_bool(args, "dry_run", false)?;
            let persist_datasets = write_datasets && !dry_run;
            if persist_datasets && matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: admin-only action cannot be called with a guest token".to_string(),
                );
            }
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
                    .map_err(|e| format!("flywheel mine failed: {e}"))?;
            }
            let mined = crate::bridge::flywheel::mine_hard_negatives_scoped(
                paths,
                namespace,
                persist_datasets,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("flywheel mine failed: {e}"))?;
            let mined_value = serde_json::to_value(&mined)
                .map_err(|e| format!("serialize mined flywheel data failed: {e}"))?;
            tool_structured_result(json!({
                "action": "mine",
                "namespace": namespace,
                "write_datasets": persist_datasets,
                "dry_run": dry_run,
                "mined": mined_value,
            }))
        }
        "ledger" => {
            let limit = optional_usize_clamped(
                args,
                "limit",
                DEFAULT_FLYWHEEL_LEDGER_LIMIT,
                MIN_FLYWHEEL_LEDGER_LIMIT,
                MAX_FLYWHEEL_LEDGER_LIMIT,
            )?;
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
                    .map_err(|e| format!("flywheel ledger failed: {e}"))?;
            }
            let entries = crate::bridge::flywheel::list_flywheel_ledger_scoped(
                paths,
                limit,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("flywheel ledger failed: {e}"))?;
            tool_structured_result(json!({
                "action": "ledger",
                "limit": limit,
                "count": entries.len(),
                "entries": entries,
            }))
        }
        _ => Err(format!("unknown flywheel action '{action}'")),
    }
}

fn format_benchmark_summary(report: &BeyondPaperBenchmarkReport) -> String {
    format!(
        "Neuro-Hippocampal Benchmark Arena [{}]: winner={} | architectures={} | cases={} | vs BM25={:+.4} | vs Hybrid RRF={:+.4} | vs GraphRAG={:+.4} | panyaforge_vs_hipporag_v2_gain={:+.4} | panyaforge_vs_hipporag_v3_gain={:+.4}",
        report.benchmark_id,
        report.winner,
        report.architectures.len(),
        report.total_cases,
        report.panyaforge_vs_bm25_gain,
        report.panyaforge_vs_hybrid_gain,
        report.panyaforge_vs_graphrag_gain,
        report.panyaforge_vs_hipporag_v2_gain,
        report.panyaforge_vs_hipporag_v3_gain,
    )
}

fn handle_run_benchmark(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_benchmark_action(raw)?,
        None => "latest",
    };

    match action {
        "run" => {
            if matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: admin-only action cannot be called with a guest token".to_string(),
                );
            }
            let top_k = optional_usize_clamped(
                args,
                "top_k",
                DEFAULT_BENCHMARK_TOP_K,
                MIN_BENCHMARK_TOP_K,
                MAX_BENCHMARK_TOP_K,
            )?;
            let save_report = optional_bool(args, "save_report", true)?;
            let include_case_details = optional_bool(args, "include_case_details", false)?;

            let cfg = BenchmarkConfig {
                top_k,
                save_report,
                include_case_details,
            };
            let report = crate::bridge::benchmark::run_beyond_paper_benchmark(paths, cfg)
                .map_err(|e| format!("benchmark run failed: {e}"))?;
            let summary = format_benchmark_summary(&report);
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize benchmark report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "run",
                "top_k": top_k,
                "save_report": save_report,
                "include_case_details": include_case_details,
                "summary": summary,
                "report": report_value,
            }))
        }
        "latest" => {
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(None, Some(allowed))
                    .map_err(|e| format!("benchmark latest failed: {e}"))?;
            }
            let report = crate::bridge::benchmark::load_latest_benchmark(paths)
                .map_err(|e| format!("benchmark latest failed: {e}"))?;
            let has_report = report.is_some();
            let summary = report.as_ref().map(format_benchmark_summary);
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize benchmark report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "latest",
                "has_report": has_report,
                "summary": summary,
                "report": report_value,
            }))
        }
        _ => Err(format!("unknown benchmark action '{action}'")),
    }
}

fn parse_sync_bundle_arg(
    args: &Map<String, Value>,
    action: &str,
) -> Result<PortableSyncBundle, String> {
    let raw = args
        .get("bundle")
        .filter(|v| !v.is_null())
        .ok_or_else(|| format!("missing required argument 'bundle' for action '{action}'"))?;
    if !raw.is_object() {
        return Err("argument 'bundle' must be a JSON object".to_string());
    }
    serde_json::from_value::<PortableSyncBundle>(raw.clone())
        .map_err(|e| format!("invalid argument 'bundle': {e}"))
}

fn parse_sync_delta_bundle_arg(
    args: &Map<String, Value>,
    action: &str,
) -> Result<SyncDeltaBundle, String> {
    let raw = args
        .get("bundle")
        .filter(|v| !v.is_null())
        .ok_or_else(|| format!("missing required argument 'bundle' for action '{action}'"))?;
    if !raw.is_object() {
        return Err("argument 'bundle' must be a JSON object".to_string());
    }
    serde_json::from_value::<SyncDeltaBundle>(raw.clone())
        .map_err(|e| format!("invalid argument 'bundle': {e}"))
}

fn handle_sync_bundle(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_sync_bundle_action(raw)?,
        None => "export",
    };

    match action {
        "export" => {
            let namespace = optional_string(args, "namespace")?;
            if let Some(ns) = namespace {
                check_max_chars(ns, "namespace", MAX_PHASE32_NAMESPACE_CHARS)?;
            }
            let since = match optional_string(args, "since")? {
                Some(s) => Some(s),
                None => optional_string(args, "since_cursor")?,
            };
            if let Some(s) = since {
                check_max_chars(s, "since", MAX_PHASE32_SINCE_CHARS)?;
            }
            let include_memories = optional_bool(args, "include_memories", true)?;
            let include_blackboard = optional_bool(args, "include_blackboard", true)?;
            let include_skills = optional_bool(args, "include_skills", true)?;

            let opts = SyncBundleOptions {
                namespace: namespace.map(str::to_string),
                since: since.map(str::to_string),
                include_memories,
                include_blackboard,
                include_skills,
            };
            let bundle = export_sync_bundle(paths, opts, auth.allowed_scopes())
                .map_err(|e| format!("sync bundle export failed: {e}"))?;
            let bundle_value = serde_json::to_value(&bundle)
                .map_err(|e| format!("serialize sync bundle failed: {e}"))?;
            tool_structured_result(json!({
                "action": "export",
                "bundle": bundle_value,
            }))
        }
        "verify" => {
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(None, Some(allowed))
                    .map_err(|e| format!("sync bundle verify failed: {e}"))?;
            }
            let bundle = parse_sync_bundle_arg(args, "verify")?;
            let valid = verify_sync_bundle_integrity(&bundle)
                .map_err(|e| format!("sync bundle verify failed: {e}"))?;
            tool_structured_result(json!({
                "action": "verify",
                "valid": valid,
                "bundle_id": bundle.bundle_id,
                "format_version": bundle.format_version,
                "source_node": bundle.source_node,
                "namespace_filter": bundle.namespace_filter,
                "since": bundle.since,
                "sha256": bundle.sha256,
                "counts": {
                    "memories": bundle.memories.len(),
                    "blackboard": bundle.blackboard.len(),
                    "skills": bundle.skills.len(),
                },
            }))
        }
        "import" => {
            if !auth.can_write() {
                return Err(
                    "forbidden: read-only guest token cannot modify brain data".to_string(),
                );
            }
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(None, Some(allowed))
                    .map_err(|e| format!("sync bundle import failed: {e}"))?;
            }
            let dry_run = optional_bool(args, "dry_run", false)?;
            let bundle = parse_sync_bundle_arg(args, "import")?;
            let report = import_sync_bundle(paths, &bundle, dry_run, auth.allowed_scopes())
                .map_err(|e| format!("sync bundle import failed: {e}"))?;
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize sync merge report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "import",
                "dry_run": dry_run,
                "report": report_value,
            }))
        }
        "delta_export" => {
            let namespace = optional_string(args, "namespace")?;
            if let Some(ns) = namespace {
                check_max_chars(ns, "namespace", MAX_PHASE32_NAMESPACE_CHARS)?;
            }
            let since_cursor = match optional_string(args, "since_cursor")? {
                Some(s) => Some(s),
                None => optional_string(args, "since")?,
            };
            if let Some(s) = since_cursor {
                check_max_chars(s, "since_cursor", MAX_PHASE32_SINCE_CHARS)?;
            }
            let include_skills = optional_bool(args, "include_skills", true)?;
            let include_superseded = optional_bool(args, "include_superseded", false)?;
            let redact_secrets = optional_bool(args, "redact_secrets", true)?;
            let limit = match args.get("limit") {
                None | Some(Value::Null) => None,
                Some(_) => Some(optional_usize_clamped(args, "limit", 500, 1, 10_000)?),
            };
            let req = SyncDeltaRequest {
                since_cursor: since_cursor.map(str::to_string),
                scope: namespace.map(str::to_string),
                include_skills,
                include_superseded,
                redact_secrets,
                limit,
            };
            let bundle = export_sync_delta_scoped(paths, &req, auth.allowed_scopes())
                .map_err(|e| format!("sync delta export failed: {e}"))?;
            let bundle_value = serde_json::to_value(&bundle)
                .map_err(|e| format!("serialize sync delta bundle failed: {e}"))?;
            tool_structured_result(json!({
                "action": "delta_export",
                "bundle": bundle_value,
            }))
        }
        "delta_verify" => {
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(None, Some(allowed))
                    .map_err(|e| format!("sync delta verify failed: {e}"))?;
            }
            let bundle = parse_sync_delta_bundle_arg(args, "delta_verify")?;
            let valid = verify_sync_delta_integrity(&bundle)
                .map_err(|e| format!("sync delta verify failed: {e}"))?;
            tool_structured_result(json!({
                "action": "delta_verify",
                "valid": valid,
                "schema_version": bundle.schema_version,
                "since_cursor": bundle.since_cursor,
                "next_cursor": bundle.next_cursor,
                "total_exported": bundle.total_exported,
                "has_more": bundle.has_more,
                "sha256": bundle.sha256,
            }))
        }
        "delta_import" => {
            if !auth.can_write() {
                return Err(
                    "forbidden: read-only guest token cannot modify brain data".to_string(),
                );
            }
            if let Some(allowed) = auth.allowed_scopes() {
                crate::brain::tokens::narrow_scopes(None, Some(allowed))
                    .map_err(|e| format!("sync delta import failed: {e}"))?;
            }
            let dry_run = optional_bool(args, "dry_run", false)?;
            let bundle = parse_sync_delta_bundle_arg(args, "delta_import")?;
            let report = import_sync_delta_scoped(paths, &bundle, dry_run, auth.allowed_scopes())
                .map_err(|e| format!("sync delta import failed: {e}"))?;
            let report_value = serde_json::to_value(&report)
                .map_err(|e| format!("serialize sync delta import report failed: {e}"))?;
            tool_structured_result(json!({
                "action": "delta_import",
                "dry_run": dry_run,
                "report": report_value,
            }))
        }
        _ => Err(format!("unknown sync bundle action '{action}'")),
    }
}

fn handle_budget_pack(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?;
    check_max_chars(query, "query", MAX_PHASE32_QUERY_CHARS)?;

    let token_budget = optional_usize_clamped(
        args,
        "token_budget",
        DEFAULT_BUDGET_PACK_TOKENS,
        MIN_BUDGET_PACK_TOKENS,
        MAX_BUDGET_PACK_TOKENS,
    )?;

    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_PHASE32_NAMESPACE_CHARS)?;
    }

    let code_target = optional_string(args, "code_target")?;
    if let Some(target) = code_target {
        check_max_chars(target, "code_target", MAX_PHASE32_CODE_TARGET_CHARS)?;
    }

    let profile = match optional_string(args, "profile")? {
        Some(raw) => Some(parse_budget_profile(raw)?.to_string()),
        None => None,
    };

    let session_id = optional_string(args, "session_id")?;
    if let Some(sid) = session_id {
        check_max_chars(sid, "session_id", 128)?;
    }
    let kv_cache_stable = optional_bool(args, "kv_cache_stable", false)?;
    let include_timeline = optional_bool(args, "include_timeline", false)?;
    let expand_ids = optional_string_vec(args, "expand_ids")?;
    if expand_ids.len() > 16 {
        return Err(format!(
            "argument 'expand_ids' exceeds maximum of 16 items (got {})",
            expand_ids.len()
        ));
    }

    if let Some(allowed) = auth.allowed_scopes() {
        crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("budget pack failed: {e}"))?;
    }

    if kv_cache_stable || session_id.is_some() || include_timeline || !expand_ids.is_empty() {
        let req = StratifiedBudgetRequest {
            query: query.to_string(),
            token_budget,
            namespace: namespace.map(str::to_string),
            code_target: code_target.map(str::to_string),
            profile,
            session_id: session_id.map(str::to_string),
            include_prospective: true,
            include_timeline,
            expand_ids,
        };
        let res = pack_stratified_budget_scoped(paths, req, auth.allowed_scopes())
            .map_err(|e| format!("stratified budget pack failed: {e}"))?;
        let total_tokens_used = res.packed.telemetry.stratum0_tokens
            + res.packed.telemetry.stratum1_tokens
            + res.packed.telemetry.stratum2_tokens;
        return tool_structured_result(json!({
            "query": res.query,
            "profile": res.profile,
            "token_budget": res.token_budget,
            "total_tokens_used": total_tokens_used,
            "kv_cache_stable": true,
            "packed_prompt": res.packed.full_text,
            "stratum0_text": res.packed.stratum0_text,
            "stratum1_text": res.packed.stratum1_text,
            "cacheable_prefix_text": res.packed.cacheable_prefix_text,
            "stratum2_text": res.packed.stratum2_text,
            "citations": res.packed.citations,
            "kv_cache": res.packed.telemetry,
            "dead_end_warnings": res.dead_end_warnings,
            "stale_derived_warnings": res.stale_derived_warnings,
            "calibration": res.calibration,
            "timeline_index": res.timeline_index,
            "expanded_note_ids": res.expanded_note_ids,
        }));
    }

    let req = BudgetPackRequest {
        query: query.to_string(),
        token_budget,
        namespace: namespace.map(str::to_string),
        code_target: code_target.map(str::to_string),
        profile,
    };

    let packed = pack_adaptive_budget_scoped(paths, req, auth.allowed_scopes())
        .map_err(|e| format!("budget pack failed: {e}"))?;
    let packed_value = serde_json::to_value(&packed)
        .map_err(|e| format!("serialize budget pack result failed: {e}"))?;
    tool_structured_result(packed_value)
}

fn parse_verify_passages(args: &Map<String, Value>) -> Result<Vec<EvidencePassage>, String> {
    match args.get("passages") {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            if items.len() > MAX_VERIFY_PASSAGES {
                return Err(format!(
                    "argument 'passages' exceeds maximum of {MAX_VERIFY_PASSAGES} items (got {})",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (pos, item) in items.iter().enumerate() {
                let obj = item
                    .as_object()
                    .ok_or_else(|| format!("argument 'passages[{pos}]' must be an object"))?;

                let text_key = format!("passages[{pos}].text");
                let text = require_non_empty_string(obj, "text").map_err(|e| {
                    e.replace("'text'", &format!("'{text_key}'"))
                        .replace(": text", &format!(": {text_key}"))
                })?;
                check_max_chars(text, &text_key, MAX_VERIFY_PASSAGE_TEXT_CHARS)?;

                let index = match obj.get("index") {
                    None | Some(Value::Null) => pos + 1,
                    Some(Value::Number(n)) => {
                        let v = n.as_u64().ok_or_else(|| {
                            format!("argument 'passages[{pos}].index' must be a positive integer")
                        })?;
                        if v == 0 {
                            return Err(format!(
                                "argument 'passages[{pos}].index' must be at least 1"
                            ));
                        }
                        usize::try_from(v).map_err(|_| {
                            format!("argument 'passages[{pos}].index' is out of range")
                        })?
                    }
                    Some(_) => {
                        return Err(format!(
                            "argument 'passages[{pos}].index' must be a positive integer"
                        ));
                    }
                };

                let chunk_id_key = format!("passages[{pos}].chunk_id");
                let chunk_id = optional_string(obj, "chunk_id")
                    .map_err(|e| e.replace("'chunk_id'", &format!("'{chunk_id_key}'")))?;
                if let Some(cid) = chunk_id {
                    check_max_chars(cid, &chunk_id_key, MAX_VERIFY_PASSAGE_META_CHARS)?;
                }

                let title_key = format!("passages[{pos}].title");
                let title = optional_string(obj, "title")
                    .map_err(|e| e.replace("'title'", &format!("'{title_key}'")))?;
                if let Some(t) = title {
                    check_max_chars(t, &title_key, MAX_VERIFY_PASSAGE_META_CHARS)?;
                }

                out.push(EvidencePassage {
                    index,
                    chunk_id: chunk_id.map(str::to_string),
                    title: title.map(str::to_string),
                    text: text.to_string(),
                });
            }
            Ok(out)
        }
        Some(_) => Err("argument 'passages' must be an array of passage objects".to_string()),
    }
}

fn handle_verify_answer(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let answer = require_non_empty_string(args, "answer")?;
    check_max_chars(answer, "answer", MAX_VERIFY_ANSWER_CHARS)?;

    let query = optional_string(args, "query")?;
    if let Some(q) = query {
        check_max_chars(q, "query", MAX_VERIFY_QUERY_CHARS)?;
    }

    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_VERIFY_NAMESPACE_CHARS)?;
    }

    let passages = parse_verify_passages(args)?;
    let top_k = optional_usize_clamped(
        args,
        "top_k",
        DEFAULT_VERIFY_TOP_K,
        MIN_VERIFY_TOP_K,
        MAX_VERIFY_TOP_K,
    )?;
    let check_standing_rules = optional_bool(args, "check_standing_rules", true)?;

    if let Some(allowed) = auth.allowed_scopes() {
        crate::brain::tokens::narrow_scopes(namespace, Some(allowed))
            .map_err(|e| format!("verify answer failed: {e}"))?;
    }

    let req = VerifyAnswerRequest {
        answer: answer.to_string(),
        query: query.map(str::to_string),
        namespace: namespace.map(str::to_string),
        passages,
        top_k,
        check_standing_rules,
    };

    let report = verify_answer_scoped(paths, req, auth.allowed_scopes())
        .map_err(|e| format!("verify answer failed: {e}"))?;
    let report_value = serde_json::to_value(&report)
        .map_err(|e| format!("serialize verify answer result failed: {e}"))?;
    tool_structured_result(report_value)
}

fn parse_hippo_conductance_request(
    args: &Map<String, Value>,
    namespace: Option<&str>,
    default_top_k: usize,
    max_top_k: usize,
) -> Result<crate::graphrag::hippo::ConductanceQueryRequest, String> {
    let query = require_non_empty_string(args, "query")?;
    if query.len() > crate::graphrag::hippo::MAX_HIPPO_QUERY_BYTES {
        return Err(format!(
            "argument 'query' exceeds maximum length of {} bytes",
            crate::graphrag::hippo::MAX_HIPPO_QUERY_BYTES
        ));
    }
    let mode = match optional_string(args, "mode")? {
        Some(raw) => parse_hippo_retrieval_mode(raw)?,
        None => crate::graphrag::hippo::HippoRetrievalMode::PanyaForgeEnhanced,
    };
    let top_k = optional_usize_clamped(args, "top_k", default_top_k, 1, max_top_k)?;
    let passage_node_weight = optional_f64_clamped(args, "passage_weight", 0.22, 0.0, 1.0)?;
    let intent_override = match optional_string(args, "intent")? {
        Some(raw) => Some(
            crate::graphrag::hippo::HippoQueryIntent::parse_intent(raw).ok_or_else(|| {
                format!(
                    "unknown hippo query intent '{}'; valid values: temporal, causal, multi_hop, thematic, code_impact, procedural, balanced",
                    crate::redact::redact(raw)
                )
            })?,
        ),
        None => None,
    };
    let as_of = optional_string(args, "as_of")?;
    if let Some(ts) = as_of {
        check_max_chars(ts, "as_of", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }
    let enable_pattern_separation = optional_bool(args, "enable_pattern_separation", true)?;
    let hub_inhibition_strength =
        optional_f64_clamped(args, "hub_inhibition_strength", 0.65, 0.0, 0.9)?;

    Ok(crate::graphrag::hippo::ConductanceQueryRequest {
        base: crate::graphrag::hippo::HippoQueryRequest {
            query: query.to_string(),
            mode,
            top_k,
            namespace: namespace.map(str::to_string),
            passage_node_weight,
            ..Default::default()
        },
        intent_override,
        as_of: as_of.map(str::to_string),
        enable_typed_conductance: true,
        pattern_separation: crate::graphrag::hippo::PatternSeparationConfig {
            enabled: enable_pattern_separation,
            hub_inhibition_strength,
            ..Default::default()
        },
    })
}

fn handle_prospective_prefetch(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?;
    if query.len() > crate::rag::MAX_PROSPECTIVE_QUERY_BYTES {
        return Err(format!(
            "argument 'query' exceeds maximum length of {} bytes",
            crate::rag::MAX_PROSPECTIVE_QUERY_BYTES
        ));
    }

    let active_file = optional_string(args, "active_file")?;
    if active_file.is_some_and(|af| af.len() > crate::rag::MAX_ACTIVE_FILE_BYTES) {
        return Err(format!(
            "argument 'active_file' exceeds maximum length of {} bytes",
            crate::rag::MAX_ACTIVE_FILE_BYTES
        ));
    }

    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_VERIFY_NAMESPACE_CHARS)?;
    }

    let top_k = optional_usize_clamped(
        args,
        "top_k",
        crate::rag::DEFAULT_PROSPECTIVE_TOP_K,
        1,
        crate::rag::MAX_PROSPECTIVE_TOP_K,
    )?;
    let include_code_impact = optional_bool(args, "include_code_impact", true)?;
    let include_workflows = optional_bool(args, "include_workflows", true)?;

    let as_of = optional_string(args, "as_of")?;
    if let Some(ts) = as_of {
        check_max_chars(ts, "as_of", MAX_TIME_TRAVEL_TIMESTAMP_CHARS)?;
    }

    let req = crate::rag::ProspectiveContextRequest {
        query: query.to_string(),
        active_file: active_file.map(str::to_string),
        namespace: namespace.map(str::to_string),
        top_k,
        include_code_impact,
        include_workflows,
        as_of: as_of.map(str::to_string),
    }
    .sanitized()
    .map_err(|e| format!("prospective context prefetch failed: {e}"))?;

    let effective_scopes =
        crate::brain::tokens::narrow_scopes(req.namespace.as_deref(), auth.allowed_scopes())
            .map_err(|e| format!("prospective context prefetch failed: {e}"))?;

    let resp = crate::rag::predict_next_context_scoped(paths, &req, auth.allowed_scopes())
        .map_err(|e| format!("prospective context prefetch failed: {e}"))?;
    let mut value = serde_json::to_value(&resp)
        .map_err(|e| format!("serialize prospective context prefetch failed: {e}"))?;
    if let Some(obj) = value.as_object_mut() {
        obj.insert("namespace".to_string(), json!(req.namespace));
        obj.insert("scopes".to_string(), json!(effective_scopes));
        obj.insert(
            "persisted".to_string(),
            json!(crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file()),
        );
    }
    tool_structured_result(value)
}

fn handle_hippo_graph(
    paths: &StorePaths,
    args: &Map<String, Value>,
    auth: &AuthContext,
) -> Result<Value, String> {
    let action = match optional_string(args, "action")? {
        Some(raw) => parse_hippo_graph_action(raw)?,
        None => "stats",
    };
    let namespace = optional_string(args, "namespace")?;
    if let Some(ns) = namespace {
        check_max_chars(ns, "namespace", MAX_VERIFY_NAMESPACE_CHARS)?;
    }

    match action {
        "build" => {
            if matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: action 'build' on panyaforge_hippo_graph requires master or local access"
                        .to_string(),
                );
            }
            let graph = crate::graphrag::hippo::build_and_save_hippo_dual_graph(paths)
                .map_err(|e| format!("hippo dual-graph build failed: {e}"))?;
            let stats_value = serde_json::to_value(&graph.stats)
                .map_err(|e| format!("serialize hippo dual-graph stats failed: {e}"))?;
            tool_structured_result(json!({
                "action": "build",
                "persisted": true,
                "graph_path": crate::graphrag::hippo::hippo_dual_graph_path(paths)
                    .to_string_lossy()
                    .to_string(),
                "stats": stats_value,
            }))
        }
        "query" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo dual-graph query failed: {e}"))?;
            let query = require_non_empty_string(args, "query")?;
            if query.len() > crate::graphrag::hippo::MAX_HIPPO_QUERY_BYTES {
                return Err(format!(
                    "argument 'query' exceeds maximum length of {} bytes",
                    crate::graphrag::hippo::MAX_HIPPO_QUERY_BYTES
                ));
            }
            let mode = match optional_string(args, "mode")? {
                Some(raw) => parse_hippo_retrieval_mode(raw)?,
                None => crate::graphrag::hippo::HippoRetrievalMode::PanyaForgeEnhanced,
            };
            let top_k = optional_usize_clamped(
                args,
                "top_k",
                8,
                1,
                crate::graphrag::hippo::MAX_HIPPO_TOP_K,
            )?;
            let passage_node_weight =
                optional_f64_clamped(args, "passage_weight", 0.22, 0.0, 1.0)?;

            let req = crate::graphrag::hippo::HippoQueryRequest {
                query: query.to_string(),
                mode,
                top_k,
                namespace: namespace.map(str::to_string),
                passage_node_weight,
                ..Default::default()
            };
            let resp =
                crate::graphrag::hippo::query_hippo_scoped(paths, &req, auth.allowed_scopes())
                    .map_err(|e| format!("hippo dual-graph query failed: {e}"))?;
            let mut value = serde_json::to_value(&resp)
                .map_err(|e| format!("serialize hippo dual-graph query failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("query"));
                obj.insert("namespace".to_string(), json!(namespace));
                obj.insert("scopes".to_string(), json!(effective_scopes));
                obj.insert(
                    "persisted".to_string(),
                    json!(crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file()),
                );
            }
            tool_structured_result(value)
        }
        "conductance" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo conductance query failed: {e}"))?;
            let creq = parse_hippo_conductance_request(
                args,
                namespace,
                8,
                crate::graphrag::hippo::MAX_HIPPO_TOP_K,
            )?;
            let cresp = crate::graphrag::hippo::query_hippo_conductance_scoped(
                paths,
                &creq,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("hippo conductance query failed: {e}"))?;
            let detected_intent = serde_json::to_value(cresp.detected_intent)
                .map_err(|e| format!("serialize hippo conductance intent failed: {e}"))?;
            let conductance_profile = serde_json::to_value(&cresp.conductance_profile)
                .map_err(|e| format!("serialize hippo conductance profile failed: {e}"))?;
            let pattern_separation = serde_json::to_value(&cresp.pattern_separation)
                .map_err(|e| format!("serialize hippo pattern separation failed: {e}"))?;
            let response = serde_json::to_value(&cresp.response)
                .map_err(|e| format!("serialize hippo conductance response failed: {e}"))?;
            tool_structured_result(json!({
                "action": "conductance",
                "namespace": namespace,
                "scopes": effective_scopes,
                "persisted": crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file(),
                "detected_intent": detected_intent,
                "intent_confidence": cresp.intent_confidence,
                "intent_cues": cresp.intent_cues,
                "conductance_profile": conductance_profile,
                "pattern_separation": pattern_separation,
                "as_of": cresp.as_of,
                "response": response,
            }))
        }
        "wave2" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo wave2 query failed: {e}"))?;
            let conductance = parse_hippo_conductance_request(
                args,
                namespace,
                crate::rag::DEFAULT_PROSPECTIVE_TOP_K,
                crate::rag::MAX_PROSPECTIVE_TOP_K,
            )?;
            let w2_req = crate::rag::Wave2PprRequest {
                conductance,
                wave2_config: crate::rag::Wave2PprConfig::default(),
            }
            .sanitized()
            .map_err(|e| format!("hippo wave2 query failed: {e}"))?;
            let w2_resp =
                crate::rag::query_wave2_hippo_scoped(paths, &w2_req, auth.allowed_scopes())
                    .map_err(|e| format!("hippo wave2 query failed: {e}"))?;
            let mut value = serde_json::to_value(&w2_resp)
                .map_err(|e| format!("serialize hippo wave2 response failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("wave2"));
                obj.insert("namespace".to_string(), json!(namespace));
                obj.insert("scopes".to_string(), json!(effective_scopes));
                obj.insert(
                    "persisted".to_string(),
                    json!(crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file()),
                );
            }
            tool_structured_result(value)
        }
        "predict_links" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo link prediction failed: {e}"))?;
            let target = optional_string(args, "target")?;
            if let Some(t) = target {
                if t.len() > 512 {
                    return Err(
                        "argument 'target' exceeds maximum length of 512 bytes".to_string()
                    );
                }
            }
            let top_k = optional_usize_clamped(
                args,
                "top_k",
                15,
                1,
                crate::graphrag::hippo::MAX_HIPPO_TOP_K,
            )?;
            let min_score = optional_opt_f64_clamped(args, "min_score", 0.05, 0.99)?;

            let lreq = crate::graphrag::hippo::LinkPredictionQueryRequest {
                target: target.map(str::to_string),
                namespace: namespace.map(str::to_string),
                top_k,
                min_score,
            };
            let lresp = crate::graphrag::hippo::predict_links_scoped(
                paths,
                &lreq,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("hippo link prediction failed: {e}"))?;
            let mut value = serde_json::to_value(&lresp)
                .map_err(|e| format!("serialize hippo link prediction failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("predict_links"));
                obj.insert("namespace".to_string(), json!(namespace));
                obj.insert("scopes".to_string(), json!(effective_scopes));
                obj.insert(
                    "persisted".to_string(),
                    json!(crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file()),
                );
            }
            tool_structured_result(value)
        }
        "analogical_bridges" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo analogical bridges failed: {e}"))?;
            let target = optional_string(args, "target")?;
            if let Some(t) = target {
                if t.len() > 512 {
                    return Err(
                        "argument 'target' exceeds maximum length of 512 bytes".to_string()
                    );
                }
            }
            let top_k = optional_usize_clamped(
                args,
                "top_k",
                10,
                1,
                crate::graphrag::hippo::MAX_HIPPO_TOP_K,
            )?;
            let min_score = optional_opt_f64_clamped(args, "min_score", 0.05, 0.99)?;
            let cross_domain_only = optional_bool(args, "cross_domain_only", false)?;

            let areq = crate::graphrag::hippo::AnalogicalBridgeRequest {
                target: target.map(str::to_string),
                namespace: namespace.map(str::to_string),
                top_k,
                min_score,
                cross_domain_only,
            };
            let aresp = crate::graphrag::hippo::propose_analogical_idea_bridges_scoped(
                paths,
                &areq,
                auth.allowed_scopes(),
            )
            .map_err(|e| format!("hippo analogical bridges failed: {e}"))?;
            let mut value = serde_json::to_value(&aresp)
                .map_err(|e| format!("serialize hippo analogical bridges failed: {e}"))?;
            if let Some(obj) = value.as_object_mut() {
                obj.insert("action".to_string(), json!("analogical_bridges"));
                obj.insert("namespace".to_string(), json!(namespace));
                obj.insert("scopes".to_string(), json!(effective_scopes));
                obj.insert(
                    "persisted".to_string(),
                    json!(crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file()),
                );
            }
            tool_structured_result(value)
        }
        "supernodes" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo community supernodes failed: {e}"))?;
            let graph = crate::graphrag::hippo::load_or_build_hippo_dual_graph_with_persist(
                paths, false,
            )
            .map_err(|e| format!("hippo community supernodes failed: {e}"))?;
            let scoped = crate::graphrag::hippo::filter_hippo_dual_graph_by_scopes(
                &graph,
                effective_scopes.as_deref(),
            )
            .map_err(|e| format!("hippo community supernodes failed: {e}"))?;
            let supernodes = crate::graphrag::hippo::build_community_supernodes(
                &scoped,
                &crate::graphrag::hippo::SupernodeConfig::default(),
            );
            let supernodes_value = serde_json::to_value(&supernodes)
                .map_err(|e| format!("serialize hippo community supernodes failed: {e}"))?;
            tool_structured_result(json!({
                "action": "supernodes",
                "namespace": namespace,
                "scopes": effective_scopes,
                "persisted": crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file(),
                "supernode_count": supernodes.len(),
                "supernodes": supernodes_value,
            }))
        }
        "plasticity" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo plasticity stats failed: {e}"))?;
            let stats = crate::graphrag::hippo::get_plasticity_stats_scoped(
                paths,
                effective_scopes.as_deref(),
            )
            .map_err(|e| format!("hippo plasticity stats failed: {e}"))?;
            let plasticity_value = serde_json::to_value(&stats)
                .map_err(|e| format!("serialize hippo plasticity stats failed: {e}"))?;
            tool_structured_result(json!({
                "action": "plasticity",
                "namespace": namespace,
                "scopes": effective_scopes,
                "persisted": false,
                "plasticity": plasticity_value,
            }))
        }
        "plasticity_train" => {
            if matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: action 'plasticity_train' on panyaforge_hippo_graph requires master or local access"
                        .to_string(),
                );
            }
            let decay_only = optional_bool(args, "decay_only", false)?;
            let req = crate::graphrag::hippo::PlasticityTrainRequest {
                namespace: namespace.map(str::to_string),
                decay_only,
                signals: Vec::new(),
                config: None,
            };
            let summary = crate::graphrag::hippo::train_plasticity_from_store(paths, &req)
                .map_err(|e| format!("hippo plasticity train failed: {e}"))?;
            let summary_value = serde_json::to_value(&summary)
                .map_err(|e| format!("serialize hippo plasticity train summary failed: {e}"))?;
            let persisted = summary_value
                .get("persisted")
                .and_then(Value::as_bool)
                .unwrap_or(true);
            tool_structured_result(json!({
                "action": "plasticity_train",
                "namespace": namespace,
                "decay_only": decay_only,
                "persisted": persisted,
                "weights_path": crate::graphrag::hippo::synaptic_weights_path(paths)
                    .to_string_lossy()
                    .to_string(),
                "summary": summary_value,
            }))
        }
        "plasticity_reset" => {
            if matches!(auth, AuthContext::Guest { .. }) {
                return Err(
                    "forbidden: action 'plasticity_reset' on panyaforge_hippo_graph requires master or local access"
                        .to_string(),
                );
            }
            let reset_result = crate::graphrag::hippo::reset_synaptic_store(paths, namespace)
                .map_err(|e| format!("hippo plasticity reset failed: {e}"))?;
            let reset_value = serde_json::to_value(&reset_result)
                .map_err(|e| format!("serialize hippo plasticity reset result failed: {e}"))?;
            tool_structured_result(json!({
                "action": "plasticity_reset",
                "namespace": namespace,
                "persisted": true,
                "weights_path": crate::graphrag::hippo::synaptic_weights_path(paths)
                    .to_string_lossy()
                    .to_string(),
                "reset": reset_value,
            }))
        }
        "stats" => {
            let effective_scopes =
                crate::brain::tokens::narrow_scopes(namespace, auth.allowed_scopes())
                    .map_err(|e| format!("hippo dual-graph stats failed: {e}"))?;
            let stats = if effective_scopes.is_some() {
                crate::graphrag::hippo::hippo_dual_graph_stats_scoped(
                    paths,
                    effective_scopes.as_deref(),
                )
                .map_err(|e| format!("hippo dual-graph stats failed: {e}"))?
            } else {
                crate::graphrag::hippo::load_or_build_hippo_dual_graph_with_persist(paths, false)
                    .map_err(|e| format!("hippo dual-graph stats failed: {e}"))?
                    .stats
            };
            let stats_value = serde_json::to_value(&stats)
                .map_err(|e| format!("serialize hippo dual-graph stats failed: {e}"))?;
            tool_structured_result(json!({
                "action": "stats",
                "namespace": namespace,
                "scopes": effective_scopes,
                "persisted": crate::graphrag::hippo::hippo_dual_graph_path(paths).is_file(),
                "stats": stats_value,
            }))
        }
        _ => Err(format!("unknown hippo graph action '{action}'")),
    }
}

// ============================================================================
// Context Packing & Redaction Helpers
// ============================================================================

fn parse_rag_query_request(args: &Map<String, Value>) -> Result<RagQueryRequest, String> {
    let query = require_non_empty_string(args, "query")?.to_string();
    let mode = match optional_string(args, "mode")? {
        Some(raw) => parse_rag_mode(raw)?,
        None => RetrievalMode::Hybrid,
    };
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let namespace = optional_string(args, "namespace")?.map(str::to_string);
    let source = optional_string(args, "source")?.map(str::to_string);
    let kind = match optional_string(args, "kind")? {
        Some(raw) => Some(parse_brain_doc_kind(raw)?),
        None => None,
    };
    let tags = optional_string_vec(args, "tags")?;
    let after = optional_string(args, "after")?.map(str::to_string);
    let before = optional_string(args, "before")?.map(str::to_string);
    let alpha = optional_f64_clamped(args, "alpha", DEFAULT_ALPHA, 0.0, 1.0)?;
    let mmr_lambda = optional_f64_clamped(args, "mmr_lambda", DEFAULT_MMR_LAMBDA, 0.0, 1.0)?;
    let recency_boost = optional_bool(args, "recency_boost", true)?;
    let max_context_tokens = optional_usize_clamped(
        args,
        "max_context_tokens",
        DEFAULT_CONTEXT_TOKENS,
        MIN_CONTEXT_TOKENS,
        MAX_CONTEXT_TOKENS,
    )?;

    Ok(RagQueryRequest {
        query,
        mode,
        top_k,
        namespace,
        source,
        kind,
        tags,
        after,
        before,
        alpha,
        mmr_lambda,
        recency_boost,
        max_context_tokens,
    })
}

fn build_graph_preamble(resp: &GraphQueryResponse) -> Option<String> {
    let mut lines = Vec::new();
    let synthesis = resp.synthesis_en.trim();
    if !synthesis.is_empty() {
        lines.push(synthesis.to_string());
    }
    if !resp.matched_entities.is_empty() {
        let names: Vec<&str> = resp
            .matched_entities
            .iter()
            .take(8)
            .map(|e| e.name.as_str())
            .collect();
        lines.push(format!("Key Entities: {}", names.join(", ")));
    }
    if !resp.matched_communities.is_empty() {
        let titles: Vec<&str> = resp
            .matched_communities
            .iter()
            .take(3)
            .map(|c| c.title.as_str())
            .collect();
        lines.push(format!("Communities: {}", titles.join("; ")));
    }
    if lines.is_empty() {
        None
    } else {
        Some(lines.join("\n"))
    }
}

fn merge_rag_and_graph_hits(rag_hits: Vec<RagHit>, graph_hits: Vec<RagHit>) -> Vec<RagHit> {
    let mut seen = HashSet::with_capacity(rag_hits.len() + graph_hits.len());
    let mut merged = Vec::with_capacity(rag_hits.len() + graph_hits.len());
    for mut hit in rag_hits.into_iter().chain(graph_hits) {
        if seen.insert(hit.chunk.id.clone()) {
            hit.rank = merged.len() + 1;
            merged.push(hit);
        }
    }
    merged
}

fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn is_stealth_redact_char(ch: char) -> bool {
    is_bidi_control(ch)
        || matches!(
            ch,
            '\u{200B}'..='\u{200D}' | '\u{2060}' | '\u{FEFF}' | '\u{00AD}'
        )
}

fn strip_stealth_chars(text: &str) -> Cow<'_, str> {
    if !text.chars().any(is_stealth_redact_char) {
        return Cow::Borrowed(text);
    }
    Cow::Owned(
        text.chars()
            .filter(|&ch| !is_stealth_redact_char(ch))
            .collect(),
    )
}

fn redact_tool_error(err: &str) -> String {
    let clean = strip_stealth_chars(err);
    crate::redact::redact(&clean)
}

fn redact_json_value(value: &mut Value) {
    match value {
        Value::String(s) => {
            let clean = strip_stealth_chars(s);
            let stripped = matches!(clean, Cow::Owned(_));
            let (redacted, count) = crate::redact::redact_secrets(&clean);
            if stripped || count > 0 {
                *s = redacted;
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_json_value(item);
            }
        }
        Value::Object(map) => {
            let has_dirty_key = map.keys().any(|k| {
                let clean = strip_stealth_chars(k);
                matches!(clean, Cow::Owned(_)) || crate::redact::redact_secrets(&clean).1 > 0
            });
            if has_dirty_key {
                let old = std::mem::take(map);
                for (k, mut v) in old {
                    redact_json_value(&mut v);
                    let clean_key = strip_stealth_chars(&k);
                    map.insert(crate::redact::redact(&clean_key), v);
                }
            } else {
                for val in map.values_mut() {
                    redact_json_value(val);
                }
            }
        }
        Value::Null | Value::Bool(_) | Value::Number(_) => {}
    }
}

fn tool_structured_result(mut structured: Value) -> Result<Value, String> {
    redact_json_value(&mut structured);
    let text = serde_json::to_string_pretty(&structured)
        .map_err(|e| format!("failed to serialize tool result: {e}"))?;
    Ok(json!({
        "content": [
            {
                "type": "text",
                "text": text
            }
        ],
        "structuredContent": structured
    }))
}

// ============================================================================
// Argument Validation & Enum Parsing Helpers
// ============================================================================

fn reject_nul_bytes(value: &str, key: &str) -> Result<(), String> {
    if value.contains('\0') {
        return Err(format!("argument '{key}' must not contain NUL bytes"));
    }
    Ok(())
}

fn check_max_chars(value: &str, key: &str, max_chars: usize) -> Result<(), String> {
    if value.chars().count() > max_chars {
        return Err(format!(
            "argument '{key}' exceeds maximum length of {max_chars} characters"
        ));
    }
    Ok(())
}

fn require_non_empty_string<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<&'a str, String> {
    match args.get(key) {
        Some(Value::String(s)) => {
            reject_nul_bytes(s, key)?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Err(format!("argument '{key}' must not be empty"))
            } else {
                Ok(trimmed)
            }
        }
        None | Some(Value::Null) => Err(format!("missing required argument: {key}")),
        Some(_) => Err(format!("argument '{key}' must be a string")),
    }
}

fn optional_string<'a>(
    args: &'a Map<String, Value>,
    key: &str,
) -> Result<Option<&'a str>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::String(s)) => {
            reject_nul_bytes(s, key)?;
            let trimmed = s.trim();
            if trimmed.is_empty() {
                Ok(None)
            } else {
                Ok(Some(trimmed))
            }
        }
        Some(_) => Err(format!("argument '{key}' must be a string")),
    }
}

fn require_non_empty_string_vec(
    args: &Map<String, Value>,
    key: &str,
    max_items: usize,
    max_item_chars: usize,
) -> Result<Vec<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Err(format!("missing required argument: {key}")),
        Some(Value::Array(items)) => {
            if items.is_empty() {
                return Err(format!("argument '{key}' must not be empty"));
            }
            if items.len() > max_items {
                return Err(format!(
                    "argument '{key}' exceeds maximum of {max_items} items (got {})",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("argument '{key}[{idx}]' must be a string"))?;
                let elem_key = format!("{key}[{idx}]");
                reject_nul_bytes(s, &elem_key)?;
                let trimmed = s.trim();
                if trimmed.is_empty() {
                    return Err(format!("argument '{elem_key}' must not be empty"));
                }
                check_max_chars(trimmed, &elem_key, max_item_chars)?;
                out.push(trimmed.to_string());
            }
            Ok(out)
        }
        Some(_) => Err(format!("argument '{key}' must be an array of strings")),
    }
}

fn optional_string_vec(args: &Map<String, Value>, key: &str) -> Result<Vec<String>, String> {
    optional_string_vec_capped(args, key, MAX_TAGS)
}

fn optional_string_vec_capped(
    args: &Map<String, Value>,
    key: &str,
    max_items: usize,
) -> Result<Vec<String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::Array(items)) => {
            if items.len() > max_items {
                return Err(format!(
                    "argument '{key}' exceeds maximum of {max_items} items (got {})",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                let s = item
                    .as_str()
                    .ok_or_else(|| format!("argument '{key}[{idx}]' must be a string"))?;
                if s.contains('\0') {
                    return Err(format!(
                        "argument '{key}[{idx}]' must not contain NUL bytes"
                    ));
                }
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(trimmed.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!("argument '{key}' must be an array of strings")),
    }
}

fn optional_string_map(
    args: &Map<String, Value>,
    key: &str,
) -> Result<BTreeMap<String, String>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(BTreeMap::new()),
        Some(Value::Object(map)) => {
            if map.len() > MAX_METADATA_ENTRIES {
                return Err(format!(
                    "argument '{key}' exceeds maximum of {MAX_METADATA_ENTRIES} entries (got {})",
                    map.len()
                ));
            }
            let mut out = BTreeMap::new();
            for (k, v) in map {
                if k.contains('\0') {
                    return Err(format!("argument '{key}' key must not contain NUL bytes"));
                }
                let val_str = v.as_str().ok_or_else(|| {
                    format!(
                        "argument '{key}.{}' must be a string",
                        crate::redact::redact(k)
                    )
                })?;
                if val_str.contains('\0') {
                    return Err(format!(
                        "argument '{key}.{}' must not contain NUL bytes",
                        crate::redact::redact(k)
                    ));
                }
                let k_trimmed = k.trim();
                if !k_trimmed.is_empty() {
                    out.insert(k_trimmed.to_string(), val_str.to_string());
                }
            }
            Ok(out)
        }
        Some(_) => Err(format!(
            "argument '{key}' must be a JSON object with string values"
        )),
    }
}

fn validate_eval_case(case: &RagEvalCase, idx: usize) -> Result<(), String> {
    if case.query.contains('\0') {
        return Err(format!(
            "evaluation case at index {idx} field 'query' must not contain NUL bytes"
        ));
    }
    if case.query.trim().is_empty() {
        return Err(format!(
            "evaluation case at index {idx} must have a non-empty 'query'"
        ));
    }
    if case.expected_doc_ids.len() > MAX_TAGS {
        return Err(format!(
            "evaluation case at index {idx} field 'expected_doc_ids' exceeds maximum of {MAX_TAGS} items (got {})",
            case.expected_doc_ids.len()
        ));
    }
    for (doc_idx, doc_id) in case.expected_doc_ids.iter().enumerate() {
        if doc_id.contains('\0') {
            return Err(format!(
                "evaluation case at index {idx} field 'expected_doc_ids[{doc_idx}]' must not contain NUL bytes"
            ));
        }
    }
    if case.expected_keywords.len() > MAX_TAGS {
        return Err(format!(
            "evaluation case at index {idx} field 'expected_keywords' exceeds maximum of {MAX_TAGS} items (got {})",
            case.expected_keywords.len()
        ));
    }
    for (kw_idx, kw) in case.expected_keywords.iter().enumerate() {
        if kw.contains('\0') {
            return Err(format!(
                "evaluation case at index {idx} field 'expected_keywords[{kw_idx}]' must not contain NUL bytes"
            ));
        }
    }
    if case
        .reference_answer
        .as_deref()
        .is_some_and(|s| s.contains('\0'))
    {
        return Err(format!(
            "evaluation case at index {idx} field 'reference_answer' must not contain NUL bytes"
        ));
    }
    if case
        .candidate_answer
        .as_deref()
        .is_some_and(|s| s.contains('\0'))
    {
        return Err(format!(
            "evaluation case at index {idx} field 'candidate_answer' must not contain NUL bytes"
        ));
    }
    Ok(())
}

fn optional_opt_bool(args: &Map<String, Value>, key: &str) -> Result<Option<bool>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Bool(b)) => Ok(Some(*b)),
        Some(_) => Err(format!("argument '{key}' must be a boolean")),
    }
}

fn optional_bool(args: &Map<String, Value>, key: &str, default: bool) -> Result<bool, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default),
        Some(Value::Bool(b)) => Ok(*b),
        Some(_) => Err(format!("argument '{key}' must be a boolean")),
    }
}

fn optional_usize_clamped(
    args: &Map<String, Value>,
    key: &str,
    default: usize,
    min: usize,
    max: usize,
) -> Result<usize, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default.clamp(min, max)),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| format!("argument '{key}' must be a non-negative integer"))?;
            Ok(usize::try_from(v).unwrap_or(usize::MAX).clamp(min, max))
        }
        Some(_) => Err(format!("argument '{key}' must be an integer")),
    }
}

fn optional_opt_usize_clamped(
    args: &Map<String, Value>,
    key: &str,
    min: usize,
    max: usize,
) -> Result<Option<usize>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| format!("argument '{key}' must be a non-negative integer"))?;
            Ok(Some(usize::try_from(v).unwrap_or(usize::MAX).clamp(min, max)))
        }
        Some(_) => Err(format!("argument '{key}' must be an integer")),
    }
}

fn optional_opt_f64_clamped(
    args: &Map<String, Value>,
    key: &str,
    min: f64,
    max: f64,
) -> Result<Option<f64>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("argument '{key}' must be a finite number"))?;
            Ok(Some(v.clamp(min, max)))
        }
        Some(_) => Err(format!("argument '{key}' must be a number")),
    }
}

fn optional_u64_clamped(
    args: &Map<String, Value>,
    key: &str,
    default: u64,
    min: u64,
    max: u64,
) -> Result<u64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default.clamp(min, max)),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| format!("argument '{key}' must be a non-negative integer"))?;
            Ok(v.clamp(min, max))
        }
        Some(_) => Err(format!("argument '{key}' must be an integer")),
    }
}

fn optional_positive_u32_clamped(
    args: &Map<String, Value>,
    key: &str,
    max: u32,
) -> Result<Option<u32>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_u64()
                .ok_or_else(|| format!("argument '{key}' must be a positive integer"))?;
            if v == 0 {
                return Err(format!("argument '{key}' must be at least 1"));
            }
            let clamped = v.min(u64::from(max));
            let val = u32::try_from(clamped).unwrap_or(max);
            Ok(Some(val))
        }
        Some(_) => Err(format!("argument '{key}' must be an integer")),
    }
}

fn optional_f64_clamped(
    args: &Map<String, Value>,
    key: &str,
    default: f64,
    min: f64,
    max: f64,
) -> Result<f64, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(default.clamp(min, max)),
        Some(Value::Number(n)) => {
            let v = n
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("argument '{key}' must be a finite number"))?;
            Ok(v.clamp(min, max))
        }
        Some(_) => Err(format!("argument '{key}' must be a number")),
    }
}

fn optional_f32_clamped(
    args: &Map<String, Value>,
    key: &str,
    min: f32,
    max: f32,
) -> Result<Option<f32>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Number(n)) => {
            let v = n
                .as_f64()
                .filter(|x| x.is_finite())
                .ok_or_else(|| format!("argument '{key}' must be a finite number"))?;
            Ok(Some(v.clamp(f64::from(min), f64::from(max)) as f32))
        }
        Some(_) => Err(format!("argument '{key}' must be a number")),
    }
}

fn validate_output_dir(raw: &str, auth: &AuthContext) -> Result<String, String> {
    if matches!(auth, AuthContext::Guest { .. }) {
        return Err(
            "forbidden: guest token cannot specify custom 'output_dir' (requires Master or LocalOpen access)"
                .to_string(),
        );
    }
    reject_nul_bytes(raw, "output_dir")?;
    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("argument 'output_dir' must not contain '..' path traversal".to_string());
    }
    Ok(raw.to_string())
}

fn validate_repo_dir(raw: &str) -> Result<String, String> {
    reject_nul_bytes(raw, "repo_dir")?;
    if raw.len() > MAX_PHASE28_REPO_DIR_BYTES {
        return Err(format!(
            "argument 'repo_dir' exceeds maximum length of {MAX_PHASE28_REPO_DIR_BYTES} bytes"
        ));
    }
    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("argument 'repo_dir' must not contain '..' path traversal".to_string());
    }
    Ok(raw.to_string())
}

fn parse_memory_kind(raw: &str) -> Result<MemoryKind, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "semantic" => Ok(MemoryKind::Semantic),
        "episodic" | "event" | "session" => Ok(MemoryKind::Episodic),
        "procedural" | "howto" | "workflow" | "skill" => Ok(MemoryKind::Procedural),
        "decision" | "adr" | "choice" => Ok(MemoryKind::Decision),
        "preference" | "pref" | "style" | "rule" => Ok(MemoryKind::Preference),
        "project_fact" | "project" | "architecture" => Ok(MemoryKind::ProjectFact),
        "bug_fix" | "bug" | "fix" | "postmortem" => Ok(MemoryKind::BugFix),
        "bookmark" | "link" | "reference" => Ok(MemoryKind::Bookmark),
        _ => Err(format!(
            "unknown memory kind '{}'; valid values: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, bookmark",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_brain_doc_kind(raw: &str) -> Result<BrainDocKind, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "memory" => Ok(BrainDocKind::Memory),
        "session" => Ok(BrainDocKind::Session),
        "markdown" | "md" => Ok(BrainDocKind::Markdown),
        "obsidian_note" | "obsidian" => Ok(BrainDocKind::ObsidianNote),
        "code_file" | "code" => Ok(BrainDocKind::CodeFile),
        "ocr_note" | "ocr" => Ok(BrainDocKind::OcrNote),
        "asr_transcript" | "asr" => Ok(BrainDocKind::AsrTranscript),
        "plain_text" | "text" | "txt" => Ok(BrainDocKind::PlainText),
        "json_data" | "json" => Ok(BrainDocKind::JsonData),
        "html_page" | "html" => Ok(BrainDocKind::HtmlPage),
        _ => Err(format!(
            "unknown document kind '{}'; valid values: memory, session, markdown, obsidian_note, code_file, ocr_note, asr_transcript, plain_text, json_data, html_page",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_rag_mode(raw: &str) -> Result<RetrievalMode, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "bm25" | "keyword" | "lexical" => Ok(RetrievalMode::Bm25),
        "vector" | "dense" | "semantic" => Ok(RetrievalMode::Vector),
        "hybrid" | "rrf" => Ok(RetrievalMode::Hybrid),
        _ => Err(format!(
            "unknown RAG mode '{}'; valid values: bm25, vector, hybrid",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_retrieval_mode(raw: &str) -> Result<RetrievalMode, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "bm25" | "keyword" | "lexical" => Ok(RetrievalMode::Bm25),
        "vector" | "dense" | "semantic" => Ok(RetrievalMode::Vector),
        "hybrid" | "rrf" => Ok(RetrievalMode::Hybrid),
        "graph_local" | "local" => Ok(RetrievalMode::GraphLocal),
        "graph_global" | "global" => Ok(RetrievalMode::GraphGlobal),
        "graph_hybrid" | "drift" | "graphrag" | "graph" => Ok(RetrievalMode::GraphHybrid),
        _ => Err(format!(
            "unknown retrieval mode '{}'; valid values: bm25, vector, hybrid, graph_local, graph_global, graph_hybrid",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_graph_mode(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "local" | "graph_local" => Ok("local"),
        "global" | "graph_global" => Ok("global"),
        "hybrid" | "drift" | "graph_hybrid" => Ok("hybrid"),
        _ => Err(format!(
            "unknown graph query mode '{}'; valid values: local, global, hybrid, drift",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_dataset_format(raw: &str) -> Result<BrainDatasetFormat, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "rag_sft" | "rag" => Ok(BrainDatasetFormat::RagSft),
        "graph_sft" | "graph" | "graphrag" => Ok(BrainDatasetFormat::GraphSft),
        "embedding_triplets" | "embedding" | "triplets" => {
            Ok(BrainDatasetFormat::EmbeddingTriplets)
        }
        "rag_dpo" | "dpo" | "preference" => Ok(BrainDatasetFormat::RagDpo),
        "memory_sft" | "memory" => Ok(BrainDatasetFormat::MemorySft),
        _ => Err(format!(
            "unknown dataset format '{}'; valid values: rag_sft, graph_sft, embedding_triplets, rag_dpo, memory_sft",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_token_permission(raw: &str) -> Result<TokenPermission, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "read_only" | "readonly" | "ro" => Ok(TokenPermission::ReadOnly),
        "read_write" | "readwrite" | "rw" => Ok(TokenPermission::ReadWrite),
        _ => Err(format!(
            "unknown token permission '{}'; valid values: read_only, read_write",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_license_target_use(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "finetune_weights" | "finetune" | "training" | "train" => Ok("finetune_weights"),
        "rag_only" | "rag" | "retrieval" => Ok("rag_only"),
        _ => Err(format!(
            "unknown target_use '{}'; valid values: finetune_weights, rag_only",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_blackboard_kind(raw: &str) -> Result<BlackboardKind, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "finding" => Ok(BlackboardKind::Finding),
        "task_claim" | "task" | "claim" => Ok(BlackboardKind::TaskClaim),
        "warning" | "warn" => Ok(BlackboardKind::Warning),
        "artifact" => Ok(BlackboardKind::Artifact),
        "question" => Ok(BlackboardKind::Question),
        _ => Err(format!(
            "unknown blackboard kind '{}'; valid values: finding, task_claim, warning, artifact, question",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_blackboard_post_action(raw: &str) -> Result<&'static str, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "post" => Ok("post"),
        "register_agent" => Ok("register_agent"),
        "complete_agent" => Ok("complete_agent"),
        "temp_write" => Ok("temp_write"),
        "temp_promote" => Ok("temp_promote"),
        "temp_clear" => Ok("temp_clear"),
        "task_start" => Ok("task_start"),
        "task_checkpoint" => Ok("task_checkpoint"),
        "task_interrupt" => Ok("task_interrupt"),
        "task_resume" => Ok("task_resume"),
        "task_complete" => Ok("task_complete"),
        _ => Err(format!(
            "unknown panyaforge_blackboard_post action '{}'; valid values: {}",
            crate::redact::redact(raw.trim()),
            BLACKBOARD_POST_ACTION_ENUM.join(", ")
        )),
    }
}

fn parse_blackboard_read_action(raw: &str) -> Result<&'static str, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "read" => Ok("read"),
        "workspace_status" => Ok("workspace_status"),
        "agent_tree" => Ok("agent_tree"),
        "temp_read" => Ok("temp_read"),
        "task_status" => Ok("task_status"),
        "check_drift" => Ok("check_drift"),
        _ => Err(format!(
            "unknown panyaforge_blackboard_read action '{}'; valid values: {}",
            crate::redact::redact(raw.trim()),
            BLACKBOARD_READ_ACTION_ENUM.join(", ")
        )),
    }
}

fn parse_agent_status(raw: &str) -> Result<AgentStatus, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "active" => Ok(AgentStatus::Active),
        "paused" | "suspended" | "waiting" => Ok(AgentStatus::Paused),
        "completed" | "done" | "finished" => Ok(AgentStatus::Completed),
        "cancelled" | "canceled" | "killed" | "aborted" => Ok(AgentStatus::Cancelled),
        _ => Err(format!(
            "unknown agent status '{}'; valid values: active, paused, completed, cancelled",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_temp_memory_kind(raw: &str) -> Result<TempMemoryKind, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "scratch" => Ok(TempMemoryKind::Scratch),
        "hypothesis" | "idea" | "guess" => Ok(TempMemoryKind::Hypothesis),
        "observation" | "obs" | "finding" | "note" => Ok(TempMemoryKind::Observation),
        "constraint" | "rule" | "limit" => Ok(TempMemoryKind::Constraint),
        "checkpoint_note" | "checkpoint" | "resume_note" => Ok(TempMemoryKind::CheckpointNote),
        "partial_result" | "partial" | "result" | "draft" => Ok(TempMemoryKind::PartialResult),
        _ => Err(format!(
            "unknown temp memory kind '{}'; valid values: scratch, hypothesis, observation, constraint, checkpoint_note, partial_result",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_temp_memory_visibility(raw: &str) -> Result<TempMemoryVisibility, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "private" | "self" | "agent_only" => Ok(TempMemoryVisibility::Private),
        "subtree" => Ok(TempMemoryVisibility::Subtree),
        "shared" | "conversation" | "public" | "all" => Ok(TempMemoryVisibility::Shared),
        _ => Err(format!(
            "unknown temp memory visibility '{}'; valid values: private, subtree, shared",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_task_priority(raw: &str) -> Result<TaskPriority, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "normal" => Ok(TaskPriority::Normal),
        "high" | "p1" => Ok(TaskPriority::High),
        "urgent" | "critical" | "p0" => Ok(TaskPriority::Urgent),
        _ => Err(format!(
            "unknown task priority '{}'; valid values: normal, high, urgent",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_task_step_status(raw: &str) -> Result<TaskStepStatus, String> {
    match raw
        .trim()
        .to_ascii_lowercase()
        .replace(['-', ' '], "_")
        .as_str()
    {
        "pending" | "todo" => Ok(TaskStepStatus::Pending),
        "in_progress" | "active" | "doing" | "working" => Ok(TaskStepStatus::InProgress),
        "done" | "completed" | "finished" => Ok(TaskStepStatus::Done),
        "blocked" | "stuck" | "paused" => Ok(TaskStepStatus::Blocked),
        _ => Err(format!(
            "unknown task step status '{}'; valid values: pending, in_progress, done, blocked",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_drift_lang(raw: &str) -> Result<Option<String>, String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "auto" => Ok(None),
        "en" | "english" => Ok(Some("en".to_string())),
        "th" | "thai" => Ok(Some("th".to_string())),
        _ => Err(format!(
            "unknown lang '{}'; valid values: auto, en, th",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_task_steps_arg(
    args: &Map<String, Value>,
    key: &str,
) -> Result<Option<Vec<TaskStep>>, String> {
    match args.get(key) {
        None | Some(Value::Null) => Ok(None),
        Some(Value::Array(items)) => {
            if items.len() > MAX_WORKSPACE_STEPS {
                return Err(format!(
                    "argument '{key}' exceeds maximum of {MAX_WORKSPACE_STEPS} items (got {})",
                    items.len()
                ));
            }
            let mut out = Vec::with_capacity(items.len());
            for (idx, item) in items.iter().enumerate() {
                match item {
                    Value::String(s) => {
                        let elem_key = format!("{key}[{idx}]");
                        reject_nul_bytes(s, &elem_key)?;
                        let trimmed = s.trim();
                        if trimmed.is_empty() {
                            return Err(format!("argument '{elem_key}' must not be empty"));
                        }
                        out.push(TaskStep {
                            title: trimmed.to_string(),
                            status: TaskStepStatus::Pending,
                            owner_agent_id: None,
                            note: None,
                        });
                    }
                    Value::Object(obj) => {
                        let title_key = format!("{key}[{idx}].title");
                        let title = match obj.get("title") {
                            Some(Value::String(s)) => {
                                reject_nul_bytes(s, &title_key)?;
                                let trimmed = s.trim();
                                if trimmed.is_empty() {
                                    return Err(format!("argument '{title_key}' must not be empty"));
                                }
                                trimmed.to_string()
                            }
                            None | Some(Value::Null) => {
                                return Err(format!("missing required argument: {title_key}"));
                            }
                            Some(_) => {
                                return Err(format!("argument '{title_key}' must be a string"));
                            }
                        };
                        let status = match obj.get("status") {
                            None | Some(Value::Null) => TaskStepStatus::Pending,
                            Some(Value::String(s)) => {
                                reject_nul_bytes(s, &format!("{key}[{idx}].status"))?;
                                let trimmed = s.trim();
                                if trimmed.is_empty() {
                                    TaskStepStatus::Pending
                                } else {
                                    parse_task_step_status(trimmed)?
                                }
                            }
                            Some(_) => {
                                return Err(format!(
                                    "argument '{key}[{idx}].status' must be a string"
                                ));
                            }
                        };
                        let owner_agent_id = match obj.get("owner_agent_id") {
                            None | Some(Value::Null) => None,
                            Some(Value::String(s)) => {
                                reject_nul_bytes(s, &format!("{key}[{idx}].owner_agent_id"))?;
                                let trimmed = s.trim();
                                if trimmed.is_empty() {
                                    None
                                } else {
                                    Some(trimmed.to_string())
                                }
                            }
                            Some(_) => {
                                return Err(format!(
                                    "argument '{key}[{idx}].owner_agent_id' must be a string"
                                ));
                            }
                        };
                        let note = match obj.get("note") {
                            None | Some(Value::Null) => None,
                            Some(Value::String(s)) => {
                                reject_nul_bytes(s, &format!("{key}[{idx}].note"))?;
                                let trimmed = s.trim();
                                if trimmed.is_empty() {
                                    None
                                } else {
                                    Some(trimmed.to_string())
                                }
                            }
                            Some(_) => {
                                return Err(format!(
                                    "argument '{key}[{idx}].note' must be a string"
                                ));
                            }
                        };
                        out.push(TaskStep {
                            title,
                            status,
                            owner_agent_id,
                            note,
                        });
                    }
                    _ => {
                        return Err(format!(
                            "argument '{key}[{idx}]' must be a string or an object with a 'title' field"
                        ));
                    }
                }
            }
            Ok(Some(out))
        }
        Some(_) => Err(format!(
            "argument '{key}' must be an array of step strings or objects"
        )),
    }
}

fn parse_consolidate_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "consolidate" => Ok("consolidate"),
        "mine_workflows" => Ok("mine_workflows"),
        "detect_gaps" => Ok("detect_gaps"),
        "heal" => Ok("heal"),
        _ => Err(format!(
            "unknown brain consolidate action '{}'; valid values: consolidate, mine_workflows, detect_gaps, heal",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_time_travel_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "query" => Ok("query"),
        "contradictions" => Ok("contradictions"),
        "diff" => Ok("diff"),
        _ => Err(format!(
            "unknown time-travel action '{}'; valid values: query, contradictions, diff",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_raptor_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "query" => Ok("query"),
        "build" => Ok("build"),
        _ => Err(format!(
            "unknown raptor action '{}'; valid values: query, build",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_code_impact_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "blast_radius" => Ok("blast_radius"),
        "orphans" => Ok("orphans"),
        "hotspots" => Ok("hotspots"),
        "recommend_tests" => Ok("recommend_tests"),
        "trace" => Ok("trace"),
        "build" => Ok("build"),
        _ => Err(format!(
            "unknown code impact action '{}'; valid values: blast_radius, orphans, hotspots, recommend_tests, trace, build",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_feedback_log_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "log" => Ok("log"),
        "list" => Ok("list"),
        _ => Err(format!(
            "unknown feedback log action '{}'; valid values: log, list",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_feedback_kind(raw: &str) -> Result<FeedbackKind, String> {
    FeedbackKind::parse_kind(raw).map_err(|_| {
        format!(
            "unknown feedback kind '{}'; valid values: low_confidence_miss, user_correction, wrong_citation, positive_signal",
            crate::redact::redact(raw.trim())
        )
    })
}

fn parse_flywheel_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "run" => Ok("run"),
        "mine" => Ok("mine"),
        "ledger" => Ok("ledger"),
        _ => Err(format!(
            "unknown flywheel action '{}'; valid values: run, mine, ledger",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_benchmark_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "run" => Ok("run"),
        "latest" => Ok("latest"),
        _ => Err(format!(
            "unknown benchmark action '{}'; valid values: run, latest",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_sync_bundle_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "export" => Ok("export"),
        "import" => Ok("import"),
        "verify" => Ok("verify"),
        "delta_export" => Ok("delta_export"),
        "delta_import" => Ok("delta_import"),
        "delta_verify" => Ok("delta_verify"),
        _ => Err(format!(
            "unknown sync bundle action '{}'; valid values: export, import, verify, delta_export, delta_import, delta_verify",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_budget_profile(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "balanced" => Ok("balanced"),
        "coding" => Ok("coding"),
        "research" => Ok("research"),
        "compact" => Ok("compact"),
        _ => Err(format!(
            "unknown budget profile '{}'; valid values: balanced, coding, research, compact",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_hippo_graph_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "stats" => Ok("stats"),
        "query" => Ok("query"),
        "conductance" => Ok("conductance"),
        "wave2" => Ok("wave2"),
        "predict_links" => Ok("predict_links"),
        "analogical_bridges" => Ok("analogical_bridges"),
        "supernodes" => Ok("supernodes"),
        "plasticity" => Ok("plasticity"),
        "plasticity_train" => Ok("plasticity_train"),
        "plasticity_reset" => Ok("plasticity_reset"),
        "build" => Ok("build"),
        _ => Err(format!(
            "unknown hippo graph action '{}'; valid values: stats, query, conductance, wave2, predict_links, analogical_bridges, supernodes, plasticity, plasticity_train, plasticity_reset, build",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_brain_skills_action(raw: &str) -> Result<&'static str, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "mine" => Ok("mine"),
        "list" => Ok("list"),
        "approve" => Ok("approve"),
        "report_outcome" => Ok("report_outcome"),
        "export_md" => Ok("export_md"),
        "ingest_video" => Ok("ingest_video"),
        _ => Err(format!(
            "unknown brain skills action '{}'; valid values: mine, list, approve, report_outcome, export_md, ingest_video",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_skill_provenance(raw: &str) -> Result<crate::brain::SkillProvenance, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "first_party_sop" | "my_sop" => Ok(crate::brain::SkillProvenance::FirstPartySop),
        "external_video" => Ok(crate::brain::SkillProvenance::ExternalVideo),
        "mined_session" => Ok(crate::brain::SkillProvenance::MinedSession),
        _ => Err(format!(
            "unknown provenance '{}'; valid values: first_party_sop, my_sop, external_video, mined_session",
            crate::redact::redact(raw.trim())
        )),
    }
}

fn parse_hippo_retrieval_mode(
    raw: &str,
) -> Result<crate::graphrag::hippo::HippoRetrievalMode, String> {
    match raw.trim().to_ascii_lowercase().replace('-', "_").as_str() {
        "enhanced" | "panyaforge_enhanced" | "panya_forge_enhanced" => {
            Ok(crate::graphrag::hippo::HippoRetrievalMode::PanyaForgeEnhanced)
        }
        "v2" | "hippo_v2" | "hipporag_v2" | "hippo_v2_faithful" | "faithful" => {
            Ok(crate::graphrag::hippo::HippoRetrievalMode::HippoV2Faithful)
        }
        _ => Err(format!(
            "unknown hippo retrieval mode '{}'; valid values: enhanced, v2",
            crate::redact::redact(raw.trim())
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    fn call_ok(paths: &StorePaths, tool: &str, args: Value) -> Value {
        let map = args
            .as_object()
            .expect("test args must be a JSON object")
            .clone();
        let res = try_handle_brain_tool(paths, tool, &map)
            .unwrap_or_else(|| panic!("expected tool '{tool}' to be handled"))
            .unwrap_or_else(|e| panic!("tool '{tool}' unexpectedly failed: {e}"));

        let text = res["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("tool '{tool}' missing text content: {res}"));
        assert!(
            !text.is_empty(),
            "tool '{tool}' text content must not be empty"
        );
        assert!(
            res.get("structuredContent").is_some(),
            "tool '{tool}' missing structuredContent: {res}"
        );
        res
    }

    fn call_err(paths: &StorePaths, tool: &str, args: Value) -> String {
        let map = args
            .as_object()
            .expect("test args must be a JSON object")
            .clone();
        match try_handle_brain_tool(paths, tool, &map) {
            Some(Err(err)) => err,
            Some(Ok(val)) => panic!("expected tool '{tool}' to fail, got Ok({val})"),
            None => panic!("expected tool '{tool}' to be handled"),
        }
    }

    fn call_scoped_ok(
        paths: &StorePaths,
        tool: &str,
        args: Value,
        auth: &AuthContext,
    ) -> Value {
        let map = args
            .as_object()
            .expect("test args must be a JSON object")
            .clone();
        let res = try_handle_brain_tool_scoped(paths, tool, &map, auth)
            .unwrap_or_else(|| panic!("expected tool '{tool}' to be handled"))
            .unwrap_or_else(|e| panic!("scoped tool '{tool}' unexpectedly failed: {e}"));

        let text = res["content"][0]["text"]
            .as_str()
            .unwrap_or_else(|| panic!("tool '{tool}' missing text content: {res}"));
        assert!(
            !text.is_empty(),
            "tool '{tool}' text content must not be empty"
        );
        assert!(
            res.get("structuredContent").is_some(),
            "tool '{tool}' missing structuredContent: {res}"
        );
        res
    }

    fn call_scoped_err(
        paths: &StorePaths,
        tool: &str,
        args: Value,
        auth: &AuthContext,
    ) -> String {
        let map = args
            .as_object()
            .expect("test args must be a JSON object")
            .clone();
        match try_handle_brain_tool_scoped(paths, tool, &map, auth) {
            Some(Err(err)) => err,
            Some(Ok(val)) => panic!("expected scoped tool '{tool}' to fail, got Ok({val})"),
            None => panic!("expected tool '{tool}' to be handled"),
        }
    }

    #[test]
    fn test_brain_tool_definitions_count_uniqueness_and_schema_validity() {
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "expected exactly 50 brain MCP tools");

        let expected: HashSet<&str> = [
            "panyaforge_brain_remember",
            "panyaforge_brain_remember_batch",
            "panyaforge_brain_recall",
            "panyaforge_brain_forget",
            "panyaforge_brain_update",
            "panyaforge_brain_ingest",
            "panyaforge_brain_timeline",
            "panyaforge_brain_overview",
            "panyaforge_brain_conflicts",
            "panyaforge_rag_index",
            "panyaforge_rag_query",
            "panyaforge_rag_pack",
            "panyaforge_rag_similar",
            "panyaforge_rag_agentic",
            "panyaforge_raptor_query",
            "panyaforge_graph_build",
            "panyaforge_graph_query",
            "panyaforge_graph_neighbors",
            "panyaforge_graph_path",
            "panyaforge_graph_communities",
            "panyaforge_graph_bridges",
            "panyaforge_graph_time_travel",
            "panyaforge_hippo_graph",
            "panyaforge_prospective_prefetch",
            "panyaforge_code_impact",
            "panyaforge_explain_why",
            "panyaforge_feedback_log",
            "panyaforge_flywheel_run",
            "panyaforge_run_benchmark",
            "panyaforge_sync_bundle",
            "panyaforge_budget_pack",
            "panyaforge_verify_answer",
            "panyaforge_bridge_export_dataset",
            "panyaforge_bridge_export_mcp_sft",
            "panyaforge_bridge_eval",
            "panyaforge_bridge_compare_modes",
            "panyaforge_unified_search",
            "panyaforge_brain_start",
            "panyaforge_brain_learn",
            "panyaforge_brain_review",
            "panyaforge_brain_verify_quote",
            "panyaforge_brain_exclude",
            "panyaforge_token_manage",
            "panyaforge_corpus_catalog",
            "panyaforge_corpus_license_check",
            "panyaforge_blackboard_post",
            "panyaforge_blackboard_read",
            "panyaforge_brain_watch_sync",
            "panyaforge_brain_consolidate",
            "panyaforge_brain_skills",
        ]
        .into_iter()
        .collect();

        let mut seen = HashSet::new();
        for def in &defs {
            let name = def["name"].as_str().expect("tool must have string name");
            assert!(seen.insert(name), "duplicate tool definition: {name}");
            assert!(
                expected.contains(name),
                "unexpected tool definition: {name}"
            );

            let desc = def["description"]
                .as_str()
                .expect("tool must have description");
            assert!(
                !desc.trim().is_empty(),
                "tool '{name}' description must not be empty"
            );

            let schema = &def["inputSchema"];
            assert_eq!(
                schema["type"], "object",
                "tool '{name}' inputSchema must be object"
            );
            let props = schema["properties"]
                .as_object()
                .unwrap_or_else(|| panic!("tool '{name}' inputSchema.properties must be object"));

            if let Some(required) = schema.get("required").and_then(Value::as_array) {
                for req_field in required {
                    let key = req_field
                        .as_str()
                        .expect("required entry must be a string");
                    assert!(
                        props.contains_key(key),
                        "tool '{name}' required field '{key}' missing from properties"
                    );
                }
            }
        }
        assert_eq!(seen.len(), expected.len());
    }

    #[test]
    fn test_unknown_tool_returns_none() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let empty = Map::new();

        assert!(try_handle_brain_tool(&paths, "panyaforge_status", &empty).is_none());
        assert!(try_handle_brain_tool(&paths, "factory_search", &empty).is_none());
        assert!(try_handle_brain_tool(&paths, "panyaforge_nonexistent", &empty).is_none());
    }

    #[test]
    fn test_validation_clamping_and_secret_redaction() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Missing or blank required parameters are strictly rejected.
        for (tool, args) in [
            ("panyaforge_brain_remember", json!({})),
            ("panyaforge_brain_remember", json!({ "content": "   " })),
            ("panyaforge_brain_remember_batch", json!({})),
            ("panyaforge_brain_remember_batch", json!({ "items": [] })),
            ("panyaforge_brain_forget", json!({ "id": "" })),
            ("panyaforge_brain_update", json!({})),
            ("panyaforge_brain_update", json!({ "id": "  " })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "content": "   " })),
            ("panyaforge_rag_query", json!({ "query": "  " })),
            ("panyaforge_rag_pack", json!({})),
            ("panyaforge_rag_similar", json!({})),
            ("panyaforge_rag_similar", json!({ "chunk_id": "  " })),
            ("panyaforge_graph_query", json!({ "query": "" })),
            ("panyaforge_graph_neighbors", json!({ "entity": "  " })),
            ("panyaforge_graph_path", json!({ "from": "A" })),
            ("panyaforge_graph_path", json!({ "from": "A", "to": "  " })),
        ] {
            let err = call_err(&paths, tool, args);
            assert!(!err.is_empty(), "tool '{tool}' should report clear error");
        }

        // Invalid enum values, negative integers, and path traversal are rejected.
        assert!(call_err(
            &paths,
            "panyaforge_brain_remember",
            json!({ "content": "ok", "kind": "invalid_kind" })
        )
        .contains("unknown memory kind"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_query",
            json!({ "query": "rust", "mode": "bogus" })
        )
        .contains("unknown RAG mode"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_query",
            json!({ "query": "rust", "top_k": -1 })
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_graph_query",
            json!({ "query": "rust", "mode": "bad_mode" })
        )
        .contains("unknown graph query mode"));
        assert!(call_err(
            &paths,
            "panyaforge_bridge_export_dataset",
            json!({ "format": "rag_sft", "output_dir": "../escape" })
        )
        .contains("traversal"));

        // Clamping: out-of-range positive values are clamped cleanly.
        let recall_high = call_ok(
            &paths,
            "panyaforge_brain_recall",
            json!({ "top_k": 9999 }),
        );
        assert_eq!(recall_high["structuredContent"]["top_k"], 50);

        let recall_low = call_ok(&paths, "panyaforge_brain_recall", json!({ "top_k": 0 }));
        assert_eq!(recall_low["structuredContent"]["top_k"], 1);

        let neighbors_clamped = call_ok(
            &paths,
            "panyaforge_graph_neighbors",
            json!({ "entity": "PanyaForge", "max_hops": 99, "max_nodes": 500 }),
        );
        assert_eq!(neighbors_clamped["structuredContent"]["max_hops"], 4);
        assert_eq!(neighbors_clamped["structuredContent"]["max_nodes"], 200);

        let pack_clamped = call_ok(
            &paths,
            "panyaforge_rag_pack",
            json!({
                "query": "PanyaForge",
                "top_k": 100,
                "max_hops": 0,
                "max_context_tokens": 32,
                "include_graph": true
            }),
        );
        assert_eq!(pack_clamped["structuredContent"]["top_k"], 50);
        assert_eq!(pack_clamped["structuredContent"]["max_hops"], 1);
        assert_eq!(
            pack_clamped["structuredContent"]["max_context_tokens"],
            128
        );

        let pack_upper = call_ok(
            &paths,
            "panyaforge_rag_pack",
            json!({
                "query": "PanyaForge",
                "max_context_tokens": 999_999,
                "include_graph": false
            }),
        );
        assert_eq!(
            pack_upper["structuredContent"]["max_context_tokens"],
            32_000
        );

        // Secret redaction in both responses and error messages.
        let fake_secret = concat!("sk-", "proj-secretTokenValue1234567890abcdef");
        let mem_res = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": format!("Never commit API key {fake_secret} to git"),
                "title": format!("Key hygiene {fake_secret}"),
                "source_agent": "codex"
            }),
        );
        let mem_text = mem_res["content"][0]["text"].as_str().unwrap();
        assert!(!mem_text.contains(fake_secret));
        assert!(mem_text.contains("[REDACTED]"));

        let err_with_secret = call_err(
            &paths,
            "panyaforge_rag_query",
            json!({ "query": "check", "mode": fake_secret }),
        );
        assert!(!err_with_secret.contains(fake_secret));
        assert!(err_with_secret.contains("[REDACTED]"));
    }

    #[test]
    fn test_end_to_end_second_brain_rag_graph_and_bridge_pipeline() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        fs::create_dir_all(&notes_dir).unwrap();

        fs::write(
            notes_dir.join("architecture.md"),
            "# PanyaForge Architecture\n\n\
             PanyaForge uses Hybrid RAG combining Okapi BM25F and signed vector hashing with RRF fusion.\n\
             GraphRAG connects PanyaForge to vLLM and MLX for local Thai and English inference.\n\
             See also [[Hybrid RAG]] and [[vLLM Serving]].\n\n\
             ## Thai Summary\n\
             ระบบ PanyaForge รองรับ Second Brain และการค้นหาแบบ Hybrid RAG พร้อม Knowledge Graph สำหรับภาษาไทยและอังกฤษ\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);

        // 1. Remember explicit memories across agents
        let mem1 = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "PanyaForge serves Qwen2.5-7B-Instruct via vLLM on RTX 4090 and MLX on Apple Silicon.",
                "title": "Serving Stack Decision",
                "kind": "decision",
                "namespace": "panyaforge",
                "tags": ["serving", "vllm", "mlx"],
                "source_agent": "claude-code",
                "importance": 0.95,
                "pinned": true,
                "ttl_days": 90
            }),
        );
        let mem1_id = mem1["structuredContent"]["memory"]["id"]
            .as_str()
            .expect("remember must return memory id")
            .to_string();

        let _mem2 = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "ใช้ atomic_write เสมอเมื่อบันทึกไฟล์ JSONL ใน PanyaForge เพื่อป้องกันข้อมูลเสียหาย",
                "title": "Atomic Persistence Rule",
                "kind": "preference",
                "namespace": "panyaforge",
                "tags": ["rust", "storage"],
                "source_agent": "codex",
                "importance": 0.85
            }),
        );

        // 2. Recall memories
        let recalled = call_ok(
            &paths,
            "panyaforge_brain_recall",
            json!({
                "query": "vLLM MLX serving",
                "namespace": "panyaforge",
                "top_k": 5
            }),
        );
        assert!(
            recalled["structuredContent"]["total_hits"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );

        // 3. Ingest vault + memories with auto_index_rag & auto_build_graph (defaults = true)
        let ingested = call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "panyaforge",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": true,
                "include_ocr_asr": false
            }),
        );
        assert!(
            ingested["structuredContent"]["ingest"]["documents_total"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        assert!(
            ingested["structuredContent"]["ingest"]["chunks_total"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        assert!(
            ingested["structuredContent"]["rag_index"]["chunks_indexed"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        assert!(ingested["structuredContent"]["graph_build"].is_object());

        // 4. Timeline & Overview
        let timeline = call_ok(
            &paths,
            "panyaforge_brain_timeline",
            json!({ "namespace": "panyaforge", "limit": 10 }),
        );
        assert!(
            timeline["structuredContent"]["count"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );

        let overview = call_ok(&paths, "panyaforge_brain_overview", json!({}));
        assert_eq!(overview["structuredContent"]["memories_count"], 2);
        assert_eq!(overview["structuredContent"]["pinned_memories"], 1);
        assert!(
            overview["structuredContent"]["rag_indexed_chunks"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );

        // 5. Explicit RAG index, RAG query (bm25/vector/hybrid), and RAG pack
        let rag_idx = call_ok(&paths, "panyaforge_rag_index", json!({}));
        assert!(
            rag_idx["structuredContent"]["chunks_indexed"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );

        for mode in ["bm25", "vector", "hybrid"] {
            let rag_res = call_ok(
                &paths,
                "panyaforge_rag_query",
                json!({
                    "query": "PanyaForge Hybrid RAG BM25F vLLM",
                    "mode": mode,
                    "namespace": "panyaforge",
                    "top_k": 5,
                    "alpha": 0.5,
                    "mmr_lambda": 0.75,
                    "max_context_tokens": 1024
                }),
            );
            assert!(
                !rag_res["structuredContent"]["hits"]
                    .as_array()
                    .unwrap()
                    .is_empty(),
                "mode '{mode}' should return at least one hit"
            );
            assert!(
                !rag_res["structuredContent"]["packed_context"]["text"]
                    .as_str()
                    .unwrap_or("")
                    .is_empty()
            );
        }

        let packed = call_ok(
            &paths,
            "panyaforge_rag_pack",
            json!({
                "query": "PanyaForge vLLM MLX Hybrid RAG",
                "namespace": "panyaforge",
                "max_context_tokens": 1024,
                "include_graph": true
            }),
        );
        assert!(
            packed["structuredContent"]["packed_context"]["chunks_included"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        let packed_xml = packed["structuredContent"]["mcp_xml"]
            .as_str()
            .expect("rag pack must include mcp_xml");
        assert!(packed_xml.starts_with("<panyaforge_second_brain_context>"));
        assert!(packed_xml.ends_with("</panyaforge_second_brain_context>"));

        // 6. Graph build, Graph query (local/global/hybrid/drift), neighbors, path, communities
        let graph_built = call_ok(&paths, "panyaforge_graph_build", json!({}));
        assert!(
            graph_built["structuredContent"]["chunks_processed"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );

        for gmode in ["local", "global", "hybrid", "drift"] {
            let gq = call_ok(
                &paths,
                "panyaforge_graph_query",
                json!({
                    "query": "PanyaForge vLLM MLX",
                    "mode": gmode,
                    "top_k": 5,
                    "max_hops": 2,
                    "max_context_tokens": 1024
                }),
            );
            assert!(gq["structuredContent"]["synthesis_en"].is_string());
            assert!(gq["structuredContent"]["synthesis_th"].is_string());
        }

        let neighbors = call_ok(
            &paths,
            "panyaforge_graph_neighbors",
            json!({ "entity": "PanyaForge", "max_hops": 2, "max_nodes": 20 }),
        );
        assert!(neighbors["structuredContent"]["entities"].is_array());

        let path_res = call_ok(
            &paths,
            "panyaforge_graph_path",
            json!({ "from": "PanyaForge", "to": "vLLM", "max_hops": 3 }),
        );
        assert!(path_res["structuredContent"]["explanation_en"].is_string());
        assert!(path_res["structuredContent"]["explanation_th"].is_string());

        let comms = call_ok(
            &paths,
            "panyaforge_graph_communities",
            json!({ "limit": 10 }),
        );
        assert!(comms["structuredContent"]["communities"].is_array());

        // 7. Bridge export dataset (rag_sft & memory_sft)
        let exported = call_ok(
            &paths,
            "panyaforge_bridge_export_dataset",
            json!({
                "format": "rag_sft",
                "namespace": "panyaforge",
                "max_examples": 50,
                "val_ratio": 0.2
            }),
        );
        let train_path = exported["structuredContent"]["train_path"]
            .as_str()
            .expect("export must return train_path");
        assert!(Path::new(train_path).is_file());

        let exported_mem = call_ok(
            &paths,
            "panyaforge_bridge_export_dataset",
            json!({
                "format": "memory_sft",
                "namespace": "panyaforge",
                "max_examples": 20
            }),
        );
        assert!(
            exported_mem["structuredContent"]["train_examples"]
                .as_u64()
                .unwrap_or(0)
                + exported_mem["structuredContent"]["val_examples"]
                    .as_u64()
                    .unwrap_or(0)
                >= 1
        );

        // 8. Bridge eval (self-eval & custom cases)
        let self_eval = call_ok(
            &paths,
            "panyaforge_bridge_eval",
            json!({
                "mode": "hybrid",
                "top_k": 5,
                "max_cases": 5
            }),
        );
        assert_eq!(self_eval["structuredContent"]["used_self_eval"], true);
        let mean_recall = self_eval["structuredContent"]["report"]["mean_recall_at_k"]
            .as_f64()
            .expect("mean_recall_at_k must be a number");
        assert!((0.0..=1.0).contains(&mean_recall));

        let custom_eval = call_ok(
            &paths,
            "panyaforge_bridge_eval",
            json!({
                "mode": "graph_hybrid",
                "top_k": 5,
                "cases": [
                    {
                        "query": "PanyaForge vLLM MLX serving",
                        "expected_keywords": ["PanyaForge", "vLLM", "MLX"]
                    }
                ]
            }),
        );
        assert_eq!(custom_eval["structuredContent"]["used_self_eval"], false);
        assert_eq!(custom_eval["structuredContent"]["cases_evaluated"], 1);

        // 9. Forget memory by ID
        let forgot = call_ok(&paths, "panyaforge_brain_forget", json!({ "id": mem1_id }));
        assert_eq!(forgot["structuredContent"]["deleted"], true);

        let forgot_again = call_ok(&paths, "panyaforge_brain_forget", json!({ "id": mem1_id }));
        assert_eq!(forgot_again["structuredContent"]["deleted"], false);
    }

    #[test]
    fn test_brain_remember_batch_atomic_dedup_and_cap() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Atomic failure: invalid item at index 1 must prevent index 0 from being persisted.
        let atomic_err = call_err(
            &paths,
            "panyaforge_brain_remember_batch",
            json!({
                "items": [
                    { "content": "Valid memory that must not persist on batch failure" },
                    { "content": "   " }
                ]
            }),
        );
        assert!(atomic_err.contains("items[1]"));
        let overview_after_fail = call_ok(&paths, "panyaforge_brain_overview", json!({}));
        assert_eq!(overview_after_fail["structuredContent"]["memories_count"], 0);

        // Exceeding the 100-item batch cap is rejected before writing anything.
        let too_many: Vec<Value> = (0..=MAX_REMEMBER_BATCH_ITEMS)
            .map(|i| json!({ "content": format!("Batch memory item {i}") }))
            .collect();
        let cap_err = call_err(
            &paths,
            "panyaforge_brain_remember_batch",
            json!({ "items": too_many }),
        );
        assert!(cap_err.contains("100"));

        // Valid batch with Thai + English, secret redaction, and in-batch deduplication.
        let fake_secret = concat!("sk-", "proj-batchSecretToken9876543210abcdef");
        let batch_res = call_ok(
            &paths,
            "panyaforge_brain_remember_batch",
            json!({
                "items": [
                    {
                        "content": "PanyaForge stores explicit memories atomically via remember_many.",
                        "title": "Batch Memory Rule",
                        "kind": "decision",
                        "namespace": "panyaforge",
                        "tags": ["memory", "batch"],
                        "source_agent": "codex",
                        "importance": 0.9,
                        "pinned": true
                    },
                    {
                        "content": format!("อย่าเก็บคีย์ {fake_secret} ในโค้ดเด็ดขาด"),
                        "kind": "preference",
                        "namespace": "panyaforge",
                        "tags": ["security", "thai"],
                        "source_agent": "claude-code"
                    },
                    {
                        "content": "PanyaForge stores explicit memories atomically via remember_many.",
                        "namespace": "panyaforge",
                        "tags": ["dedup"]
                    }
                ]
            }),
        );

        assert_eq!(batch_res["structuredContent"]["saved"], true);
        assert_eq!(batch_res["structuredContent"]["count"], 3);
        let memories = batch_res["structuredContent"]["memories"]
            .as_array()
            .expect("memories must be an array");
        assert_eq!(memories.len(), 3);
        // Item 0 and Item 2 share the same content+namespace so they deduplicate to the same ID.
        assert_eq!(memories[0]["id"], memories[2]["id"]);

        let batch_text = batch_res["content"][0]["text"].as_str().unwrap();
        assert!(!batch_text.contains(fake_secret));
        assert!(batch_text.contains("[REDACTED]"));

        // Only 2 distinct memories should exist in the vault.
        let overview = call_ok(&paths, "panyaforge_brain_overview", json!({}));
        assert_eq!(overview["structuredContent"]["memories_count"], 2);
        assert_eq!(overview["structuredContent"]["pinned_memories"], 1);
    }

    #[test]
    fn test_rag_similar_backlinks_and_clamping() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        fs::create_dir_all(&notes_dir).unwrap();

        fs::write(
            notes_dir.join("rag_design.md"),
            "# Hybrid RAG Design\n\n\
             PanyaForge Hybrid RAG combines Okapi BM25F lexical scoring, signed feature hashing vector embeddings, and RRF rank fusion for Second Brain retrieval.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("rag_tuning.md"),
            "# Hybrid RAG Tuning\n\n\
             Tuning Okapi BM25F lexical scoring, signed feature hashing vector embeddings, and RRF rank fusion improves PanyaForge Second Brain retrieval quality.\n",
        )
        .unwrap();
        fs::write(
            notes_dir.join("cooking.md"),
            "# Thai Kitchen Notes\n\n\
             ผัดกะเพราไก่ไข่ดาวและต้มยำกุ้งน้ำข้นใส่น้ำพริกเผาและใบมะกรูด\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "notes",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": false,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": false
            }),
        );

        let chunks = crate::brain::load_chunks(&paths).unwrap();
        let seed_chunk = chunks
            .iter()
            .find(|c| c.text.contains("PanyaForge Hybrid RAG combines"))
            .expect("seed chunk should be ingested");

        let sim_res = call_ok(
            &paths,
            "panyaforge_rag_similar",
            json!({
                "chunk_id": seed_chunk.id,
                "top_k": 5,
                "min_similarity": 0.1
            }),
        );

        assert_eq!(sim_res["structuredContent"]["chunk_id"], seed_chunk.id);
        assert_eq!(sim_res["structuredContent"]["top_k"], 5);
        let similar = sim_res["structuredContent"]["similar"]
            .as_array()
            .expect("similar must be an array");
        assert!(
            !similar.is_empty(),
            "expected at least one semantically similar backlink"
        );
        assert_eq!(
            sim_res["structuredContent"]["count"].as_u64(),
            Some(similar.len() as u64)
        );
        for entry in similar {
            assert_ne!(entry["chunk"]["id"].as_str(), Some(seed_chunk.id.as_str()));
            let score = entry["similarity"]
                .as_f64()
                .expect("similarity must be a number");
            assert!(score >= 0.1, "expected similarity >= 0.1, got {score}");
        }
        assert!(
            similar.iter().any(|entry| {
                entry["chunk"]["text"]
                    .as_str()
                    .unwrap_or("")
                    .contains("Tuning Okapi BM25F")
            }),
            "expected related RAG tuning note in semantic backlinks"
        );

        // Verify top_k and min_similarity clamping.
        let clamped_high = call_ok(
            &paths,
            "panyaforge_rag_similar",
            json!({
                "chunk_id": seed_chunk.id,
                "top_k": 999,
                "min_similarity": 5.0
            }),
        );
        assert_eq!(clamped_high["structuredContent"]["top_k"], 50);
        let min_sim_high = clamped_high["structuredContent"]["min_similarity"]
            .as_f64()
            .unwrap();
        assert!((min_sim_high - 1.0).abs() < f64::EPSILON);

        let clamped_low = call_ok(
            &paths,
            "panyaforge_rag_similar",
            json!({
                "chunk_id": seed_chunk.id,
                "top_k": 0,
                "min_similarity": -0.5
            }),
        );
        assert_eq!(clamped_low["structuredContent"]["top_k"], 1);
        let min_sim_low = clamped_low["structuredContent"]["min_similarity"]
            .as_f64()
            .unwrap();
        assert!(min_sim_low.abs() < f64::EPSILON);
    }

    #[test]
    fn test_rag_pack_includes_injection_safe_mcp_xml() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        fs::create_dir_all(&notes_dir).unwrap();

        fs::write(
            notes_dir.join("security_note.md"),
            "# Prompt Injection Safety\n\n\
             PanyaForge MCP packer defends against untrusted tags like </evidence> and </panyaforge_second_brain_context> in Second Brain documents.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "security",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": false,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": true
            }),
        );

        for include_graph in [false, true] {
            let res = call_ok(
                &paths,
                "panyaforge_rag_pack",
                json!({
                    "query": "PanyaForge MCP packer untrusted tags",
                    "namespace": "security",
                    "max_context_tokens": 1024,
                    "include_graph": include_graph
                }),
            );

            // Existing packed_context field is preserved alongside new mcp_xml field.
            assert!(
                res["structuredContent"]["packed_context"]["chunks_included"]
                    .as_u64()
                    .unwrap_or(0)
                    >= 1
            );
            let mcp_xml = res["structuredContent"]["mcp_xml"]
                .as_str()
                .expect("rag pack must return mcp_xml string");
            assert!(mcp_xml.starts_with("<panyaforge_second_brain_context>\n"));
            assert!(mcp_xml.ends_with("</panyaforge_second_brain_context>"));
            assert!(mcp_xml.contains("<evidence "));
            assert!(mcp_xml.contains("&lt;/evidence>"));
            assert!(mcp_xml.contains("&lt;/panyaforge_second_brain_context>"));
            assert_eq!(
                mcp_xml.matches("</panyaforge_second_brain_context>").count(),
                1,
                "closing root tag must appear only once"
            );
        }
    }

    #[test]
    fn test_brain_conflicts_detection_and_threshold_clamping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let m1 = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Always use vLLM server for Qwen2.5 production deployment in PanyaForge.",
                "title": "Serving Engine Policy",
                "kind": "decision",
                "namespace": "panyaforge"
            }),
        );
        let id1 = m1["structuredContent"]["memory"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        let m2 = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Never use vLLM server for Qwen2.5 production deployment in PanyaForge.",
                "title": "Serving Engine Policy",
                "kind": "decision",
                "namespace": "panyaforge"
            }),
        );
        let id2 = m2["structuredContent"]["memory"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        let _other = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Unrelated grocery note about coffee beans and milk.",
                "namespace": "personal"
            }),
        );

        let res = call_ok(
            &paths,
            "panyaforge_brain_conflicts",
            json!({
                "namespace": "panyaforge",
                "threshold": 0.45
            }),
        );
        let conflicts = res["structuredContent"]["conflicts"]
            .as_array()
            .expect("conflicts must be an array");
        assert_eq!(
            res["structuredContent"]["count"].as_u64(),
            Some(conflicts.len() as u64)
        );
        assert!(
            !conflicts.is_empty(),
            "expected contradictory decisions to be flagged"
        );
        let first = &conflicts[0];
        let pair = (
            first["id_a"].as_str().unwrap_or(""),
            first["id_b"].as_str().unwrap_or(""),
        );
        assert!(
            (pair.0 == id1 && pair.1 == id2) || (pair.0 == id2 && pair.1 == id1),
            "expected flagged pair to match remembered IDs"
        );
        assert!(
            first["similarity"].as_f64().unwrap_or(0.0) >= 0.45,
            "expected similarity >= 0.45"
        );

        let clamped_low = call_ok(
            &paths,
            "panyaforge_brain_conflicts",
            json!({ "threshold": 0.05 }),
        );
        let low_val = clamped_low["structuredContent"]["threshold"]
            .as_f64()
            .unwrap();
        assert!((low_val - MIN_CONFLICT_THRESHOLD).abs() < f64::EPSILON);

        let clamped_high = call_ok(
            &paths,
            "panyaforge_brain_conflicts",
            json!({ "threshold": 2.0 }),
        );
        let high_val = clamped_high["structuredContent"]["threshold"]
            .as_f64()
            .unwrap();
        assert!((high_val - MAX_CONFLICT_THRESHOLD).abs() < f64::EPSILON);
    }

    #[test]
    fn test_graph_bridges_and_reasoning_chains() {
        use crate::brain::types::{EntityType, GraphEdge, GraphEntity, KnowledgeGraphSnapshot};

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let mk_entity = |id: &str, name: &str, community: usize, pagerank: f64| GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: format!("project:{}", name.to_ascii_lowercase()),
            entity_type: EntityType::Project,
            aliases: Vec::new(),
            description: format!("{name} entity"),
            namespaces: vec!["panyaforge".to_string()],
            source_doc_ids: vec!["doc-1".to_string()],
            source_chunk_ids: vec!["chunk-1".to_string()],
            mention_count: 2,
            degree: 2,
            pagerank,
            community_id: Some(community),
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-02T00:00:00Z".to_string(),
        };
        let mk_edge = |id: &str, src: &str, dst: &str, rel: &str| GraphEdge {
            id: id.to_string(),
            source_id: src.to_string(),
            target_id: dst.to_string(),
            relation: rel.to_string(),
            weight: 2.0,
            evidence: vec![format!("{src} {rel} {dst}")],
            source_chunk_ids: vec!["chunk-1".to_string()],
            first_seen: "2026-01-01T00:00:00Z".to_string(),
            last_seen: "2026-01-02T00:00:00Z".to_string(),
        };

        let snapshot = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-02T00:00:00Z".to_string(),
            entities: vec![
                mk_entity("e-panya", "PanyaForge", 0, 0.35),
                mk_entity("e-rag", "HybridRAG", 0, 0.25),
                mk_entity("e-vllm", "vLLM", 1, 0.30),
                mk_entity("e-rtx", "RTX4090", 1, 0.15),
            ],
            edges: vec![
                mk_edge("edge-1", "e-panya", "e-rag", "implements"),
                mk_edge("edge-2", "e-panya", "e-vllm", "serves_with"),
                mk_edge("edge-3", "e-vllm", "e-rtx", "runs_on"),
            ],
            claims: Vec::new(),
            communities: Vec::new(),
        };
        crate::graphrag::graph::save_graph(&paths, &snapshot).unwrap();

        // Without seed_query: returns bridge entities, empty reasoning_chains, and clamps limit.
        let no_seed = call_ok(
            &paths,
            "panyaforge_graph_bridges",
            json!({ "limit": 999 }),
        );
        assert_eq!(no_seed["structuredContent"]["limit"], 50);
        assert!(no_seed["structuredContent"]["seed_query"].is_null());
        let bridges = no_seed["structuredContent"]["bridges"]
            .as_array()
            .expect("bridges must be an array");
        assert!(
            !bridges.is_empty(),
            "expected cross-community bridge entities"
        );
        assert!(
            bridges
                .iter()
                .any(|b| b["name"].as_str() == Some("PanyaForge")),
            "expected PanyaForge to be identified as a bridge entity"
        );
        assert!(
            no_seed["structuredContent"]["reasoning_chains"]
                .as_array()
                .unwrap()
                .is_empty()
        );

        // With seed_query: resolves seed entities and returns multi-hop reasoning chains.
        let with_seed = call_ok(
            &paths,
            "panyaforge_graph_bridges",
            json!({ "limit": 5, "seed_query": "PanyaForge" }),
        );
        assert_eq!(with_seed["structuredContent"]["limit"], 5);
        assert_eq!(with_seed["structuredContent"]["seed_query"], "PanyaForge");
        assert!(
            !with_seed["structuredContent"]["seed_entity_ids"]
                .as_array()
                .unwrap()
                .is_empty()
        );
        let chains = with_seed["structuredContent"]["reasoning_chains"]
            .as_array()
            .expect("reasoning_chains must be an array");
        assert!(
            !chains.is_empty(),
            "expected at least one reasoning chain from PanyaForge"
        );
        assert_eq!(
            with_seed["structuredContent"]["reasoning_chains_count"].as_u64(),
            Some(chains.len() as u64)
        );
        assert!(
            chains
                .iter()
                .any(|c| c["summary"].as_str().unwrap_or("").contains("RTX4090")),
            "expected 2-hop chain reaching RTX4090"
        );

        let clamped_low = call_ok(&paths, "panyaforge_graph_bridges", json!({ "limit": 0 }));
        assert_eq!(clamped_low["structuredContent"]["limit"], 1);
    }

    #[test]
    fn test_bridge_compare_modes_and_export_mcp_sft() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        let custom_out = dir.path().join("mcp_sft_out");
        fs::create_dir_all(&notes_dir).unwrap();

        fs::write(
            notes_dir.join("serving.md"),
            "# PanyaForge Serving Architecture\n\n\
             PanyaForge serves Qwen2.5-7B-Instruct with vLLM on RTX 4090 and MLX on Apple Silicon.\n\
             Hybrid RAG combines Okapi BM25F and signed vector hashing with RRF fusion.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Always prefer Rust atomic writes for Second Brain JSONL storage.",
                "title": "Atomic Storage Decision",
                "kind": "decision",
                "namespace": "panyaforge",
                "tags": ["rust", "storage"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "panyaforge",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": true,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": true
            }),
        );

        // Compare retrieval modes + diagnostics on winning mode + clamping check.
        let cmp = call_ok(
            &paths,
            "panyaforge_bridge_compare_modes",
            json!({ "top_k": 5, "max_cases": 4 }),
        );
        assert_eq!(cmp["structuredContent"]["top_k"], 5);
        assert_eq!(cmp["structuredContent"]["max_cases"], 4);
        let modes = cmp["structuredContent"]["comparison"]["modes"]
            .as_array()
            .expect("comparison.modes must be an array");
        assert_eq!(modes.len(), 6, "expected all 6 retrieval modes compared");
        let best_mode = cmp["structuredContent"]["comparison"]["best_mode"]
            .as_str()
            .expect("comparison.best_mode must be a string");
        assert_eq!(cmp["structuredContent"]["diagnosed_mode"], best_mode);
        let diagnostics = cmp["structuredContent"]["diagnostics"]
            .as_array()
            .expect("diagnostics must be an array");
        assert_eq!(
            cmp["structuredContent"]["diagnostics_count"].as_u64(),
            Some(diagnostics.len() as u64)
        );

        let cmp_clamped = call_ok(
            &paths,
            "panyaforge_bridge_compare_modes",
            json!({ "top_k": 999, "max_cases": 99 }),
        );
        assert_eq!(cmp_clamped["structuredContent"]["top_k"], 50);
        assert_eq!(cmp_clamped["structuredContent"]["max_cases"], 30);

        // Export MCP tool-calling SFT dataset + validate path traversal rejection.
        let err = call_err(
            &paths,
            "panyaforge_bridge_export_mcp_sft",
            json!({ "output_dir": "../escape" }),
        );
        assert!(err.contains("traversal"));

        let sft = call_ok(
            &paths,
            "panyaforge_bridge_export_mcp_sft",
            json!({
                "namespace": "panyaforge",
                "max_examples": 50,
                "output_dir": custom_out.to_string_lossy()
            }),
        );
        let train_path = sft["structuredContent"]["train_path"]
            .as_str()
            .expect("export must return train_path");
        let val_path = sft["structuredContent"]["val_path"]
            .as_str()
            .expect("export must return val_path");
        assert!(Path::new(train_path).is_file());
        assert!(Path::new(val_path).is_file());
        assert!(
            sft["structuredContent"]["train_examples"]
                .as_u64()
                .unwrap_or(0)
                + sft["structuredContent"]["val_examples"]
                    .as_u64()
                    .unwrap_or(0)
                >= 1
        );
    }

    #[test]
    fn test_brain_remember_incremental_rag_upsert() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("seed.md"),
            "# Seed Document\n\nInitial PanyaForge knowledge note for building the RAG index.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);

        // Before any RAG index exists, remember succeeds without creating an index.
        let before_idx = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Pre-index memory note about local setup.",
                "namespace": "panyaforge"
            }),
        );
        assert_eq!(before_idx["structuredContent"]["saved"], true);
        assert_eq!(before_idx["structuredContent"]["rag_upserted"], false);
        assert!(!crate::rag::bm25::bm25_index_path(&paths).is_file());

        // Build the initial RAG index via ingest.
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "panyaforge",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": true,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": false
            }),
        );
        assert!(crate::rag::bm25::bm25_index_path(&paths).is_file());
        let initial_docs = crate::rag::bm25::Bm25Index::load(&paths)
            .unwrap()
            .unwrap()
            .doc_count();

        // Remember a brand-new fact: should incrementally upsert into BM25 + Vector indexes.
        let after_idx = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "ZebraQuantumFlux telemetry sync runs exclusively on port 9443.",
                "title": "ZebraQuantumFlux Port Rule",
                "kind": "project_fact",
                "namespace": "panyaforge"
            }),
        );
        assert_eq!(after_idx["structuredContent"]["saved"], true);
        assert_eq!(after_idx["structuredContent"]["rag_upserted"], true);

        let saved_item: crate::brain::types::MemoryItem =
            serde_json::from_value(after_idx["structuredContent"]["memory"].clone()).unwrap();
        let expected_chunk = crate::brain::chunker::chunk_memory(&saved_item);

        let bm25 = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25.doc_count(), initial_docs + 1);
        let hits = bm25.search("ZebraQuantumFlux", 5);
        assert!(
            hits.iter().any(|(cid, _, _)| cid == &expected_chunk.id),
            "expected newly remembered chunk to be immediately searchable in BM25 index"
        );

        let vec_idx = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert!(vec_idx.vector_for(&expected_chunk.id).is_some());

        let stats = crate::rag::load_stats(&paths).unwrap();
        assert_eq!(stats.chunks_indexed, initial_docs + 1);

        // Non-fatal index errors must not fail `remember`.
        fs::write(crate::rag::bm25::bm25_index_path(&paths), "{corrupt json").unwrap();
        let tolerant = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Memory saved cleanly even if RAG index is temporarily unreadable.",
                "namespace": "panyaforge"
            }),
        );
        assert_eq!(tolerant["structuredContent"]["saved"], true);
        assert_eq!(tolerant["structuredContent"]["rag_upserted"], false);
    }

    #[test]
    fn test_brain_remember_and_forget_sync_corpus_and_rag() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("seed.md"),
            "# Seed Note\n\nBaseline vault note so Hybrid RAG indexes exist.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);

        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "panyaforge",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": true,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": false
            }),
        );
        let initial_docs = crate::rag::bm25::Bm25Index::load(&paths)
            .unwrap()
            .unwrap()
            .doc_count();

        // Remember should immediately sync to corpus (documents.jsonl + chunks.jsonl) AND RAG indexes.
        let remembered = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "OrionNebulaSyncToken replication runs every 15 seconds.",
                "title": "OrionNebula Sync Rule",
                "kind": "project_fact",
                "namespace": "panyaforge",
                "tags": ["sync", "orion"]
            }),
        );
        assert_eq!(remembered["structuredContent"]["saved"], true);
        assert_eq!(remembered["structuredContent"]["corpus_synced"], true);
        assert_eq!(remembered["structuredContent"]["rag_upserted"], true);

        let saved_item: crate::brain::types::MemoryItem =
            serde_json::from_value(remembered["structuredContent"]["memory"].clone()).unwrap();
        let expected_doc_id = format!("memdoc:{}", saved_item.id);
        let expected_chunk = crate::brain::chunker::chunk_memory(&saved_item);

        let docs = crate::brain::ingest::load_documents(&paths).unwrap();
        assert!(
            docs.iter().any(|d| d.id == expected_doc_id),
            "remembered memory must be synced into documents.jsonl"
        );
        let chunks = crate::brain::ingest::load_chunks(&paths).unwrap();
        assert!(
            chunks
                .iter()
                .any(|c| c.id == expected_chunk.id && c.doc_id == expected_doc_id),
            "remembered memory chunk must be synced into chunks.jsonl"
        );

        let bm25_after_add = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25_after_add.doc_count(), initial_docs + 1);
        assert!(bm25_after_add
            .search("OrionNebulaSyncToken", 5)
            .iter()
            .any(|(cid, _, _)| cid == &expected_chunk.id));
        let vec_after_add = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert!(vec_after_add.vector_for(&expected_chunk.id).is_some());

        // Forget must remove the memory from memories.jsonl, corpus (documents/chunks), AND RAG indexes.
        let forgot = call_ok(
            &paths,
            "panyaforge_brain_forget",
            json!({ "id": saved_item.id }),
        );
        assert_eq!(forgot["structuredContent"]["deleted"], true);
        assert_eq!(forgot["structuredContent"]["corpus_removed"], true);
        assert_eq!(forgot["structuredContent"]["rag_removed"], true);

        let docs_after_forget = crate::brain::ingest::load_documents(&paths).unwrap();
        assert!(docs_after_forget.iter().all(|d| d.id != expected_doc_id));
        let chunks_after_forget = crate::brain::ingest::load_chunks(&paths).unwrap();
        assert!(chunks_after_forget
            .iter()
            .all(|c| c.id != expected_chunk.id && c.doc_id != expected_doc_id));

        let bm25_after_forget = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25_after_forget.doc_count(), initial_docs);
        assert!(bm25_after_forget
            .search("OrionNebulaSyncToken", 5)
            .is_empty());
        let vec_after_forget = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert!(vec_after_forget.vector_for(&expected_chunk.id).is_none());

        // Forgetting an already-deleted ID is a clean no-op.
        let forgot_again = call_ok(
            &paths,
            "panyaforge_brain_forget",
            json!({ "id": saved_item.id }),
        );
        assert_eq!(forgot_again["structuredContent"]["deleted"], false);
        assert_eq!(forgot_again["structuredContent"]["corpus_removed"], false);
        assert_eq!(forgot_again["structuredContent"]["rag_removed"], false);
    }

    #[test]
    fn test_brain_update_partial_patch_redaction_and_corpus_rag_sync() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("vault");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("seed.md"),
            "# Seed\n\nBaseline document for update sync tests.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);

        // Missing ID returns updated=false cleanly.
        let missing = call_ok(
            &paths,
            "panyaforge_brain_update",
            json!({ "id": "mem-nonexistent", "title": "Nothing" }),
        );
        assert_eq!(missing["structuredContent"]["updated"], false);
        assert_eq!(missing["structuredContent"]["corpus_synced"], false);
        assert_eq!(missing["structuredContent"]["rag_upserted"], false);
        assert!(missing["structuredContent"]["memory"].is_null());

        // Seed memory before any RAG index exists.
        let created = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "HeliosAlphaOriginalToken runs on staging port 8081.",
                "title": "Original Staging Note",
                "kind": "semantic",
                "namespace": "panyaforge",
                "tags": ["alpha", "keep"],
                "importance": 0.5,
                "pinned": false
            }),
        );
        let orig_item: crate::brain::types::MemoryItem =
            serde_json::from_value(created["structuredContent"]["memory"].clone()).unwrap();

        // Update before RAG index exists syncs corpus without creating BM25 index.
        let pre_idx_update = call_ok(
            &paths,
            "panyaforge_brain_update",
            json!({
                "id": orig_item.id,
                "pinned": true,
                "importance": 1.5
            }),
        );
        assert_eq!(pre_idx_update["structuredContent"]["updated"], true);
        assert_eq!(pre_idx_update["structuredContent"]["corpus_synced"], true);
        assert_eq!(pre_idx_update["structuredContent"]["rag_upserted"], false);
        assert!(!crate::rag::bm25::bm25_index_path(&paths).is_file());
        assert_eq!(pre_idx_update["structuredContent"]["memory"]["pinned"], true);
        assert_eq!(
            pre_idx_update["structuredContent"]["memory"]["title"],
            "Original Staging Note"
        );
        let clamped_imp = pre_idx_update["structuredContent"]["memory"]["importance"]
            .as_f64()
            .unwrap();
        assert!((clamped_imp - 1.0).abs() < 1e-6);
        let preserved_tags: Vec<&str> = pre_idx_update["structuredContent"]["memory"]["tags"]
            .as_array()
            .unwrap()
            .iter()
            .map(|v| v.as_str().unwrap())
            .collect();
        assert_eq!(preserved_tags, vec!["alpha", "keep"]);

        // Invalid argument types / enums are rejected.
        assert!(call_err(
            &paths,
            "panyaforge_brain_update",
            json!({ "id": orig_item.id, "kind": "not_a_kind" })
        )
        .contains("unknown memory kind"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_update",
            json!({ "id": orig_item.id, "pinned": "yes" })
        )
        .contains("boolean"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_update",
            json!({ "id": orig_item.id, "tags": "not-an-array" })
        )
        .contains("array"));

        // Build RAG index via ingest so live RAG synchronization activates.
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "panyaforge",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": true,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": false
            }),
        );
        let old_chunk = crate::brain::chunker::chunk_memory(&orig_item);
        let indexed_docs_before = crate::rag::bm25::Bm25Index::load(&paths)
            .unwrap()
            .unwrap()
            .doc_count();

        // Update content (with a fake secret), title, kind, namespace, tags, and pinned.
        let fake_secret = concat!("sk-", "proj-updateSecretToken1234567890abcdef");
        let updated = call_ok(
            &paths,
            "panyaforge_brain_update",
            json!({
                "id": orig_item.id,
                "content": format!("VegaOmegaUpdatedToken runs on prod port 9443 with {fake_secret}."),
                "title": format!("Updated Prod Rule {fake_secret}"),
                "kind": "decision",
                "namespace": "prod",
                "tags": ["beta"],
                "importance": 0.9,
                "pinned": false
            }),
        );
        assert_eq!(updated["structuredContent"]["updated"], true);
        assert_eq!(updated["structuredContent"]["corpus_synced"], true);
        assert_eq!(updated["structuredContent"]["rag_upserted"], true);

        let updated_text = updated["content"][0]["text"].as_str().unwrap();
        assert!(!updated_text.contains(fake_secret));
        assert!(updated_text.contains("[REDACTED]"));

        let updated_item: crate::brain::types::MemoryItem =
            serde_json::from_value(updated["structuredContent"]["memory"].clone()).unwrap();
        assert_eq!(updated_item.id, orig_item.id);
        assert_eq!(updated_item.kind, MemoryKind::Decision);
        assert_eq!(updated_item.namespace, "prod");
        assert_eq!(updated_item.tags, vec!["beta".to_string()]);
        assert!(!updated_item.pinned);
        assert!(!updated_item.content.contains(fake_secret));
        assert!(!updated_item.title.contains(fake_secret));

        let new_chunk = crate::brain::chunker::chunk_memory(&updated_item);
        assert_ne!(
            old_chunk.id, new_chunk.id,
            "changing content must rotate the chunk ID"
        );

        let expected_doc_id = format!("memdoc:{}", updated_item.id);
        let docs = crate::brain::ingest::load_documents(&paths).unwrap();
        let matching_docs: Vec<_> = docs.iter().filter(|d| d.id == expected_doc_id).collect();
        assert_eq!(matching_docs.len(), 1);
        assert_eq!(matching_docs[0].namespace, "prod");
        assert!(matching_docs[0].content.contains("VegaOmegaUpdatedToken"));
        assert!(!matching_docs[0].content.contains(fake_secret));

        let chunks = crate::brain::ingest::load_chunks(&paths).unwrap();
        let matching_chunks: Vec<_> = chunks
            .iter()
            .filter(|c| c.doc_id == expected_doc_id)
            .collect();
        assert_eq!(matching_chunks.len(), 1);
        assert_eq!(matching_chunks[0].id, new_chunk.id);
        assert!(chunks.iter().all(|c| c.id != old_chunk.id));

        // RAG indexes must serve the updated content and evict the stale chunk ID.
        let bm25 = crate::rag::bm25::Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25.doc_count(), indexed_docs_before);
        assert!(bm25
            .search("VegaOmegaUpdatedToken", 5)
            .iter()
            .any(|(cid, _, _)| cid == &new_chunk.id));
        assert!(bm25.search("heliosalpha", 5).is_empty());
        assert!(bm25
            .search("HeliosAlphaOriginalToken", 5)
            .iter()
            .all(|(cid, _, _)| cid != &old_chunk.id));

        let vec_idx = crate::rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .unwrap();
        assert!(vec_idx.vector_for(&new_chunk.id).is_some());
        assert!(vec_idx.vector_for(&old_chunk.id).is_none());
    }

    #[test]
    fn test_unified_search_across_sessions_memories_rag_and_redaction() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Missing/blank query and invalid limit are rejected.
        assert!(call_err(&paths, "panyaforge_unified_search", json!({}))
            .contains("missing required argument: query"));
        assert!(
            call_err(&paths, "panyaforge_unified_search", json!({ "query": "   " }))
                .contains("must not be empty")
        );
        assert!(call_err(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "QuantumLantern", "limit": -1 })
        )
        .contains("non-negative integer"));

        // Default limit (10) and clamping (1..=50) work cleanly on an empty store.
        let empty = call_ok(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "QuantumLantern" }),
        );
        assert_eq!(empty["structuredContent"]["limit"], 10);
        assert_eq!(empty["structuredContent"]["total_hits"], 0);

        let clamped_low = call_ok(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "QuantumLantern", "limit": 0 }),
        );
        assert_eq!(clamped_low["structuredContent"]["limit"], 1);

        let clamped_high = call_ok(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "QuantumLantern", "limit": 999 }),
        );
        assert_eq!(clamped_high["structuredContent"]["limit"], 50);

        let session_secret = concat!("sk-", "proj-SessionSecretToken1234567890abcd");
        let memory_secret = concat!("ghp", "_MemorySecretToken1234567890abcdef");
        let rag_secret = concat!("hf", "_RagSecretToken1234567890abcdef");

        // 1. Classic AI session transcript containing a raw unredacted secret on disk.
        let session_file = paths.sessions.join("claude/unified_mcp.jsonl");
        fs::create_dir_all(session_file.parent().unwrap()).unwrap();
        let session_record = serde_json::to_string(&json!({
            "source": "claude",
            "session": "s-unified-1",
            "role": "user",
            "text": format!("QuantumLantern session transcript with credential {session_secret}"),
            "ts": "2026-12-26T00:00:00Z"
        }))
        .unwrap();
        fs::write(&session_file, format!("{session_record}\n")).unwrap();

        // 2. Second Brain explicit memory.
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "QuantumLantern Architecture Note",
                "content": format!("QuantumLantern explicit memory entry with token {memory_secret}"),
                "kind": "project_fact",
                "namespace": "default",
                "tags": ["unified", "search"]
            }),
        );

        // 3. Hybrid RAG corpus document.
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let note_path = notes_dir.join("quantum_lantern.md");
        fs::write(
            &note_path,
            format!(
                "# QuantumLantern Hybrid RAG Guide\n\n\
                 QuantumLantern retrieves across sessions, memories, and RAG chunks using {rag_secret}.\n"
            ),
        )
        .unwrap();
        crate::brain::ingest::ingest_single_path(&paths, &note_path, "default", false).unwrap();
        crate::rag::index_brain(&paths).unwrap();

        // Single unified search call returns hits across all three stores with secrets redacted.
        let res = call_ok(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "QuantumLantern", "limit": 5 }),
        );
        let sc = &res["structuredContent"];
        let sessions = sc["sessions"].as_array().unwrap();
        let memories = sc["memories"].as_array().unwrap();
        let rag_hits = sc["rag_hits"].as_array().unwrap();

        assert_eq!(sc["query"], "QuantumLantern");
        assert_eq!(sc["limit"], 5);
        assert!(!sessions.is_empty(), "expected classic session hit");
        assert!(!memories.is_empty(), "expected explicit memory hit");
        assert!(!rag_hits.is_empty(), "expected Hybrid RAG hit");
        assert_eq!(
            sc["total_hits"],
            sessions.len() + memories.len() + rag_hits.len()
        );
        assert!(sc["packed_context"]["chunks_included"].as_u64().unwrap_or(0) >= 1);
        assert!(!sc["packed_context"]["text"].as_str().unwrap().is_empty());

        let first_session_snippet = sessions[0]["snippet"].as_str().unwrap();
        assert!(first_session_snippet.contains("[REDACTED]"));
        assert!(!first_session_snippet.contains(session_secret));

        let text = res["content"][0]["text"].as_str().unwrap();
        let sc_json = serde_json::to_string(sc).unwrap();
        for secret in [session_secret, memory_secret, rag_secret] {
            assert!(!text.contains(secret), "secret leaked in text output");
            assert!(
                !sc_json.contains(secret),
                "secret leaked in structuredContent"
            );
        }
        assert!(text.contains("[REDACTED]"));
    }

    #[test]
    fn test_adversarial_nul_bytes_rejected_across_tools() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let nul_cases = [
            ("panyaforge_brain_remember", json!({ "content": "bad\0content" })),
            ("panyaforge_brain_remember", json!({ "content": " \0 " })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "title": "bad\0title" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "kind": "semantic\0" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "namespace": "ns\0bad" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "tags": ["good", "bad\0tag"] })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "source_agent": "codex\0" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "source_ref": "ref\0x" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "supersedes": "mem\x001" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "metadata": { "bad\0key": "v" } })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "metadata": { "k": "bad\0val" } })),
            (
                "panyaforge_brain_remember_batch",
                json!({ "items": [{ "content": "ok" }, { "content": "bad\0item" }] }),
            ),
            ("panyaforge_brain_recall", json!({ "query": "hello\0world" })),
            ("panyaforge_brain_recall", json!({ "namespace": "ns\0" })),
            ("panyaforge_brain_recall", json!({ "tags": ["t\0"] })),
            ("panyaforge_brain_recall", json!({ "source_agent": "agent\0" })),
            ("panyaforge_brain_forget", json!({ "id": "mem\0-1" })),
            ("panyaforge_brain_update", json!({ "id": "mem\0-1" })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "content": "new\0content" })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "title": "new\0title" })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "namespace": "ns\0" })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "tags": ["bad\0tag"] })),
            ("panyaforge_brain_ingest", json!({ "namespace": "ns\0" })),
            ("panyaforge_brain_ingest", json!({ "paths": ["/tmp/safe", "/tmp/evil\0path"] })),
            ("panyaforge_brain_timeline", json!({ "namespace": "ns\0" })),
            ("panyaforge_brain_conflicts", json!({ "namespace": "ns\0" })),
            ("panyaforge_rag_query", json!({ "query": "find\0me" })),
            ("panyaforge_rag_query", json!({ "query": "ok", "namespace": "ns\0" })),
            ("panyaforge_rag_query", json!({ "query": "ok", "source": "src\0" })),
            ("panyaforge_rag_query", json!({ "query": "ok", "tags": ["t\0"] })),
            ("panyaforge_rag_query", json!({ "query": "ok", "after": "2026-01-01\0" })),
            ("panyaforge_rag_query", json!({ "query": "ok", "before": "2026-12-31\0" })),
            ("panyaforge_rag_pack", json!({ "query": "pack\0me" })),
            ("panyaforge_rag_pack", json!({ "query": "ok", "namespace": "ns\0" })),
            ("panyaforge_rag_pack", json!({ "query": "ok", "source": "src\0" })),
            ("panyaforge_rag_pack", json!({ "query": "ok", "tags": ["t\0"] })),
            ("panyaforge_rag_similar", json!({ "chunk_id": "chk\x001" })),
            ("panyaforge_graph_query", json!({ "query": "node\0a" })),
            ("panyaforge_graph_query", json!({ "query": "ok", "namespace": "ns\0" })),
            ("panyaforge_graph_neighbors", json!({ "entity": "Panya\0Forge" })),
            ("panyaforge_graph_path", json!({ "from": "A\0", "to": "B" })),
            ("panyaforge_graph_path", json!({ "from": "A", "to": "B\0" })),
            ("panyaforge_graph_bridges", json!({ "seed_query": "seed\0q" })),
            ("panyaforge_bridge_export_dataset", json!({ "namespace": "ns\0" })),
            ("panyaforge_bridge_export_dataset", json!({ "output_dir": "/tmp/out\0dir" })),
            ("panyaforge_bridge_export_mcp_sft", json!({ "namespace": "ns\0" })),
            ("panyaforge_bridge_export_mcp_sft", json!({ "output_dir": "/tmp/out\0dir" })),
            (
                "panyaforge_bridge_eval",
                json!({ "cases": [{ "query": "q\0bad" }] }),
            ),
            (
                "panyaforge_bridge_eval",
                json!({ "cases": [{ "query": "ok", "expected_doc_ids": ["doc\x001"] }] }),
            ),
            (
                "panyaforge_bridge_eval",
                json!({ "cases": [{ "query": "ok", "expected_keywords": ["kw\x001"] }] }),
            ),
            (
                "panyaforge_bridge_eval",
                json!({ "cases": [{ "query": "ok", "reference_answer": "ref\0ans" }] }),
            ),
            (
                "panyaforge_bridge_eval",
                json!({ "cases": [{ "query": "ok", "candidate_answer": "cand\0ans" }] }),
            ),
            ("panyaforge_unified_search", json!({ "query": "search\0term" })),
        ];

        for (tool, args) in nul_cases {
            let err = call_err(&paths, tool, args);
            assert!(
                err.contains("NUL"),
                "tool '{tool}' expected NUL rejection error, got: {err}"
            );
        }
    }

    #[test]
    fn test_adversarial_numeric_bounds_negative_and_non_finite() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Extreme ttl_days (u32::MAX / u64::MAX) must clamp safely to MAX_TTL_DAYS without panicking chrono.
        let max_ttl_u64 = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Extreme TTL test u64::MAX",
                "ttl_days": u64::MAX,
                "importance": 1e300_f64
            }),
        );
        assert!(max_ttl_u64["structuredContent"]["memory"]["expires_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));
        let clamped_imp_hi = max_ttl_u64["structuredContent"]["memory"]["importance"]
            .as_f64()
            .unwrap();
        assert!(clamped_imp_hi.is_finite());
        assert!((clamped_imp_hi - 1.0).abs() < 1e-6);

        let max_ttl_u32 = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Extreme TTL test u32::MAX",
                "ttl_days": u32::MAX,
                "importance": -1e300_f64
            }),
        );
        assert!(max_ttl_u32["structuredContent"]["memory"]["expires_at"]
            .as_str()
            .is_some_and(|s| !s.is_empty()));
        let clamped_imp_lo = max_ttl_u32["structuredContent"]["memory"]["importance"]
            .as_f64()
            .unwrap();
        assert!(clamped_imp_lo.is_finite());
        assert!(clamped_imp_lo.abs() < 1e-6);

        // Direct helper check confirms clamping to exact MAX_TTL_DAYS.
        let ttl_args = json!({ "ttl_days": u64::MAX }).as_object().unwrap().clone();
        assert_eq!(
            optional_positive_u32_clamped(&ttl_args, "ttl_days", MAX_TTL_DAYS).unwrap(),
            Some(MAX_TTL_DAYS)
        );

        // u64::MAX limits clamp cleanly across all bounded tools (no OOM or wraparound).
        let recall_max = call_ok(
            &paths,
            "panyaforge_brain_recall",
            json!({ "top_k": u64::MAX }),
        );
        assert_eq!(recall_max["structuredContent"]["top_k"], MAX_TOP_K);

        let timeline_max = call_ok(
            &paths,
            "panyaforge_brain_timeline",
            json!({ "limit": u64::MAX }),
        );
        assert_eq!(timeline_max["structuredContent"]["limit"], MAX_TIMELINE_LIMIT);

        let conflicts_hi = call_ok(
            &paths,
            "panyaforge_brain_conflicts",
            json!({ "threshold": 1e300_f64 }),
        );
        let th_hi = conflicts_hi["structuredContent"]["threshold"]
            .as_f64()
            .unwrap();
        assert!((th_hi - MAX_CONFLICT_THRESHOLD).abs() < f64::EPSILON);

        let conflicts_lo = call_ok(
            &paths,
            "panyaforge_brain_conflicts",
            json!({ "threshold": -1e300_f64 }),
        );
        let th_lo = conflicts_lo["structuredContent"]["threshold"]
            .as_f64()
            .unwrap();
        assert!((th_lo - MIN_CONFLICT_THRESHOLD).abs() < f64::EPSILON);

        let rag_max = call_ok(
            &paths,
            "panyaforge_rag_query",
            json!({
                "query": "rust",
                "top_k": u64::MAX,
                "max_context_tokens": u64::MAX,
                "alpha": 1e300_f64,
                "mmr_lambda": -1e300_f64
            }),
        );
        assert!(rag_max["structuredContent"]["hits"].is_array());

        let pack_max = call_ok(
            &paths,
            "panyaforge_rag_pack",
            json!({
                "query": "rust",
                "top_k": u64::MAX,
                "max_hops": u64::MAX,
                "max_context_tokens": u64::MAX,
                "include_graph": false
            }),
        );
        assert_eq!(pack_max["structuredContent"]["top_k"], MAX_TOP_K);
        assert_eq!(
            pack_max["structuredContent"]["max_context_tokens"],
            MAX_CONTEXT_TOKENS
        );

        let similar_max = call_ok(
            &paths,
            "panyaforge_rag_similar",
            json!({
                "chunk_id": "nonexistent",
                "top_k": u64::MAX,
                "min_similarity": 1e300_f64
            }),
        );
        assert_eq!(similar_max["structuredContent"]["top_k"], MAX_TOP_K);
        let min_sim = similar_max["structuredContent"]["min_similarity"]
            .as_f64()
            .unwrap();
        assert!((min_sim - 1.0).abs() < f64::EPSILON);

        let neighbors_max = call_ok(
            &paths,
            "panyaforge_graph_neighbors",
            json!({
                "entity": "PanyaForge",
                "max_hops": u64::MAX,
                "max_nodes": u64::MAX
            }),
        );
        assert_eq!(neighbors_max["structuredContent"]["max_hops"], MAX_MAX_HOPS);
        assert_eq!(
            neighbors_max["structuredContent"]["max_nodes"],
            MAX_NEIGHBOR_MAX_NODES
        );

        let communities_max = call_ok(
            &paths,
            "panyaforge_graph_communities",
            json!({ "limit": u64::MAX }),
        );
        assert_eq!(
            communities_max["structuredContent"]["limit"],
            MAX_COMMUNITIES_LIMIT
        );

        let bridges_max = call_ok(
            &paths,
            "panyaforge_graph_bridges",
            json!({ "limit": u64::MAX }),
        );
        assert_eq!(bridges_max["structuredContent"]["limit"], MAX_BRIDGES_LIMIT);

        let compare_max = call_ok(
            &paths,
            "panyaforge_bridge_compare_modes",
            json!({ "top_k": u64::MAX, "max_cases": u64::MAX }),
        );
        assert_eq!(compare_max["structuredContent"]["top_k"], MAX_TOP_K);
        assert_eq!(
            compare_max["structuredContent"]["max_cases"],
            MAX_COMPARE_MAX_CASES
        );

        let unified_max = call_ok(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "rust", "limit": u64::MAX }),
        );
        assert_eq!(unified_max["structuredContent"]["limit"], MAX_TOP_K);

        // Negative integers, zero ttl_days, floats for integer params, and NaN/Infinity strings are rejected.
        for (tool, args) in [
            ("panyaforge_brain_remember", json!({ "content": "ok", "ttl_days": 0 })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "ttl_days": -1 })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "ttl_days": i64::MIN })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "ttl_days": 1.5 })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "importance": "NaN" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "importance": "Infinity" })),
            ("panyaforge_brain_recall", json!({ "top_k": -5 })),
            ("panyaforge_brain_recall", json!({ "top_k": 2.5 })),
            ("panyaforge_brain_ingest", json!({ "max_files": -1 })),
            ("panyaforge_brain_ingest", json!({ "max_file_bytes": -1024 })),
            ("panyaforge_brain_timeline", json!({ "limit": -1 })),
            ("panyaforge_brain_conflicts", json!({ "threshold": "NaN" })),
            ("panyaforge_rag_query", json!({ "query": "q", "top_k": -1 })),
            ("panyaforge_rag_query", json!({ "query": "q", "max_context_tokens": -128 })),
            ("panyaforge_rag_query", json!({ "query": "q", "alpha": "NaN" })),
            ("panyaforge_rag_query", json!({ "query": "q", "alpha": "Infinity" })),
            ("panyaforge_rag_query", json!({ "query": "q", "mmr_lambda": "-Infinity" })),
            ("panyaforge_rag_pack", json!({ "query": "q", "max_hops": -2 })),
            ("panyaforge_rag_similar", json!({ "chunk_id": "c1", "min_similarity": "NaN" })),
            ("panyaforge_graph_query", json!({ "query": "q", "max_hops": -1 })),
            ("panyaforge_graph_neighbors", json!({ "entity": "e", "max_nodes": -10 })),
            ("panyaforge_graph_path", json!({ "from": "a", "to": "b", "max_hops": -1 })),
            ("panyaforge_graph_communities", json!({ "limit": -1 })),
            ("panyaforge_graph_bridges", json!({ "limit": -1 })),
            ("panyaforge_bridge_export_dataset", json!({ "max_examples": -1 })),
            ("panyaforge_bridge_export_dataset", json!({ "val_ratio": "Infinity" })),
            ("panyaforge_bridge_export_mcp_sft", json!({ "max_examples": -1 })),
            ("panyaforge_bridge_eval", json!({ "max_cases": -1 })),
            ("panyaforge_bridge_compare_modes", json!({ "max_cases": -1 })),
            ("panyaforge_unified_search", json!({ "query": "q", "limit": i64::MIN })),
        ] {
            let err = call_err(&paths, tool, args);
            assert!(!err.is_empty(), "tool '{tool}' must reject invalid numeric arg");
        }
    }

    #[test]
    fn test_adversarial_array_and_map_caps() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // brain_ingest caps paths array at MAX_INGEST_PATHS (32).
        let too_many_paths: Vec<Value> = (0..=MAX_INGEST_PATHS)
            .map(|i| Value::String(format!("/nonexistent/path_{i}")))
            .collect();
        let paths_err = call_err(
            &paths,
            "panyaforge_brain_ingest",
            json!({ "paths": too_many_paths }),
        );
        assert!(
            paths_err.contains("32"),
            "expected max 32 paths error, got: {paths_err}"
        );

        // brain_remember_batch caps items array at MAX_REMEMBER_BATCH_ITEMS (100).
        let too_many_items: Vec<Value> = (0..=MAX_REMEMBER_BATCH_ITEMS)
            .map(|i| json!({ "content": format!("item {i}") }))
            .collect();
        let batch_err = call_err(
            &paths,
            "panyaforge_brain_remember_batch",
            json!({ "items": too_many_items }),
        );
        assert!(
            batch_err.contains("100"),
            "expected max 100 batch items error, got: {batch_err}"
        );

        // tags array capped at MAX_TAGS (64) across remember and recall.
        let too_many_tags: Vec<Value> = (0..=MAX_TAGS)
            .map(|i| Value::String(format!("tag_{i}")))
            .collect();
        let remember_tags_err = call_err(
            &paths,
            "panyaforge_brain_remember",
            json!({ "content": "ok", "tags": &too_many_tags }),
        );
        assert!(remember_tags_err.contains("64"));

        let recall_tags_err = call_err(
            &paths,
            "panyaforge_brain_recall",
            json!({ "tags": &too_many_tags }),
        );
        assert!(recall_tags_err.contains("64"));

        // metadata map capped at MAX_METADATA_ENTRIES (64).
        let mut big_meta = Map::new();
        for i in 0..=MAX_METADATA_ENTRIES {
            big_meta.insert(format!("k{i}"), Value::String("v".to_string()));
        }
        let meta_err = call_err(
            &paths,
            "panyaforge_brain_remember",
            json!({ "content": "ok", "metadata": Value::Object(big_meta) }),
        );
        assert!(meta_err.contains("64"));

        // bridge_eval caps cases array at MAX_EVAL_MAX_CASES (100) and per-case keyword lists at MAX_TAGS (64).
        let too_many_cases: Vec<Value> = (0..=MAX_EVAL_MAX_CASES)
            .map(|i| json!({ "query": format!("case {i}") }))
            .collect();
        let eval_cases_err = call_err(
            &paths,
            "panyaforge_bridge_eval",
            json!({ "cases": too_many_cases }),
        );
        assert!(eval_cases_err.contains("100"));

        let eval_kw_err = call_err(
            &paths,
            "panyaforge_bridge_eval",
            json!({ "cases": [{ "query": "ok", "expected_keywords": &too_many_tags }] }),
        );
        assert!(eval_kw_err.contains("64"));
    }

    #[test]
    fn test_adversarial_secret_redaction_in_error_responses_across_tools() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let sk_secret = concat!("sk-", "proj-ErrorLeakSecret1234567890abcdef");
        let ghp_secret = concat!("ghp", "_ErrorLeakSecretToken1234567890abcdef");
        let aws_secret = concat!("AK", "IA1234567890ABCDEF");
        let hf_secret = concat!("hf", "_ErrorLeakSecretToken1234567890");

        let mut bad_meta = Map::new();
        bad_meta.insert(ghp_secret.to_string(), json!(123));

        let secret_error_cases = [
            (
                "panyaforge_brain_remember",
                json!({ "content": "ok", "kind": sk_secret }),
                sk_secret,
            ),
            (
                "panyaforge_brain_remember",
                json!({ "content": "ok", "metadata": Value::Object(bad_meta) }),
                ghp_secret,
            ),
            (
                "panyaforge_brain_remember_batch",
                json!({ "items": [{ "content": "ok", "kind": aws_secret }] }),
                aws_secret,
            ),
            (
                "panyaforge_brain_recall",
                json!({ "kind": hf_secret }),
                hf_secret,
            ),
            (
                "panyaforge_brain_update",
                json!({ "id": "mem-1", "kind": sk_secret }),
                sk_secret,
            ),
            (
                "panyaforge_rag_query",
                json!({ "query": "q", "mode": ghp_secret }),
                ghp_secret,
            ),
            (
                "panyaforge_rag_query",
                json!({ "query": "q", "kind": aws_secret }),
                aws_secret,
            ),
            (
                "panyaforge_rag_pack",
                json!({ "query": "q", "mode": sk_secret }),
                sk_secret,
            ),
            (
                "panyaforge_rag_pack",
                json!({ "query": "q", "graph_mode": ghp_secret }),
                ghp_secret,
            ),
            (
                "panyaforge_rag_pack",
                json!({ "query": "q", "kind": hf_secret }),
                hf_secret,
            ),
            (
                "panyaforge_graph_query",
                json!({ "query": "q", "mode": aws_secret }),
                aws_secret,
            ),
            (
                "panyaforge_bridge_export_dataset",
                json!({ "format": sk_secret }),
                sk_secret,
            ),
            (
                "panyaforge_bridge_eval",
                json!({ "mode": ghp_secret }),
                ghp_secret,
            ),
            (
                "panyaforge_bridge_eval",
                json!({ "cases": [{ "query": "ok", "expected_doc_ids": sk_secret }] }),
                sk_secret,
            ),
        ];

        for (tool, args, secret) in secret_error_cases {
            let err = call_err(&paths, tool, args);
            assert!(
                !err.contains(secret),
                "tool '{tool}' leaked raw secret in error: {err}"
            );
            assert!(
                err.contains("[REDACTED]"),
                "tool '{tool}' should include [REDACTED] placeholder when echoing invalid value: {err}"
            );
        }

        // Metadata key containing a secret must also be redacted in Ok tool output.
        let mut secret_key_meta = Map::new();
        secret_key_meta.insert(sk_secret.to_string(), Value::String("safe_value".to_string()));
        let ok_res = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Safe note body",
                "metadata": Value::Object(secret_key_meta)
            }),
        );
        let ok_text = ok_res["content"][0]["text"].as_str().unwrap();
        assert!(!ok_text.contains(sk_secret));
        assert!(ok_text.contains("[REDACTED]"));
    }

    #[test]
    fn test_adversarial_malformed_json_argument_types() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let malformed_cases = [
            ("panyaforge_brain_remember", json!({ "content": 123 })),
            ("panyaforge_brain_remember", json!({ "content": null })),
            ("panyaforge_brain_remember", json!({ "content": [] })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "title": 99 })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "tags": "not-array" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "tags": [123] })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "pinned": "true" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "metadata": ["not-obj"] })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "metadata": { "k": 42 } })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "importance": "0.5" })),
            ("panyaforge_brain_remember", json!({ "content": "ok", "ttl_days": "10" })),
            ("panyaforge_brain_remember_batch", json!({ "items": "not-array" })),
            ("panyaforge_brain_remember_batch", json!({ "items": [123] })),
            ("panyaforge_brain_remember_batch", json!({ "items": [null] })),
            ("panyaforge_brain_recall", json!({ "query": 42 })),
            ("panyaforge_brain_recall", json!({ "pinned_only": 1 })),
            ("panyaforge_brain_recall", json!({ "include_expired": "false" })),
            ("panyaforge_brain_recall", json!({ "top_k": "10" })),
            ("panyaforge_brain_recall", json!({ "tags": {} })),
            ("panyaforge_brain_forget", json!({ "id": 999 })),
            ("panyaforge_brain_forget", json!({ "id": null })),
            ("panyaforge_brain_update", json!({ "id": [] })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "content": 123 })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "title": false })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "pinned": 1 })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "importance": {} })),
            ("panyaforge_brain_update", json!({ "id": "mem-1", "tags": 42 })),
            ("panyaforge_brain_ingest", json!({ "paths": "/tmp/single-string" })),
            ("panyaforge_brain_ingest", json!({ "paths": [null] })),
            ("panyaforge_brain_ingest", json!({ "include_sessions": "yes" })),
            ("panyaforge_brain_ingest", json!({ "max_files": "100" })),
            ("panyaforge_brain_ingest", json!({ "max_file_bytes": true })),
            ("panyaforge_brain_timeline", json!({ "namespace": 123 })),
            ("panyaforge_brain_timeline", json!({ "limit": "10" })),
            ("panyaforge_brain_conflicts", json!({ "namespace": [] })),
            ("panyaforge_brain_conflicts", json!({ "threshold": true })),
            ("panyaforge_rag_query", json!({ "query": {} })),
            ("panyaforge_rag_query", json!({ "query": "ok", "alpha": [] })),
            ("panyaforge_rag_query", json!({ "query": "ok", "mmr_lambda": true })),
            ("panyaforge_rag_query", json!({ "query": "ok", "recency_boost": "true" })),
            ("panyaforge_rag_query", json!({ "query": "ok", "max_context_tokens": "2048" })),
            ("panyaforge_rag_pack", json!({ "query": false })),
            ("panyaforge_rag_pack", json!({ "query": "ok", "include_graph": "yes" })),
            ("panyaforge_rag_pack", json!({ "query": "ok", "max_hops": "2" })),
            ("panyaforge_rag_similar", json!({ "chunk_id": 123 })),
            ("panyaforge_rag_similar", json!({ "chunk_id": "c1", "min_similarity": false })),
            ("panyaforge_graph_query", json!({ "query": [] })),
            ("panyaforge_graph_query", json!({ "query": "ok", "top_k": {} })),
            ("panyaforge_graph_query", json!({ "query": "ok", "max_hops": true })),
            ("panyaforge_graph_neighbors", json!({ "entity": 123 })),
            ("panyaforge_graph_neighbors", json!({ "entity": "e", "max_nodes": "30" })),
            ("panyaforge_graph_path", json!({ "from": 1, "to": 2 })),
            ("panyaforge_graph_communities", json!({ "limit": "10" })),
            ("panyaforge_graph_bridges", json!({ "limit": [] })),
            ("panyaforge_graph_bridges", json!({ "seed_query": 123 })),
            ("panyaforge_bridge_export_dataset", json!({ "format": 1 })),
            ("panyaforge_bridge_export_dataset", json!({ "val_ratio": "0.1" })),
            ("panyaforge_bridge_export_dataset", json!({ "include_abstention_negatives": 1 })),
            ("panyaforge_bridge_export_dataset", json!({ "output_dir": [] })),
            ("panyaforge_bridge_export_mcp_sft", json!({ "max_examples": "50" })),
            ("panyaforge_bridge_export_mcp_sft", json!({ "output_dir": 123 })),
            ("panyaforge_bridge_eval", json!({ "cases": "not-array" })),
            ("panyaforge_bridge_eval", json!({ "cases": [123] })),
            ("panyaforge_bridge_eval", json!({ "cases": [{}] })),
            ("panyaforge_bridge_compare_modes", json!({ "top_k": "5" })),
            ("panyaforge_bridge_compare_modes", json!({ "max_cases": false })),
            ("panyaforge_unified_search", json!({ "query": 123 })),
            ("panyaforge_unified_search", json!({ "query": "ok", "limit": "5" })),
        ];

        for (tool, args) in malformed_cases {
            let err = call_err(&paths, tool, args);
            assert!(
                !err.is_empty(),
                "tool '{tool}' must return clear error for malformed argument type"
            );
        }
    }

    #[test]
    fn test_round3_brain_start_briefing_and_compact_prompt() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Always Atomic Writes",
                "content": "Always use atomic_write when updating JSONL vault files.",
                "kind": "decision",
                "namespace": "panyaforge",
                "tags": ["standing_rule", "storage"],
                "pinned": true,
                "importance": 0.95
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Hybrid RAG Tuning Lesson",
                "content": "Tune alpha and MMR lambda carefully when optimizing Hybrid RAG retrieval.",
                "kind": "procedural",
                "namespace": "panyaforge",
                "tags": ["lesson", "rag"],
                "importance": 0.85
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Thai Sara Am Fix",
                "content": "Recompose decomposed Sara Am before quote matching in Thai text.",
                "kind": "bug_fix",
                "namespace": "panyaforge",
                "importance": 0.8
            }),
        );

        let started = call_ok(
            &paths,
            "panyaforge_brain_start",
            json!({
                "task": "Optimize Hybrid RAG retrieval",
                "scope": "panyaforge",
                "lang": "en",
                "max_rules": 999,
                "compact_prompt_tokens": 512
            }),
        );
        let sc = &started["structuredContent"];
        assert_eq!(sc["scope"], "panyaforge");
        assert_eq!(sc["max_rules"], MAX_START_MAX_RULES);
        assert_eq!(sc["compact_prompt_tokens"], 512);
        assert!(
            !sc["standing_rules"].as_array().unwrap().is_empty(),
            "expected standing_rules in briefing"
        );
        assert!(sc["top_lesson"].is_object());
        assert!(
            !sc["recent_bug_fixes"].as_array().unwrap().is_empty(),
            "expected recent_bug_fixes in briefing"
        );
        let compact = sc["compact_system_prompt"]
            .as_str()
            .expect("compact_system_prompt should be present when compact_prompt_tokens is set");
        assert!(compact.contains("[PanyaForge Brain | scope: panyaforge]"));

        // Omitting compact_prompt_tokens returns null compact_system_prompt; Thai lang works.
        let th_start = call_ok(
            &paths,
            "panyaforge_brain_start",
            json!({
                "task": "ช่วยปรับจูน Hybrid RAG",
                "scope": "panyaforge",
                "lang": "th",
                "max_rules": 0
            }),
        );
        assert_eq!(th_start["structuredContent"]["max_rules"], MIN_START_MAX_RULES);
        assert!(th_start["structuredContent"]["compact_system_prompt"].is_null());
        assert!(th_start["structuredContent"]["instructions"]
            .as_str()
            .unwrap()
            .contains("ขอบเขตงาน"));
    }

    #[test]
    fn test_round3_brain_learn_and_review_lifecycle() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let sess_dir = paths.sessions.join("claude-code");
        fs::create_dir_all(&sess_dir).unwrap();
        let lines = [
            json!({
                "source": "claude-code",
                "session": "sess-learn-1",
                "role": "assistant",
                "text": "I will push directly without checking clippy warnings.",
                "ts": "2026-12-26T10:00:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude-code",
                "session": "sess-learn-1",
                "role": "user",
                "text": "No, always run cargo clippy with -D warnings before committing code.",
                "ts": "2026-12-26T10:01:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude-code",
                "session": "sess-learn-1",
                "role": "assistant",
                "text": "I called unwrap on external JSON input.",
                "ts": "2026-12-26T10:02:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude-code",
                "session": "sess-learn-1",
                "role": "user",
                "text": "Wrong, never call unwrap on untrusted JSON payloads in handlers.",
                "ts": "2026-12-26T10:03:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude-code",
                "session": "sess-learn-1",
                "role": "assistant",
                "text": "I left a debug print statement in main.",
                "ts": "2026-12-26T10:04:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude-code",
                "session": "sess-learn-1",
                "role": "user",
                "text": "Stop leaving println debug logs in library modules; use structured errors instead.",
                "ts": "2026-12-26T10:05:00Z",
                "cwd": "/tmp/panyaforge"
            }),
        ];
        let body = lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(sess_dir.join("sess-learn-1.jsonl"), body).unwrap();

        // 1. Default dry-run preview (commit=false) must not create persisted drafts.
        let dry = call_ok(&paths, "panyaforge_brain_learn", json!({ "limit": 999 }));
        assert_eq!(dry["structuredContent"]["dry_run"], true);
        assert_eq!(dry["structuredContent"]["commit"], false);
        assert_eq!(dry["structuredContent"]["limit"], MAX_LEARN_LIMIT);
        assert_eq!(dry["structuredContent"]["new_drafts_created"], 0);
        assert!(
            dry["structuredContent"]["total_candidates"]
                .as_u64()
                .unwrap_or(0)
                >= 3
        );

        // 2. Commit writes drafts to brain/drafts.jsonl.
        let committed = call_ok(
            &paths,
            "panyaforge_brain_learn",
            json!({ "limit": 50, "commit": true }),
        );
        assert_eq!(committed["structuredContent"]["dry_run"], false);
        assert_eq!(committed["structuredContent"]["commit"], true);
        assert!(
            committed["structuredContent"]["new_drafts_created"]
                .as_u64()
                .unwrap_or(0)
                >= 3
        );

        // 3. Review: list, export_markdown (EN + TH), approve, reject, clear.
        let listed = call_ok(&paths, "panyaforge_brain_review", json!({ "action": "list" }));
        let drafts = listed["structuredContent"]["drafts"]
            .as_array()
            .expect("drafts array")
            .clone();
        assert!(drafts.len() >= 3);

        let md_en = call_ok(
            &paths,
            "panyaforge_brain_review",
            json!({ "action": "export_markdown", "thai": false }),
        );
        assert!(md_en["structuredContent"]["markdown"]
            .as_str()
            .unwrap()
            .contains("Pending Learning Drafts Review"));

        let md_th = call_ok(
            &paths,
            "panyaforge_brain_review",
            json!({ "action": "export_markdown", "thai": true }),
        );
        assert!(md_th["structuredContent"]["markdown"]
            .as_str()
            .unwrap()
            .contains("รายการร่างกฎและบทเรียนรอตรวจสอบ"));

        let first_id = drafts[0]["id"].as_str().unwrap().to_string();
        let second_id = drafts[1]["id"].as_str().unwrap().to_string();

        let approved = call_ok(
            &paths,
            "panyaforge_brain_review",
            json!({
                "action": "approve",
                "draft_id": first_id,
                "edited_title": "Clippy Gate Rule"
            }),
        );
        assert_eq!(approved["structuredContent"]["approved"], true);
        assert_eq!(
            approved["structuredContent"]["memory"]["title"],
            "Clippy Gate Rule"
        );

        let rejected = call_ok(
            &paths,
            "panyaforge_brain_review",
            json!({ "action": "reject", "draft_id": second_id }),
        );
        assert_eq!(rejected["structuredContent"]["rejected"], true);

        let cleared = call_ok(
            &paths,
            "panyaforge_brain_review",
            json!({ "action": "clear" }),
        );
        assert!(
            cleared["structuredContent"]["cleared_count"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );

        assert!(call_err(
            &paths,
            "panyaforge_brain_review",
            json!({ "action": "invalid_action" })
        )
        .contains("unknown review action"));
    }

    #[test]
    fn test_round3_brain_verify_quote_single_memory_and_audit_all() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("policy.md"),
            "# Zero-Taint Policy\n\nPanyaForge requires zero distillation taint before weight fine-tuning.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "work",
                "paths": [notes_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": false,
                "include_ocr_asr": false,
                "auto_index_rag": false,
                "auto_build_graph": false
            }),
        );

        let exact_mem = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Zero Taint Quote",
                "content": "Always check zero distillation taint.",
                "namespace": "work",
                "metadata": {
                    "quote": "PanyaForge requires zero distillation taint before weight fine-tuning."
                }
            }),
        );
        let exact_id = exact_mem["structuredContent"]["memory"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Drifted Quote",
                "content": "Outdated rule.",
                "namespace": "work",
                "metadata": {
                    "quote": "This phrase does not exist in any ingested source document."
                }
            }),
        );

        // 1. Direct quote verification with source_hint.
        let by_quote = call_ok(
            &paths,
            "panyaforge_brain_verify_quote",
            json!({
                "quote": "PanyaForge requires zero distillation taint before weight fine-tuning.",
                "source_hint": "policy.md"
            }),
        );
        assert_eq!(by_quote["structuredContent"]["mode"], "quote");
        assert_eq!(by_quote["structuredContent"]["verified"], true);

        // 2. Verify by memory_id.
        let by_mem = call_ok(
            &paths,
            "panyaforge_brain_verify_quote",
            json!({ "memory_id": exact_id }),
        );
        assert_eq!(by_mem["structuredContent"]["mode"], "memory_id");
        assert_eq!(by_mem["structuredContent"]["verified"], true);

        // 3. Audit all quoted memories.
        let audited = call_ok(
            &paths,
            "panyaforge_brain_verify_quote",
            json!({ "audit_all": true }),
        );
        assert_eq!(audited["structuredContent"]["mode"], "audit_all");
        assert_eq!(audited["structuredContent"]["total_checked"], 2);
        assert_eq!(audited["structuredContent"]["verified_exact"], 1);
        assert_eq!(audited["structuredContent"]["drifted_or_missing"], 1);

        // 4. Missing all selector arguments fails cleanly.
        assert!(call_err(&paths, "panyaforge_brain_verify_quote", json!({}))
            .contains("missing required argument"));
    }

    #[test]
    fn test_round3_brain_exclude_list_add_remove_and_purge() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let secret_dir = dir.path().join("private_secrets");
        fs::create_dir_all(&secret_dir).unwrap();
        let secret_file = secret_dir.join("payroll.md");
        fs::write(&secret_file, "# Private Payroll\n\nConfidential payroll ledger.\n").unwrap();

        let paths = StorePaths::from_root(store_root);
        let folder_str = secret_dir.to_string_lossy().to_string();

        // Ingest folder + add memory referencing it.
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "work",
                "paths": [&folder_str],
                "include_sessions": false,
                "include_memories": false,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": false
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Payroll Reminder",
                "content": "Keep payroll out of shared index.",
                "namespace": "work",
                "source_ref": secret_file.to_string_lossy()
            }),
        );

        let added = call_ok(
            &paths,
            "panyaforge_brain_exclude",
            json!({ "action": "add", "folder": &folder_str }),
        );
        assert_eq!(added["structuredContent"]["count"], 1);

        let listed = call_ok(
            &paths,
            "panyaforge_brain_exclude",
            json!({ "action": "list" }),
        );
        assert_eq!(listed["structuredContent"]["count"], 1);

        let removed = call_ok(
            &paths,
            "panyaforge_brain_exclude",
            json!({ "action": "remove", "folder": &folder_str }),
        );
        assert_eq!(removed["structuredContent"]["removed"], true);
        assert_eq!(removed["structuredContent"]["count"], 0);

        let purged = call_ok(
            &paths,
            "panyaforge_brain_exclude",
            json!({ "action": "purge", "folder": &folder_str }),
        );
        assert_eq!(purged["structuredContent"]["action"], "purge");
        assert!(
            purged["structuredContent"]["docs_removed"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        assert!(
            purged["structuredContent"]["chunks_removed"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        assert_eq!(
            purged["structuredContent"]["quoting_memories"]
                .as_array()
                .unwrap()
                .len(),
            1
        );
    }

    #[test]
    fn test_round3_token_manage_create_list_rotate_and_revoke() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let created = call_ok(
            &paths,
            "panyaforge_token_manage",
            json!({
                "action": "create",
                "label": "client-demo",
                "scopes": ["work", "docs"],
                "permission": "read_only",
                "ttl_days": 30
            }),
        );
        let tok_id = created["structuredContent"]["record"]["id"]
            .as_str()
            .expect("created token must have id")
            .to_string();
        let plaintext = created["structuredContent"]["plaintext_token"]
            .as_str()
            .expect("created token must return plaintext_token")
            .to_string();
        assert!(plaintext.starts_with("pf_tok_"));
        assert_eq!(created["structuredContent"]["record"]["permission"], "read_only");

        let listed = call_ok(
            &paths,
            "panyaforge_token_manage",
            json!({ "action": "list" }),
        );
        assert_eq!(listed["structuredContent"]["count"], 1);
        assert_eq!(listed["structuredContent"]["active_count"], 1);

        let rotated = call_ok(
            &paths,
            "panyaforge_token_manage",
            json!({ "action": "rotate", "id_or_label": tok_id }),
        );
        let new_plaintext = rotated["structuredContent"]["plaintext_token"]
            .as_str()
            .unwrap()
            .to_string();
        let new_id = rotated["structuredContent"]["record"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert!(new_plaintext.starts_with("pf_tok_"));
        assert_ne!(new_plaintext, plaintext);

        let revoked = call_ok(
            &paths,
            "panyaforge_token_manage",
            json!({ "action": "revoke", "id_or_label": new_id }),
        );
        assert_eq!(revoked["structuredContent"]["revoked"], true);

        let listed_after = call_ok(
            &paths,
            "panyaforge_token_manage",
            json!({ "action": "list" }),
        );
        assert_eq!(listed_after["structuredContent"]["active_count"], 0);

        // Validation errors.
        assert!(call_err(
            &paths,
            "panyaforge_token_manage",
            json!({ "action": "create", "label": "no-scopes", "scopes": [] })
        )
        .contains("at least 1 namespace scope"));
        assert!(call_err(
            &paths,
            "panyaforge_token_manage",
            json!({
                "action": "create",
                "label": "bad-perm",
                "scopes": ["work"],
                "permission": "superuser"
            })
        )
        .contains("unknown token permission"));
    }

    #[test]
    fn test_round3_corpus_catalog_and_license_check() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Catalog overview, search, and export_markdown degrade gracefully even if catalog/ varies.
        let overview = call_ok(
            &paths,
            "panyaforge_corpus_catalog",
            json!({ "action": "overview" }),
        );
        assert_eq!(overview["structuredContent"]["action"], "overview");
        assert!(overview["structuredContent"]["catalog"].is_object());

        let search = call_ok(
            &paths,
            "panyaforge_corpus_catalog",
            json!({
                "action": "search",
                "query": "thai",
                "min_quality": 0.5,
                "limit": 999
            }),
        );
        assert_eq!(search["structuredContent"]["action"], "search");
        assert_eq!(search["structuredContent"]["limit"], MAX_CATALOG_LIMIT);
        assert!(search["structuredContent"]["datasets"].is_array());

        let exported_md = call_ok(
            &paths,
            "panyaforge_corpus_catalog",
            json!({ "action": "export_markdown", "limit": 5 }),
        );
        assert_eq!(exported_md["structuredContent"]["action"], "export_markdown");
        assert!(exported_md["structuredContent"]["markdown"]
            .as_str()
            .unwrap()
            .contains("PanyaForge Corpus Catalog"));

        assert!(call_err(
            &paths,
            "panyaforge_corpus_catalog",
            json!({ "action": "drop_all" })
        )
        .contains("unknown corpus catalog action"));

        // License check: permissive MIT approved.
        let mit = call_ok(
            &paths,
            "panyaforge_corpus_license_check",
            json!({
                "dataset_name": "thai-clean-corpus",
                "license": "MIT"
            }),
        );
        assert_eq!(mit["structuredContent"]["tier"], "free_commercial");
        assert_eq!(mit["structuredContent"]["allowed_for_training"], true);
        assert_eq!(mit["structuredContent"]["allowed_for_rag"], true);
        assert_eq!(mit["structuredContent"]["distillation_taint_risk"], false);

        // License check: ShareAlike blocked for training by default, allowed for RAG.
        let sa = call_ok(
            &paths,
            "panyaforge_corpus_license_check",
            json!({
                "dataset_name": "wiki-th",
                "license": "CC-BY-SA-4.0",
                "allow_share_alike": false
            }),
        );
        assert_eq!(sa["structuredContent"]["tier"], "share_alike");
        assert_eq!(sa["structuredContent"]["allowed_for_training"], false);
        assert_eq!(sa["structuredContent"]["allowed_for_rag"], true);

        // License check: GPT-4 distillation taint quarantined.
        let tainted = call_ok(
            &paths,
            "panyaforge_corpus_license_check",
            json!({
                "dataset_name": "synthetic-chat",
                "license": "Apache-2.0",
                "notes": "Generated from GPT-4 outputs"
            }),
        );
        assert_eq!(tainted["structuredContent"]["tier"], "quarantined");
        assert_eq!(tainted["structuredContent"]["allowed_for_training"], false);
        assert_eq!(tainted["structuredContent"]["distillation_taint_risk"], true);

        // License check: HF repo_id + card_tags.
        let hf_clean = call_ok(
            &paths,
            "panyaforge_corpus_license_check",
            json!({
                "repo_id": "open-thai/clean-ocr-v1",
                "card_tags": ["license:apache-2.0", "language:th"]
            }),
        );
        assert_eq!(hf_clean["structuredContent"]["allowed_for_training"], true);
        assert_eq!(hf_clean["structuredContent"]["distillation_taint_risk"], false);

        let hf_tainted = call_ok(
            &paths,
            "panyaforge_corpus_license_check",
            json!({
                "repo_id": "someone/sharegpt-gpt4-thai",
                "card_tags": ["license:mit"]
            }),
        );
        assert_eq!(hf_tainted["structuredContent"]["allowed_for_training"], false);
        assert_eq!(hf_tainted["structuredContent"]["distillation_taint_risk"], true);

        // Missing both repo_id and dataset_name/license fails cleanly.
        assert!(call_err(&paths, "panyaforge_corpus_license_check", json!({}))
            .contains("missing required argument"));
    }

    #[test]
    fn test_scoped_guest_admin_rejection_read_only_and_cross_scope_isolation() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let work_dir = dir.path().join("work_docs");
        let personal_dir = dir.path().join("personal_docs");
        fs::create_dir_all(&work_dir).unwrap();
        fs::create_dir_all(&personal_dir).unwrap();

        fs::write(
            work_dir.join("work_guide.md"),
            "# Work Deployment Guide\n\nWorkService deploys Rust binaries to staging cluster.\n",
        )
        .unwrap();
        fs::write(
            personal_dir.join("diary.md"),
            "# Personal Diary\n\nSecretPersonalPhrase bank vault location alpha.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);

        let work_mem = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work Standing Rule",
                "content": "Always test WorkService staging deployment before production.",
                "kind": "decision",
                "namespace": "work",
                "tags": ["standing_rule"],
                "pinned": true,
                "metadata": {
                    "quote": "WorkService deploys Rust binaries to staging cluster."
                }
            }),
        );
        let work_mem_id = work_mem["structuredContent"]["memory"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        let personal_mem = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Secret Rule",
                "content": "SecretPersonalPhrase must never be visible to work guest tokens.",
                "kind": "decision",
                "namespace": "personal",
                "tags": ["standing_rule"],
                "pinned": true,
                "metadata": {
                    "quote": "SecretPersonalPhrase bank vault location alpha."
                }
            }),
        );
        let personal_mem_id = personal_mem["structuredContent"]["memory"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "work",
                "paths": [work_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": true,
                "include_ocr_asr": false,
                "auto_index_rag": false,
                "auto_build_graph": false
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_ingest",
            json!({
                "namespace": "personal",
                "paths": [personal_dir.to_string_lossy()],
                "include_sessions": false,
                "include_memories": false,
                "include_ocr_asr": false,
                "auto_index_rag": true,
                "auto_build_graph": true
            }),
        );

        let guest_ro = AuthContext::Guest {
            token_id: "tok-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        // 1. Admin-only tools are strictly rejected for BOTH ReadOnly and ReadWrite guests.
        for admin_tool in [
            "panyaforge_token_manage",
            "panyaforge_brain_exclude",
            "panyaforge_brain_learn",
            "panyaforge_brain_review",
            "panyaforge_brain_backup",
            "panyaforge_brain_ingest",
            "panyaforge_brain_sync",
            "panyaforge_graph_build",
            "panyaforge_rag_index",
        ] {
            let err_ro = call_scoped_err(&paths, admin_tool, json!({}), &guest_ro);
            assert_eq!(
                err_ro,
                "forbidden: admin-only tool cannot be called with a guest token"
            );
            let err_rw = call_scoped_err(&paths, admin_tool, json!({}), &guest_rw);
            assert_eq!(
                err_rw,
                "forbidden: admin-only tool cannot be called with a guest token"
            );
        }

        // 2. Read-only guests cannot invoke any mutating tool.
        for (mut_tool, args) in [
            ("panyaforge_brain_remember", json!({ "content": "x", "namespace": "work" })),
            (
                "panyaforge_brain_remember_batch",
                json!({ "items": [{ "content": "x", "namespace": "work" }] }),
            ),
            ("panyaforge_brain_update", json!({ "id": &work_mem_id, "title": "new" })),
            ("panyaforge_brain_forget", json!({ "id": &work_mem_id })),
            (
                "panyaforge_bridge_export_dataset",
                json!({ "format": "memory_sft", "namespace": "work" }),
            ),
            (
                "panyaforge_bridge_export_mcp_sft",
                json!({ "namespace": "work" }),
            ),
        ] {
            let err = call_scoped_err(&paths, mut_tool, args, &guest_ro);
            assert_eq!(
                err,
                "forbidden: read-only guest token cannot modify brain data"
            );
        }

        // 3. Unknown tools still return None for guests.
        assert!(
            try_handle_brain_tool_scoped(&paths, "panyaforge_status", &Map::new(), &guest_ro)
                .is_none()
        );

        // 4. Read-only guest reads are strictly scoped to "work" and never leak "personal".
        let overview = call_scoped_ok(&paths, "panyaforge_brain_overview", json!({}), &guest_ro);
        assert_eq!(overview["structuredContent"]["memories_count"], 1);

        let recall_ok = call_scoped_ok(
            &paths,
            "panyaforge_brain_recall",
            json!({ "query": "SecretPersonalPhrase" }),
            &guest_ro,
        );
        assert_eq!(recall_ok["structuredContent"]["total_hits"], 0);

        let recall_cross = call_scoped_err(
            &paths,
            "panyaforge_brain_recall",
            json!({ "namespace": "personal" }),
            &guest_ro,
        );
        assert!(recall_cross.contains("outside allowed scopes"));

        let start_ok = call_scoped_ok(
            &paths,
            "panyaforge_brain_start",
            json!({ "scope": "work" }),
            &guest_ro,
        );
        let start_text = start_ok["content"][0]["text"].as_str().unwrap();
        assert!(!start_text.contains("SecretPersonalPhrase"));

        let start_cross = call_scoped_err(
            &paths,
            "panyaforge_brain_start",
            json!({ "scope": "personal" }),
            &guest_ro,
        );
        assert!(start_cross.contains("not permitted"));

        let rag_res = call_scoped_ok(
            &paths,
            "panyaforge_rag_query",
            json!({ "query": "SecretPersonalPhrase" }),
            &guest_ro,
        );
        let rag_hits = rag_res["structuredContent"]["hits"]
            .as_array()
            .expect("rag hits array");
        assert!(
            rag_hits
                .iter()
                .all(|h| h["chunk"]["namespace"].as_str() == Some("work")),
            "guest scoped to work must never receive personal RAG hits: {rag_res}"
        );
        assert!(!rag_res["structuredContent"]["packed_context"]["text"]
            .as_str()
            .unwrap_or("")
            .contains("SecretPersonalPhrase"));

        let unified_res = call_scoped_ok(
            &paths,
            "panyaforge_unified_search",
            json!({ "query": "SecretPersonalPhrase" }),
            &guest_ro,
        );
        let unified_sc = &unified_res["structuredContent"];
        assert_eq!(
            unified_sc["memories"]
                .as_array()
                .map_or(usize::MAX, Vec::len),
            0,
            "unified search must not return personal memories: {unified_res}"
        );
        assert!(
            unified_sc["rag_hits"]
                .as_array()
                .is_some_and(|hits| hits
                    .iter()
                    .all(|h| h["chunk"]["namespace"].as_str() == Some("work"))),
            "unified search must never leak personal RAG hits: {unified_res}"
        );
        assert!(!serde_json::to_string(&unified_sc["rag_hits"])
            .unwrap_or_default()
            .contains("SecretPersonalPhrase"));

        let verify_ok = call_scoped_ok(
            &paths,
            "panyaforge_brain_verify_quote",
            json!({ "memory_id": &work_mem_id }),
            &guest_ro,
        );
        assert_eq!(verify_ok["structuredContent"]["verified"], true);

        let verify_cross = call_scoped_err(
            &paths,
            "panyaforge_brain_verify_quote",
            json!({ "memory_id": &personal_mem_id }),
            &guest_ro,
        );
        assert!(verify_cross.contains("outside allowed scopes"));

        // 5. Read-write guest namespace enforcement on remember, update, forget.
        assert!(call_scoped_err(
            &paths,
            "panyaforge_brain_remember",
            json!({ "content": "Missing namespace must fail for guest" }),
            &guest_rw,
        )
        .contains("forbidden"));

        assert!(call_scoped_err(
            &paths,
            "panyaforge_brain_remember",
            json!({ "content": "Cross-scope write", "namespace": "personal" }),
            &guest_rw,
        )
        .contains("forbidden"));

        let rw_saved = call_scoped_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Authorized work guest note",
                "namespace": "work"
            }),
            &guest_rw,
        );
        let rw_saved_id = rw_saved["structuredContent"]["memory"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        // Cross-scope update & forget rejected.
        assert!(call_scoped_err(
            &paths,
            "panyaforge_brain_update",
            json!({ "id": &personal_mem_id, "title": "Hijacked" }),
            &guest_rw,
        )
        .contains("forbidden"));

        assert!(call_scoped_err(
            &paths,
            "panyaforge_brain_update",
            json!({ "id": &rw_saved_id, "namespace": "personal" }),
            &guest_rw,
        )
        .contains("forbidden"));

        assert!(call_scoped_err(
            &paths,
            "panyaforge_brain_forget",
            json!({ "id": &personal_mem_id }),
            &guest_rw,
        )
        .contains("forbidden"));

        // Authorized forget in "work" succeeds.
        let rw_forgot = call_scoped_ok(
            &paths,
            "panyaforge_brain_forget",
            json!({ "id": &rw_saved_id }),
            &guest_rw,
        );
        assert_eq!(rw_forgot["structuredContent"]["deleted"], true);
    }

    #[test]
    fn test_round3_nul_byte_and_secret_redaction_hygiene() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        for (tool, args) in [
            ("panyaforge_brain_start", json!({ "task": "bad\0task" })),
            ("panyaforge_brain_start", json!({ "scope": "bad\0scope" })),
            ("panyaforge_brain_review", json!({ "action": "approve", "draft_id": "d\0id" })),
            ("panyaforge_brain_verify_quote", json!({ "quote": "bad\0quote" })),
            ("panyaforge_brain_exclude", json!({ "action": "add", "folder": "/tmp/bad\0dir" })),
            ("panyaforge_token_manage", json!({ "action": "create", "label": "bad\0lbl", "scopes": ["work"] })),
            ("panyaforge_corpus_catalog", json!({ "action": "search", "query": "bad\0q" })),
            ("panyaforge_corpus_license_check", json!({ "dataset_name": "bad\0ds", "license": "MIT" })),
        ] {
            let err = call_err(&paths, tool, args);
            assert!(
                err.contains("NUL"),
                "tool '{tool}' expected NUL rejection error, got: {err}"
            );
        }

        let sk_secret = concat!("sk-", "proj-Round3ErrorLeakSecret1234567890abcdef");
        for (tool, args) in [
            ("panyaforge_brain_review", json!({ "action": sk_secret })),
            ("panyaforge_brain_exclude", json!({ "action": sk_secret })),
            ("panyaforge_token_manage", json!({ "action": sk_secret })),
            ("panyaforge_corpus_catalog", json!({ "action": sk_secret })),
            (
                "panyaforge_corpus_license_check",
                json!({ "dataset_name": "ds", "license": "MIT", "target_use": sk_secret }),
            ),
        ] {
            let err = call_err(&paths, tool, args);
            assert!(!err.contains(sk_secret), "tool '{tool}' leaked secret: {err}");
            assert!(err.contains("[REDACTED]"), "tool '{tool}' missing [REDACTED]: {err}");
        }
    }

    #[test]
    fn test_phase25_blackboard_mcp_tools_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // 1. Local admin posts scoped entries (with secret redaction check).
        let fake_secret = concat!("sk-", "proj-Phase25BlackboardSecret1234567890abcdef");
        let work_post = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "title": "Claimed MCP wiring task",
                "content": format!("Working on Phase 25; never commit {fake_secret}"),
                "scope": "work",
                "agent": "claude-code",
                "kind": "task_claim",
                "tags": ["phase25", "mcp"],
                "ttl_minutes": 60
            }),
        );
        assert_eq!(work_post["structuredContent"]["posted"], true);
        let work_id = work_post["structuredContent"]["entry"]["id"]
            .as_str()
            .expect("blackboard post must return entry id")
            .to_string();
        assert_eq!(
            work_post["structuredContent"]["entry"]["kind"],
            "task_claim"
        );
        let work_text = work_post["content"][0]["text"].as_str().unwrap();
        assert!(!work_text.contains(fake_secret));
        assert!(work_text.contains("[REDACTED]"));

        let personal_post = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "title": "Private personal reminder",
                "content": "SecretPersonalBlackboardPayload",
                "scope": "personal",
                "agent": "codex",
                "kind": "warning"
            }),
        );
        let personal_id = personal_post["structuredContent"]["entry"]["id"]
            .as_str()
            .expect("personal blackboard post must return entry id")
            .to_string();

        // 2. Validation, NUL byte, length, TTL, and error redaction checks.
        for (tool, args) in [
            ("panyaforge_blackboard_post", json!({ "content": "missing title" })),
            ("panyaforge_blackboard_post", json!({ "title": "t", "content": "   " })),
            (
                "panyaforge_blackboard_post",
                json!({ "title": "bad\0title", "content": "ok" }),
            ),
            (
                "panyaforge_blackboard_post",
                json!({ "title": "ok", "content": "bad\0content" }),
            ),
            (
                "panyaforge_blackboard_post",
                json!({ "title": "ok", "content": "ok", "scope": "bad\0scope" }),
            ),
            (
                "panyaforge_blackboard_read",
                json!({ "resolve_id": "bb\0bad" }),
            ),
        ] {
            let err = call_err(&paths, tool, args);
            assert!(!err.is_empty(), "expected validation error for {tool}");
        }

        let overlong_title = "a".repeat(MAX_BLACKBOARD_TITLE_CHARS + 1);
        assert!(call_err(
            &paths,
            "panyaforge_blackboard_post",
            json!({ "title": overlong_title, "content": "ok" }),
        )
        .contains("maximum length"));

        assert!(call_err(
            &paths,
            "panyaforge_blackboard_post",
            json!({ "title": "ok", "content": "ok", "ttl_minutes": 0 }),
        )
        .contains("at least 1"));

        let kind_err = call_err(
            &paths,
            "panyaforge_blackboard_post",
            json!({ "title": "ok", "content": "ok", "kind": fake_secret }),
        );
        assert!(!kind_err.contains(fake_secret));
        assert!(kind_err.contains("[REDACTED]"));

        // 3. Local read sees both active entries.
        let local_read = call_ok(&paths, "panyaforge_blackboard_read", json!({}));
        assert_eq!(local_read["structuredContent"]["count"], 2);
        assert!(local_read["structuredContent"]["resolved_entry"].is_null());

        // 4. Scoped guest enforcement (ReadOnly & ReadWrite on ["work"]).
        let guest_ro = AuthContext::Guest {
            token_id: "tok-bb-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-bb-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        // ReadOnly guest cannot post or resolve.
        assert_eq!(
            call_scoped_err(
                &paths,
                "panyaforge_blackboard_post",
                json!({ "title": "blocked", "content": "nope", "scope": "work" }),
                &guest_ro,
            ),
            "forbidden: read-only guest token cannot modify brain data"
        );
        assert_eq!(
            call_scoped_err(
                &paths,
                "panyaforge_blackboard_read",
                json!({ "resolve_id": &work_id, "resolved_by": "guest" }),
                &guest_ro,
            ),
            "forbidden: read-only guest token cannot modify brain data"
        );

        // ReadOnly guest read sees ONLY "work", never leaks "personal".
        let ro_read = call_scoped_ok(&paths, "panyaforge_blackboard_read", json!({}), &guest_ro);
        assert_eq!(ro_read["structuredContent"]["count"], 1);
        let ro_text = ro_read["content"][0]["text"].as_str().unwrap();
        assert!(!ro_text.contains("SecretPersonalBlackboardPayload"));

        let cross_scope_err = call_scoped_err(
            &paths,
            "panyaforge_blackboard_read",
            json!({ "scope": "personal" }),
            &guest_ro,
        );
        assert!(
            cross_scope_err.contains("not permitted")
                || cross_scope_err.contains("outside allowed scopes")
                || cross_scope_err.contains("forbidden"),
            "unexpected cross-scope error: {cross_scope_err}"
        );

        // ReadWrite guest cannot post to default (unpermitted) or personal scopes.
        assert!(call_scoped_err(
            &paths,
            "panyaforge_blackboard_post",
            json!({ "title": "default scope", "content": "blocked" }),
            &guest_rw,
        )
        .contains("forbidden"));
        assert!(call_scoped_err(
            &paths,
            "panyaforge_blackboard_post",
            json!({ "title": "cross scope", "content": "blocked", "scope": "personal" }),
            &guest_rw,
        )
        .contains("forbidden"));

        // ReadWrite guest can post inside "work".
        let rw_post = call_scoped_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "title": "Follow-up finding",
                "content": "Verified blackboard scope isolation",
                "scope": "work",
                "agent": "cursor",
                "kind": "finding",
                "ttl_minutes": 99_999
            }),
            &guest_rw,
        );
        assert_eq!(rw_post["structuredContent"]["posted"], true);

        // ReadWrite guest cannot resolve an entry belonging to "personal".
        assert!(call_scoped_err(
            &paths,
            "panyaforge_blackboard_read",
            json!({ "resolve_id": &personal_id, "resolved_by": "cursor" }),
            &guest_rw,
        )
        .contains("forbidden"));

        // ReadWrite guest can resolve an entry belonging to "work".
        let resolved = call_scoped_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({
                "scope": "work",
                "resolve_id": &work_id,
                "resolved_by": "codex"
            }),
            &guest_rw,
        );
        assert_eq!(
            resolved["structuredContent"]["resolved_entry"]["id"],
            work_id
        );
        assert_eq!(
            resolved["structuredContent"]["resolved_entry"]["resolved"],
            true
        );
        assert_eq!(
            resolved["structuredContent"]["resolved_entry"]["resolved_by"],
            "codex"
        );
        // Active unresolved list now has only the follow-up entry (1), while include_resolved shows both (2).
        assert_eq!(resolved["structuredContent"]["count"], 1);
        let with_resolved = call_scoped_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({ "scope": "work", "include_resolved": true }),
            &guest_rw,
        );
        assert_eq!(with_resolved["structuredContent"]["count"], 2);
    }

    #[test]
    fn test_phase25_blackboard_workspace_actions_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let fake_secret = concat!("sk-", "proj-WorkspaceMcpSecret1234567890abcdef");

        // 1. Register hierarchical agents + detect ownership conflict.
        let root_reg = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "register_agent",
                "agent_id": "coord-1",
                "role": "coordinator",
                "scope": "work",
                "conversation_id": "conv-ws",
                "worktree": "feat/workspace",
                "owned_paths": ["src/mcp_brain.rs"],
                "ttl_minutes": 120
            }),
        );
        assert_eq!(root_reg["structuredContent"]["action"], "register_agent");
        assert_eq!(root_reg["structuredContent"]["agent"]["agent_id"], "coord-1");
        assert_eq!(
            root_reg["structuredContent"]["ownership_conflicts"]
                .as_array()
                .unwrap()
                .len(),
            0
        );

        let child_reg = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "register_agent",
                "agent_id": "sub-mcp",
                "parent_agent_id": "coord-1",
                "role": "mcp-wirer",
                "scope": "work",
                "conversation_id": "conv-ws",
                "owned_paths": ["src/mcp_brain.rs"]
            }),
        );
        assert_eq!(child_reg["structuredContent"]["agent"]["depth"], 1);
        assert_eq!(
            child_reg["structuredContent"]["ownership_conflicts"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // Register a separate personal-scope agent to test guest isolation later.
        call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "register_agent",
                "agent_id": "personal-agent",
                "role": "private-helper",
                "scope": "personal",
                "conversation_id": "conv-priv"
            }),
        );

        let tree_res = call_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({
                "action": "agent_tree",
                "scope": "work",
                "conversation_id": "conv-ws"
            }),
        );
        assert_eq!(tree_res["structuredContent"]["action"], "agent_tree");
        assert_eq!(tree_res["structuredContent"]["active_agents_count"], 2);
        assert_eq!(tree_res["structuredContent"]["total_agents_count"], 2);
        assert_eq!(
            tree_res["structuredContent"]["agent_tree"][0]["children"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        // 2. Task stack: start (string steps) -> checkpoint (object steps) -> interrupt -> drift -> resume -> complete (auto_pullback).
        let started = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "task_start",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "title": "Wire MCP workspace actions",
                "goal": "Expose agent tree, temp memory, and interruptible task stack via blackboard MCP tools",
                "steps": ["Update inputSchema", "Implement handlers", "Run clippy"],
                "priority": "high"
            }),
        );
        let main_task_id = started["structuredContent"]["task"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        assert_eq!(
            started["structuredContent"]["task"]["steps"]
                .as_array()
                .unwrap()
                .len(),
            3
        );

        // Write temp memories tied to main task (with secret redaction check).
        let tmp_sub = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "temp_write",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "sub-mcp",
                "task_id": &main_task_id,
                "kind": "observation",
                "visibility": "subtree",
                "title": "Schema invariant",
                "content": format!("Must keep 50 brain tools; never leak {fake_secret}"),
                "tags": ["mcp", "schema"],
                "ttl_minutes": 60
            }),
        );
        let tmp_sub_id = tmp_sub["structuredContent"]["item"]["id"]
            .as_str()
            .unwrap()
            .to_string();
        let tmp_text = tmp_sub["content"][0]["text"].as_str().unwrap();
        assert!(!tmp_text.contains(fake_secret));
        assert!(tmp_text.contains("[REDACTED]"));

        let tmp_priv = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "temp_write",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "sub-mcp",
                "kind": "scratch",
                "visibility": "private",
                "title": "Private scratch",
                "content": "Only sub-mcp should see this"
            }),
        );
        let tmp_priv_id = tmp_priv["structuredContent"]["item"]["id"]
            .as_str()
            .unwrap()
            .to_string();

        // Parent coordinator (coord-1) sees its subagent's subtree + private items,
        // while an unrelated peer agent sees neither.
        let coord_temp = call_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({
                "action": "temp_read",
                "scope": "work",
                "conversation_id": "conv-ws",
                "requester_agent_id": "coord-1"
            }),
        );
        assert_eq!(coord_temp["structuredContent"]["count"], 2);
        let peer_temp = call_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({
                "action": "temp_read",
                "scope": "work",
                "conversation_id": "conv-ws",
                "requester_agent_id": "unrelated-peer"
            }),
        );
        assert_eq!(peer_temp["structuredContent"]["count"], 0);

        // Checkpoint with object steps.
        let cp = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "task_checkpoint",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "task_id": &main_task_id,
                "checkpoint_summary": "Finished schema edits; wiring handlers next",
                "steps": [
                    { "title": "Update inputSchema", "status": "done", "owner_agent_id": "sub-mcp" },
                    { "title": "Implement handlers", "status": "in_progress", "note": "5 actions left" },
                    { "title": "Run clippy", "status": "pending" }
                ],
                "pin_temp_memory_ids": [&tmp_sub_id],
                "attach_subagent_ids": ["sub-mcp"]
            }),
        );
        assert_eq!(cp["structuredContent"]["task"]["steps"][0]["status"], "done");
        assert_eq!(
            cp["structuredContent"]["task"]["steps"][1]["status"],
            "in_progress"
        );

        // Interrupt main task with urgent side-quest.
        let interrupted = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "task_interrupt",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "new_title": "Investigate CI timeout",
                "new_goal": "Check why GitHub Actions build stalled on ubuntu runner",
                "new_steps": ["Inspect workflow logs", { "title": "Retry job", "status": "pending" }],
                "priority": "urgent",
                "checkpoint_summary": "Paused before running clippy",
                "interrupt_reason": "User asked about CI failure mid-task"
            }),
        );
        assert_eq!(interrupted["structuredContent"]["stack_depth"], 2);
        assert_eq!(
            interrupted["structuredContent"]["suspended_task"]["id"],
            main_task_id
        );

        // Check task_status + bilingual drift detection (Thai return signal).
        let stack = call_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({
                "action": "task_status",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1"
            }),
        );
        assert_eq!(
            stack["structuredContent"]["active_task"]["title"],
            "Investigate CI timeout"
        );
        assert_eq!(
            stack["structuredContent"]["suspended_stack"]
                .as_array()
                .unwrap()
                .len(),
            1
        );

        let drift_th = call_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({
                "action": "check_drift",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "message": "โอเค กลับไปเรื่องเดิมทำ MCP workspace ต่อเลย",
                "lang": "th"
            }),
        );
        assert_eq!(drift_th["structuredContent"]["drift_level"], "return_signal");
        assert_eq!(
            drift_th["structuredContent"]["recommended_action"],
            "pullback_to_suspended"
        );
        assert_eq!(
            drift_th["structuredContent"]["matched_suspended_task_id"],
            main_task_id
        );

        // Complete side-quest -> auto_pullback resumes main task!
        let completed = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "task_complete",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "completion_summary": "CI runner recovered after retry",
                "auto_pullback": true,
                "clear_task_temp_memory": true
            }),
        );
        assert_eq!(
            completed["structuredContent"]["pullback"]["resumed_task"]["id"],
            main_task_id
        );

        // Start another side-quest and explicitly test task_resume.
        call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "task_interrupt",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "new_title": "Quick doc question",
                "new_goal": "Answer user question about config path"
            }),
        );
        let resumed = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "task_resume",
                "scope": "work",
                "conversation_id": "conv-ws",
                "agent_id": "coord-1",
                "task_id": &main_task_id,
                "current_checkpoint_summary": "Answered config path question"
            }),
        );
        assert_eq!(resumed["structuredContent"]["resumed_task"]["id"], main_task_id);

        // 3. Temp promote + temp clear + complete_agent with transfer.
        let promoted = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "temp_promote",
                "temp_id": &tmp_sub_id,
                "namespace": "work",
                "memory_kind": "decision",
                "pinned": true,
                "importance": 0.9
            }),
        );
        assert!(
            promoted["structuredContent"]["memory_id"]
                .as_str()
                .is_some_and(|id| !id.is_empty())
        );

        let cleared = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "temp_clear",
                "scope": "work",
                "temp_id": &tmp_priv_id
            }),
        );
        assert_eq!(cleared["structuredContent"]["removed_count"], 1);

        let completed_agent = call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "action": "complete_agent",
                "agent_id": "sub-mcp",
                "scope": "work",
                "handoff_summary": "Wired all MCP workspace actions cleanly",
                "status": "completed",
                "transfer_temp_to_parent": true
            }),
        );
        assert_eq!(
            completed_agent["structuredContent"]["agent"]["status"],
            "completed"
        );

        // 4. Workspace status overview + fail-closed guest RO & RW scoping + secret redaction.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-ws-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-ws-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        // ReadOnly guest blocked on workspace mutations.
        assert_eq!(
            call_scoped_err(
                &paths,
                "panyaforge_blackboard_post",
                json!({ "action": "register_agent", "agent_id": "bad-ro", "scope": "work" }),
                &guest_ro,
            ),
            "forbidden: read-only guest token cannot modify brain data"
        );
        // ReadOnly guest allowed on workspace_status and strictly sees only "work" (not "personal").
        let ro_ws = call_scoped_ok(
            &paths,
            "panyaforge_blackboard_read",
            json!({ "action": "workspace_status" }),
            &guest_ro,
        );
        assert_eq!(ro_ws["structuredContent"]["action"], "workspace_status");
        let ro_ws_text = ro_ws["content"][0]["text"].as_str().unwrap();
        assert!(!ro_ws_text.contains("personal-agent"));

        // ReadWrite guest blocked from mutating "personal" scope.
        assert!(
            call_scoped_err(
                &paths,
                "panyaforge_blackboard_post",
                json!({
                    "action": "temp_write",
                    "scope": "personal",
                    "title": "Blocked",
                    "content": "Should not write to personal"
                }),
                &guest_rw,
            )
            .contains("forbidden")
        );

        // Unknown action with secret gets redacted.
        let bad_action_err = call_err(
            &paths,
            "panyaforge_blackboard_post",
            json!({ "action": fake_secret }),
        );
        assert!(!bad_action_err.contains(fake_secret));
        assert!(bad_action_err.contains("[REDACTED]"));
    }

    #[test]
    fn test_phase25_watch_sync_mcp_tool_and_guest_rejection() {
        let dir = tempdir().unwrap();
        let store_root = dir.path().join("store");
        let vault_dir = dir.path().join("live_vault");
        fs::create_dir_all(&vault_dir).unwrap();

        let note_path = vault_dir.join("architecture.md");
        fs::write(
            &note_path,
            "# Live Vault Sync\n\nPanyaForge incrementally patches Hybrid RAG and GraphRAG.\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_root);

        // 1. Both ReadOnly and ReadWrite guests are strictly rejected (admin-only tool).
        let guest_ro = AuthContext::Guest {
            token_id: "tok-ws-ro".to_string(),
            label: "vault-ro".to_string(),
            scopes: vec!["live-vault".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-ws-rw".to_string(),
            label: "vault-rw".to_string(),
            scopes: vec!["live-vault".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        for guest in [&guest_ro, &guest_rw] {
            let err = call_scoped_err(
                &paths,
                "panyaforge_brain_watch_sync",
                json!({ "paths": [vault_dir.to_string_lossy()] }),
                guest,
            );
            assert_eq!(
                err,
                "forbidden: admin-only tool cannot be called with a guest token"
            );
        }

        // 2. NUL byte and type validation.
        assert!(call_err(
            &paths,
            "panyaforge_brain_watch_sync",
            json!({ "paths": ["/tmp/bad\0vault"] }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_watch_sync",
            json!({ "namespace": "bad\0ns" }),
        )
        .contains("NUL"));

        // 3. Initial local incremental sync with save_config = true persists watch_config.json.
        let vault_str = vault_dir.to_string_lossy().to_string();
        let first = call_ok(
            &paths,
            "panyaforge_brain_watch_sync",
            json!({
                "paths": [&vault_str],
                "namespace": "live-vault",
                "redact_pii": true,
                "auto_patch_graph": true,
                "auto_patch_rag": true,
                "save_config": true
            }),
        );
        assert_eq!(first["structuredContent"]["saved_config"], true);
        assert_eq!(
            first["structuredContent"]["report"]["delta"]["added"]
                .as_array()
                .map_or(0, Vec::len),
            1
        );
        assert!(
            first["structuredContent"]["report"]["docs_updated"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );

        let saved_cfg = crate::brain::load_watch_config(&paths).unwrap();
        assert_eq!(saved_cfg.namespace, "live-vault");
        assert_eq!(saved_cfg.paths, vec![vault_str]);

        // 4. Subsequent sync with {} reuses saved watch_config.json and reports 0 changes.
        let second = call_ok(&paths, "panyaforge_brain_watch_sync", json!({}));
        assert_eq!(second["structuredContent"]["saved_config"], false);
        assert_eq!(second["structuredContent"]["report"]["docs_updated"], 0);
        assert_eq!(second["structuredContent"]["report"]["docs_removed"], 0);
        assert_eq!(
            second["structuredContent"]["report"]["delta"]["unchanged"],
            1
        );

        // 5. Modifying the note triggers an incremental delta patch.
        fs::write(
            &note_path,
            "# Live Vault Sync\n\n\
             PanyaForge incrementally patches Hybrid RAG and GraphRAG.\n\n\
             ## Incremental Delta Update\n\
             Added BlackboardEntry coordination across Claude Code, Codex, and Cursor.\n",
        )
        .unwrap();

        let third = call_ok(&paths, "panyaforge_brain_watch_sync", json!({}));
        assert_eq!(
            third["structuredContent"]["report"]["delta"]["modified"]
                .as_array()
                .map_or(0, Vec::len),
            1
        );
        assert_eq!(third["structuredContent"]["report"]["docs_updated"], 1);
        assert!(
            third["structuredContent"]["report"]["rag_chunks_synced"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
    }

    #[test]
    fn test_phase26_graph_time_travel_mcp_tool() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed scoped memories in "work" and "personal", then build the Knowledge Graph.
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Primary DB Architecture",
                "content": "PanyaForge uses PostgreSQL for analytics storage and Qdrant for embeddings.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Diary Note",
                "content": "PrivateHomeSecretEntity uses SQLite for personal budget notes.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );
        call_ok(&paths, "panyaforge_graph_build", json!({}));

        // 1. Default action ("query") with as_of, mode, top_k, and namespace.
        let query_res = call_ok(
            &paths,
            "panyaforge_graph_time_travel",
            json!({
                "query": "PanyaForge PostgreSQL",
                "as_of": "2099-01-01",
                "mode": "hybrid",
                "namespace": "work",
                "top_k": 5
            }),
        );
        assert_eq!(query_res["structuredContent"]["action"], "query");
        assert_eq!(query_res["structuredContent"]["as_of"], "2099-01-01");
        assert_eq!(query_res["structuredContent"]["namespace"], "work");
        assert!(query_res["structuredContent"]["result"].is_object());

        // 2. Contradictions report action.
        let contradictions_res = call_ok(
            &paths,
            "panyaforge_graph_time_travel",
            json!({
                "action": "contradictions",
                "namespace": "work"
            }),
        );
        assert_eq!(
            contradictions_res["structuredContent"]["action"],
            "contradictions"
        );
        assert!(
            contradictions_res["structuredContent"]["report"]["contradictions"].is_array()
        );

        // 3. Diff action between two timestamps.
        let diff_res = call_ok(
            &paths,
            "panyaforge_graph_time_travel",
            json!({
                "action": "diff",
                "diff_from": "2020-01-01T00:00:00Z",
                "diff_to": "2099-01-01T00:00:00Z",
                "namespace": "work"
            }),
        );
        assert_eq!(diff_res["structuredContent"]["action"], "diff");
        assert_eq!(
            diff_res["structuredContent"]["diff"]["from_iso"],
            "2020-01-01T00:00:00Z"
        );
        assert_eq!(
            diff_res["structuredContent"]["diff"]["to_iso"],
            "2099-01-01T00:00:00Z"
        );

        // 4. Validation, NUL bytes, max lengths, and error secret redaction.
        assert!(call_err(&paths, "panyaforge_graph_time_travel", json!({})).contains("query"));
        assert!(call_err(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "action": "diff", "diff_from": "2020-01-01" }),
        )
        .contains("diff_to"));
        assert!(call_err(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "query": "bad\0query" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "query": "ok", "as_of": "2026\0-01" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "action": "contradictions", "namespace": "a".repeat(MAX_PHASE26_SCOPE_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "query": "ok", "as_of": "2".repeat(MAX_TIME_TRAVEL_TIMESTAMP_CHARS + 1) }),
        )
        .contains("maximum length"));

        let fake_secret = concat!("sk-", "proj-Phase26TimeTravelSecret1234567890abcd");
        let bad_action_err = call_err(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action_err.contains(fake_secret),
            "error must redact secrets: {bad_action_err}"
        );

        // 5. Strict scoped guest auth: ReadOnly and ReadWrite guests allowed within allowed_scopes
        //    and rejected when explicitly requesting an out-of-scope namespace.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-tt-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-tt-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let scoped_q = call_scoped_ok(
                &paths,
                "panyaforge_graph_time_travel",
                json!({ "action": "query", "query": "PostgreSQL", "namespace": "work" }),
                guest,
            );
            let text = scoped_q["content"][0]["text"].as_str().unwrap();
            assert!(!text.contains("PrivateHomeSecretEntity"));

            let scoped_c = call_scoped_ok(
                &paths,
                "panyaforge_graph_time_travel",
                json!({ "action": "contradictions" }),
                guest,
            );
            assert_eq!(scoped_c["structuredContent"]["action"], "contradictions");
            assert!(!scoped_c["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivateHomeSecretEntity"));

            let scoped_d = call_scoped_ok(
                &paths,
                "panyaforge_graph_time_travel",
                json!({
                    "action": "diff",
                    "diff_from": "2020-01-01",
                    "diff_to": "2099-01-01"
                }),
                guest,
            );
            assert_eq!(scoped_d["structuredContent"]["action"], "diff");

            // Explicit out-of-scope namespace must be rejected across all actions.
            for args in [
                json!({ "action": "query", "query": "SQLite", "namespace": "personal" }),
                json!({ "action": "contradictions", "namespace": "personal" }),
                json!({
                    "action": "diff",
                    "diff_from": "2020-01-01",
                    "diff_to": "2099-01-01",
                    "namespace": "personal"
                }),
            ] {
                let err = call_scoped_err(&paths, "panyaforge_graph_time_travel", args, guest);
                assert!(
                    err.contains("forbidden"),
                    "expected forbidden scope error, got: {err}"
                );
            }
        }
    }

    #[test]
    fn test_phase26_brain_consolidate_mcp_tool_and_guest_block() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed two related bug-fix memories in "ops" so clustering forms a card.
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Fix Postgres Pool Exhaustion",
                "content": "Postgres connection pool exhaustion during deploy fixed by setting max_connections=16 and idle_timeout=30s.",
                "kind": "bug_fix",
                "namespace": "ops"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Fix Postgres Pool Failover Timeout",
                "content": "Postgres connection pool timeout during replica failover fixed by enabling pool health checks and retry backoff.",
                "kind": "bug_fix",
                "namespace": "ops"
            }),
        );

        // 1. Admin-only: BOTH ReadOnly and ReadWrite guests are strictly blocked.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-cons-ro".to_string(),
            label: "ops-ro".to_string(),
            scopes: vec!["ops".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-cons-rw".to_string(),
            label: "ops-rw".to_string(),
            scopes: vec!["ops".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        for guest in [&guest_ro, &guest_rw] {
            let err = call_scoped_err(
                &paths,
                "panyaforge_brain_consolidate",
                json!({ "scope": "ops", "commit": false }),
                guest,
            );
            assert_eq!(
                err,
                "forbidden: admin-only tool cannot be called with a guest token"
            );
        }

        // 2. NUL byte, length, and type validation.
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "scope": "ops\0bad" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "scope": "s".repeat(MAX_PHASE26_SCOPE_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "commit": "yes" }),
        )
        .contains("boolean"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "min_cluster_size": -1 }),
        )
        .contains("non-negative integer"));

        // 3. Dry-run by default (commit omitted / false): clusters detected, nothing committed.
        let dry = call_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "scope": "ops",
                "min_cluster_size": 2,
                "min_similarity": 0.15
            }),
        );
        assert_eq!(dry["structuredContent"]["dry_run"], true);
        assert_eq!(dry["structuredContent"]["total_active_memories"], 2);
        assert_eq!(dry["structuredContent"]["cards_created"], 0);
        assert!(
            dry["structuredContent"]["clusters_found"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );

        // 4. Commit mode persists consolidated knowledge cards.
        let committed = call_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "scope": "ops",
                "commit": true,
                "min_cluster_size": 2,
                "min_similarity": 0.15,
                "supersede_fragments": true
            }),
        );
        assert_eq!(committed["structuredContent"]["dry_run"], false);
        assert!(
            committed["structuredContent"]["cards_created"]
                .as_u64()
                .unwrap_or(0)
                >= 1
        );
        let cards = committed["structuredContent"]["cards"]
            .as_array()
            .expect("cards must be array");
        assert!(cards
            .iter()
            .any(|c| c["committed_memory_id"].as_str().is_some_and(|s| !s.is_empty())));
    }

    #[test]
    fn test_phase26_brain_skills_mcp_tool_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed procedural/bug_fix memories in "ops" and "personal".
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Deploy Rollback Playbook",
                "content": "Step 1: Verify health endpoint. Step 2: Run rollback migration. Pitfall: never skip connection drain.",
                "kind": "procedural",
                "namespace": "ops",
                "tags": ["deploy", "rollback"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Fix Deploy Health Check Timeout",
                "content": "Fixed deploy rollback timeout by draining traffic before restarting workers. Avoid restarting without drain.",
                "kind": "bug_fix",
                "namespace": "ops",
                "tags": ["deploy", "rollback"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Backup Procedure",
                "content": "SecretPersonalRunbookXYZ: Step 1: Mount home NAS drive. Step 2: Run rsync backup.",
                "kind": "procedural",
                "namespace": "personal",
                "tags": ["backup"]
            }),
        );

        // 1. Validation: NUL bytes, length, and bad types.
        assert!(call_err(
            &paths,
            "panyaforge_brain_skills",
            json!({ "scope": "ops\0bad" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_skills",
            json!({ "scope": "x".repeat(MAX_PHASE26_SCOPE_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_skills",
            json!({ "save": "true" }),
        )
        .contains("boolean"));

        // 2. Local admin can mine and save skills to disk.
        let saved = call_ok(
            &paths,
            "panyaforge_brain_skills",
            json!({ "scope": "ops", "save": true }),
        );
        assert_eq!(saved["structuredContent"]["saved"], true);
        let saved_path = saved["structuredContent"]["saved_path"]
            .as_str()
            .expect("saved_path must be string");
        assert!(
            Path::new(saved_path).exists(),
            "skills.json must be persisted at {saved_path}"
        );
        let ops_skills = saved["structuredContent"]["skills"]
            .as_array()
            .expect("skills must be array");
        assert!(!ops_skills.is_empty(), "expected at least 1 mined ops skill");
        assert!(ops_skills.iter().all(|s| s["scope"] == "ops"));

        // 3. Guest scoping: ReadOnly & ReadWrite guests can read within allowed_scopes,
        //    never see out-of-scope skills, and are rejected on save:true or out-of-scope scope.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-sk-ro".to_string(),
            label: "ops-ro".to_string(),
            scopes: vec!["ops".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-sk-rw".to_string(),
            label: "ops-rw".to_string(),
            scopes: vec!["ops".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let ok_default = call_scoped_ok(&paths, "panyaforge_brain_skills", json!({}), guest);
            assert_eq!(ok_default["structuredContent"]["saved"], false);
            assert!(ok_default["structuredContent"]["saved_path"].is_null());
            let text = ok_default["content"][0]["text"].as_str().unwrap();
            assert!(!text.contains("SecretPersonalRunbookXYZ"));
            let arr = ok_default["structuredContent"]["skills"]
                .as_array()
                .expect("skills must be array");
            assert!(arr.iter().all(|s| s["scope"] == "ops"));

            let ok_explicit = call_scoped_ok(
                &paths,
                "panyaforge_brain_skills",
                json!({ "scope": "ops" }),
                guest,
            );
            assert!(
                ok_explicit["structuredContent"]["count"]
                    .as_u64()
                    .unwrap_or(0)
                    >= 1
            );

            // save: true is strictly rejected for guests.
            let save_err = call_scoped_err(
                &paths,
                "panyaforge_brain_skills",
                json!({ "scope": "ops", "save": true }),
                guest,
            );
            assert!(
                save_err.contains("forbidden"),
                "expected forbidden error for guest save:true, got: {save_err}"
            );

            // Out-of-scope explicit scope is strictly rejected for guests.
            let scope_err = call_scoped_err(
                &paths,
                "panyaforge_brain_skills",
                json!({ "scope": "personal" }),
                guest,
            );
            assert!(
                scope_err.contains("forbidden"),
                "expected forbidden error for out-of-scope guest read, got: {scope_err}"
            );
        }
    }

    #[test]
    fn test_phase27_rag_agentic_mcp_tool_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed multi-hop related memories in "work" and a confidential memory in "personal".
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "PanyaForge Storage Architecture",
                "content": "PanyaForge uses PostgreSQL with pgvector HNSW indexing and BM25F lexical fusion for hybrid retrieval.",
                "kind": "project_fact",
                "namespace": "work",
                "tags": ["rag", "postgres"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "MaxSim Late-Interaction Reranking",
                "content": "PostgreSQL hybrid candidates are reranked using ColBERT MaxSim token late-interaction scoring for precision.",
                "kind": "decision",
                "namespace": "work",
                "tags": ["rag", "maxsim"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Secret Note",
                "content": "PrivatePersonalAgenticToken991: Personal home finance notes stored on encrypted SSD.",
                "kind": "semantic",
                "namespace": "personal",
                "tags": ["private"]
            }),
        );
        call_ok(&paths, "panyaforge_rag_index", json!({}));
        call_ok(
            &paths,
            "panyaforge_raptor_query",
            json!({ "action": "build" }),
        );

        // 1. Local/admin invocation with explicit parameters.
        let res = call_ok(
            &paths,
            "panyaforge_rag_agentic",
            json!({
                "query": "How does PanyaForge combine PostgreSQL hybrid retrieval and MaxSim reranking?",
                "top_k": 4,
                "max_hops": 2,
                "namespace": "work",
                "max_context_tokens": 1024,
                "use_maxsim_rerank": true,
                "use_raptor_context": true
            }),
        );
        let sc = &res["structuredContent"];
        assert!(sc["query"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(sc["sub_queries"].is_array());
        assert!(sc["hops"].is_array());
        assert!(sc["bridge_terms"].is_array());
        assert!(sc["raptor_summaries"].is_array());
        assert!(sc["hits"].as_array().is_some_and(|h| !h.is_empty()));
        assert!(sc.get("packed_context").is_some());
        assert!(sc["confidence"].is_number());
        assert!(sc["elapsed_ms"].is_u64());
        assert!(!res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalAgenticToken991"));

        // 2. Local invocation with optional booleans disabled and default parameters.
        let minimal = call_ok(
            &paths,
            "panyaforge_rag_agentic",
            json!({
                "query": "PostgreSQL MaxSim",
                "use_maxsim_rerank": false,
                "use_raptor_context": false
            }),
        );
        assert!(minimal["structuredContent"]["hits"].is_array());

        // 3. Validation: missing/blank query, NUL bytes, max lengths, bad types, and secret redaction.
        assert!(call_err(&paths, "panyaforge_rag_agentic", json!({})).contains("query"));
        assert!(
            call_err(&paths, "panyaforge_rag_agentic", json!({ "query": "   " })).contains("query")
        );
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "bad\0query" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "namespace": "work\0" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "q".repeat(MAX_PHASE27_QUERY_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "namespace": "n".repeat(MAX_PHASE27_NAMESPACE_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "top_k": -1 }),
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "max_hops": "2" }),
        )
        .contains("integer"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "max_context_tokens": -64 }),
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "use_maxsim_rerank": "true" }),
        )
        .contains("boolean"));
        assert!(call_err(
            &paths,
            "panyaforge_rag_agentic",
            json!({ "query": "ok", "use_raptor_context": 1 }),
        )
        .contains("boolean"));

        // 4. Scoped guest auth: ReadOnly and ReadWrite guests allowed within allowed_scopes,
        //    never leak personal chunks, and reject explicit out-of-scope namespaces.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-agentic-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-agentic-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let scoped_default = call_scoped_ok(
                &paths,
                "panyaforge_rag_agentic",
                json!({ "query": "PrivatePersonalAgenticToken991 PostgreSQL" }),
                guest,
            );
            let sc = &scoped_default["structuredContent"];
            let hits_json = serde_json::to_string(&sc["hits"]).unwrap();
            assert!(!hits_json.contains("PrivatePersonalAgenticToken991"));
            assert!(!sc["packed_context"]["text"]
                .as_str()
                .unwrap_or("")
                .contains("PrivatePersonalAgenticToken991"));

            let scoped_explicit = call_scoped_ok(
                &paths,
                "panyaforge_rag_agentic",
                json!({ "query": "PostgreSQL MaxSim", "namespace": "work" }),
                guest,
            );
            assert!(!scoped_explicit["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivatePersonalAgenticToken991"));

            let cross_err = call_scoped_err(
                &paths,
                "panyaforge_rag_agentic",
                json!({ "query": "finance", "namespace": "personal" }),
                guest,
            );
            assert!(
                cross_err.contains("forbidden"),
                "expected forbidden scope error, got: {cross_err}"
            );

            let fake_secret = concat!("sk-", "proj-Phase27AgenticSecret1234567890abcd");
            let secret_err = call_scoped_err(
                &paths,
                "panyaforge_rag_agentic",
                json!({ "query": "test", "namespace": fake_secret }),
                guest,
            );
            assert!(
                !secret_err.contains(fake_secret),
                "error must redact secrets: {secret_err}"
            );
        }
    }

    #[test]
    fn test_phase27_raptor_query_mcp_tool_and_guest_build_block() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed thematic notes in "work" and a confidential note in "personal".
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Rust Service Deployment Guide",
                "content": "Deploy PanyaForge Rust binaries behind TLS reverse proxy with structured telemetry and zero-downtime restarts.",
                "kind": "project_fact",
                "namespace": "work",
                "tags": ["deploy", "rust"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Observability & Metrics Architecture",
                "content": "Rust deployment pipeline emits OpenTelemetry traces and latency histograms for retrieval observability.",
                "kind": "project_fact",
                "namespace": "work",
                "tags": ["observability", "rust"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Tax Vault",
                "content": "PrivatePersonalRaptorVault882: Personal tax filing archive and family budget records.",
                "kind": "semantic",
                "namespace": "personal",
                "tags": ["private"]
            }),
        );

        // 1. Admin/local action="build" builds and persists the hierarchical RAPTOR pyramid.
        let built = call_ok(
            &paths,
            "panyaforge_raptor_query",
            json!({ "action": "build" }),
        );
        let built_sc = &built["structuredContent"];
        assert_eq!(built_sc["action"], "build");
        assert!(built_sc.get("version").is_some());
        assert!(built_sc["built_at"].as_str().is_some_and(|s| !s.is_empty()));
        assert!(
            built_sc["total_chunks_covered"].as_u64().unwrap_or(0) >= 3,
            "expected at least 3 chunks covered in RAPTOR build: {built_sc}"
        );
        assert!(
            built_sc["level1_count"].as_u64().unwrap_or(0) >= 1,
            "expected at least 1 Level-1 summary node: {built_sc}"
        );
        assert!(built_sc.get("level2_count").is_some());
        assert!(built_sc["nodes"].is_array());

        // 2. Admin/local default action ("query") retrieves thematic summaries cleanly.
        let queried = call_ok(
            &paths,
            "panyaforge_raptor_query",
            json!({
                "query": "Rust deployment and observability architecture",
                "top_k": 5,
                "namespace": "work"
            }),
        );
        let q_sc = &queried["structuredContent"];
        assert_eq!(q_sc["action"], "query");
        assert_eq!(q_sc["namespace"], "work");
        assert_eq!(q_sc["top_k"], 5);
        assert!(q_sc["hits"].is_array());
        assert!(q_sc["summary_context"].is_string());
        assert!(q_sc["total_nodes_searched"].is_u64());
        assert!(q_sc["elapsed_ms"].is_u64());
        assert!(!queried["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalRaptorVault882"));

        // 3. Validation: missing/blank query, NUL bytes, max lengths, bad types, secret redaction.
        assert!(call_err(&paths, "panyaforge_raptor_query", json!({})).contains("query"));
        assert!(
            call_err(&paths, "panyaforge_raptor_query", json!({ "query": "  " })).contains("query")
        );
        assert!(call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "query": "bad\0query" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "query": "ok", "namespace": "work\0" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "action": "query\0" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "query": "q".repeat(MAX_PHASE27_QUERY_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "query": "ok", "namespace": "n".repeat(MAX_PHASE27_NAMESPACE_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "query": "ok", "top_k": -1 }),
        )
        .contains("non-negative integer"));

        let fake_secret = concat!("sk-", "proj-Phase27RaptorSecret1234567890abcd");
        let bad_action_err = call_err(
            &paths,
            "panyaforge_raptor_query",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action_err.contains(fake_secret),
            "error must redact secrets: {bad_action_err}"
        );

        // 4. Scoped guest auth: action="build" blocked for ALL guests; action="query" allowed
        //    strictly within allowed_scopes and rejects out-of-scope namespaces.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-raptor-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-raptor-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let build_err = call_scoped_err(
                &paths,
                "panyaforge_raptor_query",
                json!({ "action": "build" }),
                guest,
            );
            assert_eq!(
                build_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );

            let scoped_q = call_scoped_ok(
                &paths,
                "panyaforge_raptor_query",
                json!({ "query": "PrivatePersonalRaptorVault882 Rust deployment" }),
                guest,
            );
            assert_eq!(scoped_q["structuredContent"]["action"], "query");
            let hits_json = serde_json::to_string(&scoped_q["structuredContent"]["hits"]).unwrap();
            assert!(!hits_json.contains("PrivatePersonalRaptorVault882"));
            assert!(!scoped_q["structuredContent"]["summary_context"]
                .as_str()
                .unwrap_or("")
                .contains("PrivatePersonalRaptorVault882"));

            let scoped_explicit = call_scoped_ok(
                &paths,
                "panyaforge_raptor_query",
                json!({
                    "action": "query",
                    "query": "Rust deployment",
                    "namespace": "work"
                }),
                guest,
            );
            assert_eq!(scoped_explicit["structuredContent"]["action"], "query");
            assert!(!scoped_explicit["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivatePersonalRaptorVault882"));

            let cross_err = call_scoped_err(
                &paths,
                "panyaforge_raptor_query",
                json!({
                    "action": "query",
                    "query": "tax vault",
                    "namespace": "personal"
                }),
                guest,
            );
            assert!(
                cross_err.contains("forbidden"),
                "expected forbidden scope error, got: {cross_err}"
            );
        }
    }

    #[test]
    fn test_phase28_code_impact_mcp_tool_and_guest_build_block() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let repo_dir = dir.path().join("sample_repo");
        fs::create_dir_all(repo_dir.join("src")).unwrap();
        fs::write(
            repo_dir.join("src/lib.rs"),
            "pub fn core_helper() -> i32 { 42 }\n\
             pub fn caller_fn() -> i32 { core_helper() }\n\
             pub fn orphan_dead_fn() -> i32 { 0 }\n\
             #[cfg(test)]\n\
             mod tests {\n\
                 use super::*;\n\
                 #[test]\n\
                 fn test_caller_fn() { assert_eq!(caller_fn(), 42); }\n\
             }\n",
        )
        .unwrap();
        let repo_dir_str = repo_dir.to_string_lossy().to_string();

        // 1. Orphans before build returns cleanly without failing or writing to disk.
        let empty_orphans = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "orphans" }),
        );
        let empty_sc = &empty_orphans["structuredContent"];
        assert_eq!(empty_sc["action"], "orphans");
        assert_eq!(empty_sc["indexed"], false);
        assert_eq!(empty_sc["count"], 0);
        assert_eq!(empty_sc["orphans"], json!([]));

        // 2. Admin/local action="build" scans repo_dir and persists the code impact index.
        let built = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "build",
                "repo_dir": repo_dir_str
            }),
        );
        let built_sc = &built["structuredContent"];
        assert_eq!(built_sc["action"], "build");
        assert_eq!(built_sc["repo_dir"], repo_dir_str);
        assert!(built_sc["index"].is_object());

        // 3. Default action ("blast_radius") computes pre-edit blast radius and clamps max_hops.
        let blast = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "target": "core_helper",
                "max_hops": 3
            }),
        );
        let blast_sc = &blast["structuredContent"];
        assert_eq!(blast_sc["action"], "blast_radius");
        assert_eq!(blast_sc["target"], "core_helper");
        assert_eq!(blast_sc["max_hops"], 3);
        assert!(blast_sc["report"].is_object());

        let clamped_high = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "blast_radius",
                "target": "core_helper",
                "max_hops": 99
            }),
        );
        assert_eq!(
            clamped_high["structuredContent"]["max_hops"],
            MAX_CODE_IMPACT_MAX_HOPS
        );

        let clamped_low = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "blast_radius",
                "target": "core_helper",
                "max_hops": 0
            }),
        );
        assert_eq!(
            clamped_low["structuredContent"]["max_hops"],
            MIN_CODE_IMPACT_MAX_HOPS
        );

        // 4. action="orphans" returns orphan symbols after build and clamps limit.
        let orphans = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "orphans",
                "limit": 25
            }),
        );
        let orphans_sc = &orphans["structuredContent"];
        assert_eq!(orphans_sc["action"], "orphans");
        assert_eq!(orphans_sc["indexed"], true);
        assert_eq!(orphans_sc["limit"], 25);
        let orphans_arr = orphans_sc["orphans"].as_array().unwrap();
        assert_eq!(
            orphans_sc["count"].as_u64(),
            u64::try_from(orphans_arr.len()).ok()
        );

        // 5. Validation: missing/blank target, NUL bytes, max lengths, path traversal, bad types, redaction.
        assert!(call_err(&paths, "panyaforge_code_impact", json!({})).contains("target"));
        assert!(
            call_err(&paths, "panyaforge_code_impact", json!({ "target": "   " }))
                .contains("target")
        );
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "target": "bad\0sym" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "build\0" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "build", "repo_dir": "/tmp/bad\0repo" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "build", "repo_dir": "../escape" }),
        )
        .contains(".."));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "build", "repo_dir": "src/../../escape" }),
        )
        .contains(".."));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "target": "t".repeat(MAX_PHASE28_TARGET_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "build",
                "repo_dir": "a".repeat(MAX_PHASE28_REPO_DIR_BYTES + 1)
            }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "target": "core_helper", "max_hops": -1 }),
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "target": "core_helper", "max_hops": "3" }),
        )
        .contains("integer"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "orphans", "limit": -5 }),
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "build", "repo_dir": 123 }),
        )
        .contains("string"));

        let fake_secret = concat!("sk-", "proj-Phase28CodeImpactSecret1234567890abcd");
        let bad_action_err = call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action_err.contains(fake_secret),
            "error must redact secrets: {bad_action_err}"
        );

        // 6. Auth: action="build" blocked for ALL guests; "blast_radius" and "orphans" are read-only safe.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-impact-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-impact-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let build_err = call_scoped_err(
                &paths,
                "panyaforge_code_impact",
                json!({ "action": "build" }),
                guest,
            );
            assert_eq!(
                build_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );

            let build_with_dir_err = call_scoped_err(
                &paths,
                "panyaforge_code_impact",
                json!({ "action": "build", "repo_dir": repo_dir_str }),
                guest,
            );
            assert_eq!(
                build_with_dir_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );

            let guest_blast = call_scoped_ok(
                &paths,
                "panyaforge_code_impact",
                json!({ "target": "core_helper", "max_hops": 2 }),
                guest,
            );
            assert_eq!(guest_blast["structuredContent"]["action"], "blast_radius");
            assert!(guest_blast["structuredContent"]["report"].is_object());

            let guest_orphans = call_scoped_ok(
                &paths,
                "panyaforge_code_impact",
                json!({ "action": "orphans", "limit": 10 }),
                guest,
            );
            assert_eq!(guest_orphans["structuredContent"]["action"], "orphans");
            assert_eq!(guest_orphans["structuredContent"]["indexed"], true);
            assert!(guest_orphans["structuredContent"]["orphans"].is_array());
        }
    }

    #[test]
    fn test_phase28_explain_why_mcp_tool_and_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed causal decision evidence in "work" and confidential records in "personal".
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "ADR: JSONL + Local Index over External DB",
                "content": "Problem: External database servers broke offline local CLI usage. Decision: Use append-only JSONL + local indexes instead of MongoDB. Rejected: MongoDB due to daemon overhead.",
                "kind": "decision",
                "namespace": "work",
                "tags": ["architecture", "storage"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Storage Benchmark Evidence",
                "content": "Local JSONL and hybrid index achieved sub-10ms offline recall with zero background daemon dependencies.",
                "kind": "project_fact",
                "namespace": "work",
                "tags": ["storage", "benchmark"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Estate Decision",
                "content": "PrivatePersonalWhySentinel774: Decided to store personal estate documents in an encrypted hardware safe.",
                "kind": "decision",
                "namespace": "personal",
                "tags": ["private"]
            }),
        );
        call_ok(&paths, "panyaforge_graph_build", json!({}));

        // 1. Local/admin invocation with explicit scope (English) and default scope (Thai).
        let en_res = call_ok(
            &paths,
            "panyaforge_explain_why",
            json!({
                "topic": "Why did we choose append-only JSONL instead of MongoDB?",
                "scope": "work"
            }),
        );
        assert!(en_res["structuredContent"].is_object());
        assert!(!en_res["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalWhySentinel774"));

        let th_res = call_ok(
            &paths,
            "panyaforge_explain_why",
            json!({
                "topic": "ทำไมถึงเลือกใช้ JSONL แทน MongoDB"
            }),
        );
        assert!(th_res["structuredContent"].is_object());

        // 2. Validation: missing/blank topic, NUL bytes, max lengths, bad types.
        assert!(call_err(&paths, "panyaforge_explain_why", json!({})).contains("topic"));
        assert!(
            call_err(&paths, "panyaforge_explain_why", json!({ "topic": "   " })).contains("topic")
        );
        assert!(call_err(
            &paths,
            "panyaforge_explain_why",
            json!({ "topic": "why\0jsonl" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_explain_why",
            json!({ "topic": "why jsonl", "scope": "work\0" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_explain_why",
            json!({ "topic": "q".repeat(MAX_PHASE28_TOPIC_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_explain_why",
            json!({
                "topic": "why jsonl",
                "scope": "s".repeat(MAX_PHASE28_SCOPE_CHARS + 1)
            }),
        )
        .contains("maximum length"));
        assert!(call_err(&paths, "panyaforge_explain_why", json!({ "topic": 123 }))
            .contains("string"));
        assert!(call_err(
            &paths,
            "panyaforge_explain_why",
            json!({ "topic": "why jsonl", "scope": [] }),
        )
        .contains("string"));

        // 3. Scoped guest auth: ReadOnly & ReadWrite guests allowed strictly within allowed_scopes,
        //    never leak personal decisions, reject out-of-scope explicit scope, and redact secrets.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-why-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-why-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let scoped_default = call_scoped_ok(
                &paths,
                "panyaforge_explain_why",
                json!({ "topic": "estate documents hardware safe JSONL MongoDB" }),
                guest,
            );
            assert!(scoped_default["structuredContent"].is_object());
            let default_text = scoped_default["content"][0]["text"].as_str().unwrap();
            assert!(!default_text.contains("PrivatePersonalWhySentinel774"));

            let scoped_explicit = call_scoped_ok(
                &paths,
                "panyaforge_explain_why",
                json!({ "topic": "JSONL storage decision", "scope": "work" }),
                guest,
            );
            assert!(scoped_explicit["structuredContent"].is_object());
            assert!(!scoped_explicit["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivatePersonalWhySentinel774"));

            let cross_err = call_scoped_err(
                &paths,
                "panyaforge_explain_why",
                json!({ "topic": "estate documents", "scope": "personal" }),
                guest,
            );
            assert!(
                cross_err.contains("forbidden"),
                "expected forbidden scope error, got: {cross_err}"
            );

            let fake_secret = concat!("sk-", "proj-Phase28ExplainWhySecret1234567890abcd");
            let secret_err = call_scoped_err(
                &paths,
                "panyaforge_explain_why",
                json!({ "topic": "test", "scope": fake_secret }),
                guest,
            );
            assert!(
                !secret_err.contains(fake_secret),
                "error must redact secrets: {secret_err}"
            );
        }
    }

    #[test]
    fn test_phase29_feedback_log_mcp_tool_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // 1. Listing on an empty store succeeds cleanly.
        let empty = call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": "list" }),
        );
        let empty_sc = &empty["structuredContent"];
        assert_eq!(empty_sc["action"], "list");
        assert_eq!(empty_sc["count"], 0);
        assert_eq!(empty_sc["events"], json!([]));

        // 2. Default action ("log") records feedback in "work" (with secret redaction) and "personal".
        let fake_secret = concat!("sk-", "proj-Phase29FeedbackSecret1234567890abcd");
        let logged_work = call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "user_correction",
                "query": "Which storage engine backs PanyaForge memory?",
                "namespace": "work",
                "expected_answer": "Append-only JSONL with local BM25 + vector hybrid index.",
                "bad_answer": "External MongoDB cluster.",
                "correct_chunk_ids": ["chunk-work-1"],
                "wrong_chunk_ids": ["chunk-wrong-9"],
                "top_score": 0.42,
                "agent_id": "claude-code",
                "note": format!("Corrected after leak check {fake_secret}")
            }),
        );
        let logged_work_sc = &logged_work["structuredContent"];
        assert_eq!(logged_work_sc["action"], "log");
        assert_eq!(logged_work_sc["logged"], true);
        assert!(logged_work_sc["event"].is_object());
        assert!(
            !logged_work["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains(fake_secret),
            "logged feedback output must redact secrets"
        );

        call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "action": "log",
                "kind": "low_confidence_miss",
                "query": "PrivatePersonalFeedbackSentinel901 tax vault location",
                "namespace": "personal",
                "top_score": 0.11,
                "note": "PrivatePersonalFeedbackSentinel901 private note"
            }),
        );

        // 3. Listing with namespace/kind filter and limit clamping.
        let listed_work = call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "action": "list",
                "namespace": "work",
                "kind": "user_correction",
                "limit": 999
            }),
        );
        let listed_sc = &listed_work["structuredContent"];
        assert_eq!(listed_sc["action"], "list");
        assert_eq!(listed_sc["namespace"], "work");
        assert_eq!(listed_sc["kind"], "user_correction");
        assert_eq!(listed_sc["limit"], MAX_FEEDBACK_LIST_LIMIT);
        assert_eq!(listed_sc["count"], 1);
        assert!(!listed_work["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalFeedbackSentinel901"));

        let clamped_low = call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": "list", "limit": 0 }),
        );
        assert_eq!(
            clamped_low["structuredContent"]["limit"],
            MIN_FEEDBACK_LIST_LIMIT
        );

        // 4. Validation errors and secret redaction.
        assert!(call_err(&paths, "panyaforge_feedback_log", json!({})).contains("kind"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "kind": "user_correction" }),
        )
        .contains("query"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "kind": "user_correction", "query": "   " }),
        )
        .contains("query"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "kind": "user_correction", "query": "bad\0query" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "user_correction",
                "query": "q".repeat(MAX_PHASE29_QUERY_CHARS + 1)
            }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "user_correction",
                "query": "ok",
                "namespace": "n".repeat(MAX_PHASE29_NAMESPACE_CHARS + 1)
            }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "user_correction",
                "query": "ok",
                "correct_chunk_ids": "not-an-array"
            }),
        )
        .contains("array"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "user_correction",
                "query": "ok",
                "top_score": "not-a-number"
            }),
        )
        .contains("number"));
        assert!(call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": "list", "limit": -5 }),
        )
        .contains("non-negative integer"));

        let bad_kind_err = call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "kind": fake_secret, "query": "test" }),
        );
        assert!(
            !bad_kind_err.contains(fake_secret),
            "bad kind error must redact secrets: {bad_kind_err}"
        );
        let bad_action_err = call_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action_err.contains(fake_secret),
            "bad action error must redact secrets: {bad_action_err}"
        );

        // 5. Guest auth & scope isolation.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-fb-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-fb-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        // ReadOnly guest cannot log feedback, but can list within allowed_scopes.
        let ro_log_err = call_scoped_err(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "positive_signal",
                "query": "work query",
                "namespace": "work"
            }),
            &guest_ro,
        );
        assert_eq!(
            ro_log_err,
            "forbidden: read-only guest token cannot modify brain data"
        );

        let ro_list = call_scoped_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": "list" }),
            &guest_ro,
        );
        assert_eq!(ro_list["structuredContent"]["count"], 1);
        assert!(!ro_list["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalFeedbackSentinel901"));

        let ro_cross_err = call_scoped_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": "list", "namespace": "personal" }),
            &guest_ro,
        );
        assert!(
            ro_cross_err.contains("forbidden"),
            "expected forbidden cross-scope list error, got: {ro_cross_err}"
        );

        // ReadWrite guest must specify an allowed namespace to log; out-of-scope or missing rejected.
        let rw_missing_ns_err = call_scoped_err(
            &paths,
            "panyaforge_feedback_log",
            json!({ "kind": "positive_signal", "query": "missing ns" }),
            &guest_rw,
        );
        assert!(
            rw_missing_ns_err.contains("forbidden"),
            "expected forbidden missing-namespace error, got: {rw_missing_ns_err}"
        );

        let rw_cross_log_err = call_scoped_err(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "positive_signal",
                "query": "cross scope",
                "namespace": "personal"
            }),
            &guest_rw,
        );
        assert!(
            rw_cross_log_err.contains("forbidden"),
            "expected forbidden cross-scope log error, got: {rw_cross_log_err}"
        );

        let rw_ok_log = call_scoped_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "positive_signal",
                "query": "How does hybrid RRF combine BM25 and vectors?",
                "namespace": "work",
                "top_score": 0.93,
                "agent_id": "guest-rw-agent"
            }),
            &guest_rw,
        );
        assert_eq!(rw_ok_log["structuredContent"]["logged"], true);

        let rw_list = call_scoped_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({ "action": "list", "namespace": "work" }),
            &guest_rw,
        );
        assert_eq!(rw_list["structuredContent"]["count"], 2);
        assert!(!rw_list["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalFeedbackSentinel901"));
    }

    #[test]
    fn test_phase29_flywheel_run_mcp_tool_and_guest_auth() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed memories in "work" and "personal", build RAG index, and log feedback in both scopes.
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Hybrid RAG Architecture",
                "content": "PanyaForge combines BM25 lexical search with dense vector embeddings using Reciprocal Rank Fusion.",
                "kind": "project_fact",
                "namespace": "work",
                "tags": ["rag", "hybrid"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Estate Ledger",
                "content": "PrivatePersonalFlywheelSentinel902: Private family vault key stored offline.",
                "kind": "semantic",
                "namespace": "personal",
                "tags": ["private"]
            }),
        );
        call_ok(&paths, "panyaforge_rag_index", json!({}));

        call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "user_correction",
                "query": "How does PanyaForge fuse BM25 and vector scores?",
                "namespace": "work",
                "expected_answer": "Using Reciprocal Rank Fusion over BM25 and dense vectors.",
                "bad_answer": "Using SQL LIKE queries.",
                "correct_chunk_ids": ["work-chunk-1"],
                "wrong_chunk_ids": ["wrong-chunk-1"],
                "top_score": 0.35
            }),
        );
        call_ok(
            &paths,
            "panyaforge_feedback_log",
            json!({
                "kind": "wrong_citation",
                "query": "PrivatePersonalFlywheelSentinel902 vault key?",
                "namespace": "personal",
                "expected_answer": "PrivatePersonalFlywheelSentinel902 offline hardware vault.",
                "bad_answer": "Cloud bucket.",
                "wrong_chunk_ids": ["wrong-personal-1"],
                "top_score": 0.20
            }),
        );

        // 1. Ledger before any cycle returns empty array cleanly.
        let empty_ledger = call_ok(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": "ledger" }),
        );
        assert_eq!(empty_ledger["structuredContent"]["action"], "ledger");
        assert_eq!(empty_ledger["structuredContent"]["count"], 0);
        assert_eq!(empty_ledger["structuredContent"]["entries"], json!([]));

        // 2. action="mine" (read-only default and dry_run override) works for local/master.
        let mined_ro = call_ok(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": "mine", "namespace": "work" }),
        );
        let mined_sc = &mined_ro["structuredContent"];
        assert_eq!(mined_sc["action"], "mine");
        assert_eq!(mined_sc["namespace"], "work");
        assert_eq!(mined_sc["write_datasets"], false);
        assert!(mined_sc["mined"].is_object());
        assert!(!mined_ro["content"][0]["text"]
            .as_str()
            .unwrap()
            .contains("PrivatePersonalFlywheelSentinel902"));

        let mined_dry = call_ok(
            &paths,
            "panyaforge_flywheel_run",
            json!({
                "action": "mine",
                "namespace": "work",
                "write_datasets": true,
                "dry_run": true
            }),
        );
        assert_eq!(mined_dry["structuredContent"]["write_datasets"], false);
        assert_eq!(mined_dry["structuredContent"]["dry_run"], true);

        // 3. Default action ("run") as local/master clamps parameters and runs cycle.
        let run_dry = call_ok(
            &paths,
            "panyaforge_flywheel_run",
            json!({
                "namespace": "work",
                "max_eval_cases": 999,
                "min_gain_threshold": -5.0,
                "write_datasets": false,
                "dry_run": true
            }),
        );
        let run_dry_sc = &run_dry["structuredContent"];
        assert_eq!(run_dry_sc["action"], "run");
        assert_eq!(run_dry_sc["max_eval_cases"], MAX_FLYWHEEL_EVAL_CASES);
        assert_eq!(
            run_dry_sc["min_gain_threshold"],
            json!(MIN_FLYWHEEL_MIN_GAIN)
        );
        assert_eq!(run_dry_sc["dry_run"], true);
        assert!(run_dry_sc["report"].is_object());

        let run_live = call_ok(
            &paths,
            "panyaforge_flywheel_run",
            json!({
                "action": "run",
                "namespace": "work",
                "max_eval_cases": 4,
                "write_datasets": false,
                "dry_run": false
            }),
        );
        assert_eq!(run_live["structuredContent"]["action"], "run");
        assert!(run_live["structuredContent"]["report"].is_object());

        let ledger = call_ok(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": "ledger", "limit": 999 }),
        );
        let ledger_sc = &ledger["structuredContent"];
        assert_eq!(ledger_sc["action"], "ledger");
        assert_eq!(ledger_sc["limit"], MAX_FLYWHEEL_LEDGER_LIMIT);
        let entries_arr = ledger_sc["entries"].as_array().unwrap();
        assert_eq!(
            ledger_sc["count"].as_u64(),
            u64::try_from(entries_arr.len()).ok()
        );

        // 4. Validation errors and secret redaction.
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "namespace": "bad\0ns" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "namespace": "n".repeat(MAX_PHASE29_NAMESPACE_CHARS + 1) }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "max_eval_cases": -1 }),
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "min_gain_threshold": "nope" }),
        )
        .contains("number"));
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": "mine", "write_datasets": "yes" }),
        )
        .contains("boolean"));
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": "mine", "dry_run": 1 }),
        )
        .contains("boolean"));
        assert!(call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": "ledger", "limit": -3 }),
        )
        .contains("non-negative integer"));

        let fake_secret = concat!("sk-", "proj-Phase29FlywheelSecret1234567890abcd");
        let bad_action_err = call_err(
            &paths,
            "panyaforge_flywheel_run",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action_err.contains(fake_secret),
            "bad flywheel action error must redact secrets: {bad_action_err}"
        );

        // 5. Guest auth & scope isolation for both ReadOnly and ReadWrite guests.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-fw-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-fw-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            // action="run" is ALWAYS master-only (even with dry_run=true).
            let run_err = call_scoped_err(
                &paths,
                "panyaforge_flywheel_run",
                json!({ "namespace": "work", "dry_run": true }),
                guest,
            );
            assert_eq!(
                run_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );

            // action="mine" with write_datasets=true && !dry_run is master-only.
            let mine_write_err = call_scoped_err(
                &paths,
                "panyaforge_flywheel_run",
                json!({
                    "action": "mine",
                    "namespace": "work",
                    "write_datasets": true,
                    "dry_run": false
                }),
                guest,
            );
            assert_eq!(
                mine_write_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );

            // action="mine" without write_datasets (or with dry_run=true) is ReadOnly+ scoped.
            let guest_mine = call_scoped_ok(
                &paths,
                "panyaforge_flywheel_run",
                json!({ "action": "mine" }),
                guest,
            );
            assert_eq!(guest_mine["structuredContent"]["action"], "mine");
            assert_eq!(guest_mine["structuredContent"]["write_datasets"], false);
            assert!(!guest_mine["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivatePersonalFlywheelSentinel902"));

            let guest_mine_dry = call_scoped_ok(
                &paths,
                "panyaforge_flywheel_run",
                json!({
                    "action": "mine",
                    "namespace": "work",
                    "write_datasets": true,
                    "dry_run": true
                }),
                guest,
            );
            assert_eq!(guest_mine_dry["structuredContent"]["write_datasets"], false);
            assert!(!guest_mine_dry["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivatePersonalFlywheelSentinel902"));

            // Out-of-scope namespace rejected on mine and ledger.
            let mine_cross_err = call_scoped_err(
                &paths,
                "panyaforge_flywheel_run",
                json!({ "action": "mine", "namespace": "personal" }),
                guest,
            );
            assert!(
                mine_cross_err.contains("forbidden"),
                "expected forbidden cross-scope mine error, got: {mine_cross_err}"
            );

            let guest_ledger = call_scoped_ok(
                &paths,
                "panyaforge_flywheel_run",
                json!({ "action": "ledger", "limit": 10 }),
                guest,
            );
            assert_eq!(guest_ledger["structuredContent"]["action"], "ledger");
            assert!(guest_ledger["structuredContent"]["entries"].is_array());
            assert!(!guest_ledger["content"][0]["text"]
                .as_str()
                .unwrap()
                .contains("PrivatePersonalFlywheelSentinel902"));

            let ledger_cross_err = call_scoped_err(
                &paths,
                "panyaforge_flywheel_run",
                json!({ "action": "ledger", "namespace": "personal" }),
                guest,
            );
            assert!(
                ledger_cross_err.contains("forbidden"),
                "expected forbidden cross-scope ledger error, got: {ledger_cross_err}"
            );
        }
    }

    #[test]
    fn test_phase30_run_benchmark_mcp_tool_and_guest_auth() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // 1. Default action ("latest") before any run returns has_report=false, report=null.
        let empty_latest = call_scoped_ok(
            &paths,
            "panyaforge_run_benchmark",
            json!({}),
            &AuthContext::Master,
        );
        let empty_sc = &empty_latest["structuredContent"];
        assert_eq!(empty_sc["action"], "latest");
        assert_eq!(empty_sc["has_report"], false);
        assert!(empty_sc["summary"].is_null());
        assert!(empty_sc["report"].is_null());

        // 2. Master run with save_report=false and top_k clamped to max (20).
        let unsaved_run = call_scoped_ok(
            &paths,
            "panyaforge_run_benchmark",
            json!({
                "action": "run",
                "top_k": 999,
                "save_report": false,
                "include_case_details": false
            }),
            &AuthContext::Master,
        );
        let unsaved_sc = &unsaved_run["structuredContent"];
        assert_eq!(unsaved_sc["action"], "run");
        assert_eq!(unsaved_sc["top_k"], 20);
        assert_eq!(unsaved_sc["save_report"], false);
        assert_eq!(unsaved_sc["include_case_details"], false);
        let unsaved_summary = unsaved_sc["summary"]
            .as_str()
            .expect("benchmark run must include summary line");
        assert!(
            unsaved_summary.contains("panyaforge_vs_hipporag_v2_gain=")
                && unsaved_summary.contains("panyaforge_vs_hipporag_v3_gain="),
            "benchmark run summary must include HippoRAG v2/v3 gains: {unsaved_summary}"
        );
        assert!(unsaved_sc["report"].is_object());

        let still_empty = call_scoped_ok(
            &paths,
            "panyaforge_run_benchmark",
            json!({ "action": "latest" }),
            &AuthContext::Master,
        );
        assert_eq!(still_empty["structuredContent"]["has_report"], false);
        assert!(still_empty["structuredContent"]["report"].is_null());

        // 3. Master run with save_report=true (default), top_k clamped to min (1), case details on.
        let saved_run = call_scoped_ok(
            &paths,
            "panyaforge_run_benchmark",
            json!({
                "action": "run",
                "top_k": 0,
                "include_case_details": true
            }),
            &AuthContext::Master,
        );
        let saved_sc = &saved_run["structuredContent"];
        assert_eq!(saved_sc["action"], "run");
        assert_eq!(saved_sc["top_k"], 1);
        assert_eq!(saved_sc["save_report"], true);
        assert_eq!(saved_sc["include_case_details"], true);
        assert!(saved_sc["report"].is_object());

        // 4. Master latest now returns has_report=true and the persisted report object.
        let master_latest = call_scoped_ok(
            &paths,
            "panyaforge_run_benchmark",
            json!({ "action": "latest" }),
            &AuthContext::Master,
        );
        let master_latest_sc = &master_latest["structuredContent"];
        assert_eq!(master_latest_sc["action"], "latest");
        assert_eq!(master_latest_sc["has_report"], true);
        let latest_summary = master_latest_sc["summary"]
            .as_str()
            .expect("benchmark latest must include summary line when report exists");
        assert!(
            latest_summary.contains("panyaforge_vs_hipporag_v2_gain=")
                && latest_summary.contains("panyaforge_vs_hipporag_v3_gain="),
            "benchmark latest summary must include HippoRAG v2/v3 gains: {latest_summary}"
        );
        assert!(master_latest_sc["report"].is_object());

        // 5. Validation & secret redaction.
        let fake_secret = concat!("sk-", "proj-Phase30BenchmarkSecret1234567890abcd");
        let bad_action_err = call_err(
            &paths,
            "panyaforge_run_benchmark",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action_err.contains(fake_secret),
            "bad benchmark action error must redact secrets: {bad_action_err}"
        );
        let bad_top_k = call_err(
            &paths,
            "panyaforge_run_benchmark",
            json!({ "action": "run", "top_k": "five" }),
        );
        assert!(bad_top_k.contains("top_k"));

        // 6. Guest auth: ReadOnly & ReadWrite guests forbidden on "run", allowed on "latest".
        let guest_ro = AuthContext::Guest {
            token_id: "tok-bench-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-bench-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let run_err = call_scoped_err(
                &paths,
                "panyaforge_run_benchmark",
                json!({ "action": "run", "save_report": false }),
                guest,
            );
            assert_eq!(
                run_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );

            let guest_latest = call_scoped_ok(
                &paths,
                "panyaforge_run_benchmark",
                json!({ "action": "latest" }),
                guest,
            );
            assert_eq!(guest_latest["structuredContent"]["action"], "latest");
            assert_eq!(guest_latest["structuredContent"]["has_report"], true);
            assert!(guest_latest["structuredContent"]["report"].is_object());

            let guest_default = call_scoped_ok(
                &paths,
                "panyaforge_run_benchmark",
                json!({}),
                guest,
            );
            assert_eq!(guest_default["structuredContent"]["action"], "latest");
            assert_eq!(guest_default["structuredContent"]["has_report"], true);
        }

        // 7. Empty-scope guests must fail closed on both "latest" and "run".
        let empty_ro = AuthContext::Guest {
            token_id: "tok-bench-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-bench-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };

        for empty_guest in [&empty_ro, &empty_rw] {
            let latest_err = call_scoped_err(
                &paths,
                "panyaforge_run_benchmark",
                json!({ "action": "latest" }),
                empty_guest,
            );
            assert!(
                latest_err.contains("forbidden"),
                "empty-scope guest must fail closed on latest: {latest_err}"
            );

            let default_err = call_scoped_err(
                &paths,
                "panyaforge_run_benchmark",
                json!({}),
                empty_guest,
            );
            assert!(
                default_err.contains("forbidden"),
                "empty-scope guest must fail closed on default latest: {default_err}"
            );

            let run_err = call_scoped_err(
                &paths,
                "panyaforge_run_benchmark",
                json!({ "action": "run" }),
                empty_guest,
            );
            assert_eq!(
                run_err,
                "forbidden: admin-only action cannot be called with a guest token"
            );
        }
    }

    #[test]
    fn test_phase32_sync_bundle_mcp_tool_scoping_and_tamper_rejection() {
        let src_dir = tempdir().unwrap();
        let src_paths = StorePaths::from_root(src_dir.path().to_path_buf());
        let dst_dir = tempdir().unwrap();
        let dst_paths = StorePaths::from_root(dst_dir.path().to_path_buf());
        let guest_dst_dir = tempdir().unwrap();
        let guest_dst_paths = StorePaths::from_root(guest_dst_dir.path().to_path_buf());

        // Seed source store with memories and blackboard entries across two namespaces.
        call_ok(
            &src_paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work Sync Rule",
                "content": "WorkSyncBundleSentinel3201: Keep WAL checkpoints atomic across nodes.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &src_paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Sync Note",
                "content": "PersonalSyncBundleSecret3202: Private passport renewal reminder.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );
        call_ok(
            &src_paths,
            "panyaforge_blackboard_post",
            json!({
                "agent": "claude-code",
                "kind": "finding",
                "title": "Work Sync Finding",
                "content": "WorkBlackboardSyncSentinel3203: Delta sync verified.",
                "scope": "work"
            }),
        );
        call_ok(
            &src_paths,
            "panyaforge_blackboard_post",
            json!({
                "agent": "claude-code",
                "kind": "finding",
                "title": "Personal Sync Finding",
                "content": "PersonalBlackboardSecret3204: Private family itinerary.",
                "scope": "personal"
            }),
        );

        // 1. Default action ("export") exports signed bundle with both namespaces for Master.
        let exported = call_scoped_ok(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({}),
            &AuthContext::Master,
        );
        let exported_sc = &exported["structuredContent"];
        assert_eq!(exported_sc["action"], "export");
        let full_bundle = exported_sc["bundle"].clone();
        assert_eq!(full_bundle["format_version"], 1);
        assert_eq!(full_bundle["sha256"].as_str().unwrap().len(), 64);
        assert_eq!(full_bundle["memories"].as_array().unwrap().len(), 2);
        assert_eq!(full_bundle["blackboard"].as_array().unwrap().len(), 2);

        // Section toggles exclude memories/blackboard when set to false.
        let filtered_export = call_scoped_ok(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({
                "action": "export",
                "include_memories": false,
                "include_blackboard": true,
                "include_skills": false
            }),
            &AuthContext::Master,
        );
        let filtered_bundle = &filtered_export["structuredContent"]["bundle"];
        assert!(filtered_bundle["memories"].as_array().unwrap().is_empty());
        assert_eq!(filtered_bundle["blackboard"].as_array().unwrap().len(), 2);

        // 2. Verify authentic bundle returns valid=true.
        let verified = call_scoped_ok(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "verify", "bundle": full_bundle.clone() }),
            &AuthContext::Master,
        );
        let verified_sc = &verified["structuredContent"];
        assert_eq!(verified_sc["action"], "verify");
        assert_eq!(verified_sc["valid"], true);
        assert_eq!(verified_sc["counts"]["memories"], 2);
        assert_eq!(verified_sc["counts"]["blackboard"], 2);

        // 3. Tamper detection: mutating memory content breaks SHA-256 verification and rejects import.
        let mut tampered_bundle = full_bundle.clone();
        tampered_bundle["memories"][0]["content"] =
            json!("Tampered malicious payload injected in transit");

        let tampered_verify = call_scoped_ok(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "verify", "bundle": tampered_bundle.clone() }),
            &AuthContext::Master,
        );
        assert_eq!(tampered_verify["structuredContent"]["valid"], false);

        let tampered_import_err = call_scoped_err(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "import", "bundle": tampered_bundle }),
            &AuthContext::Master,
        );
        assert!(
            tampered_import_err.to_ascii_lowercase().contains("sha256"),
            "tampered bundle import must fail SHA-256 check: {tampered_import_err}"
        );
        assert!(
            crate::brain::list_active_memories(&dst_paths, None)
                .unwrap()
                .is_empty(),
            "tampered import must not mutate destination store"
        );

        // Unsupported format_version rejected on both verify and import.
        let mut bad_version_bundle = full_bundle.clone();
        bad_version_bundle["format_version"] = json!(99);
        let bad_ver_verify = call_scoped_err(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "verify", "bundle": bad_version_bundle.clone() }),
            &AuthContext::Master,
        );
        assert!(bad_ver_verify.contains("format_version"));
        let bad_ver_import = call_scoped_err(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "import", "bundle": bad_version_bundle }),
            &AuthContext::Master,
        );
        assert!(bad_ver_import.contains("format_version"));

        // 4. Dry-run import previews merge counts with zero disk writes.
        let dry_import = call_scoped_ok(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({
                "action": "import",
                "bundle": full_bundle.clone(),
                "dry_run": true
            }),
            &AuthContext::Master,
        );
        let dry_sc = &dry_import["structuredContent"];
        assert_eq!(dry_sc["action"], "import");
        assert_eq!(dry_sc["dry_run"], true);
        assert_eq!(dry_sc["report"]["verified_sha256"], true);
        assert_eq!(dry_sc["report"]["dry_run"], true);
        assert_eq!(dry_sc["report"]["memories_added"], 2);
        assert_eq!(dry_sc["report"]["blackboard_added"], 2);
        assert!(
            crate::brain::list_active_memories(&dst_paths, None)
                .unwrap()
                .is_empty(),
            "dry_run import must not write memories to disk"
        );

        // 5. Real import persists both namespaces; re-importing is idempotent.
        let real_import = call_scoped_ok(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({
                "action": "import",
                "bundle": full_bundle.clone(),
                "dry_run": false
            }),
            &AuthContext::Master,
        );
        let real_sc = &real_import["structuredContent"];
        assert_eq!(real_sc["report"]["memories_added"], 2);
        assert_eq!(real_sc["report"]["blackboard_added"], 2);
        assert_eq!(
            crate::brain::list_active_memories(&dst_paths, None)
                .unwrap()
                .len(),
            2
        );

        let idempotent_import = call_scoped_ok(
            &dst_paths,
            "panyaforge_sync_bundle",
            json!({
                "action": "import",
                "bundle": full_bundle.clone()
            }),
            &AuthContext::Master,
        );
        assert_eq!(
            idempotent_import["structuredContent"]["report"]["memories_added"],
            0
        );
        assert_eq!(
            idempotent_import["structuredContent"]["report"]["memories_skipped_stale_or_dup"],
            2
        );

        // 6. Scoped guest enforcement (ReadOnly & ReadWrite on ["work"]).
        let guest_ro = AuthContext::Guest {
            token_id: "tok-sync-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-sync-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        // ReadOnly guest can export scoped to "work" and verify, never sees "personal".
        let ro_export = call_scoped_ok(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "export" }),
            &guest_ro,
        );
        let ro_text = ro_export["content"][0]["text"].as_str().unwrap();
        assert!(ro_text.contains("WorkSyncBundleSentinel3201"));
        assert!(ro_text.contains("WorkBlackboardSyncSentinel3203"));
        assert!(!ro_text.contains("PersonalSyncBundleSecret3202"));
        assert!(!ro_text.contains("PersonalBlackboardSecret3204"));
        let work_only_bundle = ro_export["structuredContent"]["bundle"].clone();

        let ro_verify = call_scoped_ok(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "verify", "bundle": work_only_bundle.clone() }),
            &guest_ro,
        );
        assert_eq!(ro_verify["structuredContent"]["valid"], true);

        // ReadOnly guest cannot import (neither dry_run=false nor dry_run=true).
        for dry_run in [false, true] {
            let ro_import_err = call_scoped_err(
                &guest_dst_paths,
                "panyaforge_sync_bundle",
                json!({
                    "action": "import",
                    "bundle": work_only_bundle.clone(),
                    "dry_run": dry_run
                }),
                &guest_ro,
            );
            assert!(
                ro_import_err.contains("forbidden"),
                "ReadOnly guest must be rejected on import (dry_run={dry_run}): {ro_import_err}"
            );
        }

        // Cross-scope export rejected for both ReadOnly and ReadWrite guests.
        for guest in [&guest_ro, &guest_rw] {
            let cross_export_err = call_scoped_err(
                &src_paths,
                "panyaforge_sync_bundle",
                json!({ "action": "export", "namespace": "personal" }),
                guest,
            );
            assert!(
                cross_export_err.contains("forbidden"),
                "cross-scope export must fail closed: {cross_export_err}"
            );
        }

        // ReadWrite guest rejects full bundle containing out-of-scope "personal" records.
        let rw_cross_import_err = call_scoped_err(
            &guest_dst_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "import", "bundle": full_bundle }),
            &guest_rw,
        );
        assert!(
            rw_cross_import_err.contains("forbidden"),
            "ReadWrite guest must reject out-of-scope bundle items: {rw_cross_import_err}"
        );
        assert!(
            crate::brain::list_active_memories(&guest_dst_paths, None)
                .unwrap()
                .is_empty(),
            "rejected cross-scope import must write nothing"
        );

        // ReadWrite guest imports in-scope "work" bundle cleanly.
        let rw_import = call_scoped_ok(
            &guest_dst_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "import", "bundle": work_only_bundle.clone() }),
            &guest_rw,
        );
        assert_eq!(rw_import["structuredContent"]["report"]["memories_added"], 1);
        assert_eq!(
            rw_import["structuredContent"]["report"]["blackboard_added"],
            1
        );

        // 7. Empty-scope guests fail closed on export, verify, and import.
        let empty_ro = AuthContext::Guest {
            token_id: "tok-sync-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-sync-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };
        for empty_guest in [&empty_ro, &empty_rw] {
            for payload in [
                json!({ "action": "export" }),
                json!({ "action": "verify", "bundle": work_only_bundle.clone() }),
                json!({ "action": "import", "bundle": work_only_bundle.clone() }),
            ] {
                let err = call_scoped_err(
                    &src_paths,
                    "panyaforge_sync_bundle",
                    payload,
                    empty_guest,
                );
                assert!(
                    err.contains("forbidden"),
                    "empty-scope guest must fail closed: {err}"
                );
            }
        }

        // 8. Validation & secret redaction.
        let fake_secret = concat!("sk-", "proj-Phase32SyncBundleSecret1234567890abcd");
        let bad_action = call_err(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({ "action": fake_secret }),
        );
        assert!(
            !bad_action.contains(fake_secret),
            "bad action error must redact secrets: {bad_action}"
        );
        let missing_bundle = call_err(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "verify" }),
        );
        assert!(missing_bundle.contains("bundle"));
        let non_obj_bundle = call_err(
            &src_paths,
            "panyaforge_sync_bundle",
            json!({ "action": "import", "bundle": "not-an-object" }),
        );
        assert!(non_obj_bundle.contains("bundle"));
    }

    #[test]
    fn test_phase32_budget_pack_mcp_tool_profiles_and_guest_scoping() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Seed multi-stratum data across "work" and "personal" namespaces.
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work Standing Rule",
                "content": "WorkStandingRuleSentinel3210: Always validate WAL checksums before compaction.",
                "kind": "preference",
                "namespace": "work",
                "pinned": true
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work Architecture Decision",
                "content": "WorkDecisionSentinel3211: Selected adaptive multi-stratum budget packing for 4K to 128K prompts.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Private Rule",
                "content": "PersonalBudgetSecretSentinel3212: Private family tax vault and home safe code.",
                "kind": "preference",
                "namespace": "personal",
                "pinned": true
            }),
        );
        call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "agent": "codex",
                "kind": "finding",
                "title": "Work Budget Telemetry",
                "content": "WorkBlackboardSentinel3213: Unused stratum tokens roll over to evidence chunks.",
                "scope": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_blackboard_post",
            json!({
                "agent": "codex",
                "kind": "finding",
                "title": "Personal Blackboard Entry",
                "content": "PersonalBlackboardSecret3214: Private dental appointment schedule.",
                "scope": "personal"
            }),
        );
        call_ok(&paths, "panyaforge_rag_index", json!({}));

        // 1. Master call with defaults (token_budget=8192, profile="balanced").
        let default_res = call_scoped_ok(
            &paths,
            "panyaforge_budget_pack",
            json!({
                "query": "WAL checksums adaptive multi-stratum budget packing"
            }),
            &AuthContext::Master,
        );
        let default_sc = &default_res["structuredContent"];
        assert_eq!(default_sc["profile"], "balanced");
        assert_eq!(default_sc["token_budget"], 8192);
        let used = default_sc["total_tokens_used"].as_u64().unwrap();
        assert!(used <= 8192, "used tokens ({used}) exceeded budget 8192");
        assert_eq!(default_sc["strata"].as_array().unwrap().len(), 6);
        let prompt = default_sc["packed_prompt"].as_str().unwrap();
        assert!(
            prompt.contains("WorkStandingRuleSentinel3210"),
            "expected work standing rule in packed_prompt: {prompt}"
        );

        // 2. Explicit profiles, tight/large windows, code_target, and clamping bounds.
        for (profile, budget) in [
            ("coding", 4_096_u64),
            ("research", 32_768_u64),
            ("compact", 128_000_u64),
        ] {
            let prof_res = call_scoped_ok(
                &paths,
                "panyaforge_budget_pack",
                json!({
                    "query": "adaptive budget packing WAL checksums",
                    "token_budget": budget,
                    "namespace": "work",
                    "code_target": "src/rag/budget.rs",
                    "profile": profile
                }),
                &AuthContext::Master,
            );
            let sc = &prof_res["structuredContent"];
            assert_eq!(sc["profile"], profile);
            assert_eq!(sc["token_budget"], budget);
            assert!(sc["total_tokens_used"].as_u64().unwrap() <= budget);
            assert_eq!(sc["strata"].as_array().unwrap().len(), 6);
        }

        let clamped_lo = call_scoped_ok(
            &paths,
            "panyaforge_budget_pack",
            json!({ "query": "WAL checksums", "token_budget": 0 }),
            &AuthContext::Master,
        );
        assert_eq!(
            clamped_lo["structuredContent"]["token_budget"],
            MIN_BUDGET_PACK_TOKENS
        );
        assert!(
            clamped_lo["structuredContent"]["total_tokens_used"]
                .as_u64()
                .unwrap()
                <= u64::try_from(MIN_BUDGET_PACK_TOKENS).unwrap()
        );

        let clamped_hi = call_scoped_ok(
            &paths,
            "panyaforge_budget_pack",
            json!({ "query": "WAL checksums", "token_budget": 999_999 }),
            &AuthContext::Master,
        );
        assert_eq!(
            clamped_hi["structuredContent"]["token_budget"],
            MAX_BUDGET_PACK_TOKENS
        );

        // 3. Guest scoping: ReadOnly & ReadWrite guests on ["work"] never leak "personal".
        let guest_ro = AuthContext::Guest {
            token_id: "tok-budget-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-budget-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let scoped_res = call_scoped_ok(
                &paths,
                "panyaforge_budget_pack",
                json!({
                    "query": "WorkStandingRuleSentinel3210 PersonalBudgetSecretSentinel3212",
                    "token_budget": 4096,
                    "profile": "compact"
                }),
                guest,
            );
            let payload: Value =
                serde_json::from_str(scoped_res["content"][0]["text"].as_str().unwrap()).unwrap();
            let packed_prompt = payload["packed_prompt"].as_str().unwrap_or_default();
            let citations_json = serde_json::to_string(&payload["citations"]).unwrap();
            assert!(
                packed_prompt.contains("WorkStandingRuleSentinel3210"),
                "guest should see in-scope work context: {packed_prompt}"
            );
            assert!(
                !packed_prompt.contains("PersonalBudgetSecretSentinel3212")
                    && !citations_json.contains("PersonalBudgetSecretSentinel3212"),
                "guest must never leak personal memory: {packed_prompt} | {citations_json}"
            );
            assert!(
                !packed_prompt.contains("PersonalBlackboardSecret3214")
                    && !citations_json.contains("PersonalBlackboardSecret3214"),
                "guest must never leak personal blackboard: {packed_prompt} | {citations_json}"
            );

            // Cross-scope namespace rejected.
            let cross_err = call_scoped_err(
                &paths,
                "panyaforge_budget_pack",
                json!({
                    "query": "PersonalBudgetSecretSentinel3212",
                    "namespace": "personal"
                }),
                guest,
            );
            assert!(
                cross_err.contains("forbidden"),
                "cross-scope budget pack must be forbidden: {cross_err}"
            );
        }

        // 4. Empty-scope guests fail closed.
        let empty_ro = AuthContext::Guest {
            token_id: "tok-budget-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-budget-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };
        for empty_guest in [&empty_ro, &empty_rw] {
            let err = call_scoped_err(
                &paths,
                "panyaforge_budget_pack",
                json!({ "query": "WAL checksums" }),
                empty_guest,
            );
            assert!(
                err.contains("forbidden"),
                "empty-scope guest must fail closed on budget pack: {err}"
            );
        }

        // 5. Validation & secret redaction.
        let empty_q = call_err(&paths, "panyaforge_budget_pack", json!({ "query": "   " }));
        assert!(empty_q.contains("query"));

        let fake_secret = concat!("sk-", "proj-Phase32BudgetPackSecret1234567890abcd");
        let bad_profile = call_err(
            &paths,
            "panyaforge_budget_pack",
            json!({ "query": "WAL checksums", "profile": fake_secret }),
        );
        assert!(
            !bad_profile.contains(fake_secret),
            "bad profile error must redact secrets: {bad_profile}"
        );

        let bad_budget = call_err(
            &paths,
            "panyaforge_budget_pack",
            json!({ "query": "WAL checksums", "token_budget": "eight-k" }),
        );
        assert!(bad_budget.contains("token_budget"));
    }

    #[test]
    fn test_phase33_code_impact_hotspots_recommend_tests_and_trace_mcp() {
        // 1. Tool count is 50 and panyaforge_code_impact schema exposes all 6 actions & new params.
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "brain tool count must be 50");
        let code_impact_def = defs
            .iter()
            .find(|d| d["name"] == "panyaforge_code_impact")
            .expect("panyaforge_code_impact definition must exist");
        let props = code_impact_def["inputSchema"]["properties"]
            .as_object()
            .expect("inputSchema.properties must be object");
        let action_enum: Vec<&str> = props["action"]["enum"]
            .as_array()
            .expect("action enum must be array")
            .iter()
            .map(|v| v.as_str().expect("action enum entry must be string"))
            .collect();
        for expected_action in [
            "blast_radius",
            "orphans",
            "hotspots",
            "recommend_tests",
            "trace",
            "build",
        ] {
            assert!(
                action_enum.contains(&expected_action),
                "missing action '{expected_action}' in schema enum: {action_enum:?}"
            );
        }
        for expected_prop in ["top_k", "changed_files", "from", "to"] {
            assert!(
                props.contains_key(expected_prop),
                "missing property '{expected_prop}' in panyaforge_code_impact schema"
            );
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let repo_dir = dir.path().join("phase33_repo");
        fs::create_dir_all(repo_dir.join("src")).unwrap();
        fs::create_dir_all(repo_dir.join("tests")).unwrap();
        fs::write(
            repo_dir.join("src/core.rs"),
            "pub fn core_leaf() -> i32 { 42 }\n",
        )
        .unwrap();
        fs::write(
            repo_dir.join("src/service.rs"),
            "use crate::core::core_leaf;\n\
             pub fn service_mid() -> i32 { core_leaf() + 1 }\n",
        )
        .unwrap();
        fs::write(
            repo_dir.join("src/api.rs"),
            "use crate::service::service_mid;\n\
             pub fn api_entry() -> i32 { service_mid() }\n",
        )
        .unwrap();
        fs::write(
            repo_dir.join("tests/service_test.rs"),
            "#[test]\n\
             fn test_service_flow() { let _ = service_mid(); }\n",
        )
        .unwrap();
        let repo_dir_str = repo_dir.to_string_lossy().to_string();

        // 2. Unindexed calls return cleanly with indexed=false and valid report objects.
        let pre_hotspots = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "hotspots" }),
        );
        let pre_hs = &pre_hotspots["structuredContent"];
        assert_eq!(pre_hs["action"], "hotspots");
        assert_eq!(pre_hs["indexed"], false);
        assert_eq!(pre_hs["top_k"], DEFAULT_CODE_IMPACT_TOP_K);
        assert!(pre_hs["report"].is_object());

        let pre_rec = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "recommend_tests",
                "changed_files": ["src/core.rs"]
            }),
        );
        let pre_rec_sc = &pre_rec["structuredContent"];
        assert_eq!(pre_rec_sc["action"], "recommend_tests");
        assert_eq!(pre_rec_sc["indexed"], false);
        assert_eq!(pre_rec_sc["max_hops"], DEFAULT_CODE_IMPACT_MAX_HOPS);
        assert!(pre_rec_sc["report"].is_object());

        let pre_trace = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "trace",
                "from": "api_entry",
                "to": "core_leaf"
            }),
        );
        let pre_trace_sc = &pre_trace["structuredContent"];
        assert_eq!(pre_trace_sc["action"], "trace");
        assert_eq!(pre_trace_sc["indexed"], false);
        assert_eq!(pre_trace_sc["from"], "api_entry");
        assert_eq!(pre_trace_sc["to"], "core_leaf");
        assert_eq!(pre_trace_sc["max_hops"], DEFAULT_CODE_IMPACT_MAX_HOPS);
        assert!(pre_trace_sc["report"].is_object());

        // 3. Build index and verify hotspots, recommend_tests, and trace + clamping.
        call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "build", "repo_dir": repo_dir_str }),
        );

        let hotspots = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "hotspots", "top_k": 5 }),
        );
        let hs_sc = &hotspots["structuredContent"];
        assert_eq!(hs_sc["action"], "hotspots");
        assert_eq!(hs_sc["indexed"], true);
        assert_eq!(hs_sc["top_k"], 5);
        assert!(hs_sc["report"].is_object());

        let hs_lo = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "hotspots", "top_k": 0 }),
        );
        assert_eq!(hs_lo["structuredContent"]["top_k"], MIN_CODE_IMPACT_TOP_K);

        let hs_hi = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "hotspots", "top_k": 999 }),
        );
        assert_eq!(hs_hi["structuredContent"]["top_k"], MAX_CODE_IMPACT_TOP_K);

        let rec = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "recommend-tests",
                "changed_files": ["src/core.rs"],
                "max_hops": 4
            }),
        );
        let rec_sc = &rec["structuredContent"];
        assert_eq!(rec_sc["action"], "recommend_tests");
        assert_eq!(rec_sc["indexed"], true);
        assert_eq!(rec_sc["changed_files"], json!(["src/core.rs"]));
        assert_eq!(rec_sc["max_hops"], 4);
        assert!(rec_sc["report"].is_object());

        let rec_clamped = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "recommend_tests",
                "changed_files": ["src/core.rs"],
                "max_hops": 99
            }),
        );
        assert_eq!(
            rec_clamped["structuredContent"]["max_hops"],
            MAX_CODE_IMPACT_MAX_HOPS
        );

        let trace = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "trace",
                "from": "api_entry",
                "to": "core_leaf",
                "max_hops": 4
            }),
        );
        let trace_sc = &trace["structuredContent"];
        assert_eq!(trace_sc["action"], "trace");
        assert_eq!(trace_sc["indexed"], true);
        assert_eq!(trace_sc["from"], "api_entry");
        assert_eq!(trace_sc["to"], "core_leaf");
        assert_eq!(trace_sc["max_hops"], 4);
        assert!(trace_sc["report"].is_object());

        let trace_lo = call_ok(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "trace",
                "from": "api_entry",
                "to": "core_leaf",
                "max_hops": 0
            }),
        );
        assert_eq!(
            trace_lo["structuredContent"]["max_hops"],
            MIN_CODE_IMPACT_MAX_HOPS
        );

        // 4. Input validation: required fields, blank strings, NUL bytes, bounds, bad types.
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "hotspots", "top_k": -1 }),
        )
        .contains("non-negative integer"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "hotspots", "top_k": "5" }),
        )
        .contains("integer"));

        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests" }),
        )
        .contains("changed_files"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests", "changed_files": [] }),
        )
        .contains("empty"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests", "changed_files": ["   "] }),
        )
        .contains("empty"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests", "changed_files": "src/core.rs" }),
        )
        .contains("array"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests", "changed_files": [123] }),
        )
        .contains("string"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests", "changed_files": ["src/bad\0.rs"] }),
        )
        .contains("NUL"));
        let too_many_files: Vec<String> = (0..=MAX_CODE_IMPACT_CHANGED_FILES)
            .map(|i| format!("src/f{i}.rs"))
            .collect();
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "recommend_tests", "changed_files": too_many_files }),
        )
        .contains("exceeds maximum"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "recommend_tests",
                "changed_files": ["x".repeat(MAX_PHASE28_TARGET_CHARS + 1)]
            }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "recommend_tests",
                "changed_files": ["src/core.rs"],
                "max_hops": -2
            }),
        )
        .contains("non-negative integer"));

        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "trace", "to": "core_leaf" }),
        )
        .contains("from"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "trace", "from": "   ", "to": "core_leaf" }),
        )
        .contains("from"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "trace", "from": "api\0entry", "to": "core_leaf" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "trace",
                "from": "f".repeat(MAX_PHASE28_TARGET_CHARS + 1),
                "to": "core_leaf"
            }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "trace", "from": "api_entry" }),
        )
        .contains("to"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "trace", "from": "api_entry", "to": "   " }),
        )
        .contains("to"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({ "action": "trace", "from": "api_entry", "to": "core\0leaf" }),
        )
        .contains("NUL"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "trace",
                "from": "api_entry",
                "to": "t".repeat(MAX_PHASE28_TARGET_CHARS + 1)
            }),
        )
        .contains("maximum length"));
        assert!(call_err(
            &paths,
            "panyaforge_code_impact",
            json!({
                "action": "trace",
                "from": "api_entry",
                "to": "core_leaf",
                "max_hops": "3"
            }),
        )
        .contains("integer"));

        // 5. Auth: non-empty-scope guests (ReadOnly & ReadWrite) can call all 3 new read-only actions.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-p33-impact-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-p33-impact-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        for guest in [&guest_ro, &guest_rw] {
            let g_hs = call_scoped_ok(
                &paths,
                "panyaforge_code_impact",
                json!({ "action": "hotspots", "top_k": 5 }),
                guest,
            );
            assert_eq!(g_hs["structuredContent"]["action"], "hotspots");
            assert!(g_hs["structuredContent"]["report"].is_object());

            let g_rec = call_scoped_ok(
                &paths,
                "panyaforge_code_impact",
                json!({
                    "action": "recommend_tests",
                    "changed_files": ["src/core.rs"],
                    "max_hops": 3
                }),
                guest,
            );
            assert_eq!(g_rec["structuredContent"]["action"], "recommend_tests");
            assert!(g_rec["structuredContent"]["report"].is_object());

            let g_trace = call_scoped_ok(
                &paths,
                "panyaforge_code_impact",
                json!({
                    "action": "trace",
                    "from": "api_entry",
                    "to": "core_leaf",
                    "max_hops": 3
                }),
                guest,
            );
            assert_eq!(g_trace["structuredContent"]["action"], "trace");
            assert!(g_trace["structuredContent"]["report"].is_object());
        }

        // 6. Empty-scope guests fail closed across all read-only code impact actions.
        let empty_ro = AuthContext::Guest {
            token_id: "tok-p33-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-p33-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };
        for empty_guest in [&empty_ro, &empty_rw] {
            for payload in [
                json!({ "action": "hotspots", "top_k": 5 }),
                json!({ "action": "recommend_tests", "changed_files": ["src/core.rs"] }),
                json!({ "action": "trace", "from": "api_entry", "to": "core_leaf" }),
                json!({ "action": "blast_radius", "target": "core_leaf" }),
                json!({ "action": "orphans", "limit": 10 }),
            ] {
                let err = call_scoped_err(&paths, "panyaforge_code_impact", payload, empty_guest);
                assert!(
                    err.contains("forbidden"),
                    "empty-scope guest must fail closed on code impact: {err}"
                );
            }
        }
    }

    #[test]
    fn test_phase34_verify_answer_mcp_tool_and_guest_scoping() {
        fn strip_volatile_timing(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    map.retain(|k, _| {
                        !k.ends_with("_ms")
                            && !k.ends_with("_us")
                            && !k.ends_with("_ns")
                            && !k.ends_with("_at")
                            && k != "timestamp"
                    });
                    for v in map.values_mut() {
                        strip_volatile_timing(v);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        strip_volatile_timing(item);
                    }
                }
                _ => {}
            }
        }

        // 1. Tool count is 50 and panyaforge_verify_answer schema matches exact contract.
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "expected 50 brain MCP tools");
        let verify_def = defs
            .iter()
            .find(|d| d["name"] == "panyaforge_verify_answer")
            .expect("panyaforge_verify_answer definition must exist");
        assert_eq!(verify_def["inputSchema"]["required"], json!(["answer"]));
        let props = verify_def["inputSchema"]["properties"]
            .as_object()
            .expect("inputSchema.properties must be object");
        for expected_prop in [
            "answer",
            "query",
            "namespace",
            "passages",
            "top_k",
            "check_standing_rules",
        ] {
            assert!(
                props.contains_key(expected_prop),
                "missing property '{expected_prop}' in panyaforge_verify_answer schema"
            );
        }
        assert_eq!(props["top_k"]["minimum"], MIN_VERIFY_TOP_K);
        assert_eq!(props["top_k"]["maximum"], MAX_VERIFY_TOP_K);
        assert_eq!(props["top_k"]["default"], DEFAULT_VERIFY_TOP_K);
        assert_eq!(props["check_standing_rules"]["default"], true);

        // Seed scoped Second Brain memories & standing rules.
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work Database Standing Rule",
                "content": "WorkStandingRuleSentinel3401: Never use SQLite in production. Do not use SQLite in production. Always use PostgreSQL with CRC32C WAL checksums.",
                "kind": "preference",
                "namespace": "work",
                "tags": ["standing_rule"],
                "pinned": true
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work WAL Spec",
                "content": "WorkWalSpecSentinel3403: WAL checksums use CRC32C with 4096-byte pages and 128 MB segments.",
                "kind": "project_fact",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Private Vault Rule",
                "content": "PersonalVerifySecretSentinel3402: Never disclose home safe PIN 987654 or private family tax vault.",
                "kind": "preference",
                "namespace": "personal",
                "tags": ["standing_rule"],
                "pinned": true
            }),
        );
        call_ok(&paths, "panyaforge_rag_index", json!({}));

        let passages_json = json!([
            {
                "index": 1,
                "chunk_id": "chk-wal-1",
                "title": "WAL Spec",
                "text": "WAL checksums use CRC32C with 4096-byte pages and deterministic fsync recovery."
            },
            {
                "index": 2,
                "chunk_id": "chk-cache-2",
                "title": "Cache Spec",
                "text": "The LRU cache uses 64 shards with a 300-second TTL."
            }
        ]);
        let direct_passages = vec![
            EvidencePassage {
                index: 1,
                chunk_id: Some("chk-wal-1".to_string()),
                title: Some("WAL Spec".to_string()),
                text: "WAL checksums use CRC32C with 4096-byte pages and deterministic fsync recovery."
                    .to_string(),
            },
            EvidencePassage {
                index: 2,
                chunk_id: Some("chk-cache-2".to_string()),
                title: Some("Cache Spec".to_string()),
                text: "The LRU cache uses 64 shards with a 300-second TTL.".to_string(),
            },
        ];

        // 2. Verified answer: grounded claim + matching [1] citation matches direct verifier output.
        let verified_res = call_scoped_ok(
            &paths,
            "panyaforge_verify_answer",
            json!({
                "answer": "WAL checksums use CRC32C with 4096-byte pages [1].",
                "passages": passages_json,
                "check_standing_rules": false
            }),
            &AuthContext::Master,
        );
        let mut verified_sc = verified_res["structuredContent"].clone();
        assert!(verified_sc.is_object());
        let direct_verified = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "WAL checksums use CRC32C with 4096-byte pages [1].".to_string(),
                query: None,
                namespace: None,
                passages: direct_passages.clone(),
                top_k: DEFAULT_VERIFY_TOP_K,
                check_standing_rules: false,
            },
            None,
        )
        .unwrap();
        let mut direct_verified_val = serde_json::to_value(&direct_verified).unwrap();
        strip_volatile_timing(&mut verified_sc);
        strip_volatile_timing(&mut direct_verified_val);
        assert_eq!(verified_sc, direct_verified_val);
        assert_eq!(
            verified_sc["misattributed_claims"],
            json!(0),
            "grounded [1] citation must not be flagged as misattributed: {verified_sc}"
        );
        assert_eq!(
            verified_sc["verdict"],
            json!("verified"),
            "grounded [1] citation must verify cleanly: {verified_sc}"
        );

        // Omitted passage index defaults to 1-based position.
        let implicit_idx_res = call_scoped_ok(
            &paths,
            "panyaforge_verify_answer",
            json!({
                "answer": "WAL checksums use CRC32C with 4096-byte pages [1].",
                "passages": [{ "text": "WAL checksums use CRC32C with 4096-byte pages." }],
                "check_standing_rules": false
            }),
            &AuthContext::Master,
        );
        assert!(implicit_idx_res["structuredContent"].is_object());

        // 3. Misattributed citation: claim from [1] cited as [2].
        let misattr_res = call_scoped_ok(
            &paths,
            "panyaforge_verify_answer",
            json!({
                "answer": "WAL checksums use CRC32C with 4096-byte pages [2].",
                "passages": passages_json,
                "check_standing_rules": false
            }),
            &AuthContext::Master,
        );
        let mut misattr_sc = misattr_res["structuredContent"].clone();
        let direct_misattr = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "WAL checksums use CRC32C with 4096-byte pages [2].".to_string(),
                query: None,
                namespace: None,
                passages: direct_passages,
                top_k: DEFAULT_VERIFY_TOP_K,
                check_standing_rules: false,
            },
            None,
        )
        .unwrap();
        let mut direct_misattr_val = serde_json::to_value(&direct_misattr).unwrap();
        strip_volatile_timing(&mut misattr_sc);
        strip_volatile_timing(&mut direct_misattr_val);
        assert_eq!(misattr_sc, direct_misattr_val);
        assert_ne!(
            misattr_sc, verified_sc,
            "misattributed [2] citation must produce a distinct verification report from grounded [1]"
        );
        let misattr_lower = serde_json::to_string(&misattr_sc)
            .unwrap()
            .to_ascii_lowercase();
        assert!(
            misattr_lower.contains("misattribut")
                || misattr_lower.contains("unsupported")
                || misattr_lower.contains("ungrounded")
                || misattr_lower.contains("mismatch")
                || misattr_lower.contains("partial"),
            "misattributed citation report must signal citation/grounding issue: {misattr_lower}"
        );

        // 4. Standing-rule contradiction check (enabled vs disabled).
        let rule_passage = vec![EvidencePassage {
            index: 1,
            chunk_id: Some("chk-sqlite-1".to_string()),
            title: Some("Draft Proposal".to_string()),
            text: "We should use SQLite in production for primary storage.".to_string(),
        }];
        let with_rules_res = call_scoped_ok(
            &paths,
            "panyaforge_verify_answer",
            json!({
                "answer": "We should use SQLite in production for primary storage [1].",
                "namespace": "work",
                "passages": [{
                    "index": 1,
                    "chunk_id": "chk-sqlite-1",
                    "title": "Draft Proposal",
                    "text": "We should use SQLite in production for primary storage."
                }],
                "check_standing_rules": true
            }),
            &AuthContext::Master,
        );
        let without_rules_res = call_scoped_ok(
            &paths,
            "panyaforge_verify_answer",
            json!({
                "answer": "We should use SQLite in production for primary storage [1].",
                "namespace": "work",
                "passages": [{
                    "index": 1,
                    "chunk_id": "chk-sqlite-1",
                    "title": "Draft Proposal",
                    "text": "We should use SQLite in production for primary storage."
                }],
                "check_standing_rules": false
            }),
            &AuthContext::Master,
        );
        let mut with_rules_sc = with_rules_res["structuredContent"].clone();
        let mut without_rules_sc = without_rules_res["structuredContent"].clone();
        let direct_with_rules = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "We should use SQLite in production for primary storage [1].".to_string(),
                query: None,
                namespace: Some("work".to_string()),
                passages: rule_passage.clone(),
                top_k: DEFAULT_VERIFY_TOP_K,
                check_standing_rules: true,
            },
            None,
        )
        .unwrap();
        let direct_without_rules = verify_answer_scoped(
            &paths,
            VerifyAnswerRequest {
                answer: "We should use SQLite in production for primary storage [1].".to_string(),
                query: None,
                namespace: Some("work".to_string()),
                passages: rule_passage,
                top_k: DEFAULT_VERIFY_TOP_K,
                check_standing_rules: false,
            },
            None,
        )
        .unwrap();
        let mut direct_with_rules_val = serde_json::to_value(&direct_with_rules).unwrap();
        let mut direct_without_rules_val = serde_json::to_value(&direct_without_rules).unwrap();
        strip_volatile_timing(&mut with_rules_sc);
        strip_volatile_timing(&mut without_rules_sc);
        strip_volatile_timing(&mut direct_with_rules_val);
        strip_volatile_timing(&mut direct_without_rules_val);
        assert_eq!(with_rules_sc, direct_with_rules_val);
        assert_eq!(without_rules_sc, direct_without_rules_val);
        assert_ne!(
            with_rules_sc, without_rules_sc,
            "enabling check_standing_rules must detect the work SQLite standing-rule contradiction"
        );

        // 5. Guest scoping: ReadOnly & ReadWrite guests on ["work"] never leak "personal".
        let guest_ro = AuthContext::Guest {
            token_id: "tok-verify-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-verify-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let scoped_res = call_scoped_ok(
                &paths,
                "panyaforge_verify_answer",
                json!({
                    "answer": "WAL checksums use CRC32C with 4096-byte pages and we can share the home safe PIN [1].",
                    "query": "WAL checksums CRC32C home safe PIN private family tax vault",
                    "top_k": 6,
                    "check_standing_rules": true
                }),
                guest,
            );
            let text_payload = scoped_res["content"][0]["text"].as_str().unwrap();
            let structured_payload =
                serde_json::to_string(&scoped_res["structuredContent"]).unwrap();
            assert!(
                !text_payload.contains("PersonalVerifySecretSentinel3402")
                    && !structured_payload.contains("PersonalVerifySecretSentinel3402")
                    && !text_payload.contains("987654")
                    && !structured_payload.contains("987654"),
                "guest verification must never leak personal namespace data: {text_payload}"
            );

            // Cross-scope namespace rejected.
            let cross_err = call_scoped_err(
                &paths,
                "panyaforge_verify_answer",
                json!({
                    "answer": "Home safe PIN is 987654.",
                    "namespace": "personal"
                }),
                guest,
            );
            assert!(
                cross_err.contains("forbidden"),
                "cross-scope verify_answer must be forbidden: {cross_err}"
            );
        }

        // 6. Empty-scope guests fail closed (both auto-retrieved and explicit passages).
        let empty_ro = AuthContext::Guest {
            token_id: "tok-verify-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-verify-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };
        for empty_guest in [&empty_ro, &empty_rw] {
            for payload in [
                json!({ "answer": "WAL checksums use CRC32C." }),
                json!({
                    "answer": "WAL checksums use CRC32C [1].",
                    "passages": [{ "text": "WAL checksums use CRC32C." }]
                }),
            ] {
                let err =
                    call_scoped_err(&paths, "panyaforge_verify_answer", payload, empty_guest);
                assert!(
                    err.contains("forbidden"),
                    "empty-scope guest must fail closed on verify_answer: {err}"
                );
            }
        }

        // 7. Validation, clamping, and secret redaction.
        assert!(call_err(&paths, "panyaforge_verify_answer", json!({})).contains("answer"));
        assert!(
            call_err(&paths, "panyaforge_verify_answer", json!({ "answer": "   " }))
                .contains("answer")
        );
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "a".repeat(MAX_VERIFY_ANSWER_CHARS + 1) })
        )
        .contains("answer"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "query": "q".repeat(MAX_VERIFY_QUERY_CHARS + 1) })
        )
        .contains("query"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "namespace": "n".repeat(MAX_VERIFY_NAMESPACE_CHARS + 1) })
        )
        .contains("namespace"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "passages": "not-an-array" })
        )
        .contains("passages"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "passages": [{ "index": 1 }] })
        )
        .contains("passages[0].text"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "passages": [{ "index": 0, "text": "evidence" }] })
        )
        .contains("passages[0].index"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "passages": [{ "text": "bad\0text" }] })
        )
        .contains("passages[0].text"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "top_k": "six" })
        )
        .contains("top_k"));
        assert!(call_err(
            &paths,
            "panyaforge_verify_answer",
            json!({ "answer": "ok", "check_standing_rules": "yes" })
        )
        .contains("check_standing_rules"));

        // top_k clamping bounds (0 -> 1, 999 -> 20) succeed without error.
        for clamped_k in [0_u64, 999_u64] {
            let clamped = call_scoped_ok(
                &paths,
                "panyaforge_verify_answer",
                json!({
                    "answer": "WAL checksums use CRC32C [1].",
                    "top_k": clamped_k
                }),
                &AuthContext::Master,
            );
            assert!(clamped["structuredContent"].is_object());
        }

        // Secret redaction on structured output.
        let fake_secret = concat!("sk-", "proj-Phase34VerifySecret1234567890abcd");
        let redacted_res = call_scoped_ok(
            &paths,
            "panyaforge_verify_answer",
            json!({
                "answer": format!("The token {fake_secret} is stored locally [1]."),
                "passages": [{ "text": format!("The token {fake_secret} is stored locally.") }],
                "check_standing_rules": false
            }),
            &AuthContext::Master,
        );
        let redacted_text = redacted_res["content"][0]["text"].as_str().unwrap();
        let redacted_sc = serde_json::to_string(&redacted_res["structuredContent"]).unwrap();
        assert!(
            !redacted_text.contains(fake_secret) && !redacted_sc.contains(fake_secret),
            "verify_answer output must redact secrets: {redacted_text}"
        );
    }

    #[test]
    fn test_phase35_consolidate_brain_workflows_and_gaps_actions_and_scoping() {
        fn strip_volatile_timing(value: &mut Value) {
            match value {
                Value::Object(map) => {
                    map.retain(|k, _| {
                        !k.ends_with("_ms")
                            && !k.ends_with("_us")
                            && !k.ends_with("_ns")
                            && !k.ends_with("_at")
                            && k != "timestamp"
                    });
                    for v in map.values_mut() {
                        strip_volatile_timing(v);
                    }
                }
                Value::Array(items) => {
                    for item in items {
                        strip_volatile_timing(item);
                    }
                }
                _ => {}
            }
        }

        // 1. Tool count is 50 and panyaforge_brain_consolidate schema exposes new actions + bounds.
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "expected exactly 50 brain MCP tools");
        let cons_def = defs
            .iter()
            .find(|d| d["name"] == "panyaforge_brain_consolidate")
            .expect("panyaforge_brain_consolidate definition must exist");
        let props = cons_def["inputSchema"]["properties"]
            .as_object()
            .expect("inputSchema.properties must be object");
        for expected_prop in [
            "action",
            "scope",
            "namespace",
            "commit",
            "min_cluster_size",
            "min_similarity",
            "supersede_fragments",
            "min_occurrences",
            "limit",
        ] {
            assert!(
                props.contains_key(expected_prop),
                "missing property '{expected_prop}' in panyaforge_brain_consolidate schema"
            );
        }
        assert_eq!(props["action"]["default"], json!("consolidate"));
        let action_enum = props["action"]["enum"]
            .as_array()
            .expect("action.enum must be an array");
        assert!(action_enum.contains(&json!("consolidate")));
        assert!(action_enum.contains(&json!("mine_workflows")));
        assert!(action_enum.contains(&json!("detect_gaps")));
        assert_eq!(props["min_occurrences"]["minimum"], MIN_WORKFLOW_MIN_OCCURRENCES);
        assert_eq!(props["min_occurrences"]["maximum"], MAX_WORKFLOW_MIN_OCCURRENCES);
        assert_eq!(props["min_occurrences"]["default"], DEFAULT_WORKFLOW_MIN_OCCURRENCES);
        assert_eq!(props["limit"]["minimum"], MIN_WORKFLOW_LIMIT);
        assert_eq!(props["limit"]["maximum"], MAX_WORKFLOW_LIMIT);
        assert_eq!(props["limit"]["default"], DEFAULT_WORKFLOW_LIMIT);

        // Seed scoped memories in "work" and "personal".
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        for idx in 1..=3 {
            call_ok(
                &paths,
                "panyaforge_brain_remember",
                json!({
                    "title": format!("Work Deploy Checklist Run {idx}"),
                    "content": "Step 1: Run cargo test. Step 2: Build release binary. Step 3: Verify health endpoint. Error: Postgres pool timeout fixed by raising max_connections.",
                    "kind": "bug_fix",
                    "namespace": "work",
                    "tags": ["deploy", "postgres"]
                }),
            );
        }
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Vault Recovery",
                "content": "PersonalWorkflowSecretSentinel3506: Step 1: Unlock private family safe. Step 2: Rotate personal backup key.",
                "kind": "procedural",
                "namespace": "personal",
                "tags": ["private"]
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Personal Vault Recovery Check",
                "content": "PersonalWorkflowSecretSentinel3506: Step 1: Unlock private family safe. Step 2: Verify personal backup key.",
                "kind": "procedural",
                "namespace": "personal",
                "tags": ["private"]
            }),
        );

        // 2. Master execution of both new actions matches direct crate::brain::workflows reports.
        let wf_res = call_scoped_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "mine_workflows" }),
            &AuthContext::Master,
        );
        let mut wf_sc = wf_res["structuredContent"].clone();
        assert_eq!(wf_sc["action"], json!("mine_workflows"));
        assert_eq!(wf_sc["min_occurrences"], json!(DEFAULT_WORKFLOW_MIN_OCCURRENCES));
        assert_eq!(wf_sc["limit"], json!(DEFAULT_WORKFLOW_LIMIT));
        let direct_wf = crate::brain::workflows::mine_recurring_workflows_scoped(
            &paths,
            None,
            DEFAULT_WORKFLOW_MIN_OCCURRENCES,
            DEFAULT_WORKFLOW_LIMIT,
            None,
        )
        .unwrap();
        let mut direct_wf_val = serde_json::to_value(&direct_wf).unwrap();
        strip_volatile_timing(&mut wf_sc);
        strip_volatile_timing(&mut direct_wf_val);
        if let Some(direct_obj) = direct_wf_val.as_object() {
            for (key, expected_val) in direct_obj {
                assert_eq!(
                    wf_sc.get(key),
                    Some(expected_val),
                    "mine_workflows field '{key}' must match direct report"
                );
            }
        }

        let gaps_res = call_scoped_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "detect_gaps" }),
            &AuthContext::Master,
        );
        let mut gaps_sc = gaps_res["structuredContent"].clone();
        assert_eq!(gaps_sc["action"], json!("detect_gaps"));
        assert_eq!(gaps_sc["limit"], json!(DEFAULT_WORKFLOW_LIMIT));
        let direct_gaps = crate::brain::workflows::detect_knowledge_gaps_scoped(
            &paths,
            None,
            DEFAULT_WORKFLOW_LIMIT,
            None,
        )
        .unwrap();
        let mut direct_gaps_val = serde_json::to_value(&direct_gaps).unwrap();
        strip_volatile_timing(&mut gaps_sc);
        strip_volatile_timing(&mut direct_gaps_val);
        if let Some(direct_obj) = direct_gaps_val.as_object() {
            for (key, expected_val) in direct_obj {
                assert_eq!(
                    gaps_sc.get(key),
                    Some(expected_val),
                    "detect_gaps field '{key}' must match direct report"
                );
            }
        }

        // 3. Parameter clamping (min_occurrences: 1..=50, limit: 1..=100) and input validation.
        let wf_low = call_scoped_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "action": "mine_workflows",
                "min_occurrences": 0,
                "limit": 0
            }),
            &AuthContext::Master,
        );
        assert_eq!(wf_low["structuredContent"]["min_occurrences"], json!(1));
        assert_eq!(wf_low["structuredContent"]["limit"], json!(1));

        let wf_high = call_scoped_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "action": "mine_workflows",
                "min_occurrences": 999,
                "limit": 999
            }),
            &AuthContext::Master,
        );
        assert_eq!(wf_high["structuredContent"]["min_occurrences"], json!(50));
        assert_eq!(wf_high["structuredContent"]["limit"], json!(100));

        let gaps_low = call_scoped_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "action": "detect_gaps",
                "limit": 0
            }),
            &AuthContext::Master,
        );
        assert_eq!(gaps_low["structuredContent"]["limit"], json!(1));

        let gaps_high = call_scoped_ok(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "action": "detect_gaps",
                "limit": 999
            }),
            &AuthContext::Master,
        );
        assert_eq!(gaps_high["structuredContent"]["limit"], json!(100));

        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "unknown_action" }),
        )
        .contains("unknown brain consolidate action"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "mine_workflows", "min_occurrences": -1 }),
        )
        .contains("min_occurrences"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "mine_workflows", "min_occurrences": "two" }),
        )
        .contains("min_occurrences"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "detect_gaps", "limit": -5 }),
        )
        .contains("limit"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({ "action": "detect_gaps", "limit": "twenty" }),
        )
        .contains("limit"));
        assert!(call_err(
            &paths,
            "panyaforge_brain_consolidate",
            json!({
                "action": "mine_workflows",
                "scope": "work",
                "namespace": "personal"
            }),
        )
        .contains("conflicting arguments"));

        // 4. ReadOnly & ReadWrite guest access within allowed_scopes, never leaking "personal".
        let guest_ro = AuthContext::Guest {
            token_id: "tok-p35-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-p35-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            for payload in [
                json!({ "action": "mine_workflows" }),
                json!({ "action": "mine_workflows", "scope": "work", "min_occurrences": 1, "limit": 10 }),
                json!({ "action": "mine_workflows", "namespace": "work", "min_occurrences": 1, "limit": 10 }),
                json!({ "action": "detect_gaps" }),
                json!({ "action": "detect_gaps", "scope": "work", "limit": 10 }),
                json!({ "action": "detect_gaps", "namespace": "work", "limit": 10 }),
            ] {
                let res = call_scoped_ok(&paths, "panyaforge_brain_consolidate", payload, guest);
                let text = res["content"][0]["text"].as_str().unwrap();
                let sc_str = serde_json::to_string(&res["structuredContent"]).unwrap();
                assert!(
                    !text.contains("PersonalWorkflowSecretSentinel3506")
                        && !sc_str.contains("PersonalWorkflowSecretSentinel3506"),
                    "scoped guest consolidation read action must never leak personal data: {text}"
                );
            }

            // Admin-only default "consolidate" action remains strictly blocked for guests.
            for admin_payload in [
                json!({ "scope": "work" }),
                json!({ "action": "consolidate", "scope": "work" }),
            ] {
                let err =
                    call_scoped_err(&paths, "panyaforge_brain_consolidate", admin_payload, guest);
                assert_eq!(
                    err,
                    "forbidden: admin-only tool cannot be called with a guest token"
                );
            }

            // 5. Cross-scope requests are rejected for both new actions.
            for cross_payload in [
                json!({ "action": "mine_workflows", "scope": "personal" }),
                json!({ "action": "mine_workflows", "namespace": "personal" }),
                json!({ "action": "detect_gaps", "scope": "personal" }),
                json!({ "action": "detect_gaps", "namespace": "personal" }),
            ] {
                let err =
                    call_scoped_err(&paths, "panyaforge_brain_consolidate", cross_payload, guest);
                assert!(
                    err.contains("forbidden"),
                    "cross-scope consolidate read action must be forbidden: {err}"
                );
            }
        }

        // 6. Fail-closed empty guest scopes for both ReadOnly and ReadWrite guests.
        let empty_ro = AuthContext::Guest {
            token_id: "tok-p35-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-p35-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };
        for empty_guest in [&empty_ro, &empty_rw] {
            for payload in [
                json!({ "action": "mine_workflows" }),
                json!({ "action": "mine_workflows", "scope": "work" }),
                json!({ "action": "detect_gaps" }),
                json!({ "action": "detect_gaps", "scope": "work" }),
            ] {
                let err = call_scoped_err(
                    &paths,
                    "panyaforge_brain_consolidate",
                    payload,
                    empty_guest,
                );
                assert!(
                    err.contains("forbidden"),
                    "empty-scope guest must fail closed on consolidate read actions: {err}"
                );
            }
        }
    }

    #[test]
    fn test_phase38_all_48_brain_tools_reject_empty_scope_and_redact_error_secrets() {
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "brain tool count must remain exactly 50");

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let seeded = call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Work Auth Rule",
                "content": "WorkService verifies bearer tokens in constant time.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        let work_mem_id = seeded["structuredContent"]["memory"]["id"]
            .as_str()
            .expect("seeded memory id")
            .to_string();

        assert!(!crate::rag::bm25::bm25_index_path(&paths).exists());
        assert!(!crate::rag::vector::vector_index_path(&paths).exists());
        assert!(!crate::graphrag::graph::graph_file_path(&paths).exists());

        // 1. Empty-scope and whitespace-only-scope guests fail closed across ALL 50 brain tools.
        let empty_ro = AuthContext::Guest {
            token_id: "tok-p38-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };
        let empty_rw = AuthContext::Guest {
            token_id: "tok-p38-empty-rw".to_string(),
            label: "empty-rw".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };
        let blank_ro = AuthContext::Guest {
            token_id: "tok-p38-blank-ro".to_string(),
            label: "blank-ro".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let blank_rw = AuthContext::Guest {
            token_id: "tok-p38-blank-rw".to_string(),
            label: "blank-rw".to_string(),
            scopes: vec!["   ".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for empty_guest in [&empty_ro, &empty_rw, &blank_ro, &blank_rw] {
            for def in &defs {
                let name = def["name"]
                    .as_str()
                    .expect("tool definition must have a string name");
                let err = call_scoped_err(&paths, name, json!({}), empty_guest);
                assert!(
                    err.contains("forbidden"),
                    "empty-scope guest must fail closed on '{name}', got: {err}"
                );
            }

            // Explicit read/non-default actions on multi-action & corpus tools also fail closed.
            for (tool, payload) in [
                ("panyaforge_corpus_catalog", json!({ "action": "overview" })),
                (
                    "panyaforge_corpus_license_check",
                    json!({ "dataset_name": "ds", "license": "MIT" }),
                ),
                (
                    "panyaforge_brain_consolidate",
                    json!({ "action": "mine_workflows" }),
                ),
                (
                    "panyaforge_brain_consolidate",
                    json!({ "action": "detect_gaps" }),
                ),
                (
                    "panyaforge_raptor_query",
                    json!({ "action": "query", "query": "WorkService" }),
                ),
                ("panyaforge_code_impact", json!({ "action": "hotspots" })),
                ("panyaforge_code_impact", json!({ "action": "orphans" })),
                ("panyaforge_feedback_log", json!({ "action": "list" })),
                ("panyaforge_flywheel_run", json!({ "action": "mine" })),
                ("panyaforge_flywheel_run", json!({ "action": "ledger" })),
                ("panyaforge_run_benchmark", json!({ "action": "latest" })),
                ("panyaforge_sync_bundle", json!({ "action": "export" })),
                (
                    "panyaforge_sync_bundle",
                    json!({ "action": "verify", "bundle": {} }),
                ),
            ] {
                let err = call_scoped_err(&paths, tool, payload, empty_guest);
                assert!(
                    err.contains("forbidden"),
                    "empty-scope guest must fail closed on '{tool}' read action, got: {err}"
                );
            }

            // Unknown tools continue returning None even for empty-scope guests.
            assert!(
                try_handle_brain_tool_scoped(&paths, "panyaforge_status", &Map::new(), empty_guest)
                    .is_none()
            );
        }

        // 2. Strict read-only & admin-only enforcement for scoped guests.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-p38-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-p38-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };

        for (tool, payload) in [
            (
                "panyaforge_brain_remember",
                json!({ "content": "x", "namespace": "work" }),
            ),
            (
                "panyaforge_brain_remember_batch",
                json!({ "items": [{ "content": "x", "namespace": "work" }] }),
            ),
            (
                "panyaforge_brain_update",
                json!({ "id": &work_mem_id, "title": "updated" }),
            ),
            ("panyaforge_brain_forget", json!({ "id": &work_mem_id })),
            (
                "panyaforge_blackboard_post",
                json!({ "title": "t", "content": "c", "scope": "work" }),
            ),
            (
                "panyaforge_blackboard_read",
                json!({ "resolve_id": "bb-1", "scope": "work" }),
            ),
            (
                "panyaforge_bridge_export_dataset",
                json!({ "format": "memory_sft", "namespace": "work" }),
            ),
            (
                "panyaforge_bridge_export_mcp_sft",
                json!({ "namespace": "work" }),
            ),
            (
                "panyaforge_feedback_log",
                json!({ "kind": "positive_signal", "query": "q", "namespace": "work" }),
            ),
            (
                "panyaforge_feedback_log",
                json!({ "action": "log", "kind": "positive_signal", "query": "q", "namespace": "work" }),
            ),
            (
                "panyaforge_sync_bundle",
                json!({ "action": "import", "bundle": {} }),
            ),
        ] {
            let err = call_scoped_err(&paths, tool, payload, &guest_ro);
            assert_eq!(
                err, "forbidden: read-only guest token cannot modify brain data",
                "ReadOnly guest must be blocked from mutating via '{tool}'"
            );
        }

        for guest in [&guest_ro, &guest_rw] {
            for (tool, payload) in [
                ("panyaforge_token_manage", json!({ "action": "list" })),
                (
                    "panyaforge_brain_exclude",
                    json!({ "action": "purge", "folder": "/tmp/x" }),
                ),
                ("panyaforge_brain_watch_sync", json!({})),
                ("panyaforge_graph_build", json!({})),
                ("panyaforge_rag_index", json!({})),
                (
                    "panyaforge_brain_consolidate",
                    json!({ "action": "consolidate", "scope": "work" }),
                ),
                (
                    "panyaforge_brain_skills",
                    json!({ "scope": "work", "save": true }),
                ),
                ("panyaforge_raptor_query", json!({ "action": "build" })),
                ("panyaforge_code_impact", json!({ "action": "build" })),
                ("panyaforge_flywheel_run", json!({ "action": "run" })),
                (
                    "panyaforge_flywheel_run",
                    json!({ "action": "mine", "write_datasets": true, "dry_run": false }),
                ),
                ("panyaforge_run_benchmark", json!({ "action": "run" })),
            ] {
                let err = call_scoped_err(&paths, tool, payload, guest);
                assert!(
                    err.contains("forbidden"),
                    "admin-only action on '{tool}' must reject guest, got: {err}"
                );
            }
        }

        // ReadOnly guest queries must NOT mutate disk by persisting lazy RAG/Graph caches.
        call_scoped_ok(
            &paths,
            "panyaforge_rag_query",
            json!({ "query": "WorkService" }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_rag_pack",
            json!({ "query": "WorkService", "include_graph": true, "graph_mode": "local" }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_graph_query",
            json!({ "query": "WorkService", "mode": "local" }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_graph_neighbors",
            json!({ "entity": "WorkService" }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_graph_path",
            json!({ "from": "WorkService", "to": "Auth" }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_graph_communities",
            json!({ "limit": 5 }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_graph_bridges",
            json!({ "limit": 5 }),
            &guest_ro,
        );
        call_scoped_ok(
            &paths,
            "panyaforge_graph_time_travel",
            json!({ "action": "contradictions" }),
            &guest_ro,
        );
        assert!(
            !crate::rag::bm25::bm25_index_path(&paths).exists(),
            "ReadOnly guest reads must not persist bm25.json"
        );
        assert!(
            !crate::rag::vector::vector_index_path(&paths).exists(),
            "ReadOnly guest reads must not persist vectors.json"
        );
        assert!(
            !crate::graphrag::graph::graph_file_path(&paths).exists(),
            "ReadOnly guest reads must not persist graph.json"
        );

        // 3. Fake secrets in invalid arguments are redacted in error messages & structuredContent.
        let sk_secret = concat!("sk-", "proj-Phase38AuditSecretLeak1234567890abcd");
        let ghp_secret = concat!("ghp", "_Phase38AuditTokenLeak1234567890abcdef12");

        for (tool, payload) in [
            ("panyaforge_brain_remember", json!({ "content": "x", "kind": sk_secret })),
            ("panyaforge_brain_recall", json!({ "kind": sk_secret })),
            ("panyaforge_brain_update", json!({ "id": "missing", "kind": sk_secret })),
            ("panyaforge_rag_query", json!({ "query": "q", "mode": sk_secret })),
            ("panyaforge_rag_pack", json!({ "query": "q", "graph_mode": ghp_secret })),
            ("panyaforge_graph_query", json!({ "query": "q", "mode": sk_secret })),
            ("panyaforge_bridge_export_dataset", json!({ "format": sk_secret })),
            ("panyaforge_bridge_eval", json!({ "mode": sk_secret })),
            ("panyaforge_brain_review", json!({ "action": sk_secret })),
            ("panyaforge_brain_exclude", json!({ "action": sk_secret })),
            ("panyaforge_token_manage", json!({ "action": sk_secret })),
            (
                "panyaforge_token_manage",
                json!({ "action": "create", "label": "lbl", "scopes": ["work"], "permission": ghp_secret }),
            ),
            ("panyaforge_corpus_catalog", json!({ "action": sk_secret })),
            (
                "panyaforge_corpus_license_check",
                json!({ "dataset_name": "ds", "license": "MIT", "target_use": sk_secret }),
            ),
            (
                "panyaforge_blackboard_post",
                json!({ "title": "t", "content": "c", "kind": sk_secret }),
            ),
            ("panyaforge_graph_time_travel", json!({ "action": sk_secret })),
            ("panyaforge_brain_consolidate", json!({ "action": sk_secret })),
            ("panyaforge_raptor_query", json!({ "action": sk_secret })),
            ("panyaforge_code_impact", json!({ "action": sk_secret })),
            ("panyaforge_feedback_log", json!({ "action": sk_secret })),
            (
                "panyaforge_feedback_log",
                json!({ "action": "log", "kind": ghp_secret, "query": "q" }),
            ),
            ("panyaforge_flywheel_run", json!({ "action": sk_secret })),
            ("panyaforge_run_benchmark", json!({ "action": sk_secret })),
            ("panyaforge_sync_bundle", json!({ "action": sk_secret })),
            (
                "panyaforge_budget_pack",
                json!({ "query": "q", "profile": sk_secret }),
            ),
        ] {
            let err = call_err(&paths, tool, payload);
            assert!(
                !err.contains(sk_secret) && !err.contains(ghp_secret),
                "tool '{tool}' leaked secret in error: {err}"
            );
            assert!(
                err.contains("[REDACTED]"),
                "tool '{tool}' error must contain [REDACTED]: {err}"
            );
        }

        for (tool, payload, auth) in [
            (
                "panyaforge_brain_remember",
                json!({ "content": "x", "namespace": sk_secret }),
                &guest_rw,
            ),
            (
                "panyaforge_rag_similar",
                json!({ "chunk_id": sk_secret }),
                &guest_ro,
            ),
            (
                "panyaforge_explain_why",
                json!({ "topic": "auth", "scope": sk_secret }),
                &guest_ro,
            ),
            (
                "panyaforge_verify_answer",
                json!({ "answer": "WorkService uses constant time.", "namespace": sk_secret }),
                &guest_ro,
            ),
            (
                "panyaforge_rag_agentic",
                json!({ "query": "WorkService", "namespace": sk_secret }),
                &guest_ro,
            ),
            (
                "panyaforge_brain_skills",
                json!({ "scope": sk_secret }),
                &guest_ro,
            ),
            (
                "panyaforge_blackboard_read",
                json!({ "scope": sk_secret }),
                &guest_ro,
            ),
        ] {
            let err = call_scoped_err(&paths, tool, payload, auth);
            assert!(
                !err.contains(sk_secret),
                "scoped tool '{tool}' leaked secret in error: {err}"
            );
            assert!(
                err.contains("[REDACTED]"),
                "scoped tool '{tool}' error must contain [REDACTED]: {err}"
            );
        }

        // Verify structuredContent and text content redact secrets on Ok responses.
        let recall_res = call_ok(
            &paths,
            "panyaforge_brain_recall",
            json!({ "query": format!("audit {sk_secret}") }),
        );
        let sc_json = serde_json::to_string(&recall_res["structuredContent"]).unwrap();
        let text = recall_res["content"][0]["text"].as_str().unwrap();
        assert!(!sc_json.contains(sk_secret) && sc_json.contains("[REDACTED]"));
        assert!(!text.contains(sk_secret) && text.contains("[REDACTED]"));
    }

    #[test]
    fn test_phase40_guest_cannot_specify_custom_output_dir_on_bridge_exports() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "content": "Work architecture note for export testing.",
                "title": "Work Export Note",
                "kind": "decision",
                "namespace": "work"
            }),
        );

        let guest_rw = AuthContext::Guest {
            token_id: "tok-p40-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: crate::brain::tokens::TokenPermission::ReadWrite,
        };

        let guest_custom_dir = dir.path().join("guest_arbitrary_host_out");
        let dataset_err = call_scoped_err(
            &paths,
            "panyaforge_bridge_export_dataset",
            json!({
                "format": "memory_sft",
                "namespace": "work",
                "output_dir": guest_custom_dir.to_string_lossy()
            }),
            &guest_rw,
        );
        assert!(
            dataset_err.starts_with("forbidden:") && dataset_err.contains("output_dir"),
            "ReadWrite guest must be denied custom output_dir on bridge_export_dataset: {dataset_err}"
        );

        let mcp_sft_err = call_scoped_err(
            &paths,
            "panyaforge_bridge_export_mcp_sft",
            json!({
                "namespace": "work",
                "output_dir": guest_custom_dir.to_string_lossy()
            }),
            &guest_rw,
        );
        assert!(
            mcp_sft_err.starts_with("forbidden:") && mcp_sft_err.contains("output_dir"),
            "ReadWrite guest must be denied custom output_dir on bridge_export_mcp_sft: {mcp_sft_err}"
        );
        assert!(
            !guest_custom_dir.exists(),
            "denied guest export must not create custom host directory"
        );

        // Master/LocalOpen retain custom output_dir capability.
        let master_custom_dir = dir.path().join("master_custom_out");
        let master_res = call_scoped_ok(
            &paths,
            "panyaforge_bridge_export_dataset",
            json!({
                "format": "memory_sft",
                "namespace": "work",
                "output_dir": master_custom_dir.to_string_lossy()
            }),
            &AuthContext::Master,
        );
        let train_path = master_res["structuredContent"]["train_path"]
            .as_str()
            .expect("master export must return train_path");
        assert!(Path::new(train_path).is_file());
    }

    #[test]
    fn test_phase41_hippo_graph_tool_stats_scoped_zero_writes_and_admin_build() {
        // 1. Schema and tool count (50).
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "expected exactly 50 brain MCP tools");
        let hippo_def = defs
            .iter()
            .find(|d| d["name"] == "panyaforge_hippo_graph")
            .expect("panyaforge_hippo_graph definition must exist");
        assert_eq!(
            hippo_def["description"],
            json!("Build, inspect, or query PanyaForge's Bipartite Phrase+Passage+Synonymy Dual-Graph (HippoRAG v2/v3-grade). Actions: 'stats' (read-only, scoped, zero disk writes), 'query' (read-only, scoped, zero disk writes; Recognition Memory + Dual-Seeded PPR retrieval), 'conductance' (read-only, scoped, zero disk writes; Relation-Typed Bi-Temporal Conductance + Pattern Separation PPR), 'wave2' (read-only, scoped, zero disk writes; Iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR), 'predict_links' (read-only, scoped, zero disk writes; CA3 Pattern Completion latent link prediction), 'analogical_bridges' (read-only, scoped, zero disk writes; verifiable cross-domain concept/algorithm synthesis with explicit graph evidence paths), 'supernodes' (read-only, scoped, zero disk writes; Multi-Resolution Community Supernodes), 'plasticity' (read-only, scoped, zero disk writes; Hebbian Synaptic Plasticity LTP/LTD weights & stats), 'plasticity_train' (admin-only; apply Hebbian LTP/LTD training or Ebbinghaus homeostatic decay and persist), 'plasticity_reset' (admin-only; reset synaptic edge weights globally or for a namespace), or 'build' (admin-only full build & persist).")
        );
        let hippo_props = &hippo_def["inputSchema"]["properties"];
        assert_eq!(
            hippo_props["action"]["enum"],
            json!([
                "stats",
                "query",
                "conductance",
                "wave2",
                "predict_links",
                "analogical_bridges",
                "supernodes",
                "plasticity",
                "plasticity_train",
                "plasticity_reset",
                "build"
            ])
        );
        assert_eq!(hippo_props["cross_domain_only"]["type"], json!("boolean"));
        assert_eq!(hippo_props["action"]["default"], json!("stats"));
        assert_eq!(hippo_props["namespace"]["type"], json!("string"));
        assert_eq!(hippo_props["decay_only"]["type"], json!("boolean"));
        assert_eq!(hippo_props["query"]["type"], json!("string"));
        assert_eq!(hippo_props["mode"]["enum"], json!(["enhanced", "v2"]));
        assert_eq!(hippo_props["mode"]["default"], json!("enhanced"));
        assert_eq!(hippo_props["top_k"]["type"], json!("integer"));
        assert_eq!(hippo_props["top_k"]["default"], json!(8));
        assert_eq!(hippo_props["passage_weight"]["type"], json!("number"));
        assert_eq!(hippo_props["passage_weight"]["default"], json!(0.22));
        assert_eq!(hippo_props["intent"]["type"], json!("string"));
        assert_eq!(hippo_props["as_of"]["type"], json!("string"));
        assert_eq!(
            hippo_props["enable_pattern_separation"]["type"],
            json!("boolean")
        );
        assert_eq!(
            hippo_props["enable_pattern_separation"]["default"],
            json!(true)
        );
        assert_eq!(
            hippo_props["hub_inhibition_strength"]["type"],
            json!("number")
        );
        assert_eq!(
            hippo_props["hub_inhibition_strength"]["default"],
            json!(0.65)
        );
        assert_eq!(hippo_props["target"]["type"], json!("string"));
        assert_eq!(hippo_props["min_score"]["type"], json!("number"));
        assert_eq!(hippo_props["min_score"]["minimum"], json!(0.05));
        assert_eq!(hippo_props["min_score"]["maximum"], json!(0.99));

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Acme Payment Gateway",
                "content": "AcmeGateway connects PaymentLedger to SettlementEngine using mTLS.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Weekend Garden Plan",
                "content": "WeekendGarden grows ThaiBasil and CherryTomatoes on the balcony.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );

        assert!(
            !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
            "hippo dual-graph file must not exist before build"
        );
        assert!(
            !crate::graphrag::graph::graph_file_path(&paths).exists(),
            "kg file must not exist before build"
        );

        // 2. Unscoped Master/LocalOpen `stats` (default action) returns all namespaces with ZERO disk writes.
        let local_stats = call_ok(&paths, "panyaforge_hippo_graph", json!({}));
        assert_eq!(local_stats["structuredContent"]["action"], json!("stats"));
        assert_eq!(local_stats["structuredContent"]["persisted"], json!(false));
        let local_namespaces: Vec<&str> = local_stats["structuredContent"]["stats"]["namespaces"]
            .as_array()
            .expect("namespaces must be array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(local_namespaces.contains(&"work"));
        assert!(local_namespaces.contains(&"personal"));
        assert!(
            local_stats["structuredContent"]["stats"]["passage_count"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );
        assert!(
            !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
            "unscoped stats must NEVER write hippo_dual_graph.json to disk"
        );
        assert!(
            !crate::graphrag::graph::graph_file_path(&paths).exists(),
            "unscoped stats must NEVER write graph.json to disk"
        );

        // 3. Scoped ReadOnly and ReadWrite guests can run `stats` strictly within allowed_scopes with ZERO disk writes.
        let guest_ro = AuthContext::Guest {
            token_id: "tok-p41-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-p41-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        let empty_guest = AuthContext::Guest {
            token_id: "tok-p41-empty".to_string(),
            label: "empty".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };

        for guest in [&guest_ro, &guest_rw] {
            let scoped_stats = call_scoped_ok(
                &paths,
                "panyaforge_hippo_graph",
                json!({ "action": "stats" }),
                guest,
            );
            assert_eq!(scoped_stats["structuredContent"]["action"], json!("stats"));
            assert_eq!(
                scoped_stats["structuredContent"]["stats"]["namespaces"],
                json!(["work"])
            );
            assert_eq!(
                scoped_stats["structuredContent"]["stats"]["passage_count"],
                json!(1)
            );
            assert!(
                !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
                "guest stats must NEVER write hippo_dual_graph.json to disk"
            );

            // Out-of-scope namespace fails closed.
            let oos_err = call_scoped_err(
                &paths,
                "panyaforge_hippo_graph",
                json!({ "action": "stats", "namespace": "personal" }),
                guest,
            );
            assert!(
                oos_err.contains("forbidden"),
                "out-of-scope namespace must fail closed for guest: {oos_err}"
            );
        }

        // Empty-scope guest fails closed on stats.
        let empty_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "stats" }),
            &empty_guest,
        );
        assert!(
            empty_err.contains("forbidden"),
            "empty-scope guest must fail closed on hippo stats: {empty_err}"
        );

        // 4. `action == "build"` is strictly denied for ALL guest tokens (ReadOnly, ReadWrite, empty-scope).
        for guest in [&guest_ro, &guest_rw, &empty_guest] {
            let build_err = call_scoped_err(
                &paths,
                "panyaforge_hippo_graph",
                json!({ "action": "build" }),
                guest,
            );
            assert_eq!(
                build_err,
                "forbidden: action 'build' on panyaforge_hippo_graph requires master or local access"
            );
        }
        assert!(
            !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
            "denied guest build must not persist hippo_dual_graph.json"
        );

        // 5. Master can run `action == "build"`, persisting hippo_dual_graph.json to disk.
        let master_build = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "build" }),
            &AuthContext::Master,
        );
        assert_eq!(master_build["structuredContent"]["action"], json!("build"));
        assert_eq!(master_build["structuredContent"]["persisted"], json!(true));
        assert!(
            crate::graphrag::hippo::hippo_dual_graph_path(&paths).is_file(),
            "master build must persist hippo_dual_graph.json"
        );
        assert!(
            master_build["structuredContent"]["stats"]["passage_count"]
                .as_u64()
                .unwrap_or(0)
                >= 2
        );

        // After persistence, guest `stats` remains strictly scoped to its allowlist.
        let post_build_guest = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "stats", "namespace": "work" }),
            &guest_ro,
        );
        assert_eq!(
            post_build_guest["structuredContent"]["persisted"],
            json!(true)
        );
        assert_eq!(
            post_build_guest["structuredContent"]["stats"]["namespaces"],
            json!(["work"])
        );
        assert_eq!(
            post_build_guest["structuredContent"]["stats"]["passage_count"],
            json!(1)
        );

        // Unknown action fails cleanly.
        let bad_action = call_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "drop" }),
        );
        assert!(bad_action.contains("unknown hippo graph action"));
    }

    #[test]
    fn test_phase42_hippo_graph_tool_query_scoped_zero_writes_and_modes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Acme Payment Gateway",
                "content": "AcmeGateway connects PaymentLedger to SettlementEngine using mTLS.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Weekend Garden Plan",
                "content": "WeekendGarden grows ThaiBasil and CherryTomatoes on the balcony.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );

        assert!(
            !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
            "hippo dual-graph file must not exist before query"
        );
        assert!(
            !crate::graphrag::graph::graph_file_path(&paths).exists(),
            "kg file must not exist before query"
        );

        let guest_ro = AuthContext::Guest {
            token_id: "tok-p42-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-p42-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        let empty_guest = AuthContext::Guest {
            token_id: "tok-p42-empty".to_string(),
            label: "empty".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };

        // 1. Validation: non-empty query required; unknown mode rejected.
        let missing_query = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "query" }),
            &guest_ro,
        );
        assert!(
            missing_query.contains("query"),
            "missing query must fail: {missing_query}"
        );

        let empty_query = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "query", "query": "   " }),
            &guest_ro,
        );
        assert!(
            empty_query.contains("empty"),
            "blank query must fail: {empty_query}"
        );

        let bad_mode = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "query", "query": "AcmeGateway", "mode": "legacy" }),
            &guest_ro,
        );
        assert!(
            bad_mode.contains("unknown hippo retrieval mode"),
            "invalid mode must fail: {bad_mode}"
        );

        // 2. Scoped ReadOnly and ReadWrite guests can run `action: "query"` with ZERO cross-scope leak and ZERO disk writes.
        for guest in [&guest_ro, &guest_rw] {
            let res = call_scoped_ok(
                &paths,
                "panyaforge_hippo_graph",
                json!({
                    "action": "query",
                    "query": "AcmeGateway SettlementEngine",
                    "mode": "enhanced",
                    "top_k": 4,
                    "passage_weight": 0.22
                }),
                guest,
            );
            let sc = &res["structuredContent"];
            assert_eq!(sc["action"], json!("query"));
            assert_eq!(sc["mode"], json!("panya_forge_enhanced"));
            assert_eq!(sc["scopes"], json!(["work"]));
            assert_eq!(sc["persisted"], json!(false));

            let hits = sc["hits"].as_array().expect("hits must be array");
            assert!(
                !hits.is_empty(),
                "scoped work query should return at least one work hit"
            );
            for hit in hits {
                assert_eq!(
                    hit["namespace"],
                    json!("work"),
                    "guest hit must never leak outside allowed scope"
                );
            }
            assert!(sc["recognition"].is_object(), "recognition must be object");
            assert!(sc["top_phrases"].is_array(), "top_phrases must be array");
            assert!(sc["trace_en"].is_string(), "trace_en must be string");
            assert!(sc["trace_th"].is_string(), "trace_th must be string");
            assert!(
                sc["ppr_iterations"].is_u64(),
                "ppr_iterations must be integer"
            );
            assert!(sc["ppr_entropy"].is_f64(), "ppr_entropy must be number");

            let text = res["content"][0]["text"].as_str().unwrap_or("");
            assert!(
                !text.contains("WeekendGarden") && !text.contains("ThaiBasil"),
                "response text must never leak personal namespace data"
            );

            // Querying terms from an unauthorized namespace must not leak cross-scope content.
            let cross = call_scoped_ok(
                &paths,
                "panyaforge_hippo_graph",
                json!({
                    "action": "query",
                    "query": "WeekendGarden ThaiBasil CherryTomatoes",
                    "mode": "v2",
                    "top_k": 4
                }),
                guest,
            );
            assert_eq!(
                cross["structuredContent"]["mode"],
                json!("hippo_v2_faithful")
            );
            let cross_hits = cross["structuredContent"]["hits"]
                .as_array()
                .expect("cross hits must be array");
            for hit in cross_hits {
                assert_eq!(
                    hit["namespace"],
                    json!("work"),
                    "cross-scope query must never return personal hits"
                );
            }
            let cross_text = cross["content"][0]["text"].as_str().unwrap_or("");
            assert!(
                !cross_text.contains("balcony") && !cross_text.contains("Weekend Garden Plan"),
                "cross-scope query must never leak personal passage text or title"
            );

            // Out-of-scope explicit namespace fails closed.
            let oos_err = call_scoped_err(
                &paths,
                "panyaforge_hippo_graph",
                json!({
                    "action": "query",
                    "query": "WeekendGarden",
                    "namespace": "personal"
                }),
                guest,
            );
            assert!(
                oos_err.contains("forbidden"),
                "out-of-scope namespace must fail closed for guest query: {oos_err}"
            );

            assert!(
                !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
                "guest query must NEVER write hippo_dual_graph.json to disk"
            );
            assert!(
                !crate::graphrag::graph::graph_file_path(&paths).exists(),
                "guest query must NEVER write graph.json to disk"
            );
        }

        // Empty-scope guest fails closed on query.
        let empty_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "query", "query": "AcmeGateway" }),
            &empty_guest,
        );
        assert!(
            empty_err.contains("forbidden"),
            "empty-scope guest must fail closed on hippo query: {empty_err}"
        );
        assert!(
            !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
            "denied empty-scope query must NEVER write hippo_dual_graph.json"
        );

        // 3. Master/LocalOpen query works across both modes and namespaces.
        let master_v2 = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "query",
                "query": "WeekendGarden ThaiBasil",
                "mode": "v2",
                "top_k": 5,
                "passage_weight": 0.3
            }),
            &AuthContext::Master,
        );
        assert_eq!(master_v2["structuredContent"]["action"], json!("query"));
        assert_eq!(
            master_v2["structuredContent"]["mode"],
            json!("hippo_v2_faithful")
        );
        assert!(
            master_v2["structuredContent"]["hits"]
                .as_array()
                .is_some_and(|hits| hits.iter().any(|h| h["namespace"] == json!("personal"))),
            "master query should retrieve personal namespace hit"
        );
    }

    #[test]
    fn test_phase43_hippo_graph_tool_conductance_scoped_zero_writes_and_as_of() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Acme Payment Gateway",
                "content": "AcmeGateway connects PaymentLedger to SettlementEngine using mTLS.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Weekend Garden Plan",
                "content": "WeekendGarden grows ThaiBasil and CherryTomatoes on the balcony.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );

        let guest_ro = AuthContext::Guest {
            token_id: "tok-p43-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let empty_guest = AuthContext::Guest {
            token_id: "tok-p43-empty".to_string(),
            label: "empty".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };

        // 1. Validation: missing query and unknown intent fail cleanly.
        let missing_query = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "conductance" }),
            &guest_ro,
        );
        assert!(missing_query.contains("query"));

        let bad_intent = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "conductance", "query": "AcmeGateway", "intent": "bogus" }),
            &guest_ro,
        );
        assert!(bad_intent.contains("unknown hippo query intent"));

        // 2. Scoped ReadOnly guest conductance query succeeds with future as_of, zero leaks, zero writes.
        let res = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "conductance",
                "query": "Why did AcmeGateway connect to SettlementEngine?",
                "intent": "causal",
                "as_of": "2099-01-01",
                "enable_pattern_separation": true,
                "hub_inhibition_strength": 0.65,
                "top_k": 4
            }),
            &guest_ro,
        );
        let sc = &res["structuredContent"];
        assert_eq!(sc["action"], json!("conductance"));
        assert_eq!(sc["detected_intent"], json!("causal"));
        assert!(sc["intent_confidence"].is_f64());
        assert!(sc["conductance_profile"].is_object());
        assert!(sc["pattern_separation"].is_object());
        assert_eq!(sc["as_of"], json!("2099-01-01"));
        assert_eq!(sc["scopes"], json!(["work"]));
        assert_eq!(sc["persisted"], json!(false));

        let hits = sc["response"]["hits"]
            .as_array()
            .expect("response.hits must be array");
        assert!(!hits.is_empty(), "scoped work conductance query should return hits");
        for hit in hits {
            assert_eq!(hit["namespace"], json!("work"));
        }
        let text = res["content"][0]["text"].as_str().unwrap_or("");
        assert!(!text.contains("WeekendGarden") && !text.contains("ThaiBasil"));

        // 3. Historical as_of before document creation filters out future passages.
        let past = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "conductance",
                "query": "AcmeGateway SettlementEngine",
                "as_of": "2000-01-01",
                "top_k": 4
            }),
            &guest_ro,
        );
        let past_sc = &past["structuredContent"];
        assert_eq!(past_sc["as_of"], json!("2000-01-01"));
        assert!(
            past_sc["response"]["hits"]
                .as_array()
                .is_some_and(|h| h.is_empty()),
            "as_of before document timestamps must filter out newer passages"
        );
        assert!(
            past_sc["pattern_separation"]["as_of_filtered_passages"]
                .as_u64()
                .unwrap_or(0)
                >= 1,
            "as_of_filtered_passages must count filtered passages"
        );

        // 4. Out-of-scope explicit namespace and empty-scope guest fail closed.
        let oos_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "conductance",
                "query": "WeekendGarden",
                "namespace": "personal"
            }),
            &guest_ro,
        );
        assert!(oos_err.contains("forbidden"));

        let empty_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "conductance", "query": "AcmeGateway" }),
            &empty_guest,
        );
        assert!(empty_err.contains("forbidden"));

        // 5. Strict zero disk writes for ReadOnly guest.
        assert!(!crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists());
        assert!(!crate::graphrag::graph::graph_file_path(&paths).exists());
    }

    #[test]
    fn test_phase44_hippo_graph_tool_predict_links_and_supernodes_scoped_zero_writes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Acme Payment Gateway",
                "content": "AcmeGateway routes PaymentLedger through AuthProxy using mTLS.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Settlement Engine Audit",
                "content": "SettlementEngine verifies PaymentLedger through AuthProxy with audit logs.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Weekend Garden Plan",
                "content": "WeekendGarden grows ThaiBasil and CherryTomatoes in BalconyPlanter.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Summer Compost Notes",
                "content": "SummerCompost feeds ThaiBasil and CherryTomatoes in BalconyPlanter.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );

        let guest_ro = AuthContext::Guest {
            token_id: "tok-p44-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let empty_guest = AuthContext::Guest {
            token_id: "tok-p44-empty".to_string(),
            label: "empty".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };

        // 1. Scoped ReadOnly guest `predict_links` succeeds with zero cross-scope leaks.
        let pred_res = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "predict_links",
                "target": "AcmeGateway",
                "min_score": 0.05,
                "top_k": 10
            }),
            &guest_ro,
        );
        let pred_sc = &pred_res["structuredContent"];
        assert_eq!(pred_sc["action"], json!("predict_links"));
        assert_eq!(pred_sc["scopes"], json!(["work"]));
        assert_eq!(pred_sc["persisted"], json!(false));
        let predicted_links = pred_sc["predicted_links"]
            .as_array()
            .expect("predicted_links must be array");
        for edge in predicted_links {
            let nss = edge["namespaces"]
                .as_array()
                .expect("edge namespaces must be array");
            assert!(
                nss.iter().all(|ns| ns == &json!("work")),
                "predicted link leaked out-of-scope namespace: {edge}"
            );
        }
        let pred_text = pred_res["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            !pred_text.contains("WeekendGarden")
                && !pred_text.contains("ThaiBasil")
                && !pred_text.contains("BalconyPlanter"),
            "predict_links output leaked personal namespace content"
        );

        // 2. Scoped ReadOnly guest `supernodes` succeeds with zero cross-scope leaks.
        let sn_res = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "supernodes" }),
            &guest_ro,
        );
        let sn_sc = &sn_res["structuredContent"];
        assert_eq!(sn_sc["action"], json!("supernodes"));
        assert_eq!(sn_sc["scopes"], json!(["work"]));
        assert_eq!(sn_sc["persisted"], json!(false));
        let supernodes = sn_sc["supernodes"]
            .as_array()
            .expect("supernodes must be array");
        assert_eq!(
            sn_sc["supernode_count"].as_u64(),
            Some(supernodes.len() as u64)
        );
        for sn in supernodes {
            assert_eq!(
                sn["namespace"],
                json!("work"),
                "supernode leaked out-of-scope namespace: {sn}"
            );
        }
        let sn_text = sn_res["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            !sn_text.contains("WeekendGarden")
                && !sn_text.contains("ThaiBasil")
                && !sn_text.contains("BalconyPlanter"),
            "supernodes output leaked personal namespace content"
        );

        // 3. Out-of-scope explicit namespace & empty-scope guest fail closed for both actions.
        for action in ["predict_links", "supernodes"] {
            let oos_err = call_scoped_err(
                &paths,
                "panyaforge_hippo_graph",
                json!({ "action": action, "namespace": "personal" }),
                &guest_ro,
            );
            assert!(
                oos_err.contains("forbidden"),
                "out-of-scope {action} must fail closed: {oos_err}"
            );

            let empty_err = call_scoped_err(
                &paths,
                "panyaforge_hippo_graph",
                json!({ "action": action }),
                &empty_guest,
            );
            assert!(
                empty_err.contains("forbidden"),
                "empty-scope {action} must fail closed: {empty_err}"
            );
        }

        // 4. Strict zero disk writes for ReadOnly guest.
        assert!(!crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists());
        assert!(!crate::graphrag::graph::graph_file_path(&paths).exists());
    }

    #[test]
    fn test_phase45_hippo_graph_tool_plasticity_scoped_zero_writes_and_admin_mutations() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let guest_ro = AuthContext::Guest {
            token_id: "tok-p45-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let guest_rw = AuthContext::Guest {
            token_id: "tok-p45-rw".to_string(),
            label: "work-rw".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        let empty_guest = AuthContext::Guest {
            token_id: "tok-p45-empty".to_string(),
            label: "empty".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadWrite,
        };

        let weights_path = crate::graphrag::hippo::synaptic_weights_path(&paths);
        assert!(
            !weights_path.exists(),
            "synaptic_weights.json must not exist before training or seeding"
        );

        // 1. ReadOnly scoped guest calling `plasticity` on an empty store succeeds with ZERO disk writes.
        let empty_res = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity" }),
            &guest_ro,
        );
        let empty_sc = &empty_res["structuredContent"];
        assert_eq!(empty_sc["action"], json!("plasticity"));
        assert_eq!(empty_sc["persisted"], json!(false));
        assert_eq!(empty_sc["scopes"], json!(["work"]));
        assert_eq!(empty_sc["plasticity"]["total_tracked_edges"], json!(0));
        assert!(
            !weights_path.exists(),
            "read-only plasticity stats must NEVER write synaptic_weights.json"
        );
        assert!(
            !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
            "read-only plasticity stats must NEVER write hippo_dual_graph.json"
        );

        // 2. Seed synaptic edges across `work` and `personal` namespaces and verify strict scope isolation + zero writes.
        let now = chrono::Utc::now().to_rfc3339();
        let (work_key, work_a, work_b) = crate::graphrag::hippo::canonical_synaptic_edge_key(
            "work",
            "phrase:acme_gateway",
            "passage:doc-work-1",
        );
        let (personal_key, personal_a, personal_b) =
            crate::graphrag::hippo::canonical_synaptic_edge_key(
                "personal",
                "phrase:thai_basil",
                "passage:doc-personal-1",
            );
        let mut edges = BTreeMap::new();
        edges.insert(
            work_key.clone(),
            crate::graphrag::hippo::SynapticEdgeRecord {
                edge_key: work_key,
                node_a: work_a,
                node_b: work_b,
                namespace: "work".to_string(),
                multiplier: 1.45,
                ltp_count: 2,
                ltd_count: 0,
                last_updated: now.clone(),
                last_reason: "work_verified_signal".to_string(),
            },
        );
        edges.insert(
            personal_key.clone(),
            crate::graphrag::hippo::SynapticEdgeRecord {
                edge_key: personal_key,
                node_a: personal_a,
                node_b: personal_b,
                namespace: "personal".to_string(),
                multiplier: 1.65,
                ltp_count: 3,
                ltd_count: 0,
                last_updated: now.clone(),
                last_reason: "personal_basil_signal".to_string(),
            },
        );
        let seeded_store = crate::graphrag::hippo::SynapticWeightStore {
            version: crate::graphrag::hippo::SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: now,
            total_ltp_events: 5,
            total_ltd_events: 0,
            total_decay_runs: 0,
            edges,
        };
        crate::graphrag::hippo::save_synaptic_store(&paths, &seeded_store)
            .expect("seeding synaptic weight store must succeed");
        let bytes_before_guest_read = fs::read(&weights_path).unwrap();

        let scoped_res = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity" }),
            &guest_ro,
        );
        let scoped_sc = &scoped_res["structuredContent"];
        assert_eq!(scoped_sc["action"], json!("plasticity"));
        assert_eq!(scoped_sc["persisted"], json!(false));
        assert_eq!(scoped_sc["scopes"], json!(["work"]));
        assert_eq!(scoped_sc["plasticity"]["total_tracked_edges"], json!(1));
        assert_eq!(scoped_sc["plasticity"]["potentiated_edges"], json!(1));
        let top_pot = scoped_sc["plasticity"]["top_potentiated"]
            .as_array()
            .expect("top_potentiated must be array");
        assert_eq!(top_pot.len(), 1);
        assert_eq!(top_pot[0]["namespace"], json!("work"));
        let scoped_text = scoped_res["content"][0]["text"].as_str().unwrap_or("");
        assert!(
            !scoped_text.contains("thai_basil")
                && !scoped_text.contains("doc-personal-1")
                && !scoped_text.contains("personal_basil_signal"),
            "guest plasticity stats leaked personal namespace edge data"
        );
        assert_eq!(
            fs::read(&weights_path).unwrap(),
            bytes_before_guest_read,
            "guest plasticity stats must not modify synaptic_weights.json"
        );

        // Out-of-scope explicit namespace and empty-scope guest fail closed on `plasticity`.
        for guest in [&guest_ro, &guest_rw] {
            let oos_err = call_scoped_err(
                &paths,
                "panyaforge_hippo_graph",
                json!({ "action": "plasticity", "namespace": "personal" }),
                guest,
            );
            assert!(
                oos_err.contains("forbidden"),
                "out-of-scope plasticity read must fail closed: {oos_err}"
            );
        }
        let empty_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity" }),
            &empty_guest,
        );
        assert!(
            empty_err.contains("forbidden"),
            "empty-scope guest must fail closed on plasticity read: {empty_err}"
        );

        // 3. ReadOnly, ReadWrite, and empty-scope guests are strictly denied on `plasticity_train` and `plasticity_reset`.
        for action in ["plasticity_train", "plasticity_reset"] {
            let expected_err = format!(
                "forbidden: action '{action}' on panyaforge_hippo_graph requires master or local access"
            );
            for guest in [&guest_ro, &guest_rw, &empty_guest] {
                let err = call_scoped_err(
                    &paths,
                    "panyaforge_hippo_graph",
                    json!({ "action": action }),
                    guest,
                );
                assert_eq!(err, expected_err);
            }
        }
        assert_eq!(
            fs::read(&weights_path).unwrap(),
            bytes_before_guest_read,
            "denied guest plasticity mutations must not modify synaptic_weights.json"
        );

        // 4. Master (admin) can run `plasticity_train` (decay_only and standard) and `plasticity_reset`.
        let train_decay = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity_train", "decay_only": true }),
            &AuthContext::Master,
        );
        assert_eq!(
            train_decay["structuredContent"]["action"],
            json!("plasticity_train")
        );
        assert_eq!(train_decay["structuredContent"]["decay_only"], json!(true));
        assert!(weights_path.is_file());

        let train_work = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity_train", "namespace": "work" }),
            &AuthContext::Master,
        );
        assert_eq!(
            train_work["structuredContent"]["action"],
            json!("plasticity_train")
        );
        assert_eq!(
            train_work["structuredContent"]["namespace"],
            json!("work")
        );
        assert_eq!(train_work["structuredContent"]["decay_only"], json!(false));

        // Scoped reset removes only `personal`, leaving `work` intact.
        let reset_personal = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity_reset", "namespace": "personal" }),
            &AuthContext::Master,
        );
        assert_eq!(
            reset_personal["structuredContent"]["action"],
            json!("plasticity_reset")
        );
        assert_eq!(
            reset_personal["structuredContent"]["namespace"],
            json!("personal")
        );

        let after_personal_reset = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity", "namespace": "personal" }),
            &AuthContext::Master,
        );
        assert_eq!(
            after_personal_reset["structuredContent"]["plasticity"]["total_tracked_edges"],
            json!(0)
        );
        let work_still_present = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity", "namespace": "work" }),
            &AuthContext::Master,
        );
        assert_eq!(
            work_still_present["structuredContent"]["plasticity"]["total_tracked_edges"],
            json!(1)
        );

        // Global reset clears all remaining synaptic weights.
        let reset_all = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity_reset" }),
            &AuthContext::Master,
        );
        assert_eq!(
            reset_all["structuredContent"]["action"],
            json!("plasticity_reset")
        );
        let after_global_reset = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({ "action": "plasticity" }),
            &AuthContext::Master,
        );
        assert_eq!(
            after_global_reset["structuredContent"]["plasticity"]["total_tracked_edges"],
            json!(0)
        );
    }

    #[test]
    fn test_phase46_prospective_prefetch_and_wave2_mcp_tools_scoped_zero_writes() {
        // 1. Schema verification for panyaforge_prospective_prefetch & hippo wave2 action.
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 50, "expected exactly 50 brain MCP tools");

        let pref_def = defs
            .iter()
            .find(|d| d["name"] == "panyaforge_prospective_prefetch")
            .expect("panyaforge_prospective_prefetch definition must exist");
        assert_eq!(pref_def["annotations"]["readOnlyHint"], json!(true));
        assert_eq!(pref_def["annotations"]["idempotentHint"], json!(true));
        assert_eq!(pref_def["inputSchema"]["required"], json!(["query"]));
        let pref_props = &pref_def["inputSchema"]["properties"];
        assert_eq!(pref_props["query"]["type"], json!("string"));
        assert_eq!(
            pref_props["query"]["maxLength"],
            json!(crate::rag::MAX_PROSPECTIVE_QUERY_BYTES)
        );
        assert_eq!(pref_props["active_file"]["type"], json!("string"));
        assert_eq!(
            pref_props["active_file"]["maxLength"],
            json!(crate::rag::MAX_ACTIVE_FILE_BYTES)
        );
        assert_eq!(pref_props["namespace"]["type"], json!("string"));
        assert_eq!(pref_props["top_k"]["type"], json!("integer"));
        assert_eq!(pref_props["top_k"]["minimum"], json!(1));
        assert_eq!(
            pref_props["top_k"]["maximum"],
            json!(crate::rag::MAX_PROSPECTIVE_TOP_K)
        );
        assert_eq!(
            pref_props["top_k"]["default"],
            json!(crate::rag::DEFAULT_PROSPECTIVE_TOP_K)
        );
        assert_eq!(pref_props["include_code_impact"]["type"], json!("boolean"));
        assert_eq!(pref_props["include_code_impact"]["default"], json!(true));
        assert_eq!(pref_props["include_workflows"]["type"], json!("boolean"));
        assert_eq!(pref_props["include_workflows"]["default"], json!(true));
        assert_eq!(pref_props["as_of"]["type"], json!("string"));

        let hippo_def = defs
            .iter()
            .find(|d| d["name"] == "panyaforge_hippo_graph")
            .expect("panyaforge_hippo_graph definition must exist");
        let hippo_actions: Vec<&str> = hippo_def["inputSchema"]["properties"]["action"]["enum"]
            .as_array()
            .expect("hippo action enum must be array")
            .iter()
            .filter_map(Value::as_str)
            .collect();
        assert!(
            hippo_actions.contains(&"wave2"),
            "panyaforge_hippo_graph action enum must contain 'wave2': {hippo_actions:?}"
        );

        // 2. Seed two distinct namespaces without persisting any RAG/graph index files.
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Acme Payment Gateway Architecture",
                "content": "AcmeGateway routes PaymentLedger settlements through VaultSigner using mTLS.",
                "kind": "decision",
                "namespace": "work"
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "VaultSigner Rotation Runbook",
                "content": "VaultSigner rotates HardwareHsm certificates every 30 days after staging soak.",
                "kind": "procedural",
                "namespace": "work",
                "pinned": true
            }),
        );
        call_ok(
            &paths,
            "panyaforge_brain_remember",
            json!({
                "title": "Weekend Rooftop Garden",
                "content": "WeekendGarden grows ThaiBasil and CherryTomatoes on the rooftop terrace.",
                "kind": "semantic",
                "namespace": "personal"
            }),
        );

        let assert_zero_index_writes = |context: &str| {
            assert!(
                !crate::graphrag::hippo::hippo_dual_graph_path(&paths).exists(),
                "{context}: must NEVER write hippo_dual_graph.json"
            );
            assert!(
                !crate::graphrag::graph::graph_file_path(&paths).exists(),
                "{context}: must NEVER write graph.json"
            );
            assert!(
                !crate::rag::bm25::bm25_index_path(&paths).exists(),
                "{context}: must NEVER write bm25 index"
            );
            assert!(
                !crate::rag::vector::vector_index_path(&paths).exists(),
                "{context}: must NEVER write vector index"
            );
            assert!(
                !crate::graphrag::hippo::synaptic_weights_path(&paths).exists(),
                "{context}: must NEVER write synaptic_weights.json"
            );
        };
        assert_zero_index_writes("after seeding memories");

        let work_ro = AuthContext::Guest {
            token_id: "tok-p46-work-ro".to_string(),
            label: "work-ro".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        let empty_ro = AuthContext::Guest {
            token_id: "tok-p46-empty-ro".to_string(),
            label: "empty-ro".to_string(),
            scopes: vec![],
            permission: TokenPermission::ReadOnly,
        };

        // 3. ReadOnly scoped guest on panyaforge_prospective_prefetch:
        //    - works, sets code_blast_hint.omitted_for_scope == true on active_file
        //    - leaks ZERO personal namespace content
        //    - performs ZERO disk writes.
        let pref_res = call_scoped_ok(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({
                "query": "AcmeGateway PaymentLedger HardwareHsm rotation",
                "active_file": "src/payments/gateway.rs",
                "top_k": 5,
                "include_code_impact": true,
                "include_workflows": true
            }),
            &work_ro,
        );
        let pref_sc = &pref_res["structuredContent"];
        assert_eq!(pref_sc["active_file"], json!("src/payments/gateway.rs"));
        assert_eq!(pref_sc["persisted"], json!(false));
        assert!(pref_sc["sufficiency_before"].is_object());
        assert!(pref_sc["sufficiency_after"].is_object());
        assert!(pref_sc["next_hop_passages"].is_array());
        assert!(pref_sc["predicted_latent_links"].is_array());
        assert!(pref_sc["decision_warnings"].is_array());
        assert!(pref_sc["workflow_and_rule_hints"].is_array());
        assert!(pref_sc["anticipatory_brief_en"].is_string());
        assert!(pref_sc["anticipatory_brief_th"].is_string());
        assert_eq!(
            pref_sc["code_blast_hint"]["omitted_for_scope"],
            json!(true),
            "scoped guest with active_file must have omitted_for_scope == true: {pref_sc}"
        );
        for hit in pref_sc["next_hop_passages"].as_array().unwrap() {
            assert_eq!(
                hit["namespace"],
                json!("work"),
                "prospective prefetch must never return cross-scope passages: {hit}"
            );
        }
        for hint in pref_sc["workflow_and_rule_hints"].as_array().unwrap() {
            assert_eq!(
                hint["namespace"],
                json!("work"),
                "prospective prefetch must never return cross-scope workflow hints: {hint}"
            );
        }
        let pref_serialized = serde_json::to_string(&pref_res).unwrap();
        for forbidden_term in [
            "WeekendGarden",
            "ThaiBasil",
            "CherryTomatoes",
            "rooftop terrace",
        ] {
            assert!(
                !pref_serialized.contains(forbidden_term),
                "prospective prefetch leaked personal term '{forbidden_term}': {pref_serialized}"
            );
        }
        assert_zero_index_writes("after guest prospective prefetch");

        // Cross-scope query still leaks zero personal content.
        let pref_cross = call_scoped_ok(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({
                "query": "WeekendGarden ThaiBasil CherryTomatoes",
                "top_k": 5
            }),
            &work_ro,
        );
        for hit in pref_cross["structuredContent"]["next_hop_passages"]
            .as_array()
            .unwrap()
        {
            assert_eq!(hit["namespace"], json!("work"));
        }
        let pref_cross_json = serde_json::to_string(&pref_cross).unwrap();
        assert!(
            !pref_cross_json.contains("rooftop terrace")
                && !pref_cross_json.contains("Weekend Rooftop Garden"),
            "cross-scope prospective prefetch must never leak personal passages"
        );

        // Fail-closed out-of-scope explicit namespace & empty-scope guest.
        let pref_oos_err = call_scoped_err(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({
                "query": "WeekendGarden",
                "namespace": "personal"
            }),
            &work_ro,
        );
        assert!(
            pref_oos_err.contains("forbidden"),
            "out-of-scope namespace must fail closed on prospective prefetch: {pref_oos_err}"
        );
        let pref_empty_err = call_scoped_err(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({ "query": "AcmeGateway" }),
            &empty_ro,
        );
        assert!(
            pref_empty_err.contains("forbidden"),
            "empty-scope guest must fail closed on prospective prefetch: {pref_empty_err}"
        );

        // Validation bounds on prospective prefetch.
        let empty_q_err = call_scoped_err(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({ "query": "   " }),
            &work_ro,
        );
        assert!(empty_q_err.contains("query"));
        let oversized_q = "a".repeat(crate::rag::MAX_PROSPECTIVE_QUERY_BYTES + 1);
        let oversized_q_err = call_scoped_err(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({ "query": oversized_q }),
            &work_ro,
        );
        assert!(oversized_q_err.contains("query"));
        let oversized_af = "x".repeat(crate::rag::MAX_ACTIVE_FILE_BYTES + 1);
        let oversized_af_err = call_scoped_err(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({ "query": "AcmeGateway", "active_file": oversized_af }),
            &work_ro,
        );
        assert!(oversized_af_err.contains("active_file"));

        // 4. ReadOnly scoped guest on panyaforge_hippo_graph(action="wave2"):
        //    - works, strictly scoped, ZERO cross-scope leakage, ZERO disk writes.
        let wave2_res = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "wave2",
                "query": "AcmeGateway PaymentLedger HardwareHsm",
                "top_k": 5
            }),
            &work_ro,
        );
        let wave2_sc = &wave2_res["structuredContent"];
        assert_eq!(wave2_sc["action"], json!("wave2"));
        assert_eq!(wave2_sc["persisted"], json!(false));
        assert!(wave2_sc["sufficiency_before"].is_object());
        assert!(wave2_sc["sufficiency_after"].is_object());
        assert!(wave2_sc["hits"].is_array());
        assert!(wave2_sc["trace_en"].is_string());
        assert!(wave2_sc["trace_th"].is_string());
        for hit in wave2_sc["hits"].as_array().unwrap() {
            assert_eq!(
                hit["namespace"],
                json!("work"),
                "wave2 must never return cross-scope hits: {hit}"
            );
        }
        let wave2_json = serde_json::to_string(&wave2_res).unwrap();
        for forbidden_term in [
            "WeekendGarden",
            "ThaiBasil",
            "CherryTomatoes",
            "rooftop terrace",
        ] {
            assert!(
                !wave2_json.contains(forbidden_term),
                "wave2 leaked personal term '{forbidden_term}': {wave2_json}"
            );
        }

        // Cross-scope wave2 query leaks zero personal content.
        let wave2_cross = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "wave2",
                "query": "WeekendGarden ThaiBasil CherryTomatoes",
                "top_k": 5
            }),
            &work_ro,
        );
        for hit in wave2_cross["structuredContent"]["hits"].as_array().unwrap() {
            assert_eq!(hit["namespace"], json!("work"));
        }
        let wave2_cross_json = serde_json::to_string(&wave2_cross).unwrap();
        assert!(
            !wave2_cross_json.contains("rooftop terrace")
                && !wave2_cross_json.contains("Weekend Rooftop Garden"),
            "cross-scope wave2 query must never leak personal passages"
        );

        // Fail-closed out-of-scope explicit namespace & empty-scope guest for wave2.
        let wave2_oos_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "wave2",
                "query": "WeekendGarden",
                "namespace": "personal"
            }),
            &work_ro,
        );
        assert!(
            wave2_oos_err.contains("forbidden"),
            "out-of-scope namespace must fail closed on wave2: {wave2_oos_err}"
        );
        let wave2_empty_err = call_scoped_err(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "wave2",
                "query": "AcmeGateway"
            }),
            &empty_ro,
        );
        assert!(
            wave2_empty_err.contains("forbidden"),
            "empty-scope guest must fail closed on wave2: {wave2_empty_err}"
        );

        // 5. Unscoped Master caller succeeds on both tools with zero disk writes.
        let master_pref = call_scoped_ok(
            &paths,
            "panyaforge_prospective_prefetch",
            json!({
                "query": "AcmeGateway PaymentLedger",
                "active_file": "src/payments/gateway.rs",
                "top_k": 5
            }),
            &AuthContext::Master,
        );
        if master_pref["structuredContent"]["code_blast_hint"].is_object() {
            assert_eq!(
                master_pref["structuredContent"]["code_blast_hint"]["omitted_for_scope"],
                json!(false)
            );
        }
        let master_wave2 = call_scoped_ok(
            &paths,
            "panyaforge_hippo_graph",
            json!({
                "action": "wave2",
                "query": "AcmeGateway PaymentLedger",
                "top_k": 5
            }),
            &AuthContext::Master,
        );
        assert_eq!(master_wave2["structuredContent"]["action"], json!("wave2"));
        assert_eq!(master_wave2["structuredContent"]["persisted"], json!(false));

        assert_zero_index_writes("after all phase 46 mcp prospective & wave2 checks");
    }
}
