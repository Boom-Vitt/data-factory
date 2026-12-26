//! MCP Tool Definitions & Handlers for PanyaForge Universal Second Brain,
//! Hybrid RAG, Knowledge Graph / GraphRAG, and Brain-to-Factory Bridge.
//!
//! Designed to plug directly into `crate::mcp` (stdio and Streamable HTTP `/mcp`)
//! so any MCP-capable AI client (Claude Code, Codex, Cursor, Antigravity,
//! Gemini CLI, Windsurf, etc.) can read/write cross-AI memory, retrieve cited
//! token-budgeted context, traverse knowledge graphs, synthesize fine-tuning
//! datasets, and run RAG/GraphRAG evaluations.

use crate::brain::types::{
    BrainDatasetExportConfig, BrainDatasetFormat, BrainDocKind, BrainIngestConfig,
    GraphQueryRequest, GraphQueryResponse, MemoryKind, RagEvalCase, RagHit, RagQueryRequest,
    RecallQuery, RememberRequest, RetrievalMode,
};
use crate::config::StorePaths;
use serde_json::{json, Map, Value};
use std::collections::{BTreeMap, HashSet};
use std::path::{Component, Path};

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

/// Returns JSON-Schema MCP tool definitions for all 24 Universal Second Brain,
/// Hybrid RAG, GraphRAG, Unified Search, and Brain-to-Factory Bridge tools.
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
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_forget",
            "description": "Delete an explicit memory from PanyaForge's Universal Second Brain by its ID.",
            "inputSchema": {
                "type": "object",
                "required": ["id"],
                "properties": {
                    "id": {
                        "type": "string",
                        "description": "Exact ID of the memory item to delete"
                    }
                }
            }
        }),
        json!({
            "name": "panyaforge_brain_update",
            "description": "Update an existing explicit memory in PanyaForge's Universal Second Brain by ID (partial patch of content, title, kind, namespace, tags, importance, or pinned state) with automatic secret redaction and real-time corpus/RAG synchronization.",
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
    ]
}

/// Dispatches an MCP `tools/call` invocation if `name` is one of the 24
/// Second Brain / Hybrid RAG / GraphRAG / Unified Search / Bridge tools.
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
    let outcome = match name {
        "panyaforge_brain_remember" => handle_brain_remember(paths, args),
        "panyaforge_brain_remember_batch" => handle_brain_remember_batch(paths, args),
        "panyaforge_brain_recall" => handle_brain_recall(paths, args),
        "panyaforge_brain_forget" => handle_brain_forget(paths, args),
        "panyaforge_brain_update" => handle_brain_update(paths, args),
        "panyaforge_brain_ingest" => handle_brain_ingest(paths, args),
        "panyaforge_brain_timeline" => handle_brain_timeline(paths, args),
        "panyaforge_brain_overview" => handle_brain_overview(paths),
        "panyaforge_brain_conflicts" => handle_brain_conflicts(paths, args),
        "panyaforge_rag_index" => handle_rag_index(paths),
        "panyaforge_rag_query" => handle_rag_query(paths, args),
        "panyaforge_rag_pack" => handle_rag_pack(paths, args),
        "panyaforge_rag_similar" => handle_rag_similar(paths, args),
        "panyaforge_graph_build" => handle_graph_build(paths),
        "panyaforge_graph_query" => handle_graph_query(paths, args),
        "panyaforge_graph_neighbors" => handle_graph_neighbors(paths, args),
        "panyaforge_graph_path" => handle_graph_path(paths, args),
        "panyaforge_graph_communities" => handle_graph_communities(paths, args),
        "panyaforge_graph_bridges" => handle_graph_bridges(paths, args),
        "panyaforge_bridge_export_dataset" => handle_bridge_export_dataset(paths, args),
        "panyaforge_bridge_export_mcp_sft" => handle_bridge_export_mcp_sft(paths, args),
        "panyaforge_bridge_eval" => handle_bridge_eval(paths, args),
        "panyaforge_bridge_compare_modes" => handle_bridge_compare_modes(paths, args),
        "panyaforge_unified_search" => handle_unified_search(paths, args),
        _ => return None,
    };

    Some(outcome.map_err(|err| crate::redact::redact(&err)))
}

// ============================================================================
// Tool Handlers
// ============================================================================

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

fn handle_brain_remember(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let req = parse_remember_request(args)?;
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

fn handle_brain_recall(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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

    let query = RecallQuery {
        query: query_text,
        namespace,
        kind,
        tags,
        source_agent,
        pinned_only,
        top_k,
        include_expired,
    };

    let hits = crate::brain::recall(paths, &query).map_err(|e| format!("recall failed: {e}"))?;
    tool_structured_result(json!({
        "query": query.query,
        "top_k": top_k,
        "total_hits": hits.len(),
        "hits": hits,
    }))
}

fn handle_brain_forget(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let id = require_non_empty_string(args, "id")?;
    let chunk_ids = collect_memory_chunk_ids(paths, id);
    let deleted = crate::brain::forget(paths, id).map_err(|e| format!("forget failed: {e}"))?;
    let mut corpus_removed = false;
    let mut rag_removed = false;
    if deleted {
        corpus_removed =
            crate::brain::ingest::remove_memory_from_corpus(paths, id).unwrap_or(false);
        for chunk_id in chunk_ids {
            if crate::rag::remove_chunk_from_indexes(paths, &chunk_id).unwrap_or(false) {
                rag_removed = true;
            }
        }
    }
    tool_structured_result(json!({
        "id": id,
        "deleted": deleted,
        "corpus_removed": corpus_removed,
        "rag_removed": rag_removed,
    }))
}

fn handle_brain_update(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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

    let old_chunk_ids = collect_memory_chunk_ids(paths, id);

    let patch = crate::brain::memory::UpdateMemoryRequest {
        content,
        title,
        kind,
        namespace,
        tags,
        importance,
        pinned,
    };

    let updated = crate::brain::memory::update_memory(paths, id, patch)
        .map_err(|e| format!("update memory failed: {e}"))?;

    let Some(item) = updated else {
        return tool_structured_result(json!({
            "id": id,
            "updated": false,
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

fn handle_brain_timeline(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let namespace = optional_string(args, "namespace")?;
    let limit = optional_usize_clamped(args, "limit", DEFAULT_TIMELINE_LIMIT, 1, MAX_TIMELINE_LIMIT)?;

    let entries = crate::brain::build_timeline(paths, namespace, limit)
        .map_err(|e| format!("timeline failed: {e}"))?;
    tool_structured_result(json!({
        "namespace": namespace,
        "limit": limit,
        "count": entries.len(),
        "entries": entries,
    }))
}

fn handle_brain_overview(paths: &StorePaths) -> Result<Value, String> {
    let overview =
        crate::brain::brain_overview(paths).map_err(|e| format!("brain overview failed: {e}"))?;
    let value =
        serde_json::to_value(&overview).map_err(|e| format!("serialize overview failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_brain_conflicts(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let namespace = optional_string(args, "namespace")?;
    let threshold = optional_f64_clamped(
        args,
        "threshold",
        DEFAULT_CONFLICT_THRESHOLD,
        MIN_CONFLICT_THRESHOLD,
        MAX_CONFLICT_THRESHOLD,
    )?;

    let conflicts = crate::brain::memory::find_potential_conflicts(paths, namespace, threshold)
        .map_err(|e| format!("brain conflicts failed: {e}"))?;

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

fn handle_rag_query(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let req = parse_rag_query_request(args)?;
    let resp = crate::rag::query_rag(paths, &req).map_err(|e| format!("rag query failed: {e}"))?;
    let value =
        serde_json::to_value(&resp).map_err(|e| format!("serialize rag query failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_rag_pack(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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
    let rag_resp =
        crate::rag::query_rag(paths, &rag_req).map_err(|e| format!("rag pack query failed: {e}"))?;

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
    let graph_resp = crate::graphrag::query_graphrag(paths, &graph_req)
        .map_err(|e| format!("rag pack graph query failed: {e}"))?;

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

fn handle_rag_similar(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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

    let matches = crate::rag::similar_chunks(paths, chunk_id, top_k, min_similarity)
        .map_err(|e| format!("rag similar failed: {e}"))?;

    let results: Vec<Value> = matches
        .into_iter()
        .map(|(chunk, similarity)| {
            json!({
                "chunk": chunk,
                "similarity": similarity,
            })
        })
        .collect();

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

fn handle_graph_query(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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

    let resp = crate::graphrag::query_graphrag(paths, &req)
        .map_err(|e| format!("graph query failed: {e}"))?;
    let value =
        serde_json::to_value(&resp).map_err(|e| format!("serialize graph query failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_graph_neighbors(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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

    let (entities, edges) =
        crate::graphrag::get_entity_neighbors(paths, entity, max_hops, max_nodes)
            .map_err(|e| format!("graph neighbors failed: {e}"))?;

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

fn handle_graph_path(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let from = require_non_empty_string(args, "from")?;
    let to = require_non_empty_string(args, "to")?;
    let max_hops = optional_usize_clamped(
        args,
        "max_hops",
        MAX_MAX_HOPS,
        MIN_MAX_HOPS,
        MAX_MAX_HOPS,
    )?;

    let result = crate::graphrag::find_entity_path(paths, from, to, max_hops)
        .map_err(|e| format!("graph path failed: {e}"))?;
    let value =
        serde_json::to_value(&result).map_err(|e| format!("serialize graph path failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_graph_communities(
    paths: &StorePaths,
    args: &Map<String, Value>,
) -> Result<Value, String> {
    let limit = optional_usize_clamped(
        args,
        "limit",
        DEFAULT_COMMUNITIES_LIMIT,
        1,
        MAX_COMMUNITIES_LIMIT,
    )?;

    let communities = crate::graphrag::list_communities(paths, limit)
        .map_err(|e| format!("graph communities failed: {e}"))?;
    tool_structured_result(json!({
        "limit": limit,
        "count": communities.len(),
        "communities": communities,
    }))
}

fn handle_graph_bridges(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let limit =
        optional_usize_clamped(args, "limit", DEFAULT_BRIDGES_LIMIT, 1, MAX_BRIDGES_LIMIT)?;
    let seed_query = optional_string(args, "seed_query")?;

    let snapshot = crate::graphrag::load_or_build_graph(paths)
        .map_err(|e| format!("graph bridges failed to load graph: {e}"))?;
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
        Some(raw) => Some(validate_output_dir(raw)?),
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

    let result = crate::bridge::export_brain_dataset(paths, &cfg)
        .map_err(|e| format!("bridge dataset export failed: {e}"))?;
    let value = serde_json::to_value(&result)
        .map_err(|e| format!("serialize bridge dataset export failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_bridge_export_mcp_sft(
    paths: &StorePaths,
    args: &Map<String, Value>,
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
        Some(raw) => Some(validate_output_dir(raw)?),
        None => None,
    };

    let result = crate::bridge::datasets::export_mcp_tool_calling_dataset(
        paths,
        namespace,
        max_examples,
        output_dir.as_deref().map(Path::new),
    )
    .map_err(|e| format!("bridge MCP SFT export failed: {e}"))?;
    let value = serde_json::to_value(&result)
        .map_err(|e| format!("serialize bridge MCP SFT export failed: {e}"))?;
    tool_structured_result(value)
}

fn handle_bridge_eval(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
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
            let generated = crate::bridge::generate_self_eval_cases(paths, max_cases)
                .map_err(|e| format!("failed to generate self-eval cases: {e}"))?;
            (generated, true)
        }
        Some(_) => {
            return Err("argument 'cases' must be an array of evaluation case objects".to_string());
        }
    };

    let report = crate::bridge::evaluate_rag_cases(paths, &cases, mode, top_k)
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
) -> Result<Value, String> {
    let top_k = optional_usize_clamped(args, "top_k", DEFAULT_EVAL_TOP_K, MIN_TOP_K, MAX_TOP_K)?;
    let max_cases = optional_usize_clamped(
        args,
        "max_cases",
        DEFAULT_COMPARE_MAX_CASES,
        1,
        MAX_COMPARE_MAX_CASES,
    )?;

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

fn handle_unified_search(paths: &StorePaths, args: &Map<String, Value>) -> Result<Value, String> {
    let query = require_non_empty_string(args, "query")?;
    let limit = optional_usize_clamped(args, "limit", DEFAULT_TOP_K, MIN_TOP_K, MAX_TOP_K)?;

    let payload = crate::search::unified_search(paths, query, limit)
        .map_err(|e| format!("unified search failed: {e}"))?;

    tool_structured_result(payload)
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

fn redact_json_value(value: &mut Value) {
    match value {
        Value::String(s) => {
            let (redacted, count) = crate::redact::redact_secrets(s);
            if count > 0 {
                *s = redacted;
            }
        }
        Value::Array(items) => {
            for item in items {
                redact_json_value(item);
            }
        }
        Value::Object(map) => {
            let keys_to_redact: Vec<(String, String)> = map
                .keys()
                .filter_map(|k| {
                    let (redacted, count) = crate::redact::redact_secrets(k);
                    if count > 0 {
                        Some((k.clone(), redacted))
                    } else {
                        None
                    }
                })
                .collect();
            for (old_key, new_key) in keys_to_redact {
                if let Some(val) = map.remove(&old_key) {
                    map.insert(new_key, val);
                }
            }
            for val in map.values_mut() {
                redact_json_value(val);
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

fn validate_output_dir(raw: &str) -> Result<String, String> {
    reject_nul_bytes(raw, "output_dir")?;
    if Path::new(raw)
        .components()
        .any(|c| matches!(c, Component::ParentDir))
    {
        return Err("argument 'output_dir' must not contain '..' path traversal".to_string());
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

    #[test]
    fn test_brain_tool_definitions_count_uniqueness_and_schema_validity() {
        let defs = brain_tool_definitions();
        assert_eq!(defs.len(), 24, "expected exactly 24 brain MCP tools");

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
            "panyaforge_graph_build",
            "panyaforge_graph_query",
            "panyaforge_graph_neighbors",
            "panyaforge_graph_path",
            "panyaforge_graph_communities",
            "panyaforge_graph_bridges",
            "panyaforge_bridge_export_dataset",
            "panyaforge_bridge_export_mcp_sft",
            "panyaforge_bridge_eval",
            "panyaforge_bridge_compare_modes",
            "panyaforge_unified_search",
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
        let fake_secret = "sk-proj-secretTokenValue1234567890abcdef";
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
        let fake_secret = "sk-proj-batchSecretToken9876543210abcdef";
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
        let fake_secret = "sk-proj-updateSecretToken1234567890abcdef";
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

        let session_secret = "sk-proj-SessionSecretToken1234567890abcd";
        let memory_secret = "ghp_MemorySecretToken1234567890abcdef";
        let rag_secret = "hf_RagSecretToken1234567890abcdef";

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

        let sk_secret = "sk-proj-ErrorLeakSecret1234567890abcdef";
        let ghp_secret = "ghp_ErrorLeakSecretToken1234567890abcdef";
        let aws_secret = "AKIA1234567890ABCDEF";
        let hf_secret = "hf_ErrorLeakSecretToken1234567890";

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
}
