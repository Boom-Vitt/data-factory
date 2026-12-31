//! CLI subcommands and runners for PanyaForge Living AI Second Brain, Hybrid RAG,
//! Knowledge Graph / GraphRAG, and Knowledge-to-Model Distillation workflows.

use crate::brain::types::{
    BrainDatasetExportConfig, BrainDatasetFormat, BrainIngestConfig, EmbeddingConfig, EntityType,
    GraphQueryRequest, MemoryKind, RagEvalCase, RagQueryRequest, RecallQuery, RememberRequest,
    RetrievalMode,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::{brain, bridge, corpus, graphrag, rag};
use anyhow::{bail, Context, Result};
use clap::Subcommand;
use serde::Serialize;
use serde_json::json;
use std::collections::HashMap;
use std::fs;
use std::path::{Path, PathBuf};

const SNIPPET_MAX_CHARS: usize = 180;

#[derive(Subcommand, Debug)]
pub enum BrainCommand {
    /// Save an explicit memory into the Second Brain vault
    Remember {
        /// Memory content to store
        content: String,
        /// Optional short title (auto-derived when omitted)
        #[arg(long)]
        title: Option<String>,
        /// Memory kind: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, bookmark
        #[arg(long, default_value = "semantic")]
        kind: String,
        /// Memory namespace
        #[arg(long, default_value = "default")]
        namespace: String,
        /// Optional tags (repeatable)
        #[arg(long)]
        tags: Vec<String>,
        /// Optional source agent name (e.g. claude, codex, cursor)
        #[arg(long)]
        agent: Option<String>,
        /// Optional importance score in [0.0, 1.0]
        #[arg(long)]
        importance: Option<f32>,
        /// Pin this memory so it does not decay in recall ranking
        #[arg(long)]
        pin: bool,
        /// Optional expiry TTL in days
        #[arg(long)]
        ttl_days: Option<u32>,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Recall explicit memories matching a query and optional metadata filters
    Recall {
        /// Search query (Thai, English, or code terms)
        query: String,
        /// Filter to a specific namespace
        #[arg(long)]
        namespace: Option<String>,
        /// Filter to a specific memory kind
        #[arg(long)]
        kind: Option<String>,
        /// Maximum number of memories to return
        #[arg(long, default_value_t = 10)]
        top_k: usize,
        /// Only return pinned memories
        #[arg(long)]
        pinned_only: bool,
        /// Emit results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Delete an explicit memory from the Second Brain vault by ID
    Forget {
        /// Memory ID (e.g. mem-...)
        id: String,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Pin or unpin an explicit memory by ID
    Pin {
        /// Memory ID (e.g. mem-...)
        id: String,
        /// Unpin the memory instead of pinning it
        #[arg(long)]
        unpin: bool,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Ingest sessions, memories, OCR/ASR stores, and local folders into the Second Brain
    Ingest {
        /// Local file or directory paths to ingest (repeatable)
        #[arg(long)]
        path: Vec<String>,
        /// Target namespace for ingested files
        #[arg(long, default_value = "default")]
        namespace: String,
        /// Skip ingesting collected AI conversation sessions
        #[arg(long)]
        no_sessions: bool,
        /// Skip ingesting explicit memories
        #[arg(long)]
        no_memories: bool,
        /// Skip ingesting OCR/ASR datasets
        #[arg(long)]
        no_ocr_asr: bool,
        /// Force re-chunking even when content hashes match
        #[arg(long)]
        force: bool,
        /// Skip rebuilding the Hybrid RAG index after ingestion
        #[arg(long)]
        skip_rag: bool,
        /// Skip rebuilding the Knowledge Graph after ingestion
        #[arg(long)]
        skip_graph: bool,
        /// Emit report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Show the chronological Second Brain activity timeline
    Timeline {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of timeline entries to display
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Emit timeline as JSON
        #[arg(long)]
        json: bool,
    },
    /// Show Second Brain, Hybrid RAG, and Knowledge Graph status overview
    Status {
        /// Emit overview as JSON
        #[arg(long)]
        json: bool,
    },
    /// Synchronize Second Brain corpus, Hybrid RAG index, and Knowledge Graph in one step
    Sync {
        /// Local file or directory paths to sync (repeatable)
        #[arg(long)]
        path: Vec<String>,
        /// Target namespace for synced files
        #[arg(long, default_value = "default")]
        namespace: String,
        /// Force re-indexing even when content hashes match
        #[arg(long)]
        force: bool,
        /// Emit sync report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Prune ingested local-file documents whose source paths no longer exist on disk
    Prune {
        /// Emit prune result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Detect near-duplicate or potentially conflicting memories
    Conflicts {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Minimum Jaccard similarity threshold (0.25..=0.99)
        #[arg(long, default_value_t = 0.55)]
        threshold: f64,
        /// Emit conflicts as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export active memories as YAML-frontmatter Markdown
    ExportMd {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Optional output file path (prints to stdout when omitted)
        #[arg(long)]
        out: Option<String>,
    },
    /// Export all Second Brain memories and documents into a portable JSON backup bundle
    Backup {
        /// Output file path for the backup bundle
        #[arg(long)]
        out: String,
        /// Emit backup bundle as JSON
        #[arg(long)]
        json: bool,
    },
    /// Merge-restore a portable Second Brain JSON backup bundle
    Restore {
        /// Path to the backup bundle JSON file
        #[arg(long)]
        file: String,
        /// Emit restore summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Update fields of an existing explicit memory by ID and sync it to the corpus
    Update {
        /// Memory ID (e.g. mem-...)
        id: String,
        /// Updated memory content
        #[arg(long)]
        content: Option<String>,
        /// Updated short title
        #[arg(long)]
        title: Option<String>,
        /// Updated memory kind: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, bookmark
        #[arg(long)]
        kind: Option<String>,
        /// Updated memory namespace
        #[arg(long)]
        namespace: Option<String>,
        /// Updated tags (repeatable)
        #[arg(long)]
        tags: Option<Vec<String>>,
        /// Updated importance score in [0.0, 1.0]
        #[arg(long)]
        importance: Option<f32>,
        /// Pin or unpin the memory (true or false)
        #[arg(long)]
        pin: Option<bool>,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// List active memory tags with their occurrence counts
    Tags {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Emit tag counts as JSON
        #[arg(long)]
        json: bool,
    },
    /// Build a scoped, injection-safe Second Brain session-start briefing
    Start {
        /// Optional current task description used to rank relevant lessons and bug fixes
        #[arg(long)]
        task: Option<String>,
        /// Optional scope/namespace filter (defaults to "default")
        #[arg(long)]
        scope: Option<String>,
        /// Optional output language ("en" or "th"; auto-detected from task if omitted)
        #[arg(long)]
        lang: Option<String>,
        /// Maximum number of standing rules to include (clamped to 1..=30)
        #[arg(long)]
        max_rules: Option<usize>,
        /// Optional token budget (128..=2000) to also render a compact system-prompt preamble
        #[arg(long)]
        compact_tokens: Option<usize>,
        /// Emit briefing as JSON
        #[arg(long)]
        json: bool,
    },
    /// Scan collected sessions for user corrections and draft standing rules/lessons offline
    Learn {
        /// Maximum number of unseen correction candidates to scan
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Persist drafted rules/lessons to brain/drafts.jsonl (default is dry-run)
        #[arg(long)]
        commit: bool,
        /// Emit scan report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Review pending learning drafts (list, approve, reject, export, clear)
    Review {
        /// Action: list, approve, reject, export, clear
        #[arg(long, default_value = "list")]
        action: String,
        /// Draft ID (required for approve and reject)
        #[arg(long)]
        id: Option<String>,
        /// Optional scope/namespace filter (for list, export, clear)
        #[arg(long)]
        scope: Option<String>,
        /// Optional edited title when approving a draft
        #[arg(long)]
        title: Option<String>,
        /// Optional edited content when approving a draft
        #[arg(long)]
        content: Option<String>,
        /// Render Thai checklist when exporting drafts
        #[arg(long)]
        thai: bool,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Verify a verbatim quote or audit all memory quotes against Second Brain sources
    VerifyQuote {
        /// Memory ID whose stored quote/content should be verified
        #[arg(long)]
        memory_id: Option<String>,
        /// Raw verbatim quote to verify directly against allowed sources
        #[arg(long)]
        quote: Option<String>,
        /// Optional source hint (document ID, path, or session) when verifying a raw quote
        #[arg(long)]
        source: Option<String>,
        /// Audit all active memories carrying a stored quote
        #[arg(long)]
        audit_all: bool,
        /// Emit verification result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Manage excluded folders (list, add, remove, or deep purge everywhere)
    Exclude {
        /// Folder path to add, remove, or purge (lists excluded folders when omitted)
        folder: Option<String>,
        /// Remove the folder from the exclusion list
        #[arg(long)]
        remove: bool,
        /// Add the folder to the exclusion list and purge derived docs, chunks, RAG entries, and drafts
        #[arg(long)]
        purge: bool,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Manage scoped guest bearer tokens for remote/MCP access (list, create, revoke, rotate)
    Token {
        /// Action: list, create, revoke, rotate
        #[arg(long, default_value = "list")]
        action: String,
        /// Human-readable token label (required for create; fallback target for revoke/rotate)
        #[arg(long)]
        label: Option<String>,
        /// Allowed scope/namespace for a created token (repeatable)
        #[arg(long)]
        scope: Vec<String>,
        /// Grant read-write permission instead of read-only when creating a token
        #[arg(long)]
        read_write: bool,
        /// Optional expiry TTL in days (1..=3650) when creating a token
        #[arg(long)]
        ttl_days: Option<u32>,
        /// Token ID (for revoke or rotate)
        #[arg(long)]
        id: Option<String>,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Import a plain-Markdown notes vault into PanyaForge Brain (Obsidian & legacy-compatible)
    IngestNoseknows {
        /// Explicit Markdown vault directory path (falls back to legacy ~/.noseknows when omitted)
        #[arg(long)]
        path: Option<String>,
        /// Disable secret/PII redaction during Markdown vault ingestion
        #[arg(long)]
        no_redact: bool,
        /// Emit ingestion report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export PanyaForge Brain memories/docs as portable Obsidian-compatible Markdown notes
    ExportNoseknows {
        /// Output directory for exported Markdown notes (writes into <out_dir>/notes)
        #[arg(long)]
        out_dir: String,
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Also export ingested non-memory documents
        #[arg(long)]
        include_docs: bool,
        /// Disable secret redaction during export
        #[arg(long)]
        no_redact: bool,
        /// Emit export report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Watch vault/repo folders and incrementally sync Second Brain RAG & Knowledge Graph
    Watch {
        /// Folders or files to watch (uses saved watch config when omitted)
        #[arg(long = "path")]
        paths: Vec<String>,
        /// Namespace for ingested files
        #[arg(long, default_value = "default")]
        namespace: String,
        /// Run one incremental delta sync pass and exit (default when max_ticks == 1)
        #[arg(long)]
        once: bool,
        /// Poll interval in seconds for multi-tick watching
        #[arg(long, default_value_t = 5)]
        interval_secs: u64,
        /// Maximum watch ticks before exiting (default 1 when --once, else 0 = run until Ctrl-C)
        #[arg(long)]
        max_ticks: Option<usize>,
        /// Save watch configuration to brain/watch_config.json
        #[arg(long)]
        save: bool,
        /// Emit report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Multi-agent shared working memory blackboard (list, post, resolve, prune)
    Blackboard {
        /// Action: list, post, resolve, prune
        #[arg(long, default_value = "list")]
        action: String,
        /// Scope/namespace filter or target
        #[arg(long)]
        scope: Option<String>,
        /// Agent name posting or resolving the entry
        #[arg(long)]
        agent: Option<String>,
        /// Entry kind: finding, task_claim, warning, artifact, question
        #[arg(long)]
        kind: Option<String>,
        /// Entry title (for post)
        #[arg(long)]
        title: Option<String>,
        /// Entry content (for post)
        #[arg(long)]
        content: Option<String>,
        /// Entry ID (for resolve)
        #[arg(long)]
        id: Option<String>,
        /// Lease TTL in minutes (for post, default 240)
        #[arg(long)]
        ttl_minutes: Option<u32>,
        /// Include resolved entries when listing
        #[arg(long)]
        include_resolved: bool,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Run sleep-time active memory consolidation & Ebbinghaus retention audit (dry-run by default)
    Consolidate {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Persist distilled knowledge cards to Memory Vault (default is dry-run preview)
        #[arg(long)]
        commit: bool,
        /// When committing, mark source fragments as superseded
        #[arg(long)]
        supersede_fragments: bool,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Mine reusable procedural engineering playbooks/skills from past bug fixes and workflows
    Skills {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Persist mined skills to brain/skills.json
        #[arg(long)]
        save: bool,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Export, verify, or CRDT-merge a signed portable Second Brain sync bundle
    SyncBundle {
        /// Action: export, verify, or import
        #[arg(long, default_value = "export")]
        action: String,
        /// Path to sync bundle JSON file (output path for export, required input for verify/import)
        #[arg(long)]
        file: Option<PathBuf>,
        /// Optional namespace filter when exporting
        #[arg(long)]
        namespace: Option<String>,
        /// Optional RFC3339 timestamp filter when exporting incremental updates
        #[arg(long)]
        since: Option<String>,
        /// Preview CRDT merge changes without persisting (for import)
        #[arg(long)]
        dry_run: bool,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Mine recurring developer command workflows and error-to-fix playbooks (zero LLM calls)
    Workflows {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Minimum occurrence count for a recurring workflow
        #[arg(long, default_value_t = 2)]
        min_occurrences: usize,
        /// Maximum number of workflows/playbooks to return
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Emit report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Detect actionable cross-session knowledge gaps (retrieval misses, undocumented hotspots, disputed beliefs)
    Gaps {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of knowledge gaps to return
        #[arg(long, default_value_t = 10)]
        limit: usize,
        /// Emit report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Multi-agent workspace, subagent tree, ephemeral temp memory, interruptible task stack & topic-drift pullback
    Workspace {
        #[command(subcommand)]
        command: Box<WorkspaceCommand>,
    },
}

#[derive(Subcommand, Debug)]
pub enum WorkspaceCommand {
    /// Show scoped multi-agent workspace status, agent tree, ownership conflicts, tasks, and temp memory counts
    Status {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation ID filter
        #[arg(long)]
        conversation: Option<String>,
        /// Emit workspace overview as JSON
        #[arg(long)]
        json: bool,
    },
    /// Register or update an agent or nested subagent with optional file ownership and TTL
    RegisterAgent {
        /// Unique agent identifier
        #[arg(long)]
        agent: String,
        /// Optional parent agent identifier (for nested subagent trees)
        #[arg(long)]
        parent: Option<String>,
        /// Optional agent role label
        #[arg(long)]
        role: Option<String>,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional git worktree or branch path
        #[arg(long)]
        worktree: Option<String>,
        /// Owned file or directory path (repeatable)
        #[arg(long)]
        own: Vec<String>,
        /// Optional lease TTL in minutes
        #[arg(long)]
        ttl_minutes: Option<u32>,
        /// Emit registration result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Complete or cancel an agent/subagent with optional handoff summary and temp memory transfer/promotion
    CompleteAgent {
        /// Agent identifier to complete
        #[arg(long)]
        agent: String,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional handoff summary
        #[arg(long)]
        summary: Option<String>,
        /// Target status: completed, cancelled, paused, active
        #[arg(long)]
        status: Option<String>,
        /// Transfer unpromoted temp memories to the parent agent
        #[arg(long)]
        transfer_temp_to_parent: bool,
        /// Temp memory IDs to promote into permanent memories (repeatable)
        #[arg(long)]
        promote_temp: Vec<String>,
        /// Emit completion result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Write a TTL-bounded, secret-redacted ephemeral temp memory item
    TempWrite {
        /// Short title for the temp memory
        #[arg(long)]
        title: String,
        /// Content body for the temp memory
        #[arg(long)]
        content: String,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional owning agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Optional task ID to bind the temp memory to
        #[arg(long)]
        task_id: Option<String>,
        /// Temp memory kind: scratch, hypothesis, observation, constraint, checkpoint_note, partial_result
        #[arg(long)]
        kind: Option<String>,
        /// Visibility: private, subtree, shared
        #[arg(long)]
        visibility: Option<String>,
        /// Optional tag (repeatable)
        #[arg(long)]
        tag: Vec<String>,
        /// Optional TTL in minutes
        #[arg(long)]
        ttl_minutes: Option<u32>,
        /// Emit saved temp memory as JSON
        #[arg(long)]
        json: bool,
    },
    /// Read live temp memories respecting scope and agent visibility
    TempRead {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier filter
        #[arg(long)]
        conversation: Option<String>,
        /// Optional owning agent filter
        #[arg(long)]
        agent: Option<String>,
        /// Optional requesting agent ID used to enforce private/subtree/shared visibility
        #[arg(long)]
        requester: Option<String>,
        /// Optional task ID filter
        #[arg(long)]
        task_id: Option<String>,
        /// Optional temp memory kind filter
        #[arg(long)]
        kind: Option<String>,
        /// Include items already promoted to permanent memory
        #[arg(long)]
        include_promoted: bool,
        /// Maximum number of items to return
        #[arg(long)]
        limit: Option<usize>,
        /// Emit temp memories as JSON
        #[arg(long)]
        json: bool,
    },
    /// Promote a live temp memory item into a permanent Second Brain memory
    TempPromote {
        /// Temp memory ID to promote
        #[arg(long)]
        temp_id: String,
        /// Optional target namespace for the permanent memory
        #[arg(long)]
        namespace: Option<String>,
        /// Optional permanent memory kind: semantic, episodic, procedural, decision, preference, project_fact, bug_fix, bookmark
        #[arg(long)]
        kind: Option<String>,
        /// Pin the promoted permanent memory
        #[arg(long)]
        pin: bool,
        /// Optional importance score in [0.0, 1.0]
        #[arg(long)]
        importance: Option<f32>,
        /// Emit promotion result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Clear/discard temp memories matching at least one filter
    TempClear {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier filter
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier filter
        #[arg(long)]
        agent: Option<String>,
        /// Optional task ID filter
        #[arg(long)]
        task_id: Option<String>,
        /// Optional specific temp memory ID to delete
        #[arg(long)]
        temp_id: Option<String>,
        /// Emit clear result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Start a new active task frame on the conversation/agent task stack
    TaskStart {
        /// Task title
        #[arg(long)]
        title: String,
        /// Task goal description
        #[arg(long)]
        goal: String,
        /// Task step (repeatable; optionally prefixed with pending:|in_progress:|done:|blocked:)
        #[arg(long)]
        step: Vec<String>,
        /// Task priority: normal, high, urgent
        #[arg(long)]
        priority: Option<String>,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Optional parent task ID
        #[arg(long)]
        parent_task_id: Option<String>,
        /// Emit started task frame as JSON
        #[arg(long)]
        json: bool,
    },
    /// Checkpoint an active task's progress, steps, pinned temp memories, or subagent bindings
    TaskCheckpoint {
        /// Optional task ID (defaults to active task on the stack)
        #[arg(long)]
        task_id: Option<String>,
        /// Optional checkpoint summary note
        #[arg(long)]
        summary: Option<String>,
        /// Updated task steps (repeatable; optionally prefixed with pending:|in_progress:|done:|blocked:)
        #[arg(long)]
        step: Vec<String>,
        /// Temp memory IDs to pin onto the task (repeatable)
        #[arg(long)]
        pin_temp: Vec<String>,
        /// Subagent IDs to attach to the task (repeatable)
        #[arg(long)]
        subagent: Vec<String>,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Emit updated task frame as JSON
        #[arg(long)]
        json: bool,
    },
    /// Checkpoint and suspend the active task while pushing an interrupting task onto the stack
    TaskInterrupt {
        /// Title of the new interrupting task
        #[arg(long)]
        new_title: String,
        /// Goal of the new interrupting task
        #[arg(long)]
        new_goal: String,
        /// Steps for the interrupting task (repeatable)
        #[arg(long)]
        new_step: Vec<String>,
        /// Checkpoint summary saved on the task being suspended
        #[arg(long)]
        checkpoint: Option<String>,
        /// Optional reason for the interruption
        #[arg(long)]
        reason: Option<String>,
        /// Priority for the interrupting task: normal, high, urgent
        #[arg(long)]
        priority: Option<String>,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Emit interrupt result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Resume (pull back) a suspended task frame and restore its checkpoint, steps, temp notes, and subagents
    TaskResume {
        /// Optional specific suspended task ID (defaults to top of suspended stack)
        #[arg(long)]
        task_id: Option<String>,
        /// Optional checkpoint summary to save onto any currently active task before suspending it
        #[arg(long)]
        current_checkpoint: Option<String>,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Emit pullback briefing as JSON
        #[arg(long)]
        json: bool,
    },
    /// Complete the active (or specified) task and optionally auto-pullback the top suspended task
    TaskComplete {
        /// Optional task ID (defaults to active task on the stack)
        #[arg(long)]
        task_id: Option<String>,
        /// Optional completion summary
        #[arg(long)]
        summary: Option<String>,
        /// Disable automatic pullback of the most recently suspended task
        #[arg(long)]
        no_auto_pullback: bool,
        /// Discard unpromoted temp memories tied to the completed task
        #[arg(long)]
        clear_temp: bool,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Emit completion result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Assess bilingual (EN/TH) topic drift against active and suspended tasks in the stack
    CheckDrift {
        /// Incoming user or agent message to evaluate for drift or return cues
        message: String,
        /// Optional scope/namespace
        #[arg(long)]
        scope: Option<String>,
        /// Optional conversation identifier
        #[arg(long)]
        conversation: Option<String>,
        /// Optional agent identifier
        #[arg(long)]
        agent: Option<String>,
        /// Optional pullback prompt language ("en" or "th"; auto-detected when omitted)
        #[arg(long)]
        lang: Option<String>,
        /// Emit drift assessment as JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum RagCommand {
    /// Build or rebuild the Hybrid RAG (BM25F + vector) index from Second Brain chunks
    Index {
        /// Embedding provider: local_hash or openai_compat (preserves persisted config when omitted)
        #[arg(long)]
        provider: Option<String>,
        /// Embedding vector dimension (preserves persisted config when omitted)
        #[arg(long)]
        dim: Option<usize>,
        /// Optional OpenAI-compatible embeddings endpoint URL
        #[arg(long)]
        endpoint: Option<String>,
        /// Optional embedding model name
        #[arg(long)]
        model: Option<String>,
        /// Optional environment variable name holding the bearer API key (never pass a raw secret)
        #[arg(long)]
        api_key_env: Option<String>,
        /// Emit index stats as JSON
        #[arg(long)]
        json: bool,
    },
    /// Query the Hybrid RAG index (BM25, vector, hybrid, or graph-backed modes)
    Query {
        /// Search query (Thai, English, or code terms)
        query: String,
        /// Retrieval mode: bm25, vector, hybrid, graph_local, graph_global, graph_hybrid
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Maximum number of chunks to return
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Optional source filter
        #[arg(long)]
        source: Option<String>,
        /// Maximum token budget for packed context
        #[arg(long, default_value_t = 2048)]
        budget: usize,
        /// Print only the packed context text
        #[arg(long)]
        pack_only: bool,
        /// Emit response as JSON
        #[arg(long)]
        json: bool,
    },
    /// Suggest indexed corpus terms matching an optional prefix
    Suggest {
        /// Optional term prefix to autocomplete (returns top terms when empty)
        #[arg(default_value = "")]
        prefix: String,
        /// Maximum number of suggestions to return
        #[arg(long, default_value_t = 15)]
        limit: usize,
        /// Emit suggestions as JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect Hybrid RAG (BM25F + Vector) index health diagnostics
    Health {
        /// Maximum number of top corpus terms to include
        #[arg(long, default_value_t = 15)]
        top_terms: usize,
        /// Emit health report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run multi-step agentic query decomposition, PRF multi-hop retrieval & MaxSim reranking
    Agentic {
        /// Complex or multi-hop search query (Thai or English)
        query: String,
        /// Maximum results (1..=50)
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        /// Maximum retrieval hops (1..=3)
        #[arg(long, default_value_t = 2)]
        max_hops: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Context token budget
        #[arg(long, default_value_t = 2048)]
        budget: usize,
        /// Disable RAPTOR macro summary context
        #[arg(long)]
        no_raptor: bool,
        /// Emit JSON response
        #[arg(long)]
        json: bool,
    },
    /// Query Hybrid RAG and apply ColBERT-style late-interaction MaxSim + proximity reranking
    Rerank {
        /// Search query
        query: String,
        /// Maximum results
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Late-interaction blend alpha (0.0..=1.0)
        #[arg(long, default_value_t = 0.45)]
        blend_alpha: f64,
        /// Emit JSON response
        #[arg(long)]
        json: bool,
    },
    /// Build or query the hierarchical RAPTOR multi-resolution summary pyramid
    Raptor {
        /// Action: build or query
        #[arg(long, default_value = "query")]
        action: String,
        /// Search query (required when --action query)
        #[arg(long)]
        query: Option<String>,
        /// Maximum summary hits
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Emit JSON response
        #[arg(long)]
        json: bool,
    },
    /// Pack multi-stratum Second Brain context optimally within a target token budget
    BudgetPack {
        /// Search query to pack context for
        #[arg(long)]
        query: String,
        /// Target token budget
        #[arg(long, default_value_t = 8192)]
        budget: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Optional code symbol or file path for blast-radius context
        #[arg(long)]
        code_target: Option<String>,
        /// Optional budget profile (e.g. balanced, coding, research, compact)
        #[arg(long)]
        profile: Option<String>,
        /// Emit JSON response
        #[arg(long)]
        json: bool,
    },
    /// Deterministically verify every claim, inline [n] citation, and standing-rule constraint in a candidate answer
    Verify {
        /// Candidate answer text to verify against indexed evidence and standing rules
        #[arg(long)]
        answer: String,
        /// Optional query used to retrieve evidence passages when none are provided
        #[arg(long)]
        query: Option<String>,
        /// Optional namespace filter for evidence retrieval and standing rules
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of evidence passages to retrieve (clamped to 1..=20)
        #[arg(long, default_value_t = 6)]
        top_k: usize,
        /// Skip checking standing-rule constraints
        #[arg(long)]
        no_rules: bool,
        /// Emit JSON response
        #[arg(long)]
        json: bool,
    },
    /// Predict anticipatory next-hop context (Wave-2 PPR, CA3 bridges, ADRs, workflows & blast-radius)
    Prospective {
        /// Current query, task, or engineering question
        query: String,
        /// Optional active file path or symbol currently being worked on
        #[arg(long)]
        active_file: Option<String>,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Max next-hop passages to retrieve (default 8)
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Skip repository code blast-radius lookup
        #[arg(long)]
        no_code_impact: bool,
        /// Optional bi-temporal as-of date/timestamp cutoff (e.g. 2026-02-01)
        #[arg(long)]
        as_of: Option<String>,
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum GraphCommand {
    /// Build or rebuild the Knowledge Graph and detect communities from Second Brain chunks
    Build {
        /// Emit build report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Query the Knowledge Graph (local, global, or hybrid/DRIFT GraphRAG)
    Query {
        /// Natural-language query
        query: String,
        /// GraphRAG mode: local, global, or hybrid (DRIFT)
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Maximum number of supporting chunks / entities
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Maximum neighborhood hop depth
        #[arg(long, default_value_t = 2)]
        hops: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Emit response as JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect k-hop neighborhood around a named entity
    Neighbors {
        /// Entity name or partial match
        entity: String,
        /// Number of hops to traverse
        #[arg(long, default_value_t = 2)]
        hops: usize,
        /// Maximum number of nodes to return
        #[arg(long, default_value_t = 30)]
        max_nodes: usize,
        /// Emit subgraph as JSON
        #[arg(long)]
        json: bool,
    },
    /// Find the shortest path between two entities in the Knowledge Graph
    Path {
        /// Starting entity name
        from: String,
        /// Target entity name
        to: String,
        /// Maximum hop count to search
        #[arg(long, default_value_t = 4)]
        max_hops: usize,
        /// Emit path result as JSON
        #[arg(long)]
        json: bool,
    },
    /// List top detected communities ranked by importance
    Communities {
        /// Maximum number of communities to display
        #[arg(long, default_value_t = 12)]
        limit: usize,
        /// Emit communities as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export the Knowledge Graph as Mermaid flowchart or GraphML XML
    Export {
        /// Output format: mermaid or graphml
        #[arg(long, default_value = "mermaid")]
        format: String,
        /// Maximum number of nodes for Mermaid export
        #[arg(long, default_value_t = 60)]
        max_nodes: usize,
        /// Optional output file path (prints to stdout when omitted)
        #[arg(long)]
        out: Option<String>,
    },
    /// Inspect Knowledge Graph health diagnostics (connectivity, density, orphans, communities)
    Health {
        /// Emit health report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Identify key bridge entities connecting two or more distinct communities
    Bridges {
        /// Maximum number of bridge entities to return
        #[arg(long, default_value_t = 15)]
        limit: usize,
        /// Emit bridge entities as JSON
        #[arg(long)]
        json: bool,
    },
    /// Filter the Knowledge Graph to entities, edges, and claims within a time window
    Temporal {
        /// Optional RFC3339 lower bound timestamp (inclusive)
        #[arg(long)]
        after: Option<String>,
        /// Optional RFC3339 upper bound timestamp (inclusive)
        #[arg(long)]
        before: Option<String>,
        /// Emit filtered graph snapshot as JSON
        #[arg(long)]
        json: bool,
    },
    /// Search Knowledge Graph entities by name, alias, or description
    Search {
        /// Search query string
        query: String,
        /// Optional entity type filter: concept, project, file, symbol, tool, model, person, decision, bug, tag, organization, url
        #[arg(long)]
        entity_type: Option<String>,
        /// Maximum number of entities to return
        #[arg(long, default_value_t = 15)]
        limit: usize,
        /// Emit matching entities as JSON
        #[arg(long)]
        json: bool,
    },
    /// Incrementally patch the persisted Knowledge Graph for changed or removed document IDs
    Patch {
        /// Changed or newly ingested document IDs (repeatable)
        #[arg(long = "doc")]
        doc_ids: Vec<String>,
        /// Removed document IDs to evict from the graph (repeatable)
        #[arg(long = "removed")]
        removed_ids: Vec<String>,
        /// Emit patch report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Query the Bi-Temporal Knowledge Graph as of a specific historical date (YYYY-MM-DD or RFC3339)
    TimeTravel {
        /// Search query
        query: String,
        /// Optional point-in-time ISO date/timestamp (e.g. 2026-02-01; omit for current active beliefs)
        #[arg(long)]
        as_of: Option<String>,
        /// Graph mode: local, global, or hybrid
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Max results
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Analyze Bi-Temporal Knowledge Graph beliefs, superseded facts, and contradictions
    Contradictions {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Build or query the multi-language Code Dependency & Blast-Radius Impact Graph
    CodeImpact {
        /// Action: build, blast-radius, orphans, hotspots, recommend-tests, or trace
        #[arg(long, default_value = "blast-radius")]
        action: String,
        /// Optional local repository root to scan when --action build (defaults to ingested brain code docs)
        #[arg(long)]
        repo_dir: Option<String>,
        /// Target file path or symbol name when --action blast-radius or source for --action trace
        #[arg(long)]
        target: Option<String>,
        /// Comma-separated changed files when --action recommend-tests
        #[arg(long)]
        files: Option<String>,
        /// Destination file or symbol when --action trace (with --target as source)
        #[arg(long)]
        to: Option<String>,
        /// Maximum dependency traversal hops (1..=6)
        #[arg(long, default_value_t = 3)]
        max_hops: usize,
        /// Maximum hotspots to return when --action hotspots
        #[arg(long, default_value_t = 20)]
        top_k: usize,
        /// Maximum orphan symbols to list when --action orphans
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Reconstruct causal decision lineage ("Why was X chosen?") with rationales and rejected alternatives
    Why {
        /// Decision topic, technology, or question
        topic: String,
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// List chronological architectural decision records (ADR timeline) with status and rationales
    Decisions {
        /// Optional scope/namespace filter
        #[arg(long)]
        scope: Option<String>,
        /// Maximum decisions to return
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Emit JSON output
        #[arg(long)]
        json: bool,
    },
    /// Build or inspect PanyaForge's Bipartite Phrase+Passage+Synonymy Dual-Graph (HippoRAG v2/v3-grade)
    HippoBuild {
        /// Inspect stats in memory without writing hippo_dual_graph.json
        #[arg(long)]
        dry_run: bool,
        /// Optional namespace scope filter for inspection
        #[arg(long)]
        namespace: Option<String>,
        /// Output JSON instead of human-readable summary
        #[arg(long)]
        json: bool,
    },
    /// Query PanyaForge's Neuro-Hippocampal Dual-Graph via Recognition Memory + Dual-Seeded PPR
    HippoQuery {
        /// Query text (English or Thai)
        query: String,
        /// Retrieval mode: 'enhanced' (default, bi-temporal) or 'v2' (faithful HippoRAG v2)
        #[arg(long, default_value = "enhanced")]
        mode: String,
        /// Maximum passages to return
        #[arg(long, default_value_t = 8)]
        top_k: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Passage reset seed weight relative to phrase seeds [0.0..=1.0]
        #[arg(long, default_value_t = 0.22)]
        passage_weight: f64,
        /// Optional Phase 43 query intent override (temporal, causal, multihop, thematic, code, procedural, balanced)
        #[arg(long)]
        intent: Option<String>,
        /// Optional ISO-8601 date (YYYY-MM-DD) or RFC3339 timestamp for bi-temporal time-travel PPR
        #[arg(long)]
        as_of: Option<String>,
        /// Enable Phase 43 relation-typed conductance + Dentate-Gyrus pattern separation
        #[arg(long)]
        conductance: bool,
        /// Disable Dentate-Gyrus hub inhibition & hit orthogonalization
        #[arg(long)]
        no_pattern_separation: bool,
        /// Dentate-Gyrus hub inhibition strength [0.0..=1.0] (implies --conductance)
        #[arg(long)]
        hub_inhibition: Option<f64>,
        /// Enable Phase 46 iterative Evidence-Sufficiency Wave-2 Inhibitory Re-Seeded PPR
        #[arg(long)]
        wave2: bool,
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
    /// Predict unwritten latent associations via CA3 Hippocampal Pattern Completion (Adamic-Adar + RA)
    PredictLinks {
        /// Optional target phrase/entity to focus link prediction around
        #[arg(long)]
        target: Option<String>,
        /// Maximum predicted latent links to return
        #[arg(long, default_value_t = 15)]
        top_k: usize,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Minimum normalized prediction score [0.0..=10.0]
        #[arg(long)]
        min_score: Option<f64>,
        /// Output JSON
        #[arg(long)]
        json: bool,
    },
    /// Inspect, train (LTP/LTD + Ebbinghaus decay), or reset Hebbian Synaptic Plasticity weights
    Plasticity {
        /// Action: stats (default, read-only), train (apply feedback LTP/LTD + decay), or reset
        #[arg(long, default_value = "stats")]
        action: String,
        /// Optional namespace scope
        #[arg(long)]
        namespace: Option<String>,
        /// When action=train, apply Ebbinghaus homeostatic decay only without re-reading feedback
        #[arg(long)]
        decay_only: bool,
        /// Output machine-readable JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum BridgeCommand {
    /// Export Second Brain knowledge into fine-tuning JSONL datasets
    ExportDataset {
        /// Dataset format: rag_sft, graph_sft, embedding_triplets, rag_dpo, memory_sft
        #[arg(long, default_value = "rag_sft")]
        format: String,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of synthesized examples
        #[arg(long, default_value_t = 500)]
        max_examples: usize,
        /// Validation split ratio
        #[arg(long, default_value_t = 0.1)]
        val_ratio: f64,
        /// Omit abstention negative examples
        #[arg(long)]
        no_abstention: bool,
        /// Optional output directory path
        #[arg(long)]
        out: Option<String>,
        /// Emit export summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export an all-in-one fine-tuning curriculum bundle across all Second Brain dataset formats
    ExportAll {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of synthesized examples per dataset format
        #[arg(long, default_value_t = 300)]
        max_per_format: usize,
        /// Emit export bundle summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run RAGAS-inspired retrieval and grounding evaluation over self-eval or custom cases
    Eval {
        /// Retrieval mode: bm25, vector, hybrid, graph_local, graph_global, graph_hybrid
        #[arg(long, default_value = "hybrid")]
        mode: String,
        /// Number of retrieved items per query (k)
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Maximum auto-generated self-eval cases when --cases-file is omitted
        #[arg(long, default_value_t = 20)]
        max_cases: usize,
        /// Optional JSON file containing Vec<RagEvalCase>
        #[arg(long)]
        cases_file: Option<String>,
        /// Emit evaluation report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Benchmark all 6 retrieval modes side-by-side and rank by composite score
    CompareModes {
        /// Number of retrieved items per query (k)
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Maximum auto-generated self-eval cases
        #[arg(long, default_value_t = 12)]
        max_cases: usize,
        /// Emit comparison report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export an agentic MCP tool-calling fine-tuning dataset grounded in the Second Brain
    ExportMcpSft {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of synthesized tool-calling examples
        #[arg(long, default_value_t = 300)]
        max_examples: usize,
        /// Optional output directory path
        #[arg(long)]
        out: Option<String>,
        /// Emit export summary as JSON
        #[arg(long)]
        json: bool,
    },
    /// Export the complete 6-track Second Brain fine-tuning suite (5 dataset formats + MCP tool-calling) with manifest
    Suite {
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum number of synthesized examples per dataset format
        #[arg(long, default_value_t = 300)]
        max_per_format: usize,
        /// Emit suite export report as JSON
        #[arg(long)]
        json: bool,
    },
    /// Log or list Second Brain retrieval feedback events (misses, user corrections, wrong citations)
    Feedback {
        /// Feedback action: list or log
        #[arg(long, default_value = "list")]
        action: String,
        /// User query associated with the retrieval event (required for --action log)
        #[arg(long)]
        query: Option<String>,
        /// Feedback kind: low_confidence_miss, user_correction, wrong_citation, positive_signal
        #[arg(long)]
        kind: Option<String>,
        /// Expected or corrected answer text
        #[arg(long)]
        expected_answer: Option<String>,
        /// Incorrect or low-quality answer that was produced
        #[arg(long)]
        bad_answer: Option<String>,
        /// Optional namespace filter or target namespace
        #[arg(long)]
        namespace: Option<String>,
        /// Comma-separated correct chunk IDs
        #[arg(long)]
        correct_chunks: Option<String>,
        /// Comma-separated wrong chunk IDs
        #[arg(long)]
        wrong_chunks: Option<String>,
        /// Optional freeform note
        #[arg(long)]
        note: Option<String>,
        /// Maximum number of feedback events to list
        #[arg(long, default_value_t = 50)]
        limit: usize,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run the closed-loop self-improving fine-tune flywheel (mine hard negatives, A/B eval, ledger)
    Flywheel {
        /// Flywheel action: run, mine, or ledger
        #[arg(long, default_value = "run")]
        action: String,
        /// Optional namespace filter
        #[arg(long)]
        namespace: Option<String>,
        /// Maximum self-eval cases for A/B regression gate
        #[arg(long, default_value_t = 16)]
        max_eval_cases: usize,
        /// Preview mined counts and A/B scores without writing datasets or ledger entries
        #[arg(long)]
        dry_run: bool,
        /// Maximum ledger entries to return (used by --action ledger)
        #[arg(long, default_value_t = 20)]
        limit: usize,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
    /// Run or inspect the reproducible 6-architecture Beyond-Paper RAG benchmark suite
    Benchmark {
        /// Benchmark action: run or latest
        #[arg(long, default_value = "run")]
        action: String,
        /// Top-k retrieval cutoff per benchmark query (clamped to 1..=20)
        #[arg(long, default_value_t = 5)]
        top_k: usize,
        /// Skip persisting the benchmark report to disk
        #[arg(long)]
        no_save: bool,
        /// Include per-case evaluation breakdown in the benchmark report
        #[arg(long)]
        details: bool,
        /// Print only the Markdown leaderboard table
        #[arg(long)]
        markdown: bool,
        /// Emit result as JSON
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand, Debug)]
pub enum CorpusCommand {
    /// Inspect local Corpus Factory / Thai OCR Forge tools and catalog status overview
    Overview {
        /// Optional repository or catalog directory path (auto-detected when omitted)
        #[arg(long)]
        dir: Option<String>,
        /// Emit overview as JSON
        #[arg(long)]
        json: bool,
    },
    /// Search approved zero-taint datasets in the corpus catalog
    Catalog {
        /// Optional Thai or English search query
        #[arg(long)]
        query: Option<String>,
        /// Optional category filter (e.g. thai_ocr, coding, legal)
        #[arg(long)]
        category: Option<String>,
        /// Optional license tier / bucket filter (e.g. free_commercial, free_sharealike)
        #[arg(long)]
        license_tier: Option<String>,
        /// Optional minimum quality score filter
        #[arg(long)]
        min_quality: Option<f64>,
        /// Maximum number of matching datasets to return (clamped to 1..=200)
        #[arg(long, default_value_t = 25)]
        limit: usize,
        /// Optional repository or catalog directory path (auto-detected when omitted)
        #[arg(long)]
        dir: Option<String>,
        /// Emit search results as JSON
        #[arg(long)]
        json: bool,
    },
    /// Evaluate a dataset license against PanyaForge's zero-taint distillation & training safety gate
    LicenseCheck {
        /// Dataset identifier or name
        #[arg(long)]
        dataset: String,
        /// Raw license identifier (e.g. Apache-2.0, MIT, CC-BY-SA-4.0, CC-BY-NC-4.0)
        #[arg(long)]
        license: String,
        /// Optional audit notes or provenance description
        #[arg(long)]
        notes: Option<String>,
        /// Allow ShareAlike/copyleft datasets for weight fine-tuning
        #[arg(long)]
        allow_share_alike: bool,
        /// Allow NonCommercial/research-only datasets
        #[arg(long)]
        allow_non_commercial: bool,
        /// Evaluate for retrieval/RAG-only usage instead of weight fine-tuning
        #[arg(long)]
        rag_only: bool,
        /// Emit license decision as JSON
        #[arg(long)]
        json: bool,
    },
    /// Build a safe execution plan (or dry-run preview) for upstream Python Corpus Factory tools
    Plan {
        /// Action: scrape, harvest, thai-ocr, distillation, catalog-sync, evolve
        action: String,
        /// Optional staging directory path passed to factory.py
        #[arg(long)]
        staging_dir: Option<String>,
        /// Optional synthetic Thai OCR image count (1..=50000; used by thai-ocr)
        #[arg(long)]
        synth_count: Option<usize>,
        /// Optional rows harvested per dataset (1..=10000; used by harvest)
        #[arg(long)]
        rows_per_dataset: Option<usize>,
        /// Confirm outbound network execution (required for scrape, harvest, thai-ocr, evolve)
        #[arg(long)]
        yes: bool,
        /// Emit execution plan as JSON
        #[arg(long)]
        json: bool,
    },
    /// Import staged Thai OCR JSONL manifests into the local PanyaForge OCR store
    ImportOcr {
        /// Staging directory containing OCR JSONL manifests
        staging_dir: String,
        /// Maximum number of deduplicated OCR rows to import (clamped to 1..=50000)
        #[arg(long, default_value_t = 5000)]
        max_rows: usize,
        /// Emit import report as JSON
        #[arg(long)]
        json: bool,
    },
}

/// Dispatch Second Brain CLI subcommands.
pub fn run_brain_command(paths: &StorePaths, cmd: BrainCommand) -> Result<()> {
    paths.ensure_dirs()?;

    match cmd {
        BrainCommand::Remember {
            content,
            title,
            kind,
            namespace,
            tags,
            agent,
            importance,
            pin,
            ttl_days,
            json,
        } => {
            if let Some(days) = ttl_days {
                if days == 0 || days > brain::memory::MAX_TTL_DAYS {
                    anyhow::bail!(
                        "--ttl-days must be between 1 and {} (got {days})",
                        brain::memory::MAX_TTL_DAYS
                    );
                }
            }
            let req = RememberRequest {
                content,
                title,
                kind: Some(MemoryKind::parse_loose(&kind)),
                namespace: Some(namespace),
                tags,
                source_agent: agent,
                importance,
                pinned: pin,
                ttl_days,
                ..RememberRequest::default()
            };
            let item = brain::remember(paths, req)?;
            if json {
                return print_json(&item);
            }
            let pin_tag = if item.pinned { " [pinned]" } else { "" };
            println!(
                "Saved memory {} ({}, ns={}, importance={:.2}){pin_tag}",
                item.id,
                item.kind.as_str(),
                item.namespace,
                item.importance
            );
            println!("Title: {}", item.title);
            if !item.tags.is_empty() {
                println!("Tags:  {}", item.tags.join(", "));
            }
            if let Some(exp) = &item.expires_at {
                println!("Expires: {exp}");
            }
            Ok(())
        }
        BrainCommand::Recall {
            query,
            namespace,
            kind,
            top_k,
            pinned_only,
            json,
        } => {
            let req = RecallQuery {
                query,
                namespace,
                kind: kind.as_deref().map(MemoryKind::parse_loose),
                top_k,
                pinned_only,
                ..RecallQuery::default()
            };
            let hits = brain::recall(paths, &req)?;
            if json {
                return print_json(&hits);
            }
            if hits.is_empty() {
                println!("No memories matched.");
                return Ok(());
            }
            println!("Recalled {} memor(ies):", hits.len());
            for (idx, hit) in hits.iter().enumerate() {
                let pin_tag = if hit.item.pinned { " [pinned]" } else { "" };
                println!(
                    "{}. [{}] ({}, ns={}, score={:.3}){pin_tag} {}",
                    idx + 1,
                    hit.item.id,
                    hit.item.kind.as_str(),
                    hit.item.namespace,
                    hit.score,
                    hit.item.title
                );
                println!("   {}", one_line_snippet(&hit.item.content, SNIPPET_MAX_CHARS));
            }
            Ok(())
        }
        BrainCommand::Forget { id, json } => {
            let deleted = brain::forget(paths, &id)?;
            if json {
                return print_json(&json!({
                    "id": id,
                    "deleted": deleted,
                }));
            }
            if deleted {
                println!("Forgot memory {id}.");
            } else {
                println!("Memory not found: {id}.");
            }
            Ok(())
        }
        BrainCommand::Pin { id, unpin, json } => {
            let pinned = !unpin;
            let updated = brain::set_pinned(paths, &id, pinned)?;
            if json {
                return print_json(&json!({
                    "id": id,
                    "found": updated.is_some(),
                    "pinned": updated.as_ref().map(|m| m.pinned),
                    "item": updated,
                }));
            }
            match updated {
                Some(item) => {
                    let verb = if item.pinned { "Pinned" } else { "Unpinned" };
                    println!("{verb} memory {} ({}).", item.id, item.title);
                }
                None => println!("Memory not found: {id}."),
            }
            Ok(())
        }
        BrainCommand::Ingest {
            path,
            namespace,
            no_sessions,
            no_memories,
            no_ocr_asr,
            force,
            skip_rag,
            skip_graph,
            json,
        } => {
            let cfg = BrainIngestConfig {
                namespace,
                include_sessions: !no_sessions,
                include_memories: !no_memories,
                include_ocr_asr: !no_ocr_asr,
                paths: path,
                force_reindex: force,
                ..BrainIngestConfig::default()
            };
            let ingest_report = brain::ingest_brain(paths, &cfg)?;
            let rag_stats = if skip_rag {
                None
            } else {
                Some(rag::index_brain(paths)?)
            };
            let graph_report = if skip_graph {
                None
            } else {
                Some(graphrag::build_graph_from_brain(paths)?)
            };

            if json {
                return print_json(&json!({
                    "ingest": ingest_report,
                    "rag": rag_stats,
                    "graph": graph_report,
                }));
            }

            println!(
                "Brain ingest complete in {} ms: {} docs total (added={}, updated={}, unchanged={}), {} chunks",
                ingest_report.elapsed_ms,
                ingest_report.documents_total,
                ingest_report.documents_added,
                ingest_report.documents_updated,
                ingest_report.documents_skipped_unchanged,
                ingest_report.chunks_total
            );
            println!(
                "Sources: sessions={}, memories={}, files={}, ocr_asr={}, pii_redactions={}",
                ingest_report.sessions_ingested,
                ingest_report.memories_ingested,
                ingest_report.files_ingested,
                ingest_report.ocr_asr_ingested,
                ingest_report.pii_redactions
            );
            if !ingest_report.warnings.is_empty() {
                println!("Warnings ({}):", ingest_report.warnings.len());
                for warning in &ingest_report.warnings {
                    println!("  - {warning}");
                }
            }
            if let Some(stats) = rag_stats {
                println!(
                    "RAG index: {} chunks, {} terms, provider={} ({}d) in {} ms",
                    stats.chunks_indexed,
                    stats.vocab_size,
                    stats.embedding_provider,
                    stats.embedding_dim,
                    stats.elapsed_ms
                );
            }
            if let Some(graph) = graph_report {
                println!(
                    "GraphRAG:  {} entities, {} edges, {} claims, {} communities in {} ms",
                    graph.entities_count,
                    graph.edges_count,
                    graph.claims_count,
                    graph.communities_count,
                    graph.elapsed_ms
                );
            }
            Ok(())
        }
        BrainCommand::Timeline {
            namespace,
            limit,
            json,
        } => {
            let entries = brain::build_timeline(paths, namespace.as_deref(), limit)?;
            if json {
                return print_json(&entries);
            }
            if entries.is_empty() {
                println!("No timeline entries yet.");
                return Ok(());
            }
            println!("Second Brain timeline ({} entries):", entries.len());
            for entry in &entries {
                println!(
                    "- [{}] ({}, ns={}, src={}) {}",
                    entry.timestamp, entry.entry_type, entry.namespace, entry.source, entry.title
                );
                if !entry.snippet.is_empty() {
                    println!("  {}", one_line_snippet(&entry.snippet, SNIPPET_MAX_CHARS));
                }
            }
            Ok(())
        }
        BrainCommand::Status { json } => {
            let overview = brain::brain_overview(paths)?;
            if json {
                return print_json(&overview);
            }
            println!("Second Brain Status");
            println!(
                "Memories:    {} total ({} pinned)",
                overview.memories_count, overview.pinned_memories
            );
            println!(
                "Corpus:      {} documents, {} chunks",
                overview.documents_count, overview.chunks_count
            );
            println!(
                "Namespaces:  {}",
                format_list_or_none(&overview.namespaces)
            );
            println!(
                "Sources:     {}",
                format_list_or_none(&overview.connected_sources)
            );
            let provider = if overview.rag_embedding_provider.is_empty() {
                "unindexed"
            } else {
                overview.rag_embedding_provider.as_str()
            };
            println!(
                "Hybrid RAG:  {} chunks indexed, {} terms, provider={provider} ({}d), last={}",
                overview.rag_indexed_chunks,
                overview.rag_vocab_size,
                overview.rag_embedding_dim,
                overview.last_indexed_at.as_deref().unwrap_or("never")
            );
            println!(
                "GraphRAG:    {} entities, {} edges, {} communities, last={}",
                overview.graph_entities,
                overview.graph_edges,
                overview.graph_communities,
                overview.last_graph_built_at.as_deref().unwrap_or("never")
            );
            Ok(())
        }
        BrainCommand::Sync {
            path,
            namespace,
            force,
            json,
        } => {
            let cfg = BrainIngestConfig {
                namespace,
                paths: path,
                force_reindex: force,
                ..BrainIngestConfig::default()
            };
            let report = brain::sync_second_brain(paths, &cfg)?;
            if json {
                return print_json(&report);
            }
            println!("Second Brain sync complete:");
            print_value_summary(&report);
            Ok(())
        }
        BrainCommand::Prune { json } => {
            let pruned = brain::ingest::prune_missing_file_docs(paths)?;
            if json {
                return print_json(&json!({
                    "pruned_documents": pruned,
                }));
            }
            println!("Pruned {pruned} missing local-file document(s) from Second Brain.");
            Ok(())
        }
        BrainCommand::Conflicts {
            namespace,
            threshold,
            json,
        } => {
            let conflicts =
                brain::memory::find_potential_conflicts(paths, namespace.as_deref(), threshold)?;
            if json {
                return print_json(&conflicts);
            }
            if conflicts.is_empty() {
                println!("No potential memory conflicts detected.");
                return Ok(());
            }
            println!("Potential memory conflicts ({}):", conflicts.len());
            for (idx, conflict) in conflicts.iter().enumerate() {
                println!(
                    "{}. [{}] {} <-> {} (similarity={:.3}): {}",
                    idx + 1,
                    conflict.namespace,
                    conflict.id_a,
                    conflict.id_b,
                    conflict.similarity,
                    conflict.reason
                );
            }
            Ok(())
        }
        BrainCommand::ExportMd { namespace, out } => {
            let markdown = brain::memory::export_memories_markdown(paths, namespace.as_deref())?;
            if let Some(out_path) = out {
                let target = Path::new(&out_path);
                atomic_write(target, markdown.as_bytes()).with_context(|| {
                    format!(
                        "failed to write memory markdown export to {}",
                        target.display()
                    )
                })?;
                println!("Exported memories markdown to {}", target.display());
            } else {
                print!("{markdown}");
            }
            Ok(())
        }
        BrainCommand::Backup { out, json } => {
            let bundle = brain::export_brain_bundle(paths, Path::new(&out))?;
            if json {
                return print_json(&bundle);
            }
            println!(
                "Backed up Second Brain to {out} (version={}, memories={}, documents={}, exported_at={})",
                bundle.version,
                bundle.memories.len(),
                bundle.documents.len(),
                bundle.exported_at
            );
            Ok(())
        }
        BrainCommand::Restore { file, json } => {
            let summary = brain::import_brain_bundle(paths, Path::new(&file))?;
            if json {
                return print_json(&summary);
            }
            println!("Restored Second Brain backup from {file}:");
            print_value_summary(&summary);
            Ok(())
        }
        BrainCommand::Update {
            id,
            content,
            title,
            kind,
            namespace,
            tags,
            importance,
            pin,
            json,
        } => {
            let patch = brain::memory::UpdateMemoryRequest {
                content,
                title,
                kind: kind.as_deref().map(MemoryKind::parse_loose),
                namespace,
                tags,
                importance,
                pinned: pin,
                ..Default::default()
            };
            let updated = brain::memory::update_memory(paths, &id, patch)?;
            let synced_chunk = updated
                .as_ref()
                .map(|item| brain::ingest::sync_memory_to_corpus(paths, item))
                .transpose()?;
            if json {
                return print_json(&json!({
                    "id": id,
                    "found": updated.is_some(),
                    "item": updated,
                    "synced_chunk_id": synced_chunk.as_ref().map(|chunk| chunk.id.as_str()),
                }));
            }
            match updated {
                Some(item) => {
                    let pin_tag = if item.pinned { " [pinned]" } else { "" };
                    println!(
                        "Updated memory {} ({}, ns={}, importance={:.2}){pin_tag}",
                        item.id,
                        item.kind.as_str(),
                        item.namespace,
                        item.importance
                    );
                    println!("Title: {}", item.title);
                    if !item.tags.is_empty() {
                        println!("Tags:  {}", item.tags.join(", "));
                    }
                    if let Some(chunk) = synced_chunk {
                        println!("Synced corpus chunk: {}", chunk.id);
                    }
                }
                None => println!("Memory not found: {id}."),
            }
            Ok(())
        }
        BrainCommand::Tags { namespace, json } => {
            let tags = brain::memory::list_tags_with_counts(paths, namespace.as_deref())?;
            if json {
                let rows: Vec<serde_json::Value> = tags
                    .iter()
                    .map(|(tag, count)| {
                        json!({
                            "tag": tag,
                            "count": count,
                        })
                    })
                    .collect();
                return print_json(&json!({
                    "namespace": namespace,
                    "count": rows.len(),
                    "tags": rows,
                }));
            }
            if tags.is_empty() {
                match namespace.as_deref() {
                    Some(ns) => println!("No active memory tags found in namespace '{ns}'."),
                    None => println!("No active memory tags found."),
                }
                return Ok(());
            }
            match namespace.as_deref() {
                Some(ns) => println!("Active memory tags in namespace '{ns}' ({}):", tags.len()),
                None => println!("Active memory tags ({}):", tags.len()),
            }
            for (idx, (tag, count)) in tags.iter().enumerate() {
                println!("{}. {tag} ({count})", idx + 1);
            }
            Ok(())
        }
        BrainCommand::Start {
            task,
            scope,
            lang,
            max_rules,
            compact_tokens,
            json,
        } => {
            let req = brain::start::BrainStartRequest {
                task,
                scope,
                allowed_scopes: None,
                lang,
                max_rules,
            };
            let briefing = brain::start::build_brain_start(paths, &req)?;
            let compact_prompt = compact_tokens
                .map(|budget| brain::start::render_compact_system_prompt(&briefing, budget));
            if json {
                if let Some(prompt) = compact_prompt {
                    let mut value = serde_json::to_value(&briefing)?;
                    if let Some(obj) = value.as_object_mut() {
                        obj.insert("compact_prompt".to_string(), json!(prompt));
                    }
                    return print_json(&value);
                }
                return print_json(&briefing);
            }
            if let Some(prompt) = compact_prompt {
                println!("{prompt}");
            } else {
                println!("{}", briefing.rendered_markdown);
            }
            Ok(())
        }
        BrainCommand::Learn {
            limit,
            commit,
            json,
        } => {
            let dry_run = !commit;
            let report = brain::learn::draft_from_corrections_local(paths, limit, dry_run)?;
            if json {
                return print_json(&json!({
                    "dry_run": dry_run,
                    "total_candidates": report.total_candidates,
                    "new_drafts_created": report.new_drafts_created,
                    "pending_drafts_total": report.pending_drafts_total,
                    "skipped_already_seen": report.skipped_already_seen,
                    "candidates_preview": report.candidates_preview,
                }));
            }
            let mode = if dry_run { "dry-run" } else { "commit" };
            println!(
                "Brain learn ({mode}): candidates={}, new_drafts={}, pending_total={}, skipped={}",
                report.total_candidates,
                report.new_drafts_created,
                report.pending_drafts_total,
                report.skipped_already_seen
            );
            for (idx, cand) in report.candidates_preview.iter().enumerate() {
                println!(
                    "{}. [{}] ({}) {}",
                    idx + 1,
                    cand.scope,
                    cand.source,
                    one_line_snippet(&cand.said, SNIPPET_MAX_CHARS)
                );
            }
            if dry_run && report.total_candidates > 0 {
                println!(
                    "Dry-run mode: no drafts written. Re-run with --commit to persist pending drafts."
                );
            }
            Ok(())
        }
        BrainCommand::Review {
            action,
            id,
            scope,
            title,
            content,
            thai,
            json,
        } => {
            let normalized = action.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "list" => {
                    let drafts = brain::learn::list_pending_drafts(paths, scope.as_deref())?;
                    if json {
                        return print_json(&json!({
                            "action": "list",
                            "scope": scope,
                            "count": drafts.len(),
                            "drafts": drafts,
                        }));
                    }
                    if drafts.is_empty() {
                        match scope.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                            Some(ns) => println!("No pending learning drafts in scope '{ns}'."),
                            None => println!("No pending learning drafts."),
                        }
                        return Ok(());
                    }
                    println!("Pending learning drafts ({}):", drafts.len());
                    for (idx, draft) in drafts.iter().enumerate() {
                        println!(
                            "{}. [{}] ({}, scope={}) {}",
                            idx + 1,
                            draft.id,
                            draft.kind.as_str(),
                            draft.scope,
                            draft.title
                        );
                        println!(
                            "   {}",
                            one_line_snippet(&draft.content, SNIPPET_MAX_CHARS)
                        );
                        println!(
                            "   Quote: \"{}\"",
                            one_line_snippet(&draft.quote, SNIPPET_MAX_CHARS)
                        );
                    }
                    Ok(())
                }
                "approve" => {
                    let Some(draft_id) = id.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--id is required for 'approve' action");
                    };
                    let saved = brain::learn::approve_draft(
                        paths,
                        draft_id,
                        content.as_deref(),
                        title.as_deref(),
                    )?;
                    if json {
                        return print_json(&json!({
                            "action": "approve",
                            "draft_id": draft_id,
                            "memory": saved,
                        }));
                    }
                    println!(
                        "Approved draft {draft_id} -> saved memory {} ({}, ns={}): {}",
                        saved.id,
                        saved.kind.as_str(),
                        saved.namespace,
                        saved.title
                    );
                    Ok(())
                }
                "reject" => {
                    let Some(draft_id) = id.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--id is required for 'reject' action");
                    };
                    let rejected = brain::learn::reject_draft(paths, draft_id)?;
                    if json {
                        return print_json(&json!({
                            "action": "reject",
                            "draft_id": draft_id,
                            "rejected": rejected,
                        }));
                    }
                    if rejected {
                        println!("Rejected draft {draft_id}.");
                    } else {
                        println!("Draft not found: {draft_id}.");
                    }
                    Ok(())
                }
                "export" => {
                    let markdown =
                        brain::learn::export_drafts_review_markdown(paths, scope.as_deref(), thai)?;
                    if json {
                        return print_json(&json!({
                            "action": "export",
                            "scope": scope,
                            "thai": thai,
                            "markdown": markdown,
                        }));
                    }
                    print!("{markdown}");
                    Ok(())
                }
                "clear" => {
                    let removed = brain::learn::clear_pending_drafts(paths, scope.as_deref())?;
                    if json {
                        return print_json(&json!({
                            "action": "clear",
                            "scope": scope,
                            "removed": removed,
                        }));
                    }
                    println!("Cleared {removed} pending learning draft(s).");
                    Ok(())
                }
                other => bail!(
                    "unsupported review action '{other}'; expected one of: list, approve, reject, export, clear"
                ),
            }
        }
        BrainCommand::VerifyQuote {
            memory_id,
            quote,
            source,
            audit_all,
            json,
        } => {
            if audit_all {
                let summary = brain::memory::audit_all_memory_quotes(paths, None)?;
                if json {
                    return print_json(&summary);
                }
                println!(
                    "Quote audit complete: checked={}, exact={}, normalized={}, drifted_or_missing={}",
                    summary.total_checked,
                    summary.verified_exact,
                    summary.verified_normalized,
                    summary.drifted_or_missing
                );
                for (mem_id, res) in &summary.results {
                    let status = if res.verified { "OK" } else { "DRIFT" };
                    println!(
                        "- [{status}] {mem_id} ({}) source={}",
                        res.match_kind,
                        res.matched_source.as_deref().unwrap_or("none")
                    );
                    if let Some(warning) = &res.warning {
                        println!("  Warning: {warning}");
                    }
                }
                return Ok(());
            }

            if let Some(mem_id) = memory_id
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                let result = brain::memory::verify_memory_quote(paths, mem_id, None)?;
                if json {
                    return print_json(&result);
                }
                print_quote_verification(&result);
                return Ok(());
            }

            if let Some(raw_quote) = quote.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                let result = brain::memory::verify_quote_in_sources(
                    paths,
                    raw_quote,
                    source.as_deref(),
                    None,
                )?;
                if json {
                    return print_json(&result);
                }
                print_quote_verification(&result);
                return Ok(());
            }

            bail!("specify --audit-all, --memory-id <ID>, or --quote <TEXT>");
        }
        BrainCommand::Exclude {
            folder,
            remove,
            purge,
            json,
        } => {
            if remove && purge {
                bail!("--remove and --purge cannot be used together");
            }
            let folder_trimmed = folder.as_deref().map(str::trim).filter(|s| !s.is_empty());
            let Some(target_raw) = folder_trimmed else {
                if remove || purge {
                    bail!("a folder path is required with --remove or --purge");
                }
                let folders = brain::exclude::list_excluded_folders(paths)?;
                if json {
                    return print_json(&json!({
                        "action": "list",
                        "count": folders.len(),
                        "folders": folders,
                    }));
                }
                if folders.is_empty() {
                    println!("No excluded folders configured.");
                    return Ok(());
                }
                println!("Excluded folders ({}):", folders.len());
                for (idx, entry) in folders.iter().enumerate() {
                    println!("{}. {entry}", idx + 1);
                }
                return Ok(());
            };

            let target = Path::new(target_raw);
            if remove {
                let removed = brain::exclude::remove_excluded_folder(paths, target)?;
                if json {
                    return print_json(&json!({
                        "action": "remove",
                        "folder": target_raw,
                        "removed": removed,
                    }));
                }
                if removed {
                    println!("Removed excluded folder: {target_raw}");
                } else {
                    println!("Excluded folder not found: {target_raw}");
                }
                Ok(())
            } else if purge {
                let report = brain::exclude::purge_excluded_everywhere(paths, target)?;
                if json {
                    return print_json(&report);
                }
                println!(
                    "Excluded & purged {}: docs_removed={}, chunks_removed={}, rag_chunks_evicted={}, drafts_removed={}",
                    report.folder,
                    report.docs_removed,
                    report.chunks_removed,
                    report.rag_chunks_evicted,
                    report.drafts_removed
                );
                if !report.quoting_memories.is_empty() {
                    println!(
                        "Preserved explicit memories quoting this folder ({}):",
                        report.quoting_memories.len()
                    );
                    for mem in &report.quoting_memories {
                        println!("  - {mem}");
                    }
                }
                Ok(())
            } else {
                let folders = brain::exclude::add_excluded_folder(paths, target)?;
                if json {
                    return print_json(&json!({
                        "action": "add",
                        "folder": target_raw,
                        "count": folders.len(),
                        "folders": folders,
                    }));
                }
                println!(
                    "Added excluded folder: {target_raw} (total excluded: {})",
                    folders.len()
                );
                Ok(())
            }
        }
        BrainCommand::Token {
            action,
            label,
            scope,
            read_write,
            ttl_days,
            id,
            json,
        } => {
            let normalized = action.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "list" => {
                    let tokens = brain::tokens::list_guest_tokens(paths)?;
                    if json {
                        return print_json(&json!({
                            "action": "list",
                            "count": tokens.len(),
                            "tokens": tokens,
                        }));
                    }
                    if tokens.is_empty() {
                        println!("No guest tokens configured.");
                        return Ok(());
                    }
                    println!("Guest tokens ({}):", tokens.len());
                    for (idx, tok) in tokens.iter().enumerate() {
                        let status = if tok.revoked { "revoked" } else { "active" };
                        println!(
                            "{}. [{}] {} ({}, {}, prefix={}, scopes=[{}], expires={})",
                            idx + 1,
                            tok.id,
                            tok.label,
                            status,
                            token_permission_str(tok.permission),
                            tok.token_prefix,
                            tok.scopes.join(", "),
                            tok.expires_at.as_deref().unwrap_or("never")
                        );
                    }
                    Ok(())
                }
                "create" => {
                    let Some(lbl) = label.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--label is required for 'create' action");
                    };
                    let permission = if read_write {
                        brain::tokens::TokenPermission::ReadWrite
                    } else {
                        brain::tokens::TokenPermission::ReadOnly
                    };
                    let created =
                        brain::tokens::create_guest_token(paths, lbl, scope, permission, ttl_days)?;
                    if json {
                        return print_json(&created);
                    }
                    println!(
                        "Created guest token {} ({}, {}, scopes=[{}], expires={})",
                        created.record.id,
                        created.record.label,
                        token_permission_str(created.record.permission),
                        created.record.scopes.join(", "),
                        created.record.expires_at.as_deref().unwrap_or("never")
                    );
                    println!("Token (shown once): {}", created.plaintext_token);
                    Ok(())
                }
                "revoke" => {
                    let target = id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .or_else(|| label.as_deref().map(str::trim).filter(|s| !s.is_empty()));
                    let Some(id_or_label) = target else {
                        bail!("--id (or --label) is required for 'revoke' action");
                    };
                    let revoked = brain::tokens::revoke_guest_token(paths, id_or_label)?;
                    if json {
                        return print_json(&json!({
                            "action": "revoke",
                            "target": id_or_label,
                            "revoked": revoked,
                        }));
                    }
                    if revoked {
                        println!("Revoked guest token: {id_or_label}");
                    } else {
                        println!("No active guest token found matching: {id_or_label}");
                    }
                    Ok(())
                }
                "rotate" => {
                    let target = id
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .or_else(|| label.as_deref().map(str::trim).filter(|s| !s.is_empty()));
                    let Some(id_or_label) = target else {
                        bail!("--id (or --label) is required for 'rotate' action");
                    };
                    let rotated = brain::tokens::rotate_guest_token(paths, id_or_label)?;
                    if json {
                        return print_json(&rotated);
                    }
                    println!(
                        "Rotated guest token -> new ID {} ({}, {}, scopes=[{}], expires={})",
                        rotated.record.id,
                        rotated.record.label,
                        token_permission_str(rotated.record.permission),
                        rotated.record.scopes.join(", "),
                        rotated.record.expires_at.as_deref().unwrap_or("never")
                    );
                    println!("Token (shown once): {}", rotated.plaintext_token);
                    Ok(())
                }
                other => bail!(
                    "unsupported token action '{other}'; expected one of: list, create, revoke, rotate"
                ),
            }
        }
        BrainCommand::IngestNoseknows {
            path,
            no_redact,
            json,
        } => {
            let target_dir = match path.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                Some(explicit) => PathBuf::from(explicit),
                None => match StorePaths::noseknows_legacy_dir() {
                    Some(legacy) => legacy,
                    None => bail!(
                        "could not determine home directory for default ~/.noseknows path; pass --path <DIR>"
                    ),
                },
            };
            let report =
                brain::ingest::ingest_noseknows_notes_dir(paths, &target_dir, !no_redact)?;
            if json {
                return print_json(&report);
            }
            println!(
                "Markdown vault ingest from {} complete in {} ms: {} docs total (added={}, updated={}, unchanged={}), {} chunks (files={}, pii_redactions={})",
                target_dir.display(),
                report.elapsed_ms,
                report.documents_total,
                report.documents_added,
                report.documents_updated,
                report.documents_skipped_unchanged,
                report.chunks_total,
                report.files_ingested,
                report.pii_redactions
            );
            if !report.warnings.is_empty() {
                println!("Warnings ({}):", report.warnings.len());
                for warning in &report.warnings {
                    println!("  - {warning}");
                }
            }
            Ok(())
        }
        BrainCommand::ExportNoseknows {
            out_dir,
            scope,
            include_docs,
            no_redact,
            json,
        } => {
            let report = brain::export_panyaforge_to_noseknows_md(
                paths,
                &brain::NoseKnowsExportConfig {
                    out_dir,
                    scope,
                    include_docs,
                    redact_secrets: !no_redact,
                },
            )?;
            if json {
                return print_json(&report);
            }
            println!(
                "Markdown vault export complete -> {} (memories={}, docs={}, files_written={}, skipped={})",
                report.notes_dir,
                report.memories_exported,
                report.docs_exported,
                report.files_written.len(),
                report.skipped
            );
            Ok(())
        }
        BrainCommand::Watch {
            paths: watch_paths,
            namespace,
            once,
            interval_secs,
            max_ticks,
            save,
            json,
        } => {
            let mut cfg = brain::load_watch_config(paths)?;
            let had_explicit_paths = !watch_paths.is_empty();
            if had_explicit_paths {
                cfg.paths = watch_paths;
            }
            let trimmed_ns = namespace.trim();
            if !trimmed_ns.is_empty()
                && (had_explicit_paths
                    || cfg.namespace.trim().is_empty()
                    || trimmed_ns != "default")
            {
                cfg.namespace = trimmed_ns.to_string();
            }
            let clamped_interval = interval_secs.clamp(1, 3600);
            if had_explicit_paths || save || interval_secs != 5 || cfg.interval_secs == 0 {
                cfg.interval_secs = clamped_interval;
            }
            if cfg.paths.is_empty() {
                bail!(
                    "no watch paths configured; pass one or more --path <DIR> arguments or save a watch config first"
                );
            }
            if save || had_explicit_paths {
                brain::save_watch_config(paths, &cfg)?;
            }

            if once || max_ticks == Some(1) {
                let report = brain::sync_watched_paths_once(paths, &cfg)?;
                if json {
                    return print_json(&report);
                }
                print_watch_sync_report(None, &cfg, &report);
                return Ok(());
            }

            let tick_limit = max_ticks.unwrap_or(0);
            let sleep_dur = std::time::Duration::from_secs(cfg.interval_secs.clamp(1, 3600));
            let mut tick: usize = 0;
            let mut bounded_reports: Vec<brain::WatchSyncReport> = Vec::new();
            loop {
                tick += 1;
                let report = brain::sync_watched_paths_once(paths, &cfg)?;
                if tick_limit > 0 {
                    if json {
                        bounded_reports.push(report);
                    } else {
                        print_watch_sync_report(Some(tick), &cfg, &report);
                    }
                    if tick >= tick_limit {
                        if json {
                            print_json(&json!({
                                "ticks": bounded_reports.len(),
                                "namespace": cfg.namespace,
                                "paths": cfg.paths,
                                "reports": bounded_reports,
                            }))?;
                        }
                        break;
                    }
                } else if json {
                    print_json(&report)?;
                } else {
                    print_watch_sync_report(Some(tick), &cfg, &report);
                }
                std::thread::sleep(sleep_dur);
            }
            Ok(())
        }
        BrainCommand::Blackboard {
            action,
            scope,
            agent,
            kind,
            title,
            content,
            id,
            ttl_minutes,
            include_resolved,
            json,
        } => {
            let normalized = action.trim().to_ascii_lowercase();
            match normalized.as_str() {
                "list" => {
                    let entries = brain::list_blackboard(
                        paths,
                        scope.as_deref(),
                        include_resolved,
                        brain::blackboard::MAX_BLACKBOARD_ENTRIES,
                    )?;
                    if json {
                        return print_json(&json!({
                            "action": "list",
                            "scope": scope,
                            "include_resolved": include_resolved,
                            "count": entries.len(),
                            "entries": entries,
                        }));
                    }
                    if entries.is_empty() {
                        println!("No blackboard entries found.");
                        return Ok(());
                    }
                    println!("Blackboard entries ({}):", entries.len());
                    for (idx, entry) in entries.iter().enumerate() {
                        let status = if entry.resolved {
                            if let Some(by) = &entry.resolved_by {
                                format!("resolved by {by}")
                            } else {
                                "resolved".to_string()
                            }
                        } else {
                            "active".to_string()
                        };
                        println!(
                            "{}. [{}] ({}, scope={}, agent={}, {}) {}",
                            idx + 1,
                            entry.id,
                            entry.kind.as_str(),
                            entry.scope,
                            entry.agent,
                            status,
                            entry.title
                        );
                        println!(
                            "   {}",
                            one_line_snippet(&entry.content, SNIPPET_MAX_CHARS)
                        );
                        println!("   expires={}", entry.expires_at);
                    }
                    Ok(())
                }
                "post" => {
                    let Some(raw_title) = title.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--title is required for 'post' action");
                    };
                    let Some(raw_content) =
                        content.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--content is required for 'post' action");
                    };
                    let parsed_kind = kind.as_deref().map(brain::BlackboardKind::parse_loose);
                    let entry = brain::post_blackboard(
                        paths,
                        brain::BlackboardPostRequest {
                            scope,
                            agent,
                            kind: parsed_kind,
                            title: raw_title.to_string(),
                            content: raw_content.to_string(),
                            tags: Vec::new(),
                            ttl_minutes,
                        },
                    )?;
                    if json {
                        return print_json(&entry);
                    }
                    println!(
                        "Posted blackboard entry {} [{}] (scope={}, agent={}, expires={}): {}",
                        entry.id,
                        entry.kind.as_str(),
                        entry.scope,
                        entry.agent,
                        entry.expires_at,
                        entry.title
                    );
                    Ok(())
                }
                "resolve" => {
                    let Some(entry_id) = id.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--id is required for 'resolve' action");
                    };
                    let entry =
                        brain::resolve_blackboard_entry(paths, entry_id, agent.as_deref(), None)?;
                    if json {
                        return print_json(&entry);
                    }
                    println!(
                        "Resolved blackboard entry {} (scope={}, resolved_by={}): {}",
                        entry.id,
                        entry.scope,
                        entry.resolved_by.as_deref().unwrap_or("unspecified"),
                        entry.title
                    );
                    Ok(())
                }
                "prune" => {
                    let pruned = brain::prune_expired_blackboard(paths)?;
                    if json {
                        return print_json(&json!({
                            "action": "prune",
                            "pruned": pruned,
                        }));
                    }
                    println!("Pruned {pruned} expired blackboard entry(ies).");
                    Ok(())
                }
                other => bail!(
                    "unsupported blackboard action '{other}'; expected one of: list, post, resolve, prune"
                ),
            }
        }
        BrainCommand::Consolidate {
            scope,
            commit,
            supersede_fragments,
            json,
        } => {
            let cfg = crate::brain::ConsolidationConfig {
                scope,
                commit,
                supersede_fragments,
                ..crate::brain::ConsolidationConfig::default()
            };
            let report = crate::brain::consolidate_memories_sleep(paths, &cfg)?;
            if json {
                return print_json(&report);
            }
            let mode_label = if report.dry_run { "dry-run" } else { "commit" };
            println!(
                "Sleep consolidation ({mode_label}): active_memories={}, clusters_found={}, cards_created={}, stale_candidates={}",
                report.total_active_memories,
                report.clusters_found,
                report.cards_created,
                report.stale_candidates_count
            );
            for (idx, card) in report.cards.iter().enumerate() {
                let committed = card.committed_memory_id.as_deref().unwrap_or("preview");
                println!(
                    "{}. [{committed}] ({}, scope={}, sources={}, avg_sim={:.2}) {}",
                    idx + 1,
                    card.kind.as_str(),
                    card.namespace,
                    card.source_memory_ids.len(),
                    card.avg_similarity,
                    card.title
                );
                println!("   {}", one_line_snippet(&card.content, SNIPPET_MAX_CHARS));
            }
            let stale: Vec<&crate::brain::RetentionScore> = report
                .retention_scores
                .iter()
                .filter(|item| item.stale_candidate)
                .take(10)
                .collect();
            if !stale.is_empty() {
                println!("\nStale memory candidates (top {}):", stale.len());
                for item in stale {
                    println!(
                        "  - [{}] ({}, retention={:.2}, age={:.1}d) {}",
                        item.memory_id,
                        item.namespace,
                        item.retention,
                        item.age_days,
                        item.title
                    );
                }
            }
            Ok(())
        }
        BrainCommand::Skills { scope, save, json } => {
            let mined = crate::brain::mine_procedural_skills(paths, scope.as_deref(), None)?;
            let (skills, saved_path) = if save {
                let mut merged = crate::brain::upsert_merge_skills(paths, &mined, None)?;
                merged.retain(|s| {
                    s.level != crate::brain::SkillLevel::Lv0Quarantined
                        && s.status != crate::brain::SkillStatus::Quarantined
                });
                if let Some(target_scope) =
                    scope.as_deref().map(str::trim).filter(|s| !s.is_empty())
                {
                    merged.retain(|s| s.scope.trim().eq_ignore_ascii_case(target_scope));
                }
                (merged, Some(crate::brain::skills_file_path(paths)))
            } else {
                (mined, None)
            };
            if json {
                return print_json(&json!({
                    "scope": scope,
                    "saved": save,
                    "saved_path": saved_path.as_ref().map(|p| p.display().to_string()),
                    "count": skills.len(),
                    "skills": skills,
                }));
            }
            if let Some(path) = &saved_path {
                println!(
                    "Saved {} procedural skill playbook(s) to {}",
                    skills.len(),
                    path.display()
                );
            }
            if skills.is_empty() {
                println!("No procedural skill playbooks mined.");
                return Ok(());
            }
            println!("Mined procedural skill playbooks ({}):", skills.len());
            for (idx, skill) in skills.iter().enumerate() {
                println!(
                    "{}. [{}] (scope={}, confidence={:.2}, evidence={}) {}",
                    idx + 1,
                    skill.id,
                    skill.scope,
                    skill.confidence,
                    skill.evidence_memory_ids.len(),
                    skill.title
                );
                if !skill.trigger_keywords.is_empty() {
                    println!("   triggers: {}", skill.trigger_keywords.join(", "));
                }
                for (step_idx, step) in skill.steps.iter().take(5).enumerate() {
                    println!(
                        "   {}. {}",
                        step_idx + 1,
                        one_line_snippet(step, SNIPPET_MAX_CHARS)
                    );
                }
                if !skill.pitfalls.is_empty() {
                    println!(
                        "   pitfalls: {}",
                        skill
                            .pitfalls
                            .iter()
                            .take(3)
                            .map(|p| one_line_snippet(p, SNIPPET_MAX_CHARS))
                            .collect::<Vec<_>>()
                            .join(" | ")
                    );
                }
            }
            Ok(())
        }
        BrainCommand::SyncBundle {
            action,
            file,
            namespace,
            since,
            dry_run,
            json,
        } => {
            use crate::brain::sync_bundle::{
                export_sync_bundle, import_sync_bundle, read_sync_bundle_file,
                verify_sync_bundle_integrity, write_sync_bundle_file, SyncBundleOptions,
            };

            let action_norm = action.trim().to_ascii_lowercase();
            match action_norm.as_str() {
                "export" => {
                    let bundle = export_sync_bundle(
                        paths,
                        SyncBundleOptions {
                            namespace,
                            since,
                            ..Default::default()
                        },
                        None,
                    )?;
                    if let Some(path) = file.as_ref() {
                        write_sync_bundle_file(&bundle, path)?;
                    }
                    if json {
                        return print_json(&bundle);
                    }
                    let value = serde_json::to_value(&bundle)?;
                    if let Some(path) = file.as_ref() {
                        println!("Exported Second Brain sync bundle to {}:", path.display());
                    } else {
                        println!("Exported Second Brain sync bundle:");
                    }
                    print_value_summary(&value);
                    Ok(())
                }
                "verify" => {
                    let Some(path) = file.as_ref().filter(|p| !p.as_os_str().is_empty()) else {
                        bail!("--file is required when --action verify is used");
                    };
                    let bundle = read_sync_bundle_file(path)?;
                    let valid = verify_sync_bundle_integrity(&bundle)?;
                    let value = serde_json::to_value(&bundle)?;
                    let bundle_id = value
                        .get("bundle_id")
                        .or_else(|| value.get("manifest").and_then(|m| m.get("bundle_id")))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    let sha256 = value
                        .get("sha256")
                        .or_else(|| value.get("content_sha256"))
                        .or_else(|| value.get("integrity_sha256"))
                        .or_else(|| value.get("checksum_sha256"))
                        .or_else(|| value.get("payload_sha256"))
                        .or_else(|| value.get("manifest").and_then(|m| m.get("sha256")))
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("");
                    if json {
                        print_json(&json!({
                            "valid": valid,
                            "bundle_id": bundle_id,
                            "sha256": sha256,
                        }))?;
                    } else {
                        println!(
                            "Sync bundle verification ({}): valid={}, bundle_id={}, sha256={}",
                            path.display(),
                            valid,
                            if bundle_id.is_empty() {
                                "unknown"
                            } else {
                                bundle_id
                            },
                            if sha256.is_empty() { "unknown" } else { sha256 },
                        );
                    }
                    if !valid {
                        anyhow::bail!("sync bundle SHA-256 verification failed");
                    }
                    Ok(())
                }
                "import" => {
                    let Some(path) = file.as_ref().filter(|p| !p.as_os_str().is_empty()) else {
                        bail!("--file is required when --action import is used");
                    };
                    let bundle = read_sync_bundle_file(path)?;
                    let report = import_sync_bundle(paths, &bundle, dry_run, None)?;
                    if json {
                        return print_json(&report);
                    }
                    let value = serde_json::to_value(&report)?;
                    println!(
                        "Sync bundle import {}({}):",
                        if dry_run { "[dry-run] " } else { "" },
                        path.display()
                    );
                    print_value_summary(&value);
                    Ok(())
                }
                other => {
                    bail!(
                        "unsupported sync-bundle action '{other}'; expected one of: export, verify, import"
                    )
                }
            }
        }
        BrainCommand::Workflows {
            namespace,
            min_occurrences,
            limit,
            json,
        } => {
            let ns_filter = namespace
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let report = brain::workflows::mine_recurring_workflows_scoped(
                paths,
                ns_filter,
                min_occurrences,
                limit,
                None,
            )?;
            if json {
                return print_json(&report);
            }
            let value = serde_json::to_value(&report)?;
            match ns_filter {
                Some(ns) => println!(
                    "Recurring developer workflows (namespace='{ns}', min_occurrences={min_occurrences}, limit={limit}):"
                ),
                None => println!(
                    "Recurring developer workflows (min_occurrences={min_occurrences}, limit={limit}):"
                ),
            }
            print_value_summary(&value);
            Ok(())
        }
        BrainCommand::Gaps {
            namespace,
            limit,
            json,
        } => {
            let ns_filter = namespace
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let report = brain::workflows::detect_knowledge_gaps_scoped(
                paths,
                ns_filter,
                limit,
                None,
            )?;
            if json {
                return print_json(&report);
            }
            let value = serde_json::to_value(&report)?;
            match ns_filter {
                Some(ns) => println!(
                    "Cross-session knowledge gaps (namespace='{ns}', limit={limit}):"
                ),
                None => println!("Cross-session knowledge gaps (limit={limit}):"),
            }
            print_value_summary(&value);
            Ok(())
        }
        BrainCommand::Workspace { command } => run_workspace_command(paths, *command),
    }
}

fn run_workspace_command(paths: &StorePaths, cmd: WorkspaceCommand) -> Result<()> {
    use crate::brain::workspace::{
        check_topic_drift_scoped, checkpoint_task, clear_temp_memories, complete_agent,
        complete_task, interrupt_task, promote_temp_memory, read_temp_memories_scoped,
        register_agent, resume_task, start_task, workspace_overview_scoped, write_temp_memory,
        AgentCompleteRequest, AgentRegisterRequest, AgentStatus, TaskCheckpointRequest,
        TaskCompleteRequest, TaskInterruptRequest, TaskPriority, TaskResumeRequest,
        TaskStartRequest, TempMemoryClearRequest, TempMemoryKind, TempMemoryPromoteRequest,
        TempMemoryReadQuery, TempMemoryVisibility, TempMemoryWriteRequest, TopicDriftRequest,
    };

    match cmd {
        WorkspaceCommand::Status {
            scope,
            conversation,
            json,
        } => {
            let overview = workspace_overview_scoped(
                paths,
                scope.as_deref(),
                conversation.as_deref(),
                None,
            )?;
            if json {
                return print_json(&overview);
            }
            println!(
                "Workspace status (scope={}, conversation={}): active_agents={}/{}, active_tasks={}, suspended_tasks={}, live_temp_memories={}, ownership_conflicts={}",
                overview.scope.as_deref().unwrap_or("all"),
                overview.conversation_id.as_deref().unwrap_or("all"),
                overview.active_agents_count,
                overview.total_agents_count,
                overview.active_tasks.len(),
                overview.suspended_tasks.len(),
                overview.live_temp_memories_count,
                overview.ownership_conflicts.len()
            );
            if !overview.agent_tree.is_empty() {
                println!("Agent tree:");
                for node in &overview.agent_tree {
                    print_agent_tree_node(node, 1);
                }
            }
            if !overview.ownership_conflicts.is_empty() {
                println!("Ownership conflicts:");
                for c in &overview.ownership_conflicts {
                    println!(
                        "  - {} (scope={}): {} vs {}",
                        c.path, c.scope, c.owner_agent_id, c.conflicting_agent_id
                    );
                }
            }
            if !overview.active_tasks.is_empty() {
                println!("Active tasks:");
                for task in &overview.active_tasks {
                    println!(
                        "  - [{}] (scope={}, conv={}, agent={}, priority={}) {} — {}",
                        task.id,
                        task.scope,
                        task.conversation_id,
                        task.agent_id,
                        task_priority_str(task.priority),
                        task.title,
                        one_line_snippet(&task.goal, SNIPPET_MAX_CHARS)
                    );
                }
            }
            if !overview.suspended_tasks.is_empty() {
                println!("Suspended tasks:");
                for task in &overview.suspended_tasks {
                    let cp = task
                        .checkpoint_summary
                        .as_deref()
                        .map(|s| format!(" | checkpoint: {}", one_line_snippet(s, 100)))
                        .unwrap_or_default();
                    println!(
                        "  - [{}] (scope={}, conv={}, agent={}, depth={}) {}{cp}",
                        task.id,
                        task.scope,
                        task.conversation_id,
                        task.agent_id,
                        task.depth,
                        task.title
                    );
                }
            }
            Ok(())
        }
        WorkspaceCommand::RegisterAgent {
            agent,
            parent,
            role,
            scope,
            conversation,
            worktree,
            own,
            ttl_minutes,
            json,
        } => {
            let result = register_agent(
                paths,
                AgentRegisterRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    parent_agent_id: parent,
                    role,
                    worktree,
                    owned_paths: own,
                    ttl_minutes,
                },
                None,
            )?;
            if json {
                return print_json(&result);
            }
            let a = &result.agent;
            println!(
                "Registered agent {} [{}] (scope={}, conv={}, role={}, depth={}, parent={}, expires={})",
                a.agent_id,
                a.status.as_str(),
                a.scope,
                a.conversation_id,
                a.role,
                a.depth,
                a.parent_agent_id.as_deref().unwrap_or("none"),
                a.expires_at
            );
            if let Some(wt) = a.worktree.as_deref() {
                println!("  worktree: {wt}");
            }
            if !a.owned_paths.is_empty() {
                println!("  owned_paths: {}", a.owned_paths.join(", "));
            }
            if !result.ownership_conflicts.is_empty() {
                println!(
                    "  ownership conflicts ({}):",
                    result.ownership_conflicts.len()
                );
                for c in &result.ownership_conflicts {
                    println!(
                        "    - {} (owner={} vs {})",
                        c.path, c.owner_agent_id, c.conflicting_agent_id
                    );
                }
            }
            Ok(())
        }
        WorkspaceCommand::CompleteAgent {
            agent,
            scope,
            summary,
            status,
            transfer_temp_to_parent,
            promote_temp,
            json,
        } => {
            let result = complete_agent(
                paths,
                AgentCompleteRequest {
                    scope,
                    agent_id: agent,
                    handoff_summary: summary,
                    status: status.as_deref().map(AgentStatus::parse_loose),
                    transfer_temp_to_parent,
                    promote_temp_ids: promote_temp,
                },
                None,
            )?;
            if json {
                return print_json(&result);
            }
            println!(
                "Agent {} marked {} (scope={}, transferred_temp={}, promoted_memories={})",
                result.agent.agent_id,
                result.agent.status.as_str(),
                result.agent.scope,
                result.transferred_temp_count,
                result.promoted_memory_ids.len()
            );
            if let Some(s) = result.agent.handoff_summary.as_deref() {
                println!("  summary: {}", one_line_snippet(s, SNIPPET_MAX_CHARS));
            }
            if !result.promoted_memory_ids.is_empty() {
                println!("  promoted: {}", result.promoted_memory_ids.join(", "));
            }
            Ok(())
        }
        WorkspaceCommand::TempWrite {
            title,
            content,
            scope,
            conversation,
            agent,
            task_id,
            kind,
            visibility,
            tag,
            ttl_minutes,
            json,
        } => {
            let item = write_temp_memory(
                paths,
                TempMemoryWriteRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    task_id,
                    kind: kind.as_deref().map(TempMemoryKind::parse_loose),
                    visibility: visibility.as_deref().map(TempMemoryVisibility::parse_loose),
                    title,
                    content,
                    tags: tag,
                    ttl_minutes,
                },
                None,
            )?;
            if json {
                return print_json(&item);
            }
            println!(
                "Saved temp memory {} [{}/{}] (scope={}, conv={}, agent={}, task={}, expires={}): {}",
                item.id,
                item.kind.as_str(),
                item.visibility.as_str(),
                item.scope,
                item.conversation_id,
                item.agent_id,
                item.task_id.as_deref().unwrap_or("none"),
                item.expires_at,
                item.title
            );
            println!("  {}", one_line_snippet(&item.content, SNIPPET_MAX_CHARS));
            Ok(())
        }
        WorkspaceCommand::TempRead {
            scope,
            conversation,
            agent,
            requester,
            task_id,
            kind,
            include_promoted,
            limit,
            json,
        } => {
            let items = read_temp_memories_scoped(
                paths,
                &TempMemoryReadQuery {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    requester_agent_id: requester,
                    task_id,
                    kind: kind.as_deref().map(TempMemoryKind::parse_loose),
                    include_promoted,
                    limit,
                },
                None,
            )?;
            if json {
                return print_json(&items);
            }
            if items.is_empty() {
                println!("No temp memories found.");
                return Ok(());
            }
            println!("Temp memories ({}):", items.len());
            for (idx, item) in items.iter().enumerate() {
                let promoted = item
                    .promoted_memory_id
                    .as_deref()
                    .map(|id| format!(", promoted={id}"))
                    .unwrap_or_default();
                println!(
                    "{}. [{}] ({}/{}, scope={}, agent={}, task={}{promoted}) {}",
                    idx + 1,
                    item.id,
                    item.kind.as_str(),
                    item.visibility.as_str(),
                    item.scope,
                    item.agent_id,
                    item.task_id.as_deref().unwrap_or("none"),
                    item.title
                );
                println!("   {}", one_line_snippet(&item.content, SNIPPET_MAX_CHARS));
                println!("   expires={}", item.expires_at);
            }
            Ok(())
        }
        WorkspaceCommand::TempPromote {
            temp_id,
            namespace,
            kind,
            pin,
            importance,
            json,
        } => {
            let result = promote_temp_memory(
                paths,
                TempMemoryPromoteRequest {
                    temp_id,
                    namespace,
                    memory_kind: kind.as_deref().map(MemoryKind::parse_loose),
                    pinned: Some(pin),
                    importance,
                },
                None,
            )?;
            if json {
                return print_json(&result);
            }
            println!(
                "Promoted temp memory {} -> permanent memory {} (namespace={}): {}",
                result.temp_item.id, result.memory_id, result.namespace, result.temp_item.title
            );
            Ok(())
        }
        WorkspaceCommand::TempClear {
            scope,
            conversation,
            agent,
            task_id,
            temp_id,
            json,
        } => {
            let result = clear_temp_memories(
                paths,
                TempMemoryClearRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    task_id,
                    temp_id,
                },
                None,
            )?;
            if json {
                return print_json(&result);
            }
            println!("Cleared {} temp memor(ies).", result.removed_count);
            Ok(())
        }
        WorkspaceCommand::TaskStart {
            title,
            goal,
            step,
            priority,
            scope,
            conversation,
            agent,
            parent_task_id,
            json,
        } => {
            let frame = start_task(
                paths,
                TaskStartRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    parent_task_id,
                    title,
                    goal,
                    steps: parse_cli_task_steps(&step),
                    priority: priority.as_deref().map(TaskPriority::parse_loose),
                },
                None,
            )?;
            if json {
                return print_json(&frame);
            }
            println!(
                "Started task {} [{}] (scope={}, conv={}, agent={}, depth={}, priority={}, steps={}): {}",
                frame.id,
                frame.status.as_str(),
                frame.scope,
                frame.conversation_id,
                frame.agent_id,
                frame.depth,
                task_priority_str(frame.priority),
                frame.steps.len(),
                frame.title
            );
            println!("  goal: {}", one_line_snippet(&frame.goal, SNIPPET_MAX_CHARS));
            Ok(())
        }
        WorkspaceCommand::TaskCheckpoint {
            task_id,
            summary,
            step,
            pin_temp,
            subagent,
            scope,
            conversation,
            agent,
            json,
        } => {
            let steps = if step.is_empty() {
                None
            } else {
                Some(parse_cli_task_steps(&step))
            };
            let frame = checkpoint_task(
                paths,
                TaskCheckpointRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    task_id,
                    checkpoint_summary: summary,
                    steps,
                    pin_temp_memory_ids: pin_temp,
                    attach_subagent_ids: subagent,
                },
                None,
            )?;
            if json {
                return print_json(&frame);
            }
            println!(
                "Checkpointed task {} [{}] (steps={}, pinned_temp={}, subagents={}): {}",
                frame.id,
                frame.status.as_str(),
                frame.steps.len(),
                frame.pinned_temp_memory_ids.len(),
                frame.subagent_ids.len(),
                frame.title
            );
            if let Some(cp) = frame.checkpoint_summary.as_deref() {
                println!("  checkpoint: {}", one_line_snippet(cp, SNIPPET_MAX_CHARS));
            }
            Ok(())
        }
        WorkspaceCommand::TaskInterrupt {
            new_title,
            new_goal,
            new_step,
            checkpoint,
            reason,
            priority,
            scope,
            conversation,
            agent,
            json,
        } => {
            let result = interrupt_task(
                paths,
                TaskInterruptRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    checkpoint_summary: checkpoint,
                    interrupt_reason: reason,
                    new_title,
                    new_goal,
                    new_steps: parse_cli_task_steps(&new_step),
                    priority: priority.as_deref().map(TaskPriority::parse_loose),
                    pin_temp_memory_ids: Vec::new(),
                },
                None,
            )?;
            if json {
                return print_json(&result);
            }
            println!(
                "Interrupted -> active task {} (depth={}, stack_depth={}): {}",
                result.active_task.id,
                result.active_task.depth,
                result.stack_depth,
                result.active_task.title
            );
            if let Some(susp) = &result.suspended_task {
                println!("  suspended: {} ({})", susp.id, susp.title);
                if let Some(cp) = susp.checkpoint_summary.as_deref() {
                    println!("  checkpoint: {}", one_line_snippet(cp, SNIPPET_MAX_CHARS));
                }
            }
            Ok(())
        }
        WorkspaceCommand::TaskResume {
            task_id,
            current_checkpoint,
            scope,
            conversation,
            agent,
            json,
        } => {
            let briefing = resume_task(
                paths,
                TaskResumeRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    task_id,
                    current_checkpoint_summary: current_checkpoint,
                },
                None,
            )?;
            if json {
                return print_json(&briefing);
            }
            println!(
                "Resumed task {} (resume_count={}, remaining_steps={}, restored_temp={}, subagents={}, still_suspended={}): {}",
                briefing.resumed_task.id,
                briefing.resumed_task.resume_count,
                briefing.remaining_steps.len(),
                briefing.restored_temp_memories.len(),
                briefing.related_subagents.len(),
                briefing.still_suspended_count,
                briefing.resumed_task.title
            );
            println!("  {}", briefing.pullback_prompt_en);
            Ok(())
        }
        WorkspaceCommand::TaskComplete {
            task_id,
            summary,
            no_auto_pullback,
            clear_temp,
            scope,
            conversation,
            agent,
            json,
        } => {
            let result = complete_task(
                paths,
                TaskCompleteRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    task_id,
                    completion_summary: summary,
                    auto_pullback: !no_auto_pullback,
                    clear_task_temp_memory: clear_temp,
                },
                None,
            )?;
            if json {
                return print_json(&result);
            }
            println!(
                "Completed task {} (cleared_temp={}): {}",
                result.completed_task.id, result.cleared_temp_count, result.completed_task.title
            );
            if let Some(s) = result.completed_task.completion_summary.as_deref() {
                println!("  summary: {}", one_line_snippet(s, SNIPPET_MAX_CHARS));
            }
            if let Some(pb) = &result.pullback {
                println!(
                    "  pullback -> {} ({}): {}",
                    pb.resumed_task.id, pb.resumed_task.title, pb.pullback_prompt_en
                );
            }
            Ok(())
        }
        WorkspaceCommand::CheckDrift {
            message,
            scope,
            conversation,
            agent,
            lang,
            json,
        } => {
            let assessment = check_topic_drift_scoped(
                paths,
                &TopicDriftRequest {
                    scope,
                    conversation_id: conversation,
                    agent_id: agent,
                    message,
                    lang,
                },
                None,
            )?;
            if json {
                return print_json(&assessment);
            }
            println!(
                "Topic drift: on_topic={}, level={}, action={}, similarity={:.2}",
                assessment.on_topic,
                drift_level_str(assessment.drift_level),
                drift_action_str(assessment.recommended_action),
                assessment.similarity_score
            );
            println!("  reason: {}", assessment.reason);
            if let Some(active) = &assessment.active_task {
                println!("  active_task: {} ({})", active.id, active.title);
            }
            if let Some(matched) = assessment.matched_suspended_task_id.as_deref() {
                println!("  matched_suspended_task: {matched}");
            }
            if let Some(prompt) = assessment.pullback_prompt.as_deref() {
                println!("  pullback: {prompt}");
            }
            Ok(())
        }
    }
}

fn parse_cli_task_steps(raw_steps: &[String]) -> Vec<crate::brain::workspace::TaskStep> {
    use crate::brain::workspace::{TaskStep, TaskStepStatus};

    raw_steps
        .iter()
        .filter_map(|raw| {
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                return None;
            }
            if let Some((prefix, rest)) = trimmed.split_once(':') {
                let norm_prefix = prefix.trim().to_ascii_lowercase().replace(['-', ' '], "_");
                let rest_trimmed = rest.trim();
                let explicit_status = match norm_prefix.as_str() {
                    "pending" => Some(TaskStepStatus::Pending),
                    "in_progress" => Some(TaskStepStatus::InProgress),
                    "done" | "completed" => Some(TaskStepStatus::Done),
                    "blocked" => Some(TaskStepStatus::Blocked),
                    _ => None,
                };
                if let (Some(status), false) = (explicit_status, rest_trimmed.is_empty()) {
                    return Some(TaskStep {
                        title: rest_trimmed.to_string(),
                        status,
                        owner_agent_id: None,
                        note: None,
                    });
                }
            }
            Some(TaskStep {
                title: trimmed.to_string(),
                status: TaskStepStatus::Pending,
                owner_agent_id: None,
                note: None,
            })
        })
        .collect()
}

fn print_agent_tree_node(node: &crate::brain::workspace::AgentTreeNode, indent: usize) {
    let pad = "  ".repeat(indent);
    let active = node.active_task_title.as_deref().unwrap_or("none");
    let wt = node
        .agent
        .worktree
        .as_deref()
        .map(|w| format!(", worktree={w}"))
        .unwrap_or_default();
    println!(
        "{pad}- {} [{}] (role={}, active_task={}, suspended={}, temp={}, owned={}{wt})",
        node.agent.agent_id,
        node.agent.status.as_str(),
        node.agent.role,
        active,
        node.suspended_task_count,
        node.temp_memory_count,
        node.agent.owned_paths.len()
    );
    for child in &node.children {
        print_agent_tree_node(child, indent + 1);
    }
}

fn task_priority_str(priority: crate::brain::workspace::TaskPriority) -> &'static str {
    match priority {
        crate::brain::workspace::TaskPriority::Normal => "normal",
        crate::brain::workspace::TaskPriority::High => "high",
        crate::brain::workspace::TaskPriority::Urgent => "urgent",
    }
}

fn drift_level_str(level: crate::brain::workspace::DriftLevel) -> &'static str {
    match level {
        crate::brain::workspace::DriftLevel::Aligned => "aligned",
        crate::brain::workspace::DriftLevel::SlightTangent => "slight_tangent",
        crate::brain::workspace::DriftLevel::OffTopicInterrupt => "off_topic_interrupt",
        crate::brain::workspace::DriftLevel::ReturnSignal => "return_signal",
    }
}

fn drift_action_str(action: crate::brain::workspace::DriftRecommendedAction) -> &'static str {
    match action {
        crate::brain::workspace::DriftRecommendedAction::ContinueActive => "continue_active",
        crate::brain::workspace::DriftRecommendedAction::SuggestInterrupt => "suggest_interrupt",
        crate::brain::workspace::DriftRecommendedAction::PullbackToSuspended => {
            "pullback_to_suspended"
        }
        crate::brain::workspace::DriftRecommendedAction::None => "none",
    }
}

/// Dispatch Hybrid RAG CLI subcommands.
pub async fn run_rag_command(paths: &StorePaths, cmd: RagCommand) -> Result<()> {
    paths.ensure_dirs()?;

    match cmd {
        RagCommand::Index {
            provider,
            dim,
            endpoint,
            model,
            api_key_env,
            json,
        } => {
            let existing_index = rag::vector::VectorIndex::load(paths)?;
            let has_explicit_override = provider.is_some()
                || dim.is_some()
                || endpoint.is_some()
                || model.is_some()
                || api_key_env.is_some();

            let cfg = if !has_explicit_override {
                rag::vector::resolve_effective_embedding_config_checked(
                    paths,
                    existing_index.as_ref(),
                )?
            } else {
                let base = rag::vector::resolve_effective_embedding_config(
                    paths,
                    existing_index.as_ref(),
                );
                let effective_provider = match provider {
                    Some(p) => p,
                    None if endpoint.is_some() || model.is_some() || api_key_env.is_some() => {
                        "openai_compat".to_string()
                    }
                    None => base.provider.clone(),
                };
                if effective_provider.trim().eq_ignore_ascii_case("local_hash") {
                    let effective_dim = dim.unwrap_or(
                        if base.provider.trim().eq_ignore_ascii_case("local_hash") {
                            base.dim
                        } else {
                            256
                        },
                    );
                    EmbeddingConfig {
                        provider: "local_hash".to_string(),
                        dim: effective_dim,
                        endpoint_url: None,
                        model: None,
                        api_key_env: None,
                    }
                } else {
                    EmbeddingConfig {
                        provider: effective_provider,
                        dim: dim.unwrap_or(base.dim),
                        endpoint_url: endpoint.or(base.endpoint_url),
                        model: model.or(base.model),
                        api_key_env: api_key_env.or(base.api_key_env),
                    }
                }
            };
            let stats = rag::index_brain_with_config(paths, &cfg).await?;
            if json {
                return print_json(&stats);
            }
            println!(
                "RAG index built in {} ms: {} chunks, {} terms, avg_len={:.1}, provider={} ({}d)",
                stats.elapsed_ms,
                stats.chunks_indexed,
                stats.vocab_size,
                stats.avg_doc_len,
                stats.embedding_provider,
                stats.embedding_dim
            );
            Ok(())
        }
        RagCommand::Query {
            query,
            mode,
            top_k,
            namespace,
            source,
            budget,
            pack_only,
            json,
        } => {
            let req = RagQueryRequest {
                query,
                mode: RetrievalMode::parse_loose(&mode),
                top_k,
                namespace,
                source,
                max_context_tokens: budget,
                ..RagQueryRequest::default()
            };
            let resp = rag::query_rag(paths, &req)?;
            if json {
                return print_json(&resp);
            }
            if pack_only {
                println!("{}", resp.packed_context.text);
                return Ok(());
            }
            println!(
                "RAG query [{}] ({} hits from {} candidates in {} ms):",
                resp.mode.as_str(),
                resp.hits.len(),
                resp.total_candidates,
                resp.elapsed_ms
            );
            if resp.hits.is_empty() {
                println!("No matching chunks found.");
                return Ok(());
            }
            for hit in &resp.hits {
                println!(
                    "{} {} (score={:.4}, bm25={:.3}, vec={:.3}, ns={}, src={})",
                    hit.citation_id,
                    hit.chunk.doc_title,
                    hit.score,
                    hit.bm25_score,
                    hit.vector_score,
                    hit.chunk.namespace,
                    hit.chunk.source
                );
                if !hit.chunk.section.is_empty() {
                    println!("   Section: {}", hit.chunk.section);
                }
                println!("   {}", one_line_snippet(&hit.chunk.text, SNIPPET_MAX_CHARS));
            }
            println!(
                "Packed context: {} chunks (~{}/{} tokens)",
                resp.packed_context.chunks_included,
                resp.packed_context.token_estimate,
                resp.packed_context.budget_tokens
            );
            Ok(())
        }
        RagCommand::Suggest {
            prefix,
            limit,
            json,
        } => {
            let suggestions = rag::suggest_corpus_terms(paths, &prefix, limit)?;
            if json {
                let rows: Vec<serde_json::Value> = suggestions
                    .iter()
                    .map(|(term, doc_freq)| {
                        json!({
                            "term": term,
                            "doc_freq": doc_freq,
                        })
                    })
                    .collect();
                return print_json(&json!({
                    "prefix": prefix,
                    "limit": limit,
                    "count": rows.len(),
                    "suggestions": rows,
                }));
            }
            if suggestions.is_empty() {
                if prefix.trim().is_empty() {
                    println!("No indexed corpus terms found.");
                } else {
                    println!("No corpus terms matching prefix '{prefix}'.");
                }
                return Ok(());
            }
            if prefix.trim().is_empty() {
                println!("Top corpus terms ({}):", suggestions.len());
            } else {
                println!(
                    "Corpus term suggestions for '{prefix}' ({}):",
                    suggestions.len()
                );
            }
            for (idx, (term, doc_freq)) in suggestions.iter().enumerate() {
                println!("{}. {term} (df={doc_freq})", idx + 1);
            }
            Ok(())
        }
        RagCommand::Health { top_terms, json } => {
            let bm25_loaded = rag::bm25::Bm25Index::load(paths)?;
            let bm25_present = bm25_loaded.is_some();
            let bm25 = bm25_loaded.unwrap_or_default();
            let top_terms_list = bm25.top_terms(top_terms);

            let vector_loaded = rag::vector::VectorIndex::load(paths)?;
            let vector_present = vector_loaded.is_some();
            let vector = vector_loaded.unwrap_or_default();
            let vector_health = vector.health();

            let stats = rag::load_stats(paths);

            if json {
                let top_terms_rows: Vec<serde_json::Value> = top_terms_list
                    .iter()
                    .map(|(term, doc_freq)| {
                        json!({
                            "term": term,
                            "doc_freq": doc_freq,
                        })
                    })
                    .collect();
                return print_json(&json!({
                    "bm25": {
                        "present": bm25_present,
                        "doc_count": bm25.doc_count(),
                        "vocab_size": bm25.vocab_size(),
                        "avg_doc_len": bm25.avg_doc_len(),
                        "top_terms": top_terms_rows,
                    },
                    "vector": {
                        "present": vector_present,
                        "count": vector_health.count,
                        "dim": vector_health.dim,
                        "provider": vector_health.provider,
                        "zero_vectors": vector_health.zero_vectors,
                        "mean_l2_norm": vector_health.mean_l2_norm,
                        "approx_ram_bytes": vector_health.approx_ram_bytes,
                    },
                    "stats": stats,
                }));
            }

            println!("Hybrid RAG Health");
            println!(
                "BM25F:       present={bm25_present}, docs={}, vocab={}, avg_doc_len={:.2}",
                bm25.doc_count(),
                bm25.vocab_size(),
                bm25.avg_doc_len()
            );
            let provider = if vector_health.provider.is_empty() {
                "unindexed"
            } else {
                vector_health.provider.as_str()
            };
            println!(
                "Vector:      present={vector_present}, count={}, dim={}, provider={provider}, zero_vectors={}, mean_l2_norm={:.4}, approx_ram_bytes={}",
                vector_health.count,
                vector_health.dim,
                vector_health.zero_vectors,
                vector_health.mean_l2_norm,
                vector_health.approx_ram_bytes
            );
            if let Some(st) = stats {
                println!(
                    "Last Stats:  chunks={}, vocab={}, avg_doc_len={:.2}, provider={} ({}d), indexed_at={}, elapsed_ms={}",
                    st.chunks_indexed,
                    st.vocab_size,
                    st.avg_doc_len,
                    st.embedding_provider,
                    st.embedding_dim,
                    st.indexed_at,
                    st.elapsed_ms
                );
            } else {
                println!("Last Stats:  none");
            }
            if top_terms_list.is_empty() {
                println!("Top Terms:   none");
            } else {
                let formatted = top_terms_list
                    .iter()
                    .map(|(term, df)| format!("{term} ({df})"))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("Top Terms ({}): {formatted}", top_terms_list.len());
            }
            Ok(())
        }
        RagCommand::Agentic {
            query,
            top_k,
            max_hops,
            namespace,
            budget,
            no_raptor,
            json,
        } => {
            let req = crate::rag::AgenticRagRequest {
                query,
                top_k,
                max_hops,
                namespace,
                max_context_tokens: budget,
                use_raptor_context: !no_raptor,
                ..crate::rag::AgenticRagRequest::default()
            };
            let resp = crate::rag::query_rag_agentic_scoped(paths, &req, None)?;
            if json {
                return print_json(&resp);
            }
            println!(
                "Agentic RAG ({} hits, {} sub-queries, {} hops, confidence={:.3}, {} ms):",
                resp.hits.len(),
                resp.sub_queries.len(),
                resp.hops.len(),
                resp.confidence,
                resp.elapsed_ms
            );
            if !resp.bridge_terms.is_empty() {
                println!("Bridge terms: {}", resp.bridge_terms.join(", "));
            }
            if !resp.raptor_summaries.is_empty() {
                println!("RAPTOR summaries: {}", resp.raptor_summaries.len());
            }
            if resp.hits.is_empty() {
                println!("No matching chunks found.");
                return Ok(());
            }
            print_rag_hits(&resp.hits);
            println!(
                "Packed context: {} chunks (~{}/{} tokens)",
                resp.packed_context.chunks_included,
                resp.packed_context.token_estimate,
                resp.packed_context.budget_tokens
            );
            Ok(())
        }
        RagCommand::Rerank {
            query,
            top_k,
            namespace,
            blend_alpha,
            json,
        } => {
            let rag_req = RagQueryRequest {
                query,
                mode: RetrievalMode::Hybrid,
                top_k,
                namespace,
                ..RagQueryRequest::default()
            };
            let rerank_cfg = crate::rag::RerankConfig {
                blend_alpha,
                top_k,
                ..crate::rag::RerankConfig::default()
            };
            let resp = crate::rag::query_rag_reranked_scoped(paths, &rag_req, &rerank_cfg, None)?;
            if json {
                return print_json(&resp);
            }
            println!(
                "RAG rerank [MaxSim] ({} hits, {} signals in {} ms):",
                resp.hits.len(),
                resp.signals.len(),
                resp.elapsed_ms
            );
            if resp.hits.is_empty() {
                println!("No matching chunks found.");
                return Ok(());
            }
            print_rag_hits(&resp.hits);
            Ok(())
        }
        RagCommand::Raptor {
            action,
            query,
            top_k,
            namespace,
            json,
        } => {
            let action_norm = action.trim().to_ascii_lowercase();
            match action_norm.as_str() {
                "build" => {
                    let tree = crate::rag::build_raptor_index(paths)?;
                    if json {
                        return print_json(&tree);
                    }
                    println!(
                        "RAPTOR index built (v{} at {}): {} nodes ({} level-1, {} level-2), covering {} chunks",
                        tree.version,
                        tree.built_at,
                        tree.nodes.len(),
                        tree.level1_count,
                        tree.level2_count,
                        tree.total_chunks_covered
                    );
                    Ok(())
                }
                "query" => {
                    let Some(query_text) =
                        query.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    else {
                        bail!("--query is required when --action query is used");
                    };
                    let resp = crate::rag::query_raptor_scoped(
                        paths,
                        query_text,
                        top_k,
                        namespace.as_deref(),
                        None,
                    )?;
                    if json {
                        return print_json(&resp);
                    }
                    println!(
                        "RAPTOR query ({} hits from {} nodes in {} ms):",
                        resp.hits.len(),
                        resp.total_nodes_searched,
                        resp.elapsed_ms
                    );
                    if resp.hits.is_empty() {
                        println!("No matching RAPTOR summary nodes found.");
                        return Ok(());
                    }
                    if !resp.summary_context.trim().is_empty() {
                        println!("{}", resp.summary_context.trim());
                    }
                    Ok(())
                }
                other => {
                    bail!("unsupported raptor action '{other}'; expected one of: build, query")
                }
            }
        }
        RagCommand::BudgetPack {
            query,
            budget,
            namespace,
            code_target,
            profile,
            json,
        } => {
            use crate::rag::budget::{pack_adaptive_budget_scoped, BudgetPackRequest};

            let resp = pack_adaptive_budget_scoped(
                paths,
                BudgetPackRequest {
                    query,
                    token_budget: budget,
                    namespace,
                    code_target,
                    profile,
                },
                None,
            )?;
            if json {
                return print_json(&resp);
            }
            let mut summary_val = serde_json::to_value(&resp)?;
            if let Some(obj) = summary_val.as_object_mut() {
                obj.remove("packed_prompt");
            }
            println!("Adaptive budget pack summary:");
            print_value_summary(&summary_val);
            if !resp.packed_prompt.trim().is_empty() {
                println!("\n{}", resp.packed_prompt.trim());
            }
            Ok(())
        }
        RagCommand::Verify {
            answer,
            query,
            namespace,
            top_k,
            no_rules,
            json,
        } => {
            use crate::rag::verifier::{verify_answer_scoped, VerifyAnswerRequest};

            let report = verify_answer_scoped(
                paths,
                VerifyAnswerRequest {
                    answer,
                    query,
                    namespace,
                    passages: Vec::new(),
                    top_k: top_k.clamp(1, 20),
                    check_standing_rules: !no_rules,
                },
                None,
            )?;
            if json {
                return print_json(&report);
            }
            let report_val = serde_json::to_value(&report)?;
            print_verification_report(&report_val);
            Ok(())
        }
        RagCommand::Prospective {
            query,
            active_file,
            namespace,
            top_k,
            no_code_impact,
            as_of,
            json,
        } => {
            let req = crate::rag::ProspectiveContextRequest {
                query,
                active_file: active_file
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
                namespace: namespace
                    .map(|ns| ns.trim().to_string())
                    .filter(|ns| !ns.is_empty()),
                top_k,
                include_code_impact: !no_code_impact,
                include_workflows: true,
                as_of: as_of
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty()),
            };
            let resp = crate::rag::predict_next_context_scoped(paths, &req, None)?;
            if json {
                return print_json(&resp);
            }
            print_prospective_context_response(&resp);
            Ok(())
        }
    }
}

fn print_prospective_context_response(resp: &crate::rag::ProspectiveContextResponse) {
    let active_label = resp.active_file.as_deref().unwrap_or("none");
    println!(
        "Prospective Context [intent={}, active_file={active_label}] in {} ms",
        resp.detected_intent.as_str(),
        resp.elapsed_ms,
    );
    if !resp.anticipatory_brief_en.trim().is_empty() {
        println!("Brief: {}", resp.anticipatory_brief_en.trim());
    }
    println!(
        "Wave-2 PPR: triggered={} | coverage {:.0}% ({}/{}) -> {:.0}% ({}/{}) | entropy {:.3} -> {:.3}",
        resp.wave2_triggered,
        resp.sufficiency_before.facet_coverage_ratio * 100.0,
        resp.sufficiency_before.covered_facets.len(),
        resp.sufficiency_before.total_facets,
        resp.sufficiency_after.facet_coverage_ratio * 100.0,
        resp.sufficiency_after.covered_facets.len(),
        resp.sufficiency_after.total_facets,
        resp.sufficiency_before.ppr_entropy,
        resp.sufficiency_after.ppr_entropy,
    );
    if !resp.sufficiency_before.trigger_reasons.is_empty() {
        println!(
            "Wave-2 reasons: {}",
            resp.sufficiency_before.trigger_reasons.join(", ")
        );
    }

    if resp.next_hop_passages.is_empty() {
        println!("Next-hop passages: none");
    } else {
        println!("Next-hop passages ({}):", resp.next_hop_passages.len());
        print_hippo_hit_list(&resp.next_hop_passages);
    }

    if !resp.predicted_latent_links.is_empty() {
        println!(
            "Predicted latent links ({}):",
            resp.predicted_latent_links.len()
        );
        for (idx, edge) in resp.predicted_latent_links.iter().enumerate() {
            let witnesses = if edge.shared_witnesses.is_empty() {
                "-".to_string()
            } else {
                edge.shared_witnesses.join(", ")
            };
            println!(
                "  {}. {} <~> {} (score={:.3}, reason={}, witnesses={witnesses})",
                idx + 1,
                edge.surface_a,
                edge.surface_b,
                edge.score,
                edge.reason,
            );
        }
    }

    if !resp.decision_warnings.is_empty() {
        println!("ADR / Decision warnings ({}):", resp.decision_warnings.len());
        for (idx, warn) in resp.decision_warnings.iter().enumerate() {
            println!(
                "  {}. [{}] {}: {}",
                idx + 1,
                warn.status,
                warn.title,
                one_line_snippet(&warn.summary, SNIPPET_MAX_CHARS),
            );
            if !warn.rejected_alternatives.is_empty() {
                println!(
                    "     Rejected alternatives: {}",
                    warn.rejected_alternatives.join(", ")
                );
            }
            if !warn.related_files.is_empty() {
                println!("     Related files: {}", warn.related_files.join(", "));
            }
        }
    }

    if !resp.workflow_and_rule_hints.is_empty() {
        println!(
            "Workflow & rule hints ({}):",
            resp.workflow_and_rule_hints.len()
        );
        for (idx, hint) in resp.workflow_and_rule_hints.iter().enumerate() {
            println!(
                "  {}. [{} / {}] {}: {}",
                idx + 1,
                hint.source_kind,
                hint.namespace,
                hint.title,
                one_line_snippet(&hint.detail, SNIPPET_MAX_CHARS),
            );
        }
    }

    if let Some(blast) = &resp.code_blast_hint {
        if blast.omitted_for_scope {
            println!(
                "Code blast-radius [{}]: omitted for scoped caller",
                blast.target
            );
        } else {
            println!(
                "Code blast-radius [{}]: direct_dependents={}, transitive_dependents={}, recommended_tests={}",
                blast.target,
                blast.direct_dependents.len(),
                blast.transitive_dependents.len(),
                blast.recommended_tests.len(),
            );
            if !blast.direct_dependents.is_empty() {
                println!(
                    "  Direct dependents: {}",
                    blast.direct_dependents.join(", ")
                );
            }
            if !blast.recommended_tests.is_empty() {
                println!(
                    "  Recommended tests: {}",
                    blast.recommended_tests.join(", ")
                );
            }
        }
    }
}

fn print_verification_report(report_val: &serde_json::Value) {
    let verdict = report_val
        .get("verdict")
        .and_then(serde_json::Value::as_str)
        .unwrap_or("unknown");
    let groundedness = report_val
        .get("groundedness_score")
        .and_then(serde_json::Value::as_f64)
        .unwrap_or(0.0);
    let citation_precision = report_val
        .get("citation_precision")
        .and_then(serde_json::Value::as_f64)
        .map_or_else(|| "n/a".to_string(), |v| format!("{v:.3}"));
    let total_claims = report_val
        .get("total_claims")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let supported_claims = report_val
        .get("supported_claims")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let partial_claims = report_val
        .get("partially_supported_claims")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let unsupported_claims = report_val
        .get("unsupported_claims")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let misattributed_claims = report_val
        .get("misattributed_claims")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let contradicted_claims = report_val
        .get("contradicted_claims")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);
    let passages_used = report_val.get("passages_used").map_or(0, |v| {
        v.as_u64()
            .or_else(|| v.as_array().and_then(|arr| u64::try_from(arr.len()).ok()))
            .unwrap_or(0)
    });
    let latency_ms = report_val
        .get("latency_ms")
        .and_then(serde_json::Value::as_u64)
        .unwrap_or(0);

    println!(
        "Answer Verification (ผลการตรวจสอบความน่าเชื่อถือ): verdict={verdict} | groundedness={groundedness:.3} | citation_precision={citation_precision} | passages={passages_used} | {latency_ms} ms"
    );
    println!(
        "Claims (สรุปข้ออ้าง): total={total_claims} (supported={supported_claims}, partial={partial_claims}, unsupported={unsupported_claims}, misattributed={misattributed_claims}, contradicted={contradicted_claims})"
    );

    let empty: &[serde_json::Value] = &[];
    let flagged = report_val
        .get("flagged_claims")
        .and_then(serde_json::Value::as_array)
        .map_or(empty, Vec::as_slice);
    if flagged.is_empty() {
        println!("Flagged claims (ข้ออ้างที่ถูกเตือน): none (ไม่พบข้ออ้างที่ต้องตรวจสอบ)");
    } else {
        println!("Flagged claims (ข้ออ้างที่ถูกเตือน — {}):", flagged.len());
        for (idx, item) in flagged.iter().enumerate() {
            if let Some(text) = item.as_str() {
                println!(
                    "  {}. {}",
                    idx + 1,
                    one_line_snippet(text, SNIPPET_MAX_CHARS)
                );
            } else if let Some(obj) = item.as_object() {
                let status = obj
                    .get("status")
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("flagged");
                let claim_text = obj
                    .get("claim")
                    .or_else(|| obj.get("text"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                let reason = obj
                    .get("reason")
                    .or_else(|| obj.get("rationale"))
                    .and_then(serde_json::Value::as_str)
                    .unwrap_or("");
                if !claim_text.is_empty() && !reason.is_empty() {
                    println!(
                        "  {}. [{status}] {} — {}",
                        idx + 1,
                        one_line_snippet(claim_text, SNIPPET_MAX_CHARS),
                        one_line_snippet(reason, SNIPPET_MAX_CHARS)
                    );
                } else if !claim_text.is_empty() {
                    println!(
                        "  {}. [{status}] {}",
                        idx + 1,
                        one_line_snippet(claim_text, SNIPPET_MAX_CHARS)
                    );
                } else if let Ok(compact) = serde_json::to_string(item) {
                    println!(
                        "  {}. {}",
                        idx + 1,
                        one_line_snippet(&compact, SNIPPET_MAX_CHARS)
                    );
                }
            } else if let Ok(compact) = serde_json::to_string(item) {
                println!(
                    "  {}. {}",
                    idx + 1,
                    one_line_snippet(&compact, SNIPPET_MAX_CHARS)
                );
            }
        }
    }
}

fn print_rag_hits(hits: &[crate::brain::types::RagHit]) {
    for hit in hits {
        println!(
            "{} {} (score={:.4}, bm25={:.3}, vec={:.3}, ns={}, src={})",
            hit.citation_id,
            hit.chunk.doc_title,
            hit.score,
            hit.bm25_score,
            hit.vector_score,
            hit.chunk.namespace,
            hit.chunk.source
        );
        if !hit.chunk.section.is_empty() {
            println!("   Section: {}", hit.chunk.section);
        }
        println!("   {}", one_line_snippet(&hit.chunk.text, SNIPPET_MAX_CHARS));
    }
}

/// Dispatch Knowledge Graph & GraphRAG CLI subcommands.
pub fn run_graph_command(paths: &StorePaths, cmd: GraphCommand) -> Result<()> {
    paths.ensure_dirs()?;

    match cmd {
        GraphCommand::Build { json } => {
            let report = graphrag::build_graph_from_brain(paths)?;
            if json {
                return print_json(&report);
            }
            println!(
                "Knowledge graph built in {} ms: {} entities, {} edges, {} claims, {} communities (docs={}, chunks={})",
                report.elapsed_ms,
                report.entities_count,
                report.edges_count,
                report.claims_count,
                report.communities_count,
                report.docs_processed,
                report.chunks_processed
            );
            Ok(())
        }
        GraphCommand::Query {
            query,
            mode,
            top_k,
            hops,
            namespace,
            json,
        } => {
            let req = GraphQueryRequest {
                query,
                mode,
                top_k,
                max_hops: hops,
                namespace,
                ..GraphQueryRequest::default()
            };
            let resp = graphrag::query_graphrag(paths, &req)?;
            if json {
                return print_json(&resp);
            }
            println!(
                "GraphRAG query [{}] in {} ms: {} entities, {} edges, {} communities, {} supporting chunks",
                resp.mode,
                resp.elapsed_ms,
                resp.matched_entities.len(),
                resp.subgraph_edges.len(),
                resp.matched_communities.len(),
                resp.supporting_chunks.len()
            );
            if !resp.synthesis_en.trim().is_empty() {
                println!("\n{}", resp.synthesis_en.trim());
            }
            if !resp.matched_entities.is_empty() {
                let names = resp
                    .matched_entities
                    .iter()
                    .take(10)
                    .map(|e| format!("{} ({})", e.name, e.entity_type.as_str()))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("\nEntities: {names}");
            }
            if !resp.supporting_chunks.is_empty() {
                println!(
                    "Packed context: {} chunks (~{}/{} tokens)",
                    resp.packed_context.chunks_included,
                    resp.packed_context.token_estimate,
                    resp.packed_context.budget_tokens
                );
            }
            Ok(())
        }
        GraphCommand::Neighbors {
            entity,
            hops,
            max_nodes,
            json,
        } => {
            let (entities, edges) =
                graphrag::get_entity_neighbors(paths, &entity, hops, max_nodes)?;
            if json {
                return print_json(&json!({
                    "entity": entity,
                    "hops": hops,
                    "max_nodes": max_nodes,
                    "entities": entities,
                    "edges": edges,
                }));
            }
            if entities.is_empty() {
                println!("No matching entities found for '{entity}'.");
                return Ok(());
            }
            let id_to_name: HashMap<&str, &str> = entities
                .iter()
                .map(|e| (e.id.as_str(), e.name.as_str()))
                .collect();
            println!(
                "Neighborhood for '{entity}' (hops={hops}, nodes={}, edges={}):",
                entities.len(),
                edges.len()
            );
            for node in &entities {
                println!(
                    "  * {} [{}] (degree={}, pagerank={:.4})",
                    node.name,
                    node.entity_type.as_str(),
                    node.degree,
                    node.pagerank
                );
            }
            for edge in &edges {
                let src = id_to_name
                    .get(edge.source_id.as_str())
                    .copied()
                    .unwrap_or(edge.source_id.as_str());
                let dst = id_to_name
                    .get(edge.target_id.as_str())
                    .copied()
                    .unwrap_or(edge.target_id.as_str());
                println!("  - {src} --[{}]--> {dst} (w={:.2})", edge.relation, edge.weight);
            }
            Ok(())
        }
        GraphCommand::Path {
            from,
            to,
            max_hops,
            json,
        } => {
            let result = graphrag::find_entity_path(paths, &from, &to, max_hops)?;
            if json {
                return print_json(&result);
            }
            if !result.found {
                println!("No path found between '{from}' and '{to}' within {max_hops} hops.");
                if !result.explanation_en.trim().is_empty() {
                    println!("{}", result.explanation_en.trim());
                }
                return Ok(());
            }
            let chain = result
                .entities
                .iter()
                .map(|e| e.name.as_str())
                .collect::<Vec<_>>()
                .join(" -> ");
            println!("Path ({} hops): {chain}", result.hops);
            if !result.explanation_en.trim().is_empty() {
                println!("{}", result.explanation_en.trim());
            }
            Ok(())
        }
        GraphCommand::Communities { limit, json } => {
            let communities = graphrag::list_communities(paths, limit)?;
            if json {
                return print_json(&communities);
            }
            if communities.is_empty() {
                println!("No communities detected yet.");
                return Ok(());
            }
            println!("Graph communities ({}):", communities.len());
            for comm in &communities {
                println!(
                    "- #{} {} (entities={}, density={:.2}, rank={:.3})",
                    comm.id,
                    comm.title,
                    comm.entity_ids.len(),
                    comm.density,
                    comm.rank_score
                );
                if !comm.top_entities.is_empty() {
                    println!("  Top entities: {}", comm.top_entities.join(", "));
                }
                if !comm.summary_en.trim().is_empty() {
                    println!("  {}", one_line_snippet(&comm.summary_en, SNIPPET_MAX_CHARS));
                }
            }
            Ok(())
        }
        GraphCommand::Export {
            format,
            max_nodes,
            out,
        } => {
            let normalized = format.trim().to_ascii_lowercase();
            let rendered = match normalized.as_str() {
                "mermaid" | "mmd" => graphrag::export_graph_mermaid(paths, max_nodes)?,
                "graphml" | "xml" => graphrag::export_graph_graphml(paths)?,
                other => {
                    bail!(
                        "unsupported graph export format '{other}'; expected 'mermaid' or 'graphml'"
                    );
                }
            };
            if let Some(out_path) = out {
                let target = Path::new(&out_path);
                atomic_write(target, rendered.as_bytes()).with_context(|| {
                    format!("failed to write graph export to {}", target.display())
                })?;
                println!("Exported {normalized} graph to {}", target.display());
            } else {
                println!("{rendered}");
            }
            Ok(())
        }
        GraphCommand::Health { json } => {
            let report = graphrag::graph_health(paths)?;
            if json {
                return print_json(&report);
            }
            println!("Knowledge Graph health:");
            print_value_summary(&report);
            Ok(())
        }
        GraphCommand::Bridges { limit, json } => {
            let snapshot = graphrag::load_or_build_graph(paths)?;
            let bridges = graphrag::graph::find_bridge_entities(&snapshot, limit);
            if json {
                return print_json(&bridges);
            }
            if bridges.is_empty() {
                println!("No cross-community bridge entities found.");
                return Ok(());
            }
            println!("Bridge entities ({}):", bridges.len());
            for (idx, bridge) in bridges.iter().enumerate() {
                let communities = bridge
                    .connected_communities
                    .iter()
                    .map(|cid| format!("#{cid}"))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!(
                    "{}. {} [{}] (score={:.3}, cross_weight={:.2}, communities={})",
                    idx + 1,
                    bridge.name,
                    bridge.entity_type.as_str(),
                    bridge.bridge_score,
                    bridge.cross_edge_weight,
                    communities
                );
            }
            Ok(())
        }
        GraphCommand::Temporal {
            after,
            before,
            json,
        } => {
            let snapshot = graphrag::load_or_build_graph(paths)?;
            let filtered = graphrag::graph::filter_graph_by_time_range(
                &snapshot,
                after.as_deref(),
                before.as_deref(),
            );
            if json {
                return print_json(&filtered);
            }
            println!(
                "Temporal graph window (after={}, before={}): {} entities, {} edges, {} claims, {} communities",
                after.as_deref().unwrap_or("*"),
                before.as_deref().unwrap_or("*"),
                filtered.entities.len(),
                filtered.edges.len(),
                filtered.claims.len(),
                filtered.communities.len()
            );
            for entity in filtered.entities.iter().take(15) {
                println!(
                    "  * {} [{}] (degree={}, pagerank={:.4}, seen={}..{})",
                    entity.name,
                    entity.entity_type.as_str(),
                    entity.degree,
                    entity.pagerank,
                    entity.first_seen,
                    entity.last_seen
                );
            }
            Ok(())
        }
        GraphCommand::Search {
            query,
            entity_type,
            limit,
            json,
        } => {
            let parsed_type = entity_type
                .as_deref()
                .map(parse_entity_type)
                .transpose()?
                .flatten();
            let entities = graphrag::search_graph_entities(paths, &query, parsed_type, limit)?;
            if json {
                return print_json(&entities);
            }
            if entities.is_empty() {
                println!("No matching entities found for '{query}'.");
                return Ok(());
            }
            println!("Graph entities matching '{query}' ({}):", entities.len());
            for (idx, entity) in entities.iter().enumerate() {
                println!(
                    "{}. {} [{}] (degree={}, mentions={}, pagerank={:.4})",
                    idx + 1,
                    entity.name,
                    entity.entity_type.as_str(),
                    entity.degree,
                    entity.mention_count,
                    entity.pagerank
                );
                if !entity.description.trim().is_empty() {
                    println!(
                        "   {}",
                        one_line_snippet(&entity.description, SNIPPET_MAX_CHARS)
                    );
                }
            }
            Ok(())
        }
        GraphCommand::Patch {
            doc_ids,
            removed_ids,
            json,
        } => {
            let report = crate::graphrag::patch_graph_incremental(paths, &doc_ids, &removed_ids)?;
            if json {
                return print_json(&report);
            }
            println!(
                "Knowledge graph patched in {} ms (fallback={}): docs_patched={}, docs_removed={}, entities=+{} ~{} -{} (total={}), edges=+{} -{} (total={}), claims=+{} -{}, communities={}",
                report.elapsed_ms,
                report.full_rebuild_fallback,
                report.docs_patched,
                report.docs_removed,
                report.entities_added,
                report.entities_updated,
                report.entities_removed,
                report.total_entities,
                report.edges_added,
                report.edges_removed,
                report.total_edges,
                report.claims_added,
                report.claims_removed,
                report.total_communities
            );
            Ok(())
        }
        GraphCommand::TimeTravel {
            query,
            as_of,
            mode,
            scope,
            top_k,
            json,
        } => {
            let req = GraphQueryRequest {
                query,
                mode,
                top_k,
                namespace: scope,
                ..GraphQueryRequest::default()
            };
            let resp =
                crate::graphrag::query_graph_bitemporal(paths, &req, as_of.as_deref(), None)?;
            if json {
                return print_json(&resp);
            }
            let as_of_label = as_of
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("current active beliefs");
            println!(
                "Bi-Temporal GraphRAG query [{}] as_of={as_of_label} in {} ms: {} entities, {} edges, {} communities, {} supporting chunks",
                resp.mode,
                resp.elapsed_ms,
                resp.matched_entities.len(),
                resp.subgraph_edges.len(),
                resp.matched_communities.len(),
                resp.supporting_chunks.len()
            );
            if !resp.synthesis_en.trim().is_empty() {
                println!("\n{}", resp.synthesis_en.trim());
            }
            if !resp.matched_entities.is_empty() {
                let names = resp
                    .matched_entities
                    .iter()
                    .take(10)
                    .map(|e| format!("{} ({})", e.name, e.entity_type.as_str()))
                    .collect::<Vec<_>>()
                    .join(", ");
                println!("\nEntities: {names}");
            }
            if !resp.supporting_chunks.is_empty() {
                println!(
                    "Packed context: {} chunks (~{}/{} tokens)",
                    resp.packed_context.chunks_included,
                    resp.packed_context.token_estimate,
                    resp.packed_context.budget_tokens
                );
            }
            Ok(())
        }
        GraphCommand::Contradictions { scope, json } => {
            let scope_slice: Option<Vec<String>> = scope
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(|s| vec![s.to_string()]);
            let report = crate::graphrag::graph_bitemporal_report(paths, scope_slice.as_deref())?;
            if json {
                return print_json(&report);
            }
            println!(
                "Bi-Temporal belief analysis (analyzed_at={}): total_facts={}, active={}, superseded={}, disputed={}, contradictions={}",
                report.analyzed_at,
                report.total_facts,
                report.active_facts,
                report.superseded_facts,
                report.disputed_facts,
                report.contradictions.len()
            );
            if report.contradictions.is_empty() {
                println!("No belief contradictions detected.");
                return Ok(());
            }
            for (idx, item) in report.contradictions.iter().enumerate() {
                println!(
                    "{}. [{}] {} --[{}]--> {} vs {} ({})",
                    idx + 1,
                    item.id,
                    item.subject_name,
                    item.relation_family,
                    item.older_target,
                    item.newer_target,
                    item.resolution
                );
                println!(
                    "   {}",
                    one_line_snippet(&item.explanation_en, SNIPPET_MAX_CHARS)
                );
            }
            Ok(())
        }
        GraphCommand::CodeImpact {
            action,
            repo_dir,
            target,
            files,
            to,
            max_hops,
            top_k,
            limit,
            json,
        } => {
            let action_norm = action.trim().to_ascii_lowercase();
            match action_norm.as_str() {
                "build" => {
                    let repo_path = repo_dir
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(Path::new);
                    let index = crate::graphrag::build_and_save_code_impact(paths, repo_path)?;
                    if json {
                        return print_json(&index);
                    }
                    let value = serde_json::to_value(&index)?;
                    println!("Code Impact index built:");
                    print_value_summary(&value);
                    Ok(())
                }
                "blast-radius" | "blast_radius" => {
                    let Some(target_name) = target
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        bail!("--target is required when --action blast-radius is used");
                    };
                    let hops = max_hops.clamp(1, 6);
                    let report = crate::graphrag::query_code_blast_radius(paths, target_name, hops)?;
                    if json {
                        return print_json(&report);
                    }
                    let value = serde_json::to_value(&report)?;
                    println!("Code blast-radius report for '{target_name}' (max_hops={hops}):");
                    print_value_summary(&value);
                    Ok(())
                }
                "orphans" => {
                    let index = if let Some(existing) = crate::graphrag::load_code_impact(paths)? {
                        existing
                    } else {
                        let repo_path = repo_dir
                            .as_deref()
                            .map(str::trim)
                            .filter(|s| !s.is_empty())
                            .map(Path::new);
                        crate::graphrag::build_and_save_code_impact(paths, repo_path)?
                    };
                    let orphans = crate::graphrag::find_orphan_symbols(&index, limit);
                    if json {
                        return print_json(&orphans);
                    }
                    if orphans.is_empty() {
                        println!("No orphan code symbols found.");
                        return Ok(());
                    }
                    println!("Orphan code symbols ({}):", orphans.len());
                    for (idx, sym) in orphans.iter().enumerate() {
                        println!("{}.", idx + 1);
                        let value = serde_json::to_value(sym)?;
                        print_value_summary(&value);
                    }
                    Ok(())
                }
                "hotspots" => {
                    let index = crate::graphrag::load_code_impact(paths)?.unwrap_or_default();
                    let report = crate::graphrag::code_impact::compute_repo_hotspots(&index, top_k);
                    if json {
                        return print_json(&report);
                    }
                    let value = serde_json::to_value(&report)?;
                    println!("Repository code hotspots (top_k={top_k}):");
                    print_value_summary(&value);
                    Ok(())
                }
                "recommend-tests" | "recommend_tests" => {
                    let mut changed = parse_csv_items(files.as_deref());
                    if changed.is_empty() {
                        changed.extend(
                            target
                                .as_deref()
                                .map(str::trim)
                                .filter(|s| !s.is_empty())
                                .map(str::to_string),
                        );
                    }
                    if changed.is_empty() {
                        bail!(
                            "--files (comma-separated) or --target is required when --action recommend-tests is used"
                        );
                    }
                    let index = crate::graphrag::load_code_impact(paths)?.unwrap_or_default();
                    let report = crate::graphrag::code_impact::recommend_tests_for_changed_files(
                        &index, &changed, max_hops,
                    );
                    if json {
                        return print_json(&report);
                    }
                    let value = serde_json::to_value(&report)?;
                    println!(
                        "Recommended tests for {} changed file(s) (max_hops={max_hops}):",
                        changed.len()
                    );
                    print_value_summary(&value);
                    if let Some(cmds) = value
                        .get("suggested_commands")
                        .and_then(serde_json::Value::as_array)
                        .filter(|arr| !arr.is_empty())
                    {
                        println!("Suggested commands:");
                        for cmd in cmds.iter().filter_map(serde_json::Value::as_str) {
                            println!("  $ {cmd}");
                        }
                    }
                    Ok(())
                }
                "trace" => {
                    let Some(from) = target
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        bail!("--target (source file/symbol) is required when --action trace is used");
                    };
                    let Some(dest) = to
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    else {
                        bail!("--to (destination file/symbol) is required when --action trace is used");
                    };
                    let index = crate::graphrag::load_code_impact(paths)?.unwrap_or_default();
                    let report = crate::graphrag::code_impact::trace_symbol_call_chain(
                        &index, from, dest, max_hops,
                    );
                    if json {
                        return print_json(&report);
                    }
                    let value = serde_json::to_value(&report)?;
                    println!(
                        "Code call-chain trace from '{from}' to '{dest}' (max_hops={max_hops}):"
                    );
                    print_value_summary(&value);
                    if let Some(path) = value
                        .get("path")
                        .or_else(|| value.get("shortest_path"))
                        .and_then(serde_json::Value::as_array)
                        .filter(|arr| !arr.is_empty())
                    {
                        let segments: Vec<String> = path
                            .iter()
                            .filter_map(|node| {
                                node.as_str().map(str::to_string).or_else(|| {
                                    node.get("file_path")
                                        .or_else(|| node.get("symbol"))
                                        .or_else(|| node.get("name"))
                                        .and_then(serde_json::Value::as_str)
                                        .map(str::to_string)
                                })
                            })
                            .collect();
                        if !segments.is_empty() {
                            println!("Path: {}", segments.join(" -> "));
                        }
                    }
                    Ok(())
                }
                other => {
                    bail!(
                        "unsupported code-impact action '{other}'; expected one of: build, blast-radius, orphans, hotspots, recommend-tests, trace"
                    )
                }
            }
        }
        GraphCommand::Why { topic, scope, json } => {
            let trimmed_topic = topic.trim();
            if trimmed_topic.is_empty() {
                bail!("topic must not be empty");
            }
            let scope_filter = scope
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let explanation = crate::graphrag::explain_decision_why_scoped(
                paths,
                trimmed_topic,
                scope_filter,
                None,
            )?;
            if json {
                return print_json(&explanation);
            }
            let value = serde_json::to_value(&explanation)?;
            println!("Decision lineage for '{trimmed_topic}':");
            print_value_summary(&value);
            Ok(())
        }
        GraphCommand::Decisions { scope, limit, json } => {
            let scope_filter = scope
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let decisions = crate::graphrag::list_decision_timeline_scoped(
                paths,
                scope_filter,
                limit,
                None,
            )?;
            if json {
                return print_json(&decisions);
            }
            if decisions.is_empty() {
                println!("No architectural decisions recorded yet.");
                return Ok(());
            }
            println!("Architectural decision timeline ({}):", decisions.len());
            for (idx, decision) in decisions.iter().enumerate() {
                println!("{}.", idx + 1);
                let value = serde_json::to_value(decision)?;
                print_value_summary(&value);
            }
            Ok(())
        }
        GraphCommand::HippoBuild {
            dry_run,
            namespace,
            json,
        } => {
            let scoped_namespaces: Option<Vec<String>> = namespace
                .as_deref()
                .map(|raw| {
                    raw.split(',')
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .map(ToOwned::to_owned)
                        .collect::<Vec<_>>()
                })
                .filter(|list| !list.is_empty());
            let persisted = !dry_run && namespace.is_none();
            let stats = if let Some(scopes) = scoped_namespaces.as_deref() {
                crate::graphrag::hippo::hippo_dual_graph_stats_scoped(paths, Some(scopes))?
            } else if dry_run || namespace.is_some() {
                crate::graphrag::hippo::load_or_build_hippo_dual_graph_with_persist(paths, false)?
                    .stats
            } else {
                crate::graphrag::hippo::build_and_save_hippo_dual_graph(paths)?.stats
            };
            if json {
                return print_json(&stats);
            }
            let mode = if persisted {
                "built & saved"
            } else if scoped_namespaces.is_some() {
                "inspected (scoped, no disk write)"
            } else {
                "inspected (dry-run, no disk write)"
            };
            let top_hub = match (&stats.max_hub_phrase, stats.max_hub_degree) {
                (Some(phrase), deg) if deg > 0 => format!("{phrase} (deg={deg})"),
                _ => "none".to_string(),
            };
            println!(
                "HippoRAG Dual-Graph {mode} in {} ms: {} phrases, {} passages, {} triples, {} synonym edges, {} containment edges, avg_degree={:.2}, top_hub={top_hub}",
                stats.elapsed_ms,
                stats.phrase_count,
                stats.passage_count,
                stats.triple_count,
                stats.synonym_edge_count,
                stats.containment_edge_count,
                stats.avg_node_degree,
            );
            Ok(())
        }
        GraphCommand::HippoQuery {
            query,
            mode,
            top_k,
            namespace,
            passage_weight,
            intent,
            as_of,
            conductance,
            no_pattern_separation,
            hub_inhibition,
            wave2,
            json,
        } => {
            let parsed_mode = match mode.trim().to_ascii_lowercase().replace('-', "_").as_str() {
                "enhanced" | "panyaforge_enhanced" | "panya_forge_enhanced" => {
                    crate::graphrag::hippo::HippoRetrievalMode::PanyaForgeEnhanced
                }
                "v2" | "hippo_v2" | "hipporag_v2" | "hippo_v2_faithful" | "faithful" => {
                    crate::graphrag::hippo::HippoRetrievalMode::HippoV2Faithful
                }
                _ => bail!(
                    "unsupported --mode '{}'; expected one of: enhanced, v2",
                    mode.trim()
                ),
            };
            if !passage_weight.is_finite() || !(0.0..=1.0).contains(&passage_weight) {
                bail!(
                    "invalid --passage-weight '{passage_weight}'; expected a finite number in 0.0..=1.0"
                );
            }
            if let Some(hi) = hub_inhibition {
                if !hi.is_finite() || !(0.0..=1.0).contains(&hi) {
                    bail!(
                        "invalid --hub-inhibition '{hi}'; expected a finite number in 0.0..=1.0"
                    );
                }
            }

            let trimmed_intent = intent
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty());
            let trimmed_as_of = as_of
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string);

            let base_req = crate::graphrag::hippo::HippoQueryRequest {
                query,
                mode: parsed_mode,
                top_k,
                namespace: namespace
                    .map(|ns| ns.trim().to_string())
                    .filter(|ns| !ns.is_empty()),
                passage_node_weight: passage_weight,
                ..Default::default()
            };

            let use_conductance = wave2
                || conductance
                || trimmed_intent.is_some()
                || trimmed_as_of.is_some()
                || no_pattern_separation
                || hub_inhibition.is_some();

            if use_conductance {
                let intent_override = match trimmed_intent {
                    Some(raw) => match crate::graphrag::hippo::HippoQueryIntent::parse_intent(raw) {
                        Some(parsed) => Some(parsed),
                        None => bail!(
                            "unsupported --intent '{raw}'; expected one of: temporal, causal, multihop, thematic, code, procedural, balanced"
                        ),
                    },
                    None => None,
                };
                let default_hub_inhibition =
                    crate::graphrag::hippo::PatternSeparationConfig::default()
                        .hub_inhibition_strength;
                let creq = crate::graphrag::hippo::ConductanceQueryRequest {
                    base: base_req,
                    intent_override,
                    as_of: trimmed_as_of,
                    enable_typed_conductance: true,
                    pattern_separation: crate::graphrag::hippo::PatternSeparationConfig {
                        enabled: !no_pattern_separation,
                        hub_inhibition_strength: hub_inhibition.unwrap_or(default_hub_inhibition),
                        ..Default::default()
                    },
                };
                if wave2 {
                    let w2_req = crate::rag::Wave2PprRequest {
                        conductance: creq,
                        wave2_config: crate::rag::Wave2PprConfig::default(),
                    };
                    let w2_resp = crate::rag::query_wave2_hippo_scoped(paths, &w2_req, None)?;
                    if json {
                        return print_json(&w2_resp);
                    }
                    print_wave2_hippo_response(&w2_resp);
                    return Ok(());
                }
                let cresp =
                    crate::graphrag::hippo::query_hippo_conductance_scoped(paths, &creq, None)?;
                if json {
                    return print_json(&cresp);
                }
                let resp = &cresp.response;
                let as_of_label = cresp.as_of.as_deref().unwrap_or("live");
                println!(
                    "HippoRAG Conductance Query [mode={}, intent={} ({:.2}), as_of={}] in {} ms (ppr_iters={}, entropy={:.3}, seeds={} phrases / {} passages)",
                    resp.mode.as_str(),
                    cresp.detected_intent.as_str(),
                    cresp.intent_confidence,
                    as_of_label,
                    resp.elapsed_ms,
                    resp.ppr_iterations,
                    resp.ppr_entropy,
                    resp.phrase_seed_count,
                    resp.passage_seed_count,
                );
                if !cresp.intent_cues.is_empty() {
                    println!("Intent cues: {}", cresp.intent_cues.join(", "));
                }
                let ps = &cresp.pattern_separation;
                println!(
                    "Pattern Separation [enabled={}]: inhibited_hubs={} (min_deg={}), orthogonalized_dups={}, superseded_attenuated={}, as_of_filtered={}",
                    ps.enabled,
                    ps.inhibited_hubs.len(),
                    ps.hub_threshold_degree,
                    ps.orthogonalized_duplicates,
                    ps.superseded_edges_attenuated,
                    ps.as_of_filtered_passages,
                );
                if !ps.inhibited_hubs.is_empty() {
                    let hubs: Vec<String> = ps
                        .inhibited_hubs
                        .iter()
                        .map(|h| {
                            format!(
                                "{} (deg={}, x{:.2})",
                                h.surface, h.degree, h.conductance_factor
                            )
                        })
                        .collect();
                    println!("Inhibited hubs ({}): {}", hubs.len(), hubs.join(", "));
                }
                print_hippo_query_body(resp);
                return Ok(());
            }

            let resp = crate::graphrag::hippo::query_hippo_scoped(paths, &base_req, None)?;
            if json {
                return print_json(&resp);
            }
            println!(
                "HippoRAG Query [mode={}] in {} ms (ppr_iters={}, entropy={:.3}, seeds={} phrases / {} passages)",
                resp.mode.as_str(),
                resp.elapsed_ms,
                resp.ppr_iterations,
                resp.ppr_entropy,
                resp.phrase_seed_count,
                resp.passage_seed_count,
            );
            print_hippo_query_body(&resp);
            Ok(())
        }
        GraphCommand::PredictLinks {
            target,
            top_k,
            namespace,
            min_score,
            json,
        } => {
            if let Some(ms) = min_score {
                if !ms.is_finite() || !(0.0..=10.0).contains(&ms) {
                    bail!(
                        "invalid --min-score '{ms}'; expected a finite number in 0.0..=10.0"
                    );
                }
            }
            let req = crate::graphrag::hippo::LinkPredictionQueryRequest {
                target: target
                    .map(|t| t.trim().to_string())
                    .filter(|t| !t.is_empty()),
                namespace: namespace
                    .map(|ns| ns.trim().to_string())
                    .filter(|ns| !ns.is_empty()),
                top_k,
                min_score,
            };
            let resp = crate::graphrag::hippo::predict_links_scoped(paths, &req, None)?;
            if json {
                return print_json(&resp);
            }
            let target_label = resp.target.as_deref().unwrap_or("global");
            println!(
                "CA3 Pattern Completion [target={target_label}] in {} ms (evaluated={} candidates, supernodes={})",
                resp.elapsed_ms, resp.total_candidates_evaluated, resp.supernode_count
            );
            if resp.predicted_links.is_empty() {
                println!("No latent links predicted.");
            } else {
                println!("Predicted latent bridges ({}):", resp.predicted_links.len());
                println!(
                    "  {:<3} {:<40} {:>6}  {:<18} Shared Witnesses",
                    "#", "Latent Bridge", "Score", "Reason"
                );
                for (idx, edge) in resp.predicted_links.iter().enumerate() {
                    let pair = format!("{} <~> {}", edge.surface_a, edge.surface_b);
                    let witnesses = if edge.shared_witnesses.is_empty() {
                        "-".to_string()
                    } else {
                        edge.shared_witnesses.join(", ")
                    };
                    println!(
                        "  {:<3} {:<40} {:>6.3}  {:<18} {}",
                        idx + 1,
                        pair,
                        edge.score,
                        edge.reason,
                        witnesses
                    );
                }
            }
            if !resp.trace_en.trim().is_empty() {
                println!("Trace: {}", resp.trace_en);
            }
            Ok(())
        }
        GraphCommand::Plasticity {
            action,
            namespace,
            decay_only,
            json,
        } => {
            let namespace = namespace
                .map(|ns| ns.trim().to_string())
                .filter(|ns| !ns.is_empty());
            match action.trim().to_ascii_lowercase().as_str() {
                "stats" | "status" => {
                    let scope_vec = namespace.as_deref().map(|ns| vec![ns.to_string()]);
                    let stats = crate::graphrag::hippo::get_plasticity_stats_scoped(
                        paths,
                        scope_vec.as_deref(),
                    )?;
                    if json {
                        return print_json(&stats);
                    }
                    let ns_label = namespace.as_deref().unwrap_or("all");
                    println!(
                        "Hebbian Synaptic Plasticity [namespace={ns_label}]: tracked={}, potentiated={}, depressed={}, mean_multiplier={:.4}",
                        stats.total_tracked_edges,
                        stats.potentiated_edges,
                        stats.depressed_edges,
                        stats.mean_multiplier
                    );
                    if !stats.trace_en.trim().is_empty() {
                        println!("Trace: {}", stats.trace_en);
                    }
                    Ok(())
                }
                "train" | "consolidate" => {
                    let req = crate::graphrag::hippo::PlasticityTrainRequest {
                        namespace,
                        decay_only,
                        signals: Vec::new(),
                        config: None,
                    };
                    let summary = crate::graphrag::hippo::train_plasticity_from_store(paths, &req)?;
                    if json {
                        return print_json(&summary);
                    }
                    println!(
                        "Hebbian Synaptic Plasticity Train: signals_applied={}, ltp_updates={}, ltd_updates={}, edges_decayed={}, total_tracked_edges={}",
                        summary.signals_applied,
                        summary.ltp_updates,
                        summary.ltd_updates,
                        summary.edges_decayed,
                        summary.total_tracked_edges
                    );
                    if !summary.trace_en.trim().is_empty() {
                        println!("Trace: {}", summary.trace_en);
                    }
                    Ok(())
                }
                "reset" | "clear" => {
                    let res =
                        crate::graphrag::hippo::reset_synaptic_store(paths, namespace.as_deref())?;
                    let res_json = serde_json::to_value(res)?;
                    if json {
                        if res_json.is_object() {
                            return print_json(&res_json);
                        }
                        return print_json(&json!({
                            "action": "reset",
                            "namespace": namespace,
                            "removed": res_json,
                        }));
                    }
                    let ns_label = namespace.as_deref().unwrap_or("all");
                    if let Some(removed) = res_json.as_u64() {
                        println!(
                            "Hebbian Synaptic Plasticity Reset [namespace={ns_label}]: removed={removed} edge(s)"
                        );
                    } else if let Some(obj) = res_json.as_object() {
                        let removed = obj
                            .get("edges_pruned")
                            .or_else(|| obj.get("removed"))
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0);
                        let remaining = obj
                            .get("total_tracked_edges")
                            .and_then(serde_json::Value::as_u64)
                            .unwrap_or(0);
                        println!(
                            "Hebbian Synaptic Plasticity Reset [namespace={ns_label}]: removed={removed}, remaining={remaining}"
                        );
                        if let Some(trace) = obj
                            .get("trace_en")
                            .and_then(serde_json::Value::as_str)
                            .filter(|s| !s.trim().is_empty())
                        {
                            println!("Trace: {trace}");
                        }
                    } else {
                        println!(
                            "Hebbian Synaptic Plasticity Reset [namespace={ns_label}]: {res_json}"
                        );
                    }
                    Ok(())
                }
                _ => bail!(
                    "unsupported plasticity action: {action:?} (expected stats, train, or reset)"
                ),
            }
        }
    }
}

fn print_hippo_hit_list(hits: &[crate::graphrag::hippo::HippoRetrievalHit]) {
    for hit in hits {
        let superseded_tag = if hit.is_superseded {
            " [superseded]"
        } else {
            ""
        };
        println!(
            "  #{}. {} [{}] score={:.4} (ppr={:.4}, direct={:.4}, bridge={:.4}){superseded_tag}",
            hit.rank,
            hit.doc_title,
            hit.namespace,
            hit.score,
            hit.ppr_score,
            hit.direct_passage_score,
            hit.phrase_bridge_score,
        );
        if !hit.preview.trim().is_empty() {
            println!("      {}", one_line_snippet(&hit.preview, SNIPPET_MAX_CHARS));
        }
    }
}

fn print_wave2_hippo_response(resp: &crate::rag::Wave2PprResponse) {
    println!(
        "HippoRAG Wave-2 Query [intent={}, wave2_triggered={}] in {} ms (wave1_hits={}, supernodes={}, latent_bridges={})",
        resp.detected_intent.as_str(),
        resp.wave2_triggered,
        resp.elapsed_ms,
        resp.wave1_hits_count,
        resp.supernodes_used,
        resp.latent_bridges_used,
    );
    println!(
        "Sufficiency: coverage {:.0}% ({}/{}) -> {:.0}% ({}/{}) | entropy {:.3} -> {:.3} | temporal_conflict={} -> {}",
        resp.sufficiency_before.facet_coverage_ratio * 100.0,
        resp.sufficiency_before.covered_facets.len(),
        resp.sufficiency_before.total_facets,
        resp.sufficiency_after.facet_coverage_ratio * 100.0,
        resp.sufficiency_after.covered_facets.len(),
        resp.sufficiency_after.total_facets,
        resp.sufficiency_before.ppr_entropy,
        resp.sufficiency_after.ppr_entropy,
        resp.sufficiency_before.temporal_conflict_detected,
        resp.sufficiency_after.temporal_conflict_detected,
    );
    if !resp.sufficiency_before.trigger_reasons.is_empty() {
        println!(
            "Trigger reasons: {}",
            resp.sufficiency_before.trigger_reasons.join(", ")
        );
    }
    if !resp.newly_discovered_passages.is_empty() {
        println!(
            "Newly discovered passages ({}): {}",
            resp.newly_discovered_passages.len(),
            resp.newly_discovered_passages.join(", ")
        );
    }
    if resp.hits.is_empty() {
        println!("No matching passages found.");
    } else {
        println!("Top {} passage(s):", resp.hits.len());
        print_hippo_hit_list(&resp.hits);
    }
    if !resp.trace_en.trim().is_empty() {
        println!("Trace: {}", resp.trace_en);
    }
}

fn print_hippo_query_body(resp: &crate::graphrag::hippo::HippoQueryResponse) {
    println!(
        "Recognition Memory: kept={} / candidates={} (pruned={}, hub_pruned={})",
        resp.recognition.kept_triples.len(),
        resp.recognition.candidate_count,
        resp.recognition.pruned_count,
        resp.recognition.hub_pruned_count,
    );
    if !resp.recognition.synonym_bridges_used.is_empty() {
        let bridges: Vec<String> = resp
            .recognition
            .synonym_bridges_used
            .iter()
            .map(|b| format!("{} <-> {} ({:.2})", b.from_phrase, b.to_phrase, b.similarity))
            .collect();
        println!("Synonym bridges ({}): {}", bridges.len(), bridges.join(", "));
    }
    if resp.hits.is_empty() {
        println!("No matching passages found.");
    } else {
        println!("Top {} passage(s):", resp.hits.len());
        print_hippo_hit_list(&resp.hits);
    }
    if !resp.trace_en.trim().is_empty() {
        println!("Trace: {}", resp.trace_en);
    }
}

/// Dispatch PanyaForge Brain-to-Foundry Bridge CLI subcommands.
pub fn run_bridge_command(paths: &StorePaths, cmd: BridgeCommand) -> Result<()> {
    paths.ensure_dirs()?;

    match cmd {
        BridgeCommand::ExportDataset {
            format,
            namespace,
            max_examples,
            val_ratio,
            no_abstention,
            out,
            json,
        } => {
            let cfg = BrainDatasetExportConfig {
                format: BrainDatasetFormat::parse_loose(&format),
                namespace,
                max_examples,
                val_ratio,
                include_abstention_negatives: !no_abstention,
                output_dir: out,
            };
            let result = bridge::export_brain_dataset(paths, &cfg)?;
            if json {
                return print_json(&result);
            }
            println!(
                "Exported {} dataset (recommended paradigm: {})",
                result.format.as_str(),
                result.recommended_paradigm
            );
            println!(
                "Train: {} examples -> {}",
                result.train_examples, result.train_path
            );
            println!(
                "Val:   {} examples -> {}",
                result.val_examples, result.val_path
            );
            for note in &result.notes_en {
                println!("Note:  {note}");
            }
            Ok(())
        }
        BridgeCommand::ExportAll {
            namespace,
            max_per_format,
            json,
        } => {
            let results =
                bridge::datasets::export_all_brain_datasets(paths, namespace, max_per_format)?;
            if json {
                return print_json(&results);
            }
            if results.is_empty() {
                println!("No datasets exported (no eligible Second Brain content found).");
                return Ok(());
            }
            println!("Exported {} Second Brain dataset(s):", results.len());
            for result in &results {
                println!(
                    "- {} (paradigm: {}): train={} ({}), val={} ({})",
                    result.format.as_str(),
                    result.recommended_paradigm,
                    result.train_examples,
                    result.train_path,
                    result.val_examples,
                    result.val_path
                );
            }
            Ok(())
        }
        BridgeCommand::Eval {
            mode,
            top_k,
            max_cases,
            cases_file,
            json,
        } => {
            let retrieval_mode = RetrievalMode::parse_loose(&mode);
            let cases: Vec<RagEvalCase> = match cases_file {
                Some(file_path) => {
                    let raw = fs::read_to_string(&file_path)
                        .with_context(|| format!("failed to read eval cases file {file_path}"))?;
                    serde_json::from_str(&raw).with_context(|| {
                        format!("failed to parse RagEvalCase JSON list in {file_path}")
                    })?
                }
                None => bridge::generate_self_eval_cases(paths, max_cases)?,
            };
            let report = bridge::evaluate_rag_cases(paths, &cases, retrieval_mode, top_k)?;
            if json {
                return print_json(&report);
            }
            println!(
                "RAG Evaluation [{}] (top_k={}, cases={})",
                report.mode.as_str(),
                report.top_k,
                report.total_cases
            );
            println!(
                "Retrieval: Recall@k={:.3}, Precision@k={:.3}, MRR={:.3}, NDCG@k={:.3}",
                report.mean_recall_at_k,
                report.mean_precision_at_k,
                report.mean_mrr,
                report.mean_ndcg_at_k
            );
            println!(
                "Grounding: Faithfulness={:.3}, Relevance={:.3}, Citation={:.3}, GraphCoverage={:.3}",
                report.mean_faithfulness,
                report.mean_answer_relevance,
                report.mean_citation_accuracy,
                report.mean_graph_entity_coverage
            );
            println!("Evaluated: {}", report.evaluated_at);
            Ok(())
        }
        BridgeCommand::CompareModes {
            top_k,
            max_cases,
            json,
        } => {
            let cases = bridge::generate_self_eval_cases(paths, max_cases)?;
            let report = bridge::eval::compare_retrieval_modes(paths, &cases, top_k)?;
            if json {
                return print_json(&report);
            }
            let best = report
                .get("best_mode")
                .and_then(serde_json::Value::as_str)
                .unwrap_or("unknown");
            let total_cases = report
                .get("total_cases")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            let effective_k = report
                .get("top_k")
                .and_then(serde_json::Value::as_u64)
                .unwrap_or(0);
            println!(
                "Retrieval Mode Comparison (top_k={effective_k}, cases={total_cases}, best={best}):"
            );
            if let Some(modes) = report.get("modes").and_then(serde_json::Value::as_array) {
                for (idx, row) in modes.iter().enumerate() {
                    let mode_name = row
                        .get("mode")
                        .and_then(serde_json::Value::as_str)
                        .unwrap_or("unknown");
                    let composite = row
                        .get("composite_score")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    let ndcg = row
                        .get("mean_ndcg_at_k")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    let mrr = row
                        .get("mean_mrr")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    let recall = row
                        .get("mean_recall_at_k")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    let faith = row
                        .get("mean_faithfulness")
                        .and_then(serde_json::Value::as_f64)
                        .unwrap_or(0.0);
                    println!(
                        "{}. {mode_name:<12} composite={composite:.3} (NDCG@k={ndcg:.3}, MRR={mrr:.3}, Recall@k={recall:.3}, Faith={faith:.3})",
                        idx + 1
                    );
                }
            }
            Ok(())
        }
        BridgeCommand::ExportMcpSft {
            namespace,
            max_examples,
            out,
            json,
        } => {
            let out_dir = out.as_deref().map(Path::new);
            let result = bridge::datasets::export_mcp_tool_calling_dataset(
                paths,
                namespace.as_deref(),
                max_examples,
                out_dir,
            )?;
            if json {
                return print_json(&result);
            }
            println!(
                "Exported {} dataset (recommended paradigm: {})",
                result.format.as_str(),
                result.recommended_paradigm
            );
            println!(
                "Train: {} examples -> {}",
                result.train_examples, result.train_path
            );
            println!(
                "Val:   {} examples -> {}",
                result.val_examples, result.val_path
            );
            for note in &result.notes_en {
                println!("Note:  {note}");
            }
            Ok(())
        }
        BridgeCommand::Suite {
            namespace,
            max_per_format,
            json,
        } => {
            let report = bridge::datasets::export_full_second_brain_suite(
                paths,
                namespace,
                max_per_format,
            )?;
            if json {
                return print_json(&report);
            }
            if report.results.is_empty() {
                println!(
                    "No suite datasets exported (no eligible Second Brain content found). Manifest: {}",
                    report.manifest_path
                );
                return Ok(());
            }
            println!(
                "Exported full Second Brain suite: {} track(s), {} train / {} val examples",
                report.formats_exported, report.total_train_examples, report.total_val_examples
            );
            for result in &report.results {
                println!(
                    "- {} (paradigm: {}): train={} ({}), val={} ({})",
                    result.format.as_str(),
                    result.recommended_paradigm,
                    result.train_examples,
                    result.train_path,
                    result.val_examples,
                    result.val_path
                );
            }
            println!("Manifest: {}", report.manifest_path);
            Ok(())
        }
        BridgeCommand::Feedback {
            action,
            query,
            kind,
            expected_answer,
            bad_answer,
            namespace,
            correct_chunks,
            wrong_chunks,
            note,
            limit,
            json,
        } => {
            let normalized_action = action.trim().to_ascii_lowercase();
            match normalized_action.as_str() {
                "log" => {
                    let Some(query) = query
                        .map(|q| q.trim().to_string())
                        .filter(|q| !q.is_empty())
                    else {
                        bail!("--query is required for `bridge feedback --action log`");
                    };
                    let parsed_kind = match kind.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    {
                        Some(raw_kind) => bridge::FeedbackKind::parse_kind(raw_kind)?,
                        None => bridge::FeedbackKind::UserCorrection,
                    };
                    let req = bridge::LogFeedbackRequest {
                        kind: parsed_kind,
                        query,
                        namespace: namespace
                            .map(|ns| ns.trim().to_string())
                            .filter(|ns| !ns.is_empty()),
                        expected_answer: expected_answer
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty()),
                        correct_chunk_ids: parse_csv_items(correct_chunks.as_deref()),
                        wrong_chunk_ids: parse_csv_items(wrong_chunks.as_deref()),
                        bad_answer: bad_answer
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty()),
                        top_score: None,
                        agent_id: None,
                        note: note
                            .map(|s| s.trim().to_string())
                            .filter(|s| !s.is_empty()),
                    };
                    let event = bridge::log_retrieval_feedback(paths, req)?;
                    if json {
                        return print_json(&event);
                    }
                    println!(
                        "Logged retrieval feedback {} ({}, ns={}) — บันทึกฟีดแบ็กเรียบร้อย",
                        event.id,
                        event.kind.as_str(),
                        event.namespace
                    );
                    println!(
                        "Query:    {}",
                        one_line_snippet(&event.query, SNIPPET_MAX_CHARS)
                    );
                    if !event.correct_chunk_ids.is_empty() || !event.wrong_chunk_ids.is_empty() {
                        println!(
                            "Chunks:   correct=[{}] wrong=[{}]",
                            format_list_or_none(&event.correct_chunk_ids),
                            format_list_or_none(&event.wrong_chunk_ids)
                        );
                    }
                    if let Some(expected) = &event.expected_answer {
                        println!(
                            "Expected: {}",
                            one_line_snippet(expected, SNIPPET_MAX_CHARS)
                        );
                    }
                    if let Some(bad) = &event.bad_answer {
                        println!("Bad:      {}", one_line_snippet(bad, SNIPPET_MAX_CHARS));
                    }
                    if let Some(note_text) = &event.note {
                        println!(
                            "Note:     {}",
                            one_line_snippet(note_text, SNIPPET_MAX_CHARS)
                        );
                    }
                    Ok(())
                }
                "list" => {
                    let parsed_kind = match kind.as_deref().map(str::trim).filter(|s| !s.is_empty())
                    {
                        Some(raw_kind) => Some(bridge::FeedbackKind::parse_kind(raw_kind)?),
                        None => None,
                    };
                    let ns_filter = namespace
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty());
                    let events =
                        bridge::list_retrieval_feedback(paths, ns_filter, parsed_kind, limit)?;
                    if json {
                        return print_json(&events);
                    }
                    if events.is_empty() {
                        println!(
                            "No retrieval feedback events logged (ยังไม่มีรายการฟีดแบ็ก)."
                        );
                        return Ok(());
                    }
                    println!("Retrieval feedback events ({}):", events.len());
                    for (idx, event) in events.iter().enumerate() {
                        println!(
                            "{}. [{}] ({}, ns={}, ts={}) {}",
                            idx + 1,
                            event.id,
                            event.kind.as_str(),
                            event.namespace,
                            event.timestamp,
                            one_line_snippet(&event.query, SNIPPET_MAX_CHARS)
                        );
                    }
                    Ok(())
                }
                other => bail!("unknown feedback action '{other}'; expected one of: log, list"),
            }
        }
        BridgeCommand::Flywheel {
            action,
            namespace,
            max_eval_cases,
            dry_run,
            limit,
            json,
        } => {
            let normalized_action = action.trim().to_ascii_lowercase();
            let ns = namespace
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty());
            match normalized_action.as_str() {
                "run" => {
                    let cfg = bridge::FlywheelRunConfig {
                        namespace: ns,
                        max_eval_cases,
                        write_datasets: !dry_run,
                        dry_run,
                        ..bridge::FlywheelRunConfig::default()
                    };
                    let report = bridge::run_flywheel_cycle(paths, cfg)?;
                    if json {
                        return print_json(&report);
                    }
                    let gate_label = if report.entry.regression_gate_passed {
                        "PASS"
                    } else {
                        "HOLD"
                    };
                    let dry_tag = if report.entry.dry_run {
                        " [dry-run]"
                    } else {
                        ""
                    };
                    println!(
                        "Flywheel cycle {} [gate={gate_label}]{dry_tag}: action={}",
                        report.entry.cycle_id, report.entry.recommended_action
                    );
                    println!(
                        "Mined:    feedback={}, triplets={}, dpo_pairs={}, sft_samples={}",
                        report.entry.feedback_count,
                        report.entry.triplets_mined,
                        report.entry.dpo_pairs_mined,
                        report.entry.sft_samples_mined
                    );
                    println!(
                        "A/B Eval: {}={:.3} -> {}={:.3} (delta={:+.3})",
                        report.entry.baseline_mode,
                        report.entry.baseline_overall_score,
                        report.entry.candidate_mode,
                        report.entry.candidate_overall_score,
                        report.entry.score_delta
                    );
                    if !report.entry.dataset_files.is_empty() {
                        println!("Files:    {}", report.entry.dataset_files.join(", "));
                    }
                    Ok(())
                }
                "mine" => {
                    let mined =
                        bridge::mine_hard_negatives_from_feedback(paths, ns.as_deref(), !dry_run)?;
                    if json {
                        return print_json(&mined);
                    }
                    let dry_tag = if dry_run { " [dry-run]" } else { "" };
                    println!(
                        "Flywheel hard-negative mining{dry_tag}: scanned={} feedback -> triplets={}, dpo_pairs={}, sft_samples={}",
                        mined.feedback_scanned,
                        mined.triplets.len(),
                        mined.dpo_pairs.len(),
                        mined.sft_samples.len()
                    );
                    if !mined.written_files.is_empty() {
                        println!("Files: {}", mined.written_files.join(", "));
                    }
                    Ok(())
                }
                "ledger" => {
                    let entries = bridge::list_flywheel_ledger(paths, limit)?;
                    if json {
                        return print_json(&entries);
                    }
                    if entries.is_empty() {
                        println!(
                            "No flywheel ledger entries recorded yet (ยังไม่มีประวัติรอบ flywheel)."
                        );
                        return Ok(());
                    }
                    println!("Flywheel ledger ({} entries):", entries.len());
                    for (idx, entry) in entries.iter().enumerate() {
                        let gate = if entry.regression_gate_passed {
                            "PASS"
                        } else {
                            "HOLD"
                        };
                        let ns_label = entry.namespace.as_deref().unwrap_or("all");
                        println!(
                            "{}. [{}] ({}, ns={}, gate={gate}, delta={:+.3}) action={} triplets={} dpo={} sft={}",
                            idx + 1,
                            entry.cycle_id,
                            entry.timestamp,
                            ns_label,
                            entry.score_delta,
                            entry.recommended_action,
                            entry.triplets_mined,
                            entry.dpo_pairs_mined,
                            entry.sft_samples_mined
                        );
                    }
                    Ok(())
                }
                other => {
                    bail!("unknown flywheel action '{other}'; expected one of: run, mine, ledger")
                }
            }
        }
        BridgeCommand::Benchmark {
            action,
            top_k,
            no_save,
            details,
            markdown,
            json,
        } => {
            let normalized_action = action.trim().to_ascii_lowercase();
            match normalized_action.as_str() {
                "run" => {
                    let cfg = crate::bridge::benchmark::BenchmarkConfig {
                        top_k: top_k.clamp(1, 20),
                        save_report: !no_save,
                        include_case_details: details,
                    };
                    let report = crate::bridge::benchmark::run_beyond_paper_benchmark(paths, cfg)?;
                    if json {
                        print_json(&report)
                    } else if markdown {
                        println!("{}", report.markdown_leaderboard);
                        Ok(())
                    } else {
                        println!(
                            "Beyond-Paper RAG Benchmark [{}] (ผลการทดสอบ {} สถาปัตยกรรม): winner={} | cases={} | architectures={}",
                            report.benchmark_id,
                            report.architectures.len(),
                            report.winner,
                            report.total_cases,
                            report.architectures.len()
                        );
                        println!(
                            "PanyaForge Gains (ส่วนต่างคะแนน): vs BM25={:+.3}, vs Hybrid RRF={:+.3}, vs GraphRAG={:+.3}, vs HippoRAG v2={:+.3}, vs HippoRAG v3*={:+.3}",
                            report.panyaforge_vs_bm25_gain,
                            report.panyaforge_vs_hybrid_gain,
                            report.panyaforge_vs_graphrag_gain,
                            report.panyaforge_vs_hipporag_v2_gain,
                            report.panyaforge_vs_hipporag_v3_gain
                        );
                        println!("{}", report.markdown_leaderboard);
                        Ok(())
                    }
                }
                "latest" => {
                    let report = crate::bridge::benchmark::load_latest_benchmark(paths)?;
                    if json {
                        print_json(&json!({
                            "has_report": report.is_some(),
                            "report": report,
                        }))
                    } else if markdown {
                        match report {
                            Some(report) => println!("{}", report.markdown_leaderboard),
                            None => println!(
                                "No saved benchmark report found (ยังไม่มีรายงาน benchmark ที่บันทึกไว้). Run `panyaforge bridge benchmark --action run` first."
                            ),
                        }
                        Ok(())
                    } else {
                        match report {
                            Some(report) => {
                                println!(
                                    "Latest Beyond-Paper RAG Benchmark [{}] (ผลการทดสอบล่าสุด): winner={} | cases={} | architectures={}",
                                    report.benchmark_id,
                                    report.winner,
                                    report.total_cases,
                                    report.architectures.len()
                                );
                                println!(
                                    "PanyaForge Gains (ส่วนต่างคะแนน): vs BM25={:+.3}, vs Hybrid RRF={:+.3}, vs GraphRAG={:+.3}, vs HippoRAG v2={:+.3}, vs HippoRAG v3*={:+.3}",
                                    report.panyaforge_vs_bm25_gain,
                                    report.panyaforge_vs_hybrid_gain,
                                    report.panyaforge_vs_graphrag_gain,
                                    report.panyaforge_vs_hipporag_v2_gain,
                                    report.panyaforge_vs_hipporag_v3_gain
                                );
                                println!("{}", report.markdown_leaderboard);
                            }
                            None => println!(
                                "No saved benchmark report found (ยังไม่มีรายงาน benchmark ที่บันทึกไว้). Run `panyaforge bridge benchmark --action run` first."
                            ),
                        }
                        Ok(())
                    }
                }
                other => {
                    bail!("unknown benchmark action '{other}'; expected one of: run, latest")
                }
            }
        }
    }
}

/// Dispatch Corpus Factory, License Gate, and Thai OCR Forge CLI subcommands.
pub fn handle_corpus_command(paths: &StorePaths, cmd: CorpusCommand) -> Result<()> {
    paths.ensure_dirs()?;

    match cmd {
        CorpusCommand::Overview { dir, json } => {
            let target = dir
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(Path::new);
            let overview = corpus::corpus_overview(target);
            if json {
                return print_json(&overview);
            }
            let available = overview["available"].as_bool().unwrap_or(false);
            let repo_dir = overview["repo_dir"].as_str().unwrap_or("");
            let catalog_dir = overview["catalog_dir"].as_str().unwrap_or("");
            let all_tools = overview["tools"]["all_present"].as_bool().unwrap_or(false);
            let approved = overview["catalog"]["approved_sample_count"]
                .as_u64()
                .unwrap_or(0);
            println!("Corpus Factory Overview");
            println!("Available:        {available}");
            println!("Repo Dir:         {repo_dir}");
            println!("Catalog Dir:      {catalog_dir}");
            println!("All Tools Ready:  {all_tools}");
            println!("Approved Samples: {approved}");
            Ok(())
        }
        CorpusCommand::Catalog {
            query,
            category,
            license_tier,
            min_quality,
            limit,
            dir,
            json,
        } => {
            let filter = corpus::CatalogSearchFilter {
                query,
                category,
                license_tier,
                min_quality,
                limit,
            };
            let (catalog_dir_str, available, entries) = match resolve_cli_catalog_dir(dir.as_deref())
            {
                Some(cat_dir) => {
                    let found = corpus::search_approved_datasets(&cat_dir, &filter)?;
                    (cat_dir.display().to_string(), true, found)
                }
                None => (
                    dir.unwrap_or_else(|| "catalog".to_string()),
                    false,
                    Vec::new(),
                ),
            };
            if json {
                return print_json(&json!({
                    "catalog_dir": catalog_dir_str,
                    "available": available,
                    "count": entries.len(),
                    "datasets": entries,
                }));
            }
            if !available {
                println!("Corpus catalog directory not found: {catalog_dir_str}.");
                return Ok(());
            }
            if entries.is_empty() {
                println!("No approved datasets matched.");
                return Ok(());
            }
            println!("Approved catalog datasets ({}):", entries.len());
            for (idx, entry) in entries.iter().enumerate() {
                let name = entry.display_name();
                let cat = entry.category.as_deref().unwrap_or("uncategorized");
                let tier = entry.effective_license_tier().unwrap_or("unknown");
                let quality = entry
                    .quality_score
                    .map_or_else(|| "n/a".to_string(), |q| format!("{q:.2}"));
                println!("{}. {name} (cat={cat}, tier={tier}, quality={quality})", idx + 1);
                if let Some(url) = entry.url.as_deref().filter(|s| !s.trim().is_empty()) {
                    println!("   URL: {url}");
                }
            }
            Ok(())
        }
        CorpusCommand::LicenseCheck {
            dataset,
            license,
            notes,
            allow_share_alike,
            allow_non_commercial,
            rag_only,
            json,
        } => {
            let req = corpus::LicenseCheckRequest {
                dataset_name: dataset,
                license,
                notes,
                allow_share_alike,
                allow_non_commercial,
                target_use: if rag_only {
                    "rag_only".to_string()
                } else {
                    "finetune_weights".to_string()
                },
            };
            let decision = corpus::evaluate_license_gate(&req);
            if json {
                return print_json(&decision);
            }
            println!(
                "License Check: {} ({}) -> tier={}",
                decision.dataset_name,
                decision.normalized_license,
                license_tier_str(decision.tier)
            );
            println!(
                "Allowed: training={}, rag={}, distillation_taint_risk={}",
                decision.allowed_for_training,
                decision.allowed_for_rag,
                decision.distillation_taint_risk
            );
            println!("EN: {}", decision.reason_en);
            println!("TH: {}", decision.reason_th);
            Ok(())
        }
        CorpusCommand::Plan {
            action,
            staging_dir,
            synth_count,
            rows_per_dataset,
            yes,
            json,
        } => {
            let parsed_action = parse_corpus_tool_action(&action)?;
            let repo_dir = corpus::resolve_catalog_dir(None)
                .and_then(|cat| cat.parent().map(Path::to_path_buf))
                .filter(|p| !p.as_os_str().is_empty())
                .or_else(|| std::env::current_dir().ok())
                .unwrap_or_else(|| PathBuf::from("."));
            let plan = corpus::build_corpus_run_plan(
                &repo_dir,
                parsed_action,
                staging_dir.as_deref().map(Path::new),
                synth_count,
                rows_per_dataset,
                yes,
            )?;
            if json {
                return print_json(&plan);
            }
            println!(
                "Corpus Plan: {} (working_dir={}, script_available={}, network={}, requires_yes={})",
                plan.action.subcommand(),
                plan.working_dir,
                plan.script_available,
                plan.requires_network,
                plan.requires_explicit_yes
            );
            if plan.command.is_empty() {
                println!("Command: (dry-run preview only; pass --yes to arm execution)");
            } else {
                println!("Command: {}", plan.command.join(" "));
            }
            println!("EN: {}", plan.notes_en);
            println!("TH: {}", plan.notes_th);
            Ok(())
        }
        CorpusCommand::ImportOcr {
            staging_dir,
            max_rows,
            json,
        } => {
            let report = corpus::ocr_forge::import_staged_thai_ocr_into_store(
                Path::new(&staging_dir),
                paths,
                max_rows,
            )?;
            if json {
                return print_json(&report);
            }
            println!(
                "Imported {} Thai OCR row(s) (skipped={}, train={}, val={}, test={})",
                report.imported_rows,
                report.skipped_rows,
                report.train_rows,
                report.val_rows,
                report.test_rows
            );
            println!("Output: {}", report.output_file);
            Ok(())
        }
    }
}

fn print_quote_verification(result: &brain::memory::QuoteVerificationResult) {
    let status = if result.verified {
        "VERIFIED"
    } else {
        "UNVERIFIED"
    };
    println!("Quote Verification [{status}] ({})", result.match_kind);
    if !result.quote.is_empty() {
        println!("Quote:  \"{}\"", one_line_snippet(&result.quote, SNIPPET_MAX_CHARS));
    }
    if let Some(source) = &result.matched_source {
        println!("Source: {source}");
    }
    if let Some(doc_id) = &result.matched_doc_id {
        println!("Doc ID: {doc_id}");
    }
    if let Some(snippet) = &result.snippet {
        println!("Match:  {}", one_line_snippet(snippet, SNIPPET_MAX_CHARS));
    }
    if let Some(warning) = &result.warning {
        println!("Note:   {warning}");
    }
}

fn token_permission_str(permission: brain::tokens::TokenPermission) -> &'static str {
    match permission {
        brain::tokens::TokenPermission::ReadOnly => "read_only",
        brain::tokens::TokenPermission::ReadWrite => "read_write",
    }
}

fn license_tier_str(tier: corpus::LicenseTier) -> &'static str {
    match tier {
        corpus::LicenseTier::FreeCommercial => "free_commercial",
        corpus::LicenseTier::ShareAlike => "share_alike",
        corpus::LicenseTier::NonCommercial => "non_commercial",
        corpus::LicenseTier::RagOnly => "rag_only",
        corpus::LicenseTier::Quarantined => "quarantined",
        corpus::LicenseTier::Unknown => "unknown",
    }
}

fn parse_corpus_tool_action(raw: &str) -> Result<corpus::CorpusToolAction> {
    let normalized = raw.trim().to_ascii_lowercase().replace('-', "_");
    match normalized.as_str() {
        "scrape" => Ok(corpus::CorpusToolAction::Scrape),
        "harvest" => Ok(corpus::CorpusToolAction::Harvest),
        "thai_ocr" | "thaiocr" => Ok(corpus::CorpusToolAction::ThaiOcr),
        "distillation" | "distillation_audit" => Ok(corpus::CorpusToolAction::DistillationAudit),
        "catalog_sync" | "catalogsync" => Ok(corpus::CorpusToolAction::CatalogSync),
        "evolve" => Ok(corpus::CorpusToolAction::Evolve),
        other => bail!(
            "unsupported corpus plan action '{other}'; expected one of: scrape, harvest, thai-ocr, distillation, catalog-sync, evolve"
        ),
    }
}

fn resolve_cli_catalog_dir(dir: Option<&str>) -> Option<PathBuf> {
    if let Some(raw) = dir.map(str::trim).filter(|s| !s.is_empty()) {
        let p = Path::new(raw);
        let nested = p.join("catalog");
        if nested.is_dir() {
            return Some(nested);
        }
        if p.is_dir() {
            return Some(p.to_path_buf());
        }
        return None;
    }
    corpus::resolve_catalog_dir(None)
}

fn parse_entity_type(raw: &str) -> Result<Option<EntityType>> {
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
        other => bail!(
            "unsupported entity_type '{other}'; expected one of: concept, project, file, symbol, tool, model, person, decision, bug, tag, organization, url"
        ),
    };
    Ok(Some(parsed))
}

fn print_json<T: Serialize>(value: &T) -> Result<()> {
    println!("{}", serde_json::to_string_pretty(value)?);
    Ok(())
}

fn print_value_summary(value: &serde_json::Value) {
    if let Some(map) = value.as_object() {
        if map.is_empty() {
            println!("  (empty)");
            return;
        }
        for (key, val) in map {
            match val {
                serde_json::Value::String(s) => println!("  {key}: {s}"),
                serde_json::Value::Number(n) => println!("  {key}: {n}"),
                serde_json::Value::Bool(b) => println!("  {key}: {b}"),
                serde_json::Value::Null => println!("  {key}: null"),
                serde_json::Value::Array(_) | serde_json::Value::Object(_) => {
                    if let Ok(compact) = serde_json::to_string(val) {
                        println!("  {key}: {compact}");
                    }
                }
            }
        }
    } else if let Ok(pretty) = serde_json::to_string_pretty(value) {
        println!("{pretty}");
    }
}

fn format_list_or_none(items: &[String]) -> String {
    if items.is_empty() {
        "none".to_string()
    } else {
        items.join(", ")
    }
}

fn parse_csv_items(raw: Option<&str>) -> Vec<String> {
    raw.map(|s| {
        s.split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
            .map(str::to_string)
            .collect()
    })
    .unwrap_or_default()
}

fn print_watch_sync_report(
    tick: Option<usize>,
    cfg: &brain::WatchConfig,
    report: &brain::WatchSyncReport,
) {
    let prefix = match tick {
        Some(n) => format!("Watch tick #{n} complete"),
        None => "Watch sync complete".to_string(),
    };
    println!(
        "{prefix} in {} ms (ns={}, paths={}): added={}, modified={}, removed={}, unchanged={}, excluded={}, docs_updated={}, docs_removed={}, rag_chunks_synced={}, graph={} entities / {} edges",
        report.elapsed_ms,
        cfg.namespace,
        cfg.paths.len(),
        report.delta.added.len(),
        report.delta.modified.len(),
        report.delta.removed.len(),
        report.delta.unchanged,
        report.delta.excluded_skipped,
        report.docs_updated,
        report.docs_removed,
        report.rag_chunks_synced,
        report.graph_entities_total,
        report.graph_edges_total,
    );
}

fn one_line_snippet(text: &str, max_chars: usize) -> String {
    let collapsed = text.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() <= max_chars {
        return collapsed;
    }
    let prefix = truncate_chars(&collapsed, max_chars);
    format!("{}…", prefix.trim_end())
}

#[cfg(test)]
mod tests {
    use super::*;
    use clap::{CommandFactory, Parser};
    use tempfile::tempdir;

    #[derive(Parser, Debug)]
    struct TestCli {
        #[command(subcommand)]
        cmd: TestRoot,
    }

    #[derive(Subcommand, Debug)]
    enum TestRoot {
        Brain {
            #[command(subcommand)]
            cmd: BrainCommand,
        },
        Rag {
            #[command(subcommand)]
            cmd: RagCommand,
        },
        Graph {
            #[command(subcommand)]
            cmd: GraphCommand,
        },
        Bridge {
            #[command(subcommand)]
            cmd: BridgeCommand,
        },
        Corpus {
            #[command(subcommand)]
            cmd: CorpusCommand,
        },
    }

    fn seed_note(dir: &Path, filename: &str, body: &str) -> String {
        let note_path = dir.join(filename);
        fs::write(&note_path, body).unwrap();
        note_path.to_string_lossy().into_owned()
    }

    #[test]
    fn test_clap_subcommand_definitions_and_defaults() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "remember",
            "Use hybrid BM25 + vector retrieval",
            "--tags",
            "rag",
            "--tags",
            "rust",
            "--pin",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Remember {
                        content,
                        kind,
                        namespace,
                        tags,
                        pin,
                        json,
                        ..
                    },
            } => {
                assert_eq!(content, "Use hybrid BM25 + vector retrieval");
                assert_eq!(kind, "semantic");
                assert_eq!(namespace, "default");
                assert_eq!(tags, vec!["rag", "rust"]);
                assert!(pin);
                assert!(!json);
            }
            other => panic!("unexpected parsed command: {other:?}"),
        }

        let parsed_rag =
            TestCli::try_parse_from(["panyaforge", "rag", "query", "GraphRAG"]).unwrap();
        match parsed_rag.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Query {
                        query,
                        mode,
                        top_k,
                        budget,
                        pack_only,
                        ..
                    },
            } => {
                assert_eq!(query, "GraphRAG");
                assert_eq!(mode, "hybrid");
                assert_eq!(top_k, 8);
                assert_eq!(budget, 2048);
                assert!(!pack_only);
            }
            other => panic!("unexpected parsed rag command: {other:?}"),
        }
    }

    #[test]
    fn test_run_brain_command_end_to_end() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "PanyaForge uses Rust for Hybrid RAG and GraphRAG.".to_string(),
                title: Some("PanyaForge Stack".to_string()),
                kind: "decision".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["rust".to_string(), "rag".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.9),
                pin: false,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let memories = brain::load_all_memories(&paths).unwrap();
        assert_eq!(memories.len(), 1);
        let mem_id = memories[0].id.clone();
        assert!(!memories[0].pinned);

        run_brain_command(
            &paths,
            BrainCommand::Pin {
                id: mem_id.clone(),
                unpin: false,
                json: true,
            },
        )
        .unwrap();
        assert!(brain::load_all_memories(&paths).unwrap()[0].pinned);

        run_brain_command(
            &paths,
            BrainCommand::Pin {
                id: mem_id.clone(),
                unpin: true,
                json: false,
            },
        )
        .unwrap();
        assert!(!brain::load_all_memories(&paths).unwrap()[0].pinned);

        run_brain_command(
            &paths,
            BrainCommand::Recall {
                query: "Hybrid RAG".to_string(),
                namespace: Some("engineering".to_string()),
                kind: Some("decision".to_string()),
                top_k: 5,
                pinned_only: false,
                json: false,
            },
        )
        .unwrap();

        let note = seed_note(
            &notes_dir,
            "architecture.md",
            "# Architecture\n\nPanyaForge connects Second Brain memories with GraphRAG and vLLM.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "engineering".to_string(),
                no_sessions: true,
                no_memories: false,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: false,
                json: true,
            },
        )
        .unwrap();

        assert!(!brain::load_documents(&paths).unwrap().is_empty());
        assert!(rag::load_stats(&paths).is_some());

        run_brain_command(
            &paths,
            BrainCommand::Timeline {
                namespace: Some("engineering".to_string()),
                limit: 10,
                json: false,
            },
        )
        .unwrap();

        run_brain_command(&paths, BrainCommand::Status { json: false }).unwrap();
        run_brain_command(&paths, BrainCommand::Status { json: true }).unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Forget {
                id: mem_id,
                json: true,
            },
        )
        .unwrap();
        assert!(brain::load_all_memories(&paths).unwrap().is_empty());
    }

    #[tokio::test]
    async fn test_run_rag_command_index_and_query() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "rag_guide.md",
            "# Hybrid RAG Guide\n\nOkapi BM25F combined with local vector hashing and RRF fusion.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "docs".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Index {
                provider: Some("local_hash".to_string()),
                dim: Some(128),
                endpoint: None,
                model: None,
                api_key_env: None,
                json: true,
            },
        )
        .await
        .unwrap();

        let stats = rag::load_stats(&paths).expect("rag stats should exist");
        assert_eq!(stats.embedding_dim, 128);
        assert!(stats.chunks_indexed >= 1);

        run_rag_command(
            &paths,
            RagCommand::Query {
                query: "BM25F RRF fusion".to_string(),
                mode: "hybrid".to_string(),
                top_k: 4,
                namespace: Some("docs".to_string()),
                source: None,
                budget: 512,
                pack_only: false,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Query {
                query: "BM25F".to_string(),
                mode: "bm25".to_string(),
                top_k: 2,
                namespace: None,
                source: None,
                budget: 256,
                pack_only: true,
                json: false,
            },
        )
        .await
        .unwrap();
    }

    #[test]
    fn test_run_graph_command_end_to_end() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "graph_notes.md",
            "# Knowledge Graph\n\nPanyaForge implements GraphRAG and serves models with vLLM.\nGraphRAG integrates with [[Second Brain]] and [[vLLM]].",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        brain::ingest_brain(&paths, &BrainIngestConfig::default()).unwrap();
        run_graph_command(&paths, GraphCommand::Build { json: false }).unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Query {
                query: "PanyaForge GraphRAG vLLM".to_string(),
                mode: "hybrid".to_string(),
                top_k: 5,
                hops: 2,
                namespace: None,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Neighbors {
                entity: "PanyaForge".to_string(),
                hops: 2,
                max_nodes: 20,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Path {
                from: "PanyaForge".to_string(),
                to: "vLLM".to_string(),
                max_hops: 4,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Communities {
                limit: 8,
                json: false,
            },
        )
        .unwrap();

        let mermaid_out = dir.path().join("exports/graph.mmd");
        run_graph_command(
            &paths,
            GraphCommand::Export {
                format: "mermaid".to_string(),
                max_nodes: 40,
                out: Some(mermaid_out.to_string_lossy().into_owned()),
            },
        )
        .unwrap();
        assert!(fs::read_to_string(&mermaid_out)
            .unwrap()
            .starts_with("flowchart LR"));

        let graphml_out = dir.path().join("exports/graph.graphml");
        run_graph_command(
            &paths,
            GraphCommand::Export {
                format: "graphml".to_string(),
                max_nodes: 40,
                out: Some(graphml_out.to_string_lossy().into_owned()),
            },
        )
        .unwrap();
        assert!(fs::read_to_string(&graphml_out)
            .unwrap()
            .contains("<graphml"));

        let bad_export = run_graph_command(
            &paths,
            GraphCommand::Export {
                format: "dot".to_string(),
                max_nodes: 10,
                out: None,
            },
        );
        assert!(bad_export.is_err());
    }

    #[test]
    fn test_run_bridge_command_export_and_eval() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "deployment.md",
            "# Local Serving\n\nPanyaForge supports MLX on Apple Silicon and vLLM on CUDA GPUs for local inference.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        let out_dir = dir.path().join("bridge_export");
        run_bridge_command(
            &paths,
            BridgeCommand::ExportDataset {
                format: "rag_sft".to_string(),
                namespace: Some("default".to_string()),
                max_examples: 20,
                val_ratio: 0.2,
                no_abstention: false,
                out: Some(out_dir.to_string_lossy().into_owned()),
                json: false,
            },
        )
        .unwrap();
        assert!(out_dir.join("train.jsonl").is_file());

        run_bridge_command(
            &paths,
            BridgeCommand::Eval {
                mode: "hybrid".to_string(),
                top_k: 5,
                max_cases: 5,
                cases_file: None,
                json: false,
            },
        )
        .unwrap();
        assert!(paths.evals.join("latest_rag_eval.json").is_file());

        let custom_cases_path = dir.path().join("cases.json");
        let cases = vec![RagEvalCase {
            query: "MLX Apple Silicon vLLM".to_string(),
            expected_doc_ids: Vec::new(),
            expected_keywords: vec!["mlx".to_string(), "vllm".to_string()],
            reference_answer: Some(
                "PanyaForge supports MLX on Apple Silicon and vLLM on CUDA GPUs.".to_string(),
            ),
            candidate_answer: None,
        }];
        fs::write(
            &custom_cases_path,
            serde_json::to_string_pretty(&cases).unwrap(),
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Eval {
                mode: "bm25".to_string(),
                top_k: 3,
                max_cases: 5,
                cases_file: Some(custom_cases_path.to_string_lossy().into_owned()),
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_clap_sync_prune_health_export_all_parsing() {
        TestCli::command().debug_assert();

        let parsed_sync = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "sync",
            "--path",
            "/tmp/notes",
            "--path",
            "/tmp/docs",
            "--force",
        ])
        .unwrap();
        match parsed_sync.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Sync {
                        path,
                        namespace,
                        force,
                        json,
                    },
            } => {
                assert_eq!(path, vec!["/tmp/notes", "/tmp/docs"]);
                assert_eq!(namespace, "default");
                assert!(force);
                assert!(!json);
            }
            other => panic!("unexpected parsed sync command: {other:?}"),
        }

        let parsed_prune =
            TestCli::try_parse_from(["panyaforge", "brain", "prune", "--json"]).unwrap();
        match parsed_prune.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Prune { json },
            } => assert!(json),
            other => panic!("unexpected parsed prune command: {other:?}"),
        }

        let parsed_health = TestCli::try_parse_from(["panyaforge", "graph", "health"]).unwrap();
        match parsed_health.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::Health { json },
            } => assert!(!json),
            other => panic!("unexpected parsed health command: {other:?}"),
        }

        let parsed_export_all =
            TestCli::try_parse_from(["panyaforge", "bridge", "export-all"]).unwrap();
        match parsed_export_all.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::ExportAll {
                        namespace,
                        max_per_format,
                        json,
                    },
            } => {
                assert!(namespace.is_none());
                assert_eq!(max_per_format, 300);
                assert!(!json);
            }
            other => panic!("unexpected parsed export-all command: {other:?}"),
        }

        let parsed_export_all_custom = TestCli::try_parse_from([
            "panyaforge",
            "bridge",
            "export-all",
            "--namespace",
            "engineering",
            "--max-per-format",
            "120",
            "--json",
        ])
        .unwrap();
        match parsed_export_all_custom.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::ExportAll {
                        namespace,
                        max_per_format,
                        json,
                    },
            } => {
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert_eq!(max_per_format, 120);
                assert!(json);
            }
            other => panic!("unexpected parsed custom export-all command: {other:?}"),
        }
    }

    #[test]
    fn test_run_brain_sync_and_prune_commands() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let synced_note = seed_note(
            &notes_dir,
            "sync_overview.md",
            "# Sync Overview\n\nPanyaForge synchronizes Second Brain documents, Hybrid RAG, and GraphRAG.",
        );
        let canon_note = fs::canonicalize(&synced_note)
            .unwrap()
            .to_string_lossy()
            .into_owned();
        run_brain_command(
            &paths,
            BrainCommand::Sync {
                path: vec![synced_note.clone()],
                namespace: "engineering".to_string(),
                force: false,
                json: false,
            },
        )
        .unwrap();

        assert!(brain::load_documents(&paths)
            .unwrap()
            .iter()
            .any(|doc| doc.source_path.as_deref() == Some(canon_note.as_str())));

        run_brain_command(
            &paths,
            BrainCommand::Sync {
                path: vec![synced_note.clone()],
                namespace: "engineering".to_string(),
                force: true,
                json: true,
            },
        )
        .unwrap();

        fs::remove_file(&synced_note).unwrap();
        run_brain_command(&paths, BrainCommand::Prune { json: false }).unwrap();
        assert!(!brain::load_documents(&paths)
            .unwrap()
            .iter()
            .any(|doc| doc.source_path.as_deref() == Some(canon_note.as_str())));

        run_brain_command(&paths, BrainCommand::Prune { json: true }).unwrap();
    }

    #[test]
    fn test_run_graph_health_and_bridge_export_all_commands() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Always run hybrid RAG and GraphRAG health checks before exporting datasets."
                    .to_string(),
                title: Some("Dataset Export Rule".to_string()),
                kind: "decision".to_string(),
                namespace: "default".to_string(),
                tags: vec!["rag".to_string(), "graph".to_string()],
                agent: Some("codex".to_string()),
                importance: Some(0.9),
                pin: true,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let note = seed_note(
            &notes_dir,
            "bridge_graph.md",
            "# Bridge & Graph\n\nPanyaForge connects [[Second Brain]] with [[GraphRAG]] and serves fine-tuned models on [[vLLM]] and [[MLX]].",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: false,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: false,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(&paths, GraphCommand::Health { json: false }).unwrap();
        run_graph_command(&paths, GraphCommand::Health { json: true }).unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::ExportAll {
                namespace: Some("default".to_string()),
                max_per_format: 50,
                json: false,
            },
        )
        .unwrap();
        assert!(paths.exports.join("brain_rag_sft").join("train.jsonl").is_file());
        assert!(paths
            .exports
            .join("brain_memory_sft")
            .join("train.jsonl")
            .is_file());

        run_bridge_command(
            &paths,
            BridgeCommand::ExportAll {
                namespace: None,
                max_per_format: 50,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_clap_phase14_subcommands_parsing() {
        TestCli::command().debug_assert();

        let parsed_conflicts =
            TestCli::try_parse_from(["panyaforge", "brain", "conflicts"]).unwrap();
        match parsed_conflicts.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Conflicts {
                        namespace,
                        threshold,
                        json,
                    },
            } => {
                assert!(namespace.is_none());
                assert!((threshold - 0.55).abs() < 1e-9);
                assert!(!json);
            }
            other => panic!("unexpected parsed conflicts command: {other:?}"),
        }

        let parsed_conflicts_custom = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "conflicts",
            "--namespace",
            "engineering",
            "--threshold",
            "0.7",
            "--json",
        ])
        .unwrap();
        match parsed_conflicts_custom.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Conflicts {
                        namespace,
                        threshold,
                        json,
                    },
            } => {
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert!((threshold - 0.7).abs() < 1e-9);
                assert!(json);
            }
            other => panic!("unexpected parsed custom conflicts command: {other:?}"),
        }

        let parsed_export_md = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "export-md",
            "--namespace",
            "engineering",
            "--out",
            "/tmp/memories.md",
        ])
        .unwrap();
        match parsed_export_md.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::ExportMd { namespace, out },
            } => {
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert_eq!(out.as_deref(), Some("/tmp/memories.md"));
            }
            other => panic!("unexpected parsed export-md command: {other:?}"),
        }

        let parsed_backup = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "backup",
            "--out",
            "/tmp/brain-backup.json",
            "--json",
        ])
        .unwrap();
        match parsed_backup.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Backup { out, json },
            } => {
                assert_eq!(out, "/tmp/brain-backup.json");
                assert!(json);
            }
            other => panic!("unexpected parsed backup command: {other:?}"),
        }

        let parsed_restore = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "restore",
            "--file",
            "/tmp/brain-backup.json",
        ])
        .unwrap();
        match parsed_restore.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Restore { file, json },
            } => {
                assert_eq!(file, "/tmp/brain-backup.json");
                assert!(!json);
            }
            other => panic!("unexpected parsed restore command: {other:?}"),
        }

        let parsed_bridges = TestCli::try_parse_from(["panyaforge", "graph", "bridges"]).unwrap();
        match parsed_bridges.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::Bridges { limit, json },
            } => {
                assert_eq!(limit, 15);
                assert!(!json);
            }
            other => panic!("unexpected parsed bridges command: {other:?}"),
        }

        let parsed_temporal = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "temporal",
            "--after",
            "2026-01-01T00:00:00Z",
            "--before",
            "2026-12-31T23:59:59Z",
            "--json",
        ])
        .unwrap();
        match parsed_temporal.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Temporal {
                        after,
                        before,
                        json,
                    },
            } => {
                assert_eq!(after.as_deref(), Some("2026-01-01T00:00:00Z"));
                assert_eq!(before.as_deref(), Some("2026-12-31T23:59:59Z"));
                assert!(json);
            }
            other => panic!("unexpected parsed temporal command: {other:?}"),
        }

        let parsed_compare =
            TestCli::try_parse_from(["panyaforge", "bridge", "compare-modes"]).unwrap();
        match parsed_compare.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::CompareModes {
                        top_k,
                        max_cases,
                        json,
                    },
            } => {
                assert_eq!(top_k, 5);
                assert_eq!(max_cases, 12);
                assert!(!json);
            }
            other => panic!("unexpected parsed compare-modes command: {other:?}"),
        }

        let parsed_mcp_sft = TestCli::try_parse_from([
            "panyaforge",
            "bridge",
            "export-mcp-sft",
            "--namespace",
            "engineering",
            "--max-examples",
            "120",
            "--out",
            "/tmp/mcp-sft",
            "--json",
        ])
        .unwrap();
        match parsed_mcp_sft.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::ExportMcpSft {
                        namespace,
                        max_examples,
                        out,
                        json,
                    },
            } => {
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert_eq!(max_examples, 120);
                assert_eq!(out.as_deref(), Some("/tmp/mcp-sft"));
                assert!(json);
            }
            other => panic!("unexpected parsed export-mcp-sft command: {other:?}"),
        }
    }

    #[test]
    fn test_run_brain_conflicts_export_md_backup_restore_commands() {
        let dir = tempdir().unwrap();
        let store_a = dir.path().join("store_a");
        let store_b = dir.path().join("store_b");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths_a = StorePaths::from_root(store_a);
        let paths_b = StorePaths::from_root(store_b);

        run_brain_command(
            &paths_a,
            BrainCommand::Remember {
                content: "Always use hybrid BM25 retrieval for PanyaForge production search."
                    .to_string(),
                title: Some("Search Policy Positive".to_string()),
                kind: "decision".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["rag".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.9),
                pin: true,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        run_brain_command(
            &paths_a,
            BrainCommand::Remember {
                content: "Never use hybrid BM25 retrieval for PanyaForge production search."
                    .to_string(),
                title: Some("Search Policy Negative".to_string()),
                kind: "decision".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["rag".to_string()],
                agent: Some("codex".to_string()),
                importance: Some(0.85),
                pin: false,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let note = seed_note(
            &notes_dir,
            "backup_note.md",
            "# Backup Guide\n\nPanyaForge exports secret-redacted Second Brain bundles.",
        );
        run_brain_command(
            &paths_a,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "engineering".to_string(),
                no_sessions: true,
                no_memories: false,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        run_brain_command(
            &paths_a,
            BrainCommand::Conflicts {
                namespace: Some("engineering".to_string()),
                threshold: 0.55,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths_a,
            BrainCommand::Conflicts {
                namespace: None,
                threshold: 0.55,
                json: true,
            },
        )
        .unwrap();

        run_brain_command(
            &paths_a,
            BrainCommand::ExportMd {
                namespace: Some("engineering".to_string()),
                out: None,
            },
        )
        .unwrap();

        let md_out = dir.path().join("exports/memories.md");
        run_brain_command(
            &paths_a,
            BrainCommand::ExportMd {
                namespace: Some("engineering".to_string()),
                out: Some(md_out.to_string_lossy().into_owned()),
            },
        )
        .unwrap();
        let exported_md = fs::read_to_string(&md_out).unwrap();
        assert!(exported_md.starts_with("---"));
        assert!(exported_md.contains("Search Policy Positive"));

        let backup_out = dir.path().join("exports/brain_backup.json");
        run_brain_command(
            &paths_a,
            BrainCommand::Backup {
                out: backup_out.to_string_lossy().into_owned(),
                json: false,
            },
        )
        .unwrap();
        assert!(backup_out.is_file());

        run_brain_command(
            &paths_a,
            BrainCommand::Backup {
                out: backup_out.to_string_lossy().into_owned(),
                json: true,
            },
        )
        .unwrap();

        run_brain_command(
            &paths_b,
            BrainCommand::Restore {
                file: backup_out.to_string_lossy().into_owned(),
                json: false,
            },
        )
        .unwrap();
        assert!(brain::load_all_memories(&paths_b).unwrap().len() >= 2);
        assert!(!brain::load_documents(&paths_b).unwrap().is_empty());

        run_brain_command(
            &paths_b,
            BrainCommand::Restore {
                file: backup_out.to_string_lossy().into_owned(),
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_run_graph_bridges_and_temporal_commands() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "temporal_bridges.md",
            "# Architecture\n\n[[PanyaForge]] connects [[Hybrid RAG]] with [[GraphRAG]] and deploys via [[vLLM]] and [[MLX]].",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: false,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Bridges {
                limit: 15,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Bridges {
                limit: 5,
                json: true,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Temporal {
                after: None,
                before: None,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Temporal {
                after: Some("2020-01-01T00:00:00Z".to_string()),
                before: Some("2099-01-01T00:00:00Z".to_string()),
                json: true,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Temporal {
                after: Some("2099-01-01T00:00:00Z".to_string()),
                before: None,
                json: false,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_run_bridge_compare_modes_and_export_mcp_sft_commands() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Prefer Rust for low-latency Second Brain retrieval and GraphRAG indexing."
                    .to_string(),
                title: Some("Rust Retrieval Preference".to_string()),
                kind: "preference".to_string(),
                namespace: "default".to_string(),
                tags: vec!["rust".to_string(), "graphrag".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.9),
                pin: true,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let note = seed_note(
            &notes_dir,
            "mcp_bridge.md",
            "# Agentic Retrieval\n\n[[PanyaForge]] integrates [[Second Brain]], [[Hybrid RAG]], and [[GraphRAG]] for local fine-tuning with [[MLX]] and [[vLLM]].",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: false,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: false,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::CompareModes {
                top_k: 5,
                max_cases: 4,
                json: false,
            },
        )
        .unwrap();
        run_bridge_command(
            &paths,
            BridgeCommand::CompareModes {
                top_k: 3,
                max_cases: 4,
                json: true,
            },
        )
        .unwrap();

        let custom_out = dir.path().join("mcp_sft_custom");
        run_bridge_command(
            &paths,
            BridgeCommand::ExportMcpSft {
                namespace: Some("default".to_string()),
                max_examples: 50,
                out: Some(custom_out.to_string_lossy().into_owned()),
                json: false,
            },
        )
        .unwrap();
        assert!(custom_out.join("train.jsonl").is_file());
        assert!(custom_out.join("val.jsonl").is_file());

        run_bridge_command(
            &paths,
            BridgeCommand::ExportMcpSft {
                namespace: None,
                max_examples: 50,
                out: None,
                json: true,
            },
        )
        .unwrap();
        assert!(paths
            .exports
            .join("brain_mcp_tool_calling")
            .join("train.jsonl")
            .is_file());
    }

    #[test]
    fn test_clap_phase16_subcommands_parsing_and_defaults() {
        TestCli::command().debug_assert();

        let parsed_update_default =
            TestCli::try_parse_from(["panyaforge", "brain", "update", "mem-123"]).unwrap();
        match parsed_update_default.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Update {
                        id,
                        content,
                        title,
                        kind,
                        namespace,
                        tags,
                        importance,
                        pin,
                        json,
                    },
            } => {
                assert_eq!(id, "mem-123");
                assert!(content.is_none());
                assert!(title.is_none());
                assert!(kind.is_none());
                assert!(namespace.is_none());
                assert!(tags.is_none());
                assert!(importance.is_none());
                assert!(pin.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed default update command: {other:?}"),
        }

        let parsed_update_custom = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "update",
            "mem-456",
            "--content",
            "Updated hybrid search strategy",
            "--title",
            "Search v2",
            "--kind",
            "decision",
            "--namespace",
            "engineering",
            "--tags",
            "rust",
            "--tags",
            "rag",
            "--importance",
            "0.95",
            "--pin",
            "true",
            "--json",
        ])
        .unwrap();
        match parsed_update_custom.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Update {
                        id,
                        content,
                        title,
                        kind,
                        namespace,
                        tags,
                        importance,
                        pin,
                        json,
                    },
            } => {
                assert_eq!(id, "mem-456");
                assert_eq!(content.as_deref(), Some("Updated hybrid search strategy"));
                assert_eq!(title.as_deref(), Some("Search v2"));
                assert_eq!(kind.as_deref(), Some("decision"));
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert_eq!(tags, Some(vec!["rust".to_string(), "rag".to_string()]));
                assert!((importance.unwrap() - 0.95).abs() < 1e-6);
                assert_eq!(pin, Some(true));
                assert!(json);
            }
            other => panic!("unexpected parsed custom update command: {other:?}"),
        }

        let parsed_suggest_default =
            TestCli::try_parse_from(["panyaforge", "rag", "suggest"]).unwrap();
        match parsed_suggest_default.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Suggest {
                        prefix,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(prefix, "");
                assert_eq!(limit, 15);
                assert!(!json);
            }
            other => panic!("unexpected parsed default suggest command: {other:?}"),
        }

        let parsed_suggest_custom = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "suggest",
            "panya",
            "--limit",
            "5",
            "--json",
        ])
        .unwrap();
        match parsed_suggest_custom.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Suggest {
                        prefix,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(prefix, "panya");
                assert_eq!(limit, 5);
                assert!(json);
            }
            other => panic!("unexpected parsed custom suggest command: {other:?}"),
        }

        let parsed_search_default =
            TestCli::try_parse_from(["panyaforge", "graph", "search", "PanyaForge"]).unwrap();
        match parsed_search_default.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Search {
                        query,
                        entity_type,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(query, "PanyaForge");
                assert!(entity_type.is_none());
                assert_eq!(limit, 15);
                assert!(!json);
            }
            other => panic!("unexpected parsed default graph search command: {other:?}"),
        }

        let parsed_search_custom = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "search",
            "GraphRAG",
            "--entity-type",
            "concept",
            "--limit",
            "7",
            "--json",
        ])
        .unwrap();
        match parsed_search_custom.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Search {
                        query,
                        entity_type,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(query, "GraphRAG");
                assert_eq!(entity_type.as_deref(), Some("concept"));
                assert_eq!(limit, 7);
                assert!(json);
            }
            other => panic!("unexpected parsed custom graph search command: {other:?}"),
        }

        let parsed_suite_default =
            TestCli::try_parse_from(["panyaforge", "bridge", "suite"]).unwrap();
        match parsed_suite_default.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Suite {
                        namespace,
                        max_per_format,
                        json,
                    },
            } => {
                assert!(namespace.is_none());
                assert_eq!(max_per_format, 300);
                assert!(!json);
            }
            other => panic!("unexpected parsed default suite command: {other:?}"),
        }

        let parsed_suite_custom = TestCli::try_parse_from([
            "panyaforge",
            "bridge",
            "suite",
            "--namespace",
            "engineering",
            "--max-per-format",
            "120",
            "--json",
        ])
        .unwrap();
        match parsed_suite_custom.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Suite {
                        namespace,
                        max_per_format,
                        json,
                    },
            } => {
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert_eq!(max_per_format, 120);
                assert!(json);
            }
            other => panic!("unexpected parsed custom suite command: {other:?}"),
        }
    }

    #[test]
    fn test_run_brain_update_command() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Initial retrieval configuration uses BM25 only.".to_string(),
                title: Some("Retrieval v1".to_string()),
                kind: "semantic".to_string(),
                namespace: "default".to_string(),
                tags: vec!["bm25".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.5),
                pin: false,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let mem_id = brain::load_all_memories(&paths).unwrap()[0].id.clone();

        run_brain_command(
            &paths,
            BrainCommand::Update {
                id: mem_id.clone(),
                content: Some("Updated retrieval configuration uses Hybrid BM25F + Vector.".to_string()),
                title: Some("Retrieval v2".to_string()),
                kind: Some("decision".to_string()),
                namespace: Some("engineering".to_string()),
                tags: Some(vec!["hybrid".to_string(), "rag".to_string()]),
                importance: Some(0.95),
                pin: Some(true),
                json: false,
            },
        )
        .unwrap();

        let updated = brain::load_all_memories(&paths).unwrap();
        assert_eq!(updated.len(), 1);
        assert_eq!(updated[0].title, "Retrieval v2");
        assert_eq!(
            updated[0].content,
            "Updated retrieval configuration uses Hybrid BM25F + Vector."
        );
        assert_eq!(updated[0].kind, MemoryKind::Decision);
        assert_eq!(updated[0].namespace, "engineering");
        assert_eq!(updated[0].tags, vec!["hybrid", "rag"]);
        assert!((updated[0].importance - 0.95).abs() < 1e-6);
        assert!(updated[0].pinned);

        let expected_doc_id = format!("memdoc:{mem_id}");
        let docs = brain::load_documents(&paths).unwrap();
        assert!(docs
            .iter()
            .any(|doc| doc.id == expected_doc_id && doc.title == "Retrieval v2"));
        let chunks = brain::load_chunks(&paths).unwrap();
        assert!(chunks
            .iter()
            .any(|chunk| chunk.doc_id == expected_doc_id && chunk.text.contains("Hybrid BM25F")));

        run_brain_command(
            &paths,
            BrainCommand::Update {
                id: mem_id,
                content: None,
                title: None,
                kind: None,
                namespace: None,
                tags: None,
                importance: None,
                pin: Some(false),
                json: true,
            },
        )
        .unwrap();
        assert!(!brain::load_all_memories(&paths).unwrap()[0].pinned);

        run_brain_command(
            &paths,
            BrainCommand::Update {
                id: "mem-nonexistent".to_string(),
                content: Some("ignored".to_string()),
                title: None,
                kind: None,
                namespace: None,
                tags: None,
                importance: None,
                pin: None,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Update {
                id: "mem-nonexistent".to_string(),
                content: None,
                title: None,
                kind: None,
                namespace: None,
                tags: None,
                importance: None,
                pin: None,
                json: true,
            },
        )
        .unwrap();
    }

    #[tokio::test]
    async fn test_run_rag_suggest_command() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "suggest_terms.md",
            "# PanyaForge Retrieval\n\nPanyaForge indexes panyagraph and panyacache tokens with BM25F.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Suggest {
                prefix: String::new(),
                limit: 15,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Suggest {
                prefix: "panya".to_string(),
                limit: 10,
                json: true,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Suggest {
                prefix: "zzzznonexistent".to_string(),
                limit: 5,
                json: false,
            },
        )
        .await
        .unwrap();
    }

    #[test]
    fn test_run_graph_search_command() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "graph_search.md",
            "# Knowledge Graph Search\n\n[[PanyaForge]] orchestrates [[GraphRAG]] and serves models via [[vLLM]].",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: false,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Search {
                query: "PanyaForge".to_string(),
                entity_type: None,
                limit: 15,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Search {
                query: "GraphRAG".to_string(),
                entity_type: Some("concept".to_string()),
                limit: 10,
                json: true,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Search {
                query: "PanyaForge".to_string(),
                entity_type: Some("all".to_string()),
                limit: 5,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Search {
                query: "NonExistentEntityZzz999".to_string(),
                entity_type: None,
                limit: 5,
                json: false,
            },
        )
        .unwrap();

        let bad_type = run_graph_command(
            &paths,
            GraphCommand::Search {
                query: "PanyaForge".to_string(),
                entity_type: Some("not_a_valid_type".to_string()),
                limit: 5,
                json: false,
            },
        );
        assert!(bad_type.is_err());
    }

    #[test]
    fn test_run_bridge_suite_command() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let empty_store_dir = dir.path().join("empty_store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);
        let empty_paths = StorePaths::from_root(empty_store_dir);

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Prefer Rust for deterministic Second Brain indexing and export suites."
                    .to_string(),
                title: Some("Rust Export Suite".to_string()),
                kind: "decision".to_string(),
                namespace: "default".to_string(),
                tags: vec!["rust".to_string(), "bridge".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.9),
                pin: true,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let note = seed_note(
            &notes_dir,
            "suite_bridge.md",
            "# Fine-Tuning Suite\n\n[[PanyaForge]] exports [[Second Brain]], [[Hybrid RAG]], and [[GraphRAG]] tracks for [[MLX]] and [[vLLM]].",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: false,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: false,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Suite {
                namespace: Some("default".to_string()),
                max_per_format: 50,
                json: false,
            },
        )
        .unwrap();
        assert!(paths
            .exports
            .join("second_brain_suite_manifest.json")
            .is_file());

        run_bridge_command(
            &paths,
            BridgeCommand::Suite {
                namespace: None,
                max_per_format: 50,
                json: true,
            },
        )
        .unwrap();

        run_bridge_command(
            &empty_paths,
            BridgeCommand::Suite {
                namespace: None,
                max_per_format: 50,
                json: false,
            },
        )
        .unwrap();
        assert!(empty_paths
            .exports
            .join("second_brain_suite_manifest.json")
            .is_file());
    }

    #[test]
    fn test_clap_phase17_subcommands_parsing_and_defaults() {
        TestCli::command().debug_assert();

        let parsed_tags_default =
            TestCli::try_parse_from(["panyaforge", "brain", "tags"]).unwrap();
        match parsed_tags_default.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Tags { namespace, json },
            } => {
                assert!(namespace.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed default brain tags command: {other:?}"),
        }

        let parsed_tags_custom = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "tags",
            "--namespace",
            "engineering",
            "--json",
        ])
        .unwrap();
        match parsed_tags_custom.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Tags { namespace, json },
            } => {
                assert_eq!(namespace.as_deref(), Some("engineering"));
                assert!(json);
            }
            other => panic!("unexpected parsed custom brain tags command: {other:?}"),
        }

        let parsed_health_default =
            TestCli::try_parse_from(["panyaforge", "rag", "health"]).unwrap();
        match parsed_health_default.cmd {
            TestRoot::Rag {
                cmd: RagCommand::Health { top_terms, json },
            } => {
                assert_eq!(top_terms, 15);
                assert!(!json);
            }
            other => panic!("unexpected parsed default rag health command: {other:?}"),
        }

        let parsed_health_custom = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "health",
            "--top-terms",
            "25",
            "--json",
        ])
        .unwrap();
        match parsed_health_custom.cmd {
            TestRoot::Rag {
                cmd: RagCommand::Health { top_terms, json },
            } => {
                assert_eq!(top_terms, 25);
                assert!(json);
            }
            other => panic!("unexpected parsed custom rag health command: {other:?}"),
        }
    }

    #[test]
    fn test_run_brain_tags_command() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        run_brain_command(
            &paths,
            BrainCommand::Tags {
                namespace: None,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Tags {
                namespace: Some("engineering".to_string()),
                json: true,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Use Okapi BM25F with dense vector fusion for PanyaForge retrieval."
                    .to_string(),
                title: Some("Hybrid Retrieval".to_string()),
                kind: "decision".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["rust".to_string(), "rag".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.9),
                pin: true,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Keep zero Clippy warnings across all Rust crates in PanyaForge."
                    .to_string(),
                title: Some("Rust Quality Gate".to_string()),
                kind: "preference".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["rust".to_string()],
                agent: Some("codex".to_string()),
                importance: Some(0.85),
                pin: false,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Run automated daily snapshots for production deployments.".to_string(),
                title: Some("Daily Snapshots".to_string()),
                kind: "procedural".to_string(),
                namespace: "ops".to_string(),
                tags: vec!["deploy".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.8),
                pin: false,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        let eng_tags =
            brain::memory::list_tags_with_counts(&paths, Some("engineering")).unwrap();
        assert_eq!(eng_tags.len(), 2);
        assert!(eng_tags.contains(&("rust".to_string(), 2)));
        assert!(eng_tags.contains(&("rag".to_string(), 1)));

        run_brain_command(
            &paths,
            BrainCommand::Tags {
                namespace: None,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Tags {
                namespace: Some("engineering".to_string()),
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Tags {
                namespace: Some("engineering".to_string()),
                json: true,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Tags {
                namespace: Some("missing-ns".to_string()),
                json: false,
            },
        )
        .unwrap();
    }

    #[tokio::test]
    async fn test_run_rag_health_command() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        // Empty / unindexed store should succeed cleanly in both text and JSON modes.
        run_rag_command(
            &paths,
            RagCommand::Health {
                top_terms: 15,
                json: false,
            },
        )
        .await
        .unwrap();
        run_rag_command(
            &paths,
            RagCommand::Health {
                top_terms: 15,
                json: true,
            },
        )
        .await
        .unwrap();

        let note = seed_note(
            &notes_dir,
            "rag_health.md",
            "# Hybrid RAG Diagnostics\n\nPanyaForge combines BM25F inverted postings with local vector hashing and health telemetry.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        let bm25 = rag::bm25::Bm25Index::load(&paths)
            .unwrap()
            .expect("bm25 index should be persisted");
        assert!(bm25.doc_count() >= 1);
        assert!(bm25.vocab_size() >= 1);
        assert!(bm25.avg_doc_len() > 0.0);

        let vector = rag::vector::VectorIndex::load(&paths)
            .unwrap()
            .expect("vector index should be persisted");
        let vec_health = vector.health();
        assert!(vec_health.count >= 1);
        assert!(vec_health.dim >= 32);
        assert_eq!(vec_health.provider, "local_hash");
        assert!(vec_health.mean_l2_norm > 0.0);
        assert!(vec_health.approx_ram_bytes > 0);
        assert!(rag::load_stats(&paths).is_some());

        run_rag_command(
            &paths,
            RagCommand::Health {
                top_terms: 15,
                json: false,
            },
        )
        .await
        .unwrap();
        run_rag_command(
            &paths,
            RagCommand::Health {
                top_terms: 5,
                json: true,
            },
        )
        .await
        .unwrap();
        run_rag_command(
            &paths,
            RagCommand::Health {
                top_terms: 0,
                json: false,
            },
        )
        .await
        .unwrap();
    }

    #[test]
    fn test_clap_phase23_brain_and_corpus_subcommands_parsing_and_defaults() {
        TestCli::command().debug_assert();

        // BrainCommand::Start
        let parsed_start = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "start",
            "--task",
            "fix RAG tokenizer",
            "--scope",
            "engineering",
            "--lang",
            "th",
            "--max-rules",
            "5",
            "--compact-tokens",
            "512",
            "--json",
        ])
        .unwrap();
        match parsed_start.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Start {
                        task,
                        scope,
                        lang,
                        max_rules,
                        compact_tokens,
                        json,
                    },
            } => {
                assert_eq!(task.as_deref(), Some("fix RAG tokenizer"));
                assert_eq!(scope.as_deref(), Some("engineering"));
                assert_eq!(lang.as_deref(), Some("th"));
                assert_eq!(max_rules, Some(5));
                assert_eq!(compact_tokens, Some(512));
                assert!(json);
            }
            other => panic!("unexpected parsed brain start: {other:?}"),
        }

        // BrainCommand::Learn defaults
        let parsed_learn = TestCli::try_parse_from(["panyaforge", "brain", "learn"]).unwrap();
        match parsed_learn.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Learn {
                        limit,
                        commit,
                        json,
                    },
            } => {
                assert_eq!(limit, 20);
                assert!(!commit);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain learn: {other:?}"),
        }

        // BrainCommand::Review defaults & custom
        let parsed_review = TestCli::try_parse_from(["panyaforge", "brain", "review"]).unwrap();
        match parsed_review.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Review {
                        action,
                        id,
                        scope,
                        title,
                        content,
                        thai,
                        json,
                    },
            } => {
                assert_eq!(action, "list");
                assert!(id.is_none());
                assert!(scope.is_none());
                assert!(title.is_none());
                assert!(content.is_none());
                assert!(!thai);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain review: {other:?}"),
        }

        // BrainCommand::VerifyQuote
        let parsed_vq = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "verify-quote",
            "--audit-all",
            "--json",
        ])
        .unwrap();
        match parsed_vq.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::VerifyQuote {
                        memory_id,
                        quote,
                        source,
                        audit_all,
                        json,
                    },
            } => {
                assert!(memory_id.is_none());
                assert!(quote.is_none());
                assert!(source.is_none());
                assert!(audit_all);
                assert!(json);
            }
            other => panic!("unexpected parsed brain verify-quote: {other:?}"),
        }

        // BrainCommand::Exclude
        let parsed_excl = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "exclude",
            "/tmp/private",
            "--purge",
            "--json",
        ])
        .unwrap();
        match parsed_excl.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Exclude {
                        folder,
                        remove,
                        purge,
                        json,
                    },
            } => {
                assert_eq!(folder.as_deref(), Some("/tmp/private"));
                assert!(!remove);
                assert!(purge);
                assert!(json);
            }
            other => panic!("unexpected parsed brain exclude: {other:?}"),
        }

        // BrainCommand::Token
        let parsed_tok = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "token",
            "--action",
            "create",
            "--label",
            "ci-bot",
            "--scope",
            "engineering",
            "--scope",
            "docs",
            "--read-write",
            "--ttl-days",
            "30",
            "--json",
        ])
        .unwrap();
        match parsed_tok.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Token {
                        action,
                        label,
                        scope,
                        read_write,
                        ttl_days,
                        id,
                        json,
                    },
            } => {
                assert_eq!(action, "create");
                assert_eq!(label.as_deref(), Some("ci-bot"));
                assert_eq!(scope, vec!["engineering", "docs"]);
                assert!(read_write);
                assert_eq!(ttl_days, Some(30));
                assert!(id.is_none());
                assert!(json);
            }
            other => panic!("unexpected parsed brain token: {other:?}"),
        }

        // BrainCommand::IngestNoseknows
        let parsed_nk = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "ingest-noseknows",
            "--path",
            "/tmp/nk",
            "--no-redact",
            "--json",
        ])
        .unwrap();
        match parsed_nk.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::IngestNoseknows {
                        path,
                        no_redact,
                        json,
                    },
            } => {
                assert_eq!(path.as_deref(), Some("/tmp/nk"));
                assert!(no_redact);
                assert!(json);
            }
            other => panic!("unexpected parsed brain ingest-noseknows: {other:?}"),
        }

        // CorpusCommand::Overview, Catalog, LicenseCheck, Plan, ImportOcr
        let parsed_ov =
            TestCli::try_parse_from(["panyaforge", "corpus", "overview", "--json"]).unwrap();
        assert!(matches!(
            parsed_ov.cmd,
            TestRoot::Corpus {
                cmd: CorpusCommand::Overview {
                    dir: None,
                    json: true
                }
            }
        ));

        let parsed_cat = TestCli::try_parse_from(["panyaforge", "corpus", "catalog"]).unwrap();
        match parsed_cat.cmd {
            TestRoot::Corpus {
                cmd:
                    CorpusCommand::Catalog {
                        query,
                        category,
                        license_tier,
                        min_quality,
                        limit,
                        dir,
                        json,
                    },
            } => {
                assert!(query.is_none());
                assert!(category.is_none());
                assert!(license_tier.is_none());
                assert!(min_quality.is_none());
                assert_eq!(limit, 25);
                assert!(dir.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed corpus catalog: {other:?}"),
        }

        let parsed_lic = TestCli::try_parse_from([
            "panyaforge",
            "corpus",
            "license-check",
            "--dataset",
            "typhoon-ocr",
            "--license",
            "Apache-2.0",
            "--rag-only",
            "--json",
        ])
        .unwrap();
        match parsed_lic.cmd {
            TestRoot::Corpus {
                cmd:
                    CorpusCommand::LicenseCheck {
                        dataset,
                        license,
                        notes,
                        allow_share_alike,
                        allow_non_commercial,
                        rag_only,
                        json,
                    },
            } => {
                assert_eq!(dataset, "typhoon-ocr");
                assert_eq!(license, "Apache-2.0");
                assert!(notes.is_none());
                assert!(!allow_share_alike);
                assert!(!allow_non_commercial);
                assert!(rag_only);
                assert!(json);
            }
            other => panic!("unexpected parsed corpus license-check: {other:?}"),
        }

        let parsed_plan = TestCli::try_parse_from([
            "panyaforge",
            "corpus",
            "plan",
            "thai-ocr",
            "--synth-count",
            "500",
            "--yes",
        ])
        .unwrap();
        match parsed_plan.cmd {
            TestRoot::Corpus {
                cmd:
                    CorpusCommand::Plan {
                        action,
                        staging_dir,
                        synth_count,
                        rows_per_dataset,
                        yes,
                        json,
                    },
            } => {
                assert_eq!(action, "thai-ocr");
                assert!(staging_dir.is_none());
                assert_eq!(synth_count, Some(500));
                assert!(rows_per_dataset.is_none());
                assert!(yes);
                assert!(!json);
            }
            other => panic!("unexpected parsed corpus plan: {other:?}"),
        }

        let parsed_ocr =
            TestCli::try_parse_from(["panyaforge", "corpus", "import-ocr", "/tmp/ocr_staging"])
                .unwrap();
        match parsed_ocr.cmd {
            TestRoot::Corpus {
                cmd:
                    CorpusCommand::ImportOcr {
                        staging_dir,
                        max_rows,
                        json,
                    },
            } => {
                assert_eq!(staging_dir, "/tmp/ocr_staging");
                assert_eq!(max_rows, 5000);
                assert!(!json);
            }
            other => panic!("unexpected parsed corpus import-ocr: {other:?}"),
        }
    }

    #[test]
    fn test_run_brain_start_command() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "Always run clippy with -D warnings before merging Rust changes."
                    .to_string(),
                title: Some("Zero Clippy Warnings".to_string()),
                kind: "decision".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["standing_rule".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.95),
                pin: true,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Remember {
                content: "When tuning BM25F weights, verify Thai tokenization with unit tests."
                    .to_string(),
                title: Some("BM25F Tuning Lesson".to_string()),
                kind: "procedural".to_string(),
                namespace: "engineering".to_string(),
                tags: vec!["lesson".to_string()],
                agent: Some("claude".to_string()),
                importance: Some(0.85),
                pin: false,
                ttl_days: None,
                json: false,
            },
        )
        .unwrap();

        // Standard markdown output
        run_brain_command(
            &paths,
            BrainCommand::Start {
                task: Some("tune BM25F Thai tokenizer".to_string()),
                scope: Some("engineering".to_string()),
                lang: Some("en".to_string()),
                max_rules: Some(5),
                compact_tokens: None,
                json: false,
            },
        )
        .unwrap();

        // Compact system prompt in text and JSON modes + Thai rendering
        run_brain_command(
            &paths,
            BrainCommand::Start {
                task: Some("ปรับแต่ง BM25F ภาษาไทย".to_string()),
                scope: Some("engineering".to_string()),
                lang: Some("th".to_string()),
                max_rules: Some(5),
                compact_tokens: Some(300),
                json: false,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Start {
                task: Some("tune BM25F".to_string()),
                scope: Some("engineering".to_string()),
                lang: None,
                max_rules: None,
                compact_tokens: Some(400),
                json: true,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Start {
                task: None,
                scope: None,
                lang: None,
                max_rules: None,
                compact_tokens: None,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_run_brain_learn_and_review_commands() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();

        let claude_dir = paths.sessions.join("claude");
        fs::create_dir_all(&claude_dir).unwrap();
        let session_file = claude_dir.join("sess_learn.jsonl");
        let lines = [
            json!({
                "source": "claude",
                "session": "sess_learn",
                "role": "assistant",
                "text": "I pushed straight to main without running tests.",
                "ts": "2026-12-26T01:00:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude",
                "session": "sess_learn",
                "role": "user",
                "text": "No, never push straight to main; always run clippy first.",
                "ts": "2026-12-26T01:01:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude",
                "session": "sess_learn",
                "role": "assistant",
                "text": "I used unwrap on the JSON parser.",
                "ts": "2026-12-26T01:02:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude",
                "session": "sess_learn",
                "role": "user",
                "text": "Wrong, next time handle malformed JSON cleanly without panicking.",
                "ts": "2026-12-26T01:03:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude",
                "session": "sess_learn",
                "role": "assistant",
                "text": "I hardcoded the timeout to 1 second.",
                "ts": "2026-12-26T01:04:00Z",
                "cwd": "/tmp/panyaforge"
            }),
            json!({
                "source": "claude",
                "session": "sess_learn",
                "role": "user",
                "text": "Stop, instead of hardcoding 1s timeout use a configurable default.",
                "ts": "2026-12-26T01:05:00Z",
                "cwd": "/tmp/panyaforge"
            }),
        ];
        let payload = lines
            .iter()
            .map(|v| serde_json::to_string(v).unwrap())
            .collect::<Vec<_>>()
            .join("\n")
            + "\n";
        fs::write(&session_file, payload).unwrap();

        // Dry-run by default: must not create drafts on disk.
        run_brain_command(
            &paths,
            BrainCommand::Learn {
                limit: 20,
                commit: false,
                json: false,
            },
        )
        .unwrap();
        assert!(brain::learn::list_pending_drafts(&paths, None)
            .unwrap()
            .is_empty());

        run_brain_command(
            &paths,
            BrainCommand::Learn {
                limit: 20,
                commit: false,
                json: true,
            },
        )
        .unwrap();
        assert!(brain::learn::list_pending_drafts(&paths, None)
            .unwrap()
            .is_empty());

        // Commit writes pending drafts.
        run_brain_command(
            &paths,
            BrainCommand::Learn {
                limit: 20,
                commit: true,
                json: true,
            },
        )
        .unwrap();
        let drafts = brain::learn::list_pending_drafts(&paths, None).unwrap();
        assert_eq!(drafts.len(), 3);

        // Review list (text + json)
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "list".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "list".to_string(),
                id: None,
                scope: Some(drafts[0].scope.clone()),
                title: None,
                content: None,
                thai: false,
                json: true,
            },
        )
        .unwrap();

        // Review export (English + Thai + JSON)
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "export".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "export".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: true,
                json: true,
            },
        )
        .unwrap();

        // Approve first draft with optional edited title
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "approve".to_string(),
                id: Some(drafts[0].id.clone()),
                scope: None,
                title: Some("Always Run Clippy".to_string()),
                content: None,
                thai: false,
                json: true,
            },
        )
        .unwrap();
        let memories = brain::load_all_memories(&paths).unwrap();
        assert_eq!(memories.len(), 1);
        assert_eq!(memories[0].title, "Always Run Clippy");

        // Reject second draft
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "reject".to_string(),
                id: Some(drafts[1].id.clone()),
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: false,
            },
        )
        .unwrap();
        assert_eq!(
            brain::learn::list_pending_drafts(&paths, None)
                .unwrap()
                .len(),
            1
        );

        // Clear remaining drafts
        run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "clear".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: true,
            },
        )
        .unwrap();
        assert!(brain::learn::list_pending_drafts(&paths, None)
            .unwrap()
            .is_empty());

        // Error paths: missing id on approve/reject and unsupported action
        assert!(run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "approve".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "reject".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Review {
                action: "unknown_action".to_string(),
                id: None,
                scope: None,
                title: None,
                content: None,
                thai: false,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_run_brain_verify_quote_command() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let verbatim_line = "PanyaForge stores all Second Brain data locally with zero cloud lock-in.";
        let note = seed_note(
            &notes_dir,
            "privacy.md",
            &format!("# Privacy Guarantee\n\n{verbatim_line}\n"),
        );

        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note.clone()],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        let mut metadata = std::collections::BTreeMap::new();
        metadata.insert("quote".to_string(), verbatim_line.to_string());
        let saved = brain::remember(
            &paths,
            RememberRequest {
                content: "Second Brain stays 100% local.".to_string(),
                title: Some("Local-First Storage".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                source_ref: Some(note.clone()),
                metadata,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Direct quote verification
        run_brain_command(
            &paths,
            BrainCommand::VerifyQuote {
                memory_id: None,
                quote: Some(verbatim_line.to_string()),
                source: Some(note),
                audit_all: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::VerifyQuote {
                memory_id: None,
                quote: Some(verbatim_line.to_string()),
                source: None,
                audit_all: false,
                json: true,
            },
        )
        .unwrap();

        // Memory ID quote verification
        run_brain_command(
            &paths,
            BrainCommand::VerifyQuote {
                memory_id: Some(saved.id),
                quote: None,
                source: None,
                audit_all: false,
                json: true,
            },
        )
        .unwrap();

        // Audit all memory quotes
        run_brain_command(
            &paths,
            BrainCommand::VerifyQuote {
                memory_id: None,
                quote: None,
                source: None,
                audit_all: true,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::VerifyQuote {
                memory_id: None,
                quote: None,
                source: None,
                audit_all: true,
                json: true,
            },
        )
        .unwrap();

        // Error when none of --audit-all, --memory-id, or --quote are specified
        assert!(run_brain_command(
            &paths,
            BrainCommand::VerifyQuote {
                memory_id: None,
                quote: None,
                source: None,
                audit_all: false,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_run_brain_exclude_command() {
        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let secret_dir = dir.path().join("secret_notes");
        fs::create_dir_all(&secret_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let secret_note = seed_note(
            &secret_dir,
            "confidential.md",
            "# Confidential\n\nInternal roadmap details to exclude.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![secret_note],
                namespace: "default".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: false,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();
        assert!(!brain::load_documents(&paths).unwrap().is_empty());

        // List empty
        run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: None,
                remove: false,
                purge: false,
                json: false,
            },
        )
        .unwrap();

        let secret_dir_str = secret_dir.to_string_lossy().into_owned();

        // Add excluded folder
        run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: Some(secret_dir_str.clone()),
                remove: false,
                purge: false,
                json: true,
            },
        )
        .unwrap();
        assert_eq!(
            brain::exclude::list_excluded_folders(&paths).unwrap().len(),
            1
        );

        // List non-empty
        run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: None,
                remove: false,
                purge: false,
                json: true,
            },
        )
        .unwrap();

        // Deep purge everywhere
        run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: Some(secret_dir_str.clone()),
                remove: false,
                purge: true,
                json: false,
            },
        )
        .unwrap();
        assert!(brain::load_documents(&paths).unwrap().is_empty());

        // Remove excluded folder
        run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: Some(secret_dir_str.clone()),
                remove: true,
                purge: false,
                json: true,
            },
        )
        .unwrap();
        assert!(brain::exclude::list_excluded_folders(&paths)
            .unwrap()
            .is_empty());

        // Error paths
        assert!(run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: Some(secret_dir_str),
                remove: true,
                purge: true,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Exclude {
                folder: None,
                remove: true,
                purge: false,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_run_brain_token_command() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // List empty
        run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "list".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: None,
                json: false,
            },
        )
        .unwrap();

        // Create read-only scoped token
        run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "create".to_string(),
                label: Some("team-reader".to_string()),
                scope: vec!["engineering".to_string()],
                read_write: false,
                ttl_days: Some(14),
                id: None,
                json: true,
            },
        )
        .unwrap();

        let tokens = brain::tokens::list_guest_tokens(&paths).unwrap();
        assert_eq!(tokens.len(), 1);
        assert_eq!(tokens[0].label, "team-reader");
        assert!(!tokens[0].revoked);
        let first_id = tokens[0].id.clone();

        // List populated (text + json)
        run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "list".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: None,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "list".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: None,
                json: true,
            },
        )
        .unwrap();

        // Rotate by ID
        run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "rotate".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: Some(first_id),
                json: false,
            },
        )
        .unwrap();

        let after_rotate = brain::tokens::list_guest_tokens(&paths).unwrap();
        assert_eq!(after_rotate.len(), 2);
        let active_id = after_rotate
            .iter()
            .find(|t| !t.revoked)
            .expect("rotated active token")
            .id
            .clone();

        // Revoke rotated token by ID
        run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "revoke".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: Some(active_id),
                json: true,
            },
        )
        .unwrap();

        let after_revoke = brain::tokens::list_guest_tokens(&paths).unwrap();
        assert!(after_revoke.iter().all(|t| t.revoked));

        // Error paths
        assert!(run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "create".to_string(),
                label: None,
                scope: vec!["default".to_string()],
                read_write: false,
                ttl_days: None,
                id: None,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "revoke".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: None,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Token {
                action: "bogus".to_string(),
                label: None,
                scope: Vec::new(),
                read_write: false,
                ttl_days: None,
                id: None,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_run_brain_ingest_noseknows_command() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let nk_home = dir.path().join("noseknows_home");
        let nk_notes = nk_home.join("brain").join("notes").join("engineering");
        fs::create_dir_all(&nk_notes).unwrap();

        fs::write(
            nk_notes.join("rust_rule.md"),
            "---\nkind: rule\nsource: claude\nquote: Always run clippy before PR\n---\n# Rust Policy\n\nAlways run clippy before PR. Contact dev@example.com for help.\n",
        )
        .unwrap();

        let nk_home_str = nk_home.to_string_lossy().into_owned();
        run_brain_command(
            &paths,
            BrainCommand::IngestNoseknows {
                path: Some(nk_home_str.clone()),
                no_redact: false,
                json: false,
            },
        )
        .unwrap();

        let docs = brain::load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].namespace, "engineering");

        // Re-run in JSON mode with no_redact=true
        run_brain_command(
            &paths,
            BrainCommand::IngestNoseknows {
                path: Some(nk_home_str),
                no_redact: true,
                json: true,
            },
        )
        .unwrap();

        // Missing directory fails cleanly
        let missing = dir.path().join("does_not_exist").to_string_lossy().into_owned();
        assert!(run_brain_command(
            &paths,
            BrainCommand::IngestNoseknows {
                path: Some(missing),
                no_redact: false,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_run_brain_export_noseknows_command() {
        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "export-noseknows",
            "--out-dir",
            "/tmp/nk-export",
            "--scope",
            "engineering",
            "--include-docs",
            "--no-redact",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::ExportNoseknows {
                        out_dir,
                        scope,
                        include_docs,
                        no_redact,
                        json,
                    },
            } => {
                assert_eq!(out_dir, "/tmp/nk-export");
                assert_eq!(scope.as_deref(), Some("engineering"));
                assert!(include_docs);
                assert!(no_redact);
                assert!(json);
            }
            other => panic!("unexpected parsed brain export-noseknows: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "export-noseknows",
            "--out-dir",
            "/tmp/nk-default",
        ])
        .unwrap();
        match parsed_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::ExportNoseknows {
                        out_dir,
                        scope,
                        include_docs,
                        no_redact,
                        json,
                    },
            } => {
                assert_eq!(out_dir, "/tmp/nk-default");
                assert!(scope.is_none());
                assert!(!include_docs);
                assert!(!no_redact);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain export-noseknows defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "Always run clippy before merging Rust changes.".to_string(),
                title: Some("Clippy Policy".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("engineering".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let export_dir = dir.path().join("nk_export");
        let export_dir_str = export_dir.to_string_lossy().into_owned();
        run_brain_command(
            &paths,
            BrainCommand::ExportNoseknows {
                out_dir: export_dir_str,
                scope: Some("engineering".to_string()),
                include_docs: false,
                no_redact: false,
                json: false,
            },
        )
        .unwrap();

        let notes_dir = export_dir.join("notes");
        assert!(
            notes_dir.is_dir(),
            "expected exported notes directory at {}",
            notes_dir.display()
        );
        let mut stack = vec![notes_dir];
        let mut md_count = 0usize;
        while let Some(current) = stack.pop() {
            for entry in fs::read_dir(current).unwrap() {
                let path = entry.unwrap().path();
                if path.is_dir() {
                    stack.push(path);
                } else if path
                    .extension()
                    .and_then(|e| e.to_str())
                    .is_some_and(|e| e.eq_ignore_ascii_case("md"))
                {
                    md_count += 1;
                }
            }
        }
        assert!(md_count >= 1, "expected at least one exported markdown note");

        let export_dir_json = dir.path().join("nk_export_json");
        run_brain_command(
            &paths,
            BrainCommand::ExportNoseknows {
                out_dir: export_dir_json.to_string_lossy().into_owned(),
                scope: None,
                include_docs: true,
                no_redact: true,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_handle_corpus_overview_and_catalog_commands() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let empty_repo = dir.path().join("empty_repo");
        fs::create_dir_all(&empty_repo).unwrap();

        // Empty repo degrades gracefully in both text and JSON modes
        handle_corpus_command(
            &paths,
            CorpusCommand::Overview {
                dir: Some(empty_repo.to_string_lossy().into_owned()),
                json: false,
            },
        )
        .unwrap();
        handle_corpus_command(
            &paths,
            CorpusCommand::Overview {
                dir: Some(empty_repo.to_string_lossy().into_owned()),
                json: true,
            },
        )
        .unwrap();

        // Populated repo + catalog
        let repo_dir = dir.path().join("corpus_repo");
        let catalog_dir = repo_dir.join("catalog");
        fs::create_dir_all(&catalog_dir).unwrap();
        fs::write(
            catalog_dir.join("STATS.json"),
            r#"{"updated_at":"2026-12-26T00:00:00Z","total_unique_indexed":2}"#,
        )
        .unwrap();
        fs::write(
            catalog_dir.join("RECENT_APPROVED.jsonl"),
            concat!(
                r#"{"id":"ds-1","name":"Thai OCR Invoices","category":"thai_ocr","license":"Apache-2.0","license_tier":"free_commercial","quality_score":0.94,"url":"https://example.org/thai-ocr"}"#,
                "\n",
                r#"{"id":"ds-2","name":"Rust Code SFT","category":"coding","license":"MIT","license_tier":"free_commercial","quality_score":0.82}"#,
                "\n"
            ),
        )
        .unwrap();

        let repo_str = repo_dir.to_string_lossy().into_owned();
        handle_corpus_command(
            &paths,
            CorpusCommand::Overview {
                dir: Some(repo_str.clone()),
                json: false,
            },
        )
        .unwrap();

        handle_corpus_command(
            &paths,
            CorpusCommand::Catalog {
                query: Some("Thai".to_string()),
                category: Some("thai_ocr".to_string()),
                license_tier: Some("free_commercial".to_string()),
                min_quality: Some(0.9),
                limit: 10,
                dir: Some(repo_str.clone()),
                json: false,
            },
        )
        .unwrap();

        handle_corpus_command(
            &paths,
            CorpusCommand::Catalog {
                query: None,
                category: None,
                license_tier: None,
                min_quality: None,
                limit: 25,
                dir: Some(repo_str),
                json: true,
            },
        )
        .unwrap();

        // Non-existent explicit dir degrades cleanly
        handle_corpus_command(
            &paths,
            CorpusCommand::Catalog {
                query: None,
                category: None,
                license_tier: None,
                min_quality: None,
                limit: 25,
                dir: Some(dir.path().join("missing_cat").to_string_lossy().into_owned()),
                json: false,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_handle_corpus_license_check_command() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Permissive Apache-2.0
        handle_corpus_command(
            &paths,
            CorpusCommand::LicenseCheck {
                dataset: "scb10x/typhoon-ocr".to_string(),
                license: "Apache-2.0".to_string(),
                notes: None,
                allow_share_alike: false,
                allow_non_commercial: false,
                rag_only: false,
                json: false,
            },
        )
        .unwrap();

        // ShareAlike with allow_share_alike + JSON
        handle_corpus_command(
            &paths,
            CorpusCommand::LicenseCheck {
                dataset: "wiki-th".to_string(),
                license: "CC-BY-SA-4.0".to_string(),
                notes: None,
                allow_share_alike: true,
                allow_non_commercial: false,
                rag_only: false,
                json: true,
            },
        )
        .unwrap();

        // NonCommercial + rag_only
        handle_corpus_command(
            &paths,
            CorpusCommand::LicenseCheck {
                dataset: "research-corpus".to_string(),
                license: "CC-BY-NC-4.0".to_string(),
                notes: Some("academic research only".to_string()),
                allow_share_alike: false,
                allow_non_commercial: true,
                rag_only: true,
                json: false,
            },
        )
        .unwrap();

        // Quarantined GPT-4 distillation taint
        handle_corpus_command(
            &paths,
            CorpusCommand::LicenseCheck {
                dataset: "tainted-ds".to_string(),
                license: "MIT".to_string(),
                notes: Some("Generated via GPT-4 API outputs".to_string()),
                allow_share_alike: true,
                allow_non_commercial: true,
                rag_only: false,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_handle_corpus_plan_and_import_ocr_commands() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let staging_dir = dir.path().join("ocr_staging");
        fs::create_dir_all(&staging_dir).unwrap();
        let staging_str = staging_dir.to_string_lossy().into_owned();

        // Plan: outbound network action dry-run (yes=false) and armed (yes=true)
        handle_corpus_command(
            &paths,
            CorpusCommand::Plan {
                action: "thai-ocr".to_string(),
                staging_dir: Some(staging_str.clone()),
                synth_count: Some(250),
                rows_per_dataset: None,
                yes: false,
                json: false,
            },
        )
        .unwrap();
        handle_corpus_command(
            &paths,
            CorpusCommand::Plan {
                action: "harvest".to_string(),
                staging_dir: Some(staging_str.clone()),
                synth_count: None,
                rows_per_dataset: Some(100),
                yes: true,
                json: true,
            },
        )
        .unwrap();

        // Plan: local offline action
        handle_corpus_command(
            &paths,
            CorpusCommand::Plan {
                action: "distillation".to_string(),
                staging_dir: None,
                synth_count: None,
                rows_per_dataset: None,
                yes: false,
                json: false,
            },
        )
        .unwrap();

        // Plan: unsupported action errors cleanly
        assert!(handle_corpus_command(
            &paths,
            CorpusCommand::Plan {
                action: "invalid_action".to_string(),
                staging_dir: None,
                synth_count: None,
                rows_per_dataset: None,
                yes: false,
                json: false,
            },
        )
        .is_err());

        // ImportOcr: seed valid staged JSONL manifests and import into store
        fs::write(
            staging_dir.join("thai_ocr.jsonl"),
            concat!(
                r#"{"image":"images/doc_001.png","text":"ใบเสร็จรับเงิน 1,250 บาท","split":"train","source":"cc0_synth"}"#,
                "\n",
                r#"{"image":"images/doc_002.png","text":"สำนักงานใหญ่ กรุงเทพมหานคร","split":"val","source":"cc0_synth"}"#,
                "\n",
                r#"{"image":"images/doc_003.png","text":"ทดสอบความแม่นยำ OCR","split":"test","source":"eval_holdout"}"#,
                "\n"
            ),
        )
        .unwrap();

        handle_corpus_command(
            &paths,
            CorpusCommand::ImportOcr {
                staging_dir: staging_str.clone(),
                max_rows: 5000,
                json: false,
            },
        )
        .unwrap();
        assert!(paths.ocr.join("ocr_forge_imported.jsonl").is_file());

        handle_corpus_command(
            &paths,
            CorpusCommand::ImportOcr {
                staging_dir: staging_str,
                max_rows: 100,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_brain_watch_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "watch",
            "--path",
            "/tmp/vault-a",
            "--path",
            "/tmp/vault-b",
            "--namespace",
            "engineering",
            "--once",
            "--interval-secs",
            "10",
            "--max-ticks",
            "1",
            "--save",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Watch {
                        paths,
                        namespace,
                        once,
                        interval_secs,
                        max_ticks,
                        save,
                        json,
                    },
            } => {
                assert_eq!(paths, vec!["/tmp/vault-a", "/tmp/vault-b"]);
                assert_eq!(namespace, "engineering");
                assert!(once);
                assert_eq!(interval_secs, 10);
                assert_eq!(max_ticks, Some(1));
                assert!(save);
                assert!(json);
            }
            other => panic!("unexpected parsed brain watch: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "brain", "watch"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Watch {
                        paths,
                        namespace,
                        once,
                        interval_secs,
                        max_ticks,
                        save,
                        json,
                    },
            } => {
                assert!(paths.is_empty());
                assert_eq!(namespace, "default");
                assert!(!once);
                assert_eq!(interval_secs, 5);
                assert!(max_ticks.is_none());
                assert!(!save);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain watch defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let vault_dir = dir.path().join("vault");
        fs::create_dir_all(&vault_dir).unwrap();
        seed_note(
            &vault_dir,
            "watcher_note.md",
            "# Live Watcher\n\nIncremental sync keeps Second Brain fresh.\n",
        );

        // Fresh store with no paths and no saved config errors cleanly
        assert!(run_brain_command(
            &paths,
            BrainCommand::Watch {
                paths: Vec::new(),
                namespace: "default".to_string(),
                once: true,
                interval_secs: 5,
                max_ticks: None,
                save: false,
                json: false,
            },
        )
        .is_err());

        // First run with explicit path + --save persists config and ingests the note
        let vault_str = vault_dir.to_string_lossy().into_owned();
        run_brain_command(
            &paths,
            BrainCommand::Watch {
                paths: vec![vault_str.clone()],
                namespace: "proj".to_string(),
                once: true,
                interval_secs: 10,
                max_ticks: None,
                save: true,
                json: false,
            },
        )
        .unwrap();

        assert!(brain::watch_config_path(&paths).is_file());
        let saved = brain::load_watch_config(&paths).unwrap();
        assert_eq!(saved.paths, vec![vault_str]);
        assert_eq!(saved.namespace, "proj");
        assert_eq!(saved.interval_secs, 10);
        assert!(
            !brain::load_documents(&paths).unwrap().is_empty(),
            "expected watched note to be ingested into Second Brain documents"
        );

        // Subsequent run omitting --path uses saved watch config and succeeds in JSON mode
        run_brain_command(
            &paths,
            BrainCommand::Watch {
                paths: Vec::new(),
                namespace: "default".to_string(),
                once: false,
                interval_secs: 5,
                max_ticks: Some(1),
                save: false,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_brain_blackboard_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "blackboard",
            "--action",
            "post",
            "--scope",
            "proj",
            "--agent",
            "codex",
            "--kind",
            "warning",
            "--title",
            "Migration lock",
            "--content",
            "Do not edit schema.sql until worker finishes.",
            "--id",
            "bb-123",
            "--ttl-minutes",
            "120",
            "--include-resolved",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Blackboard {
                        action,
                        scope,
                        agent,
                        kind,
                        title,
                        content,
                        id,
                        ttl_minutes,
                        include_resolved,
                        json,
                    },
            } => {
                assert_eq!(action, "post");
                assert_eq!(scope.as_deref(), Some("proj"));
                assert_eq!(agent.as_deref(), Some("codex"));
                assert_eq!(kind.as_deref(), Some("warning"));
                assert_eq!(title.as_deref(), Some("Migration lock"));
                assert_eq!(
                    content.as_deref(),
                    Some("Do not edit schema.sql until worker finishes.")
                );
                assert_eq!(id.as_deref(), Some("bb-123"));
                assert_eq!(ttl_minutes, Some(120));
                assert!(include_resolved);
                assert!(json);
            }
            other => panic!("unexpected parsed brain blackboard: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "brain", "blackboard"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Blackboard {
                        action,
                        scope,
                        agent,
                        kind,
                        title,
                        content,
                        id,
                        ttl_minutes,
                        include_resolved,
                        json,
                    },
            } => {
                assert_eq!(action, "list");
                assert!(scope.is_none());
                assert!(agent.is_none());
                assert!(kind.is_none());
                assert!(title.is_none());
                assert!(content.is_none());
                assert!(id.is_none());
                assert!(ttl_minutes.is_none());
                assert!(!include_resolved);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain blackboard defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Post entry
        run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "post".to_string(),
                scope: Some("proj".to_string()),
                agent: Some("codex".to_string()),
                kind: Some("finding".to_string()),
                title: Some("DB pooling".to_string()),
                content: Some("Use max_connections=16".to_string()),
                id: None,
                ttl_minutes: Some(180),
                include_resolved: false,
                json: false,
            },
        )
        .unwrap();

        let listed = brain::list_blackboard(&paths, Some("proj"), false, 20).unwrap();
        assert_eq!(listed.len(), 1);
        let entry_id = listed[0].id.clone();
        assert_eq!(listed[0].scope, "proj");
        assert_eq!(listed[0].agent, "codex");
        assert_eq!(listed[0].kind, brain::BlackboardKind::Finding);

        // List (text and json)
        run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "list".to_string(),
                scope: Some("proj".to_string()),
                agent: None,
                kind: None,
                title: None,
                content: None,
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "list".to_string(),
                scope: Some("proj".to_string()),
                agent: None,
                kind: None,
                title: None,
                content: None,
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: true,
            },
        )
        .unwrap();

        // Resolve entry
        run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "resolve".to_string(),
                scope: None,
                agent: Some("claude".to_string()),
                kind: None,
                title: None,
                content: None,
                id: Some(entry_id.clone()),
                ttl_minutes: None,
                include_resolved: false,
                json: true,
            },
        )
        .unwrap();

        assert!(brain::list_blackboard(&paths, Some("proj"), false, 20)
            .unwrap()
            .is_empty());
        let with_resolved = brain::list_blackboard(&paths, Some("proj"), true, 20).unwrap();
        assert_eq!(with_resolved.len(), 1);
        assert_eq!(with_resolved[0].id, entry_id);
        assert!(with_resolved[0].resolved);
        assert_eq!(with_resolved[0].resolved_by.as_deref(), Some("claude"));

        // Prune (text & json)
        run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "prune".to_string(),
                scope: None,
                agent: None,
                kind: None,
                title: None,
                content: None,
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "prune".to_string(),
                scope: None,
                agent: None,
                kind: None,
                title: None,
                content: None,
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: true,
            },
        )
        .unwrap();

        // Validation errors on missing args / unsupported action
        assert!(run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "post".to_string(),
                scope: None,
                agent: None,
                kind: None,
                title: None,
                content: Some("missing title".to_string()),
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "resolve".to_string(),
                scope: None,
                agent: None,
                kind: None,
                title: None,
                content: None,
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &paths,
            BrainCommand::Blackboard {
                action: "invalid_action".to_string(),
                scope: None,
                agent: None,
                kind: None,
                title: None,
                content: None,
                id: None,
                ttl_minutes: None,
                include_resolved: false,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_graph_patch_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "patch",
            "--doc",
            "doc-1",
            "--doc",
            "doc-2",
            "--removed",
            "doc-old",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Patch {
                        doc_ids,
                        removed_ids,
                        json,
                    },
            } => {
                assert_eq!(doc_ids, vec!["doc-1", "doc-2"]);
                assert_eq!(removed_ids, vec!["doc-old"]);
                assert!(json);
            }
            other => panic!("unexpected parsed graph patch: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "graph", "patch"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Patch {
                        doc_ids,
                        removed_ids,
                        json,
                    },
            } => {
                assert!(doc_ids.is_empty());
                assert!(removed_ids.is_empty());
                assert!(!json);
            }
            other => panic!("unexpected parsed graph patch defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "PanyaForge uses Rust and Tokio for GraphRAG.".to_string(),
                title: Some("GraphRAG Stack".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("engineering".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "Legacy Python indexing script is deprecated.".to_string(),
                title: Some("Legacy Indexer".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("engineering".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        brain::ingest_brain(&paths, &BrainIngestConfig::default()).unwrap();
        run_graph_command(&paths, GraphCommand::Build { json: false }).unwrap();
        let docs = brain::load_documents(&paths).unwrap();
        assert!(docs.len() >= 2);
        let changed_id = docs[0].id.clone();
        let removed_id = docs[1].id.clone();

        run_graph_command(
            &paths,
            GraphCommand::Patch {
                doc_ids: vec![changed_id.clone()],
                removed_ids: vec![removed_id],
                json: false,
            },
        )
        .unwrap();
        assert!(graphrag::graph::load_graph(&paths).unwrap().is_some());

        run_graph_command(
            &paths,
            GraphCommand::Patch {
                doc_ids: vec![changed_id],
                removed_ids: Vec::new(),
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_graph_time_travel_and_contradictions_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed_tt = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "time-travel",
            "Postgres migration",
            "--as-of",
            "2026-02-01",
            "--mode",
            "local",
            "--scope",
            "ops",
            "--top-k",
            "5",
            "--json",
        ])
        .unwrap();
        match parsed_tt.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::TimeTravel {
                        query,
                        as_of,
                        mode,
                        scope,
                        top_k,
                        json,
                    },
            } => {
                assert_eq!(query, "Postgres migration");
                assert_eq!(as_of.as_deref(), Some("2026-02-01"));
                assert_eq!(mode, "local");
                assert_eq!(scope.as_deref(), Some("ops"));
                assert_eq!(top_k, 5);
                assert!(json);
            }
            other => panic!("unexpected parsed graph time-travel: {other:?}"),
        }

        let parsed_tt_defaults =
            TestCli::try_parse_from(["panyaforge", "graph", "time-travel", "Rust"]).unwrap();
        match parsed_tt_defaults.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::TimeTravel {
                        query,
                        as_of,
                        mode,
                        scope,
                        top_k,
                        json,
                    },
            } => {
                assert_eq!(query, "Rust");
                assert!(as_of.is_none());
                assert_eq!(mode, "hybrid");
                assert!(scope.is_none());
                assert_eq!(top_k, 8);
                assert!(!json);
            }
            other => panic!("unexpected parsed graph time-travel defaults: {other:?}"),
        }

        let parsed_contra = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "contradictions",
            "--scope",
            "ops",
            "--json",
        ])
        .unwrap();
        match parsed_contra.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::Contradictions { scope, json },
            } => {
                assert_eq!(scope.as_deref(), Some("ops"));
                assert!(json);
            }
            other => panic!("unexpected parsed graph contradictions: {other:?}"),
        }

        let parsed_contra_defaults =
            TestCli::try_parse_from(["panyaforge", "graph", "contradictions"]).unwrap();
        match parsed_contra_defaults.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::Contradictions { scope, json },
            } => {
                assert!(scope.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed graph contradictions defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "PanyaForge uses SQLite for primary event storage.".to_string(),
                title: Some("Initial Storage".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("ops".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "PanyaForge migrated from SQLite and now uses Postgres for storage."
                    .to_string(),
                title: Some("Storage Migration".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("ops".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::ingest_brain(&paths, &BrainIngestConfig::default()).unwrap();
        run_graph_command(&paths, GraphCommand::Build { json: false }).unwrap();

        run_graph_command(
            &paths,
            GraphCommand::TimeTravel {
                query: "Postgres".to_string(),
                as_of: None,
                mode: "hybrid".to_string(),
                scope: Some("ops".to_string()),
                top_k: 5,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::TimeTravel {
                query: "Postgres".to_string(),
                as_of: Some("2099-12-31".to_string()),
                mode: "local".to_string(),
                scope: Some("ops".to_string()),
                top_k: 5,
                json: true,
            },
        )
        .unwrap();
        assert!(run_graph_command(
            &paths,
            GraphCommand::TimeTravel {
                query: "Postgres".to_string(),
                as_of: Some("not-a-valid-date".to_string()),
                mode: "hybrid".to_string(),
                scope: None,
                top_k: 5,
                json: false,
            },
        )
        .is_err());

        run_graph_command(
            &paths,
            GraphCommand::Contradictions {
                scope: None,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::Contradictions {
                scope: Some("ops".to_string()),
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_brain_consolidate_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "consolidate",
            "--scope",
            "ops",
            "--commit",
            "--supersede-fragments",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Consolidate {
                        scope,
                        commit,
                        supersede_fragments,
                        json,
                    },
            } => {
                assert_eq!(scope.as_deref(), Some("ops"));
                assert!(commit);
                assert!(supersede_fragments);
                assert!(json);
            }
            other => panic!("unexpected parsed brain consolidate: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "brain", "consolidate"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Consolidate {
                        scope,
                        commit,
                        supersede_fragments,
                        json,
                    },
            } => {
                assert!(scope.is_none());
                assert!(!commit);
                assert!(!supersede_fragments);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain consolidate defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "Fixed Postgres connection pool timeout on replica failover by enabling pool health checks and retry backoff."
                    .to_string(),
                title: Some("Postgres Pool Failover Timeout".to_string()),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("ops".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "Postgres connection pool timeout during replica failover resolved with pool health checks and retry backoff."
                    .to_string(),
                title: Some("Postgres Pool Failover Retry".to_string()),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("ops".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Consolidate {
                scope: Some("ops".to_string()),
                commit: false,
                supersede_fragments: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Consolidate {
                scope: Some("ops".to_string()),
                commit: false,
                supersede_fragments: false,
                json: true,
            },
        )
        .unwrap();
        let before_commit = brain::list_active_memories(&paths, Some("ops")).unwrap();
        assert_eq!(before_commit.len(), 2);

        run_brain_command(
            &paths,
            BrainCommand::Consolidate {
                scope: Some("ops".to_string()),
                commit: true,
                supersede_fragments: false,
                json: true,
            },
        )
        .unwrap();
        let after_commit = brain::list_active_memories(&paths, Some("ops")).unwrap();
        assert!(after_commit.len() >= 3);
    }

    #[test]
    fn test_brain_skills_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "skills",
            "--scope",
            "ops",
            "--save",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Skills { scope, save, json },
            } => {
                assert_eq!(scope.as_deref(), Some("ops"));
                assert!(save);
                assert!(json);
            }
            other => panic!("unexpected parsed brain skills: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from(["panyaforge", "brain", "skills"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Skills { scope, save, json },
            } => {
                assert!(scope.is_none());
                assert!(!save);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain skills defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "Step 1: Verify Postgres replica health checks before failover. Always enable connection retry backoff. Avoid skipping timeout alerts."
                    .to_string(),
                title: Some("Postgres Failover Runbook".to_string()),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("ops".to_string()),
                tags: vec!["postgres".to_string(), "failover".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "Fixed Postgres failover pool exhaustion by ensuring retry backoff and connection health checks. Never leave idle pool connections unchecked."
                    .to_string(),
                title: Some("Postgres Pool Failover Fix".to_string()),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("ops".to_string()),
                tags: vec!["postgres".to_string(), "failover".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Skills {
                scope: Some("ops".to_string()),
                save: false,
                json: false,
            },
        )
        .unwrap();
        assert!(!brain::skills_file_path(&paths).exists());

        run_brain_command(
            &paths,
            BrainCommand::Skills {
                scope: Some("ops".to_string()),
                save: true,
                json: true,
            },
        )
        .unwrap();
        assert!(brain::skills_file_path(&paths).exists());
        let saved = brain::load_mined_skills(&paths, None).unwrap();
        assert!(!saved.is_empty());

        run_brain_command(
            &paths,
            BrainCommand::Skills {
                scope: None,
                save: false,
                json: false,
            },
        )
        .unwrap();
    }

    #[tokio::test]
    async fn test_rag_agentic_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "agentic",
            "Compare BM25F and ColBERT MaxSim reranking",
            "--top-k",
            "4",
            "--max-hops",
            "3",
            "--namespace",
            "docs",
            "--budget",
            "1024",
            "--no-raptor",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Agentic {
                        query,
                        top_k,
                        max_hops,
                        namespace,
                        budget,
                        no_raptor,
                        json,
                    },
            } => {
                assert_eq!(query, "Compare BM25F and ColBERT MaxSim reranking");
                assert_eq!(top_k, 4);
                assert_eq!(max_hops, 3);
                assert_eq!(namespace.as_deref(), Some("docs"));
                assert_eq!(budget, 1024);
                assert!(no_raptor);
                assert!(json);
            }
            other => panic!("unexpected parsed rag agentic: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "rag", "agentic", "Hybrid RAG"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Agentic {
                        query,
                        top_k,
                        max_hops,
                        namespace,
                        budget,
                        no_raptor,
                        json,
                    },
            } => {
                assert_eq!(query, "Hybrid RAG");
                assert_eq!(top_k, 6);
                assert_eq!(max_hops, 2);
                assert!(namespace.is_none());
                assert_eq!(budget, 2048);
                assert!(!no_raptor);
                assert!(!json);
            }
            other => panic!("unexpected parsed rag agentic defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "agentic_rag.md",
            "# Agentic Retrieval\n\nBM25F lexical scoring bridges into ColBERT MaxSim reranking and RAPTOR summaries.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "docs".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Index {
                provider: Some("local_hash".to_string()),
                dim: Some(128),
                endpoint: None,
                model: None,
                api_key_env: None,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Agentic {
                query: "How does BM25F connect to MaxSim reranking?".to_string(),
                top_k: 4,
                max_hops: 2,
                namespace: Some("docs".to_string()),
                budget: 1024,
                no_raptor: false,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Agentic {
                query: "BM25F MaxSim".to_string(),
                top_k: 4,
                max_hops: 1,
                namespace: Some("docs".to_string()),
                budget: 512,
                no_raptor: true,
                json: true,
            },
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_rag_rerank_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "rerank",
            "MaxSim proximity scoring",
            "--top-k",
            "5",
            "--namespace",
            "docs",
            "--blend-alpha",
            "0.65",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Rerank {
                        query,
                        top_k,
                        namespace,
                        blend_alpha,
                        json,
                    },
            } => {
                assert_eq!(query, "MaxSim proximity scoring");
                assert_eq!(top_k, 5);
                assert_eq!(namespace.as_deref(), Some("docs"));
                assert!((blend_alpha - 0.65).abs() < 1e-9);
                assert!(json);
            }
            other => panic!("unexpected parsed rag rerank: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "rag", "rerank", "BM25F"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Rerank {
                        query,
                        top_k,
                        namespace,
                        blend_alpha,
                        json,
                    },
            } => {
                assert_eq!(query, "BM25F");
                assert_eq!(top_k, 8);
                assert!(namespace.is_none());
                assert!((blend_alpha - 0.45).abs() < 1e-9);
                assert!(!json);
            }
            other => panic!("unexpected parsed rag rerank defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "rerank_guide.md",
            "# ColBERT Late Interaction\n\nMaxSim token matching and proximity span scoring rerank Hybrid RAG candidates.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "docs".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Index {
                provider: Some("local_hash".to_string()),
                dim: Some(128),
                endpoint: None,
                model: None,
                api_key_env: None,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Rerank {
                query: "MaxSim proximity span".to_string(),
                top_k: 4,
                namespace: Some("docs".to_string()),
                blend_alpha: 0.5,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Rerank {
                query: "ColBERT late interaction".to_string(),
                top_k: 4,
                namespace: Some("docs".to_string()),
                blend_alpha: 0.45,
                json: true,
            },
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_rag_raptor_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed_build = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "raptor",
            "--action",
            "build",
            "--top-k",
            "4",
            "--namespace",
            "docs",
            "--json",
        ])
        .unwrap();
        match parsed_build.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Raptor {
                        action,
                        query,
                        top_k,
                        namespace,
                        json,
                    },
            } => {
                assert_eq!(action, "build");
                assert!(query.is_none());
                assert_eq!(top_k, 4);
                assert_eq!(namespace.as_deref(), Some("docs"));
                assert!(json);
            }
            other => panic!("unexpected parsed rag raptor build: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "raptor",
            "--query",
            "architecture overview",
        ])
        .unwrap();
        match parsed_defaults.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Raptor {
                        action,
                        query,
                        top_k,
                        namespace,
                        json,
                    },
            } => {
                assert_eq!(action, "query");
                assert_eq!(query.as_deref(), Some("architecture overview"));
                assert_eq!(top_k, 6);
                assert!(namespace.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed rag raptor defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "raptor_pyramid.md",
            "# RAPTOR Summary Pyramid\n\nHierarchical multi-resolution summaries group related chunks into level-1 and level-2 macro nodes.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "docs".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Raptor {
                action: "build".to_string(),
                query: None,
                top_k: 6,
                namespace: None,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Raptor {
                action: "build".to_string(),
                query: None,
                top_k: 6,
                namespace: None,
                json: true,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Raptor {
                action: "query".to_string(),
                query: Some("multi-resolution macro summary".to_string()),
                top_k: 4,
                namespace: Some("docs".to_string()),
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Raptor {
                action: "query".to_string(),
                query: Some("RAPTOR pyramid".to_string()),
                top_k: 4,
                namespace: Some("docs".to_string()),
                json: true,
            },
        )
        .await
        .unwrap();

        let missing_query_err = run_rag_command(
            &paths,
            RagCommand::Raptor {
                action: "query".to_string(),
                query: None,
                top_k: 4,
                namespace: None,
                json: false,
            },
        )
        .await;
        assert!(missing_query_err.is_err());

        let bad_action_err = run_rag_command(
            &paths,
            RagCommand::Raptor {
                action: "invalid".to_string(),
                query: None,
                top_k: 4,
                namespace: None,
                json: false,
            },
        )
        .await;
        assert!(bad_action_err.is_err());
    }

    #[test]
    fn test_graph_code_impact_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed_build = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "code-impact",
            "--action",
            "build",
            "--repo-dir",
            "/tmp/sample-repo",
            "--max-hops",
            "4",
            "--limit",
            "25",
            "--json",
        ])
        .unwrap();
        match parsed_build.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::CodeImpact {
                        action,
                        repo_dir,
                        target,
                        files,
                        to,
                        max_hops,
                        top_k,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(action, "build");
                assert_eq!(repo_dir.as_deref(), Some("/tmp/sample-repo"));
                assert!(target.is_none());
                assert!(files.is_none());
                assert!(to.is_none());
                assert_eq!(max_hops, 4);
                assert_eq!(top_k, 20);
                assert_eq!(limit, 25);
                assert!(json);
            }
            other => panic!("unexpected parsed graph code-impact build: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "code-impact",
            "--target",
            "src/util.rs",
        ])
        .unwrap();
        match parsed_defaults.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::CodeImpact {
                        action,
                        repo_dir,
                        target,
                        files,
                        to,
                        max_hops,
                        top_k,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(action, "blast-radius");
                assert!(repo_dir.is_none());
                assert_eq!(target.as_deref(), Some("src/util.rs"));
                assert!(files.is_none());
                assert!(to.is_none());
                assert_eq!(max_hops, 3);
                assert_eq!(top_k, 20);
                assert_eq!(limit, 50);
                assert!(!json);
            }
            other => panic!("unexpected parsed graph code-impact defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let repo_dir = dir.path().join("repo");
        let src_dir = repo_dir.join("src");
        fs::create_dir_all(&src_dir).unwrap();
        fs::write(
            src_dir.join("util.rs"),
            "pub fn helper() -> usize {\n    42\n}\n\npub fn unused_orphan() -> usize {\n    0\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "pub mod util;\nuse crate::util::helper;\n\npub fn entry() -> usize {\n    helper()\n}\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_dir);
        let repo_dir_str = repo_dir.to_string_lossy().into_owned();

        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "build".to_string(),
                repo_dir: Some(repo_dir_str.clone()),
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "build".to_string(),
                repo_dir: Some(repo_dir_str),
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: true,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "blast-radius".to_string(),
                repo_dir: None,
                target: Some("helper".to_string()),
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "blast-radius".to_string(),
                repo_dir: None,
                target: Some("src/util.rs".to_string()),
                files: None,
                to: None,
                max_hops: 2,
                top_k: 20,
                limit: 50,
                json: true,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "orphans".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 20,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "orphans".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 20,
                json: true,
            },
        )
        .unwrap();

        let missing_target_err = run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "blast-radius".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        );
        assert!(missing_target_err.is_err());

        let bad_action_err = run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "invalid".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        );
        assert!(bad_action_err.is_err());
    }

    #[test]
    fn test_graph_code_impact_hotspots_recommend_tests_and_trace() {
        TestCli::command().debug_assert();

        let parsed_hotspots = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "code-impact",
            "--action",
            "hotspots",
            "--top-k",
            "10",
            "--json",
        ])
        .unwrap();
        match parsed_hotspots.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::CodeImpact {
                        action,
                        top_k,
                        files,
                        to,
                        json,
                        ..
                    },
            } => {
                assert_eq!(action, "hotspots");
                assert_eq!(top_k, 10);
                assert!(files.is_none());
                assert!(to.is_none());
                assert!(json);
            }
            other => panic!("unexpected parsed graph code-impact hotspots: {other:?}"),
        }

        let parsed_recommend = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "code-impact",
            "--action",
            "recommend-tests",
            "--files",
            "src/util.rs,src/lib.rs",
            "--max-hops",
            "4",
        ])
        .unwrap();
        match parsed_recommend.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::CodeImpact {
                        action,
                        files,
                        max_hops,
                        json,
                        ..
                    },
            } => {
                assert_eq!(action, "recommend-tests");
                assert_eq!(files.as_deref(), Some("src/util.rs,src/lib.rs"));
                assert_eq!(max_hops, 4);
                assert!(!json);
            }
            other => panic!("unexpected parsed graph code-impact recommend-tests: {other:?}"),
        }

        let parsed_trace = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "code-impact",
            "--action",
            "trace",
            "--target",
            "src/lib.rs",
            "--to",
            "src/util.rs",
            "--max-hops",
            "5",
            "--json",
        ])
        .unwrap();
        match parsed_trace.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::CodeImpact {
                        action,
                        target,
                        to,
                        max_hops,
                        json,
                        ..
                    },
            } => {
                assert_eq!(action, "trace");
                assert_eq!(target.as_deref(), Some("src/lib.rs"));
                assert_eq!(to.as_deref(), Some("src/util.rs"));
                assert_eq!(max_hops, 5);
                assert!(json);
            }
            other => panic!("unexpected parsed graph code-impact trace: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let repo_dir = dir.path().join("repo");
        let src_dir = repo_dir.join("src");
        let tests_dir = repo_dir.join("tests");
        fs::create_dir_all(&src_dir).unwrap();
        fs::create_dir_all(&tests_dir).unwrap();
        fs::write(
            src_dir.join("util.rs"),
            "pub fn helper() -> usize {\n    42\n}\n",
        )
        .unwrap();
        fs::write(
            src_dir.join("lib.rs"),
            "pub mod util;\nuse crate::util::helper;\n\npub fn entry() -> usize {\n    helper()\n}\n",
        )
        .unwrap();
        fs::write(
            tests_dir.join("util_test.rs"),
            "use crate::lib::entry;\n\n#[test]\nfn test_entry() {\n    assert_eq!(entry(), 42);\n}\n",
        )
        .unwrap();

        let paths = StorePaths::from_root(store_dir);

        // Hotspots should succeed on an unbuilt store (empty default index).
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "hotspots".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 5,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        // Build index from the fixture repo.
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "build".to_string(),
                repo_dir: Some(repo_dir.to_string_lossy().into_owned()),
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        // Hotspots (text + JSON)
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "hotspots".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 10,
                limit: 50,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "hotspots".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: None,
                max_hops: 3,
                top_k: 10,
                limit: 50,
                json: true,
            },
        )
        .unwrap();

        // Recommend-tests via --files (text + JSON) and recommend_tests alias via --target fallback
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "recommend-tests".to_string(),
                repo_dir: None,
                target: None,
                files: Some("src/util.rs, src/lib.rs".to_string()),
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "recommend-tests".to_string(),
                repo_dir: None,
                target: None,
                files: Some("src/util.rs".to_string()),
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: true,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "recommend_tests".to_string(),
                repo_dir: None,
                target: Some("src/util.rs".to_string()),
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        let missing_files_err = run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "recommend-tests".to_string(),
                repo_dir: None,
                target: None,
                files: Some(" , ".to_string()),
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        );
        assert!(missing_files_err.is_err());

        // Trace (text + JSON) and required-arg validation
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "trace".to_string(),
                repo_dir: None,
                target: Some("src/lib.rs".to_string()),
                files: None,
                to: Some("src/util.rs".to_string()),
                max_hops: 4,
                top_k: 20,
                limit: 50,
                json: false,
            },
        )
        .unwrap();
        run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "trace".to_string(),
                repo_dir: None,
                target: Some("entry".to_string()),
                files: None,
                to: Some("helper".to_string()),
                max_hops: 4,
                top_k: 20,
                limit: 50,
                json: true,
            },
        )
        .unwrap();

        let trace_missing_from = run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "trace".to_string(),
                repo_dir: None,
                target: None,
                files: None,
                to: Some("src/util.rs".to_string()),
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        );
        assert!(trace_missing_from.is_err());

        let trace_missing_to = run_graph_command(
            &paths,
            GraphCommand::CodeImpact {
                action: "trace".to_string(),
                repo_dir: None,
                target: Some("src/lib.rs".to_string()),
                files: None,
                to: None,
                max_hops: 3,
                top_k: 20,
                limit: 50,
                json: false,
            },
        );
        assert!(trace_missing_to.is_err());
    }

    #[test]
    fn test_graph_why_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "why",
            "Rust",
            "--scope",
            "architecture",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::Why { topic, scope, json },
            } => {
                assert_eq!(topic, "Rust");
                assert_eq!(scope.as_deref(), Some("architecture"));
                assert!(json);
            }
            other => panic!("unexpected parsed graph why: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "graph", "why", "PostgreSQL"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::Why { topic, scope, json },
            } => {
                assert_eq!(topic, "PostgreSQL");
                assert!(scope.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed graph why defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "We chose Rust instead of Python for the indexing daemon because single-binary deployment and predictable latency outweighed rapid scripting."
                    .to_string(),
                title: Some("ADR-001: Choose Rust for Daemon".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("architecture".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::ingest_brain(&paths, &BrainIngestConfig::default()).unwrap();
        run_graph_command(&paths, GraphCommand::Build { json: false }).unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Why {
                topic: "Rust".to_string(),
                scope: Some("architecture".to_string()),
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Why {
                topic: "Rust".to_string(),
                scope: None,
                json: true,
            },
        )
        .unwrap();

        let empty_topic_err = run_graph_command(
            &paths,
            GraphCommand::Why {
                topic: "   ".to_string(),
                scope: None,
                json: false,
            },
        );
        assert!(empty_topic_err.is_err());
    }

    #[test]
    fn test_graph_decisions_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "decisions",
            "--scope",
            "architecture",
            "--limit",
            "15",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Decisions {
                        scope,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(scope.as_deref(), Some("architecture"));
                assert_eq!(limit, 15);
                assert!(json);
            }
            other => panic!("unexpected parsed graph decisions: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "graph", "decisions"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::Decisions {
                        scope,
                        limit,
                        json,
                    },
            } => {
                assert!(scope.is_none());
                assert_eq!(limit, 50);
                assert!(!json);
            }
            other => panic!("unexpected parsed graph decisions defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        run_graph_command(
            &paths,
            GraphCommand::Decisions {
                scope: None,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        brain::remember(
            &paths,
            RememberRequest {
                content: "ADR-001: Selected local JSONL storage over an external database because zero-config portability is required."
                    .to_string(),
                title: Some("ADR-001 Local Storage".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("architecture".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "ADR-002: Adopted Hybrid BM25 + Vector RRF retrieval over vector-only search because exact code identifiers require lexical precision."
                    .to_string(),
                title: Some("ADR-002 Hybrid Retrieval".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("architecture".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::ingest_brain(&paths, &BrainIngestConfig::default()).unwrap();
        run_graph_command(&paths, GraphCommand::Build { json: false }).unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Decisions {
                scope: Some("architecture".to_string()),
                limit: 10,
                json: false,
            },
        )
        .unwrap();

        run_graph_command(
            &paths,
            GraphCommand::Decisions {
                scope: None,
                limit: 50,
                json: true,
            },
        )
        .unwrap();
    }

    #[test]
    fn test_bridge_feedback_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "bridge", "feedback"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Feedback {
                        action,
                        query,
                        kind,
                        expected_answer,
                        bad_answer,
                        namespace,
                        correct_chunks,
                        wrong_chunks,
                        note,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(action, "list");
                assert!(query.is_none());
                assert!(kind.is_none());
                assert!(expected_answer.is_none());
                assert!(bad_answer.is_none());
                assert!(namespace.is_none());
                assert!(correct_chunks.is_none());
                assert!(wrong_chunks.is_none());
                assert!(note.is_none());
                assert_eq!(limit, 50);
                assert!(!json);
            }
            other => panic!("unexpected parsed bridge feedback defaults: {other:?}"),
        }

        let parsed_log = TestCli::try_parse_from([
            "panyaforge",
            "bridge",
            "feedback",
            "--action",
            "log",
            "--query",
            "how does rollback work?",
            "--kind",
            "wrong_citation",
            "--expected-answer",
            "Automatic rollback triggers when p99 > 250ms.",
            "--bad-answer",
            "Rollback is manual only.",
            "--namespace",
            "work",
            "--correct-chunks",
            "chunk-1, chunk-2",
            "--wrong-chunks",
            "chunk-9",
            "--note",
            "verified against runbook",
            "--limit",
            "25",
            "--json",
        ])
        .unwrap();
        match parsed_log.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Feedback {
                        action,
                        query,
                        kind,
                        expected_answer,
                        bad_answer,
                        namespace,
                        correct_chunks,
                        wrong_chunks,
                        note,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(action, "log");
                assert_eq!(query.as_deref(), Some("how does rollback work?"));
                assert_eq!(kind.as_deref(), Some("wrong_citation"));
                assert_eq!(
                    expected_answer.as_deref(),
                    Some("Automatic rollback triggers when p99 > 250ms.")
                );
                assert_eq!(bad_answer.as_deref(), Some("Rollback is manual only."));
                assert_eq!(namespace.as_deref(), Some("work"));
                assert_eq!(correct_chunks.as_deref(), Some("chunk-1, chunk-2"));
                assert_eq!(wrong_chunks.as_deref(), Some("chunk-9"));
                assert_eq!(note.as_deref(), Some("verified against runbook"));
                assert_eq!(limit, 25);
                assert!(json);
            }
            other => panic!("unexpected parsed bridge feedback log: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Listing empty feedback store succeeds in text and JSON modes.
        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "list".to_string(),
                query: None,
                kind: None,
                expected_answer: None,
                bad_answer: None,
                namespace: None,
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "list".to_string(),
                query: None,
                kind: None,
                expected_answer: None,
                bad_answer: None,
                namespace: None,
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: true,
            },
        )
        .unwrap();

        // Log default-kind (user_correction) event with comma-separated chunks.
        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "log".to_string(),
                query: Some("how does rollback work?".to_string()),
                kind: None,
                expected_answer: Some("Automatic rollback triggers on p99 > 250ms.".to_string()),
                bad_answer: Some("Rollback is manual.".to_string()),
                namespace: Some("work".to_string()),
                correct_chunks: Some("chunk-1, chunk-2 , ".to_string()),
                wrong_chunks: Some("chunk-9".to_string()),
                note: Some("from unit test".to_string()),
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        // Log explicit wrong_citation event in JSON mode.
        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "log".to_string(),
                query: Some("which port runs the canary health probe?".to_string()),
                kind: Some("wrong_citation".to_string()),
                expected_answer: Some("Port 8443 with TLS 1.3.".to_string()),
                bad_answer: None,
                namespace: Some("work".to_string()),
                correct_chunks: Some("chunk-3".to_string()),
                wrong_chunks: Some("chunk-8".to_string()),
                note: None,
                limit: 50,
                json: true,
            },
        )
        .unwrap();

        // Verify both events are persisted and unfiltered list returns all kinds.
        let all_work = bridge::list_retrieval_feedback(&paths, Some("work"), None, 50).unwrap();
        assert_eq!(all_work.len(), 2);
        assert!(all_work.iter().any(|ev| {
            matches!(ev.kind, bridge::FeedbackKind::UserCorrection)
                && ev.correct_chunk_ids == ["chunk-1", "chunk-2"]
                && ev.wrong_chunk_ids == ["chunk-9"]
        }));
        assert!(all_work
            .iter()
            .any(|ev| matches!(ev.kind, bridge::FeedbackKind::WrongCitation)));

        // List via CLI with and without kind filter.
        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "list".to_string(),
                query: None,
                kind: None,
                expected_answer: None,
                bad_answer: None,
                namespace: Some("work".to_string()),
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "list".to_string(),
                query: None,
                kind: Some("wrong_citation".to_string()),
                expected_answer: None,
                bad_answer: None,
                namespace: Some("work".to_string()),
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 10,
                json: true,
            },
        )
        .unwrap();

        // Missing query on log fails.
        assert!(run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "log".to_string(),
                query: None,
                kind: None,
                expected_answer: None,
                bad_answer: None,
                namespace: None,
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: false,
            },
        )
        .is_err());

        // Invalid kind fails.
        assert!(run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "log".to_string(),
                query: Some("test query".to_string()),
                kind: Some("not_a_real_kind".to_string()),
                expected_answer: None,
                bad_answer: None,
                namespace: None,
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: false,
            },
        )
        .is_err());

        // Unknown action fails.
        assert!(run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "delete".to_string(),
                query: None,
                kind: None,
                expected_answer: None,
                bad_answer: None,
                namespace: None,
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_bridge_flywheel_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "bridge", "flywheel"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Flywheel {
                        action,
                        namespace,
                        max_eval_cases,
                        dry_run,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(action, "run");
                assert!(namespace.is_none());
                assert_eq!(max_eval_cases, 16);
                assert!(!dry_run);
                assert_eq!(limit, 20);
                assert!(!json);
            }
            other => panic!("unexpected parsed bridge flywheel defaults: {other:?}"),
        }

        let parsed_mine = TestCli::try_parse_from([
            "panyaforge",
            "bridge",
            "flywheel",
            "--action",
            "mine",
            "--namespace",
            "work",
            "--max-eval-cases",
            "8",
            "--dry-run",
            "--limit",
            "5",
            "--json",
        ])
        .unwrap();
        match parsed_mine.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Flywheel {
                        action,
                        namespace,
                        max_eval_cases,
                        dry_run,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(action, "mine");
                assert_eq!(namespace.as_deref(), Some("work"));
                assert_eq!(max_eval_cases, 8);
                assert!(dry_run);
                assert_eq!(limit, 5);
                assert!(json);
            }
            other => panic!("unexpected parsed bridge flywheel mine: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "Canary deployments verify TLS 1.3 health probes on port 8443 before shifting production traffic."
                    .to_string(),
                title: Some("Canary Deployment Probe".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("work".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "Ed25519 service tokens rotate automatically every 24 hours via the vault daemon."
                    .to_string(),
                title: Some("Token Rotation Policy".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        brain::ingest_brain(&paths, &BrainIngestConfig::default()).unwrap();
        rag::index_brain(&paths).unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Feedback {
                action: "log".to_string(),
                query: Some("which port does the canary probe use?".to_string()),
                kind: Some("user_correction".to_string()),
                expected_answer: Some("Port 8443 with TLS 1.3.".to_string()),
                bad_answer: Some("Port 8080 over HTTP.".to_string()),
                namespace: Some("work".to_string()),
                correct_chunks: None,
                wrong_chunks: None,
                note: None,
                limit: 50,
                json: false,
            },
        )
        .unwrap();

        // Empty ledger listing succeeds in text and JSON modes.
        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "ledger".to_string(),
                namespace: None,
                max_eval_cases: 16,
                dry_run: false,
                limit: 20,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "ledger".to_string(),
                namespace: None,
                max_eval_cases: 16,
                dry_run: false,
                limit: 20,
                json: true,
            },
        )
        .unwrap();

        // Mine hard negatives in dry-run text and live JSON modes.
        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "mine".to_string(),
                namespace: Some("work".to_string()),
                max_eval_cases: 8,
                dry_run: true,
                limit: 20,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "mine".to_string(),
                namespace: Some("work".to_string()),
                max_eval_cases: 8,
                dry_run: false,
                limit: 20,
                json: true,
            },
        )
        .unwrap();

        // Run flywheel cycle in dry-run text, live text, and live JSON modes.
        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "run".to_string(),
                namespace: Some("work".to_string()),
                max_eval_cases: 4,
                dry_run: true,
                limit: 20,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "run".to_string(),
                namespace: Some("work".to_string()),
                max_eval_cases: 4,
                dry_run: false,
                limit: 20,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "run".to_string(),
                namespace: Some("work".to_string()),
                max_eval_cases: 4,
                dry_run: false,
                limit: 20,
                json: true,
            },
        )
        .unwrap();

        // Ledger now contains at least one cycle and renders in text + JSON modes.
        let ledger = bridge::list_flywheel_ledger(&paths, 10).unwrap();
        assert!(!ledger.is_empty());

        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "ledger".to_string(),
                namespace: None,
                max_eval_cases: 16,
                dry_run: false,
                limit: 10,
                json: false,
            },
        )
        .unwrap();

        run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "ledger".to_string(),
                namespace: None,
                max_eval_cases: 16,
                dry_run: false,
                limit: 10,
                json: true,
            },
        )
        .unwrap();

        // Unknown flywheel action fails.
        assert!(run_bridge_command(
            &paths,
            BridgeCommand::Flywheel {
                action: "invalid".to_string(),
                namespace: None,
                max_eval_cases: 16,
                dry_run: false,
                limit: 20,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_bridge_benchmark_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "bridge", "benchmark"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Benchmark {
                        action,
                        top_k,
                        no_save,
                        details,
                        markdown,
                        json,
                    },
            } => {
                assert_eq!(action, "run");
                assert_eq!(top_k, 5);
                assert!(!no_save);
                assert!(!details);
                assert!(!markdown);
                assert!(!json);
            }
            other => panic!("unexpected parsed bridge benchmark defaults: {other:?}"),
        }

        let parsed_latest = TestCli::try_parse_from([
            "panyaforge",
            "bridge",
            "benchmark",
            "--action",
            "latest",
            "--top-k",
            "10",
            "--no-save",
            "--details",
            "--markdown",
            "--json",
        ])
        .unwrap();
        match parsed_latest.cmd {
            TestRoot::Bridge {
                cmd:
                    BridgeCommand::Benchmark {
                        action,
                        top_k,
                        no_save,
                        details,
                        markdown,
                        json,
                    },
            } => {
                assert_eq!(action, "latest");
                assert_eq!(top_k, 10);
                assert!(no_save);
                assert!(details);
                assert!(markdown);
                assert!(json);
            }
            other => panic!("unexpected parsed bridge benchmark latest: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // `latest` before any run succeeds in summary, markdown, and JSON modes.
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "latest".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: false,
                json: false,
            },
        )
        .unwrap();
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "latest".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: true,
                json: false,
            },
        )
        .unwrap();
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "latest".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: false,
                json: true,
            },
        )
        .unwrap();
        assert!(crate::bridge::benchmark::load_latest_benchmark(&paths)
            .unwrap()
            .is_none());

        // `run` with `--no-save` executes cleanly without persisting a report.
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "run".to_string(),
                top_k: 5,
                no_save: true,
                details: false,
                markdown: true,
                json: false,
            },
        )
        .unwrap();
        assert!(crate::bridge::benchmark::load_latest_benchmark(&paths)
            .unwrap()
            .is_none());

        // `run` saving report executes in summary and JSON modes (including top_k clamping).
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "run".to_string(),
                top_k: 5,
                no_save: false,
                details: true,
                markdown: false,
                json: false,
            },
        )
        .unwrap();
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "run".to_string(),
                top_k: 0,
                no_save: true,
                details: false,
                markdown: false,
                json: true,
            },
        )
        .unwrap();

        let saved = crate::bridge::benchmark::load_latest_benchmark(&paths)
            .unwrap()
            .expect("expected saved benchmark report");
        assert!(!saved.benchmark_id.is_empty());
        assert!(!saved.winner.is_empty());
        assert!(saved.total_cases > 0);
        assert!(!saved.markdown_leaderboard.is_empty());

        // `latest` after a saved run succeeds in summary, markdown, and JSON modes.
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "latest".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: false,
                json: false,
            },
        )
        .unwrap();
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "latest".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: true,
                json: false,
            },
        )
        .unwrap();
        run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "latest".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: false,
                json: true,
            },
        )
        .unwrap();

        // Unknown benchmark action fails.
        assert!(run_bridge_command(
            &paths,
            BridgeCommand::Benchmark {
                action: "invalid".to_string(),
                top_k: 5,
                no_save: false,
                details: false,
                markdown: false,
                json: false,
            },
        )
        .is_err());
    }

    #[test]
    fn test_brain_sync_bundle_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "sync-bundle",
            "--action",
            "import",
            "--file",
            "/tmp/panyaforge_sync.json",
            "--namespace",
            "ops",
            "--since",
            "2026-01-01T00:00:00Z",
            "--dry-run",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::SyncBundle {
                        action,
                        file,
                        namespace,
                        since,
                        dry_run,
                        json,
                    },
            } => {
                assert_eq!(action, "import");
                assert_eq!(file, Some(PathBuf::from("/tmp/panyaforge_sync.json")));
                assert_eq!(namespace.as_deref(), Some("ops"));
                assert_eq!(since.as_deref(), Some("2026-01-01T00:00:00Z"));
                assert!(dry_run);
                assert!(json);
            }
            other => panic!("unexpected parsed brain sync-bundle: {other:?}"),
        }

        let parsed_defaults =
            TestCli::try_parse_from(["panyaforge", "brain", "sync-bundle"]).unwrap();
        match parsed_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::SyncBundle {
                        action,
                        file,
                        namespace,
                        since,
                        dry_run,
                        json,
                    },
            } => {
                assert_eq!(action, "export");
                assert!(file.is_none());
                assert!(namespace.is_none());
                assert!(since.is_none());
                assert!(!dry_run);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain sync-bundle defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let src_paths = StorePaths::from_root(dir.path().join("src_store"));
        let dst_paths = StorePaths::from_root(dir.path().join("dst_store"));
        let bundle_path = dir.path().join("bundle.json");

        brain::remember(
            &src_paths,
            RememberRequest {
                content: "Always run CRDT integrity verification before importing a sync bundle."
                    .to_string(),
                title: Some("Sync Bundle Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("ops".to_string()),
                tags: vec!["sync".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Export without --file (text and JSON).
        run_brain_command(
            &src_paths,
            BrainCommand::SyncBundle {
                action: "export".to_string(),
                file: None,
                namespace: Some("ops".to_string()),
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &src_paths,
            BrainCommand::SyncBundle {
                action: "export".to_string(),
                file: None,
                namespace: Some("ops".to_string()),
                since: None,
                dry_run: false,
                json: true,
            },
        )
        .unwrap();

        // Export to file (text and JSON).
        run_brain_command(
            &src_paths,
            BrainCommand::SyncBundle {
                action: "export".to_string(),
                file: Some(bundle_path.clone()),
                namespace: Some("ops".to_string()),
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .unwrap();
        assert!(bundle_path.exists());

        run_brain_command(
            &src_paths,
            BrainCommand::SyncBundle {
                action: "export".to_string(),
                file: Some(bundle_path.clone()),
                namespace: Some("ops".to_string()),
                since: None,
                dry_run: false,
                json: true,
            },
        )
        .unwrap();

        // Verify exported bundle (text and JSON).
        run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "verify".to_string(),
                file: Some(bundle_path.clone()),
                namespace: None,
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "verify".to_string(),
                file: Some(bundle_path.clone()),
                namespace: None,
                since: None,
                dry_run: false,
                json: true,
            },
        )
        .unwrap();

        // Import dry-run does not persist into target store.
        run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "import".to_string(),
                file: Some(bundle_path.clone()),
                namespace: None,
                since: None,
                dry_run: true,
                json: false,
            },
        )
        .unwrap();
        assert!(brain::list_active_memories(&dst_paths, Some("ops"))
            .unwrap()
            .is_empty());

        // Import commit persists into target store (text and JSON).
        run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "import".to_string(),
                file: Some(bundle_path.clone()),
                namespace: None,
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .unwrap();
        assert_eq!(
            brain::list_active_memories(&dst_paths, Some("ops"))
                .unwrap()
                .len(),
            1
        );
        run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "import".to_string(),
                file: Some(bundle_path),
                namespace: None,
                since: None,
                dry_run: false,
                json: true,
            },
        )
        .unwrap();

        // Missing --file for verify/import and invalid action fail.
        assert!(run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "verify".to_string(),
                file: None,
                namespace: None,
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "import".to_string(),
                file: None,
                namespace: None,
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .is_err());
        assert!(run_brain_command(
            &dst_paths,
            BrainCommand::SyncBundle {
                action: "invalid".to_string(),
                file: None,
                namespace: None,
                since: None,
                dry_run: false,
                json: false,
            },
        )
        .is_err());
    }

    #[tokio::test]
    async fn test_rag_budget_pack_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "budget-pack",
            "--query",
            "adaptive context packing",
            "--budget",
            "4096",
            "--namespace",
            "docs",
            "--code-target",
            "src/rag/budget.rs",
            "--profile",
            "coding",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::BudgetPack {
                        query,
                        budget,
                        namespace,
                        code_target,
                        profile,
                        json,
                    },
            } => {
                assert_eq!(query, "adaptive context packing");
                assert_eq!(budget, 4096);
                assert_eq!(namespace.as_deref(), Some("docs"));
                assert_eq!(code_target.as_deref(), Some("src/rag/budget.rs"));
                assert_eq!(profile.as_deref(), Some("coding"));
                assert!(json);
            }
            other => panic!("unexpected parsed rag budget-pack: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "budget-pack",
            "--query",
            "multi-stratum context",
        ])
        .unwrap();
        match parsed_defaults.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::BudgetPack {
                        query,
                        budget,
                        namespace,
                        code_target,
                        profile,
                        json,
                    },
            } => {
                assert_eq!(query, "multi-stratum context");
                assert_eq!(budget, 8192);
                assert!(namespace.is_none());
                assert!(code_target.is_none());
                assert!(profile.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed rag budget-pack defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "budget_pack.md",
            "# Adaptive Budget Packing\n\nAllocates token budgets across standing rules, RAG chunks, RAPTOR summaries, and code impact strata.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "docs".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "Prefer compact or coding profiles when packing tight token budgets."
                    .to_string(),
                title: Some("Budget Profile Guidance".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("docs".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        run_rag_command(
            &paths,
            RagCommand::Index {
                provider: Some("local_hash".to_string()),
                dim: Some(128),
                endpoint: None,
                model: None,
                api_key_env: None,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::BudgetPack {
                query: "How does adaptive budget packing allocate strata?".to_string(),
                budget: 2048,
                namespace: Some("docs".to_string()),
                code_target: None,
                profile: Some("balanced".to_string()),
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::BudgetPack {
                query: "adaptive budget coding profile".to_string(),
                budget: 4096,
                namespace: Some("docs".to_string()),
                code_target: Some("budget".to_string()),
                profile: Some("coding".to_string()),
                json: true,
            },
        )
        .await
        .unwrap();

        // Empty store gracefully executes with defaults.
        let empty_paths = StorePaths::from_root(dir.path().join("empty_store"));
        run_rag_command(
            &empty_paths,
            RagCommand::BudgetPack {
                query: "empty store query".to_string(),
                budget: 8192,
                namespace: None,
                code_target: None,
                profile: None,
                json: false,
            },
        )
        .await
        .unwrap();
    }

    #[tokio::test]
    async fn test_rag_verify_command_parse_and_execute() {
        TestCli::command().debug_assert();

        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "verify",
            "--answer",
            "Hybrid RAG combines BM25F and dense vector retrieval [1].",
            "--query",
            "how does hybrid rag retrieve chunks",
            "--namespace",
            "docs",
            "--top-k",
            "8",
            "--no-rules",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Verify {
                        answer,
                        query,
                        namespace,
                        top_k,
                        no_rules,
                        json,
                    },
            } => {
                assert_eq!(
                    answer,
                    "Hybrid RAG combines BM25F and dense vector retrieval [1]."
                );
                assert_eq!(
                    query.as_deref(),
                    Some("how does hybrid rag retrieve chunks")
                );
                assert_eq!(namespace.as_deref(), Some("docs"));
                assert_eq!(top_k, 8);
                assert!(no_rules);
                assert!(json);
            }
            other => panic!("unexpected parsed rag verify: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "verify",
            "--answer",
            "Standing rules enforce local-first storage.",
        ])
        .unwrap();
        match parsed_defaults.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Verify {
                        answer,
                        query,
                        namespace,
                        top_k,
                        no_rules,
                        json,
                    },
            } => {
                assert_eq!(answer, "Standing rules enforce local-first storage.");
                assert!(query.is_none());
                assert!(namespace.is_none());
                assert_eq!(top_k, 6);
                assert!(!no_rules);
                assert!(!json);
            }
            other => panic!("unexpected parsed rag verify defaults: {other:?}"),
        }

        let dir = tempdir().unwrap();
        let store_dir = dir.path().join("store");
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        let paths = StorePaths::from_root(store_dir);

        let note = seed_note(
            &notes_dir,
            "hybrid_rag.md",
            "# Hybrid RAG\n\nPanyaForge combines BM25F lexical search with dense vector search and verifies inline citations.",
        );
        run_brain_command(
            &paths,
            BrainCommand::Ingest {
                path: vec![note],
                namespace: "docs".to_string(),
                no_sessions: true,
                no_memories: true,
                no_ocr_asr: true,
                force: false,
                skip_rag: true,
                skip_graph: true,
                json: false,
            },
        )
        .unwrap();
        brain::remember(
            &paths,
            RememberRequest {
                content: "Always keep Second Brain storage 100% local-first.".to_string(),
                title: Some("Local-First Standing Rule".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("docs".to_string()),
                pinned: true,
                ..RememberRequest::default()
            },
        )
        .unwrap();
        run_rag_command(
            &paths,
            RagCommand::Index {
                provider: Some("local_hash".to_string()),
                dim: Some(128),
                endpoint: None,
                model: None,
                api_key_env: None,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Verify {
                answer: "PanyaForge combines BM25F lexical search with dense vector search [1]. It also uploads private keys to cloud buckets.".to_string(),
                query: Some("How does PanyaForge Hybrid RAG work?".to_string()),
                namespace: Some("docs".to_string()),
                top_k: 6,
                no_rules: false,
                json: false,
            },
        )
        .await
        .unwrap();

        run_rag_command(
            &paths,
            RagCommand::Verify {
                answer: "PanyaForge verifies inline citations [1].".to_string(),
                query: Some("citation verification".to_string()),
                namespace: Some("docs".to_string()),
                top_k: 99,
                no_rules: true,
                json: true,
            },
        )
        .await
        .unwrap();

        // Empty store gracefully executes with clamped top_k.
        let empty_paths = StorePaths::from_root(dir.path().join("empty_store"));
        run_rag_command(
            &empty_paths,
            RagCommand::Verify {
                answer: "No indexed evidence exists in this empty store.".to_string(),
                query: None,
                namespace: None,
                top_k: 0,
                no_rules: false,
                json: false,
            },
        )
        .await
        .unwrap();
    }

    #[test]
    fn test_brain_workflows_and_gaps_commands_parse_and_execute() {
        TestCli::command().debug_assert();

        // Parse `brain workflows` with explicit flags.
        let parsed_wf = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "workflows",
            "--namespace",
            "ops",
            "--min-occurrences",
            "3",
            "--limit",
            "15",
            "--json",
        ])
        .unwrap();
        match parsed_wf.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Workflows {
                        namespace,
                        min_occurrences,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(namespace.as_deref(), Some("ops"));
                assert_eq!(min_occurrences, 3);
                assert_eq!(limit, 15);
                assert!(json);
            }
            other => panic!("unexpected parsed brain workflows: {other:?}"),
        }

        // Parse `brain workflows` defaults.
        let parsed_wf_defaults =
            TestCli::try_parse_from(["panyaforge", "brain", "workflows"]).unwrap();
        match parsed_wf_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Workflows {
                        namespace,
                        min_occurrences,
                        limit,
                        json,
                    },
            } => {
                assert!(namespace.is_none());
                assert_eq!(min_occurrences, 2);
                assert_eq!(limit, 20);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain workflows defaults: {other:?}"),
        }

        // Parse `brain gaps` with explicit flags.
        let parsed_gaps = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "gaps",
            "--namespace",
            "ops",
            "--limit",
            "5",
            "--json",
        ])
        .unwrap();
        match parsed_gaps.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Gaps {
                        namespace,
                        limit,
                        json,
                    },
            } => {
                assert_eq!(namespace.as_deref(), Some("ops"));
                assert_eq!(limit, 5);
                assert!(json);
            }
            other => panic!("unexpected parsed brain gaps: {other:?}"),
        }

        // Parse `brain gaps` defaults.
        let parsed_gaps_defaults =
            TestCli::try_parse_from(["panyaforge", "brain", "gaps"]).unwrap();
        match parsed_gaps_defaults.cmd {
            TestRoot::Brain {
                cmd:
                    BrainCommand::Gaps {
                        namespace,
                        limit,
                        json,
                    },
            } => {
                assert!(namespace.is_none());
                assert_eq!(limit, 10);
                assert!(!json);
            }
            other => panic!("unexpected parsed brain gaps defaults: {other:?}"),
        }

        // Execute both commands against a seeded store (text and JSON).
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        brain::remember(
            &paths,
            RememberRequest {
                content: "Run cargo test --lib then cargo clippy --all-targets after editing cli_brain.rs."
                    .to_string(),
                title: Some("Rust Verification Workflow".to_string()),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("ops".to_string()),
                tags: vec!["workflow".to_string()],
                ..RememberRequest::default()
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workflows {
                namespace: Some("ops".to_string()),
                min_occurrences: 2,
                limit: 20,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Workflows {
                namespace: Some("ops".to_string()),
                min_occurrences: 1,
                limit: 10,
                json: true,
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Gaps {
                namespace: Some("ops".to_string()),
                limit: 10,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Gaps {
                namespace: Some("ops".to_string()),
                limit: 5,
                json: true,
            },
        )
        .unwrap();

        // Execute both commands against an empty store with no namespace filter.
        let empty_paths = StorePaths::from_root(dir.path().join("empty_store"));
        run_brain_command(
            &empty_paths,
            BrainCommand::Workflows {
                namespace: None,
                min_occurrences: 2,
                limit: 20,
                json: false,
            },
        )
        .unwrap();
        run_brain_command(
            &empty_paths,
            BrainCommand::Gaps {
                namespace: None,
                limit: 10,
                json: false,
            },
        )
        .unwrap();
    }

    #[test]
    fn cli_rag_prospective_and_hippo_wave2_parse_flags() {
        let parsed = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "prospective",
            "refactor auth middleware",
            "--active-file",
            "src/server/auth.rs",
            "--namespace",
            "backend",
            "--top-k",
            "12",
            "--no-code-impact",
            "--as-of",
            "2026-02-01",
            "--json",
        ])
        .unwrap();
        match parsed.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Prospective {
                        query,
                        active_file,
                        namespace,
                        top_k,
                        no_code_impact,
                        as_of,
                        json,
                    },
            } => {
                assert_eq!(query, "refactor auth middleware");
                assert_eq!(active_file.as_deref(), Some("src/server/auth.rs"));
                assert_eq!(namespace.as_deref(), Some("backend"));
                assert_eq!(top_k, 12);
                assert!(no_code_impact);
                assert_eq!(as_of.as_deref(), Some("2026-02-01"));
                assert!(json);
            }
            other => panic!("unexpected parsed rag prospective: {other:?}"),
        }

        let parsed_defaults = TestCli::try_parse_from([
            "panyaforge",
            "rag",
            "prospective",
            "deploy pipeline",
        ])
        .unwrap();
        match parsed_defaults.cmd {
            TestRoot::Rag {
                cmd:
                    RagCommand::Prospective {
                        query,
                        active_file,
                        namespace,
                        top_k,
                        no_code_impact,
                        as_of,
                        json,
                    },
            } => {
                assert_eq!(query, "deploy pipeline");
                assert!(active_file.is_none());
                assert!(namespace.is_none());
                assert_eq!(top_k, 8);
                assert!(!no_code_impact);
                assert!(as_of.is_none());
                assert!(!json);
            }
            other => panic!("unexpected parsed rag prospective defaults: {other:?}"),
        }

        let parsed_wave2 = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "hippo-query",
            "trace causal chain",
            "--wave2",
            "--intent",
            "causal",
            "--json",
        ])
        .unwrap();
        match parsed_wave2.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::HippoQuery {
                        query,
                        intent,
                        wave2,
                        json,
                        ..
                    },
            } => {
                assert_eq!(query, "trace causal chain");
                assert_eq!(intent.as_deref(), Some("causal"));
                assert!(wave2);
                assert!(json);
            }
            other => panic!("unexpected parsed hippo-query --wave2: {other:?}"),
        }

        let parsed_hippo_default = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "hippo-query",
            "simple lookup",
        ])
        .unwrap();
        match parsed_hippo_default.cmd {
            TestRoot::Graph {
                cmd:
                    GraphCommand::HippoQuery {
                        query,
                        hub_inhibition,
                        wave2,
                        json,
                        ..
                    },
            } => {
                assert_eq!(query, "simple lookup");
                assert!(hub_inhibition.is_none());
                assert!(!wave2);
                assert!(!json);
            }
            other => panic!("unexpected parsed hippo-query default: {other:?}"),
        }

        let parsed_hub_inh = TestCli::try_parse_from([
            "panyaforge",
            "graph",
            "hippo-query",
            "hub test",
            "--hub-inhibition",
            "0.5",
        ])
        .unwrap();
        match parsed_hub_inh.cmd {
            TestRoot::Graph {
                cmd: GraphCommand::HippoQuery { hub_inhibition, .. },
            } => {
                assert_eq!(hub_inhibition, Some(0.5));
            }
            other => panic!("unexpected parsed hippo-query --hub-inhibition: {other:?}"),
        }
    }

    #[test]
    fn cli_hippo_query_and_predict_links_validate_inputs() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // Unrecognized --mode must bail instead of silent fallback.
        let bad_mode = run_graph_command(
            &paths,
            GraphCommand::HippoQuery {
                query: "test".to_string(),
                mode: "bogus".to_string(),
                top_k: 8,
                namespace: None,
                passage_weight: 0.22,
                intent: None,
                as_of: None,
                conductance: false,
                no_pattern_separation: false,
                hub_inhibition: None,
                wave2: false,
                json: true,
            },
        );
        assert!(bad_mode.is_err(), "expected error on unsupported --mode");

        // Invalid --passage-weight (non-finite or out of 0.0..=1.0).
        for pw in [f64::NAN, f64::INFINITY, -0.01, 1.01] {
            let res = run_graph_command(
                &paths,
                GraphCommand::HippoQuery {
                    query: "test".to_string(),
                    mode: "enhanced".to_string(),
                    top_k: 8,
                    namespace: None,
                    passage_weight: pw,
                    intent: None,
                    as_of: None,
                    conductance: false,
                    no_pattern_separation: false,
                    hub_inhibition: None,
                    wave2: false,
                    json: true,
                },
            );
            assert!(res.is_err(), "expected error on --passage-weight {pw}");
        }

        // Invalid --hub-inhibition (non-finite or out of 0.0..=1.0).
        for hi in [f64::NAN, f64::NEG_INFINITY, -0.1, 1.1] {
            let res = run_graph_command(
                &paths,
                GraphCommand::HippoQuery {
                    query: "test".to_string(),
                    mode: "enhanced".to_string(),
                    top_k: 8,
                    namespace: None,
                    passage_weight: 0.22,
                    intent: None,
                    as_of: None,
                    conductance: false,
                    no_pattern_separation: false,
                    hub_inhibition: Some(hi),
                    wave2: false,
                    json: true,
                },
            );
            assert!(res.is_err(), "expected error on --hub-inhibition {hi}");
        }

        // Whitespace-only --intent and --as-of trim to None; valid --hub-inhibition activates conductance.
        run_graph_command(
            &paths,
            GraphCommand::HippoQuery {
                query: "test".to_string(),
                mode: "v2".to_string(),
                top_k: 5,
                namespace: None,
                passage_weight: 0.5,
                intent: Some("   ".to_string()),
                as_of: Some("  ".to_string()),
                conductance: false,
                no_pattern_separation: false,
                hub_inhibition: Some(0.5),
                wave2: false,
                json: true,
            },
        )
        .expect("valid hippo-query with --hub-inhibition and whitespace-only intent/as_of should succeed");

        // Invalid predict-links --min-score (non-finite or out of 0.0..=10.0).
        for ms in [f64::NAN, f64::INFINITY, -0.01, 10.01] {
            let res = run_graph_command(
                &paths,
                GraphCommand::PredictLinks {
                    target: None,
                    top_k: 10,
                    namespace: None,
                    min_score: Some(ms),
                    json: true,
                },
            );
            assert!(res.is_err(), "expected error on --min-score {ms}");
        }

        // Valid predict-links --min-score at bounds succeeds.
        for ms in [0.0, 0.5, 10.0] {
            run_graph_command(
                &paths,
                GraphCommand::PredictLinks {
                    target: None,
                    top_k: 10,
                    namespace: None,
                    min_score: Some(ms),
                    json: true,
                },
            )
            .expect("valid predict-links --min-score should succeed");
        }
    }

    #[test]
    fn cli_brain_workspace_parse_and_roundtrip() {
        // Parse all 13 workspace subcommands via clap.
        let parsed_status = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "workspace",
            "status",
            "--scope",
            "proj",
            "--conversation",
            "conv-1",
            "--json",
        ])
        .unwrap();
        assert!(matches!(
            parsed_status.cmd,
            TestRoot::Brain {
                cmd: BrainCommand::Workspace { .. }
            }
        ));

        let parsed_reg = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "workspace",
            "register-agent",
            "--agent",
            "cli-eng",
            "--parent",
            "main",
            "--role",
            "CLI Engineer",
            "--scope",
            "proj",
            "--conversation",
            "conv-1",
            "--worktree",
            "work/wire-cli-workspace",
            "--own",
            "src/cli_brain.rs",
            "--own",
            "src/cli_extra.rs",
            "--ttl-minutes",
            "120",
            "--json",
        ])
        .unwrap();
        match parsed_reg.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Workspace { command },
            } => match *command {
                WorkspaceCommand::RegisterAgent {
                    agent,
                    parent,
                    own,
                    ttl_minutes,
                    json,
                    ..
                } => {
                    assert_eq!(agent, "cli-eng");
                    assert_eq!(parent.as_deref(), Some("main"));
                    assert_eq!(own, vec!["src/cli_brain.rs", "src/cli_extra.rs"]);
                    assert_eq!(ttl_minutes, Some(120));
                    assert!(json);
                }
                other => panic!("unexpected workspace command: {other:?}"),
            },
            other => panic!("unexpected root command: {other:?}"),
        }

        let parsed_drift = TestCli::try_parse_from([
            "panyaforge",
            "brain",
            "workspace",
            "check-drift",
            "by the way what is for lunch?",
            "--scope",
            "proj",
            "--conversation",
            "conv-1",
            "--agent",
            "main",
            "--lang",
            "en",
            "--json",
        ])
        .unwrap();
        match parsed_drift.cmd {
            TestRoot::Brain {
                cmd: BrainCommand::Workspace { command },
            } => match *command {
                WorkspaceCommand::CheckDrift {
                    message,
                    lang,
                    json,
                    ..
                } => {
                    assert_eq!(message, "by the way what is for lunch?");
                    assert_eq!(lang.as_deref(), Some("en"));
                    assert!(json);
                }
                other => panic!("unexpected workspace command: {other:?}"),
            },
            other => panic!("unexpected root command: {other:?}"),
        }

        // End-to-end execution across all 13 workspace subcommands.
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        // 1. Register root & child agent
        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::RegisterAgent {
                    agent: "main".to_string(),
                    parent: None,
                    role: Some("coordinator".to_string()),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    worktree: None,
                    own: vec!["Cargo.toml".to_string()],
                    ttl_minutes: Some(60),
                    json: false,
                }),
            },
        )
        .unwrap();
        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::RegisterAgent {
                    agent: "cli-eng".to_string(),
                    parent: Some("main".to_string()),
                    role: Some("cli".to_string()),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    worktree: Some("work/wire-cli-workspace".to_string()),
                    own: vec!["src/cli_brain.rs".to_string()],
                    ttl_minutes: Some(60),
                    json: true,
                }),
            },
        )
        .unwrap();

        // 2. Start task, checkpoint, interrupt, check-drift, resume, complete
        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TaskStart {
                    title: "Wire CLI workspace".to_string(),
                    goal: "Add brain workspace subcommands to cli_brain.rs".to_string(),
                    step: vec![
                        "in_progress:Add WorkspaceCommand enum".to_string(),
                        "Run clippy".to_string(),
                    ],
                    priority: Some("high".to_string()),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    parent_task_id: None,
                    json: false,
                }),
            },
        )
        .unwrap();

        // 3. Temp write, read, promote, clear
        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TempWrite {
                    title: "CLI flag checklist".to_string(),
                    content: "All 13 workspace subcommands support --json.".to_string(),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("cli-eng".to_string()),
                    task_id: None,
                    kind: Some("observation".to_string()),
                    visibility: Some("subtree".to_string()),
                    tag: vec!["cli".to_string()],
                    ttl_minutes: Some(30),
                    json: false,
                }),
            },
        )
        .unwrap();

        let temps = crate::brain::workspace::read_temp_memories_scoped(
            &paths,
            &crate::brain::workspace::TempMemoryReadQuery {
                scope: Some("proj".to_string()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert_eq!(temps.len(), 1);
        let temp_id = temps[0].id.clone();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TempRead {
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: None,
                    requester: Some("main".to_string()),
                    task_id: None,
                    kind: Some("observation".to_string()),
                    include_promoted: false,
                    limit: Some(10),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TaskCheckpoint {
                    task_id: None,
                    summary: Some("Enum wired, verifying handlers".to_string()),
                    step: vec![
                        "done:Add WorkspaceCommand enum".to_string(),
                        "in_progress:Run clippy".to_string(),
                    ],
                    pin_temp: vec![temp_id.clone()],
                    subagent: vec!["cli-eng".to_string()],
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TaskInterrupt {
                    new_title: "Hotfix build".to_string(),
                    new_goal: "Fix urgent CI warning".to_string(),
                    new_step: vec!["Check logs".to_string()],
                    checkpoint: Some("Paused before clippy".to_string()),
                    reason: Some("CI red".to_string()),
                    priority: Some("urgent".to_string()),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::CheckDrift {
                    message: "back to Wire CLI workspace".to_string(),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    lang: Some("en".to_string()),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::Status {
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TaskComplete {
                    task_id: None,
                    summary: Some("CI green".to_string()),
                    no_auto_pullback: false,
                    clear_temp: false,
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    json: false,
                }),
            },
        )
        .unwrap();

        // Interrupt again and explicitly test task-resume
        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TaskInterrupt {
                    new_title: "Side quest".to_string(),
                    new_goal: "Inspect logs".to_string(),
                    new_step: vec![],
                    checkpoint: Some("Paused again".to_string()),
                    reason: None,
                    priority: None,
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    json: true,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TaskResume {
                    task_id: None,
                    current_checkpoint: Some("Side quest paused".to_string()),
                    scope: Some("proj".to_string()),
                    conversation: Some("conv-1".to_string()),
                    agent: Some("main".to_string()),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TempPromote {
                    temp_id: temp_id.clone(),
                    namespace: Some("proj".to_string()),
                    kind: Some("project_fact".to_string()),
                    pin: true,
                    importance: Some(0.85),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::TempClear {
                    scope: Some("proj".to_string()),
                    conversation: None,
                    agent: None,
                    task_id: None,
                    temp_id: Some(temp_id),
                    json: false,
                }),
            },
        )
        .unwrap();

        run_brain_command(
            &paths,
            BrainCommand::Workspace {
                command: Box::new(WorkspaceCommand::CompleteAgent {
                    agent: "cli-eng".to_string(),
                    scope: Some("proj".to_string()),
                    summary: Some("All CLI workspace commands wired".to_string()),
                    status: Some("completed".to_string()),
                    transfer_temp_to_parent: true,
                    promote_temp: vec![],
                    json: false,
                }),
            },
        )
        .unwrap();
    }
}
