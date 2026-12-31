//! Multi-Agent Workspace, Subagent Tree, Ephemeral Temp Memory, Interruptible Task Stack
//! & Bilingual Off-Topic Pullback Engine (`<store>/brain/agent_workspace.json`).
//!
//! Designed for complex multi-agent / nested-subagent orchestration during live conversations:
//! 1. **Many Agents + Hierarchical Subagents:** Tracks arbitrary parent → child → grandchild
//!    agent trees with role, worktree/branch, file ownership (`owned_paths`), cycle rejection,
//!    and overlap conflict warnings so concurrent agents never silently clobber the same files.
//! 2. **Ephemeral Temp Memory (Working Scratchpad):** TTL-bounded, secret-redacted working
//!    memory with `private | subtree | shared` visibility and explicit promotion into permanent
//!    Second Brain memories (`memories.json`) or clean task-end discard.
//! 3. **Interruptible Task Stack & Checkpoints:** Deterministic LIFO stack supporting nested
//!    conversation interrupts (Task A → interrupt B → interrupt C → complete C pulls back B →
//!    complete B pulls back A) with preserved checkpoints, open steps, temp memories, and subagents.
//! 4. **Off-Topic Drift Detection & Pullback Guard:** Pure-Rust, zero-LLM bilingual (EN↔TH)
//!    topic-drift detector using lexical + 147 cross-lingual concept overlap and tangent/return
//!    signals so agents never forget paused main goals when a conversation goes off-topic.

use crate::brain::memory::remember;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{MemoryKind, RememberRequest};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::rag::crosslingual::{
    crosslingual_overlap_score, extract_crosslingual_concept_tags, has_thai_script,
};
use crate::rag::tokenizer::tokenize;
use crate::redact::redact;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use uuid::Uuid;

const WORKSPACE_FILE_NAME: &str = "agent_workspace.json";
const WORKSPACE_LOCK_FILE_NAME: &str = "agent_workspace.lock";
const WORKSPACE_LOCK_RETRY_MS: u64 = 10;
const WORKSPACE_LOCK_TIMEOUT_MS: u64 = 5_000;
const WORKSPACE_LOCK_STALE_SECS: u64 = 30;
const MAX_WORKSPACE_FILE_BYTES: u64 = 16 * 1024 * 1024;
const WORKSPACE_SCHEMA_VERSION: u32 = 1;

const DEFAULT_SCOPE: &str = "default";
const DEFAULT_CONVERSATION: &str = "default";
const DEFAULT_AGENT: &str = "main";
const DEFAULT_ROLE: &str = "agent";

const MAX_ID_CHARS: usize = 128;
const MAX_SCOPE_CHARS: usize = 128;
const MAX_ROLE_CHARS: usize = 128;
const MAX_WORKTREE_CHARS: usize = 260;
const MAX_TITLE_CHARS: usize = 240;
const MAX_CONTENT_BYTES: usize = 16 * 1024;
const MAX_TAGS: usize = 32;
const MAX_TAG_CHARS: usize = 128;
const MAX_OWNED_PATHS: usize = 128;
const MAX_OWNED_PATH_CHARS: usize = 260;
const MAX_STEPS_PER_TASK: usize = 64;
const MAX_SUBAGENT_DEPTH: usize = 16;

pub const MAX_AGENTS: usize = 256;
pub const MAX_TEMP_MEMORIES: usize = 1_000;
pub const MAX_TASK_FRAMES: usize = 500;
pub const DEFAULT_AGENT_TTL_MINUTES: u32 = 480;
pub const DEFAULT_TEMP_TTL_MINUTES: u32 = 120;
pub const MIN_TTL_MINUTES: u32 = 1;
pub const MAX_TTL_MINUTES: u32 = 10_080;

static WORKSPACE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct WorkspaceWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for WorkspaceWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ============================================================================
// Data Models
// ============================================================================

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum AgentStatus {
    #[default]
    Active,
    Paused,
    Completed,
    Cancelled,
}

impl AgentStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Paused => "paused",
            Self::Completed => "completed",
            Self::Cancelled => "cancelled",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "paused" | "suspended" | "waiting" => Self::Paused,
            "completed" | "done" | "finished" => Self::Completed,
            "cancelled" | "canceled" | "killed" | "aborted" => Self::Cancelled,
            _ => Self::Active,
        }
    }

    pub fn is_live(&self) -> bool {
        matches!(self, Self::Active | Self::Paused)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AgentRecord {
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_agent_id: Option<String>,
    pub root_agent_id: String,
    pub depth: usize,
    pub scope: String,
    pub conversation_id: String,
    pub role: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub worktree: Option<String>,
    #[serde(default)]
    pub owned_paths: Vec<String>,
    pub status: AgentStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub handoff_summary: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub expires_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct OwnershipConflict {
    pub path: String,
    pub owner_agent_id: String,
    pub conflicting_agent_id: String,
    pub scope: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AgentRegisterRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    pub agent_id: String,
    #[serde(default)]
    pub parent_agent_id: Option<String>,
    #[serde(default)]
    pub role: Option<String>,
    #[serde(default)]
    pub worktree: Option<String>,
    #[serde(default)]
    pub owned_paths: Vec<String>,
    #[serde(default)]
    pub ttl_minutes: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentRegisterResult {
    pub agent: AgentRecord,
    pub ownership_conflicts: Vec<OwnershipConflict>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AgentCompleteRequest {
    #[serde(default)]
    pub scope: Option<String>,
    pub agent_id: String,
    #[serde(default)]
    pub handoff_summary: Option<String>,
    #[serde(default)]
    pub status: Option<AgentStatus>,
    #[serde(default)]
    pub transfer_temp_to_parent: bool,
    #[serde(default)]
    pub promote_temp_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentCompleteResult {
    pub agent: AgentRecord,
    pub transferred_temp_count: usize,
    pub promoted_memory_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AgentTreeNode {
    pub agent: AgentRecord,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_task_title: Option<String>,
    pub suspended_task_count: usize,
    pub temp_memory_count: usize,
    #[serde(default)]
    pub children: Vec<AgentTreeNode>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TempMemoryKind {
    #[default]
    Scratch,
    Hypothesis,
    Observation,
    Constraint,
    CheckpointNote,
    PartialResult,
}

impl TempMemoryKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Scratch => "scratch",
            Self::Hypothesis => "hypothesis",
            Self::Observation => "observation",
            Self::Constraint => "constraint",
            Self::CheckpointNote => "checkpoint_note",
            Self::PartialResult => "partial_result",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "hypothesis" | "idea" | "guess" => Self::Hypothesis,
            "observation" | "obs" | "finding" | "note" => Self::Observation,
            "constraint" | "rule" | "limit" => Self::Constraint,
            "checkpoint_note" | "checkpoint" | "resume_note" => Self::CheckpointNote,
            "partial_result" | "partial" | "result" | "draft" => Self::PartialResult,
            _ => Self::Scratch,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TempMemoryVisibility {
    Private,
    #[default]
    Subtree,
    Shared,
}

impl TempMemoryVisibility {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Private => "private",
            Self::Subtree => "subtree",
            Self::Shared => "shared",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "private" | "self" | "agent_only" => Self::Private,
            "shared" | "conversation" | "public" | "all" => Self::Shared,
            _ => Self::Subtree,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TempMemoryItem {
    pub id: String,
    pub scope: String,
    pub conversation_id: String,
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    pub kind: TempMemoryKind,
    pub visibility: TempMemoryVisibility,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub promoted_memory_id: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub expires_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TempMemoryWriteRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub kind: Option<TempMemoryKind>,
    #[serde(default)]
    pub visibility: Option<TempMemoryVisibility>,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub ttl_minutes: Option<u32>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TempMemoryReadQuery {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub requester_agent_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub kind: Option<TempMemoryKind>,
    #[serde(default)]
    pub include_promoted: bool,
    #[serde(default)]
    pub limit: Option<usize>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TempMemoryPromoteRequest {
    pub temp_id: String,
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub memory_kind: Option<MemoryKind>,
    #[serde(default)]
    pub pinned: Option<bool>,
    #[serde(default)]
    pub importance: Option<f32>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TempMemoryPromoteResult {
    pub temp_item: TempMemoryItem,
    pub memory_id: String,
    pub namespace: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TempMemoryClearRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub temp_id: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TempMemoryClearResult {
    pub removed_count: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TaskFrameStatus {
    #[default]
    Active,
    Suspended,
    Completed,
    Abandoned,
}

impl TaskFrameStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Active => "active",
            Self::Suspended => "suspended",
            Self::Completed => "completed",
            Self::Abandoned => "abandoned",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TaskPriority {
    #[default]
    Normal,
    High,
    Urgent,
}

impl TaskPriority {
    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "urgent" | "critical" | "p0" => Self::Urgent,
            "high" | "p1" => Self::High,
            _ => Self::Normal,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum TaskStepStatus {
    #[default]
    Pending,
    InProgress,
    Done,
    Blocked,
}

impl TaskStepStatus {
    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "in_progress" | "active" | "doing" | "working" => Self::InProgress,
            "done" | "completed" | "finished" => Self::Done,
            "blocked" | "stuck" | "paused" => Self::Blocked,
            _ => Self::Pending,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskStep {
    pub title: String,
    #[serde(default)]
    pub status: TaskStepStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub owner_agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TaskFrame {
    pub id: String,
    pub scope: String,
    pub conversation_id: String,
    pub agent_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_task_id: Option<String>,
    pub title: String,
    pub goal: String,
    #[serde(default)]
    pub topic_tokens: Vec<String>,
    #[serde(default)]
    pub concept_tags: Vec<String>,
    pub status: TaskFrameStatus,
    pub priority: TaskPriority,
    pub depth: usize,
    #[serde(default)]
    pub steps: Vec<TaskStep>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_summary: Option<String>,
    #[serde(default)]
    pub pinned_temp_memory_ids: Vec<String>,
    #[serde(default)]
    pub subagent_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupt_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupted_by_task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_summary: Option<String>,
    #[serde(default)]
    pub resume_count: u32,
    pub created_at: String,
    pub updated_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspended_at: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resumed_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskStartRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub parent_task_id: Option<String>,
    pub title: String,
    pub goal: String,
    #[serde(default)]
    pub steps: Vec<TaskStep>,
    #[serde(default)]
    pub priority: Option<TaskPriority>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskCheckpointRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub checkpoint_summary: Option<String>,
    #[serde(default)]
    pub steps: Option<Vec<TaskStep>>,
    #[serde(default)]
    pub pin_temp_memory_ids: Vec<String>,
    #[serde(default)]
    pub attach_subagent_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskInterruptRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    /// Checkpoint summary for the task being suspended so pullback restores exact progress.
    #[serde(default)]
    pub checkpoint_summary: Option<String>,
    /// Optional reason why the current task was interrupted.
    #[serde(default)]
    pub interrupt_reason: Option<String>,
    /// Title of the new interrupting task / side-quest.
    pub new_title: String,
    /// Goal of the new interrupting task / side-quest.
    pub new_goal: String,
    #[serde(default)]
    pub new_steps: Vec<TaskStep>,
    #[serde(default)]
    pub priority: Option<TaskPriority>,
    #[serde(default)]
    pub pin_temp_memory_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskInterruptResult {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspended_task: Option<TaskFrame>,
    pub active_task: TaskFrame,
    pub stack_depth: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskResumeRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    /// Optional specific suspended task ID; when omitted, pops the most recently suspended task.
    #[serde(default)]
    pub task_id: Option<String>,
    /// Optional checkpoint note saved onto any currently active task before suspending it.
    #[serde(default)]
    pub current_checkpoint_summary: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TaskCompleteRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub task_id: Option<String>,
    #[serde(default)]
    pub completion_summary: Option<String>,
    /// If true (default), automatically pulls back the most recently suspended task in this stack.
    #[serde(default = "default_true")]
    pub auto_pullback: bool,
    /// If true, discards unpromoted temp memories tied to the completed task.
    #[serde(default)]
    pub clear_task_temp_memory: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PullbackBriefing {
    pub resumed_task: TaskFrame,
    pub remaining_steps: Vec<TaskStep>,
    pub restored_temp_memories: Vec<TempMemoryItem>,
    pub related_subagents: Vec<AgentRecord>,
    pub still_suspended_count: usize,
    pub pullback_prompt_en: String,
    pub pullback_prompt_th: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskCompleteResult {
    pub completed_task: TaskFrame,
    pub cleared_temp_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pullback: Option<PullbackBriefing>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TaskStackView {
    pub scope: String,
    pub conversation_id: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub agent_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_task: Option<TaskFrame>,
    pub suspended_stack: Vec<TaskFrame>,
    pub completed_recent: Vec<TaskFrame>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftLevel {
    Aligned,
    SlightTangent,
    OffTopicInterrupt,
    ReturnSignal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DriftRecommendedAction {
    ContinueActive,
    SuggestInterrupt,
    PullbackToSuspended,
    None,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct TopicDriftRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub conversation_id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    pub message: String,
    #[serde(default)]
    pub lang: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TopicDriftAssessment {
    pub on_topic: bool,
    pub similarity_score: f64,
    pub drift_level: DriftLevel,
    pub recommended_action: DriftRecommendedAction,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub active_task: Option<TaskFrame>,
    pub suspended_stack: Vec<TaskFrame>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub matched_suspended_task_id: Option<String>,
    pub reason: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub pullback_prompt: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct SuspendedTaskReminder {
    pub task_id: String,
    pub scope: String,
    pub conversation_id: String,
    pub agent_id: String,
    pub title: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub checkpoint_summary: Option<String>,
    pub pending_steps_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub interrupt_reason: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub suspended_at: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkspaceOverview {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub conversation_id: Option<String>,
    pub active_agents_count: usize,
    pub total_agents_count: usize,
    pub ownership_conflicts: Vec<OwnershipConflict>,
    pub agent_tree: Vec<AgentTreeNode>,
    pub active_tasks: Vec<TaskFrame>,
    pub suspended_tasks: Vec<TaskFrame>,
    pub live_temp_memories_count: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct WorkspaceStore {
    version: u32,
    #[serde(default)]
    agents: Vec<AgentRecord>,
    #[serde(default)]
    temp_memories: Vec<TempMemoryItem>,
    #[serde(default)]
    tasks: Vec<TaskFrame>,
}

impl Default for WorkspaceStore {
    fn default() -> Self {
        Self {
            version: WORKSPACE_SCHEMA_VERSION,
            agents: Vec::new(),
            temp_memories: Vec::new(),
            tasks: Vec::new(),
        }
    }
}

fn default_true() -> bool {
    true
}

// ============================================================================
// Public API
// ============================================================================

/// Canonical JSON storage path for the multi-agent workspace store.
pub fn workspace_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(WORKSPACE_FILE_NAME)
}

/// Register or update an agent or nested subagent in the workspace, enforcing cycle rejection,
/// depth limits, scope checks, and detecting overlapping `owned_paths` with other live agents.
pub fn register_agent(
    paths: &StorePaths,
    req: AgentRegisterRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<AgentRegisterResult> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_required_ident(&req.agent_id, "agent_id")?;
    let parent_agent_id = match req.parent_agent_id.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            Some(validate_required_ident(raw, "parent_agent_id")?)
        }
        _ => None,
    };
    if parent_agent_id
        .as_deref()
        .is_some_and(|p| p.eq_ignore_ascii_case(&agent_id))
    {
        bail!("agent '{agent_id}' cannot be its own parent");
    }
    let role = validate_role(req.role.as_deref())?;
    let worktree = validate_optional_path_field(req.worktree.as_deref(), "worktree", MAX_WORKTREE_CHARS)?;
    let owned_paths = validate_owned_paths(&req.owned_paths)?;
    let ttl_minutes = req
        .ttl_minutes
        .unwrap_or(DEFAULT_AGENT_TTL_MINUTES)
        .clamp(MIN_TTL_MINUTES, MAX_TTL_MINUTES);

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let (root_agent_id, depth) = resolve_parent_lineage(
        &store.agents,
        &agent_id,
        parent_agent_id.as_deref(),
        &scope,
    )?;

    let expires_dt = now
        .checked_add_signed(
            Duration::try_minutes(i64::from(ttl_minutes))
                .ok_or_else(|| anyhow!("ttl_minutes out of range"))?,
        )
        .ok_or_else(|| anyhow!("ttl_minutes overflow"))?;
    let now_str = now.to_rfc3339();

    let record = if let Some(existing) = store
        .agents
        .iter_mut()
        .find(|a| a.agent_id.eq_ignore_ascii_case(&agent_id) && a.scope.eq_ignore_ascii_case(&scope))
    {
        existing.parent_agent_id = parent_agent_id;
        existing.root_agent_id = root_agent_id;
        existing.depth = depth;
        existing.conversation_id = conversation_id;
        existing.role = role;
        existing.worktree = worktree;
        existing.owned_paths = owned_paths;
        existing.status = AgentStatus::Active;
        existing.updated_at = now_str;
        existing.expires_at = expires_dt.to_rfc3339();
        existing.clone()
    } else {
        let rec = AgentRecord {
            agent_id,
            parent_agent_id,
            root_agent_id,
            depth,
            scope: scope.clone(),
            conversation_id,
            role,
            worktree,
            owned_paths,
            status: AgentStatus::Active,
            active_task_id: None,
            handoff_summary: None,
            created_at: now_str.clone(),
            updated_at: now_str,
            expires_at: expires_dt.to_rfc3339(),
        };
        store.agents.push(rec.clone());
        rec
    };

    // If this subagent has a parent with an active task, auto-attach to parent's active task.
    if let Some(parent_id) = record.parent_agent_id.as_deref() {
        if let Some(parent_task) = store.tasks.iter_mut().find(|t| {
            t.status == TaskFrameStatus::Active
                && t.scope.eq_ignore_ascii_case(&scope)
                && t.agent_id.eq_ignore_ascii_case(parent_id)
        }) {
            if !parent_task
                .subagent_ids
                .iter()
                .any(|id| id.eq_ignore_ascii_case(&record.agent_id))
            {
                parent_task.subagent_ids.push(record.agent_id.clone());
            }
        }
    }

    let conflicts = detect_ownership_conflicts_for_agent(&store.agents, &record);
    enforce_store_caps(&mut store, now);
    save_store(paths, &store)?;

    Ok(AgentRegisterResult {
        agent: record,
        ownership_conflicts: conflicts,
    })
}

/// Complete or cancel an agent/subagent with a handoff summary, optionally transferring
/// unpromoted temp memories to its parent coordinator and/or promoting selected temp IDs.
pub fn complete_agent(
    paths: &StorePaths,
    req: AgentCompleteRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<AgentCompleteResult> {
    let agent_id = validate_required_ident(&req.agent_id, "agent_id")?;
    let requested_scope = req
        .scope
        .as_deref()
        .map(|s| validate_scope(Some(s)))
        .transpose()?;
    if let Some(s) = requested_scope.as_deref() {
        ensure_scope_allowed(s, allowed_scopes)?;
    }

    let handoff_summary = req
        .handoff_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_text(s, "handoff_summary", MAX_CONTENT_BYTES))
        .transpose()?;

    let mut to_promote_payloads: Vec<(String, String, String, Vec<String>, String)> = Vec::new();
    let (updated_agent, transferred_temp_count) = {
        let _guard = acquire_workspace_lock(paths)?;
        let now = Utc::now();
        let mut store = load_store(paths)?;
        prune_expired_in_place(&mut store, now);

        let idx = store
            .agents
            .iter()
            .position(|a| {
                a.agent_id.eq_ignore_ascii_case(&agent_id)
                    && requested_scope
                        .as_deref()
                        .is_none_or(|s| a.scope.eq_ignore_ascii_case(s))
            })
            .ok_or_else(|| anyhow!("agent '{agent_id}' not found"))?;

        let agent_scope = store.agents[idx].scope.clone();
        ensure_scope_allowed(&agent_scope, allowed_scopes)?;

        let parent_id = store.agents[idx].parent_agent_id.clone();
        let target_status = req.status.unwrap_or(AgentStatus::Completed);
        store.agents[idx].status = target_status;
        store.agents[idx].handoff_summary = handoff_summary;
        store.agents[idx].updated_at = now.to_rfc3339();
        let updated = store.agents[idx].clone();

        let mut transferred = 0usize;
        if req.transfer_temp_to_parent {
            if let Some(ref pid) = parent_id {
                for item in &mut store.temp_memories {
                    if item.agent_id.eq_ignore_ascii_case(&agent_id)
                        && item.scope.eq_ignore_ascii_case(&agent_scope)
                        && item.promoted_memory_id.is_none()
                    {
                        item.agent_id = pid.clone();
                        if item.visibility == TempMemoryVisibility::Private {
                            item.visibility = TempMemoryVisibility::Subtree;
                        }
                        item.updated_at = now.to_rfc3339();
                        transferred += 1;
                    }
                }
            }
        }

        if !req.promote_temp_ids.is_empty() {
            let wanted: HashSet<String> = req
                .promote_temp_ids
                .iter()
                .map(|s| s.trim().to_string())
                .filter(|s| !s.is_empty())
                .collect();
            for item in &store.temp_memories {
                if wanted.contains(&item.id)
                    && item.scope.eq_ignore_ascii_case(&agent_scope)
                    && item.promoted_memory_id.is_none()
                {
                    to_promote_payloads.push((
                        item.id.clone(),
                        item.title.clone(),
                        item.content.clone(),
                        item.tags.clone(),
                        item.scope.clone(),
                    ));
                }
            }
        }

        save_store(paths, &store)?;
        (updated, transferred)
    };

    // Promote outside workspace lock to avoid nested store locking with memories.json.
    let mut promoted_pairs: Vec<(String, String)> = Vec::new();
    for (temp_id, title, content, mut tags, scope) in to_promote_payloads {
        if !tags.iter().any(|t| t == "promoted_from_temp") {
            tags.push("promoted_from_temp".to_string());
        }
        let mem = remember(
            paths,
            RememberRequest {
                title: Some(title),
                content,
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some(scope),
                tags,
                source_ref: Some(format!("temp_memory:{temp_id}")),
                source_agent: Some(updated_agent.agent_id.clone()),
                importance: Some(0.75),
                pinned: false,
                ttl_days: None,
                ..Default::default()
            },
        )?;
        promoted_pairs.push((temp_id, mem.id));
    }

    if !promoted_pairs.is_empty() {
        let _guard = acquire_workspace_lock(paths)?;
        let now = Utc::now();
        let mut store = load_store(paths)?;
        for (temp_id, mem_id) in &promoted_pairs {
            if let Some(item) = store.temp_memories.iter_mut().find(|t| t.id == *temp_id) {
                item.promoted_memory_id = Some(mem_id.clone());
                item.updated_at = now.to_rfc3339();
            }
        }
        save_store(paths, &store)?;
    }

    Ok(AgentCompleteResult {
        agent: updated_agent,
        transferred_temp_count,
        promoted_memory_ids: promoted_pairs.into_iter().map(|(_, mid)| mid).collect(),
    })
}

/// Write a secret-redacted, TTL-bounded ephemeral temp memory item.
pub fn write_temp_memory(
    paths: &StorePaths,
    req: TempMemoryWriteRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TempMemoryItem> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_ident(req.agent_id.as_deref(), DEFAULT_AGENT, "agent_id")?;
    let title = validate_and_redact_text(&req.title, "title", MAX_TITLE_CHARS * 4)?;
    let title = truncate_chars(&title, MAX_TITLE_CHARS);
    let content = validate_and_redact_text(&req.content, "content", MAX_CONTENT_BYTES)?;
    let tags = validate_and_redact_tags(&req.tags)?;
    let kind = req.kind.unwrap_or_default();
    let visibility = req.visibility.unwrap_or_default();
    let ttl_minutes = req
        .ttl_minutes
        .unwrap_or(DEFAULT_TEMP_TTL_MINUTES)
        .clamp(MIN_TTL_MINUTES, MAX_TTL_MINUTES);

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    // Default task_id to the agent's currently active task in this conversation if omitted.
    let task_id = match req.task_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(explicit) => Some(validate_required_ident(explicit, "task_id")?),
        None => store
            .tasks
            .iter()
            .find(|t| {
                t.status == TaskFrameStatus::Active
                    && t.scope.eq_ignore_ascii_case(&scope)
                    && t.conversation_id.eq_ignore_ascii_case(&conversation_id)
                    && t.agent_id.eq_ignore_ascii_case(&agent_id)
            })
            .map(|t| t.id.clone()),
    };

    let expires_dt = now
        .checked_add_signed(
            Duration::try_minutes(i64::from(ttl_minutes))
                .ok_or_else(|| anyhow!("ttl_minutes out of range"))?,
        )
        .ok_or_else(|| anyhow!("ttl_minutes overflow"))?;
    let now_str = now.to_rfc3339();
    let id = generate_unique_id("tmp", |cand| {
        store.temp_memories.iter().any(|m| m.id == cand)
    });

    let item = TempMemoryItem {
        id: id.clone(),
        scope: scope.clone(),
        conversation_id,
        agent_id,
        task_id: task_id.clone(),
        kind,
        visibility,
        title,
        content,
        tags,
        promoted_memory_id: None,
        created_at: now_str.clone(),
        updated_at: now_str,
        expires_at: expires_dt.to_rfc3339(),
    };

    // If tied to a task, pin it onto the task's temp memory list so pullback restores it.
    if let Some(tid) = task_id.as_deref() {
        if let Some(task) = store
            .tasks
            .iter_mut()
            .find(|t| t.id == tid && t.scope.eq_ignore_ascii_case(&scope))
        {
            if !task.pinned_temp_memory_ids.contains(&id) && task.pinned_temp_memory_ids.len() < 64 {
                task.pinned_temp_memory_ids.push(id);
            }
        }
    }

    store.temp_memories.push(item.clone());
    enforce_store_caps(&mut store, now);
    save_store(paths, &store)?;

    Ok(item)
}

/// Read non-expired temp memories respecting fail-closed scopes and `private | subtree | shared`
/// visibility relative to `requester_agent_id`.
pub fn read_temp_memories_scoped(
    paths: &StorePaths,
    query: &TempMemoryReadQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<TempMemoryItem>> {
    let effective_scopes = narrow_scopes(query.scope.as_deref(), allowed_scopes)?;
    let store = load_store(paths)?;
    let now = Utc::now();
    let limit = query.limit.unwrap_or(50).clamp(1, 200);

    let requester = query
        .requester_agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut items: Vec<TempMemoryItem> = store
        .temp_memories
        .iter()
        .filter(|item| {
            if is_ts_expired(&item.expires_at, now) {
                return false;
            }
            if !query.include_promoted && item.promoted_memory_id.is_some() {
                return false;
            }
            if let Some(scopes) = effective_scopes.as_deref() {
                if !scopes.iter().any(|s| item.scope.eq_ignore_ascii_case(s)) {
                    return false;
                }
            }
            if let Some(cid) = query.conversation_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if !item.conversation_id.eq_ignore_ascii_case(cid) {
                    return false;
                }
            }
            if let Some(aid) = query.agent_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if !item.agent_id.eq_ignore_ascii_case(aid) {
                    return false;
                }
            }
            if let Some(tid) = query.task_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                if item.task_id.as_deref() != Some(tid) {
                    return false;
                }
            }
            if let Some(k) = query.kind {
                if item.kind != k {
                    return false;
                }
            }
            if let Some(req_agent) = requester {
                if !can_agent_view_temp_memory(&store.agents, req_agent, item) {
                    return false;
                }
            }
            true
        })
        .cloned()
        .collect();

    items.sort_by(|a, b| b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id)));
    items.truncate(limit);
    Ok(items)
}

/// Promote a live temp memory item into a permanent Second Brain memory (`memories.json`).
pub fn promote_temp_memory(
    paths: &StorePaths,
    req: TempMemoryPromoteRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TempMemoryPromoteResult> {
    let temp_id = validate_required_ident(&req.temp_id, "temp_id")?;
    let now = Utc::now();

    let snapshot = {
        let store = load_store(paths)?;
        let item = store
            .temp_memories
            .iter()
            .find(|m| m.id == temp_id)
            .ok_or_else(|| anyhow!("temp memory '{temp_id}' not found"))?;
        if is_ts_expired(&item.expires_at, now) {
            bail!("temp memory '{temp_id}' has expired");
        }
        ensure_scope_allowed(&item.scope, allowed_scopes)?;
        item.clone()
    };

    let target_ns = match req.namespace.as_deref() {
        Some(raw) if !raw.trim().is_empty() => validate_scope(Some(raw))?,
        _ => snapshot.scope.clone(),
    };
    ensure_scope_allowed(&target_ns, allowed_scopes)?;

    let mut tags = snapshot.tags.clone();
    if !tags.iter().any(|t| t == "promoted_from_temp") {
        tags.push("promoted_from_temp".to_string());
    }

    let mem = remember(
        paths,
        RememberRequest {
            title: Some(snapshot.title.clone()),
            content: snapshot.content.clone(),
            kind: Some(req.memory_kind.unwrap_or(MemoryKind::ProjectFact)),
            namespace: Some(target_ns.clone()),
            tags,
            source_ref: Some(format!("temp_memory:{}", snapshot.id)),
            source_agent: Some(snapshot.agent_id.clone()),
            importance: req.importance.or(Some(0.75)),
            pinned: req.pinned.unwrap_or(false),
            ttl_days: None,
            ..Default::default()
        },
    )?;

    let updated_temp = {
        let _guard = acquire_workspace_lock(paths)?;
        let mut store = load_store(paths)?;
        let item = store
            .temp_memories
            .iter_mut()
            .find(|m| m.id == temp_id)
            .ok_or_else(|| anyhow!("temp memory '{temp_id}' disappeared during promotion"))?;
        item.promoted_memory_id = Some(mem.id.clone());
        item.updated_at = Utc::now().to_rfc3339();
        let cloned = item.clone();
        save_store(paths, &store)?;
        cloned
    };

    Ok(TempMemoryPromoteResult {
        temp_item: updated_temp,
        memory_id: mem.id,
        namespace: target_ns,
    })
}

/// Clear/discard temp memories matching the given filter without touching permanent memories.
pub fn clear_temp_memories(
    paths: &StorePaths,
    req: TempMemoryClearRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TempMemoryClearResult> {
    let effective_scopes = narrow_scopes(req.scope.as_deref(), allowed_scopes)?;
    let has_filter = req.temp_id.as_deref().is_some_and(|s| !s.trim().is_empty())
        || req.task_id.as_deref().is_some_and(|s| !s.trim().is_empty())
        || req.agent_id.as_deref().is_some_and(|s| !s.trim().is_empty())
        || req
            .conversation_id
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty());
    if !has_filter {
        bail!("at least one filter (temp_id, task_id, agent_id, or conversation_id) is required");
    }

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let before = store.temp_memories.len();
    store.temp_memories.retain(|item| {
        if let Some(scopes) = effective_scopes.as_deref() {
            if !scopes.iter().any(|s| item.scope.eq_ignore_ascii_case(s)) {
                return true;
            }
        }
        let matches_temp = req
            .temp_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none_or(|id| item.id == id);
        let matches_task = req
            .task_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none_or(|tid| item.task_id.as_deref() == Some(tid));
        let matches_agent = req
            .agent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none_or(|aid| item.agent_id.eq_ignore_ascii_case(aid));
        let matches_conv = req
            .conversation_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .is_none_or(|cid| item.conversation_id.eq_ignore_ascii_case(cid));
        !(matches_temp && matches_task && matches_agent && matches_conv)
    });
    let removed_count = before.saturating_sub(store.temp_memories.len());
    save_store(paths, &store)?;

    Ok(TempMemoryClearResult { removed_count })
}

/// Start a new active task frame on the conversation/agent's task stack.
/// If another task is already active for the same `(scope, conversation_id, agent_id)`,
/// it is cleanly suspended so no ongoing goal is ever dropped silently.
pub fn start_task(
    paths: &StorePaths,
    req: TaskStartRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TaskFrame> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_ident(req.agent_id.as_deref(), DEFAULT_AGENT, "agent_id")?;
    let title = truncate_chars(
        &validate_and_redact_text(&req.title, "title", MAX_TITLE_CHARS * 4)?,
        MAX_TITLE_CHARS,
    );
    let goal = validate_and_redact_text(&req.goal, "goal", MAX_CONTENT_BYTES)?;
    let steps = sanitize_steps(&req.steps)?;
    let priority = req.priority.unwrap_or_default();

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let now_str = now.to_rfc3339();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let mut depth = 0usize;
    let mut parent_task_id = req
        .parent_task_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_required_ident(s, "parent_task_id"))
        .transpose()?;

    // Suspend any currently active task on the same stack so we never lose it.
    let mut prev_active_idx = None;
    for (idx, task) in store.tasks.iter().enumerate() {
        if task.status == TaskFrameStatus::Active
            && task.scope.eq_ignore_ascii_case(&scope)
            && task.conversation_id.eq_ignore_ascii_case(&conversation_id)
            && task.agent_id.eq_ignore_ascii_case(&agent_id)
        {
            prev_active_idx = Some(idx);
            break;
        }
    }

    let id = generate_unique_id("tsk", |cand| store.tasks.iter().any(|t| t.id == cand));
    if let Some(idx) = prev_active_idx {
        let prev = &mut store.tasks[idx];
        prev.status = TaskFrameStatus::Suspended;
        prev.suspended_at = Some(now_str.clone());
        prev.updated_at = now_str.clone();
        prev.interrupted_by_task_id = Some(id.clone());
        if parent_task_id.is_none() {
            parent_task_id = Some(prev.id.clone());
        }
        depth = prev.depth.saturating_add(1);
    }

    let (topic_tokens, concept_tags) = extract_topic_signature(&title, &goal, &steps);

    let frame = TaskFrame {
        id: id.clone(),
        scope: scope.clone(),
        conversation_id: conversation_id.clone(),
        agent_id: agent_id.clone(),
        parent_task_id,
        title,
        goal,
        topic_tokens,
        concept_tags,
        status: TaskFrameStatus::Active,
        priority,
        depth,
        steps,
        checkpoint_summary: None,
        pinned_temp_memory_ids: Vec::new(),
        subagent_ids: Vec::new(),
        interrupt_reason: None,
        interrupted_by_task_id: None,
        completion_summary: None,
        resume_count: 0,
        created_at: now_str.clone(),
        updated_at: now_str,
        suspended_at: None,
        resumed_at: None,
    };

    if let Some(agent) = store.agents.iter_mut().find(|a| {
        a.agent_id.eq_ignore_ascii_case(&agent_id) && a.scope.eq_ignore_ascii_case(&scope)
    }) {
        agent.active_task_id = Some(id);
        agent.updated_at = now.to_rfc3339();
    }

    store.tasks.push(frame.clone());
    enforce_store_caps(&mut store, now);
    save_store(paths, &store)?;

    Ok(frame)
}

/// Update checkpoint summary, step statuses, pinned temp memories, or subagent bindings on a task.
pub fn checkpoint_task(
    paths: &StorePaths,
    req: TaskCheckpointRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TaskFrame> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_ident(req.agent_id.as_deref(), DEFAULT_AGENT, "agent_id")?;

    let checkpoint_summary = req
        .checkpoint_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_text(s, "checkpoint_summary", MAX_CONTENT_BYTES))
        .transpose()?;
    let new_steps = req.steps.as_ref().map(|s| sanitize_steps(s)).transpose()?;

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let idx = locate_target_task_idx(
        &store.tasks,
        req.task_id.as_deref(),
        &scope,
        &conversation_id,
        &agent_id,
        TaskFrameStatus::Active,
    )
    .ok_or_else(|| anyhow!("no matching active task found to checkpoint"))?;

    ensure_scope_allowed(&store.tasks[idx].scope, allowed_scopes)?;

    let task = &mut store.tasks[idx];
    if let Some(summary) = checkpoint_summary {
        task.checkpoint_summary = Some(summary);
    }
    if let Some(steps) = new_steps {
        task.steps = steps;
        let (toks, concepts) = extract_topic_signature(&task.title, &task.goal, &task.steps);
        task.topic_tokens = toks;
        task.concept_tags = concepts;
    }
    for tid in &req.pin_temp_memory_ids {
        let trimmed = tid.trim();
        if !trimmed.is_empty()
            && !task.pinned_temp_memory_ids.iter().any(|x| x == trimmed)
            && task.pinned_temp_memory_ids.len() < 64
        {
            task.pinned_temp_memory_ids.push(trimmed.to_string());
        }
    }
    for sid in &req.attach_subagent_ids {
        let trimmed = sid.trim();
        if !trimmed.is_empty()
            && !task.subagent_ids.iter().any(|x| x.eq_ignore_ascii_case(trimmed))
            && task.subagent_ids.len() < 64
        {
            task.subagent_ids.push(trimmed.to_string());
        }
    }
    task.updated_at = now.to_rfc3339();
    let updated = task.clone();

    save_store(paths, &store)?;
    Ok(updated)
}

/// Atomically checkpoint & suspend the currently active task and push an interrupting task frame
/// on top of the stack. Supports arbitrary nested interrupts.
pub fn interrupt_task(
    paths: &StorePaths,
    req: TaskInterruptRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TaskInterruptResult> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_ident(req.agent_id.as_deref(), DEFAULT_AGENT, "agent_id")?;
    let new_title = truncate_chars(
        &validate_and_redact_text(&req.new_title, "new_title", MAX_TITLE_CHARS * 4)?,
        MAX_TITLE_CHARS,
    );
    let new_goal = validate_and_redact_text(&req.new_goal, "new_goal", MAX_CONTENT_BYTES)?;
    let new_steps = sanitize_steps(&req.new_steps)?;
    let checkpoint_summary = req
        .checkpoint_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_text(s, "checkpoint_summary", MAX_CONTENT_BYTES))
        .transpose()?;
    let interrupt_reason = req
        .interrupt_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_text(s, "interrupt_reason", MAX_TITLE_CHARS * 4))
        .transpose()?
        .map(|s| truncate_chars(&s, MAX_TITLE_CHARS));

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let now_str = now.to_rfc3339();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let new_id = generate_unique_id("tsk", |cand| store.tasks.iter().any(|t| t.id == cand));
    let mut suspended_task: Option<TaskFrame> = None;
    let mut depth = 0usize;
    let mut parent_task_id: Option<String> = None;

    if let Some(active_idx) = store.tasks.iter().position(|t| {
        t.status == TaskFrameStatus::Active
            && t.scope.eq_ignore_ascii_case(&scope)
            && t.conversation_id.eq_ignore_ascii_case(&conversation_id)
            && t.agent_id.eq_ignore_ascii_case(&agent_id)
    }) {
        // Gather live temp memory IDs associated with the suspended task before mutating.
        let active_id = store.tasks[active_idx].id.clone();
        let auto_temp_ids: Vec<String> = store
            .temp_memories
            .iter()
            .filter(|m| {
                !is_ts_expired(&m.expires_at, now)
                    && m.scope.eq_ignore_ascii_case(&scope)
                    && m.task_id.as_deref() == Some(active_id.as_str())
            })
            .map(|m| m.id.clone())
            .collect();

        let prev = &mut store.tasks[active_idx];
        prev.status = TaskFrameStatus::Suspended;
        prev.suspended_at = Some(now_str.clone());
        prev.updated_at = now_str.clone();
        prev.interrupted_by_task_id = Some(new_id.clone());
        if let Some(summary) = checkpoint_summary {
            prev.checkpoint_summary = Some(summary);
        }
        if let Some(reason) = interrupt_reason {
            prev.interrupt_reason = Some(reason);
        }
        for tid in auto_temp_ids.into_iter().chain(req.pin_temp_memory_ids.into_iter()) {
            let trimmed = tid.trim();
            if !trimmed.is_empty()
                && !prev.pinned_temp_memory_ids.iter().any(|x| x == trimmed)
                && prev.pinned_temp_memory_ids.len() < 64
            {
                prev.pinned_temp_memory_ids.push(trimmed.to_string());
            }
        }
        depth = prev.depth.saturating_add(1);
        parent_task_id = Some(prev.id.clone());
        suspended_task = Some(prev.clone());
    }

    let (topic_tokens, concept_tags) = extract_topic_signature(&new_title, &new_goal, &new_steps);

    let new_frame = TaskFrame {
        id: new_id.clone(),
        scope: scope.clone(),
        conversation_id: conversation_id.clone(),
        agent_id: agent_id.clone(),
        parent_task_id,
        title: new_title,
        goal: new_goal,
        topic_tokens,
        concept_tags,
        status: TaskFrameStatus::Active,
        priority: req.priority.unwrap_or(TaskPriority::High),
        depth,
        steps: new_steps,
        checkpoint_summary: None,
        pinned_temp_memory_ids: Vec::new(),
        subagent_ids: Vec::new(),
        interrupt_reason: None,
        interrupted_by_task_id: None,
        completion_summary: None,
        resume_count: 0,
        created_at: now_str.clone(),
        updated_at: now_str,
        suspended_at: None,
        resumed_at: None,
    };

    if let Some(agent) = store.agents.iter_mut().find(|a| {
        a.agent_id.eq_ignore_ascii_case(&agent_id) && a.scope.eq_ignore_ascii_case(&scope)
    }) {
        agent.active_task_id = Some(new_id);
        agent.updated_at = now.to_rfc3339();
    }

    store.tasks.push(new_frame.clone());
    let stack_depth = store
        .tasks
        .iter()
        .filter(|t| {
            matches!(t.status, TaskFrameStatus::Active | TaskFrameStatus::Suspended)
                && t.scope.eq_ignore_ascii_case(&scope)
                && t.conversation_id.eq_ignore_ascii_case(&conversation_id)
                && t.agent_id.eq_ignore_ascii_case(&agent_id)
        })
        .count();

    enforce_store_caps(&mut store, now);
    save_store(paths, &store)?;

    Ok(TaskInterruptResult {
        suspended_task,
        active_task: new_frame,
        stack_depth,
    })
}

/// Resume (pull back) a suspended task frame — either by explicit `task_id` or the most recently
/// suspended task in the stack — restoring its checkpoint, open steps, live temp memories, and subagents.
pub fn resume_task(
    paths: &StorePaths,
    req: TaskResumeRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<PullbackBriefing> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_ident(req.agent_id.as_deref(), DEFAULT_AGENT, "agent_id")?;
    let current_checkpoint = req
        .current_checkpoint_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_text(s, "current_checkpoint_summary", MAX_CONTENT_BYTES))
        .transpose()?;

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let now_str = now.to_rfc3339();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let target_idx = locate_suspended_task_idx(
        &store.tasks,
        req.task_id.as_deref(),
        &scope,
        &conversation_id,
        &agent_id,
    )
    .ok_or_else(|| anyhow!("no suspended task available to resume/pullback"))?;

    let target_scope = store.tasks[target_idx].scope.clone();
    ensure_scope_allowed(&target_scope, allowed_scopes)?;
    let target_conv = store.tasks[target_idx].conversation_id.clone();
    let target_agent = store.tasks[target_idx].agent_id.clone();
    let target_id = store.tasks[target_idx].id.clone();

    // Suspend any currently active sibling task on the same stack before resuming target.
    for (idx, task) in store.tasks.iter_mut().enumerate() {
        if idx != target_idx
            && task.status == TaskFrameStatus::Active
            && task.scope.eq_ignore_ascii_case(&target_scope)
            && task.conversation_id.eq_ignore_ascii_case(&target_conv)
            && task.agent_id.eq_ignore_ascii_case(&target_agent)
        {
            task.status = TaskFrameStatus::Suspended;
            task.suspended_at = Some(now_str.clone());
            task.updated_at = now_str.clone();
            if let Some(ref cp) = current_checkpoint {
                task.checkpoint_summary = Some(cp.clone());
            }
        }
    }

    {
        let task = &mut store.tasks[target_idx];
        task.status = TaskFrameStatus::Active;
        task.resumed_at = Some(now_str.clone());
        task.updated_at = now_str.clone();
        task.resume_count = task.resume_count.saturating_add(1);
    }

    if let Some(agent) = store.agents.iter_mut().find(|a| {
        a.agent_id.eq_ignore_ascii_case(&target_agent) && a.scope.eq_ignore_ascii_case(&target_scope)
    }) {
        agent.active_task_id = Some(target_id);
        agent.updated_at = now_str;
    }

    let briefing = build_pullback_briefing(&store, target_idx, now);
    save_store(paths, &store)?;
    Ok(briefing)
}

/// Complete the active (or specified) task, optionally discard its unpromoted temp memory, and
/// automatically pull back the top suspended parent/main task when `auto_pullback` is true.
pub fn complete_task(
    paths: &StorePaths,
    req: TaskCompleteRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TaskCompleteResult> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let conversation_id = validate_ident(
        req.conversation_id.as_deref(),
        DEFAULT_CONVERSATION,
        "conversation_id",
    )?;
    let agent_id = validate_ident(req.agent_id.as_deref(), DEFAULT_AGENT, "agent_id")?;
    let completion_summary = req
        .completion_summary
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_text(s, "completion_summary", MAX_CONTENT_BYTES))
        .transpose()?;

    let _guard = acquire_workspace_lock(paths)?;
    let now = Utc::now();
    let now_str = now.to_rfc3339();
    let mut store = load_store(paths)?;
    prune_expired_in_place(&mut store, now);

    let idx = locate_target_task_idx(
        &store.tasks,
        req.task_id.as_deref(),
        &scope,
        &conversation_id,
        &agent_id,
        TaskFrameStatus::Active,
    )
    .ok_or_else(|| anyhow!("no matching active task found to complete"))?;

    let target_scope = store.tasks[idx].scope.clone();
    ensure_scope_allowed(&target_scope, allowed_scopes)?;
    let target_conv = store.tasks[idx].conversation_id.clone();
    let target_agent = store.tasks[idx].agent_id.clone();
    let completed_id = store.tasks[idx].id.clone();

    {
        let task = &mut store.tasks[idx];
        task.status = TaskFrameStatus::Completed;
        task.completion_summary = completion_summary;
        task.updated_at = now_str.clone();
        for step in &mut task.steps {
            if matches!(step.status, TaskStepStatus::InProgress) {
                step.status = TaskStepStatus::Done;
            }
        }
    }
    let completed_task = store.tasks[idx].clone();

    let mut cleared_temp_count = 0usize;
    if req.clear_task_temp_memory {
        let before = store.temp_memories.len();
        store.temp_memories.retain(|m| {
            !(m.task_id.as_deref() == Some(completed_id.as_str())
                && m.promoted_memory_id.is_none()
                && m.scope.eq_ignore_ascii_case(&target_scope))
        });
        cleared_temp_count = before.saturating_sub(store.temp_memories.len());
    }

    let mut pullback: Option<PullbackBriefing> = None;
    let mut new_active_id: Option<String> = None;
    if req.auto_pullback {
        if let Some(next_idx) =
            locate_suspended_task_idx(&store.tasks, None, &target_scope, &target_conv, &target_agent)
        {
            {
                let next_task = &mut store.tasks[next_idx];
                next_task.status = TaskFrameStatus::Active;
                next_task.resumed_at = Some(now_str.clone());
                next_task.updated_at = now_str.clone();
                next_task.resume_count = next_task.resume_count.saturating_add(1);
                new_active_id = Some(next_task.id.clone());
            }
            pullback = Some(build_pullback_briefing(&store, next_idx, now));
        }
    }

    if let Some(agent) = store.agents.iter_mut().find(|a| {
        a.agent_id.eq_ignore_ascii_case(&target_agent) && a.scope.eq_ignore_ascii_case(&target_scope)
    }) {
        agent.active_task_id = new_active_id;
        agent.updated_at = now_str;
    }

    save_store(paths, &store)?;

    Ok(TaskCompleteResult {
        completed_task,
        cleared_temp_count,
        pullback,
    })
}

/// Inspect the current task stack (active task + ordered suspended stack + recent completed tasks).
pub fn get_task_stack_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    conversation_id: Option<&str>,
    agent_id: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<TaskStackView> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;
    let conv_filter = conversation_id
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let agent_filter = agent_id.map(str::trim).filter(|s| !s.is_empty());

    let mut active_task: Option<TaskFrame> = None;
    let mut suspended_stack: Vec<TaskFrame> = Vec::new();
    let mut completed_recent: Vec<TaskFrame> = Vec::new();

    for task in &store.tasks {
        if let Some(scopes) = effective_scopes.as_deref() {
            if !scopes.iter().any(|s| task.scope.eq_ignore_ascii_case(s)) {
                continue;
            }
        }
        if let Some(cid) = conv_filter {
            if !task.conversation_id.eq_ignore_ascii_case(cid) {
                continue;
            }
        }
        if let Some(aid) = agent_filter {
            if !task.agent_id.eq_ignore_ascii_case(aid) {
                continue;
            }
        }
        match task.status {
            TaskFrameStatus::Active => {
                if active_task
                    .as_ref()
                    .is_none_or(|cur| task.updated_at > cur.updated_at)
                {
                    active_task = Some(task.clone());
                }
            }
            TaskFrameStatus::Suspended => suspended_stack.push(task.clone()),
            TaskFrameStatus::Completed | TaskFrameStatus::Abandoned => {
                completed_recent.push(task.clone());
            }
        }
    }

    // Most recently suspended (highest depth / latest suspended_at) first (LIFO order).
    suspended_stack.sort_by(|a, b| {
        b.depth
            .cmp(&a.depth)
            .then_with(|| b.suspended_at.cmp(&a.suspended_at))
            .then_with(|| b.updated_at.cmp(&a.updated_at))
    });
    completed_recent.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    completed_recent.truncate(10);

    Ok(TaskStackView {
        scope: scope.unwrap_or(DEFAULT_SCOPE).to_string(),
        conversation_id: conv_filter.unwrap_or(DEFAULT_CONVERSATION).to_string(),
        agent_id: agent_filter.map(ToString::to_string),
        active_task,
        suspended_stack,
        completed_recent,
    })
}

/// Deterministic, zero-LLM bilingual (EN↔TH) topic-drift and pullback advisor.
///
/// Compares `req.message` against the active task AND any suspended tasks in the stack using:
/// - Lexical token overlap (`crate::rag::tokenizer::tokenize`)
/// - Cross-lingual 147-group concept bridge (`crate::rag::crosslingual`)
/// - Explicit bilingual tangent / interrupt cues ("เดี๋ยว", "นอกเรื่อง", "by the way", "quick question")
/// - Explicit bilingual return / pullback cues ("กลับไปเรื่องเดิม", "ทำต่อ", "back to", "resume")
pub fn check_topic_drift_scoped(
    paths: &StorePaths,
    req: &TopicDriftRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<TopicDriftAssessment> {
    let message = validate_and_redact_text(&req.message, "message", MAX_CONTENT_BYTES)?;
    let stack = get_task_stack_scoped(
        paths,
        req.scope.as_deref(),
        req.conversation_id.as_deref(),
        req.agent_id.as_deref(),
        allowed_scopes,
    )?;

    let use_thai = match req.lang.as_deref().map(str::trim) {
        Some(l) if l.eq_ignore_ascii_case("th") => true,
        Some(l) if l.eq_ignore_ascii_case("en") => false,
        _ => has_thai_script(&message),
    };

    let has_return_cue = contains_return_cue(&message);
    let has_tangent_cue = contains_tangent_cue(&message);

    // Check similarity against suspended tasks so returning to a paused goal is spotted immediately.
    let mut best_suspended: Option<(f64, &TaskFrame)> = None;
    for task in &stack.suspended_stack {
        let sim = compute_topic_similarity(&message, task);
        if best_suspended.is_none_or(|(best_sim, _)| sim > best_sim) {
            best_suspended = Some((sim, task));
        }
    }

    let Some(active) = stack.active_task.as_ref() else {
        if let Some((_, top_suspended)) = best_suspended.or_else(|| stack.suspended_stack.first().map(|t| (0.0, t))) {
            let prompt = format_drift_pullback_prompt(top_suspended, stack.suspended_stack.len(), use_thai);
            return Ok(TopicDriftAssessment {
                on_topic: false,
                similarity_score: 0.0,
                drift_level: DriftLevel::ReturnSignal,
                recommended_action: DriftRecommendedAction::PullbackToSuspended,
                active_task: None,
                suspended_stack: stack.suspended_stack.clone(),
                matched_suspended_task_id: Some(top_suspended.id.clone()),
                reason: "No active task, but suspended task(s) are waiting to be resumed.".to_string(),
                pullback_prompt: Some(prompt),
            });
        }
        return Ok(TopicDriftAssessment {
            on_topic: true,
            similarity_score: 1.0,
            drift_level: DriftLevel::Aligned,
            recommended_action: DriftRecommendedAction::None,
            active_task: None,
            suspended_stack: Vec::new(),
            matched_suspended_task_id: None,
            reason: "No active or suspended tasks in this conversation stack.".to_string(),
            pullback_prompt: None,
        });
    };

    let active_sim = compute_topic_similarity(&message, active);

    // Case 1: Explicit return signal OR strong match to a suspended parent task while on a side-quest.
    if !stack.suspended_stack.is_empty() {
        if has_return_cue {
            let target = best_suspended
                .filter(|(s, _)| *s >= 0.15)
                .map(|(_, t)| t)
                .unwrap_or(&stack.suspended_stack[0]);
            let prompt = format_drift_pullback_prompt(target, stack.suspended_stack.len(), use_thai);
            return Ok(TopicDriftAssessment {
                on_topic: false,
                similarity_score: active_sim,
                drift_level: DriftLevel::ReturnSignal,
                recommended_action: DriftRecommendedAction::PullbackToSuspended,
                active_task: Some(active.clone()),
                suspended_stack: stack.suspended_stack.clone(),
                matched_suspended_task_id: Some(target.id.clone()),
                reason: format!(
                    "Detected return/resume signal; suspended task '{}' ({}) is ready for pullback.",
                    target.title, target.id
                ),
                pullback_prompt: Some(prompt),
            });
        }
        if let Some((susp_sim, susp_task)) = best_suspended {
            if susp_sim >= 0.28 && susp_sim > active_sim + 0.12 {
                let prompt = format_drift_pullback_prompt(susp_task, stack.suspended_stack.len(), use_thai);
                return Ok(TopicDriftAssessment {
                    on_topic: false,
                    similarity_score: active_sim,
                    drift_level: DriftLevel::ReturnSignal,
                    recommended_action: DriftRecommendedAction::PullbackToSuspended,
                    active_task: Some(active.clone()),
                    suspended_stack: stack.suspended_stack.clone(),
                    matched_suspended_task_id: Some(susp_task.id.clone()),
                    reason: format!(
                        "Message aligns more closely with suspended task '{}' ({susp_sim:.2} vs active {active_sim:.2}).",
                        susp_task.title
                    ),
                    pullback_prompt: Some(prompt),
                });
            }
        }
    }

    // Case 2: Clear off-topic interrupt (explicit tangent cue + low overlap, or near-zero overlap on substantial turn).
    let msg_token_count = tokenize(&message).len();
    if (has_tangent_cue && active_sim < 0.25) || (msg_token_count >= 3 && active_sim < 0.08) {
        let reminder = format_drift_pullback_prompt(active, stack.suspended_stack.len() + 1, use_thai);
        return Ok(TopicDriftAssessment {
            on_topic: false,
            similarity_score: active_sim,
            drift_level: DriftLevel::OffTopicInterrupt,
            recommended_action: DriftRecommendedAction::SuggestInterrupt,
            active_task: Some(active.clone()),
            suspended_stack: stack.suspended_stack.clone(),
            matched_suspended_task_id: None,
            reason: format!(
                "Message appears off-topic relative to active task '{}' (similarity={active_sim:.2}); checkpoint & interrupt recommended so the main task is not forgotten.",
                active.title
            ),
            pullback_prompt: Some(reminder),
        });
    }

    // Case 3: Slight tangent (moderate-low overlap without explicit interrupt cue).
    if msg_token_count >= 3 && active_sim < 0.18 {
        let reminder = format_drift_pullback_prompt(active, stack.suspended_stack.len() + 1, use_thai);
        return Ok(TopicDriftAssessment {
            on_topic: false,
            similarity_score: active_sim,
            drift_level: DriftLevel::SlightTangent,
            recommended_action: DriftRecommendedAction::SuggestInterrupt,
            active_task: Some(active.clone()),
            suspended_stack: stack.suspended_stack.clone(),
            matched_suspended_task_id: None,
            reason: format!(
                "Possible tangent from active task '{}' (similarity={active_sim:.2}); keep checkpoint updated for easy pullback.",
                active.title
            ),
            pullback_prompt: Some(reminder),
        });
    }

    // Case 4: On-topic; if suspended tasks exist, still attach a gentle reminder of paused stack.
    let pullback_prompt = stack
        .suspended_stack
        .first()
        .map(|top| format_drift_pullback_prompt(top, stack.suspended_stack.len(), use_thai));
    Ok(TopicDriftAssessment {
        on_topic: true,
        similarity_score: active_sim.max(0.25),
        drift_level: DriftLevel::Aligned,
        recommended_action: DriftRecommendedAction::ContinueActive,
        active_task: Some(active.clone()),
        suspended_stack: stack.suspended_stack,
        matched_suspended_task_id: None,
        reason: format!("Message aligns with active task '{}' (similarity={active_sim:.2}).", active.title),
        pullback_prompt,
    })
}

/// Build a full scoped workspace overview: nested agent/subagent trees, ownership conflicts,
/// active & suspended tasks, and live temp memory counts. Strictly read-only.
pub fn workspace_overview_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    conversation_id: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<WorkspaceOverview> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;
    let now = Utc::now();
    let conv_filter = conversation_id.map(str::trim).filter(|s| !s.is_empty());

    let agents: Vec<AgentRecord> = store
        .agents
        .iter()
        .filter(|a| {
            !is_ts_expired(&a.expires_at, now)
                && effective_scopes
                    .as_deref()
                    .is_none_or(|sc| sc.iter().any(|s| a.scope.eq_ignore_ascii_case(s)))
                && conv_filter.is_none_or(|c| a.conversation_id.eq_ignore_ascii_case(c))
        })
        .cloned()
        .collect();

    let tasks: Vec<TaskFrame> = store
        .tasks
        .iter()
        .filter(|t| {
            effective_scopes
                .as_deref()
                .is_none_or(|sc| sc.iter().any(|s| t.scope.eq_ignore_ascii_case(s)))
                && conv_filter.is_none_or(|c| t.conversation_id.eq_ignore_ascii_case(c))
        })
        .cloned()
        .collect();

    let live_temps: Vec<&TempMemoryItem> = store
        .temp_memories
        .iter()
        .filter(|m| {
            !is_ts_expired(&m.expires_at, now)
                && m.promoted_memory_id.is_none()
                && effective_scopes
                    .as_deref()
                    .is_none_or(|sc| sc.iter().any(|s| m.scope.eq_ignore_ascii_case(s)))
                && conv_filter.is_none_or(|c| m.conversation_id.eq_ignore_ascii_case(c))
        })
        .collect();

    let ownership_conflicts = detect_all_ownership_conflicts(&agents);
    let agent_tree = build_agent_tree(&agents, &tasks, &live_temps);

    let active_agents_count = agents.iter().filter(|a| a.status.is_live()).count();
    let mut active_tasks: Vec<TaskFrame> = tasks
        .iter()
        .filter(|t| t.status == TaskFrameStatus::Active)
        .cloned()
        .collect();
    let mut suspended_tasks: Vec<TaskFrame> = tasks
        .iter()
        .filter(|t| t.status == TaskFrameStatus::Suspended)
        .cloned()
        .collect();

    active_tasks.sort_by(|a, b| b.updated_at.cmp(&a.updated_at));
    suspended_tasks.sort_by(|a, b| {
        b.depth
            .cmp(&a.depth)
            .then_with(|| b.suspended_at.cmp(&a.suspended_at))
    });

    Ok(WorkspaceOverview {
        scope: scope.map(ToString::to_string),
        conversation_id: conv_filter.map(ToString::to_string),
        active_agents_count,
        total_agents_count: agents.len(),
        ownership_conflicts,
        agent_tree,
        active_tasks,
        suspended_tasks,
        live_temp_memories_count: live_temps.len(),
    })
}

/// Strictly read-only helper used by `brain_start` to surface suspended/interrupted tasks waiting
/// for pullback without ever writing to disk.
pub fn list_suspended_task_reminders_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
    limit: usize,
) -> Result<Vec<SuspendedTaskReminder>> {
    let path = workspace_path(paths);
    if !path.is_file() {
        return Ok(Vec::new());
    }
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;

    let mut suspended: Vec<&TaskFrame> = store
        .tasks
        .iter()
        .filter(|t| {
            t.status == TaskFrameStatus::Suspended
                && effective_scopes
                    .as_deref()
                    .is_none_or(|sc| sc.iter().any(|s| t.scope.eq_ignore_ascii_case(s)))
        })
        .collect();

    suspended.sort_by(|a, b| {
        b.suspended_at
            .cmp(&a.suspended_at)
            .then_with(|| b.updated_at.cmp(&a.updated_at))
    });
    suspended.truncate(limit.max(1));

    Ok(suspended
        .into_iter()
        .map(|t| {
            let pending_steps_count = t
                .steps
                .iter()
                .filter(|s| matches!(s.status, TaskStepStatus::Pending | TaskStepStatus::InProgress | TaskStepStatus::Blocked))
                .count();
            SuspendedTaskReminder {
                task_id: t.id.clone(),
                scope: t.scope.clone(),
                conversation_id: t.conversation_id.clone(),
                agent_id: t.agent_id.clone(),
                title: t.title.clone(),
                checkpoint_summary: t.checkpoint_summary.clone(),
                pending_steps_count,
                interrupt_reason: t.interrupt_reason.clone(),
                suspended_at: t.suspended_at.clone(),
            }
        })
        .collect())
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn build_pullback_briefing(store: &WorkspaceStore, task_idx: usize, now: DateTime<Utc>) -> PullbackBriefing {
    let task = store.tasks[task_idx].clone();
    let remaining_steps: Vec<TaskStep> = task
        .steps
        .iter()
        .filter(|s| !matches!(s.status, TaskStepStatus::Done))
        .cloned()
        .collect();

    let pinned_set: HashSet<&str> = task
        .pinned_temp_memory_ids
        .iter()
        .map(String::as_str)
        .collect();
    let restored_temp_memories: Vec<TempMemoryItem> = store
        .temp_memories
        .iter()
        .filter(|m| {
            !is_ts_expired(&m.expires_at, now)
                && m.scope.eq_ignore_ascii_case(&task.scope)
                && (m.task_id.as_deref() == Some(task.id.as_str())
                    || pinned_set.contains(m.id.as_str()))
        })
        .cloned()
        .collect();

    let subagent_set: HashSet<String> = task
        .subagent_ids
        .iter()
        .map(|s| s.to_ascii_lowercase())
        .collect();
    let related_subagents: Vec<AgentRecord> = store
        .agents
        .iter()
        .filter(|a| {
            !is_ts_expired(&a.expires_at, now)
                && a.scope.eq_ignore_ascii_case(&task.scope)
                && (subagent_set.contains(&a.agent_id.to_ascii_lowercase())
                    || a.parent_agent_id
                        .as_deref()
                        .is_some_and(|p| p.eq_ignore_ascii_case(&task.agent_id)))
        })
        .cloned()
        .collect();

    let still_suspended_count = store
        .tasks
        .iter()
        .filter(|t| {
            t.status == TaskFrameStatus::Suspended
                && t.scope.eq_ignore_ascii_case(&task.scope)
                && t.conversation_id.eq_ignore_ascii_case(&task.conversation_id)
                && t.agent_id.eq_ignore_ascii_case(&task.agent_id)
        })
        .count();

    let next_step_en = remaining_steps
        .first()
        .map(|s| format!(" Next step: '{}'.", s.title))
        .unwrap_or_default();
    let cp_en = task
        .checkpoint_summary
        .as_deref()
        .map(|c| format!(" Checkpoint: {c}."))
        .unwrap_or_default();
    let pullback_prompt_en = format!(
        "[PULLBACK] Resuming task '{}' ({}): goal='{}'.{cp_en}{next_step_en} Restored {} temp note(s), {} subagent(s), {} suspended task(s) remaining.",
        task.title,
        task.id,
        truncate_chars(&task.goal, 220),
        restored_temp_memories.len(),
        related_subagents.len(),
        still_suspended_count
    );

    let next_step_th = remaining_steps
        .first()
        .map(|s| format!(" ขั้นตอนถัดไป: '{}'", s.title))
        .unwrap_or_default();
    let cp_th = task
        .checkpoint_summary
        .as_deref()
        .map(|c| format!(" จุดพักล่าสุด: {c}"))
        .unwrap_or_default();
    let pullback_prompt_th = format!(
        "[PULLBACK] กลับมาสานต่องาน '{}' ({}): เป้าหมาย='{}'{cp_th}{next_step_th} (กู้คืนความจำชั่วคราว {} รายการ, subagent {} ตัว, เหลืองานพักค้างอีก {} งาน)",
        task.title,
        task.id,
        truncate_chars(&task.goal, 220),
        restored_temp_memories.len(),
        related_subagents.len(),
        still_suspended_count
    );

    PullbackBriefing {
        resumed_task: task,
        remaining_steps,
        restored_temp_memories,
        related_subagents,
        still_suspended_count,
        pullback_prompt_en,
        pullback_prompt_th,
    }
}

fn format_drift_pullback_prompt(task: &TaskFrame, pending_count: usize, use_thai: bool) -> String {
    let next_step = task
        .steps
        .iter()
        .find(|s| !matches!(s.status, TaskStepStatus::Done))
        .map(|s| s.title.as_str());
    if use_thai {
        let cp = task
            .checkpoint_summary
            .as_deref()
            .map(|c| format!(" | จุดพัก: {c}"))
            .unwrap_or_default();
        let step = next_step
            .map(|s| format!(" | ขั้นต่อไป: {s}"))
            .unwrap_or_default();
        format!(
            "[PULLBACK REMINDER] อย่าลืมงานหลัก '{}' ({}) — เป้าหมาย: {}{cp}{step} (ค้างใน stack {pending_count} งาน)",
            task.title,
            task.id,
            truncate_chars(&task.goal, 180)
        )
    } else {
        let cp = task
            .checkpoint_summary
            .as_deref()
            .map(|c| format!(" | Checkpoint: {c}"))
            .unwrap_or_default();
        let step = next_step
            .map(|s| format!(" | Next step: {s}"))
            .unwrap_or_default();
        format!(
            "[PULLBACK REMINDER] Main task '{}' ({}) — Goal: {}{cp}{step} ({pending_count} task(s) on stack)",
            task.title,
            task.id,
            truncate_chars(&task.goal, 180)
        )
    }
}

fn extract_topic_signature(title: &str, goal: &str, steps: &[TaskStep]) -> (Vec<String>, Vec<String>) {
    let mut combined = String::with_capacity(title.len() + goal.len() + 128);
    combined.push_str(title);
    combined.push(' ');
    combined.push_str(goal);
    for step in steps.iter().take(16) {
        combined.push(' ');
        combined.push_str(&step.title);
    }
    let mut token_set: HashSet<String> = HashSet::new();
    let mut tokens: Vec<String> = Vec::new();
    for tok in tokenize(&combined) {
        if tok.chars().count() >= 2 && token_set.insert(tok.clone()) {
            tokens.push(tok);
            if tokens.len() >= 64 {
                break;
            }
        }
    }
    let mut concept_tags = extract_crosslingual_concept_tags(&combined);
    concept_tags.sort();
    concept_tags.dedup();
    (tokens, concept_tags)
}

fn compute_topic_similarity(message: &str, task: &TaskFrame) -> f64 {
    let msg_tokens: HashSet<String> = tokenize(message)
        .into_iter()
        .filter(|t| t.chars().count() >= 2)
        .collect();
    if msg_tokens.is_empty() {
        return 0.0;
    }

    let task_tokens: HashSet<&str> = task.topic_tokens.iter().map(String::as_str).collect();
    let lex_hits = msg_tokens
        .iter()
        .filter(|t| task_tokens.contains(t.as_str()))
        .count();
    let lex_denom = msg_tokens.len().min(task_tokens.len().max(1)).max(1);
    let lexical_score = (lex_hits as f64) / (lex_denom as f64);

    let msg_concepts: HashSet<String> = extract_crosslingual_concept_tags(message)
        .into_iter()
        .collect();
    let task_concepts: HashSet<&str> = task.concept_tags.iter().map(String::as_str).collect();
    let concept_score = if !msg_concepts.is_empty() && !task_concepts.is_empty() {
        let hits = msg_concepts
            .iter()
            .filter(|c| task_concepts.contains(c.as_str()))
            .count();
        (hits as f64) / (msg_concepts.len().min(task_concepts.len()).max(1) as f64)
    } else {
        0.0
    };

    let mut task_doc = String::with_capacity(task.title.len() + task.goal.len() + 2);
    task_doc.push_str(&task.title);
    task_doc.push(' ');
    task_doc.push_str(&task.goal);
    let xl_bridge = crosslingual_overlap_score(message, &task_doc);

    lexical_score
        .max(concept_score * 0.9)
        .max(xl_bridge)
        .clamp(0.0, 1.0)
}

fn contains_tangent_cue(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const EN_CUES: [&str; 12] = [
        "by the way",
        "btw",
        "quick question",
        "off topic",
        "off-topic",
        "side question",
        "hold on",
        "wait a sec",
        "interrupt",
        "before we continue",
        "unrelated",
        "different topic",
    ];
    const TH_CUES: [&str; 9] = [
        "นอกเรื่อง",
        "เดี๋ยวแป๊บ",
        "แป๊บนึง",
        "ขอแทรก",
        "ถามแทรก",
        "อีกเรื่อง",
        "คนละเรื่อง",
        "ขอถามเรื่องอื่น",
        "พักเรื่องนี้ก่อน",
    ];
    EN_CUES.iter().any(|c| lower.contains(c)) || TH_CUES.iter().any(|c| message.contains(c))
}

fn contains_return_cue(message: &str) -> bool {
    let lower = message.to_ascii_lowercase();
    const EN_CUES: [&str; 10] = [
        "back to",
        "return to",
        "resume",
        "pullback",
        "pull back",
        "continue where",
        "main task",
        "original task",
        "where were we",
        "go back to",
    ];
    const TH_CUES: [&str; 8] = [
        "กลับไปเรื่องเดิม",
        "กลับมาทำต่อ",
        "ทำต่อจากเดิม",
        "สานต่อ",
        "กลับไปงานหลัก",
        "เมื่อกี้ถึงไหน",
        "เรื่องเดิมต่อ",
        "กลับมาเรื่อง",
    ];
    EN_CUES.iter().any(|c| lower.contains(c)) || TH_CUES.iter().any(|c| message.contains(c))
}

fn resolve_parent_lineage(
    agents: &[AgentRecord],
    agent_id: &str,
    parent_agent_id: Option<&str>,
    scope: &str,
) -> Result<(String, usize)> {
    let Some(parent_id) = parent_agent_id else {
        return Ok((agent_id.to_string(), 0));
    };

    let mut visited: HashSet<String> = HashSet::new();
    visited.insert(agent_id.to_ascii_lowercase());
    let mut current = parent_id.to_string();
    let mut depth = 1usize;

    loop {
        if depth > MAX_SUBAGENT_DEPTH {
            bail!("subagent nesting depth exceeds limit of {MAX_SUBAGENT_DEPTH}");
        }
        if !visited.insert(current.to_ascii_lowercase()) {
            bail!("cycle detected in parent_agent_id chain involving '{current}'");
        }
        let parent_rec = agents.iter().find(|a| {
            a.agent_id.eq_ignore_ascii_case(&current) && a.scope.eq_ignore_ascii_case(scope)
        });
        match parent_rec {
            Some(rec) => match rec.parent_agent_id.as_deref() {
                Some(next_parent) => {
                    current = next_parent.to_string();
                    depth += 1;
                }
                None => return Ok((rec.agent_id.clone(), depth)),
            },
            None => {
                // Allow referencing a parent coordinator that hasn't explicitly registered yet.
                return Ok((current, depth));
            }
        }
    }
}

fn can_agent_view_temp_memory(
    agents: &[AgentRecord],
    requester_agent_id: &str,
    item: &TempMemoryItem,
) -> bool {
    if item.visibility == TempMemoryVisibility::Shared {
        return true;
    }
    if item.agent_id.eq_ignore_ascii_case(requester_agent_id) {
        return true;
    }
    // Check if requester is an ancestor (parent/coordinator) of the item's owner.
    if is_ancestor_of(agents, requester_agent_id, &item.agent_id, &item.scope) {
        return true;
    }
    // For Subtree visibility, descendants of the owner (or siblings under the same root) can read.
    if item.visibility == TempMemoryVisibility::Subtree {
        if is_ancestor_of(agents, &item.agent_id, requester_agent_id, &item.scope) {
            return true;
        }
    }
    false
}

fn is_ancestor_of(agents: &[AgentRecord], candidate_ancestor: &str, child: &str, scope: &str) -> bool {
    let mut current = child.to_string();
    let mut seen: HashSet<String> = HashSet::new();
    for _ in 0..=MAX_SUBAGENT_DEPTH {
        if !seen.insert(current.to_ascii_lowercase()) {
            return false;
        }
        let Some(rec) = agents.iter().find(|a| {
            a.agent_id.eq_ignore_ascii_case(&current) && a.scope.eq_ignore_ascii_case(scope)
        }) else {
            return false;
        };
        let Some(parent) = rec.parent_agent_id.as_deref() else {
            return false;
        };
        if parent.eq_ignore_ascii_case(candidate_ancestor) {
            return true;
        }
        current = parent.to_string();
    }
    false
}

fn detect_ownership_conflicts_for_agent(
    agents: &[AgentRecord],
    target: &AgentRecord,
) -> Vec<OwnershipConflict> {
    if !target.status.is_live() || target.owned_paths.is_empty() {
        return Vec::new();
    }
    let mut conflicts = Vec::new();
    for peer in agents {
        if !peer.status.is_live()
            || !peer.scope.eq_ignore_ascii_case(&target.scope)
            || peer.agent_id.eq_ignore_ascii_case(&target.agent_id)
        {
            continue;
        }
        for p in &target.owned_paths {
            for other in &peer.owned_paths {
                if paths_overlap(p, other) {
                    conflicts.push(OwnershipConflict {
                        path: p.clone(),
                        owner_agent_id: peer.agent_id.clone(),
                        conflicting_agent_id: target.agent_id.clone(),
                        scope: target.scope.clone(),
                    });
                }
            }
        }
    }
    conflicts
}

fn detect_all_ownership_conflicts(agents: &[AgentRecord]) -> Vec<OwnershipConflict> {
    let mut conflicts = Vec::new();
    for i in 0..agents.len() {
        if !agents[i].status.is_live() {
            continue;
        }
        for j in (i + 1)..agents.len() {
            if !agents[j].status.is_live()
                || !agents[i].scope.eq_ignore_ascii_case(&agents[j].scope)
            {
                continue;
            }
            for p in &agents[i].owned_paths {
                for other in &agents[j].owned_paths {
                    if paths_overlap(p, other) {
                        conflicts.push(OwnershipConflict {
                            path: p.clone(),
                            owner_agent_id: agents[i].agent_id.clone(),
                            conflicting_agent_id: agents[j].agent_id.clone(),
                            scope: agents[i].scope.clone(),
                        });
                    }
                }
            }
        }
    }
    conflicts
}

fn paths_overlap(a: &str, b: &str) -> bool {
    let na = normalize_owned_path(a);
    let nb = normalize_owned_path(b);
    if na.is_empty() || nb.is_empty() {
        return false;
    }
    if na == nb {
        return true;
    }
    let a_prefix = format!("{na}/");
    let b_prefix = format!("{nb}/");
    nb.starts_with(&a_prefix) || na.starts_with(&b_prefix)
}

fn normalize_owned_path(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

fn build_agent_tree(
    agents: &[AgentRecord],
    tasks: &[TaskFrame],
    live_temps: &[&TempMemoryItem],
) -> Vec<AgentTreeNode> {
    let mut by_key: BTreeMap<String, AgentRecord> = BTreeMap::new();
    for a in agents {
        by_key.insert(a.agent_id.to_ascii_lowercase(), a.clone());
    }

    let mut children_map: HashMap<String, Vec<String>> = HashMap::new();
    let mut roots: Vec<String> = Vec::new();
    for (key, a) in &by_key {
        let parent_key = a
            .parent_agent_id
            .as_deref()
            .map(str::to_ascii_lowercase)
            .filter(|pk| by_key.contains_key(pk) && pk != key);
        if let Some(pk) = parent_key {
            children_map.entry(pk).or_default().push(key.clone());
        } else {
            roots.push(key.clone());
        }
    }

    fn build_node(
        key: &str,
        by_key: &BTreeMap<String, AgentRecord>,
        children_map: &HashMap<String, Vec<String>>,
        tasks: &[TaskFrame],
        live_temps: &[&TempMemoryItem],
        visited: &mut HashSet<String>,
    ) -> Option<AgentTreeNode> {
        if !visited.insert(key.to_string()) {
            return None;
        }
        let agent = by_key.get(key)?.clone();
        let active_task_title = tasks
            .iter()
            .find(|t| {
                t.status == TaskFrameStatus::Active
                    && t.scope.eq_ignore_ascii_case(&agent.scope)
                    && t.agent_id.eq_ignore_ascii_case(&agent.agent_id)
            })
            .map(|t| t.title.clone());
        let suspended_task_count = tasks
            .iter()
            .filter(|t| {
                t.status == TaskFrameStatus::Suspended
                    && t.scope.eq_ignore_ascii_case(&agent.scope)
                    && t.agent_id.eq_ignore_ascii_case(&agent.agent_id)
            })
            .count();
        let temp_memory_count = live_temps
            .iter()
            .filter(|m| {
                m.scope.eq_ignore_ascii_case(&agent.scope)
                    && m.agent_id.eq_ignore_ascii_case(&agent.agent_id)
            })
            .count();

        let mut children = Vec::new();
        if let Some(child_keys) = children_map.get(key) {
            for ck in child_keys {
                if let Some(child_node) =
                    build_node(ck, by_key, children_map, tasks, live_temps, visited)
                {
                    children.push(child_node);
                }
            }
        }

        Some(AgentTreeNode {
            agent,
            active_task_title,
            suspended_task_count,
            temp_memory_count,
            children,
        })
    }

    let mut visited = HashSet::new();
    roots
        .iter()
        .filter_map(|rk| build_node(rk, &by_key, &children_map, tasks, live_temps, &mut visited))
        .collect()
}

fn locate_target_task_idx(
    tasks: &[TaskFrame],
    explicit_id: Option<&str>,
    scope: &str,
    conversation_id: &str,
    agent_id: &str,
    default_status: TaskFrameStatus,
) -> Option<usize> {
    if let Some(id) = explicit_id.map(str::trim).filter(|s| !s.is_empty()) {
        return tasks.iter().position(|t| t.id == id);
    }
    tasks
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.status == default_status
                && t.scope.eq_ignore_ascii_case(scope)
                && t.conversation_id.eq_ignore_ascii_case(conversation_id)
                && t.agent_id.eq_ignore_ascii_case(agent_id)
        })
        .max_by(|(_, a), (_, b)| a.updated_at.cmp(&b.updated_at))
        .map(|(idx, _)| idx)
}

fn locate_suspended_task_idx(
    tasks: &[TaskFrame],
    explicit_id: Option<&str>,
    scope: &str,
    conversation_id: &str,
    agent_id: &str,
) -> Option<usize> {
    if let Some(id) = explicit_id.map(str::trim).filter(|s| !s.is_empty()) {
        return tasks
            .iter()
            .position(|t| t.id == id && t.status == TaskFrameStatus::Suspended);
    }
    tasks
        .iter()
        .enumerate()
        .filter(|(_, t)| {
            t.status == TaskFrameStatus::Suspended
                && t.scope.eq_ignore_ascii_case(scope)
                && t.conversation_id.eq_ignore_ascii_case(conversation_id)
                && t.agent_id.eq_ignore_ascii_case(agent_id)
        })
        .max_by(|(_, a), (_, b)| {
            a.depth
                .cmp(&b.depth)
                .then_with(|| a.suspended_at.cmp(&b.suspended_at))
                .then_with(|| a.updated_at.cmp(&b.updated_at))
        })
        .map(|(idx, _)| idx)
}

// ============================================================================
// Validation, Redaction & Persistence
// ============================================================================

fn ensure_scope_allowed(scope: &str, allowed_scopes: Option<&[String]>) -> Result<()> {
    if let Some(allowed) = allowed_scopes {
        narrow_scopes(Some(scope), Some(allowed))?;
    }
    Ok(())
}

fn validate_scope(raw: Option<&str>) -> Result<String> {
    let s = raw.map(str::trim).unwrap_or("");
    if s.is_empty() {
        return Ok(DEFAULT_SCOPE.to_string());
    }
    if s.contains('\0') {
        bail!("scope must not contain NUL bytes");
    }
    if s.chars().count() > MAX_SCOPE_CHARS {
        bail!("scope exceeds maximum length of {MAX_SCOPE_CHARS} characters");
    }
    Ok(redact(s))
}

fn validate_ident(raw: Option<&str>, default_val: &str, field: &str) -> Result<String> {
    let s = raw.map(str::trim).unwrap_or("");
    if s.is_empty() {
        return Ok(default_val.to_string());
    }
    validate_required_ident(s, field)
}

fn validate_required_ident(raw: &str, field: &str) -> Result<String> {
    let s = raw.trim();
    if s.is_empty() {
        bail!("{field} must not be empty");
    }
    if s.contains('\0') {
        bail!("{field} must not contain NUL bytes");
    }
    if s.chars().count() > MAX_ID_CHARS {
        bail!("{field} exceeds maximum length of {MAX_ID_CHARS} characters");
    }
    Ok(redact(s))
}

fn validate_role(raw: Option<&str>) -> Result<String> {
    let s = raw.map(str::trim).unwrap_or("");
    if s.is_empty() {
        return Ok(DEFAULT_ROLE.to_string());
    }
    if s.contains('\0') {
        bail!("role must not contain NUL bytes");
    }
    if s.chars().count() > MAX_ROLE_CHARS {
        bail!("role exceeds maximum length of {MAX_ROLE_CHARS} characters");
    }
    Ok(redact(s))
}

fn validate_optional_path_field(raw: Option<&str>, field: &str, max_chars: usize) -> Result<Option<String>> {
    let Some(s) = raw.map(str::trim).filter(|v| !v.is_empty()) else {
        return Ok(None);
    };
    if s.contains('\0') {
        bail!("{field} must not contain NUL bytes");
    }
    if s.chars().count() > max_chars {
        bail!("{field} exceeds maximum length of {max_chars} characters");
    }
    Ok(Some(redact(s)))
}

fn validate_owned_paths(paths: &[String]) -> Result<Vec<String>> {
    if paths.len() > MAX_OWNED_PATHS {
        bail!("owned_paths exceeds maximum of {MAX_OWNED_PATHS} items");
    }
    let mut out = Vec::with_capacity(paths.len());
    let mut seen = HashSet::new();
    for raw in paths {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains('\0') {
            bail!("owned_paths entry must not contain NUL bytes");
        }
        if trimmed.chars().count() > MAX_OWNED_PATH_CHARS {
            bail!("owned_paths entry exceeds maximum length of {MAX_OWNED_PATH_CHARS} characters");
        }
        let cleaned = redact(trimmed);
        if seen.insert(cleaned.to_ascii_lowercase()) {
            out.push(cleaned);
        }
    }
    Ok(out)
}

fn validate_and_redact_text(raw: &str, field: &str, max_bytes: usize) -> Result<String> {
    if raw.contains('\0') {
        bail!("{field} must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("{field} must not be empty");
    }
    if trimmed.len() > max_bytes {
        bail!("{field} exceeds maximum size of {max_bytes} bytes");
    }
    Ok(redact(trimmed))
}

fn validate_and_redact_tags(tags: &[String]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut seen = HashSet::new();
    for raw in tags.iter().take(MAX_TAGS) {
        if raw.contains('\0') {
            bail!("tags must not contain NUL bytes");
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let redacted = truncate_chars(&redact(trimmed), MAX_TAG_CHARS);
        if seen.insert(redacted.to_ascii_lowercase()) {
            out.push(redacted);
        }
    }
    Ok(out)
}

fn sanitize_steps(steps: &[TaskStep]) -> Result<Vec<TaskStep>> {
    if steps.len() > MAX_STEPS_PER_TASK {
        bail!("steps exceeds maximum of {MAX_STEPS_PER_TASK} items");
    }
    let mut out = Vec::with_capacity(steps.len());
    for step in steps {
        let title = truncate_chars(
            &validate_and_redact_text(&step.title, "step.title", MAX_TITLE_CHARS * 4)?,
            MAX_TITLE_CHARS,
        );
        let owner_agent_id = step
            .owner_agent_id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| validate_required_ident(s, "step.owner_agent_id"))
            .transpose()?;
        let note = step
            .note
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| validate_and_redact_text(s, "step.note", 2048))
            .transpose()?;
        out.push(TaskStep {
            title,
            status: step.status,
            owner_agent_id,
            note,
        });
    }
    Ok(out)
}

fn generate_unique_id<F>(prefix: &str, mut exists: F) -> String
where
    F: FnMut(&str) -> bool,
{
    for _ in 0..8 {
        let hex = Uuid::new_v4().simple().to_string();
        let candidate = format!("{prefix}-{}", &hex[..12]);
        if !exists(&candidate) {
            return candidate;
        }
    }
    format!("{prefix}-{}", Uuid::new_v4().simple())
}

fn is_ts_expired(raw: &str, now: DateTime<Utc>) -> bool {
    DateTime::parse_from_rfc3339(raw)
        .map(|dt| dt.with_timezone(&Utc) <= now)
        .unwrap_or(true)
}

fn prune_expired_in_place(store: &mut WorkspaceStore, now: DateTime<Utc>) {
    store.agents.retain(|a| !is_ts_expired(&a.expires_at, now));
    store
        .temp_memories
        .retain(|m| !is_ts_expired(&m.expires_at, now));
}

fn enforce_store_caps(store: &mut WorkspaceStore, now: DateTime<Utc>) {
    prune_expired_in_place(store, now);

    if store.agents.len() > MAX_AGENTS {
        store.agents.sort_by(|a, b| {
            a.status
                .is_live()
                .cmp(&b.status.is_live())
                .then_with(|| a.updated_at.cmp(&b.updated_at))
        });
        let excess = store.agents.len() - MAX_AGENTS;
        store.agents.drain(0..excess);
    }

    if store.temp_memories.len() > MAX_TEMP_MEMORIES {
        store.temp_memories.sort_by(|a, b| {
            b.promoted_memory_id
                .is_some()
                .cmp(&a.promoted_memory_id.is_some())
                .then_with(|| a.updated_at.cmp(&b.updated_at))
        });
        let excess = store.temp_memories.len() - MAX_TEMP_MEMORIES;
        store.temp_memories.drain(0..excess);
    }

    if store.tasks.len() > MAX_TASK_FRAMES {
        store.tasks.sort_by(|a, b| {
            task_retention_rank(a.status)
                .cmp(&task_retention_rank(b.status))
                .then_with(|| a.updated_at.cmp(&b.updated_at))
        });
        let excess = store.tasks.len() - MAX_TASK_FRAMES;
        store.tasks.drain(0..excess);
    }
}

fn task_retention_rank(status: TaskFrameStatus) -> u8 {
    match status {
        TaskFrameStatus::Abandoned => 0,
        TaskFrameStatus::Completed => 1,
        TaskFrameStatus::Suspended => 2,
        TaskFrameStatus::Active => 3,
    }
}

fn acquire_workspace_lock(paths: &StorePaths) -> Result<WorkspaceWriteGuard> {
    let in_process = WORKSPACE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain)
        .with_context(|| format!("failed to create brain dir {}", paths.brain.display()))?;
    let lock_path = paths.brain.join(WORKSPACE_LOCK_FILE_NAME);
    let start = Instant::now();

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let _ = writeln!(f, "pid={}", std::process::id());
                return Ok(WorkspaceWriteGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_stale(&lock_path) {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() >= StdDuration::from_millis(WORKSPACE_LOCK_TIMEOUT_MS) {
                    bail!(
                        "timed out waiting for workspace lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(WORKSPACE_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire workspace lock {}", lock_path.display())
                });
            }
        }
    }
}

fn is_lock_stale(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(modified)
        .map(|age| age.as_secs() >= WORKSPACE_LOCK_STALE_SECS)
        .unwrap_or(false)
}

fn load_store(paths: &StorePaths) -> Result<WorkspaceStore> {
    let path = workspace_path(paths);
    if !path.is_file() {
        return Ok(WorkspaceStore::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat workspace store {}", path.display()))?;
    if meta.len() > MAX_WORKSPACE_FILE_BYTES {
        bail!(
            "workspace store {} exceeds safety ceiling of {} bytes",
            path.display(),
            MAX_WORKSPACE_FILE_BYTES
        );
    }
    let mut raw = String::new();
    File::open(&path)
        .with_context(|| format!("failed to open workspace store {}", path.display()))?
        .take(MAX_WORKSPACE_FILE_BYTES + 1)
        .read_to_string(&mut raw)
        .with_context(|| format!("failed to read workspace store {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(WorkspaceStore::default());
    }
    let store: WorkspaceStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse workspace store {}", path.display()))?;
    Ok(store)
}

fn save_store(paths: &StorePaths, store: &WorkspaceStore) -> Result<()> {
    let path = workspace_path(paths);
    let json = serde_json::to_string_pretty(store)
        .context("failed to serialize multi-agent workspace store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist workspace store {}", path.display()))?;
    Ok(())
}

#[allow(dead_code)]
fn cmp_task_recency_desc(a: &TaskFrame, b: &TaskFrame) -> Ordering {
    b.updated_at.cmp(&a.updated_at).then_with(|| a.id.cmp(&b.id))
}
