//! Structured Inter-Agent Typed Mailbox & Handoff Protocol (`<store>/brain/mailbox.json`).
//!
//! Phase 52 of PanyaForge's Living Brain OS. Provides durable, deterministic,
//! secret-redacted inter-agent messaging for multi-agent swarms and nested subagents:
//!
//! - **Typed Protocol Kinds:** `TaskHandoff`, `BlockerAlert`, `ReviewRequest`,
//!   `ArtifactReady`, `Ack`, and `StatusUpdate`.
//! - **Point-to-Point & Team Broadcast:** Direct delivery (`to_agent: Some(...)`) or
//!   namespace/scope broadcast (`to_agent: None`) with thread `correlation_id`,
//!   optional `reply_to_id`, priority levels (`Low`, `Normal`, `High`, `Critical`),
//!   and TTL expiry.
//! - **Explicit Delivery Receipts:** [`acknowledge_message`] records per-recipient
//!   [`AckReceipt`] entries (so one agent acknowledging a broadcast never hides it from
//!   other team members) and optionally emits a correlated `Ack` receipt reply.
//! - **Security & Bounded Storage:** Mandatory secret redaction via
//!   [`crate::redact::redact_secrets`] on subject, body, metadata, artifacts, and notes;
//!   strict NUL/empty/control-char validation; bounded mailbox cap evicting expired and
//!   oldest acknowledged messages first; fail-closed guest scope isolation via
//!   [`crate::brain::tokens::narrow_scopes`]; and atomic persistence guarded by a
//!   process-safe lock file (`mailbox.lock`).

use crate::brain::tokens::narrow_scopes;
use crate::config::{atomic_write, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use uuid::Uuid;

const MAILBOX_FILE_NAME: &str = "mailbox.json";
const MAILBOX_LOCK_FILE_NAME: &str = "mailbox.lock";
const MAILBOX_LOCK_RETRY_MS: u64 = 5;
const MAILBOX_LOCK_TIMEOUT_MS: u64 = 15_000;
const MAILBOX_LOCK_STALE_SECS: u64 = 30;
const MAX_MAILBOX_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAILBOX_SCHEMA_VERSION: u32 = 1;

const DEFAULT_SCOPE: &str = "default";
const MAX_ID_CHARS: usize = 128;
const MAX_SUBJECT_CHARS: usize = 240;
const MAX_BODY_BYTES: usize = 32 * 1024;
const MAX_ACK_NOTE_CHARS: usize = 512;
const MAX_METADATA_ENTRIES: usize = 32;
const MAX_METADATA_KEY_CHARS: usize = 64;
const MAX_METADATA_VAL_CHARS: usize = 512;
const MAX_ARTIFACTS: usize = 32;
const MAX_ARTIFACT_CHARS: usize = 260;

/// Maximum retained messages in `<store>/brain/mailbox.json`.
pub const MAX_MAILBOX_MESSAGES: usize = 1_000;
/// Default message TTL in seconds (4 hours).
pub const DEFAULT_MESSAGE_TTL_SECONDS: u64 = 14_400;
/// Minimum message TTL in seconds (1 second).
pub const MIN_MESSAGE_TTL_SECONDS: u64 = 1;
/// Maximum message TTL in seconds (7 days).
pub const MAX_MESSAGE_TTL_SECONDS: u64 = 604_800;

static MAILBOX_STORE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct MailboxLockGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for MailboxLockGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ============================================================================
// Data Models
// ============================================================================

/// Typed category of an inter-agent mailbox message.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MessageKind {
    TaskHandoff,
    BlockerAlert,
    ReviewRequest,
    ArtifactReady,
    Ack,
    #[default]
    StatusUpdate,
}

impl MessageKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::TaskHandoff => "task_handoff",
            Self::BlockerAlert => "blocker_alert",
            Self::ReviewRequest => "review_request",
            Self::ArtifactReady => "artifact_ready",
            Self::Ack => "ack",
            Self::StatusUpdate => "status_update",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "task_handoff" | "handoff" | "delegate" => Self::TaskHandoff,
            "blocker_alert" | "blocker" | "alert" | "blocked" => Self::BlockerAlert,
            "review_request" | "review" | "pr_review" => Self::ReviewRequest,
            "artifact_ready" | "artifact" | "deliverable" => Self::ArtifactReady,
            "ack" | "receipt" | "acknowledged" => Self::Ack,
            _ => Self::StatusUpdate,
        }
    }
}

/// Priority tier for mailbox message triage and delivery ordering.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MessagePriority {
    Low,
    #[default]
    Normal,
    High,
    Critical,
}

impl MessagePriority {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Low => "low",
            Self::Normal => "normal",
            Self::High => "high",
            Self::Critical => "critical",
        }
    }

    pub fn rank(self) -> u8 {
        match self {
            Self::Low => 0,
            Self::Normal => 1,
            Self::High => 2,
            Self::Critical => 3,
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw.trim().to_ascii_lowercase().as_str() {
            "low" | "p3" => Self::Low,
            "high" | "p1" => Self::High,
            "critical" | "urgent" | "p0" => Self::Critical,
            _ => Self::Normal,
        }
    }
}

/// Sorting strategy for mailbox polling queries.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum MailboxSortOrder {
    /// Highest priority first (`Critical` -> `Low`), then oldest-first FIFO within a priority tier.
    #[default]
    PriorityFifo,
    /// Newest messages first regardless of priority.
    NewestFirst,
    /// Strict chronological oldest-first order (ideal for threads).
    Chronological,
}

/// Delivery acknowledgment receipt recorded per acknowledging agent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AckReceipt {
    pub agent_id: String,
    pub acknowledged_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub note: Option<String>,
}

/// A single structured inter-agent mailbox message persisted in `<store>/brain/mailbox.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailboxMessage {
    pub id: String,
    pub scope: String,
    pub from_agent: String,
    /// `Some(agent_id)` for point-to-point delivery; `None` for namespace/team broadcast.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub to_agent: Option<String>,
    pub kind: MessageKind,
    pub priority: MessagePriority,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub correlation_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reply_to_id: Option<String>,
    pub subject: String,
    pub body: String,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub artifacts: Vec<String>,
    pub ttl_seconds: u64,
    pub created_at: String,
    pub expires_at: String,
    /// True once a point-to-point recipient acknowledges the message (for broadcasts, check `acked_by`).
    #[serde(default)]
    pub acked: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub acked_at: Option<String>,
    /// Per-agent delivery receipts keyed by canonical lowercase agent ID.
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub acked_by: BTreeMap<String, AckReceipt>,
}

impl MailboxMessage {
    /// Returns `true` if `agent_id` has already acknowledged this message.
    pub fn is_acked_by(&self, agent_id: &str) -> bool {
        let key = agent_id.trim().to_ascii_lowercase();
        self.acked_by.contains_key(&key)
    }

    /// Returns `true` if this message is a broadcast (`to_agent == None`).
    pub fn is_broadcast(&self) -> bool {
        self.to_agent.is_none()
    }
}

/// Request payload for sending a typed inter-agent message.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct SendMessageRequest {
    #[serde(default)]
    pub scope: Option<String>,
    pub from_agent: String,
    /// Target recipient agent ID, or `None` to broadcast to all agents in `scope`.
    #[serde(default)]
    pub to_agent: Option<String>,
    #[serde(default)]
    pub kind: MessageKind,
    #[serde(default)]
    pub priority: MessagePriority,
    #[serde(default)]
    pub correlation_id: Option<String>,
    #[serde(default)]
    pub reply_to_id: Option<String>,
    pub subject: String,
    pub body: String,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
    #[serde(default)]
    pub artifacts: Vec<String>,
    #[serde(default)]
    pub ttl_seconds: Option<u64>,
}

/// Result returned when sending a mailbox message.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SendMessageResult {
    pub message: MailboxMessage,
    pub redactions_applied: usize,
    pub evicted_count: usize,
    pub message_en: String,
    pub message_th: String,
}

/// Query filter for polling or listing inter-agent mailbox messages.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MailboxQuery {
    #[serde(default)]
    pub scope: Option<String>,
    /// When `Some`, returns point-to-point messages addressed to `agent_id` plus broadcasts in scope.
    #[serde(default)]
    pub agent_id: Option<String>,
    /// When `true` and `agent_id` is `Some`, also includes messages sent by `agent_id`.
    #[serde(default)]
    pub include_sent: bool,
    /// When `true`, omits messages already acknowledged (by `agent_id` if given, or globally).
    #[serde(default)]
    pub unread_only: bool,
    #[serde(default)]
    pub kind: Option<MessageKind>,
    #[serde(default)]
    pub min_priority: Option<MessagePriority>,
    #[serde(default)]
    pub correlation_id: Option<String>,
    #[serde(default)]
    pub include_expired: bool,
    #[serde(default)]
    pub sort_order: MailboxSortOrder,
    #[serde(default)]
    pub limit: Option<usize>,
}

/// Request payload for acknowledging a received mailbox message.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AcknowledgeMessageRequest {
    pub message_id: String,
    pub agent_id: String,
    #[serde(default)]
    pub note: Option<String>,
    /// When `true`, also emits a correlated `MessageKind::Ack` receipt back to `from_agent`.
    #[serde(default)]
    pub send_ack_reply: bool,
}

/// Result returned from [`acknowledge_message`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct AcknowledgeMessageResult {
    pub message: MailboxMessage,
    pub receipt: AckReceipt,
    pub already_acknowledged: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub ack_reply: Option<MailboxMessage>,
    pub message_en: String,
    pub message_th: String,
}

/// Summary statistics for an agent or scope mailbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct MailboxStats {
    pub total_live: usize,
    pub unread_count: usize,
    pub broadcast_count: usize,
    pub by_kind: BTreeMap<String, usize>,
    pub by_priority: BTreeMap<String, usize>,
    pub summary_en: String,
    pub summary_th: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MailboxStore {
    version: u32,
    #[serde(default)]
    messages: BTreeMap<String, MailboxMessage>,
}

impl Default for MailboxStore {
    fn default() -> Self {
        Self {
            version: MAILBOX_SCHEMA_VERSION,
            messages: BTreeMap::new(),
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Canonical storage path for the structured inter-agent mailbox (`<store>/brain/mailbox.json`).
pub fn mailbox_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(MAILBOX_FILE_NAME)
}

/// Send a typed, secret-redacted inter-agent message using `Utc::now()` and [`MAX_MAILBOX_MESSAGES`].
pub fn send_message(
    paths: &StorePaths,
    req: SendMessageRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<SendMessageResult> {
    send_message_with_cap_at(paths, req, allowed_scopes, MAX_MAILBOX_MESSAGES, Utc::now())
}

/// Send a typed, secret-redacted inter-agent message at explicit timestamp `now`.
pub fn send_message_at(
    paths: &StorePaths,
    req: SendMessageRequest,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<SendMessageResult> {
    send_message_with_cap_at(paths, req, allowed_scopes, MAX_MAILBOX_MESSAGES, now)
}

/// Send a message with an explicit bounded capacity `max_messages` and timestamp `now`.
///
/// Enforces fail-closed scope isolation, validates all inputs (rejecting NUL/empty/oversized
/// fields), applies mandatory secret redaction (`crate::redact::redact_secrets`), evicts
/// expired and oldest acknowledged messages when exceeding `max_messages.max(1)`, and persists
/// atomically.
pub fn send_message_with_cap_at(
    paths: &StorePaths,
    req: SendMessageRequest,
    allowed_scopes: Option<&[String]>,
    max_messages: usize,
    now: DateTime<Utc>,
) -> Result<SendMessageResult> {
    let cap = max_messages.max(1);
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;

    let mut total_redactions = 0usize;
    let (from_agent, r) = validate_and_redact_ident(&req.from_agent, "from_agent")?;
    total_redactions += r;

    let to_agent = match req.to_agent.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            let (clean, r2) = validate_and_redact_ident(raw, "to_agent")?;
            total_redactions += r2;
            Some(clean)
        }
        _ => None,
    };

    let correlation_id = match req.correlation_id.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            let (clean, r2) = validate_and_redact_ident(raw, "correlation_id")?;
            total_redactions += r2;
            Some(clean)
        }
        _ => None,
    };

    let reply_to_id = match req.reply_to_id.as_deref() {
        Some(raw) if !raw.trim().is_empty() => {
            let (clean, r2) = validate_and_redact_ident(raw, "reply_to_id")?;
            total_redactions += r2;
            Some(clean)
        }
        _ => None,
    };

    let (subject, r) = validate_and_redact_subject(&req.subject)?;
    total_redactions += r;

    let (body, r) = validate_and_redact_body(&req.body)?;
    total_redactions += r;

    let (metadata, r) = validate_and_redact_metadata(&req.metadata)?;
    total_redactions += r;

    let (artifacts, r) = validate_and_redact_artifacts(&req.artifacts)?;
    total_redactions += r;

    let ttl_seconds = req
        .ttl_seconds
        .unwrap_or(DEFAULT_MESSAGE_TTL_SECONDS)
        .clamp(MIN_MESSAGE_TTL_SECONDS, MAX_MESSAGE_TTL_SECONDS);
    let expires_dt = compute_expiry(now, ttl_seconds)?;

    let _guard = acquire_mailbox_lock(paths)?;
    let mut store = load_store(paths)?;

    let id = generate_unique_id("msg", |candidate| store.messages.contains_key(candidate));
    let message = MailboxMessage {
        id: id.clone(),
        scope: scope.clone(),
        from_agent: from_agent.clone(),
        to_agent: to_agent.clone(),
        kind: req.kind,
        priority: req.priority,
        correlation_id,
        reply_to_id,
        subject,
        body,
        metadata,
        artifacts,
        ttl_seconds,
        created_at: now.to_rfc3339(),
        expires_at: expires_dt.to_rfc3339(),
        acked: false,
        acked_at: None,
        acked_by: BTreeMap::new(),
    };

    store.messages.insert(id, message.clone());
    let evicted_count = enforce_mailbox_cap(&mut store.messages, cap, now);
    save_store(paths, &store)?;

    let target_en = to_agent
        .as_deref()
        .map(|t| format!("agent '{t}'"))
        .unwrap_or_else(|| format!("broadcast scope '{scope}'"));
    let target_th = to_agent
        .as_deref()
        .map(|t| format!("เอเจนต์ '{t}'"))
        .unwrap_or_else(|| format!("ประกาศทั้งทีมในขอบเขต '{scope}'"));

    Ok(SendMessageResult {
        message: message.clone(),
        redactions_applied: total_redactions,
        evicted_count,
        message_en: format!(
            "Delivered {} message '{}' ({}) from '{}' to {} (redactions={total_redactions}, evicted={evicted_count}).",
            message.kind.as_str(),
            message.id,
            message.priority.as_str(),
            from_agent,
            target_en
        ),
        message_th: format!(
            "ส่งข้อความประเภท {} รหัส '{}' ({}) จาก '{}' ไปยัง {} แล้ว (ปกปิดความลับ {total_redactions} จุด, เก็บกวาด {evicted_count} รายการ)",
            message.kind.as_str(),
            message.id,
            message.priority.as_str(),
            from_agent,
            target_th
        ),
    })
}

/// Poll/query mailbox messages using `Utc::now()`, enforcing fail-closed scope isolation.
pub fn poll_mailbox(
    paths: &StorePaths,
    query: &MailboxQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<MailboxMessage>> {
    poll_mailbox_at(paths, query, allowed_scopes, Utc::now())
}

/// Poll/query mailbox messages at explicit timestamp `now`, enforcing fail-closed scope isolation.
pub fn poll_mailbox_at(
    paths: &StorePaths,
    query: &MailboxQuery,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<Vec<MailboxMessage>> {
    let effective_scopes = narrow_scopes(query.scope.as_deref(), allowed_scopes)?;
    let agent_filter = query
        .agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_ident(s, "agent_id").map(|(v, _)| v))
        .transpose()?;
    let corr_filter = query
        .correlation_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_and_redact_ident(s, "correlation_id").map(|(v, _)| v))
        .transpose()?;

    let store = load_store(paths)?;
    let mut results: Vec<MailboxMessage> = store
        .messages
        .into_values()
        .filter(|msg| {
            if !query.include_expired && is_expired(&msg.expires_at, now) {
                return false;
            }
            if !scope_allows(effective_scopes.as_deref(), &msg.scope) {
                return false;
            }
            if let Some(kind) = query.kind {
                if msg.kind != kind {
                    return false;
                }
            }
            if let Some(min_prio) = query.min_priority {
                if msg.priority.rank() < min_prio.rank() {
                    return false;
                }
            }
            if let Some(ref corr) = corr_filter {
                if msg
                    .correlation_id
                    .as_deref()
                    .is_none_or(|c| !c.eq_ignore_ascii_case(corr))
                {
                    return false;
                }
            }
            if let Some(ref agent) = agent_filter {
                let addressed_to_agent = match msg.to_agent.as_deref() {
                    Some(target) => target.eq_ignore_ascii_case(agent),
                    // Broadcast messages in the allowed scope are visible to all agents in scope.
                    None => true,
                };
                let sent_by_agent =
                    query.include_sent && msg.from_agent.eq_ignore_ascii_case(agent);
                if !addressed_to_agent && !sent_by_agent {
                    return false;
                }
                if query.unread_only && msg.is_acked_by(agent) {
                    return false;
                }
            } else if query.unread_only && (msg.acked || !msg.acked_by.is_empty()) {
                return false;
            }
            true
        })
        .collect();

    sort_messages(&mut results, query.sort_order);
    if let Some(limit) = query.limit {
        results.truncate(limit.max(1));
    }
    Ok(results)
}

/// Fetch all messages in a correlated thread in chronological order, enforcing scope isolation.
pub fn get_thread_scoped(
    paths: &StorePaths,
    correlation_id: &str,
    scope: Option<&str>,
    include_expired: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<MailboxMessage>> {
    get_thread_scoped_at(
        paths,
        correlation_id,
        scope,
        include_expired,
        allowed_scopes,
        Utc::now(),
    )
}

/// Fetch all messages in a correlated thread at explicit timestamp `now`.
pub fn get_thread_scoped_at(
    paths: &StorePaths,
    correlation_id: &str,
    scope: Option<&str>,
    include_expired: bool,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<Vec<MailboxMessage>> {
    let (clean_corr, _) = validate_and_redact_ident(correlation_id, "correlation_id")?;
    poll_mailbox_at(
        paths,
        &MailboxQuery {
            scope: scope.map(ToString::to_string),
            correlation_id: Some(clean_corr),
            include_expired,
            sort_order: MailboxSortOrder::Chronological,
            ..Default::default()
        },
        allowed_scopes,
        now,
    )
}

/// Explicitly acknowledge receipt of a mailbox message using `Utc::now()`.
pub fn acknowledge_message(
    paths: &StorePaths,
    req: AcknowledgeMessageRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<AcknowledgeMessageResult> {
    acknowledge_message_at(paths, req, allowed_scopes, Utc::now())
}

/// Explicitly acknowledge receipt of a mailbox message at explicit timestamp `now`.
///
/// Enforces fail-closed scope isolation, verifies point-to-point recipient identity, records
/// a per-agent [`AckReceipt`], redacts secrets in `req.note`, and optionally emits a
/// correlated `MessageKind::Ack` receipt reply back to `from_agent`.
pub fn acknowledge_message_at(
    paths: &StorePaths,
    req: AcknowledgeMessageRequest,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<AcknowledgeMessageResult> {
    let (message_id, _) = validate_and_redact_ident(&req.message_id, "message_id")?;
    let (agent_id, _) = validate_and_redact_ident(&req.agent_id, "agent_id")?;
    let clean_note = validate_and_redact_ack_note(req.note.as_deref())?;

    if allowed_scopes.is_some_and(<[String]>::is_empty) {
        bail!("forbidden scope: guest token has no allowed scopes");
    }

    let _guard = acquire_mailbox_lock(paths)?;
    let mut store = load_store(paths)?;

    let target_msg = store
        .messages
        .get(&message_id)
        .ok_or_else(|| anyhow!("mailbox message not found: {message_id}"))?;

    // Fail-closed scope check BEFORE any mutation.
    ensure_scope_allowed(&target_msg.scope, allowed_scopes)?;

    if is_expired(&target_msg.expires_at, now) {
        bail!("mailbox message '{message_id}' has expired and cannot be acknowledged");
    }

    if let Some(ref intended_recipient) = target_msg.to_agent {
        if !intended_recipient.eq_ignore_ascii_case(&agent_id) {
            bail!(
                "forbidden: message '{message_id}' is addressed to '{intended_recipient}', not '{agent_id}'"
            );
        }
    }

    let agent_key = agent_id.to_ascii_lowercase();
    let now_str = now.to_rfc3339();
    let already_acknowledged;
    let receipt;
    let updated_msg;

    {
        let msg_mut = store
            .messages
            .get_mut(&message_id)
            .ok_or_else(|| anyhow!("mailbox message not found: {message_id}"))?;
        if let Some(existing_receipt) = msg_mut.acked_by.get(&agent_key) {
            already_acknowledged = true;
            receipt = existing_receipt.clone();
            updated_msg = msg_mut.clone();
        } else {
            already_acknowledged = false;
            let new_receipt = AckReceipt {
                agent_id: agent_id.clone(),
                acknowledged_at: now_str.clone(),
                note: clean_note.clone(),
            };
            msg_mut.acked_by.insert(agent_key, new_receipt.clone());
            if msg_mut.to_agent.is_some() {
                msg_mut.acked = true;
                msg_mut.acked_at = Some(now_str.clone());
            }
            receipt = new_receipt;
            updated_msg = msg_mut.clone();
        }
    }

    let mut ack_reply: Option<MailboxMessage> = None;
    if !already_acknowledged && req.send_ack_reply && updated_msg.kind != MessageKind::Ack {
        let reply_id = generate_unique_id("msg", |candidate| store.messages.contains_key(candidate));
        let reply_ttl = DEFAULT_MESSAGE_TTL_SECONDS;
        let reply_expires = compute_expiry(now, reply_ttl)?;
        let reply_body = match clean_note.as_deref() {
            Some(note) => format!(
                "Acknowledged message '{}' ({}): {}",
                updated_msg.id, updated_msg.subject, note
            ),
            None => format!(
                "Acknowledged message '{}' ({}).",
                updated_msg.id, updated_msg.subject
            ),
        };
        let reply = MailboxMessage {
            id: reply_id.clone(),
            scope: updated_msg.scope.clone(),
            from_agent: agent_id.clone(),
            to_agent: Some(updated_msg.from_agent.clone()),
            kind: MessageKind::Ack,
            priority: MessagePriority::Normal,
            correlation_id: updated_msg
                .correlation_id
                .clone()
                .or_else(|| Some(updated_msg.id.clone())),
            reply_to_id: Some(updated_msg.id.clone()),
            subject: truncate_utf8_chars(&format!("ACK: {}", updated_msg.subject), MAX_SUBJECT_CHARS),
            body: reply_body,
            metadata: BTreeMap::from([(
                "acked_message_id".to_string(),
                updated_msg.id.clone(),
            )]),
            artifacts: Vec::new(),
            ttl_seconds: reply_ttl,
            created_at: now_str,
            expires_at: reply_expires.to_rfc3339(),
            acked: false,
            acked_at: None,
            acked_by: BTreeMap::new(),
        };
        store.messages.insert(reply_id, reply.clone());
        enforce_mailbox_cap(&mut store.messages, MAX_MAILBOX_MESSAGES, now);
        ack_reply = Some(reply);
    }

    if !already_acknowledged {
        save_store(paths, &store)?;
    }

    let (message_en, message_th) = if already_acknowledged {
        (
            format!("Message '{message_id}' was already acknowledged by '{agent_id}'."),
            format!("ข้อความ '{message_id}' ได้รับการยืนยันรับทราบจาก '{agent_id}' ไปแล้วก่อนหน้านี้"),
        )
    } else {
        (
            format!("Agent '{agent_id}' acknowledged message '{message_id}'."),
            format!("เอเจนต์ '{agent_id}' ยืนยันรับทราบข้อความ '{message_id}' เรียบร้อยแล้ว"),
        )
    };

    Ok(AcknowledgeMessageResult {
        message: updated_msg,
        receipt,
        already_acknowledged,
        ack_reply,
        message_en,
        message_th,
    })
}

/// Remove all expired messages (`expires_at <= Utc::now()`) atomically and return removed count.
pub fn prune_expired_mailbox(paths: &StorePaths) -> Result<usize> {
    prune_expired_mailbox_at(paths, Utc::now())
}

/// Remove all expired messages at explicit timestamp `now` and return removed count.
pub fn prune_expired_mailbox_at(paths: &StorePaths, now: DateTime<Utc>) -> Result<usize> {
    let _guard = acquire_mailbox_lock(paths)?;
    let mut store = load_store(paths)?;
    let before = store.messages.len();
    store
        .messages
        .retain(|_, msg| !is_expired(&msg.expires_at, now));
    let removed = before.saturating_sub(store.messages.len());
    if removed > 0 {
        save_store(paths, &store)?;
    }
    Ok(removed)
}

/// Compute unread and total mailbox statistics for an optional scope/agent (strictly read-only).
pub fn mailbox_stats_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    agent_id: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<MailboxStats> {
    mailbox_stats_scoped_at(paths, scope, agent_id, allowed_scopes, Utc::now())
}

/// Compute mailbox statistics at explicit timestamp `now` (strictly read-only).
pub fn mailbox_stats_scoped_at(
    paths: &StorePaths,
    scope: Option<&str>,
    agent_id: Option<&str>,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<MailboxStats> {
    let messages = poll_mailbox_at(
        paths,
        &MailboxQuery {
            scope: scope.map(ToString::to_string),
            agent_id: agent_id.map(ToString::to_string),
            include_expired: false,
            ..Default::default()
        },
        allowed_scopes,
        now,
    )?;

    let mut unread_count = 0usize;
    let mut broadcast_count = 0usize;
    let mut by_kind: BTreeMap<String, usize> = BTreeMap::new();
    let mut by_priority: BTreeMap<String, usize> = BTreeMap::new();

    for msg in &messages {
        let is_unread = match agent_id.map(str::trim).filter(|s| !s.is_empty()) {
            Some(agent) => !msg.is_acked_by(agent),
            None => !msg.acked && msg.acked_by.is_empty(),
        };
        if is_unread {
            unread_count += 1;
        }
        if msg.is_broadcast() {
            broadcast_count += 1;
        }
        *by_kind.entry(msg.kind.as_str().to_string()).or_insert(0) += 1;
        *by_priority
            .entry(msg.priority.as_str().to_string())
            .or_insert(0) += 1;
    }

    let total_live = messages.len();
    Ok(MailboxStats {
        total_live,
        unread_count,
        broadcast_count,
        by_kind,
        by_priority,
        summary_en: format!(
            "Mailbox has {total_live} live message(s) ({unread_count} unread, {broadcast_count} broadcast)."
        ),
        summary_th: format!(
            "กล่องข้อความมีทั้งหมด {total_live} รายการ (ยังไม่อ่าน {unread_count} รายการ, ประกาศทีม {broadcast_count} รายการ)"
        ),
    })
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn sort_messages(messages: &mut [MailboxMessage], order: MailboxSortOrder) {
    match order {
        MailboxSortOrder::PriorityFifo => {
            messages.sort_by(|a, b| {
                b.priority
                    .rank()
                    .cmp(&a.priority.rank())
                    .then_with(|| a.created_at.cmp(&b.created_at))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
        MailboxSortOrder::NewestFirst => {
            messages.sort_by(|a, b| {
                b.created_at
                    .cmp(&a.created_at)
                    .then_with(|| b.priority.rank().cmp(&a.priority.rank()))
                    .then_with(|| a.id.cmp(&b.id))
            });
        }
        MailboxSortOrder::Chronological => {
            messages.sort_by(|a, b| a.created_at.cmp(&b.created_at).then_with(|| a.id.cmp(&b.id)));
        }
    }
}

/// Evict messages deterministically when `messages.len() > cap`:
/// 1. Expired messages first.
/// 2. Oldest fully acknowledged point-to-point messages (`acked == true`).
/// 3. Oldest partially acknowledged broadcast messages (`!acked_by.is_empty()`).
/// 4. Lowest-priority, oldest unacknowledged messages.
fn enforce_mailbox_cap(
    messages: &mut BTreeMap<String, MailboxMessage>,
    cap: usize,
    now: DateTime<Utc>,
) -> usize {
    let mut evicted = 0usize;

    // Step 1: always prune expired entries when over cap.
    if messages.len() > cap {
        let before = messages.len();
        messages.retain(|_, m| !is_expired(&m.expires_at, now));
        evicted += before.saturating_sub(messages.len());
    }

    if messages.len() <= cap {
        return evicted;
    }

    // Step 2-4: rank remaining messages deterministically for eviction.
    let excess = messages.len() - cap;
    let mut candidates: Vec<(u8, u8, String, String)> = messages
        .values()
        .map(|m| {
            let tier: u8 = if m.acked {
                0
            } else if !m.acked_by.is_empty() {
                1
            } else {
                2
            };
            let prio_rank = if tier == 2 { m.priority.rank() } else { 0 };
            (tier, prio_rank, m.created_at.clone(), m.id.clone())
        })
        .collect();

    candidates.sort();
    for (_, _, _, id) in candidates.into_iter().take(excess) {
        if messages.remove(&id).is_some() {
            evicted += 1;
        }
    }

    evicted
}

fn compute_expiry(now: DateTime<Utc>, ttl_seconds: u64) -> Result<DateTime<Utc>> {
    let secs = i64::try_from(ttl_seconds)
        .map_err(|_| anyhow!("ttl_seconds {ttl_seconds} exceeds i64 range"))?;
    let dur = Duration::try_seconds(secs)
        .ok_or_else(|| anyhow!("ttl_seconds {ttl_seconds} is out of duration range"))?;
    now.checked_add_signed(dur)
        .ok_or_else(|| anyhow!("ttl_seconds {ttl_seconds} overflows timestamp range"))
}

fn is_expired(raw_ts: &str, now: DateTime<Utc>) -> bool {
    DateTime::parse_from_rfc3339(raw_ts)
        .map(|dt| dt.with_timezone(&Utc) <= now)
        .unwrap_or(true)
}

fn ensure_scope_allowed(scope: &str, allowed_scopes: Option<&[String]>) -> Result<()> {
    if let Some(allowed) = allowed_scopes {
        let _ = narrow_scopes(Some(scope), Some(allowed))?;
    }
    Ok(())
}

fn scope_allows(effective_scopes: Option<&[String]>, scope: &str) -> bool {
    match effective_scopes {
        None => true,
        Some(allowed) => allowed
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(scope)),
    }
}

fn validate_scope(raw: Option<&str>) -> Result<String> {
    let trimmed = raw.map(str::trim).unwrap_or("");
    if trimmed.is_empty() {
        return Ok(DEFAULT_SCOPE.to_string());
    }
    let validated = narrow_scopes(Some(trimmed), None)?;
    validated
        .and_then(|mut v| v.pop())
        .ok_or_else(|| anyhow!("invalid scope: {trimmed:?}"))
}

fn validate_and_redact_ident(raw: &str, field: &str) -> Result<(String, usize)> {
    if raw.chars().any(is_disallowed_ident_char) {
        bail!("{field} must not contain NUL, control, line-separator, or BiDi/zero-width characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("{field} must not be empty");
    }
    if trimmed.chars().count() > MAX_ID_CHARS {
        bail!("{field} exceeds maximum length of {MAX_ID_CHARS} characters");
    }
    Ok(redact_secrets(trimmed))
}

fn validate_and_redact_subject(raw: &str) -> Result<(String, usize)> {
    if raw.chars().any(is_disallowed_ident_char) {
        bail!("subject must not contain NUL, control, line-separator, or BiDi/zero-width characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("subject must not be empty");
    }
    if trimmed.chars().count() > MAX_SUBJECT_CHARS {
        bail!("subject exceeds maximum length of {MAX_SUBJECT_CHARS} characters");
    }
    Ok(redact_secrets(trimmed))
}

fn validate_and_redact_body(raw: &str) -> Result<(String, usize)> {
    if raw.contains('\0') {
        bail!("body must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("body must not be empty");
    }
    if trimmed.len() > MAX_BODY_BYTES {
        bail!("body exceeds maximum size of {MAX_BODY_BYTES} bytes");
    }
    Ok(redact_secrets(trimmed))
}

fn validate_and_redact_ack_note(raw: Option<&str>) -> Result<Option<String>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    if s.contains('\0') {
        bail!("ack note must not contain NUL bytes");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_ACK_NOTE_CHARS {
        bail!("ack note exceeds maximum length of {MAX_ACK_NOTE_CHARS} characters");
    }
    let (redacted, _) = redact_secrets(trimmed);
    Ok(Some(redacted))
}

fn validate_and_redact_metadata(
    raw: &BTreeMap<String, String>,
) -> Result<(BTreeMap<String, String>, usize)> {
    if raw.len() > MAX_METADATA_ENTRIES {
        bail!("metadata exceeds maximum of {MAX_METADATA_ENTRIES} entries");
    }
    let mut out = BTreeMap::new();
    let mut total_redactions = 0usize;
    for (k, v) in raw {
        if k.chars().any(is_disallowed_ident_char) || v.contains('\0') {
            bail!("metadata keys must not contain NUL/control chars and values must not contain NUL");
        }
        let ck = k.trim();
        if ck.is_empty() {
            continue;
        }
        if ck.chars().count() > MAX_METADATA_KEY_CHARS {
            bail!("metadata key exceeds maximum length of {MAX_METADATA_KEY_CHARS} characters");
        }
        let cv = v.trim();
        if cv.chars().count() > MAX_METADATA_VAL_CHARS {
            bail!("metadata value exceeds maximum length of {MAX_METADATA_VAL_CHARS} characters");
        }
        let (rk, r1) = redact_secrets(ck);
        let (rv, r2) = redact_secrets(cv);
        total_redactions += r1 + r2;
        out.insert(rk, rv);
    }
    Ok((out, total_redactions))
}

fn validate_and_redact_artifacts(raw: &[String]) -> Result<(Vec<String>, usize)> {
    if raw.len() > MAX_ARTIFACTS {
        bail!("artifacts exceeds maximum of {MAX_ARTIFACTS} entries");
    }
    let mut seen: BTreeSet<String> = BTreeSet::new();
    let mut total_redactions = 0usize;
    for item in raw {
        if item.chars().any(is_disallowed_ident_char) {
            bail!("artifact entry must not contain NUL, control, or BiDi characters");
        }
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().count() > MAX_ARTIFACT_CHARS {
            bail!("artifact entry exceeds maximum length of {MAX_ARTIFACT_CHARS} characters");
        }
        let (redacted, r) = redact_secrets(trimmed);
        total_redactions += r;
        seen.insert(redacted);
    }
    Ok((seen.into_iter().collect(), total_redactions))
}

fn is_disallowed_ident_char(ch: char) -> bool {
    ch == '\0'
        || ch.is_control()
        || matches!(
            ch,
            '\u{00AD}'
                | '\u{034F}'
                | '\u{061C}'
                | '\u{180E}'
                | '\u{200B}'..='\u{200F}'
                | '\u{2028}'..='\u{202E}'
                | '\u{2060}'..='\u{2064}'
                | '\u{2066}'..='\u{2069}'
                | '\u{FEFF}'
        )
}

fn truncate_utf8_chars(s: &str, max_chars: usize) -> String {
    s.chars().take(max_chars).collect()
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

fn acquire_mailbox_lock(paths: &StorePaths) -> Result<MailboxLockGuard> {
    let in_process = MAILBOX_STORE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain)
        .with_context(|| format!("failed to create brain dir {}", paths.brain.display()))?;
    let lock_path = paths.brain.join(MAILBOX_LOCK_FILE_NAME);
    let start = Instant::now();

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let _ = writeln!(f, "pid={}", std::process::id());
                return Ok(MailboxLockGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_stale(&lock_path) {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() >= StdDuration::from_millis(MAILBOX_LOCK_TIMEOUT_MS) {
                    bail!(
                        "timed out waiting for mailbox lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(MAILBOX_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire mailbox lock {}", lock_path.display())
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
        .map(|age| age.as_secs() >= MAILBOX_LOCK_STALE_SECS)
        .unwrap_or(false)
}

fn load_store(paths: &StorePaths) -> Result<MailboxStore> {
    let path = mailbox_path(paths);
    if !path.is_file() {
        return Ok(MailboxStore::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat mailbox store {}", path.display()))?;
    if meta.len() > MAX_MAILBOX_FILE_BYTES {
        bail!(
            "mailbox store {} exceeds safety ceiling of {} bytes",
            path.display(),
            MAX_MAILBOX_FILE_BYTES
        );
    }
    let mut raw = String::new();
    File::open(&path)
        .with_context(|| format!("failed to open mailbox store {}", path.display()))?
        .take(MAX_MAILBOX_FILE_BYTES + 1)
        .read_to_string(&mut raw)
        .with_context(|| format!("failed to read mailbox store {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(MailboxStore::default());
    }
    let store: MailboxStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse mailbox store {}", path.display()))?;
    Ok(store)
}

fn save_store(paths: &StorePaths, store: &MailboxStore) -> Result<()> {
    let path = mailbox_path(paths);
    let json = serde_json::to_string_pretty(store)
        .context("failed to serialize inter-agent mailbox store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist mailbox store {}", path.display()))?;
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn test_paths() -> (tempfile::TempDir, StorePaths) {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure_dirs");
        (dir, paths)
    }

    #[test]
    fn test_handoff_redaction_and_ack_reply() {
        let (_dir, paths) = test_paths();
        let t0 = Utc::now();

        let sent = send_message_at(
            &paths,
            SendMessageRequest {
                scope: Some("eng".into()),
                from_agent: "sa-01".into(),
                to_agent: Some("sa-02".into()),
                kind: MessageKind::TaskHandoff,
                priority: MessagePriority::High,
                correlation_id: Some("thread-42".into()),
                subject: "Handoff with key sk-proj1234567890abcdefghijkl".into(),
                body: "Use postgres://admin:supersecretpass@db.internal:5432/app".into(),
                metadata: BTreeMap::from([(
                    "token".into(),
                    "ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890".into(),
                )]),
                artifacts: vec!["src/brain/lease_arbiter.rs".into()],
                ttl_seconds: Some(300),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();

        assert!(sent.redactions_applied >= 3);
        assert!(!sent.message.subject.contains("sk-proj"));
        assert!(!sent.message.body.contains("supersecretpass"));
        assert!(sent.message.body.contains("[REDACTED]"));
        assert_eq!(sent.message.metadata.get("token").unwrap(), "[REDACTED]");

        // Wrong recipient cannot acknowledge point-to-point message.
        assert!(acknowledge_message_at(
            &paths,
            AcknowledgeMessageRequest {
                message_id: sent.message.id.clone(),
                agent_id: "sa-99".into(),
                ..Default::default()
            },
            None,
            t0,
        )
        .is_err());

        // Intended recipient acknowledges and emits correlated Ack reply.
        let acked = acknowledge_message_at(
            &paths,
            AcknowledgeMessageRequest {
                message_id: sent.message.id.clone(),
                agent_id: "sa-02".into(),
                note: Some("Received and taking ownership".into()),
                send_ack_reply: true,
            },
            None,
            t0 + Duration::seconds(5),
        )
        .unwrap();

        assert!(!acked.already_acknowledged);
        assert!(acked.message.acked);
        let reply = acked.ack_reply.expect("ack reply emitted");
        assert_eq!(reply.kind, MessageKind::Ack);
        assert_eq!(reply.to_agent.as_deref(), Some("sa-01"));
        assert_eq!(reply.correlation_id.as_deref(), Some("thread-42"));

        let thread = get_thread_scoped_at(
            &paths,
            "thread-42",
            Some("eng"),
            false,
            None,
            t0 + Duration::seconds(10),
        )
        .unwrap();
        assert_eq!(thread.len(), 2);
        assert_eq!(thread[0].kind, MessageKind::TaskHandoff);
        assert_eq!(thread[1].kind, MessageKind::Ack);
    }

    #[test]
    fn test_broadcast_per_agent_unread_and_cap_eviction() {
        let (_dir, paths) = test_paths();
        let t0 = Utc::now();

        let bcast = send_message_with_cap_at(
            &paths,
            SendMessageRequest {
                scope: Some("team".into()),
                from_agent: "lead".into(),
                to_agent: None,
                kind: MessageKind::BlockerAlert,
                priority: MessagePriority::Critical,
                subject: "Build red on main".into(),
                body: "Pause merges until CI is green.".into(),
                ttl_seconds: Some(600),
                ..Default::default()
            },
            None,
            3,
            t0,
        )
        .unwrap();

        // Both agent-1 and agent-2 see the broadcast as unread.
        for agent in ["agent-1", "agent-2"] {
            let unread = poll_mailbox_at(
                &paths,
                &MailboxQuery {
                    scope: Some("team".into()),
                    agent_id: Some(agent.into()),
                    unread_only: true,
                    ..Default::default()
                },
                None,
                t0,
            )
            .unwrap();
            assert_eq!(unread.len(), 1);
            assert_eq!(unread[0].id, bcast.message.id);
        }

        // agent-1 acks the broadcast -> unread for agent-1 becomes 0, still 1 for agent-2!
        acknowledge_message_at(
            &paths,
            AcknowledgeMessageRequest {
                message_id: bcast.message.id.clone(),
                agent_id: "agent-1".into(),
                ..Default::default()
            },
            None,
            t0 + Duration::seconds(1),
        )
        .unwrap();

        let unread_1 = poll_mailbox_at(
            &paths,
            &MailboxQuery {
                scope: Some("team".into()),
                agent_id: Some("agent-1".into()),
                unread_only: true,
                ..Default::default()
            },
            None,
            t0 + Duration::seconds(2),
        )
        .unwrap();
        assert!(unread_1.is_empty());

        let unread_2 = poll_mailbox_at(
            &paths,
            &MailboxQuery {
                scope: Some("team".into()),
                agent_id: Some("agent-2".into()),
                unread_only: true,
                ..Default::default()
            },
            None,
            t0 + Duration::seconds(2),
        )
        .unwrap();
        assert_eq!(unread_2.len(), 1);

        // Send an acked P2P message + 2 more messages with cap=3 to verify oldest acked evicted first.
        let m2 = send_message_with_cap_at(
            &paths,
            SendMessageRequest {
                scope: Some("team".into()),
                from_agent: "lead".into(),
                to_agent: Some("agent-1".into()),
                kind: MessageKind::StatusUpdate,
                priority: MessagePriority::Low,
                subject: "Old acked status".into(),
                body: "Already handled.".into(),
                ttl_seconds: Some(600),
                ..Default::default()
            },
            None,
            3,
            t0 + Duration::seconds(3),
        )
        .unwrap();
        acknowledge_message_at(
            &paths,
            AcknowledgeMessageRequest {
                message_id: m2.message.id.clone(),
                agent_id: "agent-1".into(),
                ..Default::default()
            },
            None,
            t0 + Duration::seconds(4),
        )
        .unwrap();

        let _m3 = send_message_with_cap_at(
            &paths,
            SendMessageRequest {
                scope: Some("team".into()),
                from_agent: "lead".into(),
                to_agent: Some("agent-2".into()),
                kind: MessageKind::ReviewRequest,
                priority: MessagePriority::Normal,
                subject: "Review PR 1".into(),
                body: "Please check.".into(),
                ttl_seconds: Some(600),
                ..Default::default()
            },
            None,
            3,
            t0 + Duration::seconds(5),
        )
        .unwrap();

        // 4th message triggers cap=3 eviction -> fully-acked `m2` must be evicted first!
        let m4 = send_message_with_cap_at(
            &paths,
            SendMessageRequest {
                scope: Some("team".into()),
                from_agent: "lead".into(),
                to_agent: Some("agent-2".into()),
                kind: MessageKind::ArtifactReady,
                priority: MessagePriority::High,
                subject: "Binary built".into(),
                body: "Ready for smoke test.".into(),
                ttl_seconds: Some(600),
                ..Default::default()
            },
            None,
            3,
            t0 + Duration::seconds(6),
        )
        .unwrap();
        assert_eq!(m4.evicted_count, 1);

        let all = poll_mailbox_at(
            &paths,
            &MailboxQuery {
                scope: Some("team".into()),
                ..Default::default()
            },
            None,
            t0 + Duration::seconds(7),
        )
        .unwrap();
        assert_eq!(all.len(), 3);
        assert!(all.iter().all(|m| m.id != m2.message.id));
    }

    #[test]
    fn test_validation_rejects_nul_and_empty_fields() {
        let (_dir, paths) = test_paths();
        let t0 = Utc::now();

        assert!(send_message_at(
            &paths,
            SendMessageRequest {
                from_agent: "".into(),
                subject: "ok".into(),
                body: "ok".into(),
                ..Default::default()
            },
            None,
            t0,
        )
        .is_err());

        assert!(send_message_at(
            &paths,
            SendMessageRequest {
                from_agent: "a1".into(),
                subject: "bad\0subject".into(),
                body: "ok".into(),
                ..Default::default()
            },
            None,
            t0,
        )
        .is_err());

        assert!(send_message_at(
            &paths,
            SendMessageRequest {
                from_agent: "a1".into(),
                subject: "ok".into(),
                body: "bad\0body".into(),
                ..Default::default()
            },
            None,
            t0,
        )
        .is_err());
    }
}
