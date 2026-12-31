//! Distributed File & Resource Lease Arbitration (`<store>/brain/leases.json`).
//!
//! Phase 51 of PanyaForge's Living Brain OS. Provides deterministic, process-safe
//! multi-agent file and resource lease coordination:
//!
//! - **Exclusive & Shared-Read Leases:** Multiple agents may concurrently hold `Shared`
//!   read leases on the same or overlapping paths, while `Exclusive` write leases require
//!   strict isolation against all overlapping `Exclusive` and `Shared` leases in the same scope.
//! - **Monotonic Fencing Tokens:** Every successful acquisition or lease upgrade allocates a
//!   strictly increasing `fencing_token: u64` persisted in `leases.json` to prevent stale-writer
//!   split-brain after lease expiry or force-release.
//! - **TTL-Bounded Auto-Reclamation:** Every lease carries `ttl_seconds` and `expires_at`;
//!   expired leases and wait entries are automatically reclaimed on mutations and via
//!   [`sweep_expired`].
//! - **Deterministic Deadlock / Cycle Detection:** When agents queue for contested resources,
//!   a deterministic wait-for graph (`BTreeMap`/`BTreeSet`) detects cycles before enqueueing
//!   and rejects wait cycles deterministically with bilingual EN+TH diagnostics.
//! - **Security & Isolation:** Enforces fail-closed scope isolation via
//!   [`crate::brain::tokens::narrow_scopes`], path normalization rejecting `..`, NUL,
//!   control, and BiDi/zero-width characters, secret redaction via
//!   [`crate::redact::redact_secrets`], and atomic JSON persistence guarded by an
//!   in-process mutex + process-safe lock file (`leases.lock`).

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

const LEASES_FILE_NAME: &str = "leases.json";
const LEASES_LOCK_FILE_NAME: &str = "leases.lock";
const LEASES_LOCK_RETRY_MS: u64 = 5;
const LEASES_LOCK_TIMEOUT_MS: u64 = 15_000;
const LEASES_LOCK_STALE_SECS: u64 = 30;
const MAX_LEASES_FILE_BYTES: u64 = 16 * 1024 * 1024;
const LEASES_SCHEMA_VERSION: u32 = 1;

const DEFAULT_SCOPE: &str = "default";
const MAX_ID_CHARS: usize = 128;
const MAX_RESOURCE_CHARS: usize = 260;
const MAX_REASON_CHARS: usize = 512;
const MAX_METADATA_ENTRIES: usize = 32;
const MAX_METADATA_KEY_CHARS: usize = 64;
const MAX_METADATA_VAL_CHARS: usize = 256;

/// Default lease TTL in seconds (5 minutes).
pub const DEFAULT_LEASE_TTL_SECONDS: u64 = 300;
/// Minimum lease TTL in seconds (1 second).
pub const MIN_LEASE_TTL_SECONDS: u64 = 1;
/// Maximum lease TTL in seconds (7 days).
pub const MAX_LEASE_TTL_SECONDS: u64 = 604_800;
/// Maximum number of live leases stored simultaneously.
pub const MAX_ACTIVE_LEASES: usize = 4_096;
/// Maximum number of queued wait entries stored simultaneously.
pub const MAX_WAIT_QUEUE_ENTRIES: usize = 2_048;

static LEASE_STORE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct LeaseLockGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for LeaseLockGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ============================================================================
// Data Models
// ============================================================================

/// Access mode for a resource/file lease.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum LeaseMode {
    /// Exclusive read/write lock; conflicts with all other active leases on overlapping resources.
    #[default]
    Exclusive,
    /// Shared read lock; compatible with other `Shared` leases, conflicts with `Exclusive` leases.
    Shared,
}

impl LeaseMode {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Exclusive => "exclusive",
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
            "shared" | "read" | "shared_read" | "ro" => Self::Shared,
            _ => Self::Exclusive,
        }
    }

    /// Returns `true` if two lease modes conflict when held by distinct agents on overlapping paths.
    pub fn conflicts_with(self, other: Self) -> bool {
        matches!(self, Self::Exclusive) || matches!(other, Self::Exclusive)
    }
}

/// Active lease record persisted in `<store>/brain/leases.json`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseRecord {
    pub lease_id: String,
    pub scope: String,
    pub resource: String,
    pub holder_agent_id: String,
    pub mode: LeaseMode,
    pub fencing_token: u64,
    pub ttl_seconds: u64,
    pub acquired_at: String,
    pub renewed_at: String,
    pub expires_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reason: Option<String>,
    #[serde(default, skip_serializing_if = "BTreeMap::is_empty")]
    pub metadata: BTreeMap<String, String>,
}

/// Queued waiter entry representing an agent waiting for a contested resource.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WaitQueueEntry {
    pub wait_id: String,
    pub scope: String,
    pub resource: String,
    pub agent_id: String,
    pub requested_mode: LeaseMode,
    pub ttl_seconds: u64,
    pub enqueued_at: String,
    pub expires_at: String,
}

/// Conflict descriptor when a requested lease overlaps an existing incompatible lease.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LeaseConflict {
    pub lease_id: String,
    pub resource: String,
    pub holder_agent_id: String,
    pub mode: LeaseMode,
    pub fencing_token: u64,
    pub expires_at: String,
}

/// Directed wait-for graph edge: `waiter_agent_id` waits for `holder_agent_id` on `resource`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct WaitForEdge {
    pub scope: String,
    pub waiter_agent_id: String,
    pub holder_agent_id: String,
    pub resource: String,
}

/// Deterministic representation of a wait-for deadlock cycle.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct DeadlockCycle {
    pub scope: String,
    /// Ordered cycle of agent IDs, rotated to start at the lexicographically smallest agent ID.
    pub agents: Vec<String>,
    /// Resources involved in the wait cycle.
    pub resources: Vec<String>,
    /// Directed wait-for edges forming the cycle.
    pub edges: Vec<WaitForEdge>,
}

/// Outcome of an [`acquire_lease`] operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LeaseAcquireStatus {
    Granted,
    RenewedExisting,
    Upgraded,
    Conflict,
    Queued,
    DeadlockRejected,
}

/// Request payload for acquiring a file or resource lease.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AcquireLeaseRequest {
    #[serde(default)]
    pub scope: Option<String>,
    pub resource: String,
    pub agent_id: String,
    #[serde(default)]
    pub mode: LeaseMode,
    #[serde(default)]
    pub ttl_seconds: Option<u64>,
    /// If `true` and the resource is contested (without causing a wait cycle), enqueue the agent
    /// in the wait queue so deadlock detection and handoff tracking remain deterministic.
    #[serde(default)]
    pub queue_on_conflict: bool,
    #[serde(default)]
    pub reason: Option<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

/// Result returned from [`acquire_lease`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LeaseAcquireResult {
    pub status: LeaseAcquireStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease: Option<LeaseRecord>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub conflicts: Vec<LeaseConflict>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub wait_entry: Option<WaitQueueEntry>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub deadlock: Option<DeadlockCycle>,
    pub reclaimed_expired_count: usize,
    pub message_en: String,
    pub message_th: String,
}

/// Request payload for renewing an active lease.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct RenewLeaseRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub lease_id: Option<String>,
    #[serde(default)]
    pub resource: Option<String>,
    pub agent_id: String,
    #[serde(default)]
    pub fencing_token: Option<u64>,
    #[serde(default)]
    pub ttl_seconds: Option<u64>,
}

/// Request payload for explicitly releasing an agent's own lease.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ReleaseLeaseRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub lease_id: Option<String>,
    #[serde(default)]
    pub resource: Option<String>,
    pub agent_id: String,
    #[serde(default)]
    pub fencing_token: Option<u64>,
}

/// Request payload for parent/admin force-release of a lease held by another agent.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ForceReleaseLeaseRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub lease_id: Option<String>,
    #[serde(default)]
    pub resource: Option<String>,
    #[serde(default)]
    pub target_agent_id: Option<String>,
    pub requester_agent_id: String,
    /// Must be `true` to confirm parent/admin override privileges.
    #[serde(default)]
    pub is_parent_or_admin: bool,
    #[serde(default)]
    pub reason: Option<String>,
}

/// Result returned from [`release_lease`] or [`force_release_lease`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReleaseLeaseResult {
    pub released: bool,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub released_lease: Option<LeaseRecord>,
    pub forced: bool,
    pub waiting_agents: Vec<String>,
    pub message_en: String,
    pub message_th: String,
}

/// Result of [`sweep_expired`] / [`sweep_expired_at`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct SweepExpiredReport {
    pub reclaimed_leases: usize,
    pub reclaimed_waiters: usize,
    pub active_leases_remaining: usize,
    pub active_waiters_remaining: usize,
    pub message_en: String,
    pub message_th: String,
}

/// Result of [`detect_deadlocks`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeadlockReport {
    pub has_deadlock: bool,
    pub cycles: Vec<DeadlockCycle>,
    pub wait_for_edges: Vec<WaitForEdge>,
    pub message_en: String,
    pub message_th: String,
}

/// Result of [`validate_fencing_token`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct FencingValidation {
    pub valid: bool,
    pub current_fencing_token: Option<u64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub lease: Option<LeaseRecord>,
    pub message_en: String,
    pub message_th: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct LeaseStore {
    version: u32,
    next_fencing_token: u64,
    #[serde(default)]
    leases: BTreeMap<String, LeaseRecord>,
    #[serde(default)]
    wait_queue: BTreeMap<String, WaitQueueEntry>,
}

impl Default for LeaseStore {
    fn default() -> Self {
        Self {
            version: LEASES_SCHEMA_VERSION,
            next_fencing_token: 1,
            leases: BTreeMap::new(),
            wait_queue: BTreeMap::new(),
        }
    }
}

// ============================================================================
// Public API
// ============================================================================

/// Canonical storage path for persisted resource leases (`<store>/brain/leases.json`).
pub fn leases_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(LEASES_FILE_NAME)
}

/// Normalize and validate a file/resource path for lease arbitration.
///
/// Rejects empty strings, NUL bytes, control characters, line separators, BiDi/zero-width
/// spoofing characters, absolute paths (leading `/` or `\`), and `..` traversal segments.
/// Collapses redundant slashes and `.` segments into a deterministic `/`-delimited path.
pub fn normalize_resource_path(raw: &str) -> Result<String> {
    if raw.chars().any(is_disallowed_control_or_spoof) {
        bail!("resource path must not contain NUL, control, line-separator, or BiDi/zero-width characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("resource path must not be empty");
    }
    if trimmed.chars().count() > MAX_RESOURCE_CHARS {
        bail!("resource path exceeds maximum length of {MAX_RESOURCE_CHARS} characters");
    }
    if trimmed.starts_with('/') || trimmed.starts_with('\\') {
        bail!("absolute resource paths are not allowed: {trimmed:?}");
    }

    let unified = trimmed.replace('\\', "/");
    let mut parts: Vec<&str> = Vec::new();
    for seg in unified.split('/') {
        if seg.is_empty() || seg == "." {
            continue;
        }
        if seg == ".." {
            bail!("path traversal segment '..' rejected in resource path: {trimmed:?}");
        }
        parts.push(seg);
    }
    if parts.is_empty() {
        bail!("resource path is empty after normalization: {trimmed:?}");
    }

    let normalized = parts.join("/");
    let (redacted, _) = redact_secrets(&normalized);
    Ok(redacted)
}

/// Returns `true` if two normalized resource paths overlap (identical or ancestor/descendant).
pub fn resource_paths_overlap(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }
    let a_prefix = format!("{a}/");
    let b_prefix = format!("{b}/");
    b.starts_with(&a_prefix) || a.starts_with(&b_prefix)
}

/// Acquire an `Exclusive` or `Shared` lease using the current wall clock (`Utc::now()`).
pub fn acquire_lease(
    paths: &StorePaths,
    req: AcquireLeaseRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<LeaseAcquireResult> {
    acquire_lease_at(paths, req, allowed_scopes, Utc::now())
}

/// Acquire an `Exclusive` or `Shared` lease at an explicit timestamp `now` (deterministic for tests).
pub fn acquire_lease_at(
    paths: &StorePaths,
    req: AcquireLeaseRequest,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<LeaseAcquireResult> {
    let scope = validate_scope(req.scope.as_deref())?;
    ensure_scope_allowed(&scope, allowed_scopes)?;
    let resource = normalize_resource_path(&req.resource)?;
    let agent_id = validate_required_ident(&req.agent_id, "agent_id")?;
    let ttl_seconds = req
        .ttl_seconds
        .unwrap_or(DEFAULT_LEASE_TTL_SECONDS)
        .clamp(MIN_LEASE_TTL_SECONDS, MAX_LEASE_TTL_SECONDS);
    let reason = validate_optional_reason(req.reason.as_deref())?;
    let metadata = validate_and_redact_metadata(&req.metadata)?;

    let expires_dt = compute_expiry(now, ttl_seconds)?;
    let _guard = acquire_lease_lock(paths)?;
    let mut store = load_store(paths)?;
    let (reclaimed_leases, _) = sweep_expired_in_place(&mut store, now);

    // Find any existing lease for the exact same (scope, resource, holder_agent_id).
    let existing_same_id = store
        .leases
        .values()
        .find(|l| {
            l.scope.eq_ignore_ascii_case(&scope)
                && l.resource == resource
                && l.holder_agent_id.eq_ignore_ascii_case(&agent_id)
        })
        .map(|l| l.lease_id.clone());

    // Collect incompatible leases held by OTHER agents on overlapping paths in the same scope.
    let conflicts = find_conflicts(&store, &scope, &resource, &agent_id, req.mode);

    if !conflicts.is_empty() {
        if !req.queue_on_conflict {
            if reclaimed_leases > 0 {
                save_store(paths, &store)?;
            }
            let holders = format_conflict_holders(&conflicts);
            return Ok(LeaseAcquireResult {
                status: LeaseAcquireStatus::Conflict,
                lease: None,
                conflicts,
                wait_entry: None,
                deadlock: None,
                reclaimed_expired_count: reclaimed_leases,
                message_en: format!(
                    "Lease conflict on '{}' ({}): held by {}.",
                    resource,
                    req.mode.as_str(),
                    holders
                ),
                message_th: format!(
                    "ไม่สามารถขอสิทธิ์ล็อก '{}' ({}) ได้ เนื่องจากถูกถือครองโดย {}",
                    resource,
                    req.mode.as_str(),
                    holders
                ),
            });
        }

        // Candidate wait entry: check whether adding it introduces any wait-for deadlock cycle.
        let candidate_wait = WaitQueueEntry {
            wait_id: generate_unique_id("wait", |id| store.wait_queue.contains_key(id)),
            scope: scope.clone(),
            resource: resource.clone(),
            agent_id: agent_id.clone(),
            requested_mode: req.mode,
            ttl_seconds,
            enqueued_at: now.to_rfc3339(),
            expires_at: expires_dt.to_rfc3339(),
        };

        let mut hypothetical_waiters = store.wait_queue.clone();
        // Replace any stale duplicate waiter for the same (scope, agent_id, resource).
        hypothetical_waiters.retain(|_, w| {
            !(w.scope.eq_ignore_ascii_case(&scope)
                && w.agent_id.eq_ignore_ascii_case(&agent_id)
                && w.resource == resource)
        });
        hypothetical_waiters.insert(candidate_wait.wait_id.clone(), candidate_wait.clone());

        let (_, cycles) = analyze_wait_for_graph(&store.leases, &hypothetical_waiters, Some(&scope));
        if let Some(cycle) = cycles.into_iter().next() {
            if reclaimed_leases > 0 {
                save_store(paths, &store)?;
            }
            let chain = cycle.agents.join(" -> ");
            return Ok(LeaseAcquireResult {
                status: LeaseAcquireStatus::DeadlockRejected,
                lease: None,
                conflicts,
                wait_entry: None,
                deadlock: Some(cycle),
                reclaimed_expired_count: reclaimed_leases,
                message_en: format!(
                    "Deadlock cycle detected ({chain}); wait request by '{agent_id}' on '{resource}' rejected deterministically."
                ),
                message_th: format!(
                    "ตรวจพบวงจร Deadlock ({chain}); ปฏิเสธคำขอรอสิทธิ์ของ '{agent_id}' บน '{resource}' เพื่อป้องกันการค้างแบบวนซ้ำ"
                ),
            });
        }

        // Safe to enqueue without introducing a deadlock cycle.
        store.wait_queue = hypothetical_waiters;
        enforce_wait_queue_cap(&mut store.wait_queue);
        save_store(paths, &store)?;

        return Ok(LeaseAcquireResult {
            status: LeaseAcquireStatus::Queued,
            lease: None,
            conflicts,
            wait_entry: Some(candidate_wait),
            deadlock: None,
            reclaimed_expired_count: reclaimed_leases,
            message_en: format!(
                "Resource '{resource}' is contested; agent '{agent_id}' enqueued in wait queue without deadlock."
            ),
            message_th: format!(
                "ทรัพยากร '{resource}' กำลังถูกใช้งานอยู่; เพิ่ม '{agent_id}' เข้าคิวรอเรียบร้อยแล้ว (ไม่พบ Deadlock)"
            ),
        });
    }

    // No conflicts: grant, upgrade, or renew existing lease with a new monotonic fencing token.
    let fencing_token = allocate_fencing_token(&mut store)?;
    let now_str = now.to_rfc3339();
    let expires_str = expires_dt.to_rfc3339();

    // Remove any matching wait entry for this agent & resource now that it is granted.
    store.wait_queue.retain(|_, w| {
        !(w.scope.eq_ignore_ascii_case(&scope)
            && w.agent_id.eq_ignore_ascii_case(&agent_id)
            && w.resource == resource)
    });

    if let Some(existing_id) = existing_same_id {
        if let Some(existing) = store.leases.get_mut(&existing_id) {
            let upgraded = existing.mode == LeaseMode::Shared && req.mode == LeaseMode::Exclusive;
            existing.mode = req.mode;
            existing.fencing_token = fencing_token;
            existing.ttl_seconds = ttl_seconds;
            existing.renewed_at = now_str;
            existing.expires_at = expires_str;
            if reason.is_some() {
                existing.reason = reason;
            }
            if !metadata.is_empty() {
                existing.metadata = metadata;
            }
            let updated = existing.clone();
            save_store(paths, &store)?;

            let (status, msg_en, msg_th) = if upgraded {
                (
                    LeaseAcquireStatus::Upgraded,
                    format!(
                        "Upgraded lease '{}' on '{}' to exclusive for '{}' (fencing_token={}).",
                        updated.lease_id, updated.resource, updated.holder_agent_id, fencing_token
                    ),
                    format!(
                        "อัปเกรดสิทธิ์ล็อก '{}' บน '{}' เป็น exclusive ให้ '{}' สำเร็จ (fencing_token={})",
                        updated.lease_id, updated.resource, updated.holder_agent_id, fencing_token
                    ),
                )
            } else {
                (
                    LeaseAcquireStatus::RenewedExisting,
                    format!(
                        "Re-acquired {} lease '{}' on '{}' for '{}' (fencing_token={}).",
                        updated.mode.as_str(),
                        updated.lease_id,
                        updated.resource,
                        updated.holder_agent_id,
                        fencing_token
                    ),
                    format!(
                        "ต่อสิทธิ์ล็อกแบบ {} '{}' บน '{}' ให้ '{}' สำเร็จ (fencing_token={})",
                        updated.mode.as_str(),
                        updated.lease_id,
                        updated.resource,
                        updated.holder_agent_id,
                        fencing_token
                    ),
                )
            };

            return Ok(LeaseAcquireResult {
                status,
                lease: Some(updated),
                conflicts: Vec::new(),
                wait_entry: None,
                deadlock: None,
                reclaimed_expired_count: reclaimed_leases,
                message_en: msg_en,
                message_th: msg_th,
            });
        }
    }

    if store.leases.len() >= MAX_ACTIVE_LEASES {
        bail!("active lease store reached maximum capacity of {MAX_ACTIVE_LEASES} leases");
    }

    let lease_id = generate_unique_id("lease", |id| store.leases.contains_key(id));
    let lease = LeaseRecord {
        lease_id: lease_id.clone(),
        scope,
        resource: resource.clone(),
        holder_agent_id: agent_id.clone(),
        mode: req.mode,
        fencing_token,
        ttl_seconds,
        acquired_at: now_str.clone(),
        renewed_at: now_str,
        expires_at: expires_str,
        reason,
        metadata,
    };

    store.leases.insert(lease_id.clone(), lease.clone());
    save_store(paths, &store)?;

    Ok(LeaseAcquireResult {
        status: LeaseAcquireStatus::Granted,
        lease: Some(lease),
        conflicts: Vec::new(),
        wait_entry: None,
        deadlock: None,
        reclaimed_expired_count: reclaimed_leases,
        message_en: format!(
            "Granted {} lease '{}' on '{}' to '{}' (fencing_token={}, ttl={}s).",
            req.mode.as_str(),
            lease_id,
            resource,
            agent_id,
            fencing_token,
            ttl_seconds
        ),
        message_th: format!(
            "อนุมัติสิทธิ์ล็อกแบบ {} '{}' บน '{}' ให้ '{}' แล้ว (fencing_token={}, ttl={} วินาที)",
            req.mode.as_str(),
            lease_id,
            resource,
            agent_id,
            fencing_token,
            ttl_seconds
        ),
    })
}

/// Renew an existing active lease held by `req.agent_id`, extending `expires_at` by `ttl_seconds`.
pub fn renew_lease(
    paths: &StorePaths,
    req: RenewLeaseRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<LeaseRecord> {
    renew_lease_at(paths, req, allowed_scopes, Utc::now())
}

/// Renew an existing active lease at explicit timestamp `now`.
pub fn renew_lease_at(
    paths: &StorePaths,
    req: RenewLeaseRequest,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<LeaseRecord> {
    let agent_id = validate_required_ident(&req.agent_id, "agent_id")?;
    let requested_scope = req
        .scope
        .as_deref()
        .map(|s| validate_scope(Some(s)))
        .transpose()?;
    if let Some(ref sc) = requested_scope {
        ensure_scope_allowed(sc, allowed_scopes)?;
    } else if let Some(allowed) = allowed_scopes {
        let _ = narrow_scopes(None, Some(allowed))?;
    }
    let normalized_resource = req
        .resource
        .as_deref()
        .map(normalize_resource_path)
        .transpose()?;

    if req.lease_id.as_deref().map(str::trim).unwrap_or("").is_empty()
        && normalized_resource.is_none()
    {
        bail!("renew_lease requires either lease_id or resource");
    }

    let _guard = acquire_lease_lock(paths)?;
    let mut store = load_store(paths)?;
    let (reclaimed, _) = sweep_expired_in_place(&mut store, now);

    let target_id = locate_lease_id(
        &store,
        req.lease_id.as_deref(),
        requested_scope.as_deref(),
        normalized_resource.as_deref(),
        Some(&agent_id),
    )?;

    let Some(lease_id) = target_id else {
        if reclaimed > 0 {
            save_store(paths, &store)?;
        }
        bail!("active lease not found for agent '{agent_id}' (it may have expired or been released)");
    };

    let lease = store
        .leases
        .get_mut(&lease_id)
        .ok_or_else(|| anyhow!("lease '{lease_id}' disappeared unexpectedly"))?;

    ensure_scope_allowed(&lease.scope, allowed_scopes)?;

    if !lease.holder_agent_id.eq_ignore_ascii_case(&agent_id) {
        bail!(
            "forbidden: lease '{}' is held by '{}', not '{}'",
            lease.lease_id,
            lease.holder_agent_id,
            agent_id
        );
    }

    if let Some(expected_token) = req.fencing_token {
        if lease.fencing_token != expected_token {
            bail!(
                "stale fencing token: provided {}, current active fencing token is {}",
                expected_token,
                lease.fencing_token
            );
        }
    }

    let ttl_seconds = req
        .ttl_seconds
        .unwrap_or(lease.ttl_seconds)
        .clamp(MIN_LEASE_TTL_SECONDS, MAX_LEASE_TTL_SECONDS);
    let expires_dt = compute_expiry(now, ttl_seconds)?;

    lease.ttl_seconds = ttl_seconds;
    lease.renewed_at = now.to_rfc3339();
    lease.expires_at = expires_dt.to_rfc3339();

    let updated = lease.clone();
    save_store(paths, &store)?;
    Ok(updated)
}

/// Explicitly release a lease held by `req.agent_id`.
pub fn release_lease(
    paths: &StorePaths,
    req: ReleaseLeaseRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<ReleaseLeaseResult> {
    release_lease_at(paths, req, allowed_scopes, Utc::now())
}

/// Explicitly release a lease held by `req.agent_id` at timestamp `now`.
pub fn release_lease_at(
    paths: &StorePaths,
    req: ReleaseLeaseRequest,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<ReleaseLeaseResult> {
    let agent_id = validate_required_ident(&req.agent_id, "agent_id")?;
    let requested_scope = req
        .scope
        .as_deref()
        .map(|s| validate_scope(Some(s)))
        .transpose()?;
    if let Some(ref sc) = requested_scope {
        ensure_scope_allowed(sc, allowed_scopes)?;
    } else if let Some(allowed) = allowed_scopes {
        let _ = narrow_scopes(None, Some(allowed))?;
    }
    let normalized_resource = req
        .resource
        .as_deref()
        .map(normalize_resource_path)
        .transpose()?;

    if req.lease_id.as_deref().map(str::trim).unwrap_or("").is_empty()
        && normalized_resource.is_none()
    {
        bail!("release_lease requires either lease_id or resource");
    }

    let _guard = acquire_lease_lock(paths)?;
    let mut store = load_store(paths)?;
    let (reclaimed, _) = sweep_expired_in_place(&mut store, now);

    let target_id = locate_lease_id(
        &store,
        req.lease_id.as_deref(),
        requested_scope.as_deref(),
        normalized_resource.as_deref(),
        Some(&agent_id),
    )?;

    let Some(lease_id) = target_id else {
        if reclaimed > 0 {
            save_store(paths, &store)?;
        }
        return Ok(ReleaseLeaseResult {
            released: false,
            released_lease: None,
            forced: false,
            waiting_agents: Vec::new(),
            message_en: format!("No matching active lease found for agent '{agent_id}'."),
            message_th: format!("ไม่พบสิทธิ์ล็อกที่ยังใช้งานอยู่สำหรับ '{agent_id}'"),
        });
    };

    let existing = store
        .leases
        .get(&lease_id)
        .ok_or_else(|| anyhow!("lease '{lease_id}' not found"))?;
    ensure_scope_allowed(&existing.scope, allowed_scopes)?;

    if !existing.holder_agent_id.eq_ignore_ascii_case(&agent_id) {
        bail!(
            "forbidden: agent '{}' cannot release lease '{}' owned by '{}'",
            agent_id,
            existing.lease_id,
            existing.holder_agent_id
        );
    }

    if let Some(expected_token) = req.fencing_token {
        if existing.fencing_token != expected_token {
            bail!(
                "stale fencing token: provided {}, current active fencing token is {}",
                expected_token,
                existing.fencing_token
            );
        }
    }

    let removed = store
        .leases
        .remove(&lease_id)
        .ok_or_else(|| anyhow!("failed to remove lease '{lease_id}'"))?;

    let waiting_agents = collect_waiting_agents(&store.wait_queue, &removed.scope, &removed.resource);
    save_store(paths, &store)?;

    Ok(ReleaseLeaseResult {
        released: true,
        released_lease: Some(removed.clone()),
        forced: false,
        waiting_agents,
        message_en: format!(
            "Released lease '{}' on '{}' held by '{}'.",
            removed.lease_id, removed.resource, removed.holder_agent_id
        ),
        message_th: format!(
            "คืนสิทธิ์ล็อก '{}' บน '{}' ของ '{}' เรียบร้อยแล้ว",
            removed.lease_id, removed.resource, removed.holder_agent_id
        ),
    })
}

/// Force-release a lease held by another agent on behalf of a parent coordinator or admin.
pub fn force_release_lease(
    paths: &StorePaths,
    req: ForceReleaseLeaseRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<ReleaseLeaseResult> {
    force_release_lease_at(paths, req, allowed_scopes, Utc::now())
}

/// Force-release a lease at explicit timestamp `now`.
pub fn force_release_lease_at(
    paths: &StorePaths,
    req: ForceReleaseLeaseRequest,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<ReleaseLeaseResult> {
    if !req.is_parent_or_admin {
        bail!("forbidden: force_release_lease requires parent/admin authorization");
    }
    let requester = validate_required_ident(&req.requester_agent_id, "requester_agent_id")?;
    let target_agent = req
        .target_agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_required_ident(s, "target_agent_id"))
        .transpose()?;
    let requested_scope = req
        .scope
        .as_deref()
        .map(|s| validate_scope(Some(s)))
        .transpose()?;
    if let Some(ref sc) = requested_scope {
        ensure_scope_allowed(sc, allowed_scopes)?;
    } else if let Some(allowed) = allowed_scopes {
        let _ = narrow_scopes(None, Some(allowed))?;
    }
    let normalized_resource = req
        .resource
        .as_deref()
        .map(normalize_resource_path)
        .transpose()?;
    let reason = validate_optional_reason(req.reason.as_deref())?;

    if req.lease_id.as_deref().map(str::trim).unwrap_or("").is_empty()
        && normalized_resource.is_none()
    {
        bail!("force_release_lease requires either lease_id or resource");
    }

    let _guard = acquire_lease_lock(paths)?;
    let mut store = load_store(paths)?;
    let (reclaimed, _) = sweep_expired_in_place(&mut store, now);

    let target_id = locate_lease_id(
        &store,
        req.lease_id.as_deref(),
        requested_scope.as_deref(),
        normalized_resource.as_deref(),
        target_agent.as_deref(),
    )?;

    let Some(lease_id) = target_id else {
        if reclaimed > 0 {
            save_store(paths, &store)?;
        }
        return Ok(ReleaseLeaseResult {
            released: false,
            released_lease: None,
            forced: true,
            waiting_agents: Vec::new(),
            message_en: "No matching active lease found to force-release.".to_string(),
            message_th: "ไม่พบสิทธิ์ล็อกที่ยังใช้งานอยู่สำหรับการบังคับปล่อยสิทธิ์".to_string(),
        });
    };

    let existing_scope = store
        .leases
        .get(&lease_id)
        .map(|l| l.scope.clone())
        .ok_or_else(|| anyhow!("lease '{lease_id}' not found"))?;
    ensure_scope_allowed(&existing_scope, allowed_scopes)?;

    let mut removed = store
        .leases
        .remove(&lease_id)
        .ok_or_else(|| anyhow!("failed to force-remove lease '{lease_id}'"))?;
    if let Some(ref r) = reason {
        removed.reason = Some(format!("force-released by {requester}: {r}"));
    }

    let waiting_agents = collect_waiting_agents(&store.wait_queue, &removed.scope, &removed.resource);
    save_store(paths, &store)?;

    let reason_note_en = reason
        .as_deref()
        .map(|r| format!(" Reason: {r}."))
        .unwrap_or_default();
    let reason_note_th = reason
        .as_deref()
        .map(|r| format!(" เหตุผล: {r}"))
        .unwrap_or_default();

    Ok(ReleaseLeaseResult {
        released: true,
        released_lease: Some(removed.clone()),
        forced: true,
        waiting_agents,
        message_en: format!(
            "Parent/admin '{}' force-released lease '{}' on '{}' from '{}'.{}",
            requester, removed.lease_id, removed.resource, removed.holder_agent_id, reason_note_en
        ),
        message_th: format!(
            "ผู้ดูแล '{}' บังคับปล่อยสิทธิ์ล็อก '{}' บน '{}' จาก '{}' แล้ว{}",
            requester, removed.lease_id, removed.resource, removed.holder_agent_id, reason_note_th
        ),
    })
}

/// Remove a queued wait entry for `agent_id` on `resource` (or by `wait_id`).
pub fn cancel_wait(
    paths: &StorePaths,
    scope: Option<&str>,
    agent_id: &str,
    resource: Option<&str>,
    wait_id: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<bool> {
    let clean_agent = validate_required_ident(agent_id, "agent_id")?;
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let normalized_resource = resource.map(normalize_resource_path).transpose()?;
    let clean_wait_id = wait_id.map(str::trim).filter(|s| !s.is_empty());

    let _guard = acquire_lease_lock(paths)?;
    let mut store = load_store(paths)?;
    let before = store.wait_queue.len();

    store.wait_queue.retain(|id, entry| {
        if !scope_allows(effective_scopes.as_deref(), &entry.scope) {
            return true;
        }
        if let Some(wid) = clean_wait_id {
            return !(id == wid && entry.agent_id.eq_ignore_ascii_case(&clean_agent));
        }
        if let Some(ref res) = normalized_resource {
            return !(entry.agent_id.eq_ignore_ascii_case(&clean_agent) && entry.resource == *res);
        }
        !entry.agent_id.eq_ignore_ascii_case(&clean_agent)
    });

    let removed = store.wait_queue.len() < before;
    if removed {
        save_store(paths, &store)?;
    }
    Ok(removed)
}

/// Reclaim all expired leases and expired wait entries atomically using `Utc::now()`.
pub fn sweep_expired(paths: &StorePaths) -> Result<SweepExpiredReport> {
    sweep_expired_at(paths, Utc::now())
}

/// Reclaim all expired leases and expired wait entries at explicit timestamp `now`.
pub fn sweep_expired_at(paths: &StorePaths, now: DateTime<Utc>) -> Result<SweepExpiredReport> {
    let _guard = acquire_lease_lock(paths)?;
    let mut store = load_store(paths)?;
    let (reclaimed_leases, reclaimed_waiters) = sweep_expired_in_place(&mut store, now);

    if reclaimed_leases > 0 || reclaimed_waiters > 0 {
        save_store(paths, &store)?;
    }

    let active_leases_remaining = store.leases.len();
    let active_waiters_remaining = store.wait_queue.len();

    Ok(SweepExpiredReport {
        reclaimed_leases,
        reclaimed_waiters,
        active_leases_remaining,
        active_waiters_remaining,
        message_en: format!(
            "Swept {reclaimed_leases} expired lease(s) and {reclaimed_waiters} expired waiter(s); {active_leases_remaining} active lease(s) remaining."
        ),
        message_th: format!(
            "เก็บกวาดสิทธิ์ล็อกหมดอายุ {reclaimed_leases} รายการ และคิวรอหมดอายุ {reclaimed_waiters} รายการ (คงเหลือสิทธิ์ล็อก {active_leases_remaining} รายการ)"
        ),
    })
}

/// List active (non-expired) leases in deterministic order, enforcing fail-closed scope isolation.
pub fn list_leases(
    paths: &StorePaths,
    scope: Option<&str>,
    agent_id: Option<&str>,
    resource_prefix: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<LeaseRecord>> {
    list_leases_at(paths, scope, agent_id, resource_prefix, allowed_scopes, Utc::now())
}

/// List active (non-expired) leases at timestamp `now` in deterministic order.
pub fn list_leases_at(
    paths: &StorePaths,
    scope: Option<&str>,
    agent_id: Option<&str>,
    resource_prefix: Option<&str>,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<Vec<LeaseRecord>> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let clean_agent = agent_id
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| validate_required_ident(s, "agent_id"))
        .transpose()?;
    let norm_prefix = resource_prefix
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(normalize_resource_path)
        .transpose()?;

    let store = load_store(paths)?;
    let mut results: Vec<LeaseRecord> = store
        .leases
        .into_values()
        .filter(|lease| {
            !is_expired(&lease.expires_at, now)
                && scope_allows(effective_scopes.as_deref(), &lease.scope)
                && clean_agent
                    .as_deref()
                    .is_none_or(|a| lease.holder_agent_id.eq_ignore_ascii_case(a))
                && norm_prefix
                    .as_deref()
                    .is_none_or(|p| resource_paths_overlap(&lease.resource, p))
        })
        .collect();

    results.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.resource.cmp(&b.resource))
            .then_with(|| a.fencing_token.cmp(&b.fencing_token))
            .then_with(|| a.lease_id.cmp(&b.lease_id))
    });
    Ok(results)
}

/// List active (non-expired) wait-queue entries in deterministic order, enforcing scope isolation.
pub fn list_wait_queue(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<WaitQueueEntry>> {
    list_wait_queue_at(paths, scope, allowed_scopes, Utc::now())
}

/// List active (non-expired) wait-queue entries at timestamp `now`.
pub fn list_wait_queue_at(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<Vec<WaitQueueEntry>> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;
    let mut waiters: Vec<WaitQueueEntry> = store
        .wait_queue
        .into_values()
        .filter(|w| {
            !is_expired(&w.expires_at, now) && scope_allows(effective_scopes.as_deref(), &w.scope)
        })
        .collect();

    waiters.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.resource.cmp(&b.resource))
            .then_with(|| a.enqueued_at.cmp(&b.enqueued_at))
            .then_with(|| a.wait_id.cmp(&b.wait_id))
    });
    Ok(waiters)
}

/// Verify whether a writer's `(holder_agent_id, fencing_token)` is currently valid for `resource`.
///
/// Rejects expired leases, stale fencing tokens, or mismatched modes (e.g. requiring `Exclusive`).
pub fn validate_fencing_token(
    paths: &StorePaths,
    scope: Option<&str>,
    resource: &str,
    holder_agent_id: &str,
    fencing_token: u64,
    require_exclusive: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<FencingValidation> {
    validate_fencing_token_at(
        paths,
        scope,
        resource,
        holder_agent_id,
        fencing_token,
        require_exclusive,
        allowed_scopes,
        Utc::now(),
    )
}

/// Verify a fencing token at an explicit timestamp `now`.
#[allow(clippy::too_many_arguments)]
pub fn validate_fencing_token_at(
    paths: &StorePaths,
    scope: Option<&str>,
    resource: &str,
    holder_agent_id: &str,
    fencing_token: u64,
    require_exclusive: bool,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<FencingValidation> {
    let clean_scope = validate_scope(scope)?;
    ensure_scope_allowed(&clean_scope, allowed_scopes)?;
    let norm_resource = normalize_resource_path(resource)?;
    let clean_agent = validate_required_ident(holder_agent_id, "holder_agent_id")?;

    let store = load_store(paths)?;
    let matching = store.leases.values().find(|l| {
        !is_expired(&l.expires_at, now)
            && l.scope.eq_ignore_ascii_case(&clean_scope)
            && l.resource == norm_resource
            && l.holder_agent_id.eq_ignore_ascii_case(&clean_agent)
    });

    match matching {
        None => Ok(FencingValidation {
            valid: false,
            current_fencing_token: None,
            lease: None,
            message_en: format!(
                "Stale or missing lease for agent '{clean_agent}' on '{norm_resource}'; fencing_token={fencing_token} rejected."
            ),
            message_th: format!(
                "ไม่พบสิทธิ์ล็อกที่ใช้งานอยู่ของ '{clean_agent}' บน '{norm_resource}'; ปฏิเสธ fencing_token={fencing_token}"
            ),
        }),
        Some(lease) if lease.fencing_token != fencing_token => Ok(FencingValidation {
            valid: false,
            current_fencing_token: Some(lease.fencing_token),
            lease: Some(lease.clone()),
            message_en: format!(
                "Stale fencing token {fencing_token} for '{clean_agent}' on '{norm_resource}' (current={}).",
                lease.fencing_token
            ),
            message_th: format!(
                "fencing_token={fencing_token} ล้าสมัยสำหรับ '{clean_agent}' บน '{norm_resource}' (ค่าปัจจุบัน={})",
                lease.fencing_token
            ),
        }),
        Some(lease) if require_exclusive && lease.mode != LeaseMode::Exclusive => {
            Ok(FencingValidation {
                valid: false,
                current_fencing_token: Some(lease.fencing_token),
                lease: Some(lease.clone()),
                message_en: format!(
                    "Lease '{}' on '{}' is shared-read, but exclusive write access is required.",
                    lease.lease_id, norm_resource
                ),
                message_th: format!(
                    "สิทธิ์ล็อก '{}' บน '{}' เป็นแบบอ่านร่วม (shared) แต่ต้องการสิทธิ์เขียนแบบผูกขาด (exclusive)",
                    lease.lease_id, norm_resource
                ),
            })
        }
        Some(lease) => Ok(FencingValidation {
            valid: true,
            current_fencing_token: Some(lease.fencing_token),
            lease: Some(lease.clone()),
            message_en: format!(
                "Fencing token {fencing_token} verified for '{clean_agent}' on '{norm_resource}'."
            ),
            message_th: format!(
                "ยืนยัน fencing_token={fencing_token} สำหรับ '{clean_agent}' บน '{norm_resource}' ถูกต้อง"
            ),
        }),
    }
}

/// Inspect the persisted wait-for graph and detect any deadlock cycles deterministically.
pub fn detect_deadlocks(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<DeadlockReport> {
    detect_deadlocks_at(paths, scope, allowed_scopes, Utc::now())
}

/// Inspect the persisted wait-for graph at explicit timestamp `now`.
pub fn detect_deadlocks_at(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<DeadlockReport> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;

    let live_leases: BTreeMap<String, LeaseRecord> = store
        .leases
        .into_iter()
        .filter(|(_, l)| {
            !is_expired(&l.expires_at, now) && scope_allows(effective_scopes.as_deref(), &l.scope)
        })
        .collect();

    let live_waiters: BTreeMap<String, WaitQueueEntry> = store
        .wait_queue
        .into_iter()
        .filter(|(_, w)| {
            !is_expired(&w.expires_at, now) && scope_allows(effective_scopes.as_deref(), &w.scope)
        })
        .collect();

    let (edges, cycles) = analyze_wait_for_graph(&live_leases, &live_waiters, None);
    let has_deadlock = !cycles.is_empty();

    let (message_en, message_th) = if has_deadlock {
        (
            format!(
                "Detected {} deadlock cycle(s) across {} wait-for edge(s).",
                cycles.len(),
                edges.len()
            ),
            format!(
                "ตรวจพบวงจร Deadlock จำนวน {} วงจร จากเส้นรอสิทธิ์ทั้งหมด {} เส้น",
                cycles.len(),
                edges.len()
            ),
        )
    } else {
        (
            format!(
                "No deadlock cycles detected ({} active wait-for edge(s)).",
                edges.len()
            ),
            format!(
                "ไม่พบวงจร Deadlock (มีเส้นรอสิทธิ์ที่กำลังรออยู่ {} เส้น)",
                edges.len()
            ),
        )
    };

    Ok(DeadlockReport {
        has_deadlock,
        cycles,
        wait_for_edges: edges,
        message_en,
        message_th,
    })
}

/// Pure deterministic cycle detector over a slice of directed [`WaitForEdge`]s.
///
/// Useful for dry-run verification or external wait-for graph inspection.
pub fn detect_cycles_in_wait_edges(edges: &[WaitForEdge]) -> Vec<DeadlockCycle> {
    let mut by_scope: BTreeMap<String, Vec<WaitForEdge>> = BTreeMap::new();
    for edge in edges {
        by_scope
            .entry(edge.scope.to_ascii_lowercase())
            .or_default()
            .push(edge.clone());
    }

    let mut canonical_cycles: BTreeSet<DeadlockCycle> = BTreeSet::new();
    for scope_edges in by_scope.values() {
        let mut adj: BTreeMap<String, BTreeMap<String, WaitForEdge>> = BTreeMap::new();
        let mut display_names: BTreeMap<String, String> = BTreeMap::new();

        for edge in scope_edges {
            let from_key = edge.waiter_agent_id.to_ascii_lowercase();
            let to_key = edge.holder_agent_id.to_ascii_lowercase();
            if from_key == to_key {
                continue;
            }
            display_names
                .entry(from_key.clone())
                .or_insert_with(|| edge.waiter_agent_id.clone());
            display_names
                .entry(to_key.clone())
                .or_insert_with(|| edge.holder_agent_id.clone());
            adj.entry(from_key)
                .or_default()
                .entry(to_key)
                .or_insert_with(|| edge.clone());
        }

        let nodes: Vec<String> = adj.keys().cloned().collect();
        for start in &nodes {
            let mut path_nodes: Vec<String> = vec![start.clone()];
            let mut path_edges: Vec<WaitForEdge> = Vec::new();
            let mut in_path: BTreeSet<String> = BTreeSet::new();
            in_path.insert(start.clone());

            dfs_find_cycles(
                start,
                start,
                &adj,
                &display_names,
                &mut path_nodes,
                &mut path_edges,
                &mut in_path,
                &mut canonical_cycles,
            );
        }
    }

    canonical_cycles.into_iter().collect()
}

// ============================================================================
// Internal Helpers
// ============================================================================

#[allow(clippy::too_many_arguments)]
fn dfs_find_cycles(
    start: &str,
    current: &str,
    adj: &BTreeMap<String, BTreeMap<String, WaitForEdge>>,
    display_names: &BTreeMap<String, String>,
    path_nodes: &mut Vec<String>,
    path_edges: &mut Vec<WaitForEdge>,
    in_path: &mut BTreeSet<String>,
    out_cycles: &mut BTreeSet<DeadlockCycle>,
) {
    // Bound cycle extraction to prevent combinatorial explosion on dense graphs.
    const MAX_REPORTED_CYCLES: usize = 64;
    if out_cycles.len() >= MAX_REPORTED_CYCLES {
        return;
    }

    let Some(neighbors) = adj.get(current) else {
        return;
    };

    for (next_key, edge) in neighbors {
        if out_cycles.len() >= MAX_REPORTED_CYCLES {
            return;
        }
        if next_key == start {
            // Found elementary cycle starting and ending at `start`.
            let mut cycle_edges = path_edges.clone();
            cycle_edges.push(edge.clone());
            let mut cycle_keys = path_nodes.clone();
            if let Some((min_pos, _)) = cycle_keys
                .iter()
                .enumerate()
                .min_by(|(_, a), (_, b)| a.cmp(b))
            {
                cycle_keys.rotate_left(min_pos);
                cycle_edges.rotate_left(min_pos);
            }
            let agents: Vec<String> = cycle_keys
                .iter()
                .map(|k| display_names.get(k).cloned().unwrap_or_else(|| k.clone()))
                .collect();
            let resources: Vec<String> = cycle_edges
                .iter()
                .map(|e| e.resource.clone())
                .collect::<BTreeSet<_>>()
                .into_iter()
                .collect();
            out_cycles.insert(DeadlockCycle {
                scope: edge.scope.clone(),
                agents,
                resources,
                edges: cycle_edges,
            });
        } else if next_key.as_str() > start && !in_path.contains(next_key) {
            // Only visit nodes > start to ensure each elementary cycle is found once cleanly.
            in_path.insert(next_key.clone());
            path_nodes.push(next_key.clone());
            path_edges.push(edge.clone());
            dfs_find_cycles(
                start,
                next_key,
                adj,
                display_names,
                path_nodes,
                path_edges,
                in_path,
                out_cycles,
            );
            path_edges.pop();
            path_nodes.pop();
            in_path.remove(next_key);
        }
    }
}

fn analyze_wait_for_graph(
    leases: &BTreeMap<String, LeaseRecord>,
    waiters: &BTreeMap<String, WaitQueueEntry>,
    scope_filter: Option<&str>,
) -> (Vec<WaitForEdge>, Vec<DeadlockCycle>) {
    let mut edge_set: BTreeSet<WaitForEdge> = BTreeSet::new();

    for waiter in waiters.values() {
        if let Some(sc) = scope_filter {
            if !waiter.scope.eq_ignore_ascii_case(sc) {
                continue;
            }
        }
        for lease in leases.values() {
            if !lease.scope.eq_ignore_ascii_case(&waiter.scope) {
                continue;
            }
            if lease.holder_agent_id.eq_ignore_ascii_case(&waiter.agent_id) {
                continue;
            }
            if resource_paths_overlap(&waiter.resource, &lease.resource)
                && waiter.requested_mode.conflicts_with(lease.mode)
            {
                edge_set.insert(WaitForEdge {
                    scope: lease.scope.clone(),
                    waiter_agent_id: waiter.agent_id.clone(),
                    holder_agent_id: lease.holder_agent_id.clone(),
                    resource: waiter.resource.clone(),
                });
            }
        }
    }

    let edges: Vec<WaitForEdge> = edge_set.into_iter().collect();
    let cycles = detect_cycles_in_wait_edges(&edges);
    (edges, cycles)
}

fn find_conflicts(
    store: &LeaseStore,
    scope: &str,
    resource: &str,
    requester_agent_id: &str,
    requested_mode: LeaseMode,
) -> Vec<LeaseConflict> {
    let mut conflicts: Vec<LeaseConflict> = store
        .leases
        .values()
        .filter(|lease| {
            lease.scope.eq_ignore_ascii_case(scope)
                && !lease.holder_agent_id.eq_ignore_ascii_case(requester_agent_id)
                && resource_paths_overlap(&lease.resource, resource)
                && requested_mode.conflicts_with(lease.mode)
        })
        .map(|lease| LeaseConflict {
            lease_id: lease.lease_id.clone(),
            resource: lease.resource.clone(),
            holder_agent_id: lease.holder_agent_id.clone(),
            mode: lease.mode,
            fencing_token: lease.fencing_token,
            expires_at: lease.expires_at.clone(),
        })
        .collect();

    conflicts.sort_by(|a, b| {
        a.resource
            .cmp(&b.resource)
            .then_with(|| a.holder_agent_id.cmp(&b.holder_agent_id))
            .then_with(|| a.fencing_token.cmp(&b.fencing_token))
    });
    conflicts
}

fn format_conflict_holders(conflicts: &[LeaseConflict]) -> String {
    conflicts
        .iter()
        .map(|c| format!("{} ({} on {})", c.holder_agent_id, c.mode.as_str(), c.resource))
        .collect::<Vec<_>>()
        .join(", ")
}

fn collect_waiting_agents(
    waiters: &BTreeMap<String, WaitQueueEntry>,
    scope: &str,
    resource: &str,
) -> Vec<String> {
    let mut set: BTreeSet<String> = BTreeSet::new();
    for w in waiters.values() {
        if w.scope.eq_ignore_ascii_case(scope) && resource_paths_overlap(&w.resource, resource) {
            set.insert(w.agent_id.clone());
        }
    }
    set.into_iter().collect()
}

fn locate_lease_id(
    store: &LeaseStore,
    lease_id: Option<&str>,
    scope: Option<&str>,
    resource: Option<&str>,
    holder_agent_id: Option<&str>,
) -> Result<Option<String>> {
    if let Some(raw_id) = lease_id.map(str::trim).filter(|s| !s.is_empty()) {
        if raw_id.chars().any(is_disallowed_control_or_spoof) {
            bail!("lease_id must not contain NUL, control, or BiDi characters");
        }
        return Ok(store.leases.contains_key(raw_id).then(|| raw_id.to_string()));
    }

    let Some(res) = resource else {
        return Ok(None);
    };
    let target_scope = scope.unwrap_or(DEFAULT_SCOPE);

    let found = store
        .leases
        .values()
        .filter(|l| {
            l.scope.eq_ignore_ascii_case(target_scope)
                && l.resource == res
                && holder_agent_id
                    .is_none_or(|a| l.holder_agent_id.eq_ignore_ascii_case(a))
        })
        .min_by(|a, b| {
            a.fencing_token
                .cmp(&b.fencing_token)
                .then_with(|| a.lease_id.cmp(&b.lease_id))
        })
        .map(|l| l.lease_id.clone());

    Ok(found)
}

fn allocate_fencing_token(store: &mut LeaseStore) -> Result<u64> {
    let max_existing = store
        .leases
        .values()
        .map(|l| l.fencing_token)
        .max()
        .unwrap_or(0);
    let token = store.next_fencing_token.max(max_existing.saturating_add(1));
    store.next_fencing_token = token
        .checked_add(1)
        .ok_or_else(|| anyhow!("fencing token sequence exhausted"))?;
    Ok(token)
}

fn sweep_expired_in_place(store: &mut LeaseStore, now: DateTime<Utc>) -> (usize, usize) {
    let leases_before = store.leases.len();
    store.leases.retain(|_, lease| !is_expired(&lease.expires_at, now));
    let reclaimed_leases = leases_before.saturating_sub(store.leases.len());

    let waiters_before = store.wait_queue.len();
    store
        .wait_queue
        .retain(|_, waiter| !is_expired(&waiter.expires_at, now));
    let reclaimed_waiters = waiters_before.saturating_sub(store.wait_queue.len());

    (reclaimed_leases, reclaimed_waiters)
}

fn enforce_wait_queue_cap(waiters: &mut BTreeMap<String, WaitQueueEntry>) {
    while waiters.len() > MAX_WAIT_QUEUE_ENTRIES {
        let oldest_key = waiters
            .iter()
            .min_by(|(_, a), (_, b)| {
                a.enqueued_at
                    .cmp(&b.enqueued_at)
                    .then_with(|| a.wait_id.cmp(&b.wait_id))
            })
            .map(|(k, _)| k.clone());
        match oldest_key {
            Some(key) => {
                waiters.remove(&key);
            }
            None => break,
        }
    }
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

fn validate_required_ident(raw: &str, field: &str) -> Result<String> {
    if raw.chars().any(is_disallowed_control_or_spoof) {
        bail!("{field} must not contain NUL, control, line-separator, or BiDi/zero-width characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("{field} must not be empty");
    }
    if trimmed.chars().count() > MAX_ID_CHARS {
        bail!("{field} exceeds maximum length of {MAX_ID_CHARS} characters");
    }
    let (redacted, _) = redact_secrets(trimmed);
    Ok(redacted)
}

fn validate_optional_reason(raw: Option<&str>) -> Result<Option<String>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    if s.contains('\0') {
        bail!("reason must not contain NUL bytes");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_REASON_CHARS {
        bail!("reason exceeds maximum length of {MAX_REASON_CHARS} characters");
    }
    let (redacted, _) = redact_secrets(trimmed);
    Ok(Some(redacted))
}

fn validate_and_redact_metadata(raw: &BTreeMap<String, String>) -> Result<BTreeMap<String, String>> {
    if raw.len() > MAX_METADATA_ENTRIES {
        bail!("metadata exceeds maximum of {MAX_METADATA_ENTRIES} entries");
    }
    let mut out = BTreeMap::new();
    for (k, v) in raw {
        if k.chars().any(is_disallowed_control_or_spoof) || v.contains('\0') {
            bail!("metadata entries must not contain NUL or control characters in keys");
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
        let (rk, _) = redact_secrets(ck);
        let (rv, _) = redact_secrets(cv);
        out.insert(rk, rv);
    }
    Ok(out)
}

fn is_disallowed_control_or_spoof(ch: char) -> bool {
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

fn acquire_lease_lock(paths: &StorePaths) -> Result<LeaseLockGuard> {
    let in_process = LEASE_STORE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain)
        .with_context(|| format!("failed to create brain dir {}", paths.brain.display()))?;
    let lock_path = paths.brain.join(LEASES_LOCK_FILE_NAME);
    let start = Instant::now();

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let _ = writeln!(f, "pid={}", std::process::id());
                return Ok(LeaseLockGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_stale(&lock_path) {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() >= StdDuration::from_millis(LEASES_LOCK_TIMEOUT_MS) {
                    bail!("timed out waiting for lease lock {}", lock_path.display());
                }
                std::thread::sleep(StdDuration::from_millis(LEASES_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire lease lock {}", lock_path.display())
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
        .map(|age| age.as_secs() >= LEASES_LOCK_STALE_SECS)
        .unwrap_or(false)
}

fn load_store(paths: &StorePaths) -> Result<LeaseStore> {
    let path = leases_path(paths);
    if !path.is_file() {
        return Ok(LeaseStore::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat lease store {}", path.display()))?;
    if meta.len() > MAX_LEASES_FILE_BYTES {
        bail!(
            "lease store {} exceeds safety ceiling of {} bytes",
            path.display(),
            MAX_LEASES_FILE_BYTES
        );
    }
    let mut raw = String::new();
    File::open(&path)
        .with_context(|| format!("failed to open lease store {}", path.display()))?
        .take(MAX_LEASES_FILE_BYTES + 1)
        .read_to_string(&mut raw)
        .with_context(|| format!("failed to read lease store {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(LeaseStore::default());
    }
    let store: LeaseStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse lease store {}", path.display()))?;
    Ok(store)
}

fn save_store(paths: &StorePaths, store: &LeaseStore) -> Result<()> {
    let path = leases_path(paths);
    let json = serde_json::to_string_pretty(store)
        .context("failed to serialize lease arbiter store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist lease store {}", path.display()))?;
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
    fn test_normalize_resource_path_rejects_traversal_and_control_chars() {
        assert_eq!(
            normalize_resource_path("./src/brain//lease_arbiter.rs/").unwrap(),
            "src/brain/lease_arbiter.rs"
        );
        assert_eq!(
            normalize_resource_path("src\\brain\\mod.rs").unwrap(),
            "src/brain/mod.rs"
        );

        for bad in [
            "",
            "   ",
            ".",
            "./.",
            "../etc/passwd",
            "src/../secret.txt",
            "src\\..\\secret.txt",
            "/etc/passwd",
            "\\windows\\system32",
            "src/file\0.rs",
            "src/file\n.rs",
            "src/file\r.rs",
            "src/file\t.rs",
            "src/file\u{202E}txt.rs",
            "src/file\u{200B}.rs",
        ] {
            assert!(
                normalize_resource_path(bad).is_err(),
                "expected invalid path {bad:?} to be rejected"
            );
        }
    }

    #[test]
    fn test_shared_and_exclusive_overlap_and_upgrade() {
        let (_dir, paths) = test_paths();
        let t0 = Utc::now();

        // Agent A acquires Shared on src/brain/mod.rs.
        let r1 = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("core".into()),
                resource: "src/brain/mod.rs".into(),
                agent_id: "agent-a".into(),
                mode: LeaseMode::Shared,
                ttl_seconds: Some(60),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(r1.status, LeaseAcquireStatus::Granted);
        let tok1 = r1.lease.as_ref().unwrap().fencing_token;
        assert_eq!(tok1, 1);

        // Agent B acquires Shared on overlapping parent dir src/brain -> allowed!
        let r2 = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("core".into()),
                resource: "src/brain".into(),
                agent_id: "agent-b".into(),
                mode: LeaseMode::Shared,
                ttl_seconds: Some(60),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(r2.status, LeaseAcquireStatus::Granted);
        assert_eq!(r2.lease.as_ref().unwrap().fencing_token, 2);

        // Agent C requests Exclusive on src/brain/mod.rs -> conflict with both A and B.
        let r3 = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("core".into()),
                resource: "src/brain/mod.rs".into(),
                agent_id: "agent-c".into(),
                mode: LeaseMode::Exclusive,
                ttl_seconds: Some(60),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(r3.status, LeaseAcquireStatus::Conflict);
        assert_eq!(r3.conflicts.len(), 2);

        // Release Agent B, then Agent A can upgrade its Shared lease to Exclusive!
        let rel_b = release_lease_at(
            &paths,
            ReleaseLeaseRequest {
                scope: Some("core".into()),
                resource: Some("src/brain".into()),
                agent_id: "agent-b".into(),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert!(rel_b.released);

        let upgrade_a = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("core".into()),
                resource: "src/brain/mod.rs".into(),
                agent_id: "agent-a".into(),
                mode: LeaseMode::Exclusive,
                ttl_seconds: Some(120),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(upgrade_a.status, LeaseAcquireStatus::Upgraded);
        let tok3 = upgrade_a.lease.as_ref().unwrap().fencing_token;
        assert_eq!(tok3, 3);

        // Old fencing token 1 is now stale; token 3 is valid for exclusive write.
        let stale = validate_fencing_token_at(
            &paths,
            Some("core"),
            "src/brain/mod.rs",
            "agent-a",
            tok1,
            true,
            None,
            t0,
        )
        .unwrap();
        assert!(!stale.valid);

        let fresh = validate_fencing_token_at(
            &paths,
            Some("core"),
            "src/brain/mod.rs",
            "agent-a",
            tok3,
            true,
            None,
            t0,
        )
        .unwrap();
        assert!(fresh.valid);
    }

    #[test]
    fn test_three_way_deadlock_cycle_rejected_deterministically() {
        let (_dir, paths) = test_paths();
        let t0 = Utc::now();

        for (agent, res) in [("agent-a", "r1"), ("agent-b", "r2"), ("agent-c", "r3")] {
            let r = acquire_lease_at(
                &paths,
                AcquireLeaseRequest {
                    scope: Some("team".into()),
                    resource: res.into(),
                    agent_id: agent.into(),
                    mode: LeaseMode::Exclusive,
                    ttl_seconds: Some(60),
                    ..Default::default()
                },
                None,
                t0,
            )
            .unwrap();
            assert_eq!(r.status, LeaseAcquireStatus::Granted);
        }

        // A waits for r2 (held by B) -> queued.
        let w1 = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("team".into()),
                resource: "r2".into(),
                agent_id: "agent-a".into(),
                mode: LeaseMode::Exclusive,
                queue_on_conflict: true,
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(w1.status, LeaseAcquireStatus::Queued);

        // B waits for r3 (held by C) -> queued.
        let w2 = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("team".into()),
                resource: "r3".into(),
                agent_id: "agent-b".into(),
                mode: LeaseMode::Exclusive,
                queue_on_conflict: true,
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(w2.status, LeaseAcquireStatus::Queued);

        // C attempts to wait for r1 (held by A) -> 3-way cycle A -> B -> C -> A rejected!
        let w3 = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("team".into()),
                resource: "r1".into(),
                agent_id: "agent-c".into(),
                mode: LeaseMode::Exclusive,
                queue_on_conflict: true,
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        assert_eq!(w3.status, LeaseAcquireStatus::DeadlockRejected);
        let cycle = w3.deadlock.expect("expected deadlock cycle");
        assert_eq!(cycle.agents, vec!["agent-a", "agent-b", "agent-c"]);
        assert!(w3.message_th.contains("Deadlock"));

        // Store remains deadlock-free after rejection.
        let report = detect_deadlocks_at(&paths, Some("team"), None, t0).unwrap();
        assert!(!report.has_deadlock);
        assert_eq!(report.wait_for_edges.len(), 2);
    }

    #[test]
    fn test_ttl_expiry_reclamation_and_force_release() {
        let (_dir, paths) = test_paths();
        let t0 = Utc::now();

        let granted = acquire_lease_at(
            &paths,
            AcquireLeaseRequest {
                scope: Some("ops".into()),
                resource: "deploy/prod.toml".into(),
                agent_id: "worker-1".into(),
                mode: LeaseMode::Exclusive,
                ttl_seconds: Some(30),
                reason: Some("Applying token ghp_ABCDEFGHIJKLMNOPQRSTUVWXYZ1234567890".into()),
                ..Default::default()
            },
            None,
            t0,
        )
        .unwrap();
        let lease = granted.lease.unwrap();
        assert!(lease.reason.as_deref().unwrap().contains("[REDACTED]"));
        assert!(!lease.reason.as_deref().unwrap().contains("ghp_"));

        // Non-admin force release must fail.
        assert!(force_release_lease_at(
            &paths,
            ForceReleaseLeaseRequest {
                scope: Some("ops".into()),
                lease_id: Some(lease.lease_id.clone()),
                requester_agent_id: "rogue".into(),
                is_parent_or_admin: false,
                ..Default::default()
            },
            None,
            t0,
        )
        .is_err());

        // Advance time past TTL -> sweep reclaims lease.
        let t1 = t0 + Duration::seconds(35);
        let sweep = sweep_expired_at(&paths, t1).unwrap();
        assert_eq!(sweep.reclaimed_leases, 1);
        assert_eq!(sweep.active_leases_remaining, 0);
    }
}
