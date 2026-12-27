//! Multi-Agent Shared Working Memory Blackboard (`<store>/brain/blackboard.json`).
//!
//! Enables connected AI agents (Claude Code, Codex, Cursor, Windsurf, Gemini CLI,
//! Antigravity) to share live mid-session findings, claim work items with lease TTLs,
//! warn peers about landmines, publish artifacts, ask questions, and resolve entries —
//! with strict secret redaction, bounded storage, atomic persistence, and fail-closed
//! scoped guest isolation.

use crate::config::{atomic_write, StorePaths};
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::HashSet;
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use uuid::Uuid;

const BLACKBOARD_FILE_NAME: &str = "blackboard.json";
const BLACKBOARD_LOCK_FILE_NAME: &str = "blackboard.lock";
const BLACKBOARD_LOCK_RETRY_MS: u64 = 10;
const BLACKBOARD_LOCK_TIMEOUT_MS: u64 = 5_000;
const BLACKBOARD_LOCK_STALE_SECS: u64 = 30;
const DEFAULT_SCOPE: &str = "default";
const DEFAULT_AGENT: &str = "agent";
const BLACKBOARD_ID_HEX_CHARS: usize = 12;
const MAX_TITLE_CHARS: usize = 240;
const MAX_CONTENT_BYTES: usize = 16 * 1024;
const MAX_SCOPE_CHARS: usize = 128;
const MAX_AGENT_CHARS: usize = 128;
const MAX_TAGS: usize = 32;
const MAX_TAG_CHARS: usize = 128;
const MAX_BLACKBOARD_FILE_BYTES: u64 = 16 * 1024 * 1024;

/// Maximum number of entries retained in `<store>/brain/blackboard.json`.
pub const MAX_BLACKBOARD_ENTRIES: usize = 500;
/// Default lease TTL in minutes (4 hours).
pub const DEFAULT_TTL_MINUTES: u32 = 240;
/// Minimum lease TTL in minutes (1 minute).
pub const MIN_TTL_MINUTES: u32 = 1;
/// Maximum lease TTL in minutes (7 days).
pub const MAX_TTL_MINUTES: u32 = 10_080;

static BLACKBOARD_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct BlackboardWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for BlackboardWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Category of a shared working-memory blackboard entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum BlackboardKind {
    #[default]
    Finding,
    TaskClaim,
    Warning,
    Artifact,
    Question,
}

impl BlackboardKind {
    /// Return the canonical `snake_case` representation of this kind.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Finding => "finding",
            Self::TaskClaim => "task_claim",
            Self::Warning => "warning",
            Self::Artifact => "artifact",
            Self::Question => "question",
        }
    }

    /// Parse a user- or agent-provided string loosely into a [`BlackboardKind`],
    /// defaulting to [`BlackboardKind::Finding`] for unknown values.
    pub fn parse_loose(s: &str) -> Self {
        match s
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "task_claim" | "task" | "claim" | "lease" | "lock" => Self::TaskClaim,
            "warning" | "warn" | "landmine" | "hazard" | "blocker" | "alert" => Self::Warning,
            "artifact" | "file" | "output" | "patch" | "result" => Self::Artifact,
            "question" | "ask" | "help" | "clarification" | "q" => Self::Question,
            _ => Self::Finding,
        }
    }
}

/// A single persisted entry on the multi-agent shared blackboard.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BlackboardEntry {
    pub id: String,
    pub scope: String,
    pub agent: String,
    pub kind: BlackboardKind,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub resolved: bool,
    #[serde(default)]
    pub resolved_by: Option<String>,
    pub created_at: String,
    pub updated_at: String,
    pub expires_at: String,
}

/// Request payload for posting a new entry to the multi-agent blackboard.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct BlackboardPostRequest {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub agent: Option<String>,
    #[serde(default)]
    pub kind: Option<BlackboardKind>,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional lease TTL in minutes (default 240 = 4 hours; clamped 1..=10080 = 7 days).
    #[serde(default)]
    pub ttl_minutes: Option<u32>,
}

/// Canonical JSON storage path for the shared blackboard (`<store>/brain/blackboard.json`).
pub fn blackboard_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(BLACKBOARD_FILE_NAME)
}

/// Post a new secret-redacted entry to the shared blackboard with a clamped lease TTL.
///
/// Enforces input validation (non-empty `title` <= 240 chars, non-empty `content` <= 16 KiB,
/// no NUL bytes), redacts secrets from `title` and `content` via [`crate::redact::redact`],
/// bounds the store to [`MAX_BLACKBOARD_ENTRIES`] (pruning expired entries first, then oldest
/// resolved entries, then oldest active entries), and persists atomically.
pub fn post_blackboard(paths: &StorePaths, req: BlackboardPostRequest) -> Result<BlackboardEntry> {
    let title = validate_and_redact_title(&req.title)?;
    let content = validate_and_redact_content(&req.content)?;
    let scope = validate_scope(req.scope.as_deref())?;
    let agent = validate_agent(req.agent.as_deref())?;
    let tags = validate_and_redact_tags(&req.tags)?;
    let kind = req.kind.unwrap_or_default();

    let ttl_minutes = req
        .ttl_minutes
        .unwrap_or(DEFAULT_TTL_MINUTES)
        .clamp(MIN_TTL_MINUTES, MAX_TTL_MINUTES);
    let ttl_duration = Duration::try_minutes(i64::from(ttl_minutes))
        .ok_or_else(|| anyhow!("ttl_minutes {ttl_minutes} is out of range"))?;

    let _write_guard = acquire_blackboard_lock(paths)?;
    let now = Utc::now();
    let expires_dt = now
        .checked_add_signed(ttl_duration)
        .ok_or_else(|| anyhow!("ttl_minutes {ttl_minutes} overflows timestamp range"))?;

    let mut entries = load_entries(paths)?;
    let id = generate_unique_entry_id(&entries);
    let now_str = now.to_rfc3339();

    let entry = BlackboardEntry {
        id,
        scope,
        agent,
        kind,
        title,
        content,
        tags,
        resolved: false,
        resolved_by: None,
        created_at: now_str.clone(),
        updated_at: now_str,
        expires_at: expires_dt.to_rfc3339(),
    };

    entries.push(entry.clone());
    enforce_store_cap(&mut entries, now);
    save_entries(paths, &entries)?;

    Ok(entry)
}

/// List non-expired blackboard entries newest-first, optionally filtered by `scope` and
/// resolution status, truncated to `limit.max(1)`.
pub fn list_blackboard(
    paths: &StorePaths,
    scope: Option<&str>,
    include_resolved: bool,
    limit: usize,
) -> Result<Vec<BlackboardEntry>> {
    list_blackboard_scoped(paths, scope, include_resolved, limit, None)
}

/// List non-expired blackboard entries newest-first with fail-closed scope enforcement.
///
/// Rejects any requested `scope` outside `allowed_scopes` (and rejects empty `allowed_scopes`)
/// via [`crate::brain::tokens::narrow_scopes`], filters out expired entries (`expires_at <= now`)
/// and unresolved/resolved entries according to `include_resolved`, sorts newest-first, and
/// truncates to `limit.max(1)`.
pub fn list_blackboard_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    include_resolved: bool,
    limit: usize,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<BlackboardEntry>> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(scope, allowed_scopes)?;
    let entries = load_entries(paths)?;
    if entries.is_empty() {
        return Ok(Vec::new());
    }

    let now = Utc::now();
    let mut filtered: Vec<BlackboardEntry> = entries
        .into_iter()
        .filter(|entry| {
            if is_expired(entry, now) {
                return false;
            }
            if !include_resolved && entry.resolved {
                return false;
            }
            effective_scopes.as_deref().is_none_or(|scopes| {
                scopes
                    .iter()
                    .any(|allowed| entry.scope.eq_ignore_ascii_case(allowed))
            })
        })
        .collect();

    filtered.sort_by(entry_newest_first_cmp);
    filtered.truncate(limit.max(1));
    Ok(filtered)
}

/// Mark a blackboard entry as resolved by ID, enforcing fail-closed scope isolation.
///
/// When `allowed_scopes` is `Some`, verifies that the target entry's `scope` falls within
/// `allowed_scopes`; if not, returns `Err("forbidden: blackboard entry outside allowed scopes")`
/// without mutating disk state.
pub fn resolve_blackboard_entry(
    paths: &StorePaths,
    id: &str,
    resolved_by: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<BlackboardEntry> {
    if id.contains('\0') {
        bail!("blackboard entry id must not contain NUL bytes");
    }
    let target_id = id.trim();
    if target_id.is_empty() {
        bail!("blackboard entry id must not be empty");
    }
    let clean_resolver = validate_optional_agent(resolved_by)?;

    if allowed_scopes.is_some_and(<[String]>::is_empty) {
        bail!("forbidden: blackboard entry outside allowed scopes");
    }

    let _write_guard = acquire_blackboard_lock(paths)?;
    let mut entries = load_entries(paths)?;
    let idx = entries
        .iter()
        .position(|entry| entry.id == target_id)
        .ok_or_else(|| anyhow!("blackboard entry not found: {target_id}"))?;

    if allowed_scopes.is_some_and(|allowed| {
        crate::brain::tokens::narrow_scopes(Some(&entries[idx].scope), Some(allowed)).is_err()
    }) {
        bail!("forbidden: blackboard entry outside allowed scopes");
    }

    entries[idx].resolved = true;
    if let Some(resolver) = clean_resolver {
        entries[idx].resolved_by = Some(resolver);
    }
    entries[idx].updated_at = Utc::now().to_rfc3339();

    let updated = entries[idx].clone();
    save_entries(paths, &entries)?;
    Ok(updated)
}

/// Remove all expired entries (`expires_at <= Utc::now()`) from `<store>/brain/blackboard.json`
/// atomically and return the number of pruned entries.
pub fn prune_expired_blackboard(paths: &StorePaths) -> Result<usize> {
    let _write_guard = acquire_blackboard_lock(paths)?;
    let mut entries = load_entries(paths)?;
    if entries.is_empty() {
        return Ok(0);
    }

    let now = Utc::now();
    let before = entries.len();
    entries.retain(|entry| !is_expired(entry, now));
    let removed = before.saturating_sub(entries.len());

    if removed > 0 {
        save_entries(paths, &entries)?;
    }

    Ok(removed)
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\u{2028}' | '\u{2029}')
}

fn validate_and_redact_title(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        bail!("blackboard title must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("blackboard title must not be empty");
    }
    if trimmed.chars().count() > MAX_TITLE_CHARS {
        bail!("blackboard title exceeds maximum length of {MAX_TITLE_CHARS} characters");
    }
    Ok(crate::redact::redact(trimmed))
}

fn validate_and_redact_content(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        bail!("blackboard content must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("blackboard content must not be empty");
    }
    if trimmed.len() > MAX_CONTENT_BYTES {
        bail!("blackboard content exceeds maximum size of {MAX_CONTENT_BYTES} bytes");
    }
    Ok(crate::redact::redact(trimmed))
}

fn validate_scope(raw: Option<&str>) -> Result<String> {
    let Some(s) = raw else {
        return Ok(DEFAULT_SCOPE.to_string());
    };
    if s.chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("blackboard scope must not contain NUL or control characters");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_SCOPE.to_string());
    }
    if trimmed.chars().count() > MAX_SCOPE_CHARS {
        bail!("blackboard scope exceeds maximum length of {MAX_SCOPE_CHARS} characters");
    }
    if trimmed == "." || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        bail!("blackboard scope must not contain path separators or traversal segments");
    }
    Ok(trimmed.to_string())
}

fn validate_agent(raw: Option<&str>) -> Result<String> {
    let Some(s) = raw else {
        return Ok(DEFAULT_AGENT.to_string());
    };
    if s.chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("blackboard agent must not contain NUL or control characters");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_AGENT.to_string());
    }
    if trimmed.chars().count() > MAX_AGENT_CHARS {
        bail!("blackboard agent exceeds maximum length of {MAX_AGENT_CHARS} characters");
    }
    Ok(crate::redact::redact(trimmed))
}

fn validate_optional_agent(raw: Option<&str>) -> Result<Option<String>> {
    let Some(s) = raw else {
        return Ok(None);
    };
    if s.chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("blackboard resolved_by must not contain NUL or control characters");
    }
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(None);
    }
    if trimmed.chars().count() > MAX_AGENT_CHARS {
        bail!("blackboard resolved_by exceeds maximum length of {MAX_AGENT_CHARS} characters");
    }
    Ok(Some(crate::redact::redact(trimmed)))
}

fn validate_and_redact_tags(tags: &[String]) -> Result<Vec<String>> {
    let mut out = Vec::with_capacity(tags.len().min(MAX_TAGS));
    let mut seen = HashSet::with_capacity(tags.len().min(MAX_TAGS));

    for raw in tags {
        if raw
            .chars()
            .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
        {
            bail!("blackboard tag must not contain NUL or control characters");
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().count() > MAX_TAG_CHARS {
            bail!("blackboard tag exceeds maximum length of {MAX_TAG_CHARS} characters");
        }
        if out.len() < MAX_TAGS {
            let redacted = crate::redact::redact(trimmed);
            if seen.insert(redacted.to_ascii_lowercase()) {
                out.push(redacted);
            }
        }
    }

    Ok(out)
}

fn generate_unique_entry_id(existing: &[BlackboardEntry]) -> String {
    loop {
        let raw = Uuid::new_v4().simple().to_string();
        let prefix = &raw[..BLACKBOARD_ID_HEX_CHARS];
        let candidate = format!("bb-{prefix}");
        if !existing.iter().any(|entry| entry.id == candidate) {
            return candidate;
        }
    }
}

fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn is_expired(entry: &BlackboardEntry, now: DateTime<Utc>) -> bool {
    parse_timestamp(&entry.expires_at).is_none_or(|exp| exp <= now)
}

fn entry_newest_first_cmp(a: &BlackboardEntry, b: &BlackboardEntry) -> Ordering {
    parse_timestamp(&b.updated_at)
        .cmp(&parse_timestamp(&a.updated_at))
        .then_with(|| parse_timestamp(&b.created_at).cmp(&parse_timestamp(&a.created_at)))
        .then_with(|| b.updated_at.cmp(&a.updated_at))
        .then_with(|| a.id.cmp(&b.id))
}

fn enforce_store_cap(entries: &mut Vec<BlackboardEntry>, now: DateTime<Utc>) {
    if entries.len() <= MAX_BLACKBOARD_ENTRIES {
        return;
    }

    // Tier 1: auto-prune expired entries first.
    entries.retain(|entry| !is_expired(entry, now));
    if entries.len() <= MAX_BLACKBOARD_ENTRIES {
        return;
    }

    // Tier 2 & 3: evict oldest resolved entries first, then oldest active entries.
    let excess = entries.len() - MAX_BLACKBOARD_ENTRIES;
    let mut eviction_order: Vec<(usize, bool, Option<DateTime<Utc>>)> = entries
        .iter()
        .enumerate()
        .map(|(idx, entry)| {
            let ts = parse_timestamp(&entry.updated_at)
                .or_else(|| parse_timestamp(&entry.created_at));
            // `!entry.resolved` places resolved entries (`false`) before active entries (`true`).
            (idx, !entry.resolved, ts)
        })
        .collect();

    eviction_order.sort_by(|a, b| {
        a.1.cmp(&b.1)
            .then_with(|| a.2.cmp(&b.2))
            .then_with(|| a.0.cmp(&b.0))
    });

    let evict_indices: HashSet<usize> = eviction_order
        .into_iter()
        .take(excess)
        .map(|(idx, _, _)| idx)
        .collect();

    let mut idx = 0usize;
    entries.retain(|_| {
        let keep = !evict_indices.contains(&idx);
        idx += 1;
        keep
    });
}

fn is_lock_file_stale(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(modified)
        .is_ok_and(|age| age >= StdDuration::from_secs(BLACKBOARD_LOCK_STALE_SECS))
}

fn acquire_blackboard_lock(paths: &StorePaths) -> Result<BlackboardWriteGuard> {
    let in_process = BLACKBOARD_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain).with_context(|| {
        format!(
            "failed to create blackboard directory {}",
            paths.brain.display()
        )
    })?;

    let lock_path = paths.brain.join(BLACKBOARD_LOCK_FILE_NAME);
    let deadline = Instant::now() + StdDuration::from_millis(BLACKBOARD_LOCK_TIMEOUT_MS);

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={}", std::process::id());
                return Ok(BlackboardWriteGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_file_stale(&lock_path) && std::fs::remove_file(&lock_path).is_ok() {
                    continue;
                }
                if Instant::now() >= deadline {
                    bail!(
                        "timed out waiting for blackboard lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(BLACKBOARD_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire blackboard lock {}", lock_path.display())
                });
            }
        }
    }
}

fn load_entries(paths: &StorePaths) -> Result<Vec<BlackboardEntry>> {
    let path = blackboard_path(paths);
    let meta = match std::fs::metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to inspect blackboard store {}", path.display()));
        }
    };

    if !meta.is_file() {
        bail!("blackboard store is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_BLACKBOARD_FILE_BYTES {
        bail!(
            "blackboard store {} exceeds maximum allowed size of {MAX_BLACKBOARD_FILE_BYTES} bytes",
            path.display()
        );
    }

    let file = File::open(&path)
        .with_context(|| format!("failed to open blackboard store {}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_BLACKBOARD_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read blackboard store {}", path.display()))?;
    if buf.len() as u64 > MAX_BLACKBOARD_FILE_BYTES {
        bail!(
            "blackboard store {} exceeds maximum allowed size of {MAX_BLACKBOARD_FILE_BYTES} bytes",
            path.display()
        );
    }

    let entries: Vec<BlackboardEntry> = serde_json::from_slice(&buf)
        .with_context(|| format!("failed to parse blackboard store {}", path.display()))?;
    Ok(entries)
}

fn save_entries(paths: &StorePaths, entries: &[BlackboardEntry]) -> Result<()> {
    let path = blackboard_path(paths);
    let json =
        serde_json::to_string_pretty(entries).context("failed to serialize blackboard store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist blackboard store {}", path.display()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn test_paths(dir: &tempfile::TempDir) -> StorePaths {
        StorePaths::from_root(dir.path().to_path_buf())
    }

    #[test]
    fn test_blackboard_post_list_and_secret_redaction() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        assert_eq!(
            blackboard_path(&paths),
            dir.path().join("brain").join("blackboard.json")
        );

        assert_eq!(BlackboardKind::Finding.as_str(), "finding");
        assert_eq!(BlackboardKind::TaskClaim.as_str(), "task_claim");
        assert_eq!(BlackboardKind::Warning.as_str(), "warning");
        assert_eq!(BlackboardKind::Artifact.as_str(), "artifact");
        assert_eq!(BlackboardKind::Question.as_str(), "question");
        assert_eq!(
            BlackboardKind::parse_loose("task-claim"),
            BlackboardKind::TaskClaim
        );
        assert_eq!(
            BlackboardKind::parse_loose("landmine"),
            BlackboardKind::Warning
        );
        assert_eq!(
            BlackboardKind::parse_loose("patch"),
            BlackboardKind::Artifact
        );
        assert_eq!(
            BlackboardKind::parse_loose("ask"),
            BlackboardKind::Question
        );
        assert_eq!(
            BlackboardKind::parse_loose("unknown_kind"),
            BlackboardKind::Finding
        );

        let leaked_openai = concat!("sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");
        let leaked_gh = concat!("ghp", "_abcdefghijklmnopqrstuvwxyz1234567890");

        let first = post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: None,
                agent: Some("claude-code".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: format!("Found token {leaked_openai} in staging config"),
                content: format!(
                    "Do not commit {leaked_gh}; rotate {}",
                    concat!("postgres", "://admin:supersecretpw@db.internal:5432/app")
                ),
                tags: vec!["security".to_string(), "Security".to_string(), "auth".to_string()],
                ttl_minutes: None,
            },
        )
        .unwrap();

        assert!(first.id.starts_with("bb-"));
        assert_eq!(first.id.len(), 3 + BLACKBOARD_ID_HEX_CHARS);
        assert_eq!(first.scope, "default");
        assert_eq!(first.agent, "claude-code");
        assert_eq!(first.kind, BlackboardKind::Finding);
        assert!(!first.resolved);
        assert!(first.resolved_by.is_none());
        assert_eq!(first.tags, vec!["security".to_string(), "auth".to_string()]);
        assert!(!first.title.contains(leaked_openai));
        assert!(first.title.contains("[REDACTED]"));
        assert!(!first.content.contains(leaked_gh));
        assert!(!first.content.contains("supersecretpw"));
        assert!(first.content.contains("[REDACTED]"));

        // Ensure raw secrets never landed on disk.
        let disk_raw = std::fs::read_to_string(blackboard_path(&paths)).unwrap();
        assert!(!disk_raw.contains(leaked_openai));
        assert!(!disk_raw.contains(leaked_gh));
        assert!(!disk_raw.contains("supersecretpw"));

        std::thread::sleep(std::time::Duration::from_millis(5));

        let second = post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("default".to_string()),
                agent: Some("codex".to_string()),
                kind: Some(BlackboardKind::Warning),
                title: "Avoid touching migrations/004.sql".to_string(),
                content: "Schema lock active while backfill runs.".to_string(),
                tags: vec!["db".to_string()],
                ttl_minutes: Some(60),
            },
        )
        .unwrap();

        let listed = list_blackboard(&paths, None, false, 10).unwrap();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, second.id);
        assert_eq!(listed[1].id, first.id);
    }

    #[test]
    fn test_blackboard_task_claim_and_resolve_lifecycle() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let claim = post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("backend".to_string()),
                agent: Some("codex".to_string()),
                kind: Some(BlackboardKind::TaskClaim),
                title: "Claiming src/brain/blackboard.rs implementation".to_string(),
                content: "Building multi-agent working memory module.".to_string(),
                tags: vec!["phase-25".to_string()],
                ttl_minutes: Some(90),
            },
        )
        .unwrap();

        assert_eq!(claim.kind, BlackboardKind::TaskClaim);
        assert!(!claim.resolved);

        let active = list_blackboard(&paths, Some("backend"), false, 20).unwrap();
        assert_eq!(active.len(), 1);
        assert_eq!(active[0].id, claim.id);

        let resolved =
            resolve_blackboard_entry(&paths, &claim.id, Some("claude-code"), None).unwrap();
        assert!(resolved.resolved);
        assert_eq!(resolved.resolved_by.as_deref(), Some("claude-code"));

        let active_after = list_blackboard(&paths, Some("backend"), false, 20).unwrap();
        assert!(active_after.is_empty());

        let with_resolved = list_blackboard(&paths, Some("backend"), true, 20).unwrap();
        assert_eq!(with_resolved.len(), 1);
        assert!(with_resolved[0].resolved);
        assert_eq!(with_resolved[0].resolved_by.as_deref(), Some("claude-code"));

        assert!(resolve_blackboard_entry(&paths, "bb-nonexistent", Some("codex"), None).is_err());
    }

    #[test]
    fn test_blackboard_scoped_isolation_and_cross_scope_resolve_rejection() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let alpha = post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("project-alpha".to_string()),
                agent: Some("cursor".to_string()),
                kind: Some(BlackboardKind::Finding),
                title: "Alpha note".to_string(),
                content: "Shared inside project-alpha.".to_string(),
                tags: Vec::new(),
                ttl_minutes: Some(120),
            },
        )
        .unwrap();

        let secret = post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("secret-ops".to_string()),
                agent: Some("claude-code".to_string()),
                kind: Some(BlackboardKind::Warning),
                title: "Internal prod warning".to_string(),
                content: "Restricted to secret-ops only.".to_string(),
                tags: Vec::new(),
                ttl_minutes: Some(120),
            },
        )
        .unwrap();

        let allowed = vec!["project-alpha".to_string()];

        // Unfiltered scoped list returns only entries in allowed_scopes.
        let scoped_list =
            list_blackboard_scoped(&paths, None, false, 50, Some(&allowed)).unwrap();
        assert_eq!(scoped_list.len(), 1);
        assert_eq!(scoped_list[0].id, alpha.id);

        // Matching requested scope (case-insensitive) succeeds.
        let explicit_ok =
            list_blackboard_scoped(&paths, Some("PROJECT-ALPHA"), false, 50, Some(&allowed))
                .unwrap();
        assert_eq!(explicit_ok.len(), 1);
        assert_eq!(explicit_ok[0].id, alpha.id);

        // Requesting a scope outside allowed_scopes fails closed.
        let cross_list_err =
            list_blackboard_scoped(&paths, Some("secret-ops"), false, 50, Some(&allowed))
                .unwrap_err();
        assert!(
            cross_list_err.to_string().contains("forbidden"),
            "expected forbidden scope error, got: {cross_list_err}"
        );

        // Empty allowlist fails closed.
        assert!(list_blackboard_scoped(&paths, None, false, 50, Some(&[])).is_err());

        // Cross-scope resolve must fail closed with the exact forbidden error and leave disk untouched.
        let cross_resolve_err =
            resolve_blackboard_entry(&paths, &secret.id, Some("guest"), Some(&allowed))
                .unwrap_err();
        assert!(
            cross_resolve_err
                .to_string()
                .contains("forbidden: blackboard entry outside allowed scopes"),
            "unexpected cross-scope resolve error: {cross_resolve_err}"
        );

        let secret_still_active = list_blackboard(&paths, Some("secret-ops"), false, 10).unwrap();
        assert_eq!(secret_still_active.len(), 1);
        assert!(!secret_still_active[0].resolved);

        // In-scope resolve succeeds.
        let resolved_alpha =
            resolve_blackboard_entry(&paths, &alpha.id, Some("guest"), Some(&allowed)).unwrap();
        assert!(resolved_alpha.resolved);
        assert_eq!(resolved_alpha.resolved_by.as_deref(), Some("guest"));
    }

    #[test]
    fn test_blackboard_ttl_expiry_and_prune() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        // Verify TTL clamping: 0 -> 1 min, 999999 -> 10080 min, None -> 240 min.
        let min_entry = post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "Min TTL".to_string(),
                content: "Clamps zero to 1 minute.".to_string(),
                ttl_minutes: Some(0),
                ..Default::default()
            },
        )
        .unwrap();
        let min_delta = parse_timestamp(&min_entry.expires_at).unwrap()
            - parse_timestamp(&min_entry.created_at).unwrap();
        assert_eq!(min_delta, Duration::try_minutes(1).unwrap());

        let max_entry = post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "Max TTL".to_string(),
                content: "Clamps oversized TTL to 7 days.".to_string(),
                ttl_minutes: Some(999_999),
                ..Default::default()
            },
        )
        .unwrap();
        let max_delta = parse_timestamp(&max_entry.expires_at).unwrap()
            - parse_timestamp(&max_entry.created_at).unwrap();
        assert_eq!(
            max_delta,
            Duration::try_minutes(i64::from(MAX_TTL_MINUTES)).unwrap()
        );

        let default_entry = post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "Default TTL".to_string(),
                content: "Defaults to 240 minutes.".to_string(),
                ttl_minutes: None,
                ..Default::default()
            },
        )
        .unwrap();
        let default_delta = parse_timestamp(&default_entry.expires_at).unwrap()
            - parse_timestamp(&default_entry.created_at).unwrap();
        assert_eq!(
            default_delta,
            Duration::try_minutes(i64::from(DEFAULT_TTL_MINUTES)).unwrap()
        );

        // Force `min_entry` into the past on disk to simulate lease expiry.
        let mut stored = load_entries(&paths).unwrap();
        let past = (Utc::now() - Duration::try_minutes(5).unwrap()).to_rfc3339();
        for entry in &mut stored {
            if entry.id == min_entry.id {
                entry.expires_at = past.clone();
            }
        }
        save_entries(&paths, &stored).unwrap();

        // list_blackboard auto-filters expired entries.
        let visible = list_blackboard(&paths, None, true, 50).unwrap();
        assert_eq!(visible.len(), 2);
        assert!(visible.iter().all(|e| e.id != min_entry.id));

        // prune_expired_blackboard removes the expired entry from disk.
        let pruned_first = prune_expired_blackboard(&paths).unwrap();
        assert_eq!(pruned_first, 1);

        let pruned_second = prune_expired_blackboard(&paths).unwrap();
        assert_eq!(pruned_second, 0);

        let remaining_on_disk = load_entries(&paths).unwrap();
        assert_eq!(remaining_on_disk.len(), 2);
        assert!(remaining_on_disk.iter().all(|e| e.id != min_entry.id));
    }

    #[test]
    fn test_blackboard_rejects_empty_and_nul_inputs() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        // Empty / whitespace-only title and content.
        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "   ".to_string(),
                content: "valid content".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "valid title".to_string(),
                content: "\n\t  ".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        // Over-limit title (> 240 chars) and content (> 16 KiB).
        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "a".repeat(MAX_TITLE_CHARS + 1),
                content: "valid content".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "valid title".to_string(),
                content: "x".repeat(MAX_CONTENT_BYTES + 1),
                ..Default::default()
            }
        )
        .is_err());

        // NUL bytes in title, content, scope, agent, and tags.
        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "bad\0title".to_string(),
                content: "valid content".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "valid title".to_string(),
                content: "bad\0content".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                scope: Some("bad\0scope".to_string()),
                title: "valid title".to_string(),
                content: "valid content".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                agent: Some("bad\0agent".to_string()),
                title: "valid title".to_string(),
                content: "valid content".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        assert!(post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "valid title".to_string(),
                content: "valid content".to_string(),
                tags: vec!["ok".to_string(), "bad\0tag".to_string()],
                ..Default::default()
            }
        )
        .is_err());

        // NUL bytes rejected in resolve_blackboard_entry too.
        assert!(resolve_blackboard_entry(&paths, "bb-\0bad", None, None).is_err());
        assert!(resolve_blackboard_entry(&paths, "bb-1234567890ab", Some("a\0b"), None).is_err());

        // Nothing persisted on disk from rejected requests.
        assert!(load_entries(&paths).unwrap().is_empty());

        // Boundary check: exact max title (240 chars) and max content (16 KiB) succeed.
        let boundary = post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "t".repeat(MAX_TITLE_CHARS),
                content: "c".repeat(MAX_CONTENT_BYTES),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(boundary.title.chars().count(), MAX_TITLE_CHARS);
        assert_eq!(boundary.content.len(), MAX_CONTENT_BYTES);
    }

    #[test]
    fn test_blackboard_cap_enforces_bounded_store() {
        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let now = Utc::now();
        let future = (now + Duration::try_hours(4).unwrap()).to_rfc3339();
        let past = (now - Duration::try_minutes(10).unwrap()).to_rfc3339();

        let make_entry = |id: &str, offset_secs: i64, resolved: bool, expires_at: &str| {
            let ts = (now - Duration::try_seconds(offset_secs).unwrap()).to_rfc3339();
            BlackboardEntry {
                id: id.to_string(),
                scope: "default".to_string(),
                agent: "agent".to_string(),
                kind: BlackboardKind::Finding,
                title: format!("Entry {id}"),
                content: format!("Content for {id}"),
                tags: Vec::new(),
                resolved,
                resolved_by: if resolved {
                    Some("reviewer".to_string())
                } else {
                    None
                },
                created_at: ts.clone(),
                updated_at: ts,
                expires_at: expires_at.to_string(),
            }
        };

        // Seed exactly MAX_BLACKBOARD_ENTRIES (500):
        // 2 expired + 3 resolved + 495 active.
        let mut seed = Vec::with_capacity(MAX_BLACKBOARD_ENTRIES);
        seed.push(make_entry("bb-expired-1", 5_000, false, &past));
        seed.push(make_entry("bb-expired-2", 4_999, false, &past));
        seed.push(make_entry("bb-resolved-oldest", 3_000, true, &future));
        seed.push(make_entry("bb-resolved-mid", 2_000, true, &future));
        seed.push(make_entry("bb-resolved-newest", 1_000, true, &future));
        for i in 0..(MAX_BLACKBOARD_ENTRIES - 5) {
            let id = format!("bb-active-{i:03}");
            // Older active entries have larger `offset_secs`.
            let offset_secs = 900 - i64::try_from(i).unwrap();
            seed.push(make_entry(&id, offset_secs, false, &future));
        }
        assert_eq!(seed.len(), MAX_BLACKBOARD_ENTRIES);
        save_entries(&paths, &seed).unwrap();

        // Post 1: exceeds 500 -> prunes the 2 expired entries first (499 total, no resolved/active evicted).
        let post1 = post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "Post 1".to_string(),
                content: "Triggers expired pruning".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        let after_p1 = load_entries(&paths).unwrap();
        assert_eq!(after_p1.len(), MAX_BLACKBOARD_ENTRIES - 1);
        assert!(after_p1.iter().all(|e| !e.id.starts_with("bb-expired-")));
        assert!(after_p1.iter().any(|e| e.id == "bb-resolved-oldest"));
        assert!(after_p1.iter().any(|e| e.id == "bb-active-000"));
        assert!(after_p1.iter().any(|e| e.id == post1.id));

        // Post 2 fills back to 500; Post 3 evicts the oldest resolved entry (`bb-resolved-oldest`).
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "Post 2".to_string(),
                content: "Fills store to 500".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        post_blackboard(
            &paths,
            BlackboardPostRequest {
                title: "Post 3".to_string(),
                content: "Evicts oldest resolved".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        let after_p3 = load_entries(&paths).unwrap();
        assert_eq!(after_p3.len(), MAX_BLACKBOARD_ENTRIES);
        assert!(after_p3.iter().all(|e| e.id != "bb-resolved-oldest"));
        assert!(after_p3.iter().any(|e| e.id == "bb-resolved-mid"));
        assert!(after_p3.iter().any(|e| e.id == "bb-resolved-newest"));
        assert!(after_p3.iter().any(|e| e.id == "bb-active-000"));

        // Posts 4 & 5 evict remaining resolved entries; Post 6 evicts oldest active (`bb-active-000`).
        for n in 4..=6 {
            post_blackboard(
                &paths,
                BlackboardPostRequest {
                    title: format!("Post {n}"),
                    content: format!("Bounded cap push {n}"),
                    ..Default::default()
                },
            )
            .unwrap();
        }

        let after_p6 = load_entries(&paths).unwrap();
        assert_eq!(after_p6.len(), MAX_BLACKBOARD_ENTRIES);
        assert!(after_p6.iter().all(|e| !e.id.starts_with("bb-resolved-")));
        assert!(after_p6.iter().all(|e| e.id != "bb-active-000"));
        assert!(after_p6.iter().any(|e| e.id == "bb-active-001"));
    }

    #[test]
    fn test_blackboard_high_churn_300_posts_cap_and_prune_invariants() {
        const SCOPES: [&str; 4] = ["ns-alpha", "ns-beta", "ns-gamma", "ns-delta"];
        const KINDS: [BlackboardKind; 5] = [
            BlackboardKind::Finding,
            BlackboardKind::TaskClaim,
            BlackboardKind::Warning,
            BlackboardKind::Artifact,
            BlackboardKind::Question,
        ];
        const TTLS: [Option<u32>; 7] = [
            Some(0),
            Some(1),
            Some(30),
            Some(240),
            Some(1_440),
            Some(999_999),
            None,
        ];
        const SEED_EXPIRED: usize = 50;
        const SEED_RESOLVED: usize = 40;
        const SEED_ACTIVE: usize = 210;
        const TOTAL_POSTS: usize = 300;
        const EXPIRE_ACTIVE_PER_SCOPE: usize = 15;
        const EXPIRE_RESOLVED_PER_SCOPE: usize = 10;

        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        // Pre-seed 300 entries (50 expired + 40 resolved + 210 active) across all 4 namespaces
        // so that 300 additional posts cross MAX_BLACKBOARD_ENTRIES (500) and exercise Tier 1
        // expired auto-pruning as well as Tier 2 resolved-first cap eviction.
        let seed_now = Utc::now();
        let future = (seed_now + Duration::try_hours(6).unwrap()).to_rfc3339();
        let past = (seed_now - Duration::try_minutes(15).unwrap()).to_rfc3339();

        let make_seed = |id: String, scope: &str, offset_secs: i64, resolved: bool, expires: &str| {
            let ts = (seed_now - Duration::try_seconds(offset_secs).unwrap()).to_rfc3339();
            BlackboardEntry {
                id,
                scope: scope.to_string(),
                agent: "seed-agent".to_string(),
                kind: BlackboardKind::Finding,
                title: "Seeded baseline entry".to_string(),
                content: "Pre-seeded baseline content for churn test".to_string(),
                tags: vec!["seed".to_string()],
                resolved,
                resolved_by: resolved.then(|| "seed-reviewer".to_string()),
                created_at: ts.clone(),
                updated_at: ts,
                expires_at: expires.to_string(),
            }
        };

        let mut seed = Vec::with_capacity(SEED_EXPIRED + SEED_RESOLVED + SEED_ACTIVE);
        for i in 0..SEED_EXPIRED {
            let offset = 10_000 - i64::try_from(i).unwrap();
            seed.push(make_seed(
                format!("bb-seed-exp-{i:03}"),
                SCOPES[i % SCOPES.len()],
                offset,
                false,
                &past,
            ));
        }
        for i in 0..SEED_RESOLVED {
            let offset = 8_000 - i64::try_from(i).unwrap();
            seed.push(make_seed(
                format!("bb-seed-res-{i:03}"),
                SCOPES[i % SCOPES.len()],
                offset,
                true,
                &future,
            ));
        }
        for i in 0..SEED_ACTIVE {
            let offset = 6_000 - i64::try_from(i).unwrap();
            seed.push(make_seed(
                format!("bb-seed-act-{i:03}"),
                SCOPES[i % SCOPES.len()],
                offset,
                false,
                &future,
            ));
        }
        save_entries(&paths, &seed).unwrap();

        // High-churn phase: 300 posts across 4 namespaces with mixed TTLs, kinds, and resolutions.
        let mut recent_active_ids = Vec::new();
        for i in 0..TOTAL_POSTS {
            let scope = SCOPES[i % SCOPES.len()];
            let kind = KINDS[i % KINDS.len()];
            let ttl_minutes = TTLS[i % TTLS.len()];

            let entry = post_blackboard(
                &paths,
                BlackboardPostRequest {
                    scope: Some(scope.to_string()),
                    agent: Some(format!("agent-{}", i % 5)),
                    kind: Some(kind),
                    title: format!("Churn entry {i} in {scope}"),
                    content: format!("High-churn payload #{i} for namespace {scope}"),
                    tags: vec![scope.to_string(), format!("batch-{}", i / 50)],
                    ttl_minutes,
                },
            )
            .unwrap();

            // Verify TTL clamping on every post.
            let expected_ttl = ttl_minutes
                .unwrap_or(DEFAULT_TTL_MINUTES)
                .clamp(MIN_TTL_MINUTES, MAX_TTL_MINUTES);
            let actual_delta = parse_timestamp(&entry.expires_at).unwrap()
                - parse_timestamp(&entry.created_at).unwrap();
            assert_eq!(
                actual_delta,
                Duration::try_minutes(i64::from(expected_ttl)).unwrap()
            );

            // Resolve one-third of posted entries (coprime to 4 scopes -> 25 per namespace).
            if i % 3 == 1 {
                let allowed = [scope.to_string()];
                let resolved = resolve_blackboard_entry(
                    &paths,
                    &entry.id,
                    Some("churn-resolver"),
                    Some(&allowed),
                )
                .unwrap();
                assert!(resolved.resolved);
                assert_eq!(resolved.resolved_by.as_deref(), Some("churn-resolver"));
            } else if i >= TOTAL_POSTS - 20 {
                recent_active_ids.push(entry.id);
            }

            // Invariant: persisted store NEVER exceeds MAX_BLACKBOARD_ENTRIES after any post.
            let on_disk = load_entries(&paths).unwrap();
            assert!(
                on_disk.len() <= MAX_BLACKBOARD_ENTRIES,
                "store exceeded MAX_BLACKBOARD_ENTRIES ({MAX_BLACKBOARD_ENTRIES}) at post {i}: {}",
                on_disk.len()
            );
        }

        // Post-churn cap & eviction invariants.
        let after_churn = load_entries(&paths).unwrap();
        assert_eq!(after_churn.len(), MAX_BLACKBOARD_ENTRIES);

        let unique_ids: HashSet<&str> = after_churn.iter().map(|e| e.id.as_str()).collect();
        assert_eq!(unique_ids.len(), after_churn.len(), "duplicate IDs found");

        // Tier 1 pruned all 50 pre-seeded expired entries; Tier 2 evicted all 40 pre-seeded
        // resolved entries before touching recent active posts.
        assert!(after_churn
            .iter()
            .all(|e| !e.id.starts_with("bb-seed-exp-")));
        assert!(after_churn
            .iter()
            .all(|e| !e.id.starts_with("bb-seed-res-")));
        for recent_id in &recent_active_ids {
            assert!(
                unique_ids.contains(recent_id.as_str()),
                "recent active entry {recent_id} should not have been evicted"
            );
        }

        // Expiry & prune phase: expire 15 active + 10 resolved entries per namespace (100 total).
        let mut mutated = after_churn;
        let expired_ts = (Utc::now() - Duration::try_minutes(5).unwrap()).to_rfc3339();
        let mut expired_ids = HashSet::new();
        for scope in SCOPES {
            let mut expired_active = 0usize;
            let mut expired_resolved = 0usize;
            for entry in &mut mutated {
                if entry.scope != scope {
                    continue;
                }
                if !entry.resolved && expired_active < EXPIRE_ACTIVE_PER_SCOPE {
                    entry.expires_at.clone_from(&expired_ts);
                    expired_ids.insert(entry.id.clone());
                    expired_active += 1;
                } else if entry.resolved && expired_resolved < EXPIRE_RESOLVED_PER_SCOPE {
                    entry.expires_at.clone_from(&expired_ts);
                    expired_ids.insert(entry.id.clone());
                    expired_resolved += 1;
                }
            }
            assert_eq!(
                expired_active, EXPIRE_ACTIVE_PER_SCOPE,
                "expected {EXPIRE_ACTIVE_PER_SCOPE} active entries to expire in {scope}"
            );
            assert_eq!(
                expired_resolved, EXPIRE_RESOLVED_PER_SCOPE,
                "expected {EXPIRE_RESOLVED_PER_SCOPE} resolved entries to expire in {scope}"
            );
        }
        let expected_expired =
            (EXPIRE_ACTIVE_PER_SCOPE + EXPIRE_RESOLVED_PER_SCOPE) * SCOPES.len();
        assert_eq!(expired_ids.len(), expected_expired);
        save_entries(&paths, &mutated).unwrap();

        // Before explicit prune, listings must automatically exclude every expired entry.
        let visible_before_prune =
            list_blackboard(&paths, None, true, MAX_BLACKBOARD_ENTRIES).unwrap();
        assert_eq!(
            visible_before_prune.len(),
            MAX_BLACKBOARD_ENTRIES - expected_expired
        );
        assert!(visible_before_prune
            .iter()
            .all(|e| !expired_ids.contains(&e.id)));

        // Explicit prune removes all expired entries atomically and is idempotent.
        let pruned_count = prune_expired_blackboard(&paths).unwrap();
        assert_eq!(pruned_count, expected_expired);
        assert_eq!(prune_expired_blackboard(&paths).unwrap(), 0);

        let after_prune = load_entries(&paths).unwrap();
        assert_eq!(after_prune.len(), MAX_BLACKBOARD_ENTRIES - expected_expired);
        let check_now = Utc::now();
        assert!(after_prune
            .iter()
            .all(|e| !expired_ids.contains(&e.id) && !is_expired(e, check_now)));

        // Scoped listing isolation: 100% isolation across every namespace.
        for scope in SCOPES {
            let allowed = [scope.to_string()];
            let expected_all_count = after_prune.iter().filter(|e| e.scope == scope).count();
            let expected_active_count = after_prune
                .iter()
                .filter(|e| e.scope == scope && !e.resolved)
                .count();
            assert!(
                expected_active_count > 0,
                "namespace {scope} should retain active entries after churn and prune"
            );
            assert!(
                expected_all_count > expected_active_count,
                "namespace {scope} should retain resolved entries after churn and prune"
            );

            let scoped_all =
                list_blackboard_scoped(&paths, None, true, MAX_BLACKBOARD_ENTRIES, Some(&allowed))
                    .unwrap();
            assert_eq!(scoped_all.len(), expected_all_count);
            assert!(scoped_all
                .iter()
                .all(|e| e.scope.eq_ignore_ascii_case(scope)));
            for pair in scoped_all.windows(2) {
                assert_ne!(
                    entry_newest_first_cmp(&pair[0], &pair[1]),
                    Ordering::Greater,
                    "scoped listing must be sorted newest-first"
                );
            }

            let scoped_active = list_blackboard_scoped(
                &paths,
                None,
                false,
                MAX_BLACKBOARD_ENTRIES,
                Some(&allowed),
            )
            .unwrap();
            assert_eq!(scoped_active.len(), expected_active_count);
            assert!(scoped_active
                .iter()
                .all(|e| e.scope.eq_ignore_ascii_case(scope) && !e.resolved));

            // Case-insensitive explicit scope request returns identical entries.
            let upper_scope = scope.to_ascii_uppercase();
            let explicit_upper = list_blackboard_scoped(
                &paths,
                Some(&upper_scope),
                true,
                MAX_BLACKBOARD_ENTRIES,
                Some(&allowed),
            )
            .unwrap();
            let all_ids: Vec<&str> = scoped_all.iter().map(|e| e.id.as_str()).collect();
            let upper_ids: Vec<&str> = explicit_upper.iter().map(|e| e.id.as_str()).collect();
            assert_eq!(all_ids, upper_ids);

            // Cross-namespace listing and resolution must fail closed.
            for other in SCOPES.into_iter().filter(|&s| s != scope) {
                let err = list_blackboard_scoped(&paths, Some(other), true, 50, Some(&allowed))
                    .unwrap_err();
                assert!(
                    err.to_string().contains("forbidden"),
                    "expected forbidden error for {other} under {scope}, got: {err}"
                );

                if let Some(target) = after_prune
                    .iter()
                    .find(|e| e.scope == other && !e.resolved)
                {
                    let res_err = resolve_blackboard_entry(
                        &paths,
                        &target.id,
                        Some("intruder"),
                        Some(&allowed),
                    )
                    .unwrap_err();
                    assert!(
                        res_err
                            .to_string()
                            .contains("forbidden: blackboard entry outside allowed scopes"),
                        "unexpected cross-scope resolve error: {res_err}"
                    );
                }
            }
        }

        // Verify rejected cross-scope resolves never mutated persisted state.
        let final_on_disk = load_entries(&paths).unwrap();
        assert_eq!(final_on_disk.len(), after_prune.len());
        assert_eq!(
            final_on_disk.iter().filter(|e| e.resolved).count(),
            after_prune.iter().filter(|e| e.resolved).count()
        );

        // Multi-scope allowlist returns exact union of allowed namespaces and rejects others.
        let multi_allowed = ["ns-alpha".to_string(), "ns-gamma".to_string()];
        let multi_list = list_blackboard_scoped(
            &paths,
            None,
            true,
            MAX_BLACKBOARD_ENTRIES,
            Some(&multi_allowed),
        )
        .unwrap();
        let expected_multi_count = after_prune
            .iter()
            .filter(|e| matches!(e.scope.as_str(), "ns-alpha" | "ns-gamma"))
            .count();
        assert_eq!(multi_list.len(), expected_multi_count);
        assert!(multi_list
            .iter()
            .all(|e| matches!(e.scope.as_str(), "ns-alpha" | "ns-gamma")));
        assert!(
            list_blackboard_scoped(&paths, Some("ns-beta"), true, 50, Some(&multi_allowed))
                .is_err()
        );
        assert!(
            list_blackboard_scoped(&paths, Some("ns-delta"), true, 50, Some(&multi_allowed))
                .is_err()
        );
        assert!(list_blackboard_scoped(&paths, None, true, 50, Some(&[])).is_err());
    }

    #[test]
    fn test_blackboard_concurrent_mutations_serialize_without_lost_updates() {
        const THREADS: usize = 6;
        const POSTS_PER_THREAD: usize = 8;

        let dir = tempdir().unwrap();
        let paths = test_paths(&dir);

        let mut handles = Vec::with_capacity(THREADS);
        for tid in 0..THREADS {
            let thread_paths = paths.clone();
            handles.push(std::thread::spawn(move || {
                let mut resolved_ids = Vec::new();
                for seq in 0..POSTS_PER_THREAD {
                    let entry = post_blackboard(
                        &thread_paths,
                        BlackboardPostRequest {
                            scope: Some(format!("worker-{tid}")),
                            agent: Some(format!("agent-{tid}")),
                            kind: Some(BlackboardKind::Finding),
                            title: format!("Concurrent post {tid}-{seq}"),
                            content: format!("Payload from thread {tid} step {seq}"),
                            tags: vec![format!("t{tid}")],
                            ttl_minutes: Some(120),
                        },
                    )
                    .unwrap();
                    if seq % 2 == 0 {
                        let resolved = resolve_blackboard_entry(
                            &thread_paths,
                            &entry.id,
                            Some("resolver"),
                            None,
                        )
                        .unwrap();
                        assert!(resolved.resolved);
                        resolved_ids.push(entry.id);
                    }
                    if seq == POSTS_PER_THREAD - 1 {
                        let _ = prune_expired_blackboard(&thread_paths).unwrap();
                    }
                }
                resolved_ids
            }));
        }

        let mut all_resolved_ids = HashSet::new();
        for handle in handles {
            all_resolved_ids.extend(handle.join().expect("worker thread panicked"));
        }

        let persisted = load_entries(&paths).unwrap();
        assert_eq!(persisted.len(), THREADS * POSTS_PER_THREAD);
        assert_eq!(all_resolved_ids.len(), THREADS * (POSTS_PER_THREAD / 2));
        for entry in &persisted {
            assert_eq!(entry.resolved, all_resolved_ids.contains(&entry.id));
        }

        // Lock file must always be cleaned up after mutations complete.
        assert!(!paths.brain.join(BLACKBOARD_LOCK_FILE_NAME).exists());
    }
}
