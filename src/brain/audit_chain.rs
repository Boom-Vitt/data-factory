//! Phase 60: Tamper-Evident Cryptographic Audit Log & Hash Chain (`<store>/brain/audit_chain.jsonl`).
//!
//! Provides an append-only, SHA-256 hash-chained audit ledger with:
//! - Cross-process + in-process file-lock serialization (`audit_chain.lock`).
//! - Canonical JSON payload hashing (`entry_hash = SHA-256(canonical_payload)`) anchored
//!   at `prev_hash = "GENESIS"` for `seq == 0`.
//! - Mandatory secret redaction via [`crate::redact::redact_secrets`] before persistence.
//! - Deterministic tamper/deletion/reordering localization via [`verify_audit_chain`].
//! - Fail-closed guest scope isolation via [`query_audit_scoped`] and
//!   [`append_audit_event_scoped`].

use crate::brain::tokens::{constant_time_eq, narrow_scopes};
use crate::config::StorePaths;
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};

/// Genesis `prev_hash` sentinel used for sequence 0 (`seq == 0`).
pub const GENESIS_HASH: &str = "GENESIS";

const AUDIT_CHAIN_FILE_NAME: &str = "audit_chain.jsonl";
const AUDIT_CHAIN_LOCK_FILE_NAME: &str = "audit_chain.lock";
const AUDIT_LOCK_RETRY_MS: u64 = 10;
const AUDIT_LOCK_TIMEOUT_MS: u64 = 5_000;
const AUDIT_LOCK_STALE_SECS: u64 = 30;
const DEFAULT_SCOPE: &str = "default";
const MAX_FIELD_CHARS: usize = 128;
const MAX_TARGET_ID_CHARS: usize = 256;
const MAX_SUMMARY_BYTES: usize = 16 * 1024;
const MAX_AUDIT_FILE_BYTES: u64 = 64 * 1024 * 1024;

static AUDIT_CHAIN_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct AuditChainWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for AuditChainWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// A single cryptographically chained audit entry persisted as one JSONL line in
/// `<store>/brain/audit_chain.jsonl`.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditEntry {
    pub seq: u64,
    pub timestamp: String,
    pub actor: String,
    pub action: String,
    pub scope: String,
    pub target_id: String,
    pub summary: String,
    pub prev_hash: String,
    pub entry_hash: String,
}

/// Input payload for appending a new event to the tamper-evident audit chain.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct AuditEventRequest {
    pub actor: String,
    pub action: String,
    #[serde(default)]
    pub scope: Option<String>,
    pub target_id: String,
    pub summary: String,
}

/// Query filter for [`query_audit_scoped`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct AuditQuery {
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub actor: Option<String>,
    #[serde(default)]
    pub action: Option<String>,
    #[serde(default)]
    pub target_id: Option<String>,
    #[serde(default)]
    pub since_seq: Option<u64>,
    #[serde(default)]
    pub until_seq: Option<u64>,
    #[serde(default)]
    pub limit: Option<usize>,
    /// Return entries newest-first (`seq` descending) when `true`; ascending by default.
    #[serde(default)]
    pub newest_first: bool,
}

/// Cryptographic integrity verification report returned by [`verify_audit_chain`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct AuditVerificationReport {
    pub valid: bool,
    pub total_entries: usize,
    pub head_hash: Option<String>,
    pub first_corrupt_seq: Option<u64>,
    /// 1-indexed physical line number in `audit_chain.jsonl` where tampering/corruption
    /// was first detected (present whenever `valid == false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub first_corrupt_line: Option<usize>,
    pub tamper_reason: Option<String>,
    /// Bilingual Thai diagnostic explanation (present whenever `valid == false`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub tamper_reason_th: Option<String>,
}

/// Canonical JSONL storage path for the tamper-evident audit chain
/// (`<store>/brain/audit_chain.jsonl`).
pub fn audit_chain_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(AUDIT_CHAIN_FILE_NAME)
}

#[derive(Serialize)]
struct CanonicalAuditPayload<'a> {
    seq: u64,
    timestamp: &'a str,
    actor: &'a str,
    action: &'a str,
    scope: &'a str,
    target_id: &'a str,
    summary: &'a str,
    prev_hash: &'a str,
}

/// Deterministically compute `SHA-256(canonical_payload)` for an [`AuditEntry`].
///
/// Uses canonical JSON serialization over the exact ordered tuple
/// `(seq, timestamp, actor, action, scope, target_id, summary, prev_hash)` so
/// delimiter/escaping ambiguity is structurally impossible.
pub fn compute_entry_hash(entry: &AuditEntry) -> Result<String> {
    compute_payload_hash(
        entry.seq,
        &entry.timestamp,
        &entry.actor,
        &entry.action,
        &entry.scope,
        &entry.target_id,
        &entry.summary,
        &entry.prev_hash,
    )
}

#[allow(clippy::too_many_arguments)]
fn compute_payload_hash(
    seq: u64,
    timestamp: &str,
    actor: &str,
    action: &str,
    scope: &str,
    target_id: &str,
    summary: &str,
    prev_hash: &str,
) -> Result<String> {
    let payload = CanonicalAuditPayload {
        seq,
        timestamp,
        actor,
        action,
        scope,
        target_id,
        summary,
        prev_hash,
    };
    let canonical = serde_json::to_string(&payload)
        .context("failed to serialize canonical audit entry payload")?;
    Ok(hex::encode(Sha256::digest(canonical.as_bytes())))
}

/// Append a new secret-redacted, SHA-256 hash-chained audit event to
/// `<store>/brain/audit_chain.jsonl` under an exclusive file lock.
///
/// Verifies existing chain integrity before appending so new events are never
/// silently linked onto a tampered or corrupted ledger.
pub fn append_audit_event(paths: &StorePaths, req: AuditEventRequest) -> Result<AuditEntry> {
    append_audit_event_scoped(paths, req, None)
}

/// Append a new audit event with fail-closed guest scope enforcement.
///
/// When `allowed_scopes` is `Some`, validates the event's target scope against
/// `allowed_scopes` via [`narrow_scopes`] before acquiring locks or mutating disk state.
pub fn append_audit_event_scoped(
    paths: &StorePaths,
    req: AuditEventRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<AuditEntry> {
    let actor = validate_and_redact_identifier(&req.actor, "actor", MAX_FIELD_CHARS)?;
    let action = validate_and_redact_identifier(&req.action, "action", MAX_FIELD_CHARS)?;
    let target_id = validate_and_redact_identifier(&req.target_id, "target_id", MAX_TARGET_ID_CHARS)?;
    let summary = validate_and_redact_summary(&req.summary)?;

    let scope_raw = req
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_SCOPE);
    let validated_scope = validate_scope(scope_raw)?;

    let final_scope = if let Some(allowed) = allowed_scopes {
        let narrowed = narrow_scopes(Some(&validated_scope), Some(allowed))?;
        narrowed
            .and_then(|mut v| v.pop())
            .unwrap_or(validated_scope)
    } else {
        validated_scope
    };
    let final_scope = redact_secrets(&final_scope).0;

    let _guard = acquire_audit_lock(paths)?;
    let path = audit_chain_path(paths);

    // Inspect & verify existing ledger before appending so tampering is never masked.
    let report = verify_audit_chain_unlocked(&path)?;
    if !report.valid {
        let reason = report
            .tamper_reason
            .unwrap_or_else(|| "existing audit chain failed verification".to_string());
        bail!("cannot append to tampered or corrupted audit chain: {reason}");
    }

    let next_seq = u64::try_from(report.total_entries)
        .context("audit chain sequence counter overflow")?;
    let prev_hash = report
        .head_hash
        .unwrap_or_else(|| GENESIS_HASH.to_string());
    let timestamp = Utc::now().to_rfc3339();

    let entry_hash = compute_payload_hash(
        next_seq,
        &timestamp,
        &actor,
        &action,
        &final_scope,
        &target_id,
        &summary,
        &prev_hash,
    )?;

    let entry = AuditEntry {
        seq: next_seq,
        timestamp,
        actor,
        action,
        scope: final_scope,
        target_id,
        summary,
        prev_hash,
        entry_hash,
    };

    let mut line = serde_json::to_string(&entry)
        .context("failed to serialize audit entry to JSONL")?;
    line.push('\n');

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent).with_context(|| {
            format!("failed to create audit chain directory {}", parent.display())
        })?;
    }

    let existed = path.exists();
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&path)
        .with_context(|| format!("failed to open audit chain {}", path.display()))?;

    if !existed {
        set_restrictive_permissions(&path);
    }

    file.write_all(line.as_bytes())
        .with_context(|| format!("failed to append to audit chain {}", path.display()))?;
    file.flush()
        .with_context(|| format!("failed to flush audit chain {}", path.display()))?;
    let _ = file.sync_data();

    Ok(entry)
}

/// Verify the complete cryptographic hash chain of `<store>/brain/audit_chain.jsonl`.
///
/// Deterministically detects and localizes the exact 1-indexed line number and 0-indexed
/// sequence number of:
/// - Mid-chain payload tampering (`entry_hash` mismatch)
/// - Broken chain links (`prev_hash` mismatch or invalid `GENESIS` anchor)
/// - Deleted entries (sequence gaps, including deletion of `seq == 0`, or blanked lines)
/// - Reordered or duplicated entries (out-of-order `seq`)
/// - Malformed JSON, truncated lines, or invalid UTF-8 bytes
pub fn verify_audit_chain(paths: &StorePaths) -> Result<AuditVerificationReport> {
    verify_audit_chain_unlocked(&audit_chain_path(paths))
}

/// Query audit entries with fail-closed guest scope filtering.
///
/// Enforces [`narrow_scopes`] before reading entries:
/// - Empty `allowed_scopes` (`Some(&[])`) fails closed with an error.
/// - Any requested `query.scope` outside `allowed_scopes` fails closed with an error.
/// - When `query.scope` is `None` and `allowed_scopes` is `Some(scopes)`, strictly
///   returns only entries whose `scope` matches `scopes` (ASCII case-insensitive).
/// - Fails closed if the ledger contains malformed/corrupted JSONL lines.
pub fn query_audit_scoped(
    paths: &StorePaths,
    query: &AuditQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<AuditEntry>> {
    let effective_scopes = narrow_scopes(query.scope.as_deref(), allowed_scopes)?;
    let path = audit_chain_path(paths);
    let raw_lines = match read_raw_jsonl_lines(&path)? {
        Some(lines) => lines,
        None => return Ok(Vec::new()),
    };

    let actor_filter = query
        .actor
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let action_filter = query
        .action
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let target_filter = query
        .target_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut entries = Vec::new();
    for (idx, line_bytes) in raw_lines.iter().enumerate() {
        let line_num = idx + 1;
        let line_str = std::str::from_utf8(line_bytes).with_context(|| {
            format!(
                "audit chain corruption at line {line_num}: invalid UTF-8 bytes in {}",
                path.display()
            )
        })?;
        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            bail!(
                "audit chain corruption at line {line_num}: unexpected blank line in {}",
                path.display()
            );
        }
        let entry: AuditEntry = serde_json::from_str(trimmed).with_context(|| {
            format!(
                "audit chain corruption at line {line_num}: malformed JSON in {}",
                path.display()
            )
        })?;

        if let Some(allowed) = effective_scopes.as_deref() {
            if !allowed
                .iter()
                .any(|s| entry.scope.eq_ignore_ascii_case(s))
            {
                continue;
            }
        }
        if let Some(actor) = actor_filter {
            if !entry.actor.eq_ignore_ascii_case(actor) {
                continue;
            }
        }
        if let Some(action) = action_filter {
            if !entry.action.eq_ignore_ascii_case(action) {
                continue;
            }
        }
        if let Some(target) = target_filter {
            if entry.target_id != target {
                continue;
            }
        }
        if let Some(since) = query.since_seq {
            if entry.seq < since {
                continue;
            }
        }
        if let Some(until) = query.until_seq {
            if entry.seq > until {
                continue;
            }
        }

        entries.push(entry);
    }

    if query.newest_first {
        entries.sort_by_key(|entry| std::cmp::Reverse(entry.seq));
    } else {
        entries.sort_by_key(|entry| entry.seq);
    }

    if let Some(limit) = query.limit {
        entries.truncate(limit);
    }

    Ok(entries)
}

fn verify_audit_chain_unlocked(path: &Path) -> Result<AuditVerificationReport> {
    let raw_lines = match read_raw_jsonl_lines(path)? {
        Some(lines) if !lines.is_empty() => lines,
        _ => {
            return Ok(AuditVerificationReport {
                valid: true,
                total_entries: 0,
                head_hash: None,
                first_corrupt_seq: None,
                first_corrupt_line: None,
                tamper_reason: None,
                tamper_reason_th: None,
            });
        }
    };

    let total_entries = raw_lines.len();
    let mut expected_prev = GENESIS_HASH.to_string();
    let mut last_valid_hash: Option<String> = None;

    for (idx, line_bytes) in raw_lines.iter().enumerate() {
        let expected_seq = u64::try_from(idx).context("audit chain line count overflow")?;
        let line_num = idx + 1;

        let Ok(line_str) = std::str::from_utf8(line_bytes) else {
            return Ok(AuditVerificationReport {
                valid: false,
                total_entries,
                head_hash: last_valid_hash,
                first_corrupt_seq: Some(expected_seq),
                first_corrupt_line: Some(line_num),
                tamper_reason: Some(format!(
                    "line {line_num} (expected seq {expected_seq}): invalid UTF-8 encoding"
                )),
                tamper_reason_th: Some(format!(
                    "บรรทัดที่ {line_num} (ลำดับที่คาดหวัง {expected_seq}): ข้อมูลไม่ใช่ UTF-8 ที่ถูกต้อง"
                )),
            });
        };

        let trimmed = line_str.trim();
        if trimmed.is_empty() {
            return Ok(AuditVerificationReport {
                valid: false,
                total_entries,
                head_hash: last_valid_hash,
                first_corrupt_seq: Some(expected_seq),
                first_corrupt_line: Some(line_num),
                tamper_reason: Some(format!(
                    "line {line_num} (expected seq {expected_seq}): unexpected blank line (deleted or blanked audit record)"
                )),
                tamper_reason_th: Some(format!(
                    "บรรทัดที่ {line_num} (ลำดับที่คาดหวัง {expected_seq}): พบบรรทัดว่างผิดปกติ (อาจมีการลบรายการบันทึก)"
                )),
            });
        }

        let entry: AuditEntry = match serde_json::from_str(trimmed) {
            Ok(parsed) => parsed,
            Err(err) => {
                return Ok(AuditVerificationReport {
                    valid: false,
                    total_entries,
                    head_hash: last_valid_hash,
                    first_corrupt_seq: Some(expected_seq),
                    first_corrupt_line: Some(line_num),
                    tamper_reason: Some(format!(
                        "line {line_num} (expected seq {expected_seq}): malformed JSON record ({err})"
                    )),
                    tamper_reason_th: Some(format!(
                        "บรรทัดที่ {line_num} (ลำดับที่คาดหวัง {expected_seq}): โครงสร้าง JSON เสียหาย ({err})"
                    )),
                });
            }
        };

        if entry.seq != expected_seq {
            let (reason_en, reason_th) = if entry.seq > expected_seq {
                (
                    format!(
                        "line {line_num}: sequence gap / deleted or reordered entry (expected seq {expected_seq}, found seq {})",
                        entry.seq
                    ),
                    format!(
                        "บรรทัดที่ {line_num}: ลำดับข้ามช่วง (อาจมีการลบหรือสลับลำดับรายการ; คาดหวัง seq {expected_seq} แต่พบ seq {})",
                        entry.seq
                    ),
                )
            } else {
                (
                    format!(
                        "line {line_num}: out-of-order / reordered or duplicated entry (expected seq {expected_seq}, found seq {})",
                        entry.seq
                    ),
                    format!(
                        "บรรทัดที่ {line_num}: ลำดับย้อนกลับ (มีการสลับลำดับหรือซ้ำซ้อน; คาดหวัง seq {expected_seq} แต่พบ seq {})",
                        entry.seq
                    ),
                )
            };
            return Ok(AuditVerificationReport {
                valid: false,
                total_entries,
                head_hash: last_valid_hash,
                first_corrupt_seq: Some(expected_seq),
                first_corrupt_line: Some(line_num),
                tamper_reason: Some(reason_en),
                tamper_reason_th: Some(reason_th),
            });
        }

        if !constant_time_eq(entry.prev_hash.as_bytes(), expected_prev.as_bytes()) {
            return Ok(AuditVerificationReport {
                valid: false,
                total_entries,
                head_hash: last_valid_hash,
                first_corrupt_seq: Some(expected_seq),
                first_corrupt_line: Some(line_num),
                tamper_reason: Some(format!(
                    "line {line_num} (seq {expected_seq}): prev_hash chain break (expected {}, found {})",
                    expected_prev, entry.prev_hash
                )),
                tamper_reason_th: Some(format!(
                    "บรรทัดที่ {line_num} (seq {expected_seq}): สายโซ่ prev_hash ขาดตอน (คาดหวัง {} แต่พบ {})",
                    expected_prev, entry.prev_hash
                )),
            });
        }

        let computed_hash = compute_entry_hash(&entry)?;
        if !constant_time_eq(entry.entry_hash.as_bytes(), computed_hash.as_bytes()) {
            return Ok(AuditVerificationReport {
                valid: false,
                total_entries,
                head_hash: last_valid_hash,
                first_corrupt_seq: Some(expected_seq),
                first_corrupt_line: Some(line_num),
                tamper_reason: Some(format!(
                    "line {line_num} (seq {expected_seq}): entry_hash mismatch (payload tampered; expected {computed_hash}, found {})",
                    entry.entry_hash
                )),
                tamper_reason_th: Some(format!(
                    "บรรทัดที่ {line_num} (seq {expected_seq}): ค่า entry_hash ไม่ตรงกัน (ข้อมูลถูกแก้ไข; คาดหวัง {computed_hash} แต่พบ {})",
                    entry.entry_hash
                )),
            });
        }

        expected_prev = entry.entry_hash.clone();
        last_valid_hash = Some(entry.entry_hash);
    }

    Ok(AuditVerificationReport {
        valid: true,
        total_entries,
        head_hash: last_valid_hash,
        first_corrupt_seq: None,
        first_corrupt_line: None,
        tamper_reason: None,
        tamper_reason_th: None,
    })
}

fn read_raw_jsonl_lines(path: &Path) -> Result<Option<Vec<Vec<u8>>>> {
    let file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open audit chain {}", path.display()));
        }
    };

    let meta = file
        .metadata()
        .with_context(|| format!("failed to inspect audit chain {}", path.display()))?;
    if !meta.is_file() {
        bail!("audit chain path is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_AUDIT_FILE_BYTES {
        bail!(
            "audit chain {} exceeds maximum allowed size of {} bytes",
            path.display(),
            MAX_AUDIT_FILE_BYTES
        );
    }

    let mut raw = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_AUDIT_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut raw)
        .with_context(|| format!("failed to read audit chain {}", path.display()))?;
    if raw.len() as u64 > MAX_AUDIT_FILE_BYTES {
        bail!(
            "audit chain {} exceeds maximum allowed size of {} bytes",
            path.display(),
            MAX_AUDIT_FILE_BYTES
        );
    }

    if raw.is_empty() {
        return Ok(Some(Vec::new()));
    }

    // Standard JSONL terminates with a single trailing '\n'. Do not treat that
    // normal EOF terminator as an extra blank line, while preserving any internal
    // or extra blank lines so deletion/blanking is always detected.
    let slice = raw.strip_suffix(b"\n").unwrap_or(&raw);
    let mut lines = Vec::new();
    for part in slice.split(|&b| b == b'\n') {
        let cleaned = part.strip_suffix(b"\r").unwrap_or(part);
        lines.push(cleaned.to_vec());
    }
    Ok(Some(lines))
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\u{2028}' | '\u{2029}')
}

fn validate_and_redact_identifier(raw: &str, field: &str, max_chars: usize) -> Result<String> {
    if raw
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("audit {field} must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("audit {field} must not be empty");
    }
    if trimmed.chars().count() > max_chars {
        bail!("audit {field} exceeds maximum length of {max_chars} characters");
    }
    Ok(redact_secrets(trimmed).0)
}

fn validate_and_redact_summary(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        bail!("audit summary must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("audit summary must not be empty");
    }
    if trimmed.len() > MAX_SUMMARY_BYTES {
        bail!("audit summary exceeds maximum size of {MAX_SUMMARY_BYTES} bytes");
    }
    Ok(redact_secrets(trimmed).0)
}

fn validate_scope(raw: &str) -> Result<String> {
    if raw
        .chars()
        .any(|ch| ch == '\0' || ch.is_control() || is_line_separator(ch))
    {
        bail!("audit scope must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_SCOPE.to_string());
    }
    if trimmed.chars().count() > MAX_FIELD_CHARS {
        bail!("audit scope exceeds maximum length of {MAX_FIELD_CHARS} characters");
    }
    if trimmed.contains(['*', '?']) {
        bail!("audit scope must not contain wildcard characters");
    }
    if trimmed == "." || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        bail!("audit scope must not contain path separators or traversal segments");
    }
    Ok(trimmed.to_string())
}

#[cfg(unix)]
fn set_restrictive_permissions(path: &Path) {
    use std::os::unix::fs::PermissionsExt;
    let _ = std::fs::set_permissions(path, std::fs::Permissions::from_mode(0o600));
}

#[cfg(not(unix))]
fn set_restrictive_permissions(_path: &Path) {}

fn is_lock_file_stale(path: &Path) -> bool {
    let Ok(meta) = std::fs::metadata(path) else {
        return false;
    };
    let Ok(modified) = meta.modified() else {
        return false;
    };
    SystemTime::now()
        .duration_since(modified)
        .is_ok_and(|age| age >= StdDuration::from_secs(AUDIT_LOCK_STALE_SECS))
}

fn acquire_audit_lock(paths: &StorePaths) -> Result<AuditChainWriteGuard> {
    let in_process = AUDIT_CHAIN_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain).with_context(|| {
        format!(
            "failed to create brain directory for audit lock {}",
            paths.brain.display()
        )
    })?;

    let lock_path = paths.brain.join(AUDIT_CHAIN_LOCK_FILE_NAME);
    let deadline = Instant::now() + StdDuration::from_millis(AUDIT_LOCK_TIMEOUT_MS);

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={}", std::process::id());
                return Ok(AuditChainWriteGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_file_stale(&lock_path) && std::fs::remove_file(&lock_path).is_ok() {
                    continue;
                }
                if Instant::now() >= deadline {
                    return Err(anyhow!(
                        "timed out acquiring audit chain lock {}",
                        lock_path.display()
                    ));
                }
                std::thread::sleep(StdDuration::from_millis(AUDIT_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to create audit chain lock {}", lock_path.display())
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn unit_genesis_and_hash_determinism() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let e0 = append_audit_event(
            &paths,
            AuditEventRequest {
                actor: "claude-code".to_string(),
                action: "memory.remember".to_string(),
                scope: Some("work".to_string()),
                target_id: "mem-001".to_string(),
                summary: "Stored architecture decision".to_string(),
            },
        )
        .expect("append seq 0");
        assert_eq!(e0.seq, 0);
        assert_eq!(e0.prev_hash, GENESIS_HASH);
        assert_eq!(e0.entry_hash.len(), 64);
        assert_eq!(compute_entry_hash(&e0).expect("recompute"), e0.entry_hash);

        let e1 = append_audit_event(
            &paths,
            AuditEventRequest {
                actor: "codex".to_string(),
                action: "archive.compact".to_string(),
                scope: Some("work".to_string()),
                target_id: "archive-001".to_string(),
                summary: "Compacted cold memories".to_string(),
            },
        )
        .expect("append seq 1");
        assert_eq!(e1.seq, 1);
        assert_eq!(e1.prev_hash, e0.entry_hash);

        let report = verify_audit_chain(&paths).expect("verify");
        assert!(report.valid);
        assert_eq!(report.total_entries, 2);
        assert_eq!(report.head_hash.as_deref(), Some(e1.entry_hash.as_str()));
        assert_eq!(report.first_corrupt_seq, None);
        assert_eq!(report.tamper_reason, None);
    }

    #[test]
    fn unit_redacts_secrets_in_summary_before_hashing() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let secret = "sk-proj-1234567890abcdefghijklmnop";
        let entry = append_audit_event(
            &paths,
            AuditEventRequest {
                actor: "agent".to_string(),
                action: "memory.update".to_string(),
                scope: Some("default".to_string()),
                target_id: "mem-sec".to_string(),
                summary: format!("Updated config with key {secret}"),
            },
        )
        .expect("append");

        assert!(!entry.summary.contains(secret));
        assert!(entry.summary.contains("[REDACTED]"));
        let raw = std::fs::read_to_string(audit_chain_path(&paths)).expect("read jsonl");
        assert!(!raw.contains(secret));
        assert!(verify_audit_chain(&paths).expect("verify").valid);
    }

    #[test]
    fn unit_empty_chain_verifies_valid() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        let report = verify_audit_chain(&paths).expect("verify empty");
        assert!(report.valid);
        assert_eq!(report.total_entries, 0);
        assert_eq!(report.head_hash, None);
        assert_eq!(report.first_corrupt_seq, None);
        assert_eq!(report.tamper_reason, None);
    }
}
