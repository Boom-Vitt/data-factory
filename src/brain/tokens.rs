//! Security-hardened Scoped Guest Token & VPS Bearer Auth Engine (`<store>/brain/tokens.json`).
//!
//! Provides constant-time bearer authentication for PanyaForge's `/mcp` and HTTP APIs:
//! - Optional master bearer token resolved from `PANYAFORGE_TOKEN`, `NOSEKNOWS_TOKEN`,
//!   or `DATA_FACTORY_TOKEN`.
//! - Scoped guest tokens (`pf_tok_<64hex>`, 256-bit CSPRNG material from two `Uuid::new_v4()`
//!   values) with `read_only` or `read_write` permissions, namespace allowlists, optional TTL,
//!   and explicit revocation.
//! - Plaintext secrets are returned once upon creation and never persisted; `tokens.json` stores
//!   only SHA-256 hashes and a short display prefix with `0o600` permissions on Unix.

use crate::config::StorePaths;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};
use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant};
use uuid::Uuid;

const TOKENS_FILE_NAME: &str = "tokens.json";
const TOKEN_SECRET_PREFIX: &str = "pf_tok_";
const TOKEN_DISPLAY_PREFIX_CHARS: usize = 10;
const TOKEN_ID_HEX_CHARS: usize = 12;
const MAX_LABEL_CHARS: usize = 128;
const MAX_SCOPES_PER_TOKEN: usize = 32;
const MAX_SCOPE_CHARS: usize = 128;
const MAX_TOKENS_FILE_BYTES: u64 = 4 * 1024 * 1024;
const AUTH_FAILURE_LIMIT: u32 = 20;
const AUTH_FAILURE_WINDOW_SECS: u64 = 60;
const AUTH_FAILURE_PREFIX_CHARS: usize = 12;
const AUTH_FAILURE_MAX_BUCKETS: usize = 1_024;
const MASTER_TOKEN_ENV_VARS: [&str; 3] = [
    "PANYAFORGE_TOKEN",
    "NOSEKNOWS_TOKEN",
    "DATA_FACTORY_TOKEN",
];

struct AuthFailureBucket {
    window_start: Instant,
    failures: u32,
}

static AUTH_FAILURE_BUCKETS: OnceLock<Mutex<HashMap<String, AuthFailureBucket>>> = OnceLock::new();
static TOKEN_STORE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn lock_token_store() -> MutexGuard<'static, ()> {
    TOKEN_STORE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Minimum guest token TTL in days when an expiry is requested.
pub const MIN_TTL_DAYS: u32 = 1;
/// Maximum guest token TTL in days (10 years), preventing `chrono` timestamp overflow.
pub const MAX_TTL_DAYS: u32 = 3_650;

/// Permission level granted to a scoped guest token.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TokenPermission {
    #[default]
    ReadOnly,
    ReadWrite,
}

/// Persisted metadata for a guest token stored in `<store>/brain/tokens.json`.
///
/// Never stores the raw plaintext secret; only a 10-character display prefix
/// and the 64-character lowercase hex SHA-256 digest are saved.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct GuestTokenRecord {
    pub id: String,
    pub label: String,
    pub token_prefix: String,
    pub token_sha256: String,
    pub scopes: Vec<String>,
    #[serde(default)]
    pub permission: TokenPermission,
    pub created_at: String,
    #[serde(default)]
    pub expires_at: Option<String>,
    #[serde(default)]
    pub revoked: bool,
    #[serde(default)]
    pub last_used_at: Option<String>,
}

/// Result returned once when creating a new guest token.
///
/// The `plaintext_token` is never persisted to disk and cannot be recovered later.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CreatedGuestToken {
    pub record: GuestTokenRecord,
    pub plaintext_token: String,
}

/// Resolved authentication and authorization context for an incoming request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum AuthContext {
    LocalOpen,
    Master,
    Guest {
        token_id: String,
        label: String,
        scopes: Vec<String>,
        permission: TokenPermission,
    },
}

impl AuthContext {
    /// Returns `true` if this context is restricted to read-only operations.
    pub fn is_read_only(&self) -> bool {
        matches!(
            self,
            Self::Guest {
                permission: TokenPermission::ReadOnly,
                ..
            }
        )
    }

    /// Returns `None` for unrestricted contexts (`LocalOpen` / `Master`), or
    /// `Some(&scopes)` for a scoped `Guest` token.
    pub fn allowed_scopes(&self) -> Option<&[String]> {
        match self {
            Self::LocalOpen | Self::Master => None,
            Self::Guest { scopes, .. } => Some(scopes.as_slice()),
        }
    }

    /// Returns `true` if this context is allowed to access `scope`.
    pub fn can_access_scope(&self, scope: &str) -> bool {
        let Some(allowed) = self.allowed_scopes() else {
            return true;
        };
        let Ok(normalized) = validate_single_scope(scope) else {
            return false;
        };
        allowed
            .iter()
            .any(|candidate| candidate.eq_ignore_ascii_case(&normalized))
    }

    /// Returns `true` if this context is permitted to perform write operations.
    pub fn can_write(&self) -> bool {
        !self.is_read_only()
    }
}

/// Canonical storage path for persisted guest token records (`<store>/brain/tokens.json`).
pub fn tokens_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join(TOKENS_FILE_NAME)
}

/// Constant-time byte-slice comparison resistant to timing side channels.
///
/// Folds both length mismatch and per-byte XOR differences across `a.len().max(b.len())`
/// iterations through `std::hint::black_box` without early returns.
pub fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    let mut diff: usize = a.len() ^ b.len();
    let max_len = a.len().max(b.len());
    for i in 0..max_len {
        let ba = a.get(i).copied().unwrap_or(0);
        let bb = b.get(i).copied().unwrap_or(0);
        diff |= usize::from(std::hint::black_box(ba ^ bb));
    }
    std::hint::black_box(diff) == 0
}

/// Create and persist a new scoped guest token.
///
/// Generates a 256-bit random token (`pf_tok_` + 64 lowercase hex chars), stores only its
/// SHA-256 digest atomically in `<store>/brain/tokens.json` with `0o600` Unix permissions,
/// and returns the plaintext token once inside [`CreatedGuestToken`].
pub fn create_guest_token(
    paths: &StorePaths,
    label: &str,
    scopes: Vec<String>,
    permission: TokenPermission,
    ttl_days: Option<u32>,
) -> Result<CreatedGuestToken> {
    let clean_label = validate_label(label)?;
    let clean_scopes = validate_and_normalize_scopes(&scopes)?;

    let now = Utc::now();
    let expires_at = compute_expiry(now, ttl_days)?;

    let _store_guard = lock_token_store();
    let mut records = load_token_records(paths)?;
    let created = mint_guest_token(
        &records,
        clean_label,
        clean_scopes,
        permission,
        now,
        expires_at,
    );

    records.push(created.record.clone());
    save_token_records(paths, &records)?;

    Ok(created)
}

/// List all persisted guest token records (hashed metadata only; never plaintext secrets).
pub fn list_guest_tokens(paths: &StorePaths) -> Result<Vec<GuestTokenRecord>> {
    let _store_guard = lock_token_store();
    load_token_records(paths)
}

/// Return the number of active (non-revoked, non-expired) guest tokens.
///
/// Returns `0` when `<store>/brain/tokens.json` is missing, unreadable, or corrupt.
pub fn active_guest_tokens_count(paths: &StorePaths) -> usize {
    let _store_guard = lock_token_store();
    let Ok(records) = load_token_records(paths) else {
        return 0;
    };
    let now = Utc::now();
    records
        .iter()
        .filter(|rec| is_record_active(rec, now))
        .count()
}

/// Update `last_used_at` on the matching non-revoked guest token record atomically.
///
/// Writes `<store>/brain/tokens.json` only when a matching non-revoked token is found,
/// returning `Ok(true)` on update and `Ok(false)` if missing or already revoked.
pub fn record_token_usage(paths: &StorePaths, token_id: &str) -> Result<bool> {
    let target = token_id.trim();
    if target.is_empty() {
        return Ok(false);
    }

    let _store_guard = lock_token_store();
    let mut records = load_token_records(paths)?;
    let Some(rec) = records
        .iter_mut()
        .find(|rec| rec.id == target && !rec.revoked)
    else {
        return Ok(false);
    };

    rec.last_used_at = Some(Utc::now().to_rfc3339());
    save_token_records(paths, &records)?;
    Ok(true)
}

/// Rotate an active guest token by exact ID (`tok-...`) or case-insensitive label.
///
/// Marks the existing active record `revoked = true`, mints a brand-new 256-bit CSPRNG
/// `pf_tok_...` token with the same label, scopes, permission, and preserved remaining
/// `expires_at`, writes `<store>/brain/tokens.json` atomically with `0o600` permissions,
/// and returns the newly minted [`CreatedGuestToken`].
pub fn rotate_guest_token(paths: &StorePaths, id_or_label: &str) -> Result<CreatedGuestToken> {
    let target = id_or_label.trim();
    if target.is_empty() {
        bail!("token id or label must not be empty");
    }

    let _store_guard = lock_token_store();
    let mut records = load_token_records(paths)?;
    let now = Utc::now();

    let idx = records
        .iter()
        .position(|rec| rec.id == target && is_record_active(rec, now))
        .or_else(|| {
            records.iter().position(|rec| {
                rec.label.eq_ignore_ascii_case(target) && is_record_active(rec, now)
            })
        })
        .ok_or_else(|| anyhow!("no active guest token found matching {target:?}"))?;

    let scopes = validate_and_normalize_scopes(&records[idx].scopes)
        .context("cannot rotate guest token with no valid scopes")?;

    let label = records[idx].label.clone();
    let permission = records[idx].permission;
    let expires_at = records[idx].expires_at.clone();

    let created = mint_guest_token(&records, label, scopes, permission, now, expires_at);
    records[idx].revoked = true;
    records.push(created.record.clone());
    save_token_records(paths, &records)?;

    Ok(created)
}

/// Build a ready-to-paste Streamable HTTP MCP client config JSON snippet for remote VPS access.
///
/// Normalizes `base_url` so it targets `/mcp` and formats `headers.Authorization` as
/// `"Bearer <token>"`. Never reads or embeds real secrets from the environment unless
/// explicitly passed in `token_placeholder`.
pub fn format_vps_client_snippet(base_url: &str, token_placeholder: &str) -> serde_json::Value {
    let trimmed_base = base_url.trim().trim_end_matches('/');
    let endpoint = if trimmed_base.is_empty() {
        "https://your-vps.example.com/mcp".to_string()
    } else if trimmed_base.ends_with("/mcp") {
        trimmed_base.to_string()
    } else {
        format!("{trimmed_base}/mcp")
    };

    let token = match token_placeholder.trim() {
        "" => "<YOUR_PANYAFORGE_TOKEN>",
        val => val,
    };

    serde_json::json!({
        "mcpServers": {
            "panyaforge": {
                "type": "http",
                "url": endpoint,
                "headers": {
                    "Authorization": format!("Bearer {token}")
                }
            }
        }
    })
}

/// Revoke an active guest token by exact ID (`tok-...`) or case-insensitive label.
///
/// Returns `Ok(true)` if at least one non-revoked token was revoked, or `Ok(false)` if no
/// matching active token was found.
pub fn revoke_guest_token(paths: &StorePaths, id_or_label: &str) -> Result<bool> {
    let target = id_or_label.trim();
    if target.is_empty() {
        return Ok(false);
    }

    let _store_guard = lock_token_store();
    let mut records = load_token_records(paths)?;
    if records.is_empty() {
        return Ok(false);
    }

    let match_by_id = records.iter().any(|rec| rec.id == target);
    let mut changed = false;

    for rec in &mut records {
        let is_match = if match_by_id {
            rec.id == target
        } else {
            rec.label.eq_ignore_ascii_case(target)
        };
        if is_match && !rec.revoked {
            rec.revoked = true;
            changed = true;
        }
    }

    if changed {
        save_token_records(paths, &records)?;
    }

    Ok(changed)
}

/// Extract a Bearer credential from an HTTP `Authorization` header.
///
/// Matches the `Bearer` scheme ASCII case-insensitively (`Bearer`, `bearer`, `bEaReR`, etc.)
/// followed by horizontal ASCII whitespace, and rejects empty tokens or tokens containing
/// whitespace or control characters.
pub fn extract_bearer_token(auth_header: Option<&str>) -> Option<&str> {
    let header = auth_header?.trim();
    let bytes = header.as_bytes();
    if bytes.len() < 7 || !bytes[..6].eq_ignore_ascii_case(b"bearer") {
        return None;
    }
    // Index 6 is guaranteed a UTF-8 char boundary because `bytes[..6]` matched ASCII "bearer".
    let rest = &header[6..];
    if !rest.starts_with([' ', '\t']) {
        return None;
    }
    let token = rest.trim();
    if token.is_empty() || token.chars().any(|ch| ch.is_control() || ch.is_whitespace()) {
        return None;
    }
    Some(token)
}

/// Resolve the configured master bearer token from the environment, checking
/// `PANYAFORGE_TOKEN`, then `NOSEKNOWS_TOKEN`, then `DATA_FACTORY_TOKEN`.
pub fn master_token_from_env() -> Option<String> {
    master_token_from_lookup(|key| std::env::var(key).ok())
}

/// Clear the in-memory per-token-prefix failed-authentication rate-limit table.
///
/// Intended for deterministic test isolation so brute-force tests do not leak state.
pub fn clear_auth_rate_limit_for_tests() {
    let mut map = lock_auth_failure_store();
    map.clear();
}

/// Authenticate an HTTP / MCP request against the master token and persisted guest tokens.
///
/// - When a master token is configured or `require_auth` is `true`, a valid `Bearer` token
///   is required; master token is checked first in constant time, followed by a constant-time
///   SHA-256 scan over persisted guest tokens (rejecting revoked or expired tokens).
/// - When no master token is configured and `require_auth` is `false`, an absent (`None`)
///   `Authorization` header resolves to [`AuthContext::LocalOpen`], while any provided
///   `Authorization` header (including empty/whitespace-only) is strictly validated so
///   guest tokens work on localhost and malformed headers never downgrade to `LocalOpen`.
pub fn authenticate_request(
    paths: &StorePaths,
    auth_header: Option<&str>,
    require_auth: bool,
) -> Result<AuthContext> {
    let master_token = master_token_from_env();
    authenticate_request_with_master(paths, auth_header, require_auth, master_token.as_deref())
}

/// Narrow an optional requested scope against an optional guest allowlist.
///
/// - For unrestricted callers (`allowed == None`), returns `Ok(None)` when `requested` is
///   omitted or empty, or `Ok(Some(vec![scope]))` after validating `requested`.
/// - For scoped guests (`allowed == Some(scopes)`), returns `Ok(Some(scopes.to_vec()))` when
///   `requested` is omitted or empty, returns `Ok(Some(vec![canonical]))` when `requested`
///   matches an allowed scope (ASCII case-insensitively), and returns `Err("forbidden scope...")`
///   when `requested` falls outside `allowed` or `allowed` is empty.
pub fn narrow_scopes(
    requested: Option<&str>,
    allowed: Option<&[String]>,
) -> Result<Option<Vec<String>>> {
    let trimmed_req = match requested {
        Some(raw) => {
            if raw.chars().any(is_disallowed_scope_char) {
                if allowed.is_some() {
                    bail!(
                        "forbidden scope: requested scope contains invalid control, zero-width, or BiDi characters"
                    );
                }
                bail!(
                    "invalid scope: must not contain NUL, control, zero-width, or BiDi characters"
                );
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(trimmed)
            }
        }
        None => None,
    };

    match allowed {
        None => match trimmed_req {
            None => Ok(None),
            Some(scope) => {
                let valid = validate_single_scope(scope)?;
                Ok(Some(vec![valid]))
            }
        },
        Some(allowed_scopes) => {
            if allowed_scopes.is_empty() {
                bail!("forbidden scope: guest token has no allowed scopes");
            }
            let normalized_allowed = validate_and_normalize_scopes(allowed_scopes)
                .map_err(|err| anyhow!("forbidden scope: {err}"))?;
            match trimmed_req {
                None => Ok(Some(normalized_allowed)),
                Some(req_scope) => {
                    let valid_req = validate_single_scope(req_scope)
                        .map_err(|err| anyhow!("forbidden scope: {err}"))?;
                    if let Some(canonical) = normalized_allowed
                        .iter()
                        .find(|candidate| candidate.eq_ignore_ascii_case(&valid_req))
                    {
                        Ok(Some(vec![canonical.clone()]))
                    } else {
                        bail!("forbidden scope: {valid_req:?} is outside token allowlist");
                    }
                }
            }
        }
    }
}

fn auth_failure_store() -> &'static Mutex<HashMap<String, AuthFailureBucket>> {
    AUTH_FAILURE_BUCKETS.get_or_init(|| Mutex::new(HashMap::new()))
}

fn lock_auth_failure_store() -> MutexGuard<'static, HashMap<String, AuthFailureBucket>> {
    auth_failure_store()
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

fn auth_failure_bucket_key(presented_token: &str) -> String {
    presented_token
        .chars()
        .take(AUTH_FAILURE_PREFIX_CHARS)
        .collect()
}

fn is_auth_rate_limited(bucket_key: &str) -> bool {
    let now = Instant::now();
    let window = StdDuration::from_secs(AUTH_FAILURE_WINDOW_SECS);
    let mut map = lock_auth_failure_store();
    let Some((window_start, failures)) = map
        .get(bucket_key)
        .map(|entry| (entry.window_start, entry.failures))
    else {
        return false;
    };
    if now.saturating_duration_since(window_start) >= window {
        map.remove(bucket_key);
        return false;
    }
    failures >= AUTH_FAILURE_LIMIT
}

fn record_auth_failure(bucket_key: &str) {
    let now = Instant::now();
    let window = StdDuration::from_secs(AUTH_FAILURE_WINDOW_SECS);
    let mut map = lock_auth_failure_store();

    if let Some(entry) = map.get_mut(bucket_key) {
        if now.saturating_duration_since(entry.window_start) >= window {
            entry.window_start = now;
            entry.failures = 1;
        } else {
            entry.failures = entry.failures.saturating_add(1);
        }
        return;
    }

    if map.len() >= AUTH_FAILURE_MAX_BUCKETS {
        map.retain(|_, bucket| now.saturating_duration_since(bucket.window_start) < window);
    }

    let oldest_key = if map.len() >= AUTH_FAILURE_MAX_BUCKETS {
        map.iter()
            .min_by_key(|(_, bucket)| bucket.window_start)
            .map(|(key, _)| key.clone())
    } else {
        None
    };
    if let Some(key) = oldest_key {
        map.remove(&key);
    }

    map.insert(
        bucket_key.to_string(),
        AuthFailureBucket {
            window_start: now,
            failures: 1,
        },
    );
}

fn authenticate_request_with_master(
    paths: &StorePaths,
    auth_header: Option<&str>,
    require_auth: bool,
    master_token: Option<&str>,
) -> Result<AuthContext> {
    let master = master_token.map(str::trim).filter(|s| !s.is_empty());
    let auth_required = master.is_some() || require_auth;

    let Some(raw_header) = auth_header else {
        if auth_required {
            bail!("authentication required: missing Authorization Bearer token");
        }
        return Ok(AuthContext::LocalOpen);
    };

    let header_val = raw_header.trim();
    if header_val.is_empty() {
        bail!("invalid Authorization header: missing Bearer token");
    }

    let Some(presented) = extract_bearer_token(Some(header_val)) else {
        bail!("invalid Authorization header: expected Bearer token");
    };

    // Check active master token before prefix rate limiting so invalid guesses sharing a
    // 12-character prefix cannot DoS legitimate callers.
    if let Some(expected_master) = master {
        if constant_time_eq(presented.as_bytes(), expected_master.as_bytes()) {
            return Ok(AuthContext::Master);
        }
    }

    let presented_sha256 = sha256_hex(presented);
    let auth_outcome: std::result::Result<AuthContext, String> = {
        let _store_guard = lock_token_store();
        let mut records = load_token_records(paths)?;

        // Scan all stored hashes without short-circuiting so match position does not leak via timing.
        let mut matched_idx: Option<usize> = None;
        for (idx, rec) in records.iter().enumerate() {
            if constant_time_eq(rec.token_sha256.as_bytes(), presented_sha256.as_bytes())
                && matched_idx.is_none()
            {
                matched_idx = Some(idx);
            }
        }

        match matched_idx {
            None => Err("invalid bearer token".to_string()),
            Some(idx) => {
                let now = Utc::now();
                let validation: std::result::Result<Vec<String>, String> = {
                    let rec = &records[idx];
                    if rec.revoked {
                        Err("guest token has been revoked".to_string())
                    } else if let Some(raw_expiry) = rec.expires_at.as_deref() {
                        match parse_timestamp(raw_expiry) {
                            None => {
                                Err("guest token has invalid expiration timestamp".to_string())
                            }
                            Some(exp_dt) if exp_dt <= now => {
                                Err("guest token has expired".to_string())
                            }
                            Some(_) => validate_and_normalize_scopes(&rec.scopes)
                                .map_err(|err| format!("guest token has no valid scopes: {err}")),
                        }
                    } else {
                        validate_and_normalize_scopes(&rec.scopes)
                            .map_err(|err| format!("guest token has no valid scopes: {err}"))
                    }
                };

                match validation {
                    Ok(validated_scopes) => {
                        let rec = &mut records[idx];
                        rec.last_used_at = Some(now.to_rfc3339());
                        let ctx = AuthContext::Guest {
                            token_id: rec.id.clone(),
                            label: rec.label.clone(),
                            scopes: validated_scopes,
                            permission: rec.permission,
                        };
                        // Best-effort persistence of `last_used_at` so read-only mounts never break valid auth.
                        let _ = save_token_records(paths, &records);
                        Ok(ctx)
                    }
                    Err(reason) => Err(reason),
                }
            }
        }
    };

    match auth_outcome {
        Ok(ctx) => Ok(ctx),
        Err(reason) => {
            let bucket_key = auth_failure_bucket_key(presented);
            if is_auth_rate_limited(&bucket_key) {
                bail!(
                    "authentication rate limit exceeded: too many failed attempts for token prefix; retry after {AUTH_FAILURE_WINDOW_SECS}s"
                );
            }
            record_auth_failure(&bucket_key);
            bail!("{reason}");
        }
    }
}

fn master_token_from_lookup<F>(lookup: F) -> Option<String>
where
    F: Fn(&str) -> Option<String>,
{
    for key in MASTER_TOKEN_ENV_VARS {
        if let Some(val) = lookup(key) {
            let trimmed = val.trim();
            if !trimmed.is_empty() {
                return Some(trimmed.to_string());
            }
        }
    }
    None
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\u{2028}' | '\u{2029}')
}

fn is_zero_width_or_bidi(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{034F}'
            | '\u{061C}'
            | '\u{180E}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{2064}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

fn is_disallowed_scope_char(ch: char) -> bool {
    ch == '\0' || ch.is_control() || is_line_separator(ch) || is_zero_width_or_bidi(ch)
}

fn validate_label(label: &str) -> Result<String> {
    if label
        .chars()
        .any(|ch| ch.is_control() || is_line_separator(ch))
    {
        bail!("token label must not contain NUL or control characters");
    }
    let trimmed = label.trim();
    if trimmed.is_empty() {
        bail!("token label must not be empty");
    }
    if trimmed.chars().count() > MAX_LABEL_CHARS {
        bail!("token label exceeds maximum length of {MAX_LABEL_CHARS} characters");
    }
    Ok(trimmed.to_string())
}

fn validate_single_scope(raw: &str) -> Result<String> {
    if raw.chars().any(is_disallowed_scope_char) {
        bail!("token scope must not contain NUL, control, zero-width, or BiDi characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("token scope must not be empty");
    }
    if trimmed.chars().count() > MAX_SCOPE_CHARS {
        bail!("token scope exceeds maximum length of {MAX_SCOPE_CHARS} characters");
    }
    if trimmed.contains(['*', '?']) {
        bail!("token scope must not contain wildcard characters");
    }
    if trimmed == "." || trimmed.contains("..") || trimmed.contains('/') || trimmed.contains('\\') {
        bail!("token scope must not contain path separators or traversal segments");
    }
    Ok(trimmed.to_string())
}

fn validate_and_normalize_scopes(scopes: &[String]) -> Result<Vec<String>> {
    if scopes.is_empty() {
        bail!("guest token must specify at least one scope");
    }
    if scopes.len() > MAX_SCOPES_PER_TOKEN {
        bail!(
            "guest token cannot have more than {MAX_SCOPES_PER_TOKEN} scopes (got {})",
            scopes.len()
        );
    }

    let mut normalized = Vec::with_capacity(scopes.len());
    let mut seen_lower = HashSet::with_capacity(scopes.len());

    for raw in scopes {
        let valid = validate_single_scope(raw)?;
        if seen_lower.insert(valid.to_ascii_lowercase()) {
            normalized.push(valid);
        }
    }

    if normalized.is_empty() {
        bail!("guest token must specify at least one valid scope");
    }
    Ok(normalized)
}

fn compute_expiry(now: DateTime<Utc>, ttl_days: Option<u32>) -> Result<Option<String>> {
    let Some(days) = ttl_days else {
        return Ok(None);
    };
    if !(MIN_TTL_DAYS..=MAX_TTL_DAYS).contains(&days) {
        bail!("ttl_days must be between {MIN_TTL_DAYS} and {MAX_TTL_DAYS}, got {days}");
    }
    let duration = Duration::try_days(i64::from(days))
        .ok_or_else(|| anyhow!("ttl_days {days} is out of range"))?;
    let expiry = now
        .checked_add_signed(duration)
        .ok_or_else(|| anyhow!("ttl_days {days} overflows timestamp range"))?;
    Ok(Some(expiry.to_rfc3339()))
}

fn mint_guest_token(
    existing: &[GuestTokenRecord],
    label: String,
    scopes: Vec<String>,
    permission: TokenPermission,
    now: DateTime<Utc>,
    expires_at: Option<String>,
) -> CreatedGuestToken {
    let plaintext_token = generate_plaintext_token();
    let token_prefix: String = plaintext_token
        .chars()
        .take(TOKEN_DISPLAY_PREFIX_CHARS)
        .collect();
    let token_sha256 = sha256_hex(&plaintext_token);
    let id = generate_unique_token_id(existing);

    let record = GuestTokenRecord {
        id,
        label,
        token_prefix,
        token_sha256,
        scopes,
        permission,
        created_at: now.to_rfc3339(),
        expires_at,
        revoked: false,
        last_used_at: None,
    };

    CreatedGuestToken {
        record,
        plaintext_token,
    }
}

fn is_record_active(rec: &GuestTokenRecord, now: DateTime<Utc>) -> bool {
    if rec.revoked {
        return false;
    }
    if let Some(raw_expiry) = rec.expires_at.as_deref() {
        return parse_timestamp(raw_expiry).is_some_and(|exp_dt| exp_dt > now);
    }
    true
}

fn generate_plaintext_token() -> String {
    let mut bytes = [0u8; 32];
    bytes[..16].copy_from_slice(Uuid::new_v4().as_bytes());
    bytes[16..].copy_from_slice(Uuid::new_v4().as_bytes());
    format!("{TOKEN_SECRET_PREFIX}{}", hex::encode(bytes))
}

fn generate_unique_token_id(existing: &[GuestTokenRecord]) -> String {
    loop {
        let raw = Uuid::new_v4().simple().to_string();
        let candidate = format!("tok-{}", &raw[..TOKEN_ID_HEX_CHARS]);
        if !existing.iter().any(|rec| rec.id == candidate) {
            return candidate;
        }
    }
}

fn sha256_hex(input: &str) -> String {
    hex::encode(Sha256::digest(input.as_bytes()))
}

fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn load_token_records(paths: &StorePaths) -> Result<Vec<GuestTokenRecord>> {
    let path = tokens_file(paths);
    let meta = match std::fs::metadata(&path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to inspect guest token store {}", path.display()));
        }
    };

    if !meta.is_file() {
        bail!("guest token store is not a regular file: {}", path.display());
    }
    if meta.len() > MAX_TOKENS_FILE_BYTES {
        bail!(
            "guest token store {} exceeds maximum allowed size of {MAX_TOKENS_FILE_BYTES} bytes",
            path.display()
        );
    }

    let file = File::open(&path)
        .with_context(|| format!("failed to open guest token store {}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(MAX_TOKENS_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read guest token store {}", path.display()))?;
    if buf.len() as u64 > MAX_TOKENS_FILE_BYTES {
        bail!(
            "guest token store {} exceeds maximum allowed size of {MAX_TOKENS_FILE_BYTES} bytes",
            path.display()
        );
    }

    let records: Vec<GuestTokenRecord> = serde_json::from_slice(&buf)
        .with_context(|| format!("failed to parse guest token store {}", path.display()))?;
    Ok(records)
}

fn save_token_records(paths: &StorePaths, records: &[GuestTokenRecord]) -> Result<()> {
    let path = tokens_file(paths);
    let json =
        serde_json::to_string_pretty(records).context("failed to serialize guest token store")?;
    atomic_write_restricted(&path, json.as_bytes())
        .with_context(|| format!("failed to persist guest token store {}", path.display()))?;
    Ok(())
}

#[cfg(unix)]
fn atomic_write_restricted(path: &Path, bytes: &[u8]) -> Result<()> {
    use std::fs::{OpenOptions, Permissions};
    use std::io::Write;
    use std::os::unix::fs::{OpenOptionsExt, PermissionsExt};

    if let Some(parent) = path.parent().filter(|p| !p.as_os_str().is_empty()) {
        std::fs::create_dir_all(parent)
            .with_context(|| format!("failed to create parent dir {}", parent.display()))?;
    }
    let file_name = path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(TOKENS_FILE_NAME);
    let tmp_name = format!(".{}.{}.tmp", file_name, Uuid::new_v4().simple());
    let tmp_path = path.with_file_name(tmp_name);

    let mut file = match OpenOptions::new()
        .write(true)
        .create_new(true)
        .mode(0o600)
        .open(&tmp_path)
    {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::AlreadyExists => OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(true)
            .mode(0o600)
            .open(&tmp_path)
            .with_context(|| format!("failed to open temp file {}", tmp_path.display()))?,
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to create temp file {}", tmp_path.display()));
        }
    };

    if let Err(err) = file
        .set_permissions(Permissions::from_mode(0o600))
        .with_context(|| format!("failed to set 0600 permissions on {}", tmp_path.display()))
        .and_then(|()| {
            file.write_all(bytes)
                .with_context(|| format!("failed to write temp file {}", tmp_path.display()))
        })
        .and_then(|()| {
            file.sync_all()
                .with_context(|| format!("failed to sync temp file {}", tmp_path.display()))
        })
    {
        drop(file);
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    drop(file);

    if let Err(err) = std::fs::rename(&tmp_path, path).with_context(|| {
        format!(
            "failed to rename {} -> {}",
            tmp_path.display(),
            path.display()
        )
    }) {
        let _ = std::fs::remove_file(&tmp_path);
        return Err(err);
    }
    Ok(())
}

#[cfg(not(unix))]
fn atomic_write_restricted(path: &Path, bytes: &[u8]) -> Result<()> {
    crate::config::atomic_write(path, bytes)
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn test_paths() -> (tempfile::TempDir, StorePaths) {
        let dir = tempdir().expect("create tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        (dir, paths)
    }

    #[test]
    fn test_constant_time_eq() {
        assert!(constant_time_eq(b"", b""));
        assert!(constant_time_eq(b"pf_tok_deadbeef", b"pf_tok_deadbeef"));
        assert!(!constant_time_eq(b"pf_tok_deadbeef", b"pf_tok_deadbeee"));
        assert!(!constant_time_eq(b"abc", b"abc\0"));
        assert!(!constant_time_eq(b"abc\0", b"abc"));
        assert!(!constant_time_eq(b"short", b"much_longer_secret"));
        assert!(!constant_time_eq(b"", b"\0"));
    }

    #[test]
    fn test_extract_bearer_token_any_case_and_validation() {
        assert_eq!(
            extract_bearer_token(Some("Bearer pf_tok_abc123")),
            Some("pf_tok_abc123")
        );
        assert_eq!(
            extract_bearer_token(Some("bearer pf_tok_abc123")),
            Some("pf_tok_abc123")
        );
        assert_eq!(
            extract_bearer_token(Some("BEARER pf_tok_abc123")),
            Some("pf_tok_abc123")
        );
        assert_eq!(
            extract_bearer_token(Some("  bEaReR   pf_tok_abc123  ")),
            Some("pf_tok_abc123")
        );
        assert_eq!(
            extract_bearer_token(Some("BeArEr\tsecret-token")),
            Some("secret-token")
        );

        assert_eq!(extract_bearer_token(None), None);
        assert_eq!(extract_bearer_token(Some("")), None);
        assert_eq!(extract_bearer_token(Some("Bearer")), None);
        assert_eq!(extract_bearer_token(Some("Bearer   ")), None);
        assert_eq!(extract_bearer_token(Some("BearerNoSpace")), None);
        assert_eq!(extract_bearer_token(Some("Basic dXNlcjpwYXNz")), None);
        assert_eq!(extract_bearer_token(Some("Bearer tok with space")), None);
        assert_eq!(
            extract_bearer_token(Some("Bearer tok\r\nX-Injected: 1")),
            None
        );
        assert_eq!(extract_bearer_token(Some("Bearer tok\0nul")), None);
        // Non-ASCII multi-byte header must never panic on slicing.
        assert_eq!(extract_bearer_token(Some("ภาษาไทย token")), None);
    }

    #[test]
    fn test_token_permission_serde_and_default() {
        assert_eq!(TokenPermission::default(), TokenPermission::ReadOnly);
        assert_eq!(
            serde_json::to_string(&TokenPermission::ReadOnly).unwrap(),
            "\"read_only\""
        );
        assert_eq!(
            serde_json::to_string(&TokenPermission::ReadWrite).unwrap(),
            "\"read_write\""
        );
        let parsed_ro: TokenPermission = serde_json::from_str("\"read_only\"").unwrap();
        let parsed_rw: TokenPermission = serde_json::from_str("\"read_write\"").unwrap();
        assert_eq!(parsed_ro, TokenPermission::ReadOnly);
        assert_eq!(parsed_rw, TokenPermission::ReadWrite);
    }

    #[test]
    fn test_auth_context_helpers() {
        let local = AuthContext::LocalOpen;
        assert!(!local.is_read_only());
        assert!(local.can_write());
        assert_eq!(local.allowed_scopes(), None);
        assert!(local.can_access_scope("anything"));

        let master = AuthContext::Master;
        assert!(!master.is_read_only());
        assert!(master.can_write());
        assert_eq!(master.allowed_scopes(), None);
        assert!(master.can_access_scope("secrets"));

        let guest_ro = AuthContext::Guest {
            token_id: "tok-0123456789ab".to_string(),
            label: "Reader".to_string(),
            scopes: vec!["work".to_string(), "docs".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        assert!(guest_ro.is_read_only());
        assert!(!guest_ro.can_write());
        assert_eq!(
            guest_ro.allowed_scopes(),
            Some(&["work".to_string(), "docs".to_string()][..])
        );
        assert!(guest_ro.can_access_scope("work"));
        assert!(guest_ro.can_access_scope("  DOCS  "));
        assert!(!guest_ro.can_access_scope("private"));
        assert!(!guest_ro.can_access_scope(""));

        let guest_rw = AuthContext::Guest {
            token_id: "tok-fedcba987654".to_string(),
            label: "Writer".to_string(),
            scopes: vec!["work".to_string()],
            permission: TokenPermission::ReadWrite,
        };
        assert!(!guest_rw.is_read_only());
        assert!(guest_rw.can_write());
        assert!(guest_rw.can_access_scope("work"));
        assert!(!guest_rw.can_access_scope("docs"));
    }

    #[test]
    fn test_create_guest_token_csprng_and_no_plaintext_on_disk() {
        let (_dir, paths) = test_paths();

        let first = create_guest_token(
            &paths,
            "CI Reader",
            vec!["work".to_string(), "docs".to_string()],
            TokenPermission::ReadOnly,
            Some(30),
        )
        .expect("create first token");

        let second = create_guest_token(
            &paths,
            "Partner Agent",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            None,
        )
        .expect("create second token");

        // Plaintext tokens are CSPRNG-unique, prefixed with `pf_tok_` + 64 lowercase hex chars.
        assert_ne!(first.plaintext_token, second.plaintext_token);
        assert_ne!(first.record.id, second.record.id);
        assert!(first.plaintext_token.starts_with(TOKEN_SECRET_PREFIX));
        assert_eq!(first.plaintext_token.len(), TOKEN_SECRET_PREFIX.len() + 64);
        assert!(first.plaintext_token[TOKEN_SECRET_PREFIX.len()..]
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f')));

        // Record metadata integrity.
        assert!(first.record.id.starts_with("tok-"));
        assert_eq!(first.record.id.len(), 4 + TOKEN_ID_HEX_CHARS);
        assert_eq!(first.record.token_prefix.len(), TOKEN_DISPLAY_PREFIX_CHARS);
        assert!(first.plaintext_token.starts_with(&first.record.token_prefix));
        assert_eq!(first.record.token_sha256.len(), 64);
        assert_eq!(
            first.record.token_sha256,
            sha256_hex(&first.plaintext_token)
        );
        assert!(first.record.expires_at.is_some());
        assert!(second.record.expires_at.is_none());
        assert!(!first.record.revoked);

        // Plaintext secret must NEVER appear on disk in `tokens.json`.
        let store_path = tokens_file(&paths);
        let raw_on_disk = std::fs::read_to_string(&store_path).expect("read tokens.json");
        assert!(!raw_on_disk.contains(&first.plaintext_token));
        assert!(!raw_on_disk.contains(&second.plaintext_token));
        assert!(raw_on_disk.contains(&first.record.token_sha256));
        assert!(raw_on_disk.contains(&second.record.token_sha256));

        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&store_path)
                .expect("stat tokens.json")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        let listed = list_guest_tokens(&paths).expect("list tokens");
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, first.record.id);
        assert_eq!(listed[1].id, second.record.id);
    }

    #[test]
    fn test_create_guest_token_validation_and_normalization() {
        let (_dir, paths) = test_paths();

        // Label validation.
        assert!(create_guest_token(
            &paths,
            "   ",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None
        )
        .is_err());
        assert!(create_guest_token(
            &paths,
            &"a".repeat(MAX_LABEL_CHARS + 1),
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None
        )
        .is_err());
        assert!(create_guest_token(
            &paths,
            "bad\0label",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None
        )
        .is_err());
        assert!(create_guest_token(
            &paths,
            "bad\nlabel",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None
        )
        .is_err());

        // Scopes validation.
        assert!(create_guest_token(&paths, "ok", vec![], TokenPermission::ReadOnly, None).is_err());
        let too_many: Vec<String> = (0..=MAX_SCOPES_PER_TOKEN)
            .map(|i| format!("scope-{i}"))
            .collect();
        assert!(
            create_guest_token(&paths, "ok", too_many, TokenPermission::ReadOnly, None).is_err()
        );
        for bad_scope in [
            "",
            "   ",
            ".",
            "..",
            "a..b",
            "a/b",
            "a\\b",
            "scope\0nul",
            "scope\tctrl",
        ] {
            assert!(
                create_guest_token(
                    &paths,
                    "ok",
                    vec![bad_scope.to_string()],
                    TokenPermission::ReadOnly,
                    None
                )
                .is_err(),
                "expected scope {bad_scope:?} to be rejected"
            );
        }

        // TTL validation.
        assert!(create_guest_token(
            &paths,
            "ok",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(0)
        )
        .is_err());
        assert!(create_guest_token(
            &paths,
            "ok",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(MAX_TTL_DAYS + 1)
        )
        .is_err());

        // Valid edge TTLs and scope deduplication/trimming.
        let created = create_guest_token(
            &paths,
            "  Trimmed Label  ",
            vec![
                "  work  ".to_string(),
                "WORK".to_string(),
                "research".to_string(),
            ],
            TokenPermission::ReadOnly,
            Some(MAX_TTL_DAYS),
        )
        .expect("valid token with max ttl");
        assert_eq!(created.record.label, "Trimmed Label");
        assert_eq!(created.record.scopes, vec!["work", "research"]);
        assert!(created.record.expires_at.is_some());
    }

    #[test]
    fn test_master_token_env_precedence() {
        let none = master_token_from_lookup(|_| None);
        assert_eq!(none, None);

        let fallback = master_token_from_lookup(|key| match key {
            "PANYAFORGE_TOKEN" => Some("   ".to_string()),
            "NOSEKNOWS_TOKEN" => Some("  nk-secret  ".to_string()),
            "DATA_FACTORY_TOKEN" => Some("df-secret".to_string()),
            _ => None,
        });
        assert_eq!(fallback.as_deref(), Some("nk-secret"));

        let primary = master_token_from_lookup(|key| match key {
            "PANYAFORGE_TOKEN" => Some("pf-secret".to_string()),
            "NOSEKNOWS_TOKEN" => Some("nk-secret".to_string()),
            "DATA_FACTORY_TOKEN" => Some("df-secret".to_string()),
            _ => None,
        });
        assert_eq!(primary.as_deref(), Some("pf-secret"));

        let legacy = master_token_from_lookup(|key| match key {
            "DATA_FACTORY_TOKEN" => Some("df-secret".to_string()),
            _ => None,
        });
        assert_eq!(legacy.as_deref(), Some("df-secret"));
    }

    #[test]
    fn test_authenticate_master_vs_guest_read_only_and_read_write() {
        let (_dir, paths) = test_paths();

        let ro = create_guest_token(
            &paths,
            "RO Guest",
            vec!["docs".to_string()],
            TokenPermission::ReadOnly,
            Some(7),
        )
        .expect("create ro token");
        let rw = create_guest_token(
            &paths,
            "RW Guest",
            vec!["work".to_string(), "docs".to_string()],
            TokenPermission::ReadWrite,
            None,
        )
        .expect("create rw token");

        // Localhost open mode when no master token and !require_auth and no header.
        let open_ctx = authenticate_request_with_master(&paths, None, false, None)
            .expect("local open auth");
        assert_eq!(open_ctx, AuthContext::LocalOpen);

        // Guest token still authenticates on localhost when Bearer header IS supplied.
        let ro_header = format!("bEaReR {}", ro.plaintext_token);
        let local_guest =
            authenticate_request_with_master(&paths, Some(&ro_header), false, None)
                .expect("guest auth on localhost");
        assert_eq!(
            local_guest,
            AuthContext::Guest {
                token_id: ro.record.id.clone(),
                label: "RO Guest".to_string(),
                scopes: vec!["docs".to_string()],
                permission: TokenPermission::ReadOnly,
            }
        );
        assert!(local_guest.is_read_only());
        assert!(!local_guest.can_write());

        // `last_used_at` should now be recorded for the used token.
        let after_use = list_guest_tokens(&paths).expect("list after use");
        let ro_persisted = after_use
            .iter()
            .find(|r| r.id == ro.record.id)
            .expect("ro token persisted");
        assert!(ro_persisted.last_used_at.is_some());

        // Master token configured -> missing header rejected, master succeeds, guest RW succeeds.
        assert!(authenticate_request_with_master(&paths, None, false, Some("master-key")).is_err());
        assert!(authenticate_request_with_master(&paths, None, true, None).is_err());
        assert!(authenticate_request_with_master(
            &paths,
            Some("Bearer wrong-token"),
            false,
            Some("master-key")
        )
        .is_err());

        let master_ctx = authenticate_request_with_master(
            &paths,
            Some("bearer master-key"),
            true,
            Some("master-key"),
        )
        .expect("master auth");
        assert_eq!(master_ctx, AuthContext::Master);
        assert!(master_ctx.can_write());
        assert_eq!(master_ctx.allowed_scopes(), None);

        let rw_header = format!("Bearer {}", rw.plaintext_token);
        let rw_ctx = authenticate_request_with_master(
            &paths,
            Some(&rw_header),
            true,
            Some("master-key"),
        )
        .expect("rw guest auth");
        assert_eq!(
            rw_ctx,
            AuthContext::Guest {
                token_id: rw.record.id,
                label: "RW Guest".to_string(),
                scopes: vec!["work".to_string(), "docs".to_string()],
                permission: TokenPermission::ReadWrite,
            }
        );
        assert!(!rw_ctx.is_read_only());
        assert!(rw_ctx.can_write());
    }

    #[test]
    fn test_authenticate_rejects_revoked_token_by_id_and_label() {
        let (_dir, paths) = test_paths();

        let tok_a = create_guest_token(
            &paths,
            "Token Alpha",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create tok_a");
        let tok_b = create_guest_token(
            &paths,
            "Token Beta",
            vec!["work".to_string()],
            TokenPermission::ReadWrite,
            None,
        )
        .expect("create tok_b");

        assert!(revoke_guest_token(&paths, &tok_a.record.id).expect("revoke by id"));
        assert!(!revoke_guest_token(&paths, &tok_a.record.id).expect("second revoke idempotent"));
        assert!(revoke_guest_token(&paths, "token beta").expect("revoke by label"));
        assert!(!revoke_guest_token(&paths, "does-not-exist").expect("unknown revoke"));

        let header_a = format!("Bearer {}", tok_a.plaintext_token);
        let err_a = authenticate_request_with_master(&paths, Some(&header_a), true, None)
            .expect_err("revoked tok_a rejected");
        assert!(err_a.to_string().contains("revoked"));

        let header_b = format!("Bearer {}", tok_b.plaintext_token);
        let err_b = authenticate_request_with_master(&paths, Some(&header_b), true, None)
            .expect_err("revoked tok_b rejected");
        assert!(err_b.to_string().contains("revoked"));
    }

    #[test]
    fn test_authenticate_rejects_expired_and_invalid_expiry_tokens() {
        let (_dir, paths) = test_paths();

        let expired_tok = create_guest_token(
            &paths,
            "Expired Guest",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(1),
        )
        .expect("create expired candidate");

        let corrupt_tok = create_guest_token(
            &paths,
            "Corrupt Expiry Guest",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(1),
        )
        .expect("create corrupt candidate");

        let active_tok = create_guest_token(
            &paths,
            "Active Guest",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(5),
        )
        .expect("create active token");

        // Mutate persisted records to simulate past expiration and corrupted timestamp.
        let mut records = list_guest_tokens(&paths).expect("load records");
        for rec in &mut records {
            if rec.id == expired_tok.record.id {
                rec.expires_at = Some((Utc::now() - Duration::minutes(5)).to_rfc3339());
            } else if rec.id == corrupt_tok.record.id {
                rec.expires_at = Some("not-a-valid-rfc3339".to_string());
            }
        }
        save_token_records(&paths, &records).expect("save mutated records");

        let expired_hdr = format!("Bearer {}", expired_tok.plaintext_token);
        let exp_err = authenticate_request_with_master(&paths, Some(&expired_hdr), true, None)
            .expect_err("expired token rejected");
        assert!(exp_err.to_string().contains("expired"));

        let corrupt_hdr = format!("Bearer {}", corrupt_tok.plaintext_token);
        let corrupt_err = authenticate_request_with_master(&paths, Some(&corrupt_hdr), true, None)
            .expect_err("corrupt expiry fails closed");
        assert!(corrupt_err.to_string().contains("expiration"));

        let active_hdr = format!("Bearer {}", active_tok.plaintext_token);
        let ok = authenticate_request_with_master(&paths, Some(&active_hdr), true, None)
            .expect("active future token succeeds");
        assert!(matches!(ok, AuthContext::Guest { .. }));
    }

    #[test]
    fn test_narrow_scopes_and_cross_scope_rejection() {
        let allowed = ["work".to_string(), "docs".to_string()];

        // Unrestricted caller (`allowed == None`).
        assert_eq!(narrow_scopes(None, None).expect("unrestricted none"), None);
        assert_eq!(
            narrow_scopes(Some("   "), None).expect("unrestricted blank"),
            None
        );
        assert_eq!(
            narrow_scopes(Some("finance"), None).expect("unrestricted requested"),
            Some(vec!["finance".to_string()])
        );
        assert!(narrow_scopes(Some("../escape"), None).is_err());

        // Scoped guest omitting scope -> narrowed to full allowlist.
        assert_eq!(
            narrow_scopes(None, Some(&allowed)).expect("guest omitted scope"),
            Some(vec!["work".to_string(), "docs".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("  "), Some(&allowed)).expect("guest blank scope"),
            Some(vec!["work".to_string(), "docs".to_string()])
        );

        // Scoped guest requesting an allowed scope (exact and case-insensitive).
        assert_eq!(
            narrow_scopes(Some("docs"), Some(&allowed)).expect("guest exact allowed"),
            Some(vec!["docs".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("  WORK "), Some(&allowed)).expect("guest case-insensitive allowed"),
            Some(vec!["work".to_string()])
        );

        // Scoped guest requesting a scope outside allowlist -> forbidden.
        let err = narrow_scopes(Some("private"), Some(&allowed))
            .expect_err("cross-scope access must fail");
        assert!(err.to_string().contains("forbidden scope"));

        // Empty allowlist always fails closed.
        let empty: [String; 0] = [];
        let empty_err =
            narrow_scopes(None, Some(&empty)).expect_err("empty allowlist must fail closed");
        assert!(empty_err.to_string().contains("forbidden scope"));
    }

    #[test]
    fn test_active_guest_tokens_count_excludes_revoked_expired_and_corrupt() {
        let (_dir, paths) = test_paths();

        // Missing tokens.json returns 0.
        assert_eq!(active_guest_tokens_count(&paths), 0);

        let _active_no_exp = create_guest_token(
            &paths,
            "Active Forever",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create active no expiry");
        let _active_future = create_guest_token(
            &paths,
            "Active Future",
            vec!["docs".to_string()],
            TokenPermission::ReadWrite,
            Some(10),
        )
        .expect("create active future");
        let to_revoke = create_guest_token(
            &paths,
            "Revoked Guest",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create revoked candidate");
        let to_expire = create_guest_token(
            &paths,
            "Expired Guest",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(1),
        )
        .expect("create expired candidate");
        let to_corrupt_exp = create_guest_token(
            &paths,
            "Corrupt Expiry",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(1),
        )
        .expect("create corrupt expiry candidate");

        assert!(revoke_guest_token(&paths, &to_revoke.record.id).expect("revoke token"));

        let mut records = list_guest_tokens(&paths).expect("load records");
        for rec in &mut records {
            if rec.id == to_expire.record.id {
                rec.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            } else if rec.id == to_corrupt_exp.record.id {
                rec.expires_at = Some("not-a-timestamp".to_string());
            }
        }
        save_token_records(&paths, &records).expect("save mutated records");

        // Only the 2 non-revoked, non-expired tokens count as active.
        assert_eq!(active_guest_tokens_count(&paths), 2);

        // Corrupt tokens.json returns 0 safely.
        std::fs::write(tokens_file(&paths), b"{corrupt json").expect("write corrupt tokens.json");
        assert_eq!(active_guest_tokens_count(&paths), 0);
    }

    #[test]
    fn test_record_token_usage_updates_only_non_revoked_tokens() {
        let (_dir, paths) = test_paths();

        // Missing store or empty token_id returns Ok(false) without creating tokens.json.
        assert!(!record_token_usage(&paths, "tok-doesnotexist").expect("missing store"));
        assert!(!record_token_usage(&paths, "   ").expect("blank id"));
        assert!(!tokens_file(&paths).exists());

        let active = create_guest_token(
            &paths,
            "Usage Active",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create active token");
        let revoked = create_guest_token(
            &paths,
            "Usage Revoked",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create revoked token");

        assert!(active.record.last_used_at.is_none());
        assert!(record_token_usage(&paths, &active.record.id).expect("record active usage"));

        let after_active = list_guest_tokens(&paths).expect("list after active usage");
        let active_rec = after_active
            .iter()
            .find(|r| r.id == active.record.id)
            .expect("active record exists");
        let ts = active_rec
            .last_used_at
            .as_deref()
            .expect("last_used_at populated");
        assert!(parse_timestamp(ts).is_some());

        // Revoked and unknown tokens must return Ok(false) without rewriting tokens.json.
        assert!(revoke_guest_token(&paths, &revoked.record.id).expect("revoke token"));
        let before_raw = std::fs::read_to_string(tokens_file(&paths)).expect("read tokens.json");

        assert!(!record_token_usage(&paths, &revoked.record.id).expect("revoked usage ignored"));
        assert!(!record_token_usage(&paths, "tok-unknown00000").expect("unknown usage ignored"));

        let after_raw = std::fs::read_to_string(tokens_file(&paths)).expect("re-read tokens.json");
        assert_eq!(before_raw, after_raw);
    }

    #[test]
    fn test_rotate_guest_token_revokes_old_and_preserves_scopes_and_expiry() {
        let (_dir, paths) = test_paths();

        let original = create_guest_token(
            &paths,
            "VPS Sync",
            vec!["work".to_string(), "docs".to_string()],
            TokenPermission::ReadWrite,
            Some(14),
        )
        .expect("create original token");

        // Rotate by exact token ID.
        let rotated_1 = rotate_guest_token(&paths, &original.record.id).expect("rotate by id");
        assert_ne!(rotated_1.record.id, original.record.id);
        assert_ne!(rotated_1.plaintext_token, original.plaintext_token);
        assert_ne!(rotated_1.record.token_sha256, original.record.token_sha256);
        assert!(rotated_1.plaintext_token.starts_with(TOKEN_SECRET_PREFIX));
        assert_eq!(
            rotated_1.plaintext_token.len(),
            TOKEN_SECRET_PREFIX.len() + 64
        );
        assert_eq!(rotated_1.record.label, "VPS Sync");
        assert_eq!(
            rotated_1.record.scopes,
            vec!["work".to_string(), "docs".to_string()]
        );
        assert_eq!(rotated_1.record.permission, TokenPermission::ReadWrite);
        assert_eq!(rotated_1.record.expires_at, original.record.expires_at);
        assert!(!rotated_1.record.revoked);
        assert!(rotated_1.record.last_used_at.is_none());
        assert_eq!(active_guest_tokens_count(&paths), 1);

        // Old token is rejected as revoked; new token authenticates with identical scopes.
        let old_hdr = format!("Bearer {}", original.plaintext_token);
        let old_err = authenticate_request_with_master(&paths, Some(&old_hdr), true, None)
            .expect_err("old rotated token must be rejected");
        assert!(old_err.to_string().contains("revoked"));

        let new_hdr = format!("Bearer {}", rotated_1.plaintext_token);
        let new_ctx = authenticate_request_with_master(&paths, Some(&new_hdr), true, None)
            .expect("new rotated token must authenticate");
        assert_eq!(
            new_ctx,
            AuthContext::Guest {
                token_id: rotated_1.record.id.clone(),
                label: "VPS Sync".to_string(),
                scopes: vec!["work".to_string(), "docs".to_string()],
                permission: TokenPermission::ReadWrite,
            }
        );

        // Plaintext secrets never appear on disk and file permissions stay 0o600 on Unix.
        let store_path = tokens_file(&paths);
        let raw_on_disk = std::fs::read_to_string(&store_path).expect("read tokens.json");
        assert!(!raw_on_disk.contains(&original.plaintext_token));
        assert!(!raw_on_disk.contains(&rotated_1.plaintext_token));
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let mode = std::fs::metadata(&store_path)
                .expect("stat tokens.json")
                .permissions()
                .mode()
                & 0o777;
            assert_eq!(mode, 0o600);
        }

        // Rotating again by case-insensitive label skips the revoked original and rotates rotated_1.
        let rotated_2 = rotate_guest_token(&paths, "vps sync").expect("rotate by label");
        assert_ne!(rotated_2.record.id, rotated_1.record.id);
        assert_eq!(rotated_2.record.expires_at, original.record.expires_at);
        assert_eq!(active_guest_tokens_count(&paths), 1);

        let r1_hdr = format!("Bearer {}", rotated_1.plaintext_token);
        assert!(authenticate_request_with_master(&paths, Some(&r1_hdr), true, None).is_err());

        let r2_hdr = format!("Bearer {}", rotated_2.plaintext_token);
        let r2_ctx = authenticate_request_with_master(&paths, Some(&r2_hdr), true, None)
            .expect("second rotated token authenticates");
        assert_eq!(
            r2_ctx,
            AuthContext::Guest {
                token_id: rotated_2.record.id,
                label: "VPS Sync".to_string(),
                scopes: vec!["work".to_string(), "docs".to_string()],
                permission: TokenPermission::ReadWrite,
            }
        );

        // Rotating revoked, expired, unknown, or blank targets fails cleanly.
        assert!(rotate_guest_token(&paths, &original.record.id).is_err());
        assert!(rotate_guest_token(&paths, "unknown-label").is_err());
        assert!(rotate_guest_token(&paths, "   ").is_err());

        let expired = create_guest_token(
            &paths,
            "Expired Rotate",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            Some(1),
        )
        .expect("create expired candidate");
        let mut records = list_guest_tokens(&paths).expect("load records");
        for rec in &mut records {
            if rec.id == expired.record.id {
                rec.expires_at = Some((Utc::now() - Duration::minutes(5)).to_rfc3339());
            }
        }
        save_token_records(&paths, &records).expect("save expired record");
        assert!(rotate_guest_token(&paths, &expired.record.id).is_err());
    }

    #[test]
    fn test_format_vps_client_snippet() {
        let basic = format_vps_client_snippet("https://brain.example.com/", "<YOUR_TOKEN>");
        assert_eq!(basic["mcpServers"]["panyaforge"]["type"], "http");
        assert_eq!(
            basic["mcpServers"]["panyaforge"]["url"],
            "https://brain.example.com/mcp"
        );
        assert_eq!(
            basic["mcpServers"]["panyaforge"]["headers"]["Authorization"],
            "Bearer <YOUR_TOKEN>"
        );

        // Existing /mcp suffix is not duplicated.
        let with_mcp =
            format_vps_client_snippet("  https://brain.example.com:8443/mcp/  ", "pf_tok_demo");
        assert_eq!(
            with_mcp["mcpServers"]["panyaforge"]["url"],
            "https://brain.example.com:8443/mcp"
        );
        assert_eq!(
            with_mcp["mcpServers"]["panyaforge"]["headers"]["Authorization"],
            "Bearer pf_tok_demo"
        );

        // Blank inputs fall back to safe non-secret placeholders.
        let defaults = format_vps_client_snippet("   ", "   ");
        assert_eq!(
            defaults["mcpServers"]["panyaforge"]["url"],
            "https://your-vps.example.com/mcp"
        );
        assert_eq!(
            defaults["mcpServers"]["panyaforge"]["headers"]["Authorization"],
            "Bearer <YOUR_PANYAFORGE_TOKEN>"
        );
    }

    #[test]
    fn test_token_scope_escape_and_invalid_scope_names_rejected() {
        let (_dir, paths) = test_paths();
        let oversized = "a".repeat(MAX_SCOPE_CHARS + 1);
        let max_len_valid = "a".repeat(MAX_SCOPE_CHARS);

        let invalid_scopes = [
            "alpha\0beta",
            "\0",
            "alpha\nbeta",
            "alpha\r\nbeta",
            "alpha\tbeta",
            "alpha\u{2028}beta",
            "../beta",
            "..",
            ".",
            "alpha/../beta",
            "alpha/beta",
            "alpha\\beta",
            "",
            "   ",
            "\u{00a0}",
            oversized.as_str(),
        ];

        for bad in invalid_scopes {
            assert!(
                create_guest_token(
                    &paths,
                    "Adversarial Scope",
                    vec![bad.to_string()],
                    TokenPermission::ReadOnly,
                    None,
                )
                .is_err(),
                "create_guest_token must reject invalid scope {bad:?}"
            );

            // Invalid allowlist entries must also be rejected fail-closed by narrow_scopes.
            let bad_allowlist = [bad.to_string()];
            assert!(
                narrow_scopes(None, Some(&bad_allowlist)).is_err(),
                "narrow_scopes must reject invalid allowlist scope {bad:?}"
            );
        }

        // Non-blank invalid requested scopes must be rejected for both unrestricted and guest callers.
        let guest_allowed = ["alpha".to_string()];
        for bad_req in [
            "alpha\0beta",
            "alpha\nbeta",
            "../beta",
            "alpha/beta",
            "alpha\\beta",
            oversized.as_str(),
        ] {
            assert!(
                narrow_scopes(Some(bad_req), None).is_err(),
                "unrestricted narrow_scopes must reject {bad_req:?}"
            );
            let err = narrow_scopes(Some(bad_req), Some(&guest_allowed))
                .expect_err("guest narrow_scopes must reject invalid requested scope");
            assert!(
                err.to_string().contains("forbidden scope"),
                "expected forbidden scope error for {bad_req:?}, got: {err}"
            );
        }

        // More than MAX_SCOPES_PER_TOKEN scopes must be rejected in both create and narrow.
        let too_many: Vec<String> = (0..=MAX_SCOPES_PER_TOKEN)
            .map(|i| format!("scope-{i}"))
            .collect();
        assert!(narrow_scopes(None, Some(too_many.as_slice())).is_err());
        assert!(create_guest_token(
            &paths,
            "Too Many Scopes",
            too_many,
            TokenPermission::ReadOnly,
            None,
        )
        .is_err());

        // Exact boundaries (128 chars and 32 scopes) remain accepted.
        let exact_max_scopes: Vec<String> = (0..MAX_SCOPES_PER_TOKEN)
            .map(|i| {
                if i == 0 {
                    max_len_valid.clone()
                } else {
                    format!("scope-{i}")
                }
            })
            .collect();
        let created = create_guest_token(
            &paths,
            "Boundary Scopes",
            exact_max_scopes,
            TokenPermission::ReadOnly,
            None,
        )
        .expect("exact max scope length and count should succeed");
        assert_eq!(created.record.scopes.len(), MAX_SCOPES_PER_TOKEN);
        assert_eq!(
            narrow_scopes(Some(&max_len_valid), Some(created.record.scopes.as_slice()))
                .expect("exact 128-char scope should narrow cleanly"),
            Some(vec![max_len_valid])
        );
    }

    #[test]
    fn test_token_constant_time_and_prefix_collision_isolation() {
        let (_dir, paths) = test_paths();

        let tok_a = create_guest_token(
            &paths,
            "Prefix Token A",
            vec!["alpha".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create tok_a");
        let tok_b = create_guest_token(
            &paths,
            "Prefix Token B",
            vec!["beta".to_string()],
            TokenPermission::ReadWrite,
            None,
        )
        .expect("create tok_b");

        // Construct a wrong token sharing the entire prefix up to the final hex nibble.
        let mut wrong_same_prefix = tok_a.plaintext_token.clone();
        let last_char = wrong_same_prefix.pop().expect("non-empty token");
        let flipped_char = if last_char == '0' { '1' } else { '0' };
        wrong_same_prefix.push(flipped_char);

        assert_eq!(
            auth_failure_bucket_key(&wrong_same_prefix),
            auth_failure_bucket_key(&tok_a.plaintext_token)
        );
        assert_eq!(wrong_same_prefix.len(), tok_a.plaintext_token.len());
        assert!(!constant_time_eq(
            wrong_same_prefix.as_bytes(),
            tok_a.plaintext_token.as_bytes()
        ));
        assert!(constant_time_eq(
            tok_a.plaintext_token.as_bytes(),
            tok_a.plaintext_token.as_bytes()
        ));

        // Wrong token sharing the same 12-char prefix fails cleanly.
        let wrong_hdr = format!("Bearer {wrong_same_prefix}");
        let wrong_err = authenticate_request_with_master(&paths, Some(&wrong_hdr), true, None)
            .expect_err("wrong token sharing prefix must fail");
        assert!(wrong_err.to_string().contains("invalid bearer token"));

        // Truncated 12-char prefix alone also fails cleanly.
        let prefix_only_hdr = format!("Bearer {}", auth_failure_bucket_key(&tok_a.plaintext_token));
        let prefix_err =
            authenticate_request_with_master(&paths, Some(&prefix_only_hdr), true, None)
                .expect_err("prefix-only token must fail");
        assert!(prefix_err.to_string().contains("invalid bearer token"));

        // Valid token A and valid token B still authenticate to their own isolated contexts.
        let valid_a_hdr = format!("Bearer {}", tok_a.plaintext_token);
        let ctx_a = authenticate_request_with_master(&paths, Some(&valid_a_hdr), true, None)
            .expect("valid tok_a must authenticate cleanly");
        assert_eq!(
            ctx_a,
            AuthContext::Guest {
                token_id: tok_a.record.id,
                label: "Prefix Token A".to_string(),
                scopes: vec!["alpha".to_string()],
                permission: TokenPermission::ReadOnly,
            }
        );

        let valid_b_hdr = format!("Bearer {}", tok_b.plaintext_token);
        let ctx_b = authenticate_request_with_master(&paths, Some(&valid_b_hdr), true, None)
            .expect("valid tok_b must authenticate cleanly");
        assert_eq!(
            ctx_b,
            AuthContext::Guest {
                token_id: tok_b.record.id,
                label: "Prefix Token B".to_string(),
                scopes: vec!["beta".to_string()],
                permission: TokenPermission::ReadWrite,
            }
        );
    }

    #[test]
    fn test_token_auth_brute_force_rate_limit_blocks_repeated_invalid_guesses() {
        let _rl_guard = RATE_LIMIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, paths) = test_paths();

        let valid_tok = create_guest_token(
            &paths,
            "Valid Unrelated Guest",
            vec!["alpha".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create valid token");

        // Non-hex prefix cannot collide with CSPRNG `pf_tok_<64hex>` tokens from any test.
        let brute_prefix = "pf_tok_zzzzz";
        for attempt in 0..AUTH_FAILURE_LIMIT {
            let guess_hdr = format!("Bearer {brute_prefix}_guess_{attempt:04}");
            let err = authenticate_request_with_master(&paths, Some(&guess_hdr), true, None)
                .expect_err("invalid brute-force guess must fail");
            assert!(
                !err.to_string().contains("rate limit"),
                "attempt {} should fail auth before triggering rate limit, got: {err}",
                attempt + 1
            );
        }

        // The 21st attempt against the same 12-char prefix must be rejected by the rate limiter.
        let blocked_hdr = format!("Bearer {brute_prefix}_guess_0020");
        let blocked_err = authenticate_request_with_master(&paths, Some(&blocked_hdr), true, None)
            .expect_err("21st bad attempt must trigger rate limit");
        assert!(
            blocked_err.to_string().contains("rate limit"),
            "expected rate limit error on 21st attempt, got: {blocked_err}"
        );

        // An unrelated valid token must never be blocked by brute-force against another prefix.
        let valid_hdr = format!("Bearer {}", valid_tok.plaintext_token);
        let valid_ctx = authenticate_request_with_master(&paths, Some(&valid_hdr), true, None)
            .expect("unrelated valid token must still pass");
        assert_eq!(
            valid_ctx,
            AuthContext::Guest {
                token_id: valid_tok.record.id,
                label: "Valid Unrelated Guest".to_string(),
                scopes: vec!["alpha".to_string()],
                permission: TokenPermission::ReadOnly,
            }
        );

        // Repeated valid master authentications never trip the failure rate limiter.
        for _ in 0..=AUTH_FAILURE_LIMIT {
            let master_ctx = authenticate_request_with_master(
                &paths,
                Some("Bearer master_valid_zzzz_secret"),
                true,
                Some("master_valid_zzzz_secret"),
            )
            .expect("valid master token must never be rate-limited");
            assert_eq!(master_ctx, AuthContext::Master);
        }

        // Clearing the rate-limit table unblocks the previously throttled prefix cleanly.
        clear_auth_rate_limit_for_tests();
        let after_clear_err =
            authenticate_request_with_master(&paths, Some(&blocked_hdr), true, None)
                .expect_err("invalid token still fails after clearing rate limit");
        assert!(
            after_clear_err.to_string().contains("invalid bearer token"),
            "expected normal auth failure after rate limit reset, got: {after_clear_err}"
        );
        clear_auth_rate_limit_for_tests();
    }

    #[test]
    fn test_narrow_scopes_never_widens_guest_access_on_case_or_whitespace_tricks() {
        let alpha_only = ["alpha".to_string()];
        let beta_only = ["beta".to_string()];
        let multi = ["alpha".to_string(), "beta".to_string()];

        // Whitespace and case variants of an allowed scope canonicalize strictly inside the allowlist.
        assert_eq!(
            narrow_scopes(Some(" ALPHA "), Some(&alpha_only))
                .expect("trimmed uppercase alpha matches allowed alpha"),
            Some(vec!["alpha".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("alpha"), Some(&alpha_only))
                .expect("exact alpha matches allowed alpha"),
            Some(vec!["alpha".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some(" ALPHA "), Some(&multi))
                .expect("multi-scope guest narrows strictly to alpha"),
            Some(vec!["alpha".to_string()])
        );

        // Empty or whitespace-only request NEVER widens a guest to unrestricted (`None`).
        assert_eq!(
            narrow_scopes(Some(""), Some(&alpha_only))
                .expect("empty scope keeps guest pinned to allowlist"),
            Some(vec!["alpha".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("   "), Some(&beta_only))
                .expect("whitespace scope keeps guest pinned to allowlist"),
            Some(vec!["beta".to_string()])
        );

        // Wildcard `*` and cross-scope case/whitespace tricks are strictly rejected.
        for forbidden in ["*", " * ", "ALPHA*", "beta", " BETA "] {
            let err = narrow_scopes(Some(forbidden), Some(&alpha_only))
                .expect_err("wildcard or out-of-scope request must fail");
            assert!(
                err.to_string().contains("forbidden scope"),
                "expected forbidden scope for {forbidden:?}, got: {err}"
            );
        }
        for cross in [" ALPHA ", "alpha", "*"] {
            let err = narrow_scopes(Some(cross), Some(&beta_only))
                .expect_err("cross-scope access must fail");
            assert!(
                err.to_string().contains("forbidden scope"),
                "expected forbidden scope for {cross:?}, got: {err}"
            );
        }

        // AuthContext::can_access_scope enforces the same strict scope hygiene.
        let guest = AuthContext::Guest {
            token_id: "tok-0123456789ab".to_string(),
            label: "Alpha Guest".to_string(),
            scopes: vec!["alpha".to_string()],
            permission: TokenPermission::ReadOnly,
        };
        assert!(guest.can_access_scope(" ALPHA "));
        assert!(guest.can_access_scope("alpha"));
        assert!(!guest.can_access_scope("*"));
        assert!(!guest.can_access_scope(""));
        assert!(!guest.can_access_scope("   "));
        assert!(!guest.can_access_scope("alpha\n"));
        assert!(!guest.can_access_scope("alpha\0"));
        assert!(!guest.can_access_scope("../alpha"));
    }

    #[test]
    fn test_phase38_narrow_scopes_rejects_wildcard_bidi_nul_and_traversal() {
        let (_dir, paths) = test_paths();
        let allowed = [
            "work".to_string(),
            "งานวิจัย".to_string(),
            "โครงการ-Alpha".to_string(),
        ];

        let spoofed_scopes = [
            // Unicode zero-width / invisible spoofing chars
            "work\u{200B}",
            "\u{200B}work",
            "work\u{200C}",
            "work\u{200D}",
            "work\u{FEFF}",
            "work\u{2060}",
            "work\u{00AD}",
            "work\u{034F}",
            "work\u{180E}",
            "\u{200B}",
            "  \u{200B}  ",
            "งานวิจัย\u{200B}",
            // Unicode BiDi override / isolate / mark chars
            "work\u{202E}",
            "\u{202E}krow",
            "work\u{202A}",
            "work\u{202C}",
            "work\u{202D}",
            "work\u{2066}personal\u{2069}",
            "work\u{200E}",
            "work\u{200F}",
            "work\u{061C}",
            "งานวิจัย\u{202E}",
            // NUL bytes, C0/DEL/C1 controls, and Unicode line/paragraph separators
            "work\0",
            "\0",
            "work\0personal",
            "work\n",
            "work\r\n",
            "work\t",
            " \t ",
            "work\x1b",
            "work\x7f",
            "work\u{0085}",
            "work\u{2028}",
            "work\u{2029}",
            // Wildcard injection
            "*",
            " * ",
            "**",
            "work*",
            "*work",
            "?",
            "work?",
            "งานวิจัย*",
            // Path separators and traversal segments
            "../personal",
            "..\\personal",
            "..",
            ".",
            "./work",
            ".\\work",
            "work/personal",
            "work\\personal",
            "/etc/passwd",
            "../งานวิจัย",
        ];

        for bad in spoofed_scopes {
            assert!(
                narrow_scopes(Some(bad), None).is_err(),
                "unrestricted narrow_scopes must reject spoofed scope {bad:?}"
            );

            let guest_err = narrow_scopes(Some(bad), Some(&allowed))
                .expect_err("guest narrow_scopes must reject spoofed scope");
            assert!(
                guest_err.to_string().contains("forbidden scope"),
                "expected forbidden scope for {bad:?}, got: {guest_err}"
            );

            let poisoned_allowlist = [bad.to_string()];
            let allowlist_err = narrow_scopes(None, Some(&poisoned_allowlist))
                .expect_err("poisoned allowlist must fail closed");
            assert!(
                allowlist_err.to_string().contains("forbidden scope"),
                "expected forbidden scope for poisoned allowlist {bad:?}, got: {allowlist_err}"
            );

            assert!(
                create_guest_token(
                    &paths,
                    "Spoofed Scope Token",
                    vec![bad.to_string()],
                    TokenPermission::ReadOnly,
                    None,
                )
                .is_err(),
                "create_guest_token must reject spoofed scope {bad:?}"
            );
        }

        // Empty and whitespace-only allowlists (including mixed valid + blank) fail closed.
        let whitespace_allowlists: &[&[&str]] = &[
            &[],
            &[""],
            &["   "],
            &["\u{00A0}"],
            &["\u{3000}"],
            &["\t"],
            &["\u{200B}"],
            &["work", "   "],
            &["work", "\u{00A0}"],
        ];
        for raw_list in whitespace_allowlists {
            let owned: Vec<String> = raw_list.iter().copied().map(str::to_owned).collect();
            let err_none = narrow_scopes(None, Some(owned.as_slice()))
                .expect_err("empty/whitespace allowlist must fail closed on None request");
            assert!(
                err_none.to_string().contains("forbidden scope"),
                "expected forbidden scope for allowlist {raw_list:?}, got: {err_none}"
            );
            let err_req = narrow_scopes(Some("work"), Some(owned.as_slice()))
                .expect_err("empty/whitespace allowlist must fail closed on explicit request");
            assert!(
                err_req.to_string().contains("forbidden scope"),
                "expected forbidden scope for allowlist {raw_list:?}, got: {err_req}"
            );
        }

        // AuthContext::can_access_scope also rejects every spoofing vector fail-closed.
        let guest = AuthContext::Guest {
            token_id: "tok-phase38test00".to_string(),
            label: "Phase38 Guest".to_string(),
            scopes: allowed.to_vec(),
            permission: TokenPermission::ReadOnly,
        };
        for bad in [
            "*",
            "work\u{200B}",
            "work\u{202E}",
            "work\0",
            "../personal",
            "งานวิจัย\u{200B}",
        ] {
            assert!(
                !guest.can_access_scope(bad),
                "can_access_scope must reject {bad:?}"
            );
        }

        // Valid ASCII case-insensitive and Thai scope matching remains intact.
        assert_eq!(
            narrow_scopes(Some("WORK"), Some(&allowed)).expect("uppercase ASCII matches"),
            Some(vec!["work".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("  WoRk  "), Some(&allowed)).expect("trimmed mixed-case matches"),
            Some(vec!["work".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("งานวิจัย"), Some(&allowed)).expect("exact Thai scope matches"),
            Some(vec!["งานวิจัย".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("  งานวิจัย  "), Some(&allowed))
                .expect("trimmed Thai scope matches"),
            Some(vec!["งานวิจัย".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("โครงการ-alpha"), Some(&allowed))
                .expect("mixed Thai + lowercase ASCII matches canonical casing"),
            Some(vec!["โครงการ-Alpha".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("โครงการ-ALPHA"), Some(&allowed))
                .expect("mixed Thai + uppercase ASCII matches canonical casing"),
            Some(vec!["โครงการ-Alpha".to_string()])
        );
        assert_eq!(
            narrow_scopes(None, Some(&allowed)).expect("omitted request keeps guest allowlist"),
            Some(allowed.to_vec())
        );
        assert_eq!(
            narrow_scopes(Some("   "), Some(&allowed))
                .expect("plain space request keeps guest allowlist"),
            Some(allowed.to_vec())
        );
        assert_eq!(
            narrow_scopes(Some("งานวิจัย"), None).expect("unrestricted Thai scope passes"),
            Some(vec!["งานวิจัย".to_string()])
        );
        assert_eq!(
            narrow_scopes(Some("  โครงการ-Alpha  "), None)
                .expect("unrestricted trimmed Thai+ASCII scope passes"),
            Some(vec!["โครงการ-Alpha".to_string()])
        );
        assert!(guest.can_access_scope("WORK"));
        assert!(guest.can_access_scope("  งานวิจัย  "));
        assert!(guest.can_access_scope("โครงการ-alpha"));

        // Out-of-allowlist Thai scope still fails closed.
        let cross_thai = narrow_scopes(Some("ส่วนตัว"), Some(&allowed))
            .expect_err("out-of-allowlist Thai scope must be rejected");
        assert!(cross_thai.to_string().contains("forbidden scope"));
    }

    static RATE_LIMIT_TEST_LOCK: Mutex<()> = Mutex::new(());

    #[test]
    fn test_phase40_empty_auth_header_and_prefix_dos_hardening() {
        let _rl_guard = RATE_LIMIT_TEST_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let (_dir, paths) = test_paths();

        // Empty / whitespace-only Authorization header must fail closed even when !auth_required.
        assert!(authenticate_request_with_master(&paths, Some(""), false, None).is_err());
        assert!(authenticate_request_with_master(&paths, Some("   \t "), false, None).is_err());
        assert_eq!(
            authenticate_request_with_master(&paths, None, false, None).expect("absent -> LocalOpen"),
            AuthContext::LocalOpen
        );

        // Flooding invalid guesses sharing a valid token's 12-char prefix rate-limits guesses
        // without locking out the valid active guest or master token.
        let guest = create_guest_token(
            &paths,
            "Prefix DoS Target",
            vec!["work".to_string()],
            TokenPermission::ReadOnly,
            None,
        )
        .expect("create guest token");
        let shared_prefix = auth_failure_bucket_key(&guest.plaintext_token);

        for attempt in 0..=AUTH_FAILURE_LIMIT {
            let guess = format!("Bearer {shared_prefix}_invalid_{attempt:04}");
            let err = authenticate_request_with_master(&paths, Some(&guess), true, None)
                .expect_err("invalid guess must fail");
            if attempt == AUTH_FAILURE_LIMIT {
                assert!(
                    err.to_string().contains("rate limit"),
                    "expected rate limit on guess {}, got: {err}",
                    attempt + 1
                );
            }
        }

        let valid_guest_hdr = format!("Bearer {}", guest.plaintext_token);
        let ctx = authenticate_request_with_master(&paths, Some(&valid_guest_hdr), true, None)
            .expect("valid active guest token must not be DoS'd by prefix rate limit");
        assert!(matches!(ctx, AuthContext::Guest { .. }));

        let master_secret = format!("{shared_prefix}_real_master_secret");
        let master_hdr = format!("Bearer {master_secret}");
        let master_ctx = authenticate_request_with_master(
            &paths,
            Some(&master_hdr),
            true,
            Some(&master_secret),
        )
        .expect("valid master token must not be DoS'd by prefix rate limit");
        assert_eq!(master_ctx, AuthContext::Master);

        clear_auth_rate_limit_for_tests();
    }
}
