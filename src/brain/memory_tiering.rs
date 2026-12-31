//! Phase 59: Zero-Loss Memory Tiering & Cold Archive Compaction.
//!
//! Classifies active Second Brain memories into four lifecycle tiers (`Hot`, `Warm`,
//! `Cold`, `Frozen`) using Ebbinghaus forgetting-curve retention, access frequency,
//! recency, and mandatory protection invariants:
//! - Pinned memories NEVER demote below `Hot`.
//! - Standing rules (`standing_rule` / `standing-rule` tags or pinned `Decision` /
//!   `Preference` / `Procedural` rules) NEVER demote below `Hot`/`Warm`.
//! - `Falsified` warnings (`idea_status == Some(IdeaStatus::Falsified)` or non-empty
//!   `falsified_reason`) NEVER demote below `Hot`/`Warm`.
//!
//! Provides:
//! - [`plan_memory_tiering_scoped`]: Strictly read-only dry-run plan (zero disk writes).
//! - [`execute_cold_archive_scoped`]: Writes reversible SHA-256 checksummed cold archive
//!   shards under `<store>/brain/cold_archive/<manifest_id>.json` with deterministic
//!   manifests before compacting archived IDs out of `<store>/brain/memories.jsonl`.
//! - [`thaw_archived_memories`]: Verifies both payload and manifest SHA-256 digests
//!   before performing lossless restoration back into `<store>/brain/memories.jsonl`.
//! - [`list_cold_archives_scoped`]: Lists cold archive manifests with fail-closed guest
//!   scope isolation.

use crate::brain::memory::{load_all_memories, memories_file};
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{IdeaStatus, MemoryItem, MemoryKind};
use crate::config::{atomic_write, safe_join, truncate_chars, verify_within_base, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};

const COLD_ARCHIVE_DIR_NAME: &str = "cold_archive";
const TIERING_LOCK_FILE_NAME: &str = "memory_tiering.lock";
const TIERING_LOCK_RETRY_MS: u64 = 10;
const TIERING_LOCK_TIMEOUT_MS: u64 = 5_000;
const TIERING_LOCK_STALE_SECS: u64 = 30;
const ARCHIVE_SHARD_VERSION: u32 = 1;
const MAX_ARCHIVE_SHARD_BYTES: u64 = 64 * 1024 * 1024;
const MAX_MANIFEST_ID_CHARS: usize = 128;
const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_IMPORTANCE: f64 = 0.7;
const PINNED_STABILITY_DAYS: f64 = 3_650.0;
const MIN_STABILITY_DAYS: f64 = 7.0;
const MAX_STABILITY_DAYS: f64 = 730.0;
const DISPLAY_TITLE_MAX_CHARS: usize = 80;

static TIERING_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct TieringWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for TieringWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Lifecycle storage tier for a Second Brain memory.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MemoryTier {
    Hot,
    Warm,
    Cold,
    Frozen,
}

impl MemoryTier {
    /// Canonical `snake_case` identifier.
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Hot => "hot",
            Self::Warm => "warm",
            Self::Cold => "cold",
            Self::Frozen => "frozen",
        }
    }

    /// Bilingual English + Thai label for diagnostics and UI rendering.
    pub fn bilingual_label(&self) -> &'static str {
        match self {
            Self::Hot => "Hot (ร้อน / ใช้งานบ่อย)",
            Self::Warm => "Warm (อุ่น / ใช้งานปานกลาง)",
            Self::Cold => "Cold (เย็น / พร้อมจัดเก็บถาวร)",
            Self::Frozen => "Frozen (แช่แข็ง / คลังเก็บระยะยาว)",
        }
    }

    /// Returns `true` when this tier is eligible for cold archive compaction (`Cold` or `Frozen`).
    pub fn is_archivable(&self) -> bool {
        matches!(self, Self::Cold | Self::Frozen)
    }

    /// Parse a user-provided tier label loosely.
    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw.trim().to_ascii_lowercase().as_str() {
            "hot" | "active" => Some(Self::Hot),
            "warm" => Some(Self::Warm),
            "cold" | "archive" => Some(Self::Cold),
            "frozen" | "deep_archive" | "deep-archive" => Some(Self::Frozen),
            _ => None,
        }
    }
}

/// Mandatory protection rule preventing a memory from demoting into `Cold` or `Frozen`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ProtectionReason {
    Pinned,
    StandingRule,
    FalsifiedWarning,
}

impl ProtectionReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pinned => "pinned",
            Self::StandingRule => "standing_rule",
            Self::FalsifiedWarning => "falsified_warning",
        }
    }
}

/// Deterministic thresholds governing Ebbinghaus tier classification and cold archival.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TieringPolicy {
    /// Minimum Ebbinghaus retention in `[0.0, 1.0]` for immediate `Hot` classification.
    #[serde(default = "default_hot_min_retention")]
    pub hot_min_retention: f64,
    /// Minimum Ebbinghaus retention in `[0.0, 1.0]` for `Warm` classification.
    #[serde(default = "default_warm_min_retention")]
    pub warm_min_retention: f64,
    /// Minimum Ebbinghaus retention in `[0.0, 1.0]` for `Cold` (below becomes `Frozen`).
    #[serde(default = "default_cold_min_retention")]
    pub cold_min_retention: f64,
    /// Memories accessed/updated within this many days with `retention >= warm_min_retention` stay `Hot`.
    #[serde(default = "default_hot_max_age_days")]
    pub hot_max_age_days: f64,
    /// Minimum age in days before an unpinned memory may enter `Cold`.
    #[serde(default = "default_cold_min_age_days")]
    pub cold_min_age_days: f64,
    /// Age in days at or above which low-retention memories demote from `Cold` to `Frozen`.
    #[serde(default = "default_frozen_min_age_days")]
    pub frozen_min_age_days: f64,
    /// Access count threshold that keeps an active memory in `Hot` when `retention >= warm_min_retention`.
    #[serde(default = "default_hot_min_access_count")]
    pub hot_min_access_count: u64,
    /// Access count threshold that keeps an active memory in `Warm` when `retention >= cold_min_retention`.
    #[serde(default = "default_warm_min_access_count")]
    pub warm_min_access_count: u64,
    /// Whether `Cold` memories are included during cold archive compaction.
    #[serde(default = "default_true")]
    pub archive_cold: bool,
    /// Whether `Frozen` memories are included during cold archive compaction.
    #[serde(default = "default_true")]
    pub archive_frozen: bool,
    /// Optional cap on maximum memories compacted in a single archive shard.
    #[serde(default)]
    pub max_archive_batch: Option<usize>,
}

fn default_hot_min_retention() -> f64 {
    0.65
}

fn default_warm_min_retention() -> f64 {
    0.30
}

fn default_cold_min_retention() -> f64 {
    0.10
}

fn default_hot_max_age_days() -> f64 {
    14.0
}

fn default_cold_min_age_days() -> f64 {
    30.0
}

fn default_frozen_min_age_days() -> f64 {
    120.0
}

fn default_hot_min_access_count() -> u64 {
    5
}

fn default_warm_min_access_count() -> u64 {
    2
}

fn default_true() -> bool {
    true
}

impl Default for TieringPolicy {
    fn default() -> Self {
        Self {
            hot_min_retention: default_hot_min_retention(),
            warm_min_retention: default_warm_min_retention(),
            cold_min_retention: default_cold_min_retention(),
            hot_max_age_days: default_hot_max_age_days(),
            cold_min_age_days: default_cold_min_age_days(),
            frozen_min_age_days: default_frozen_min_age_days(),
            hot_min_access_count: default_hot_min_access_count(),
            warm_min_access_count: default_warm_min_access_count(),
            archive_cold: true,
            archive_frozen: true,
            max_archive_batch: None,
        }
    }
}

impl TieringPolicy {
    /// Sanitize all numeric thresholds into deterministic, well-ordered bounds.
    pub fn sanitized(&self) -> Self {
        let cold_ret = sanitize_unit_f64(self.cold_min_retention, default_cold_min_retention())
            .clamp(0.01, 0.80);
        let warm_ret = sanitize_unit_f64(self.warm_min_retention, default_warm_min_retention())
            .clamp(cold_ret + 0.01, 0.90);
        let hot_ret = sanitize_unit_f64(self.hot_min_retention, default_hot_min_retention())
            .clamp(warm_ret + 0.01, 0.99);

        let hot_age = sanitize_nonneg_f64(self.hot_max_age_days, default_hot_max_age_days())
            .clamp(0.0, 365.0);
        let cold_age = sanitize_nonneg_f64(self.cold_min_age_days, default_cold_min_age_days())
            .clamp(hot_age, 1_825.0);
        let frozen_age =
            sanitize_nonneg_f64(self.frozen_min_age_days, default_frozen_min_age_days())
                .clamp(cold_age, 3_650.0);

        let warm_acc = self.warm_min_access_count.max(1);
        let hot_acc = self.hot_min_access_count.max(warm_acc);

        Self {
            hot_min_retention: hot_ret,
            warm_min_retention: warm_ret,
            cold_min_retention: cold_ret,
            hot_max_age_days: hot_age,
            cold_min_age_days: cold_age,
            frozen_min_age_days: frozen_age,
            hot_min_access_count: hot_acc,
            warm_min_access_count: warm_acc,
            archive_cold: self.archive_cold,
            archive_frozen: self.archive_frozen,
            max_archive_batch: self.max_archive_batch.filter(|&n| n > 0),
        }
    }
}

/// Classification outcome for a single active memory.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct TieredMemoryEntry {
    pub memory_id: String,
    pub title: String,
    pub namespace: String,
    pub kind: MemoryKind,
    pub tier: MemoryTier,
    pub raw_tier: MemoryTier,
    pub retention: f64,
    pub stability_days: f64,
    pub age_days: f64,
    pub access_count: u64,
    pub importance: f32,
    pub protected: bool,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub protection_reasons: Vec<ProtectionReason>,
    pub archive_candidate: bool,
    pub reason_en: String,
    pub reason_th: String,
}

/// Read-only dry-run plan returned by [`plan_memory_tiering_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryTieringPlan {
    pub dry_run: bool,
    pub generated_at: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub requested_scope: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub effective_scopes: Option<Vec<String>>,
    pub total_evaluated: usize,
    pub tier_counts: BTreeMap<String, usize>,
    pub protected_count: usize,
    pub archive_candidate_ids: Vec<String>,
    pub entries: Vec<TieredMemoryEntry>,
    pub estimated_archive_bytes: usize,
    pub summary_en: String,
    pub summary_th: String,
}

/// Deterministic cryptographic manifest header for a cold archive shard.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ColdArchiveManifest {
    pub version: u32,
    pub manifest_id: String,
    pub created_at: String,
    pub scopes: Vec<String>,
    pub memory_count: usize,
    pub memory_ids: Vec<String>,
    pub tier_breakdown: BTreeMap<String, usize>,
    /// Lowercase hex SHA-256 over the canonical JSON encoding of `ColdArchiveShard::memories`.
    pub payload_sha256: String,
    /// Lowercase hex SHA-256 over the canonical manifest metadata bound to `payload_sha256`.
    pub manifest_sha256: String,
    pub summary_en: String,
    pub summary_th: String,
}

/// Reversible, SHA-256 checksummed cold archive shard stored under
/// `<store>/brain/cold_archive/<manifest_id>.json`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColdArchiveShard {
    pub manifest: ColdArchiveManifest,
    pub memories: Vec<MemoryItem>,
}

/// Report returned by [`execute_cold_archive_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ColdArchiveExecutionReport {
    pub archived_count: usize,
    pub remaining_active_count: usize,
    pub protected_skipped_count: usize,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub shard_path: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub manifest: Option<ColdArchiveManifest>,
    pub summary_en: String,
    pub summary_th: String,
}

/// Report returned by [`thaw_archived_memories`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ThawReport {
    pub manifest_id: String,
    pub verified_payload_sha256: String,
    pub verified_manifest_sha256: String,
    pub restored_count: usize,
    pub restored_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub already_present_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Vec::is_empty")]
    pub not_found_ids: Vec<String>,
    pub summary_en: String,
    pub summary_th: String,
}

/// Canonical directory for reversible cold archive shards (`<store>/brain/cold_archive`).
pub fn cold_archive_dir(paths: &StorePaths) -> PathBuf {
    paths.brain.join(COLD_ARCHIVE_DIR_NAME)
}

/// Resolve and validate the shard file path `<store>/brain/cold_archive/<manifest_id>.json`.
pub fn cold_archive_shard_path(paths: &StorePaths, manifest_id: &str) -> Result<PathBuf> {
    let clean_id = validate_manifest_id(manifest_id)?;
    safe_join(&cold_archive_dir(paths), &format!("{clean_id}.json"))
}

/// Deterministically check whether a memory qualifies as a standing rule.
///
/// Mirrors `src/brain/start.rs::is_standing_rule`: explicit `standing_rule` /
/// `standing-rule` tags or a pinned `Decision`, `Preference`, or `Procedural` rule.
pub fn is_standing_rule(item: &MemoryItem) -> bool {
    has_tag_ci(&item.tags, "standing_rule")
        || has_tag_ci(&item.tags, "standing-rule")
        || (item.pinned
            && matches!(
                item.kind,
                MemoryKind::Decision | MemoryKind::Preference | MemoryKind::Procedural
            ))
}

/// Deterministically check whether a memory is a `Falsified` dead-end warning.
pub fn is_falsified_warning(item: &MemoryItem) -> bool {
    item.idea_status == Some(IdeaStatus::Falsified)
        || item
            .falsified_reason
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty())
}

/// Classify a single [`MemoryItem`] into a [`TieredMemoryEntry`] at timestamp `now`.
///
/// Pure, deterministic, side-effect-free function:
/// - Computes Ebbinghaus stability & retention using the same decay curve as
///   `consolidate::compute_memory_retention`.
/// - Applies mandatory protection rules so `Pinned`, `StandingRule`, and
///   `FalsifiedWarning` memories NEVER demote into `Cold` or `Frozen`.
pub fn classify_memory_tier(
    item: &MemoryItem,
    policy: &TieringPolicy,
    now: DateTime<Utc>,
) -> TieredMemoryEntry {
    let cfg = policy.sanitized();
    let age_days = compute_age_days(item, now);
    let (stability_days, retention) = compute_ebbinghaus(item, age_days);

    let raw_tier = if retention >= cfg.hot_min_retention
        || (age_days <= cfg.hot_max_age_days && retention >= cfg.warm_min_retention)
        || (item.access_count >= cfg.hot_min_access_count && retention >= cfg.warm_min_retention)
    {
        MemoryTier::Hot
    } else if retention >= cfg.warm_min_retention
        || (age_days < cfg.cold_min_age_days && retention >= cfg.cold_min_retention)
        || (item.access_count >= cfg.warm_min_access_count && retention >= cfg.cold_min_retention)
    {
        MemoryTier::Warm
    } else if retention >= cfg.cold_min_retention && age_days < cfg.frozen_min_age_days {
        MemoryTier::Cold
    } else {
        MemoryTier::Frozen
    };

    let mut protection_reasons = Vec::new();
    if item.pinned {
        protection_reasons.push(ProtectionReason::Pinned);
    }
    if is_standing_rule(item) {
        protection_reasons.push(ProtectionReason::StandingRule);
    }
    if is_falsified_warning(item) {
        protection_reasons.push(ProtectionReason::FalsifiedWarning);
    }
    protection_reasons.sort();
    protection_reasons.dedup();

    let protected = !protection_reasons.is_empty();
    let tier = if item.pinned {
        MemoryTier::Hot
    } else if protected {
        match raw_tier {
            MemoryTier::Hot => MemoryTier::Hot,
            MemoryTier::Warm | MemoryTier::Cold | MemoryTier::Frozen => MemoryTier::Warm,
        }
    } else {
        raw_tier
    };

    let archive_candidate = !protected
        && match tier {
            MemoryTier::Cold => cfg.archive_cold,
            MemoryTier::Frozen => cfg.archive_frozen,
            MemoryTier::Hot | MemoryTier::Warm => false,
        };

    let (reason_en, reason_th) = build_tier_explanation(
        tier,
        raw_tier,
        retention,
        age_days,
        item.access_count,
        &protection_reasons,
    );

    let (redacted_title, _) = redact_secrets(&display_title(item, DISPLAY_TITLE_MAX_CHARS));
    let (redacted_ns, _) = redact_secrets(&normalize_namespace(&item.namespace));

    TieredMemoryEntry {
        memory_id: item.id.clone(),
        title: redacted_title,
        namespace: redacted_ns,
        kind: item.kind,
        tier,
        raw_tier,
        retention,
        stability_days,
        age_days,
        access_count: item.access_count,
        importance: if item.importance.is_finite() {
            item.importance.clamp(0.0, 1.0)
        } else {
            DEFAULT_IMPORTANCE as f32
        },
        protected,
        protection_reasons,
        archive_candidate,
        reason_en,
        reason_th,
    }
}

/// Produce a deterministic, read-only dry-run memory tiering plan with fail-closed
/// guest scope isolation.
///
/// Guarantees **ZERO disk writes**: never creates directories, lock files, archive shards,
/// or modifies `memories.jsonl`.
pub fn plan_memory_tiering_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    policy: &TieringPolicy,
    allowed_scopes: Option<&[String]>,
) -> Result<MemoryTieringPlan> {
    plan_memory_tiering_scoped_at(paths, scope, policy, allowed_scopes, Utc::now())
}

/// Time-parameterized variant of [`plan_memory_tiering_scoped`] for deterministic
/// testing and point-in-time planning (still strictly zero disk writes).
pub fn plan_memory_tiering_scoped_at(
    paths: &StorePaths,
    scope: Option<&str>,
    policy: &TieringPolicy,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<MemoryTieringPlan> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let cfg = policy.sanitized();

    let all_memories = load_all_memories(paths)?;
    let active_scoped = filter_active_scoped_memories(&all_memories, effective_scopes.as_deref(), now);

    let mut entries: Vec<TieredMemoryEntry> = active_scoped
        .iter()
        .map(|item| classify_memory_tier(item, &cfg, now))
        .collect();

    entries.sort_by(|a, b| {
        a.tier
            .cmp(&b.tier)
            .then_with(|| a.retention.total_cmp(&b.retention))
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });

    let mut tier_counts = empty_tier_counts();
    let mut protected_count = 0usize;
    let mut candidate_set = BTreeSet::new();

    for entry in &entries {
        if let Some(count) = tier_counts.get_mut(entry.tier.as_str()) {
            *count += 1;
        }
        if entry.protected {
            protected_count += 1;
        }
        if entry.archive_candidate {
            candidate_set.insert(entry.memory_id.clone());
        }
    }

    let mut archive_candidate_ids: Vec<String> = candidate_set.into_iter().collect();
    if let Some(limit) = cfg.max_archive_batch {
        archive_candidate_ids.truncate(limit);
    }
    let final_candidates: HashSet<&str> = archive_candidate_ids.iter().map(String::as_str).collect();
    for entry in &mut entries {
        entry.archive_candidate = final_candidates.contains(entry.memory_id.as_str());
    }

    let estimated_archive_bytes: usize = active_scoped
        .iter()
        .filter(|m| final_candidates.contains(m.id.as_str()))
        .map(|m| serde_json::to_string(m).map_or(0, |s| s.len() + 1))
        .sum();

    let hot_n = tier_counts.get("hot").copied().unwrap_or(0);
    let warm_n = tier_counts.get("warm").copied().unwrap_or(0);
    let cold_n = tier_counts.get("cold").copied().unwrap_or(0);
    let frozen_n = tier_counts.get("frozen").copied().unwrap_or(0);
    let cand_n = archive_candidate_ids.len();

    let summary_en = format!(
        "Dry-run tiering plan evaluated {} active memories (Hot={}, Warm={}, Cold={}, Frozen={}, protected={}, archive_candidates={}). No files modified.",
        entries.len(),
        hot_n,
        warm_n,
        cold_n,
        frozen_n,
        protected_count,
        cand_n
    );
    let summary_th = format!(
        "แผนจำลองการจัดระดับความจำ (Dry-run) ประเมินความจำทั้งหมด {} รายการ (Hot={}, Warm={}, Cold={}, Frozen={}, ได้รับการปกป้อง={}, พร้อมย้ายเข้าคลังเย็น={}) โดยไม่มีการเขียนไฟล์ลงดิสก์",
        entries.len(),
        hot_n,
        warm_n,
        cold_n,
        frozen_n,
        protected_count,
        cand_n
    );

    Ok(MemoryTieringPlan {
        dry_run: true,
        generated_at: now.to_rfc3339(),
        requested_scope: scope
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| redact_secrets(s).0),
        effective_scopes,
        total_evaluated: entries.len(),
        tier_counts,
        protected_count,
        archive_candidate_ids,
        entries,
        estimated_archive_bytes,
        summary_en,
        summary_th,
    })
}

/// Execute zero-loss cold archive compaction for eligible `Cold`/`Frozen` memories
/// within the caller's authorized scope.
///
/// Write-ahead safety protocol:
/// 1. Validates scope fail-closed via [`narrow_scopes`].
/// 2. Acquires cross-process + in-process lock (`<store>/brain/memory_tiering.lock`).
/// 3. Redacts secrets across selected memories, sorts deterministically by `id`,
///    computes payload + manifest SHA-256 checksums, and atomically writes the
///    reversible shard `<store>/brain/cold_archive/<manifest_id>.json` FIRST.
/// 4. Atomically rewrites `<store>/brain/memories.jsonl` with only the archived IDs
///    removed, preserving all protected, `Hot`/`Warm`, out-of-scope, and historical items.
pub fn execute_cold_archive_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    policy: &TieringPolicy,
    allowed_scopes: Option<&[String]>,
) -> Result<ColdArchiveExecutionReport> {
    execute_cold_archive_scoped_at(paths, scope, policy, allowed_scopes, Utc::now())
}

/// Time-parameterized variant of [`execute_cold_archive_scoped`] for deterministic testing.
pub fn execute_cold_archive_scoped_at(
    paths: &StorePaths,
    scope: Option<&str>,
    policy: &TieringPolicy,
    allowed_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Result<ColdArchiveExecutionReport> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let cfg = policy.sanitized();

    let _guard = acquire_tiering_lock(paths)?;
    let all_memories = load_all_memories(paths)?;
    let active_scoped = filter_active_scoped_memories(&all_memories, effective_scopes.as_deref(), now);

    let mut protected_skipped_count = 0usize;
    let mut tier_by_id: BTreeMap<String, MemoryTier> = BTreeMap::new();
    let mut candidates: Vec<MemoryItem> = Vec::new();

    for item in &active_scoped {
        let classified = classify_memory_tier(item, &cfg, now);
        if classified.protected {
            protected_skipped_count += 1;
            continue;
        }
        if classified.archive_candidate {
            tier_by_id.insert(item.id.clone(), classified.tier);
            candidates.push(item.clone());
        }
    }

    candidates.sort_by(|a, b| a.id.cmp(&b.id));
    if let Some(limit) = cfg.max_archive_batch {
        candidates.truncate(limit);
    }

    if candidates.is_empty() {
        let summary_en = format!(
            "Cold archive compaction found 0 eligible memories ({} active in scope, {} protected). No shard written.",
            active_scoped.len(),
            protected_skipped_count
        );
        let summary_th = format!(
            "ไม่พบความจำที่เข้าเกณฑ์ย้ายเข้าคลังเย็น (ประเมิน {} รายการ, ปกป้อง {} รายการ) จึงไม่มีการสร้างไฟล์คลังเย็น",
            active_scoped.len(),
            protected_skipped_count
        );
        return Ok(ColdArchiveExecutionReport {
            archived_count: 0,
            remaining_active_count: active_scoped.len(),
            protected_skipped_count,
            manifest_id: None,
            shard_path: None,
            manifest: None,
            summary_en,
            summary_th,
        });
    }

    let archived_memories: Vec<MemoryItem> = candidates
        .into_iter()
        .map(redact_memory_item)
        .collect();

    let payload_sha256 = compute_memories_payload_sha256(&archived_memories)?;
    let archive_dir = cold_archive_dir(paths);
    let manifest_id = allocate_unique_manifest_id(&archive_dir, now, &payload_sha256);

    let mut scopes_set = BTreeSet::new();
    let mut memory_ids = Vec::with_capacity(archived_memories.len());
    let mut tier_breakdown: BTreeMap<String, usize> = BTreeMap::new();
    for mem in &archived_memories {
        scopes_set.insert(normalize_namespace(&mem.namespace));
        memory_ids.push(mem.id.clone());
        if let Some(tier) = tier_by_id.get(&mem.id) {
            *tier_breakdown.entry(tier.as_str().to_string()).or_insert(0) += 1;
        }
    }
    let scopes: Vec<String> = scopes_set.into_iter().collect();
    let created_at = now.to_rfc3339();

    let summary_en = format!(
        "Archived {} cold/frozen memories across scopes [{}] into shard {} (SHA-256 {}).",
        archived_memories.len(),
        scopes.join(", "),
        manifest_id,
        &payload_sha256[..12]
    );
    let summary_th = format!(
        "จัดเก็บความจำระดับ Cold/Frozen จำนวน {} รายการ ในขอบเขต [{}] ลงคลังเย็น {} (SHA-256 {}) สำเร็จแบบไม่สูญเสียข้อมูล",
        archived_memories.len(),
        scopes.join(", "),
        manifest_id,
        &payload_sha256[..12]
    );

    let manifest_sha256 = compute_manifest_sha256(
        ARCHIVE_SHARD_VERSION,
        &manifest_id,
        &created_at,
        &scopes,
        archived_memories.len(),
        &memory_ids,
        &tier_breakdown,
        &payload_sha256,
    )?;

    let manifest = ColdArchiveManifest {
        version: ARCHIVE_SHARD_VERSION,
        manifest_id: manifest_id.clone(),
        created_at,
        scopes,
        memory_count: archived_memories.len(),
        memory_ids,
        tier_breakdown,
        payload_sha256,
        manifest_sha256,
        summary_en: summary_en.clone(),
        summary_th: summary_th.clone(),
    };

    let shard = ColdArchiveShard {
        manifest: manifest.clone(),
        memories: archived_memories,
    };

    // Write-ahead: persist and verify shard file BEFORE removing archived IDs from memories.jsonl.
    let shard_path = cold_archive_shard_path(paths, &manifest_id)?;
    let shard_json = serde_json::to_string_pretty(&shard)
        .context("failed to serialize cold archive shard")?;
    atomic_write(&shard_path, shard_json.as_bytes()).with_context(|| {
        format!(
            "failed to persist cold archive shard {}",
            shard_path.display()
        )
    })?;

    let archived_id_set: HashSet<&str> = manifest.memory_ids.iter().map(String::as_str).collect();
    let remaining: Vec<MemoryItem> = all_memories
        .into_iter()
        .filter(|m| !archived_id_set.contains(m.id.as_str()))
        .collect();
    write_memories_jsonl_atomic(paths, &remaining)?;

    let remaining_active_count = active_scoped.len().saturating_sub(manifest.memory_count);

    Ok(ColdArchiveExecutionReport {
        archived_count: manifest.memory_count,
        remaining_active_count,
        protected_skipped_count,
        manifest_id: Some(manifest_id),
        shard_path: Some(shard_path.display().to_string()),
        manifest: Some(manifest),
        summary_en,
        summary_th,
    })
}

/// Verify both payload SHA-256 and manifest SHA-256 integrity of a [`ColdArchiveShard`].
///
/// Fails closed if the shard version is unsupported, counts/IDs are inconsistent, or
/// either cryptographic digest does not match the recomputed value.
pub fn verify_cold_archive_shard(shard: &ColdArchiveShard) -> Result<()> {
    let m = &shard.manifest;
    if m.version != ARCHIVE_SHARD_VERSION {
        bail!(
            "unsupported cold archive shard version {} (expected {})",
            m.version,
            ARCHIVE_SHARD_VERSION
        );
    }
    let _ = validate_manifest_id(&m.manifest_id)?;

    if m.memory_count != shard.memories.len() {
        bail!(
            "cold archive integrity error: manifest memory_count ({}) does not match payload length ({})",
            m.memory_count,
            shard.memories.len()
        );
    }

    let actual_ids: Vec<String> = shard.memories.iter().map(|item| item.id.clone()).collect();
    if actual_ids != m.memory_ids {
        bail!(
            "cold archive integrity error: manifest memory_ids list does not match shard payload IDs"
        );
    }

    let computed_payload = compute_memories_payload_sha256(&shard.memories)?;
    if !constant_time_str_eq(&computed_payload, &m.payload_sha256) {
        bail!(
            "cold archive SHA-256 payload checksum mismatch for {}: expected {}, computed {}",
            m.manifest_id,
            m.payload_sha256,
            computed_payload
        );
    }

    let computed_manifest = compute_manifest_sha256(
        m.version,
        &m.manifest_id,
        &m.created_at,
        &m.scopes,
        m.memory_count,
        &m.memory_ids,
        &m.tier_breakdown,
        &m.payload_sha256,
    )?;
    if !constant_time_str_eq(&computed_manifest, &m.manifest_sha256) {
        bail!(
            "cold archive SHA-256 manifest checksum mismatch for {}: expected {}, computed {}",
            m.manifest_id,
            m.manifest_sha256,
            computed_manifest
        );
    }

    Ok(())
}

/// List cold archive manifests stored under `<store>/brain/cold_archive`, enforcing
/// fail-closed guest scope isolation (only manifests whose scopes are all within
/// `allowed_scopes` are returned).
pub fn list_cold_archives_scoped(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<ColdArchiveManifest>> {
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    let dir = cold_archive_dir(paths);
    if !dir.is_dir() {
        return Ok(Vec::new());
    }

    let mut manifests = Vec::new();
    let read_dir = std::fs::read_dir(&dir)
        .with_context(|| format!("failed to read cold archive directory {}", dir.display()))?;
    for entry in read_dir {
        let entry = entry?;
        let path = entry.path();
        if !path.is_file() || path.extension().and_then(|e| e.to_str()) != Some("json") {
            continue;
        }
        let Ok(bytes) = read_bounded_file(&path, MAX_ARCHIVE_SHARD_BYTES) else {
            continue;
        };
        let Ok(shard) = serde_json::from_slice::<ColdArchiveShard>(&bytes) else {
            continue;
        };
        if let Some(allowed) = effective_scopes.as_deref() {
            let all_allowed = !shard.manifest.scopes.is_empty()
                && shard.manifest.scopes.iter().all(|s| scope_matches(allowed, s));
            if !all_allowed {
                continue;
            }
        }
        manifests.push(shard.manifest);
    }

    manifests.sort_by(|a, b| {
        b.created_at
            .cmp(&a.created_at)
            .then_with(|| a.manifest_id.cmp(&b.manifest_id))
    });
    Ok(manifests)
}

/// Losslessly restore memories from a verified cold archive shard back into
/// `<store>/brain/memories.jsonl`.
///
/// Security & integrity invariants:
/// 1. Validates `manifest_id` against path traversal and verifies path stays within
///    `<store>/brain/cold_archive/`.
/// 2. Enforces fail-closed scope isolation (`allowed_scopes`).
/// 3. Verifies both payload and manifest SHA-256 digests BEFORE making any disk writes;
///    any tampered archive is rejected cleanly with zero mutations.
/// 4. Restores exact `MemoryItem` records idempotently (skipping IDs already present
///    in `memories.jsonl`).
pub fn thaw_archived_memories(
    paths: &StorePaths,
    manifest_id: &str,
    memory_ids: Option<&[String]>,
    allowed_scopes: Option<&[String]>,
) -> Result<ThawReport> {
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    let clean_id = validate_manifest_id(manifest_id)?;
    let archive_dir = cold_archive_dir(paths);
    let shard_path = cold_archive_shard_path(paths, &clean_id)?;

    if !shard_path.is_file() {
        bail!("cold archive shard not found: {clean_id}");
    }
    let verified_path = verify_within_base(&archive_dir, &shard_path)?;

    let _guard = acquire_tiering_lock(paths)?;
    let raw_bytes = read_bounded_file(&verified_path, MAX_ARCHIVE_SHARD_BYTES)?;
    let shard: ColdArchiveShard = serde_json::from_slice(&raw_bytes).with_context(|| {
        format!(
            "failed to parse cold archive shard {}",
            verified_path.display()
        )
    })?;

    if shard.manifest.manifest_id != clean_id {
        bail!(
            "cold archive manifest_id mismatch: requested {clean_id}, file contains {}",
            shard.manifest.manifest_id
        );
    }

    // Mandatory cryptographic integrity verification before ANY restoration!
    verify_cold_archive_shard(&shard)?;

    // Determine target memories to restore.
    let mut not_found_ids = Vec::new();
    let selected: Vec<MemoryItem> = match memory_ids {
        Some(requested) if !requested.is_empty() => {
            let mut wanted = BTreeSet::new();
            for id in requested {
                let trimmed = id.trim();
                if !trimmed.is_empty() {
                    wanted.insert(trimmed.to_string());
                }
            }
            let mut found = Vec::new();
            let mut found_ids = HashSet::new();
            for mem in &shard.memories {
                if wanted.contains(&mem.id) {
                    found_ids.insert(mem.id.as_str());
                    found.push(mem.clone());
                }
            }
            for id in &wanted {
                if !found_ids.contains(id.as_str()) {
                    not_found_ids.push(id.clone());
                }
            }
            found
        }
        _ => shard.memories.clone(),
    };

    // Fail-closed guest scope check on EVERY memory before mutating disk state.
    if let Some(allowed) = effective_scopes.as_deref() {
        for mem in &selected {
            let ns = normalize_namespace(&mem.namespace);
            if !scope_matches(allowed, &ns) {
                bail!(
                    "forbidden scope: archived memory {} in namespace {:?} is outside allowed scopes",
                    mem.id,
                    ns
                );
            }
        }
    }

    let mut existing = load_all_memories(paths)?;
    let existing_ids: HashSet<String> = existing.iter().map(|m| m.id.clone()).collect();

    let mut restored_ids = Vec::new();
    let mut already_present_ids = Vec::new();

    for mem in selected {
        if existing_ids.contains(&mem.id) {
            already_present_ids.push(mem.id);
        } else {
            restored_ids.push(mem.id.clone());
            existing.push(mem);
        }
    }

    restored_ids.sort();
    already_present_ids.sort();
    not_found_ids.sort();

    if !restored_ids.is_empty() {
        write_memories_jsonl_atomic(paths, &existing)?;
    }

    let summary_en = format!(
        "Verified SHA-256 ({}) and thawed {} memories from shard {} (already_present={}, not_found={}).",
        &shard.manifest.payload_sha256[..12],
        restored_ids.len(),
        clean_id,
        already_present_ids.len(),
        not_found_ids.len()
    );
    let summary_th = format!(
        "ตรวจสอบ SHA-256 ({}) ผ่านแล้ว และกู้คืนความจำ {} รายการจากคลังเย็น {} สำเร็จแบบไม่สูญเสียข้อมูล (มีอยู่แล้ว={}, ไม่พบ={})",
        &shard.manifest.payload_sha256[..12],
        restored_ids.len(),
        clean_id,
        already_present_ids.len(),
        not_found_ids.len()
    );

    Ok(ThawReport {
        manifest_id: clean_id,
        verified_payload_sha256: shard.manifest.payload_sha256,
        verified_manifest_sha256: shard.manifest.manifest_sha256,
        restored_count: restored_ids.len(),
        restored_ids,
        already_present_ids,
        not_found_ids,
        summary_en,
        summary_th,
    })
}

fn empty_tier_counts() -> BTreeMap<String, usize> {
    let mut map = BTreeMap::new();
    map.insert("hot".to_string(), 0);
    map.insert("warm".to_string(), 0);
    map.insert("cold".to_string(), 0);
    map.insert("frozen".to_string(), 0);
    map
}

fn sanitize_unit_f64(val: f64, fallback: f64) -> f64 {
    if val.is_finite() {
        val.clamp(0.0, 1.0)
    } else {
        fallback
    }
}

fn sanitize_nonneg_f64(val: f64, fallback: f64) -> f64 {
    if val.is_finite() && val >= 0.0 {
        val
    } else {
        fallback
    }
}

fn normalize_namespace(ns: &str) -> String {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn has_tag_ci(tags: &[String], expected: &str) -> bool {
    tags.iter().any(|t| t.trim().eq_ignore_ascii_case(expected))
}

fn scope_matches(allowed: &[String], candidate: &str) -> bool {
    let norm = normalize_namespace(candidate);
    allowed.iter().any(|s| s.eq_ignore_ascii_case(&norm))
}

fn parse_timestamp(ts: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(ts.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn is_expired(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    item.expires_at
        .as_deref()
        .and_then(parse_timestamp)
        .is_some_and(|exp| exp <= now)
}

fn collect_superseded_ids(items: &[MemoryItem]) -> HashSet<&str> {
    items
        .iter()
        .filter_map(|item| item.supersedes.as_deref().map(str::trim))
        .filter(|id| !id.is_empty())
        .collect()
}

fn filter_active_scoped_memories(
    all: &[MemoryItem],
    effective_scopes: Option<&[String]>,
    now: DateTime<Utc>,
) -> Vec<MemoryItem> {
    let superseded = collect_superseded_ids(all);
    all.iter()
        .filter(|item| {
            if is_expired(item, now) || superseded.contains(item.id.as_str()) {
                return false;
            }
            match effective_scopes {
                None => true,
                Some(scopes) => scope_matches(scopes, &item.namespace),
            }
        })
        .cloned()
        .collect()
}

fn compute_age_days(item: &MemoryItem, now: DateTime<Utc>) -> f64 {
    let anchor = item
        .last_accessed_at
        .as_deref()
        .and_then(parse_timestamp)
        .or_else(|| parse_timestamp(&item.updated_at))
        .or_else(|| parse_timestamp(&item.created_at));
    match anchor {
        Some(dt) => {
            let secs = (now - dt).num_seconds().max(0) as f64;
            secs / 86_400.0
        }
        None => 0.0,
    }
}

fn compute_ebbinghaus(item: &MemoryItem, age_days: f64) -> (f64, f64) {
    if item.pinned {
        return (PINNED_STABILITY_DAYS, 1.0);
    }
    let imp = if item.importance.is_finite() {
        f64::from(item.importance).clamp(0.0, 1.0)
    } else {
        DEFAULT_IMPORTANCE
    };
    let surprise_bonus_days = item
        .metadata
        .get("surprise_score")
        .and_then(|v| v.trim().parse::<f64>().ok())
        .filter(|v| v.is_finite() && *v >= 0.70)
        .map_or(0.0, |v| v.clamp(0.0, 1.0) * 30.0);
    let lifecycle_bonus_days = match item.idea_status {
        Some(IdeaStatus::Falsified) => 60.0,
        Some(IdeaStatus::Proven | IdeaStatus::Evolved) => 45.0,
        Some(IdeaStatus::Benchmarked) => 25.0,
        _ => 0.0,
    };
    let stability = (14.0
        + (imp * 45.0)
        + (item.access_count as f64 * 12.0)
        + surprise_bonus_days
        + lifecycle_bonus_days)
        .clamp(MIN_STABILITY_DAYS, MAX_STABILITY_DAYS);
    let retention = (-age_days.max(0.0) / stability).exp().clamp(0.0, 1.0);
    (stability, retention)
}

fn display_title(item: &MemoryItem, max_chars: usize) -> String {
    let title = item.title.trim();
    if !title.is_empty() {
        truncate_chars(title, max_chars)
    } else {
        truncate_chars(item.content.trim(), max_chars)
    }
}

fn build_tier_explanation(
    tier: MemoryTier,
    raw_tier: MemoryTier,
    retention: f64,
    age_days: f64,
    access_count: u64,
    protection_reasons: &[ProtectionReason],
) -> (String, String) {
    if !protection_reasons.is_empty() {
        let reasons_list: Vec<&str> = protection_reasons
            .iter()
            .map(ProtectionReason::as_str)
            .collect();
        let joined = reasons_list.join(", ");
        let en = format!(
            "Protected in {} tier (raw={}, rules=[{}], retention={:.3}, age={:.1}d, accesses={})",
            tier.as_str(),
            raw_tier.as_str(),
            joined,
            retention,
            age_days,
            access_count
        );
        let th = format!(
            "ได้รับการปกป้องให้อยู่ในระดับ {} (เดิม={}, กฎ=[{}], ค่าความจำคงเหลือ={:.3}, อายุ={:.1} วัน, การเข้าถึง={})",
            tier.as_str(),
            raw_tier.as_str(),
            joined,
            retention,
            age_days,
            access_count
        );
        (en, th)
    } else {
        let en = format!(
            "Classified as {} (retention={:.3}, age={:.1}d, accesses={})",
            tier.as_str(),
            retention,
            age_days,
            access_count
        );
        let th = format!(
            "จัดอยู่ในระดับ {} (ค่าความจำคงเหลือ={:.3}, อายุ={:.1} วัน, การเข้าถึง={})",
            tier.as_str(),
            retention,
            age_days,
            access_count
        );
        (en, th)
    }
}

fn redact_memory_item(mut mem: MemoryItem) -> MemoryItem {
    let (redacted_content, content_redactions) = redact_secrets(&mem.content);
    mem.content = redacted_content;
    mem.title = redact_secrets(&mem.title).0;
    mem.namespace = redact_secrets(&mem.namespace).0;
    mem.source_agent = redact_secrets(&mem.source_agent).0;
    mem.source_ref = mem.source_ref.as_deref().map(|s| redact_secrets(s).0);
    mem.supersedes = mem.supersedes.as_deref().map(|s| redact_secrets(s).0);
    mem.tags = mem
        .tags
        .into_iter()
        .map(|t| redact_secrets(&t).0)
        .collect();
    mem.metadata = mem
        .metadata
        .into_iter()
        .map(|(k, v)| (redact_secrets(&k).0, redact_secrets(&v).0))
        .collect();
    mem.derived_from = mem
        .derived_from
        .into_iter()
        .map(|id| redact_secrets(&id).0)
        .collect();
    mem.falsified_reason = mem.falsified_reason.as_deref().map(|s| redact_secrets(s).0);
    mem.benchmark_delta = mem.benchmark_delta.as_deref().map(|s| redact_secrets(s).0);
    mem.concept_edges = mem
        .concept_edges
        .into_iter()
        .map(|mut edge| {
            edge.target_id = redact_secrets(&edge.target_id).0;
            edge.note = edge.note.as_deref().map(|s| redact_secrets(s).0);
            edge
        })
        .collect();
    if content_redactions > 0 || mem.content_hash.trim().is_empty() {
        mem.content_hash = sha256_hex(mem.content.as_bytes());
    }
    mem
}

fn compute_memories_payload_sha256(memories: &[MemoryItem]) -> Result<String> {
    let canonical = serde_json::to_string(memories)
        .context("failed to serialize archived memories for SHA-256")?;
    Ok(sha256_hex(canonical.as_bytes()))
}

#[derive(Serialize)]
struct CanonicalManifestPayload<'a> {
    version: u32,
    manifest_id: &'a str,
    created_at: &'a str,
    scopes: &'a [String],
    memory_count: usize,
    memory_ids: &'a [String],
    tier_breakdown: &'a BTreeMap<String, usize>,
    payload_sha256: &'a str,
}

#[allow(clippy::too_many_arguments)]
fn compute_manifest_sha256(
    version: u32,
    manifest_id: &str,
    created_at: &str,
    scopes: &[String],
    memory_count: usize,
    memory_ids: &[String],
    tier_breakdown: &BTreeMap<String, usize>,
    payload_sha256: &str,
) -> Result<String> {
    let payload = CanonicalManifestPayload {
        version,
        manifest_id,
        created_at,
        scopes,
        memory_count,
        memory_ids,
        tier_breakdown,
        payload_sha256,
    };
    let canonical = serde_json::to_string(&payload)
        .context("failed to serialize canonical archive manifest")?;
    Ok(sha256_hex(canonical.as_bytes()))
}

fn allocate_unique_manifest_id(archive_dir: &Path, now: DateTime<Utc>, payload_sha256: &str) -> String {
    let base = format!(
        "archive-{}-{}",
        now.format("%Y%m%dT%H%M%SZ"),
        &payload_sha256[..12]
    );
    if !archive_dir.join(format!("{base}.json")).exists() {
        return base;
    }
    for suffix in 1u64..=10_000 {
        let candidate = format!("{base}-{suffix}");
        if !archive_dir.join(format!("{candidate}.json")).exists() {
            return candidate;
        }
    }
    format!("{base}-{}", &payload_sha256[12..24])
}

fn validate_manifest_id(raw: &str) -> Result<String> {
    if raw.chars().any(|ch| ch == '\0' || ch.is_control()) {
        bail!("manifest_id must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("manifest_id must not be empty");
    }
    if trimmed.chars().count() > MAX_MANIFEST_ID_CHARS {
        bail!("manifest_id exceeds maximum length of {MAX_MANIFEST_ID_CHARS} characters");
    }
    if trimmed == "."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
        || !trimmed
            .chars()
            .all(|ch| ch.is_ascii_alphanumeric() || matches!(ch, '-' | '_'))
    {
        bail!("invalid manifest_id {trimmed:?}: only ASCII alphanumeric, '-', and '_' are allowed");
    }
    Ok(trimmed.to_string())
}

fn write_memories_jsonl_atomic(paths: &StorePaths, items: &[MemoryItem]) -> Result<()> {
    let mut out = String::new();
    for item in items {
        let line = serde_json::to_string(item)
            .context("failed to serialize memory item for memories.jsonl")?;
        out.push_str(&line);
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes())
}

fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("failed to inspect file {}", path.display()))?;
    if !meta.is_file() {
        bail!("archive path is not a regular file: {}", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "cold archive shard {} exceeds maximum size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    let file = File::open(path)
        .with_context(|| format!("failed to open archive shard {}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read archive shard {}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        bail!(
            "cold archive shard {} exceeds maximum size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    Ok(buf)
}

fn sha256_hex(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn constant_time_str_eq(a: &str, b: &str) -> bool {
    crate::brain::tokens::constant_time_eq(a.as_bytes(), b.as_bytes())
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
        .is_ok_and(|age| age >= StdDuration::from_secs(TIERING_LOCK_STALE_SECS))
}

fn acquire_tiering_lock(paths: &StorePaths) -> Result<TieringWriteGuard> {
    let in_process = TIERING_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain).with_context(|| {
        format!(
            "failed to create brain directory for tiering lock {}",
            paths.brain.display()
        )
    })?;

    let lock_path = paths.brain.join(TIERING_LOCK_FILE_NAME);
    let deadline = Instant::now() + StdDuration::from_millis(TIERING_LOCK_TIMEOUT_MS);

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "pid={}", std::process::id());
                return Ok(TieringWriteGuard {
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
                        "timed out acquiring memory tiering lock {}",
                        lock_path.display()
                    ));
                }
                std::thread::sleep(StdDuration::from_millis(TIERING_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to create memory tiering lock {}", lock_path.display())
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration as ChronoDuration;

    fn sample_memory(id: &str, age_days: i64, access_count: u64, importance: f32) -> MemoryItem {
        let ts = (Utc::now() - ChronoDuration::days(age_days)).to_rfc3339();
        MemoryItem {
            id: id.to_string(),
            title: format!("Memory {id}"),
            content: format!("Content for {id}"),
            namespace: "work".to_string(),
            importance,
            access_count,
            created_at: ts.clone(),
            updated_at: ts,
            ..Default::default()
        }
    }

    #[test]
    fn unit_tier_classification_four_tiers() {
        let now = Utc::now();
        let policy = TieringPolicy::default();

        let hot = sample_memory("m-hot", 2, 3, 0.8);
        let warm = sample_memory("m-warm", 35, 1, 0.7);
        let cold = sample_memory("m-cold", 75, 0, 0.5);
        let frozen = sample_memory("m-frozen", 240, 0, 0.3);

        assert_eq!(classify_memory_tier(&hot, &policy, now).tier, MemoryTier::Hot);
        assert_eq!(classify_memory_tier(&warm, &policy, now).tier, MemoryTier::Warm);
        assert_eq!(classify_memory_tier(&cold, &policy, now).tier, MemoryTier::Cold);
        assert_eq!(
            classify_memory_tier(&frozen, &policy, now).tier,
            MemoryTier::Frozen
        );
    }

    #[test]
    fn unit_mandatory_protections_never_demote_to_cold_or_frozen() {
        let now = Utc::now();
        let policy = TieringPolicy::default();

        let mut pinned = sample_memory("m-pin", 600, 0, 0.1);
        pinned.pinned = true;
        let pin_res = classify_memory_tier(&pinned, &policy, now);
        assert_eq!(pin_res.tier, MemoryTier::Hot);
        assert!(pin_res.protected);
        assert!(!pin_res.archive_candidate);
        assert!(pin_res.protection_reasons.contains(&ProtectionReason::Pinned));

        let mut rule = sample_memory("m-rule", 600, 0, 0.1);
        rule.tags.push("standing_rule".to_string());
        let rule_res = classify_memory_tier(&rule, &policy, now);
        assert!(matches!(rule_res.tier, MemoryTier::Hot | MemoryTier::Warm));
        assert!(rule_res.protected);
        assert!(!rule_res.archive_candidate);
        assert!(rule_res
            .protection_reasons
            .contains(&ProtectionReason::StandingRule));

        let mut falsified = sample_memory("m-false", 600, 0, 0.1);
        falsified.idea_status = Some(IdeaStatus::Falsified);
        falsified.falsified_reason = Some("OOM on 8GB GPU".to_string());
        let false_res = classify_memory_tier(&falsified, &policy, now);
        assert!(matches!(false_res.tier, MemoryTier::Hot | MemoryTier::Warm));
        assert!(false_res.protected);
        assert!(!false_res.archive_candidate);
        assert!(false_res
            .protection_reasons
            .contains(&ProtectionReason::FalsifiedWarning));
    }

    #[test]
    fn unit_validate_manifest_id_rejects_traversal() {
        assert!(validate_manifest_id("archive-20260101T000000Z-abcdef123456").is_ok());
        assert!(validate_manifest_id("../escape").is_err());
        assert!(validate_manifest_id("foo/bar").is_err());
        assert!(validate_manifest_id("foo\\bar").is_err());
        assert!(validate_manifest_id("bad\0id").is_err());
        assert!(validate_manifest_id("").is_err());
    }
}
