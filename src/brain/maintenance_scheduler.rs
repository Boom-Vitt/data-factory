//! Autonomous Maintenance Scheduler & Self-Healing Autopilot (Phase 77).
//!
//! Pure-Rust, zero-LLM, policy-driven maintenance planner and autopilot for PanyaForge's
//! Second Brain store:
//! - **Safe-by-default `dry_run = true`**: [`MaintenancePolicy::default`] sets `dry_run = true`,
//!   [`plan_maintenance_cycle_scoped`] is strictly read-only (ZERO disk writes), and
//!   [`execute_maintenance_cycle_scoped`] requires both `policy.dry_run == false` and
//!   `commit == true` before mutating disk or writing `<store>/brain/maintenance_history.json`.
//! - **Deterministic prioritization & cooldown governance**: evaluates [`MaintenanceSignals`]
//!   against configurable [`MaintenancePolicy`] thresholds and per-task/global cooldowns,
//!   ordering actions deterministically (`Critical`, `High`, `Medium`, `Low`) with optional
//!   critical-severity cooldown bypass.
//! - **Real self-healing integration**: executes [`crate::brain::heal::run_brain_heal_scoped`],
//!   scoped sleep consolidation, procedural skill refresh, integrity verification, and
//!   Ebbinghaus cold-memory retention inspection.
//! - **Fail-closed guest scope isolation**: enforces [`crate::brain::tokens::narrow_scopes`]
//!   and `scope_allows` on every read, plan, execution, and history query.
//! - **Secret redaction & bilingual EN+TH executive summaries**: scrubs secrets via
//!   [`crate::redact::redact_secrets`] across all notes, task details, summaries, and
//!   persisted history records.

use crate::brain::consolidate::{
    compute_memory_retention, consolidate_memories_sleep, mine_procedural_skills, ConsolidationConfig,
};
use crate::brain::heal::{run_brain_heal_scoped, BrainHealConfig, BrainHealthReport};
use crate::brain::memory::list_active_memories_scoped;
use crate::brain::tokens::narrow_scopes;
use crate::brain::workspace::{read_temp_memories_scoped, TempMemoryReadQuery};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::Read;
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};

const MAINTENANCE_HISTORY_FILE: &str = "maintenance_history.json";
const HISTORY_SCHEMA_VERSION: u32 = 1;
const MAX_HISTORY_RECORDS: usize = 200;
const MAX_HISTORY_FILE_BYTES: u64 = 8 * 1024 * 1024;
const MAX_TRIGGER_NOTE_CHARS: usize = 400;
const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_COLD_RETENTION_THRESHOLD: f64 = 0.25;
/// Finite sentinel used when no prior maintenance run exists in history so JSON
/// serialization always succeeds cleanly and cooldowns are satisfied.
pub const NO_PRIOR_RUN_HOURS: f64 = 9_999.0;

static HISTORY_STORE_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

fn lock_history_store() -> MutexGuard<'static, ()> {
    HISTORY_STORE_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner)
}

/// Canonical storage path for persisted live maintenance execution history
/// (`<store>/brain/maintenance_history.json`).
pub fn maintenance_history_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(MAINTENANCE_HISTORY_FILE)
}

// ============================================================================
// Core Types
// ============================================================================

/// Autonomous maintenance actions managed by the Phase 77 scheduler.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaintenanceTaskKind {
    HealSelfAudit,
    CompactDuplicates,
    PruneExpiredTemp,
    ConsolidateEpisodes,
    VerifyIntegrity,
    RefreshSkills,
    ArchiveColdMemories,
}

impl MaintenanceTaskKind {
    pub const ALL: [Self; 7] = [
        Self::HealSelfAudit,
        Self::CompactDuplicates,
        Self::PruneExpiredTemp,
        Self::ConsolidateEpisodes,
        Self::VerifyIntegrity,
        Self::RefreshSkills,
        Self::ArchiveColdMemories,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::HealSelfAudit => "heal_self_audit",
            Self::CompactDuplicates => "compact_duplicates",
            Self::PruneExpiredTemp => "prune_expired_temp",
            Self::ConsolidateEpisodes => "consolidate_episodes",
            Self::VerifyIntegrity => "verify_integrity",
            Self::RefreshSkills => "refresh_skills",
            Self::ArchiveColdMemories => "archive_cold_memories",
        }
    }

    pub fn label_en(&self) -> &'static str {
        match self {
            Self::HealSelfAudit => "Self-Healing Health Audit",
            Self::CompactDuplicates => "Duplicate Cluster Compaction",
            Self::PruneExpiredTemp => "Expired & Ephemeral Temp Pruning",
            Self::ConsolidateEpisodes => "Sleep-Time Episodic Consolidation",
            Self::VerifyIntegrity => "Contradiction & Lineage Integrity Verification",
            Self::RefreshSkills => "Procedural Skill Playbook Refresh",
            Self::ArchiveColdMemories => "Cold Memory Retention Review & Archival",
        }
    }

    pub fn label_th(&self) -> &'static str {
        match self {
            Self::HealSelfAudit => "ตรวจสุขภาพและฟื้นฟูความจำอัตโนมัติ",
            Self::CompactDuplicates => "รวมกลุ่มความจำซ้ำซ้อน",
            Self::PruneExpiredTemp => "ล้างความจำหมดอายุและรายการชั่วคราว",
            Self::ConsolidateEpisodes => "ผสานความจำเชิงเหตุการณ์รอบพัก",
            Self::VerifyIntegrity => "ตรวจสอบความขัดแย้งและความสมบูรณ์ของข้อมูล",
            Self::RefreshSkills => "อัปเดตคลังทักษะเชิงขั้นตอน",
            Self::ArchiveColdMemories => "ตรวจสอบและจัดเก็บความจำเก่าลงคลังเย็น",
        }
    }

    pub fn parse_loose(raw: &str) -> Option<Self> {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "heal_self_audit" | "heal" | "audit" | "self_audit" => Some(Self::HealSelfAudit),
            "compact_duplicates" | "compact" | "dedup" | "duplicates" => {
                Some(Self::CompactDuplicates)
            }
            "prune_expired_temp" | "prune_expired" | "prune_temp" | "prune" => {
                Some(Self::PruneExpiredTemp)
            }
            "consolidate_episodes" | "consolidate" | "sleep_consolidate" => {
                Some(Self::ConsolidateEpisodes)
            }
            "verify_integrity" | "integrity" | "verify" | "contradictions" => {
                Some(Self::VerifyIntegrity)
            }
            "refresh_skills" | "skills" | "compile_skills" => Some(Self::RefreshSkills),
            "archive_cold_memories" | "archive_cold" | "archive" | "cold" => {
                Some(Self::ArchiveColdMemories)
            }
            _ => None,
        }
    }
}

impl fmt::Display for MaintenanceTaskKind {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Deterministic urgency tier for scheduled maintenance actions.
///
/// Ordered from highest urgency (`Critical`) to lowest (`Low`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum MaintenancePriority {
    Critical,
    High,
    Medium,
    Low,
}

impl MaintenancePriority {
    pub fn rank(&self) -> u8 {
        match self {
            Self::Critical => 0,
            Self::High => 1,
            Self::Medium => 2,
            Self::Low => 3,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Critical => "critical",
            Self::High => "high",
            Self::Medium => "medium",
            Self::Low => "low",
        }
    }

    pub fn label_en(&self) -> &'static str {
        match self {
            Self::Critical => "CRITICAL",
            Self::High => "HIGH",
            Self::Medium => "MEDIUM",
            Self::Low => "LOW",
        }
    }

    pub fn label_th(&self) -> &'static str {
        match self {
            Self::Critical => "วิกฤต",
            Self::High => "สูง",
            Self::Medium => "ปานกลาง",
            Self::Low => "ต่ำ",
        }
    }
}

impl fmt::Display for MaintenancePriority {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Store telemetry signals evaluated by the maintenance planner.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaintenanceSignals {
    pub health_score: u8,
    pub stale_count: usize,
    pub contradiction_count: usize,
    pub duplicate_clusters: usize,
    pub expired_items_count: usize,
    pub hours_since_last_run: f64,
    pub pending_temp_items: usize,
    pub scope: Option<String>,
}

impl Default for MaintenanceSignals {
    fn default() -> Self {
        Self {
            health_score: 100,
            stale_count: 0,
            contradiction_count: 0,
            duplicate_clusters: 0,
            expired_items_count: 0,
            hours_since_last_run: 0.0,
            pending_temp_items: 0,
            scope: None,
        }
    }
}

/// Configurable thresholds, cooldowns, and safety guards for autonomous maintenance.
///
/// Defaults to **`dry_run = true`** so inspection and planning never mutate disk unless
/// explicitly opted in.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(default)]
pub struct MaintenancePolicy {
    /// Safe-by-default: `true` enforces read-only dry-run mode (ZERO disk writes).
    pub dry_run: bool,
    /// Optional namespace/scope to restrict maintenance to.
    pub scope: Option<String>,
    /// Health score below which high-priority self-audit triggers (default: 80).
    pub min_health_score: u8,
    /// Health score at or below which self-audit escalates to `Critical` (default: 60).
    pub critical_health_score: u8,
    /// Stale derived memory count threshold (default: 3).
    pub max_stale_count: usize,
    /// Contradiction candidate threshold (default: 1).
    pub max_contradiction_count: usize,
    /// Duplicate cluster threshold (default: 1).
    pub max_duplicate_clusters: usize,
    /// Expired memory item threshold (default: 1).
    pub max_expired_items: usize,
    /// Pending unpromoted temp memory count threshold (default: 5).
    pub max_pending_temp_items: usize,
    /// Global cooldown window (hours) between non-critical maintenance runs (default: 6.0).
    pub min_cooldown_hours: f64,
    /// Routine cadence (hours) for periodic consolidation, audit, and skill refresh (default: 24.0).
    pub routine_interval_hours: f64,
    /// Cadence (hours) for cold-memory retention review / archival (default: 168.0 = 7 days).
    pub cold_archive_interval_hours: f64,
    /// Optional per-task cooldown overrides in hours (deterministic `BTreeMap`).
    pub task_cooldown_hours: BTreeMap<MaintenanceTaskKind, f64>,
    /// Allow `Critical` tasks to bypass cooldown suppression (default: true).
    pub allow_critical_cooldown_bypass: bool,
    /// Maximum number of tasks scheduled per maintenance cycle (default: 7).
    pub max_tasks_per_cycle: usize,
    /// Duplicate similarity threshold forwarded to `BrainHealConfig` (default: 0.78).
    pub duplicate_threshold: f64,
    /// Optional operator or trigger note (redacted via `redact_secrets` before output/storage).
    pub trigger_note: Option<String>,
}

impl Default for MaintenancePolicy {
    fn default() -> Self {
        Self {
            dry_run: true,
            scope: None,
            min_health_score: 80,
            critical_health_score: 60,
            max_stale_count: 3,
            max_contradiction_count: 1,
            max_duplicate_clusters: 1,
            max_expired_items: 1,
            max_pending_temp_items: 5,
            min_cooldown_hours: 6.0,
            routine_interval_hours: 24.0,
            cold_archive_interval_hours: 168.0,
            task_cooldown_hours: BTreeMap::new(),
            allow_critical_cooldown_bypass: true,
            max_tasks_per_cycle: MaintenanceTaskKind::ALL.len(),
            duplicate_threshold: 0.78,
            trigger_note: None,
        }
    }
}

impl MaintenancePolicy {
    /// Returns a policy configured for live execution (`dry_run = false`).
    pub fn live() -> Self {
        Self {
            dry_run: false,
            ..Self::default()
        }
    }

    pub fn with_dry_run(mut self, dry_run: bool) -> Self {
        self.dry_run = dry_run;
        self
    }

    pub fn with_scope(mut self, scope: impl Into<String>) -> Self {
        self.scope = Some(scope.into());
        self
    }
}

/// A single prioritized maintenance action selected for execution.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct PlannedMaintenanceAction {
    pub task: MaintenanceTaskKind,
    pub priority: MaintenancePriority,
    pub urgency_score: u16,
    pub bypassed_cooldown: bool,
    pub reason_en: String,
    pub reason_th: String,
    pub recommended_dry_run: bool,
    pub target_scopes: Vec<String>,
}

/// A task whose threshold was met, but which was deferred by cooldown governance.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct SuppressedMaintenanceTask {
    pub task: MaintenanceTaskKind,
    pub candidate_priority: MaintenancePriority,
    pub remaining_cooldown_hours: f64,
    pub reason_en: String,
    pub reason_th: String,
}

/// Deterministic, strictly read-only maintenance cycle plan.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaintenancePlan {
    pub plan_id: String,
    pub planned_at: String,
    pub dry_run: bool,
    pub effective_scopes: Option<Vec<String>>,
    pub signals: MaintenanceSignals,
    pub actions: Vec<PlannedMaintenanceAction>,
    pub suppressed_tasks: Vec<SuppressedMaintenanceTask>,
    pub needs_attention: bool,
    pub summary_en: String,
    pub summary_th: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_note: Option<String>,
}

/// Execution status of an individual task inside a maintenance cycle.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum TaskExecutionStatus {
    Simulated,
    Executed,
    Skipped,
    NoOp,
}

impl TaskExecutionStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Simulated => "simulated",
            Self::Executed => "executed",
            Self::Skipped => "skipped",
            Self::NoOp => "no_op",
        }
    }
}

/// Outcome record for a single planned task during [`execute_maintenance_cycle_scoped`].
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecutedMaintenanceTask {
    pub task: MaintenanceTaskKind,
    pub priority: MaintenancePriority,
    pub status: TaskExecutionStatus,
    pub items_affected: usize,
    pub detail_en: String,
    pub detail_th: String,
}

/// Persisted audit record written atomically to `<store>/brain/maintenance_history.json`
/// ONLY after a live (`dry_run == false`) execution cycle.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MaintenanceHistoryRecord {
    pub cycle_id: String,
    pub executed_at: String,
    pub dry_run: bool,
    pub scopes: Vec<String>,
    pub pre_health_score: u8,
    pub post_health_score: u8,
    pub pre_health_grade: String,
    pub post_health_grade: String,
    pub tasks_planned: usize,
    pub tasks_executed: usize,
    pub duplicates_compacted: usize,
    pub expired_pruned: usize,
    pub skills_refreshed: usize,
    pub episodes_consolidated: usize,
    pub cold_candidates_identified: usize,
    pub executed_tasks: Vec<MaintenanceTaskKind>,
    pub summary_en: String,
    pub summary_th: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub trigger_note: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct MaintenanceHistoryStore {
    schema_version: u32,
    updated_at: String,
    records: Vec<MaintenanceHistoryRecord>,
}

impl Default for MaintenanceHistoryStore {
    fn default() -> Self {
        Self {
            schema_version: HISTORY_SCHEMA_VERSION,
            updated_at: String::new(),
            records: Vec::new(),
        }
    }
}

/// Full execution report returned by [`execute_maintenance_cycle_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MaintenanceExecutionReport {
    pub cycle_id: String,
    pub executed_at: String,
    pub dry_run: bool,
    pub commit_requested: bool,
    pub history_persisted: bool,
    pub effective_scopes: Option<Vec<String>>,
    pub plan: MaintenancePlan,
    pub heal_report: BrainHealthReport,
    pub task_results: Vec<ExecutedMaintenanceTask>,
    pub pre_health_score: u8,
    pub post_health_score: u8,
    pub summary_en: String,
    pub summary_th: String,
}

// ============================================================================
// Public Scoped API
// ============================================================================

/// Collect live store telemetry signals in a strictly read-only pass (ZERO disk writes),
/// enforcing fail-closed guest scope isolation via `allowed_scopes`.
pub fn collect_maintenance_signals_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<MaintenanceSignals> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let requested_scope = canonical_single_scope(scope, effective_scopes.as_deref());

    let heal_cfg = BrainHealConfig {
        dry_run: true,
        scope: requested_scope.clone(),
        ..Default::default()
    };
    let heal_report = run_brain_heal_scoped(paths, &heal_cfg, allowed_scopes)?;

    let temp_query = TempMemoryReadQuery {
        scope: requested_scope.clone(),
        include_promoted: false,
        limit: Some(200),
        ..Default::default()
    };
    let pending_temp_items = read_temp_memories_scoped(paths, &temp_query, allowed_scopes)?.len();

    let history = load_maintenance_history_scoped(paths, scope, allowed_scopes)?;
    let now = Utc::now();
    let hours_since_last_run = compute_hours_since_last_run(&history, now);

    Ok(MaintenanceSignals {
        health_score: heal_report.health_score,
        stale_count: heal_report.stale_count,
        contradiction_count: heal_report.contradictions.len(),
        duplicate_clusters: heal_report.duplicate_clusters_found,
        expired_items_count: heal_report.expired_found,
        hours_since_last_run,
        pending_temp_items,
        scope: requested_scope,
    })
}

/// Read persisted maintenance history records with fail-closed scope filtering.
///
/// Strictly read-only: returns an empty `Vec` if `<store>/brain/maintenance_history.json`
/// does not exist.
pub fn load_maintenance_history_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<MaintenanceHistoryRecord>> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let _guard = lock_history_store();
    let store = load_history_store_readonly(paths)?;

    let mut filtered: Vec<MaintenanceHistoryRecord> = store
        .records
        .into_iter()
        .filter(|rec| history_record_allowed(rec, effective_scopes.as_deref()))
        .collect();

    // Deterministic newest-first ordering with cycle_id tie-break.
    filtered.sort_by(|a, b| {
        b.executed_at
            .cmp(&a.executed_at)
            .then_with(|| a.cycle_id.cmp(&b.cycle_id))
    });
    Ok(filtered)
}

/// Plan a deterministic autonomous maintenance cycle from store telemetry or explicit
/// [`MaintenanceSignals`].
///
/// Strictly **read-only** (ZERO disk writes under any condition) and fail-closed on
/// `allowed_scopes`.
pub fn plan_maintenance_cycle_scoped(
    paths: &StorePaths,
    policy: &MaintenancePolicy,
    signals_override: Option<&MaintenanceSignals>,
    allowed_scopes: Option<&[String]>,
) -> Result<MaintenancePlan> {
    let (effective_scopes, resolved_scope_str) = resolve_policy_and_signal_scopes(
        policy.scope.as_deref(),
        signals_override.and_then(|s| s.scope.as_deref()),
        allowed_scopes,
    )?;

    let mut signals = match signals_override {
        Some(provided) => provided.clone(),
        None => collect_maintenance_signals_scoped(
            paths,
            resolved_scope_str.as_deref(),
            allowed_scopes,
        )?,
    };
    signals.scope = resolved_scope_str;
    signals.hours_since_last_run = sanitize_hours(signals.hours_since_last_run);

    build_plan_from_resolved(policy, signals, effective_scopes)
}

/// Execute an autonomous maintenance cycle with fail-closed scope isolation, secret
/// redaction, real [`crate::brain::heal::run_brain_heal_scoped`] integration, and
/// bilingual EN+TH executive summaries.
///
/// Safety invariant (double opt-in):
/// - Effective mode is `effective_dry_run = policy.dry_run || !commit`.
/// - When `effective_dry_run == true`: runs strictly read-only diagnostics (ZERO disk
///   writes, `history_persisted == false`).
/// - When `effective_dry_run == false` (`policy.dry_run == false && commit == true`):
///   executes live self-healing, consolidation/skill refresh, and atomically persists
///   history under `<store>/brain/maintenance_history.json`.
pub fn execute_maintenance_cycle_scoped(
    paths: &StorePaths,
    policy: &MaintenancePolicy,
    signals_override: Option<&MaintenanceSignals>,
    commit: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<MaintenanceExecutionReport> {
    let (effective_scopes, resolved_scope_str) = resolve_policy_and_signal_scopes(
        policy.scope.as_deref(),
        signals_override.and_then(|s| s.scope.as_deref()),
        allowed_scopes,
    )?;

    let effective_dry_run = policy.dry_run || !commit;
    let mut effective_policy = policy.clone();
    effective_policy.dry_run = effective_dry_run;
    effective_policy.scope = resolved_scope_str.clone();

    // Always capture a read-only pre-execution health snapshot first (zero writes).
    let pre_heal_cfg = BrainHealConfig {
        dry_run: true,
        scope: resolved_scope_str.clone(),
        duplicate_threshold: sanitize_duplicate_threshold(policy.duplicate_threshold),
        ..Default::default()
    };
    let pre_heal_report = run_brain_heal_scoped(paths, &pre_heal_cfg, allowed_scopes)?;
    let pre_health_score = pre_heal_report.health_score;
    let pre_health_grade = pre_heal_report.health_grade.clone();

    // Build signals either from explicit override or from our already-collected pre-heal snapshot.
    let mut signals = match signals_override {
        Some(provided) => provided.clone(),
        None => {
            let temp_query = TempMemoryReadQuery {
                scope: resolved_scope_str.clone(),
                include_promoted: false,
                limit: Some(200),
                ..Default::default()
            };
            let pending_temp_items =
                read_temp_memories_scoped(paths, &temp_query, allowed_scopes)?.len();
            let history = load_maintenance_history_scoped(
                paths,
                resolved_scope_str.as_deref(),
                allowed_scopes,
            )?;
            MaintenanceSignals {
                health_score: pre_heal_report.health_score,
                stale_count: pre_heal_report.stale_count,
                contradiction_count: pre_heal_report.contradictions.len(),
                duplicate_clusters: pre_heal_report.duplicate_clusters_found,
                expired_items_count: pre_heal_report.expired_found,
                hours_since_last_run: compute_hours_since_last_run(&history, Utc::now()),
                pending_temp_items,
                scope: resolved_scope_str.clone(),
            }
        }
    };
    signals.scope = resolved_scope_str.clone();
    signals.hours_since_last_run = sanitize_hours(signals.hours_since_last_run);

    let plan = build_plan_from_resolved(&effective_policy, signals, effective_scopes.clone())?;
    let planned_set: BTreeSet<MaintenanceTaskKind> = plan.actions.iter().map(|a| a.task).collect();

    // Run real `run_brain_heal_scoped` in dry-run or live mode.
    let heal_report = if effective_dry_run {
        pre_heal_report
    } else {
        let live_heal_cfg = BrainHealConfig {
            dry_run: false,
            scope: resolved_scope_str.clone(),
            auto_compact_duplicates: planned_set.contains(&MaintenanceTaskKind::CompactDuplicates),
            auto_prune_expired: planned_set.contains(&MaintenanceTaskKind::PruneExpiredTemp),
            auto_compile_skills: planned_set.contains(&MaintenanceTaskKind::RefreshSkills),
            duplicate_threshold: sanitize_duplicate_threshold(policy.duplicate_threshold),
            ..Default::default()
        };
        run_brain_heal_scoped(paths, &live_heal_cfg, allowed_scopes)?
    };

    // Execute / simulate each planned task in deterministic priority order.
    let mut task_results: Vec<ExecutedMaintenanceTask> = Vec::with_capacity(plan.actions.len());
    let mut episodes_consolidated = 0usize;
    let mut skills_refreshed = 0usize;
    let mut cold_candidates_identified = 0usize;

    for action in &plan.actions {
        let outcome = match action.task {
            MaintenanceTaskKind::HealSelfAudit => {
                let status = if effective_dry_run {
                    TaskExecutionStatus::Simulated
                } else {
                    TaskExecutionStatus::Executed
                };
                let affected = heal_report
                    .stale_count
                    .saturating_add(heal_report.contradictions.len())
                    .saturating_add(heal_report.duplicate_clusters_found)
                    .saturating_add(heal_report.expired_found);
                ExecutedMaintenanceTask {
                    task: action.task,
                    priority: action.priority,
                    status,
                    items_affected: affected,
                    detail_en: format!(
                        "Health audit complete: score {}/100 (grade {}), active={}, stale={}, contradictions={}.",
                        heal_report.health_score,
                        heal_report.health_grade,
                        heal_report.active_memories,
                        heal_report.stale_count,
                        heal_report.contradictions.len()
                    ),
                    detail_th: format!(
                        "ตรวจสุขภาพความจำเสร็จสิ้น: คะแนน {}/100 (เกรด {}), ความจำใช้งานอยู่={}, ล้าสมัย={}, ขัดแย้ง={}",
                        heal_report.health_score,
                        heal_report.health_grade,
                        heal_report.active_memories,
                        heal_report.stale_count,
                        heal_report.contradictions.len()
                    ),
                }
            }
            MaintenanceTaskKind::CompactDuplicates => {
                if effective_dry_run {
                    let candidate_dups: usize = heal_report
                        .duplicate_clusters
                        .iter()
                        .map(|c| c.duplicate_ids.len())
                        .sum();
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status: TaskExecutionStatus::Simulated,
                        items_affected: candidate_dups,
                        detail_en: format!(
                            "[Dry-Run] Would compact {} duplicate memory(ies) across {} cluster(s).",
                            candidate_dups, heal_report.duplicate_clusters_found
                        ),
                        detail_th: format!(
                            "[จำลอง] จะรวมความจำซ้ำจำนวน {} รายการ จาก {} กลุ่ม",
                            candidate_dups, heal_report.duplicate_clusters_found
                        ),
                    }
                } else {
                    let status = if heal_report.duplicates_compacted > 0 {
                        TaskExecutionStatus::Executed
                    } else {
                        TaskExecutionStatus::NoOp
                    };
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status,
                        items_affected: heal_report.duplicates_compacted,
                        detail_en: format!(
                            "Compacted {} duplicate memory(ies) across {} cluster(s); RAM sessions evicted={}.",
                            heal_report.duplicates_compacted,
                            heal_report.duplicate_clusters_found,
                            heal_report.ram_sessions_evicted
                        ),
                        detail_th: format!(
                            "รวมความจำซ้ำแล้ว {} รายการ จาก {} กลุ่ม (ล้างแคชเซสชันใน RAM {} รายการ)",
                            heal_report.duplicates_compacted,
                            heal_report.duplicate_clusters_found,
                            heal_report.ram_sessions_evicted
                        ),
                    }
                }
            }
            MaintenanceTaskKind::PruneExpiredTemp => {
                if effective_dry_run {
                    let affected = heal_report
                        .expired_found
                        .saturating_add(plan.signals.pending_temp_items);
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status: TaskExecutionStatus::Simulated,
                        items_affected: affected,
                        detail_en: format!(
                            "[Dry-Run] Found {} expired memory(ies) and {} active pending temp item(s).",
                            heal_report.expired_found, plan.signals.pending_temp_items
                        ),
                        detail_th: format!(
                            "[จำลอง] พบความจำหมดอายุ {} รายการ และความจำชั่วคราวที่ค้างอยู่ {} รายการ",
                            heal_report.expired_found, plan.signals.pending_temp_items
                        ),
                    }
                } else {
                    let status = if heal_report.expired_pruned > 0 {
                        TaskExecutionStatus::Executed
                    } else {
                        TaskExecutionStatus::NoOp
                    };
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status,
                        items_affected: heal_report.expired_pruned,
                        detail_en: format!(
                            "Pruned {} expired memory(ies) (pending unpromoted temp items preserved={}).",
                            heal_report.expired_pruned, plan.signals.pending_temp_items
                        ),
                        detail_th: format!(
                            "ล้างความจำหมดอายุแล้ว {} รายการ (คงความจำชั่วคราวที่ยังไม่หมดอายุไว้ {} รายการ)",
                            heal_report.expired_pruned, plan.signals.pending_temp_items
                        ),
                    }
                }
            }
            MaintenanceTaskKind::ConsolidateEpisodes => {
                let (clusters_found, cards_created) = run_scoped_consolidation(
                    paths,
                    effective_scopes.as_deref(),
                    !effective_dry_run,
                )?;
                episodes_consolidated = cards_created;
                if effective_dry_run {
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status: TaskExecutionStatus::Simulated,
                        items_affected: clusters_found,
                        detail_en: format!(
                            "[Dry-Run] Identified {} episodic consolidation cluster(s) eligible for distillation.",
                            clusters_found
                        ),
                        detail_th: format!(
                            "[จำลอง] พบกลุ่มความจำเชิงเหตุการณ์ที่พร้อมผสานจำนวน {} กลุ่ม",
                            clusters_found
                        ),
                    }
                } else {
                    let status = if cards_created > 0 {
                        TaskExecutionStatus::Executed
                    } else {
                        TaskExecutionStatus::NoOp
                    };
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status,
                        items_affected: cards_created,
                        detail_en: format!(
                            "Consolidated {} cluster(s) into {} distilled memory card(s).",
                            clusters_found, cards_created
                        ),
                        detail_th: format!(
                            "ผสานความจำ {} กลุ่ม สร้างการ์ดความจำสรุปใหม่ {} ใบ",
                            clusters_found, cards_created
                        ),
                    }
                }
            }
            MaintenanceTaskKind::VerifyIntegrity => {
                let issues = heal_report
                    .contradictions
                    .len()
                    .saturating_add(heal_report.stale_count);
                let status = if effective_dry_run {
                    TaskExecutionStatus::Simulated
                } else {
                    TaskExecutionStatus::Executed
                };
                ExecutedMaintenanceTask {
                    task: action.task,
                    priority: action.priority,
                    status,
                    items_affected: issues,
                    detail_en: format!(
                        "Integrity check audited {} active memory(ies): {} contradiction(s), {} stale repair brief(s).",
                        heal_report.active_memories,
                        heal_report.contradictions.len(),
                        heal_report.stale_repair_briefs.len()
                    ),
                    detail_th: format!(
                        "ตรวจสอบความสมบูรณ์ความจำ {} รายการ: พบข้อขัดแย้ง {} รายการ และความจำล้าสมัยรอซ่อม {} รายการ",
                        heal_report.active_memories,
                        heal_report.contradictions.len(),
                        heal_report.stale_repair_briefs.len()
                    ),
                }
            }
            MaintenanceTaskKind::RefreshSkills => {
                if effective_dry_run {
                    let mined = mine_procedural_skills(
                        paths,
                        resolved_scope_str.as_deref(),
                        allowed_scopes,
                    )?;
                    skills_refreshed = 0;
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status: TaskExecutionStatus::Simulated,
                        items_affected: mined.len(),
                        detail_en: format!(
                            "[Dry-Run] Would compile/refresh {} procedural skill playbook(s).",
                            mined.len()
                        ),
                        detail_th: format!(
                            "[จำลอง] จะสร้าง/อัปเดตคลังทักษะเชิงขั้นตอนจำนวน {} รายการ",
                            mined.len()
                        ),
                    }
                } else {
                    skills_refreshed = heal_report.skills_compiled;
                    let status = if skills_refreshed > 0 {
                        TaskExecutionStatus::Executed
                    } else {
                        TaskExecutionStatus::NoOp
                    };
                    ExecutedMaintenanceTask {
                        task: action.task,
                        priority: action.priority,
                        status,
                        items_affected: skills_refreshed,
                        detail_en: format!(
                            "Compiled and merged {} procedural skill playbook(s).",
                            skills_refreshed
                        ),
                        detail_th: format!(
                            "สร้างและผสานคลังทักษะเชิงขั้นตอนแล้ว {} รายการ",
                            skills_refreshed
                        ),
                    }
                }
            }
            MaintenanceTaskKind::ArchiveColdMemories => {
                let cold_count = count_cold_retention_candidates(
                    paths,
                    effective_scopes.as_deref(),
                    allowed_scopes,
                )?;
                cold_candidates_identified = cold_count;
                let status = if effective_dry_run {
                    TaskExecutionStatus::Simulated
                } else if cold_count > 0 {
                    TaskExecutionStatus::Executed
                } else {
                    TaskExecutionStatus::NoOp
                };
                ExecutedMaintenanceTask {
                    task: action.task,
                    priority: action.priority,
                    status,
                    items_affected: cold_count,
                    detail_en: format!(
                        "Identified {} cold/low-retention unpinned memory candidate(s) (retention < {:.2}); pinned and falsified records preserved.",
                        cold_count, DEFAULT_COLD_RETENTION_THRESHOLD
                    ),
                    detail_th: format!(
                        "พบความจำเย็นที่คะแนนการคงอยู่ต่ำกว่า {:.2} จำนวน {} รายการ (คงความจำที่ปักหมุดและบันทึกที่ถูกหักล้างไว้ครบถ้วน)",
                        DEFAULT_COLD_RETENTION_THRESHOLD, cold_count
                    ),
                }
            }
        };
        task_results.push(outcome);
    }

    let now_str = Utc::now().to_rfc3339();
    let post_health_score = heal_report.health_score;
    let post_health_grade = heal_report.health_grade.clone();
    let cycle_id = compute_cycle_id(
        &plan.plan_id,
        effective_dry_run,
        pre_health_score,
        post_health_score,
        &now_str,
    );

    let (summary_en, summary_th) = build_execution_summaries(
        effective_dry_run,
        commit,
        policy.dry_run,
        pre_health_score,
        &pre_health_grade,
        post_health_score,
        &post_health_grade,
        &task_results,
        &plan,
        &heal_report,
        episodes_consolidated,
        skills_refreshed,
        cold_candidates_identified,
    );

    // Persist execution history atomically ONLY when `effective_dry_run == false`.
    let history_persisted = if !effective_dry_run {
        let scopes_recorded = match &effective_scopes {
            Some(list) => list.clone(),
            None => Vec::new(),
        };
        let executed_tasks: Vec<MaintenanceTaskKind> = task_results
            .iter()
            .filter(|r| r.status == TaskExecutionStatus::Executed)
            .map(|r| r.task)
            .collect();
        let record = MaintenanceHistoryRecord {
            cycle_id: cycle_id.clone(),
            executed_at: now_str.clone(),
            dry_run: false,
            scopes: scopes_recorded,
            pre_health_score,
            post_health_score,
            pre_health_grade,
            post_health_grade,
            tasks_planned: plan.actions.len(),
            tasks_executed: executed_tasks.len(),
            duplicates_compacted: heal_report.duplicates_compacted,
            expired_pruned: heal_report.expired_pruned,
            skills_refreshed,
            episodes_consolidated,
            cold_candidates_identified,
            executed_tasks,
            summary_en: summary_en.clone(),
            summary_th: summary_th.clone(),
            trigger_note: plan.trigger_note.clone(),
        };
        append_history_record_atomic(paths, record)?;
        true
    } else {
        false
    };

    Ok(MaintenanceExecutionReport {
        cycle_id,
        executed_at: now_str,
        dry_run: effective_dry_run,
        commit_requested: commit,
        history_persisted,
        effective_scopes,
        plan,
        heal_report,
        task_results,
        pre_health_score,
        post_health_score,
        summary_en,
        summary_th,
    })
}

// ============================================================================
// Planning & Prioritization Internals
// ============================================================================

struct CandidateTask {
    task: MaintenanceTaskKind,
    priority: MaintenancePriority,
    urgency_score: u16,
    reason_en: String,
    reason_th: String,
}

fn build_plan_from_resolved(
    policy: &MaintenancePolicy,
    signals: MaintenanceSignals,
    effective_scopes: Option<Vec<String>>,
) -> Result<MaintenancePlan> {
    let min_health = policy.min_health_score.min(100);
    let crit_health = policy.critical_health_score.min(min_health);
    let elapsed = sanitize_hours(signals.hours_since_last_run);
    let global_cooldown = sanitize_hours(policy.min_cooldown_hours);
    let routine_interval = sanitize_hours(policy.routine_interval_hours).max(1.0);
    let cold_interval = sanitize_hours(policy.cold_archive_interval_hours).max(routine_interval);

    let mut candidates: Vec<CandidateTask> = Vec::new();

    // 1. HealSelfAudit
    if signals.health_score <= crit_health {
        let deficit = u16::from(100u8.saturating_sub(signals.health_score));
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::HealSelfAudit,
            priority: MaintenancePriority::Critical,
            urgency_score: 1_000 + deficit,
            reason_en: format!(
                "Store health score {}/100 dropped at or below critical threshold ({}/100).",
                signals.health_score, crit_health
            ),
            reason_th: format!(
                "คะแนนสุขภาพสมอง {}/100 ต่ำกว่าเกณฑ์วิกฤต ({}/100) จำเป็นต้องตรวจและฟื้นฟูทันที",
                signals.health_score, crit_health
            ),
        });
    } else if signals.health_score < min_health {
        let deficit = u16::from(100u8.saturating_sub(signals.health_score));
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::HealSelfAudit,
            priority: MaintenancePriority::High,
            urgency_score: 760 + deficit,
            reason_en: format!(
                "Store health score {}/100 is below target threshold ({}/100).",
                signals.health_score, min_health
            ),
            reason_th: format!(
                "คะแนนสุขภาพสมอง {}/100 ต่ำกว่าเกณฑ์เป้าหมาย ({}/100)",
                signals.health_score, min_health
            ),
        });
    } else if policy.max_stale_count > 0 && signals.stale_count >= policy.max_stale_count {
        let is_severe = signals.stale_count >= policy.max_stale_count.saturating_mul(3).max(6);
        let priority = if is_severe {
            MaintenancePriority::Critical
        } else {
            MaintenancePriority::High
        };
        let base = if is_severe { 940 } else { 720 };
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::HealSelfAudit,
            priority,
            urgency_score: base + signals.stale_count.min(200) as u16,
            reason_en: format!(
                "Detected {} stale derived memory(ies) (threshold >= {}).",
                signals.stale_count, policy.max_stale_count
            ),
            reason_th: format!(
                "พบความจำที่ล้าสมัย {} รายการ (เกินเกณฑ์ >= {})",
                signals.stale_count, policy.max_stale_count
            ),
        });
    } else if elapsed >= routine_interval {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::HealSelfAudit,
            priority: MaintenancePriority::Low,
            urgency_score: 220,
            reason_en: format!(
                "Routine self-audit due ({:.1}h since last run >= {:.1}h cadence).",
                elapsed, routine_interval
            ),
            reason_th: format!(
                "ถึงรอบตรวจสุขภาพความจำตามกำหนด (ห่างจากรอบล่าสุด {:.1} ชม. >= {:.1} ชม.)",
                elapsed, routine_interval
            ),
        });
    }

    // 2. VerifyIntegrity
    if policy.max_contradiction_count > 0
        && signals.contradiction_count >= policy.max_contradiction_count
    {
        let is_critical = signals.contradiction_count >= 3 || signals.health_score <= crit_health;
        let priority = if is_critical {
            MaintenancePriority::Critical
        } else {
            MaintenancePriority::High
        };
        let base = if is_critical { 960 } else { 800 };
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::VerifyIntegrity,
            priority,
            urgency_score: base + signals.contradiction_count.min(100) as u16,
            reason_en: format!(
                "Detected {} contradiction candidate(s) requiring integrity verification (threshold >= {}).",
                signals.contradiction_count, policy.max_contradiction_count
            ),
            reason_th: format!(
                "พบข้อขัดแย้งระหว่างความจำ {} รายการ ต้องตรวจสอบความสมบูรณ์ (เกณฑ์ >= {})",
                signals.contradiction_count, policy.max_contradiction_count
            ),
        });
    } else if signals.stale_count > 0 && signals.health_score < min_health {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::VerifyIntegrity,
            priority: MaintenancePriority::Medium,
            urgency_score: 540 + signals.stale_count.min(100) as u16,
            reason_en: format!(
                "Store degraded ({}/100) with {} stale record(s); verify dependency lineage integrity.",
                signals.health_score, signals.stale_count
            ),
            reason_th: format!(
                "สุขภาพสมองลดลง ({}/100) พร้อมความจำล้าสมัย {} รายการ ควรตรวจสอบสายสัมพันธ์ข้อมูล",
                signals.health_score, signals.stale_count
            ),
        });
    } else if elapsed >= routine_interval * 2.0 {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::VerifyIntegrity,
            priority: MaintenancePriority::Low,
            urgency_score: 180,
            reason_en: format!(
                "Periodic integrity verification due ({:.1}h since last run).",
                elapsed
            ),
            reason_th: format!(
                "ถึงรอบตรวจสอบความสมบูรณ์ของข้อมูลตามกำหนด (ห่างจากรอบล่าสุด {:.1} ชม.)",
                elapsed
            ),
        });
    }

    // 3. CompactDuplicates
    if policy.max_duplicate_clusters > 0
        && signals.duplicate_clusters >= policy.max_duplicate_clusters
    {
        let is_high = signals.duplicate_clusters >= 5;
        let priority = if is_high {
            MaintenancePriority::High
        } else {
            MaintenancePriority::Medium
        };
        let base = if is_high { 700 } else { 560 };
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::CompactDuplicates,
            priority,
            urgency_score: base + signals.duplicate_clusters.min(100) as u16,
            reason_en: format!(
                "Found {} duplicate cluster(s) eligible for protected compaction (threshold >= {}).",
                signals.duplicate_clusters, policy.max_duplicate_clusters
            ),
            reason_th: format!(
                "พบกลุ่มความจำซ้ำซ้อน {} กลุ่มที่พร้อมรวมอย่างปลอดภัย (เกณฑ์ >= {})",
                signals.duplicate_clusters, policy.max_duplicate_clusters
            ),
        });
    }

    // 4. PruneExpiredTemp
    let expired_triggered =
        policy.max_expired_items > 0 && signals.expired_items_count >= policy.max_expired_items;
    let temp_triggered = policy.max_pending_temp_items > 0
        && signals.pending_temp_items >= policy.max_pending_temp_items;
    if expired_triggered || temp_triggered {
        let total_pressure = signals
            .expired_items_count
            .saturating_add(signals.pending_temp_items);
        let is_high = signals.expired_items_count >= 10
            || signals.pending_temp_items >= policy.max_pending_temp_items.saturating_mul(3).max(15);
        let priority = if is_high {
            MaintenancePriority::High
        } else {
            MaintenancePriority::Medium
        };
        let base = if is_high { 680 } else { 520 };
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::PruneExpiredTemp,
            priority,
            urgency_score: base + total_pressure.min(150) as u16,
            reason_en: format!(
                "TTL/temp cleanup triggered: {} expired memory(ies) and {} pending temp item(s).",
                signals.expired_items_count, signals.pending_temp_items
            ),
            reason_th: format!(
                "ถึงเกณฑ์ล้างข้อมูลหมดอายุ/ชั่วคราว: ความจำหมดอายุ {} รายการ และความจำชั่วคราวค้างอยู่ {} รายการ",
                signals.expired_items_count, signals.pending_temp_items
            ),
        });
    }

    // 5. ConsolidateEpisodes
    if temp_triggered {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::ConsolidateEpisodes,
            priority: MaintenancePriority::Medium,
            urgency_score: 460 + signals.pending_temp_items.min(100) as u16,
            reason_en: format!(
                "{} pending ephemeral temp item(s) accumulated (threshold >= {}); run episodic consolidation.",
                signals.pending_temp_items, policy.max_pending_temp_items
            ),
            reason_th: format!(
                "มีความจำชั่วคราวสะสม {} รายการ (เกณฑ์ >= {}) ควรผสานความจำเชิงเหตุการณ์",
                signals.pending_temp_items, policy.max_pending_temp_items
            ),
        });
    } else if elapsed >= routine_interval {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::ConsolidateEpisodes,
            priority: MaintenancePriority::Low,
            urgency_score: 260,
            reason_en: format!(
                "Routine sleep-time episodic consolidation due ({:.1}h >= {:.1}h).",
                elapsed, routine_interval
            ),
            reason_th: format!(
                "ถึงรอบผสานความจำเชิงเหตุการณ์ตามกำหนด ({:.1} ชม. >= {:.1} ชม.)",
                elapsed, routine_interval
            ),
        });
    }

    // 6. RefreshSkills
    if policy.max_stale_count > 0 && signals.stale_count >= policy.max_stale_count {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::RefreshSkills,
            priority: MaintenancePriority::Medium,
            urgency_score: 440 + signals.stale_count.min(100) as u16,
            reason_en: format!(
                "{} stale memory(ies) detected; refresh procedural skill playbooks.",
                signals.stale_count
            ),
            reason_th: format!(
                "พบความจำล้าสมัย {} รายการ ควรอัปเดตคลังทักษะเชิงขั้นตอนให้สอดคล้อง",
                signals.stale_count
            ),
        });
    } else if elapsed >= routine_interval {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::RefreshSkills,
            priority: MaintenancePriority::Low,
            urgency_score: 240,
            reason_en: format!(
                "Routine procedural skill refresh due ({:.1}h >= {:.1}h).",
                elapsed, routine_interval
            ),
            reason_th: format!(
                "ถึงรอบอัปเดตคลังทักษะเชิงขั้นตอนตามกำหนด ({:.1} ชม. >= {:.1} ชม.)",
                elapsed, routine_interval
            ),
        });
    }

    // 7. ArchiveColdMemories
    if elapsed >= cold_interval {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::ArchiveColdMemories,
            priority: MaintenancePriority::Low,
            urgency_score: 150,
            reason_en: format!(
                "Cold-memory archival review due ({:.1}h >= {:.1}h cadence).",
                elapsed, cold_interval
            ),
            reason_th: format!(
                "ถึงรอบตรวจสอบความจำเก่าเพื่อจัดเก็บคลังเย็น ({:.1} ชม. >= {:.1} ชม.)",
                elapsed, cold_interval
            ),
        });
    } else if signals.expired_items_count > 0
        && signals.health_score < min_health
        && elapsed >= routine_interval
    {
        candidates.push(CandidateTask {
            task: MaintenanceTaskKind::ArchiveColdMemories,
            priority: MaintenancePriority::Low,
            urgency_score: 190,
            reason_en: format!(
                "Degraded store ({}/100) with expired residue; review cold unpinned memories.",
                signals.health_score
            ),
            reason_th: format!(
                "สุขภาพสมองลดลง ({}/100) และมีข้อมูลหมดอายุ ควรตรวจสอบความจำเก่าที่ไม่ถูกปักหมุด",
                signals.health_score
            ),
        });
    }

    let target_scopes_vec = effective_scopes.clone().unwrap_or_default();
    let mut actions: Vec<PlannedMaintenanceAction> = Vec::new();
    let mut suppressed_tasks: Vec<SuppressedMaintenanceTask> = Vec::new();

    for cand in candidates {
        let task_cooldown = policy
            .task_cooldown_hours
            .get(&cand.task)
            .copied()
            .map(sanitize_hours)
            .unwrap_or(global_cooldown);

        let under_cooldown = elapsed < task_cooldown;
        if under_cooldown {
            if cand.priority == MaintenancePriority::Critical
                && policy.allow_critical_cooldown_bypass
            {
                let remaining = round_2(task_cooldown - elapsed);
                actions.push(PlannedMaintenanceAction {
                    task: cand.task,
                    priority: cand.priority,
                    urgency_score: cand.urgency_score,
                    bypassed_cooldown: true,
                    reason_en: format!(
                        "{} [Critical severity bypassed {:.2}h remaining cooldown]",
                        cand.reason_en, remaining
                    ),
                    reason_th: format!(
                        "{} [ระดับวิกฤตข้ามคูลดาวน์ที่เหลือ {:.2} ชม.]",
                        cand.reason_th, remaining
                    ),
                    recommended_dry_run: policy.dry_run,
                    target_scopes: target_scopes_vec.clone(),
                });
            } else {
                let remaining = round_2(task_cooldown - elapsed);
                suppressed_tasks.push(SuppressedMaintenanceTask {
                    task: cand.task,
                    candidate_priority: cand.priority,
                    remaining_cooldown_hours: remaining,
                    reason_en: format!(
                        "Suppressed by cooldown ({:.2}h remaining of {:.2}h window): {}",
                        remaining, task_cooldown, cand.reason_en
                    ),
                    reason_th: format!(
                        "พักงานชั่วคราวตามคูลดาวน์ (เหลือ {:.2} จาก {:.2} ชม.): {}",
                        remaining, task_cooldown, cand.reason_th
                    ),
                });
            }
        } else {
            actions.push(PlannedMaintenanceAction {
                task: cand.task,
                priority: cand.priority,
                urgency_score: cand.urgency_score,
                bypassed_cooldown: false,
                reason_en: cand.reason_en,
                reason_th: cand.reason_th,
                recommended_dry_run: policy.dry_run,
                target_scopes: target_scopes_vec.clone(),
            });
        }
    }

    // Deterministic ordering: Priority rank asc -> urgency_score desc -> task name asc.
    actions.sort_by(|a, b| {
        a.priority
            .rank()
            .cmp(&b.priority.rank())
            .then_with(|| b.urgency_score.cmp(&a.urgency_score))
            .then_with(|| a.task.as_str().cmp(b.task.as_str()))
    });
    actions.truncate(policy.max_tasks_per_cycle);

    suppressed_tasks.sort_by(|a, b| {
        a.candidate_priority
            .rank()
            .cmp(&b.candidate_priority.rank())
            .then_with(|| a.task.as_str().cmp(b.task.as_str()))
    });

    let sanitized_note = sanitize_trigger_note(policy.trigger_note.as_deref());
    let needs_attention = !actions.is_empty()
        || signals.health_score < min_health
        || signals.contradiction_count > 0;

    let (summary_en, summary_th) = build_plan_summaries(
        policy.dry_run,
        &signals,
        effective_scopes.as_deref(),
        &actions,
        &suppressed_tasks,
        sanitized_note.as_deref(),
    );

    let plan_id = compute_plan_id(
        policy.dry_run,
        effective_scopes.as_deref(),
        &signals,
        &actions,
        &suppressed_tasks,
    );

    Ok(MaintenancePlan {
        plan_id,
        planned_at: Utc::now().to_rfc3339(),
        dry_run: policy.dry_run,
        effective_scopes,
        signals,
        actions,
        suppressed_tasks,
        needs_attention,
        summary_en,
        summary_th,
        trigger_note: sanitized_note,
    })
}

// ============================================================================
// Scoped Helpers, Consolidation, Cold Retention & Atomic History Persistence
// ============================================================================

fn normalize_namespace(ns: &str) -> String {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        trimmed.to_string()
    }
}

/// Fail-closed namespace check aligned with [`crate::brain::tokens::narrow_scopes`].
pub fn scope_allows(effective_scopes: Option<&[String]>, namespace: &str) -> bool {
    let Some(allowed) = effective_scopes else {
        return true;
    };
    if allowed.is_empty() {
        return false;
    }
    let ns = normalize_namespace(namespace);
    allowed.iter().any(|s| s.eq_ignore_ascii_case(&ns))
}

fn resolve_policy_and_signal_scopes(
    policy_scope: Option<&str>,
    signal_scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<(Option<Vec<String>>, Option<String>)> {
    let p_clean = policy_scope.map(str::trim).filter(|s| !s.is_empty());
    let s_clean = signal_scope.map(str::trim).filter(|s| !s.is_empty());

    // Validate both requested scopes independently against `allowed_scopes` (fail-closed).
    let p_resolved = narrow_scopes(policy_scope, allowed_scopes)?;
    let s_resolved = narrow_scopes(signal_scope, allowed_scopes)?;

    if let (Some(ps), Some(ss)) = (p_clean, s_clean) {
        if !ps.eq_ignore_ascii_case(ss) {
            bail!(
                "scope mismatch: policy scope {:?} does not match signals scope {:?}",
                ps,
                ss
            );
        }
    }

    let chosen_req = p_clean.or(s_clean);
    let effective = if p_clean.is_some() {
        p_resolved
    } else {
        s_resolved
    };
    let canonical_req = canonical_single_scope(chosen_req, effective.as_deref());
    Ok((effective, canonical_req))
}

fn canonical_single_scope(
    requested: Option<&str>,
    effective_scopes: Option<&[String]>,
) -> Option<String> {
    let req = requested.map(str::trim).filter(|s| !s.is_empty())?;
    if let Some(allowed) = effective_scopes {
        if let Some(found) = allowed.iter().find(|s| s.eq_ignore_ascii_case(req)) {
            return Some(found.clone());
        }
    }
    Some(req.to_string())
}

fn history_record_allowed(
    rec: &MaintenanceHistoryRecord,
    effective_scopes: Option<&[String]>,
) -> bool {
    let Some(allowed) = effective_scopes else {
        return true;
    };
    if allowed.is_empty() || rec.scopes.is_empty() {
        // Global/unscoped admin maintenance history is never exposed to scoped guests.
        return false;
    }
    rec.scopes
        .iter()
        .all(|s| scope_allows(Some(allowed), s))
}

fn run_scoped_consolidation(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
    commit: bool,
) -> Result<(usize, usize)> {
    match effective_scopes {
        None => {
            let report = consolidate_memories_sleep(
                paths,
                &ConsolidationConfig {
                    scope: None,
                    commit,
                    ..Default::default()
                },
            )?;
            Ok((report.clusters_found, report.cards_created))
        }
        Some(scopes) => {
            let mut sorted_scopes: Vec<String> = scopes.to_vec();
            sorted_scopes.sort();
            sorted_scopes.dedup_by(|a, b| a.eq_ignore_ascii_case(b));

            let mut total_clusters = 0usize;
            let mut total_cards = 0usize;
            for scope in sorted_scopes {
                let report = consolidate_memories_sleep(
                    paths,
                    &ConsolidationConfig {
                        scope: Some(scope),
                        commit,
                        ..Default::default()
                    },
                )?;
                total_clusters = total_clusters.saturating_add(report.clusters_found);
                total_cards = total_cards.saturating_add(report.cards_created);
            }
            Ok((total_clusters, total_cards))
        }
    }
}

fn count_cold_retention_candidates(
    paths: &StorePaths,
    effective_scopes: Option<&[String]>,
    allowed_scopes: Option<&[String]>,
) -> Result<usize> {
    let active = list_active_memories_scoped(paths, allowed_scopes)?;
    let scoped: Vec<_> = active
        .into_iter()
        .filter(|m| scope_allows(effective_scopes, &m.namespace))
        .collect();
    let scores = compute_memory_retention(&scoped, DEFAULT_COLD_RETENTION_THRESHOLD);
    Ok(scores.into_iter().filter(|s| s.stale_candidate).count())
}

fn compute_hours_since_last_run(
    history: &[MaintenanceHistoryRecord],
    now: DateTime<Utc>,
) -> f64 {
    let latest_dt = history
        .iter()
        .filter(|r| !r.dry_run)
        .filter_map(|r| parse_timestamp(&r.executed_at))
        .max();
    match latest_dt {
        Some(dt) => {
            let secs = (now - dt).num_seconds().max(0) as f64;
            round_2(secs / 3_600.0)
        }
        None => NO_PRIOR_RUN_HOURS,
    }
}

fn load_history_store_readonly(paths: &StorePaths) -> Result<MaintenanceHistoryStore> {
    let path = maintenance_history_path(paths);
    if !path.is_file() {
        return Ok(MaintenanceHistoryStore::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat maintenance history {}", path.display()))?;
    if meta.len() > MAX_HISTORY_FILE_BYTES {
        bail!(
            "maintenance history {} exceeds safety ceiling of {} bytes",
            path.display(),
            MAX_HISTORY_FILE_BYTES
        );
    }
    let mut raw = String::new();
    File::open(&path)
        .with_context(|| format!("failed to open maintenance history {}", path.display()))?
        .take(MAX_HISTORY_FILE_BYTES.saturating_add(1))
        .read_to_string(&mut raw)
        .with_context(|| format!("failed to read maintenance history {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(MaintenanceHistoryStore::default());
    }
    let store: MaintenanceHistoryStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse maintenance history {}", path.display()))?;
    Ok(store)
}

fn append_history_record_atomic(
    paths: &StorePaths,
    record: MaintenanceHistoryRecord,
) -> Result<()> {
    let _guard = lock_history_store();
    paths.ensure_dirs()?;
    let mut store = load_history_store_readonly(paths)?;
    store.schema_version = HISTORY_SCHEMA_VERSION;
    store.updated_at = record.executed_at.clone();
    store.records.push(record);
    if store.records.len() > MAX_HISTORY_RECORDS {
        let excess = store.records.len() - MAX_HISTORY_RECORDS;
        store.records.drain(0..excess);
    }
    let bytes = serde_json::to_vec_pretty(&store)
        .context("failed to serialize maintenance history store")?;
    atomic_write(&maintenance_history_path(paths), &bytes)
        .context("failed to atomically write maintenance history store")?;
    Ok(())
}

// ============================================================================
// Redaction, Hashing & Bilingual EN+TH Executive Summaries
// ============================================================================

fn redact_text(input: &str) -> String {
    let (cleaned, _) = redact_secrets(input);
    cleaned
}

fn sanitize_trigger_note(raw: Option<&str>) -> Option<String> {
    let trimmed = raw.map(str::trim).filter(|s| !s.is_empty())?;
    let redacted = redact_text(trimmed);
    let single_line = redacted.split_whitespace().collect::<Vec<_>>().join(" ");
    if single_line.is_empty() {
        None
    } else {
        Some(truncate_chars(&single_line, MAX_TRIGGER_NOTE_CHARS))
    }
}

fn sanitize_hours(value: f64) -> f64 {
    if value.is_finite() && value >= 0.0 {
        value.min(NO_PRIOR_RUN_HOURS)
    } else {
        0.0
    }
}

fn sanitize_duplicate_threshold(value: f64) -> f64 {
    if value.is_finite() {
        value.clamp(0.50, 0.99)
    } else {
        0.78
    }
}

fn round_2(val: f64) -> f64 {
    if val.is_finite() {
        (val * 100.0).round() / 100.0
    } else {
        0.0
    }
}

fn parse_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    DateTime::parse_from_rfc3339(trimmed)
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn compute_plan_id(
    dry_run: bool,
    effective_scopes: Option<&[String]>,
    signals: &MaintenanceSignals,
    actions: &[PlannedMaintenanceAction],
    suppressed: &[SuppressedMaintenanceTask],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(if dry_run { "dry:" } else { "live:" }.as_bytes());
    if let Some(scopes) = effective_scopes {
        for s in scopes {
            hasher.update(s.to_ascii_lowercase().as_bytes());
            hasher.update(b",");
        }
    } else {
        hasher.update(b"*");
    }
    hasher.update(
        format!(
            "|h={}|s={}|c={}|d={}|e={}|t={}|hrs={:.2}|",
            signals.health_score,
            signals.stale_count,
            signals.contradiction_count,
            signals.duplicate_clusters,
            signals.expired_items_count,
            signals.pending_temp_items,
            signals.hours_since_last_run,
        )
        .as_bytes(),
    );
    for a in actions {
        hasher.update(format!("{}:{},", a.task.as_str(), a.priority.as_str()).as_bytes());
    }
    hasher.update(b"|sup=");
    for s in suppressed {
        hasher.update(format!("{},", s.task.as_str()).as_bytes());
    }
    let hex = hex::encode(hasher.finalize());
    format!("mplan-{}", &hex[..12])
}

fn compute_cycle_id(
    plan_id: &str,
    dry_run: bool,
    pre_health: u8,
    post_health: u8,
    executed_at: &str,
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(plan_id.as_bytes());
    hasher.update(if dry_run { "|dry|" } else { "|live|" }.as_bytes());
    hasher.update(format!("{pre_health}->{post_health}|{executed_at}").as_bytes());
    let hex = hex::encode(hasher.finalize());
    format!("mcycle-{}", &hex[..12])
}

fn format_scope_label(effective_scopes: Option<&[String]>) -> (String, String) {
    match effective_scopes {
        None => ("all scopes".to_string(), "ทุกขอบเขต".to_string()),
        Some([]) => ("none".to_string(), "ไม่มีขอบเขต".to_string()),
        Some(list) => {
            let joined = list.join(", ");
            (format!("scope [{joined}]"), format!("ขอบเขต [{joined}]"))
        }
    }
}

fn build_plan_summaries(
    dry_run: bool,
    signals: &MaintenanceSignals,
    effective_scopes: Option<&[String]>,
    actions: &[PlannedMaintenanceAction],
    suppressed: &[SuppressedMaintenanceTask],
    trigger_note: Option<&str>,
) -> (String, String) {
    let mode_en = if dry_run { "DRY-RUN" } else { "LIVE" };
    let mode_th = if dry_run {
        "โหมดจำลอง (Dry-Run)"
    } else {
        "โหมดทำงานจริง (Live)"
    };
    let (scope_en, scope_th) = format_scope_label(effective_scopes);

    let mut en = if actions.is_empty() && suppressed.is_empty() {
        format!(
            "[{mode_en}] Maintenance plan ({scope_en}): healthy ({}/100); 0 actions scheduled.",
            signals.health_score
        )
    } else if actions.is_empty() {
        format!(
            "[{mode_en}] Maintenance plan ({scope_en}): health {}/100; 0 actions scheduled, {} task(s) deferred by cooldown.",
            signals.health_score,
            suppressed.len()
        )
    } else {
        let top_list: Vec<String> = actions
            .iter()
            .take(3)
            .map(|a| format!("{}({})", a.task.as_str(), a.priority.label_en()))
            .collect();
        format!(
            "[{mode_en}] Maintenance plan ({scope_en}): health {}/100; {} action(s) scheduled [{}], {} suppressed by cooldown.",
            signals.health_score,
            actions.len(),
            top_list.join(", "),
            suppressed.len()
        )
    };

    let mut th = if actions.is_empty() && suppressed.is_empty() {
        format!(
            "[{mode_th}] แผนบำรุงรักษา ({scope_th}): สุขภาพสมองปกติ ({}/100) ไม่จำเป็นต้องรันงานบำรุงรักษา",
            signals.health_score
        )
    } else if actions.is_empty() {
        format!(
            "[{mode_th}] แผนบำรุงรักษา ({scope_th}): สุขภาพสมอง {}/100; วางแผน 0 งาน และพักชั่วคราวตามคูลดาวน์ {} งาน",
            signals.health_score,
            suppressed.len()
        )
    } else {
        let top_list_th: Vec<String> = actions
            .iter()
            .take(3)
            .map(|a| format!("{} ({})", a.task.label_th(), a.priority.label_th()))
            .collect();
        format!(
            "[{mode_th}] แผนบำรุงรักษา ({scope_th}): สุขภาพสมอง {}/100; วางแผน {} งาน [{}], พักตามคูลดาวน์ {} งาน",
            signals.health_score,
            actions.len(),
            top_list_th.join(", "),
            suppressed.len()
        )
    };

    if let Some(note) = trigger_note {
        en.push_str(&format!(" Note: {note}"));
        th.push_str(&format!(" หมายเหตุ: {note}"));
    }

    (redact_text(&en), redact_text(&th))
}

#[allow(clippy::too_many_arguments)]
fn build_execution_summaries(
    effective_dry_run: bool,
    commit_requested: bool,
    policy_dry_run: bool,
    pre_score: u8,
    pre_grade: &str,
    post_score: u8,
    post_grade: &str,
    task_results: &[ExecutedMaintenanceTask],
    plan: &MaintenancePlan,
    heal_report: &BrainHealthReport,
    episodes_consolidated: usize,
    skills_refreshed: usize,
    cold_candidates: usize,
) -> (String, String) {
    let (scope_en, scope_th) = format_scope_label(plan.effective_scopes.as_deref());
    let executed_count = task_results
        .iter()
        .filter(|r| r.status == TaskExecutionStatus::Executed)
        .count();
    let simulated_count = task_results
        .iter()
        .filter(|r| r.status == TaskExecutionStatus::Simulated)
        .count();

    let mut en = if effective_dry_run {
        let guard_note = if commit_requested && policy_dry_run {
            " (policy dry_run=true safety lock prevented live writes)"
        } else {
            ""
        };
        format!(
            "[DRY-RUN] Autonomous maintenance ({scope_en}): health {pre_score}/100 ({pre_grade}); simulated {simulated_count} task(s), suppressed {} by cooldown; ZERO disk writes{guard_note}.",
            plan.suppressed_tasks.len()
        )
    } else {
        format!(
            "[LIVE] Autonomous maintenance ({scope_en}): health {pre_score}/100 ({pre_grade}) -> {post_score}/100 ({post_grade}); executed {executed_count}/{} planned task(s); compacted={} duplicates, pruned={} expired, consolidated={} episodes, skills={}, cold_candidates={}; history persisted.",
            plan.actions.len(),
            heal_report.duplicates_compacted,
            heal_report.expired_pruned,
            episodes_consolidated,
            skills_refreshed,
            cold_candidates
        )
    };

    let mut th = if effective_dry_run {
        let guard_note_th = if commit_requested && policy_dry_run {
            " (นโยบาย dry_run=true ล็อกความปลอดภัยไม่ให้เขียนลงดิสก์)"
        } else {
            ""
        };
        format!(
            "[โหมดจำลอง (Dry-Run)] ระบบบำรุงรักษาอัตโนมัติ ({scope_th}): สุขภาพสมอง {pre_score}/100 (เกรด {pre_grade}); จำลอง {simulated_count} งาน, พักตามคูลดาวน์ {} งาน; ไม่มีการเขียนข้อมูลลงดิสก์{guard_note_th}",
            plan.suppressed_tasks.len()
        )
    } else {
        format!(
            "[โหมดทำงานจริง (Live)] ระบบบำรุงรักษาอัตโนมัติ ({scope_th}): สุขภาพสมอง {pre_score}/100 (เกรด {pre_grade}) -> {post_score}/100 (เกรด {post_grade}); ทำงานสำเร็จ {executed_count}/{} งาน; รวมซ้ำ={} รายการ, ล้างหมดอายุ={} รายการ, ผสานเหตุการณ์={} รายการ, อัปเดตทักษะ={} รายการ, ความจำเย็น={} รายการ; บันทึกประวัติเรียบร้อย",
            plan.actions.len(),
            heal_report.duplicates_compacted,
            heal_report.expired_pruned,
            episodes_consolidated,
            skills_refreshed,
            cold_candidates
        )
    };

    if let Some(note) = plan.trigger_note.as_deref() {
        en.push_str(&format!(" Note: {note}"));
        th.push_str(&format!(" หมายเหตุ: {note}"));
    }

    (redact_text(&en), redact_text(&th))
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_default_policy_is_safe_dry_run() {
        let policy = MaintenancePolicy::default();
        assert!(policy.dry_run, "default policy must enforce dry_run = true");
        assert!(policy.allow_critical_cooldown_bypass);
        assert_eq!(policy.min_health_score, 80);
        assert_eq!(policy.critical_health_score, 60);
    }

    #[test]
    fn test_task_kind_parse_and_bilingual_labels() {
        for kind in MaintenanceTaskKind::ALL {
            assert_eq!(MaintenanceTaskKind::parse_loose(kind.as_str()), Some(kind));
            assert!(!kind.label_en().is_empty());
            assert!(!kind.label_th().is_empty());
        }
        assert_eq!(
            MaintenanceTaskKind::parse_loose("dedup"),
            Some(MaintenanceTaskKind::CompactDuplicates)
        );
        assert_eq!(MaintenanceTaskKind::parse_loose("unknown_task"), None);
    }

    #[test]
    fn test_deterministic_priority_ordering_on_degraded_signals() {
        let tmp = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let policy = MaintenancePolicy::default();
        let signals = MaintenanceSignals {
            health_score: 48,
            stale_count: 5,
            contradiction_count: 3,
            duplicate_clusters: 2,
            expired_items_count: 4,
            hours_since_last_run: 36.0,
            pending_temp_items: 7,
            scope: Some("alpha".to_string()),
        };

        let plan_a = plan_maintenance_cycle_scoped(&paths, &policy, Some(&signals), None)
            .expect("plan a");
        let plan_b = plan_maintenance_cycle_scoped(&paths, &policy, Some(&signals), None)
            .expect("plan b");

        assert!(plan_a.dry_run);
        assert_eq!(plan_a.plan_id, plan_b.plan_id);
        assert_eq!(plan_a.actions, plan_b.actions);
        assert!(!plan_a.actions.is_empty());
        assert_eq!(plan_a.actions[0].priority, MaintenancePriority::Critical);
        assert_eq!(plan_a.actions[0].task, MaintenanceTaskKind::HealSelfAudit);

        // Verify strictly non-decreasing priority rank across the plan.
        for pair in plan_a.actions.windows(2) {
            assert!(pair[0].priority.rank() <= pair[1].priority.rank());
        }

        // Verify ZERO disk writes by planner.
        assert!(!paths.brain.exists());
        assert!(!maintenance_history_path(&paths).exists());
    }

    #[test]
    fn test_cooldown_suppression_and_critical_bypass() {
        let tmp = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(tmp.path().to_path_buf());

        let policy = MaintenancePolicy {
            min_cooldown_hours: 8.0,
            allow_critical_cooldown_bypass: true,
            ..Default::default()
        };

        // Moderately degraded within cooldown -> all tasks suppressed.
        let moderate = MaintenanceSignals {
            health_score: 72,
            stale_count: 1,
            contradiction_count: 0,
            duplicate_clusters: 2,
            expired_items_count: 2,
            hours_since_last_run: 2.0,
            pending_temp_items: 0,
            scope: None,
        };
        let mod_plan = plan_maintenance_cycle_scoped(&paths, &policy, Some(&moderate), None)
            .expect("moderate plan");
        assert!(mod_plan.actions.is_empty());
        assert!(!mod_plan.suppressed_tasks.is_empty());
        assert!(mod_plan
            .suppressed_tasks
            .iter()
            .all(|s| (s.remaining_cooldown_hours - 6.0).abs() < 0.01));

        // Critically degraded within cooldown -> Critical tasks bypass, Medium tasks remain suppressed.
        let critical = MaintenanceSignals {
            health_score: 45,
            stale_count: 2,
            contradiction_count: 4,
            duplicate_clusters: 2,
            expired_items_count: 2,
            hours_since_last_run: 2.0,
            pending_temp_items: 0,
            scope: None,
        };
        let crit_plan = plan_maintenance_cycle_scoped(&paths, &policy, Some(&critical), None)
            .expect("critical plan");
        assert!(crit_plan
            .actions
            .iter()
            .all(|a| a.priority == MaintenancePriority::Critical && a.bypassed_cooldown));
        assert!(crit_plan
            .actions
            .iter()
            .any(|a| a.task == MaintenanceTaskKind::HealSelfAudit));
        assert!(crit_plan
            .actions
            .iter()
            .any(|a| a.task == MaintenanceTaskKind::VerifyIntegrity));
        assert!(crit_plan
            .suppressed_tasks
            .iter()
            .any(|s| s.task == MaintenanceTaskKind::CompactDuplicates));
    }

    #[test]
    fn test_secret_redaction_in_plan_and_bilingual_summaries() {
        let tmp = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let secret = concat!("sk-proj-", "abcdefghijklmnopqrstuvwxyz123456");
        let policy = MaintenancePolicy {
            trigger_note: Some(format!("Triggered with token {secret} for ops")),
            ..Default::default()
        };
        let signals = MaintenanceSignals {
            health_score: 70,
            duplicate_clusters: 2,
            hours_since_last_run: 12.0,
            ..Default::default()
        };

        let plan =
            plan_maintenance_cycle_scoped(&paths, &policy, Some(&signals), None).expect("plan");
        assert!(!plan.summary_en.contains(secret));
        assert!(!plan.summary_th.contains(secret));
        assert!(plan.summary_en.contains("[REDACTED]"));
        assert!(plan.summary_th.contains("[REDACTED]"));
        assert!(plan.summary_th.contains("แผนบำรุงรักษา"));
        assert!(plan
            .trigger_note
            .as_deref()
            .is_some_and(|n| !n.contains(secret) && n.contains("[REDACTED]")));
    }

    #[test]
    fn test_fail_closed_guest_scope_validation() {
        let tmp = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(tmp.path().to_path_buf());
        let allowed = vec!["team-a".to_string()];

        // Unauthorized policy scope rejected.
        let bad_policy = MaintenancePolicy::default().with_scope("team-b");
        let err = plan_maintenance_cycle_scoped(&paths, &bad_policy, None, Some(&allowed))
            .expect_err("must reject out-of-scope policy");
        assert!(err.to_string().contains("forbidden scope"));

        // Unauthorized signals.scope rejected even when policy.scope is None.
        let bad_signals = MaintenanceSignals {
            scope: Some("team-b".to_string()),
            ..Default::default()
        };
        let err2 = plan_maintenance_cycle_scoped(
            &paths,
            &MaintenancePolicy::default(),
            Some(&bad_signals),
            Some(&allowed),
        )
        .expect_err("must reject out-of-scope signals");
        assert!(err2.to_string().contains("forbidden scope"));

        // Empty guest allowlist fails closed.
        let empty: Vec<String> = Vec::new();
        let err3 = plan_maintenance_cycle_scoped(
            &paths,
            &MaintenancePolicy::default(),
            None,
            Some(&empty),
        )
        .expect_err("empty allowlist must fail closed");
        assert!(err3.to_string().contains("forbidden scope"));
    }
}
