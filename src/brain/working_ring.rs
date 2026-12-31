//! Phase 54: Attention-Weighted Working Memory Ring Buffer (`<store>/brain/working_ring.json`).
//!
//! Provides a bounded, attention-weighted working-memory ring buffer for live agent reasoning:
//! - Tracks per-slot salience (`0.0..=1.0`), pin protection, Ebbinghaus-style recency decay,
//!   access reinforcement, and script-aware token estimates.
//! - Computes cognitive-load pressure metrics (`WorkingLoadReport`) with bilingual EN+TH
//!   diagnostics.
//! - Automatically evicts lowest-attention non-pinned slots on slot-capacity or token-budget
//!   spillover, returning [`EvictedSlot`] candidates ready for Phase 53 episodic promotion.
//! - Supports instant budgeted context snapshots (`snapshot_context_scoped`), touch/reheat
//!   (`touch_slot`), strict secret redaction, and fail-closed guest scope isolation.

use crate::brain::episodic_replay::{EpisodeEvent, EpisodeEventKind};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::preprocess::quality::estimate_tokens;
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use uuid::Uuid;

const WORKING_RING_FILE_NAME: &str = "working_ring.json";
const WORKING_RING_LOCK_FILE_NAME: &str = "working_ring.lock";
const WORKING_RING_LOCK_RETRY_MS: u64 = 10;
const WORKING_RING_LOCK_TIMEOUT_MS: u64 = 5_000;
const WORKING_RING_LOCK_STALE_SECS: u64 = 30;
const WORKING_RING_VERSION: u32 = 1;
const MAX_WORKING_RING_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SLOT_CONTENT_BYTES: usize = 32 * 1024;
const MAX_SLOT_TAGS: usize = 32;
const DEFAULT_SCOPE: &str = "default";
const DEFAULT_AGENT: &str = "agent";

/// Default maximum slot capacity in the working memory ring.
pub const DEFAULT_RING_CAPACITY: usize = 32;
/// Maximum configurable slot capacity.
pub const MAX_RING_CAPACITY: usize = 512;
/// Default token budget across all slots in the working memory ring.
pub const DEFAULT_TOKEN_BUDGET: usize = 4_096;
/// Minimum configurable token budget.
pub const MIN_TOKEN_BUDGET: usize = 64;
/// Default Ebbinghaus recency decay half-life in seconds (30 minutes).
pub const DEFAULT_HALF_LIFE_SECS: f64 = 1_800.0;
/// Default cognitive-load pressure ratio at or above which the ring is marked overloaded.
pub const DEFAULT_OVERLOAD_THRESHOLD: f64 = 0.85;

static WORKING_RING_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct WorkingRingWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for WorkingRingWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Configuration governing working-memory capacity, token budget, decay, and overload pressure.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingRingConfig {
    pub capacity: usize,
    pub token_budget: usize,
    pub half_life_secs: f64,
    pub overload_threshold: f64,
}

impl Default for WorkingRingConfig {
    fn default() -> Self {
        Self {
            capacity: DEFAULT_RING_CAPACITY,
            token_budget: DEFAULT_TOKEN_BUDGET,
            half_life_secs: DEFAULT_HALF_LIFE_SECS,
            overload_threshold: DEFAULT_OVERLOAD_THRESHOLD,
        }
    }
}

impl WorkingRingConfig {
    pub fn validated(self) -> Result<Self> {
        if self.capacity == 0 || self.capacity > MAX_RING_CAPACITY {
            bail!(
                "working ring capacity must be between 1 and {MAX_RING_CAPACITY}, got {}",
                self.capacity
            );
        }
        if self.token_budget < MIN_TOKEN_BUDGET {
            bail!(
                "working ring token_budget must be at least {MIN_TOKEN_BUDGET}, got {}",
                self.token_budget
            );
        }
        if !self.half_life_secs.is_finite() || self.half_life_secs <= 0.0 {
            bail!("working ring half_life_secs must be a positive finite number");
        }
        if !self.overload_threshold.is_finite()
            || self.overload_threshold <= 0.0
            || self.overload_threshold > 1.0
        {
            bail!("working ring overload_threshold must be in (0.0, 1.0]");
        }
        Ok(self)
    }
}

/// A single bounded working-memory slot with salience, pin protection, and access telemetry.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingSlot {
    pub id: String,
    pub agent_id: String,
    pub scope: String,
    pub content: String,
    /// Intrinsic salience in `[0.0, 1.0]`.
    pub salience: f64,
    pub pinned: bool,
    pub access_count: u64,
    pub created_at: String,
    pub last_accessed_at: String,
    pub token_estimate: usize,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// Request payload to push or update a slot in the working memory ring.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PushSlotRequest {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    pub content: String,
    /// Salience in `[0.0, 1.0]` (defaults to `0.5`).
    #[serde(default = "default_salience")]
    pub salience: f64,
    #[serde(default)]
    pub pinned: bool,
    #[serde(default)]
    pub tags: Vec<String>,
}

fn default_salience() -> f64 {
    0.5
}

impl Default for PushSlotRequest {
    fn default() -> Self {
        Self {
            id: None,
            agent_id: None,
            scope: None,
            content: String::new(),
            salience: default_salience(),
            pinned: false,
            tags: Vec::new(),
        }
    }
}

/// Reason a working-memory slot was spilled out of the ring buffer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvictionReason {
    SlotCapacityExceeded,
    TokenBudgetExceeded,
}

impl EvictionReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::SlotCapacityExceeded => "slot_capacity_exceeded",
            Self::TokenBudgetExceeded => "token_budget_exceeded",
        }
    }
}

/// Evicted working-memory slot returned on spillover, ready for long-term episodic promotion.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct EvictedSlot {
    pub slot: WorkingSlot,
    pub attention_score: f64,
    pub reason: EvictionReason,
    pub evicted_at: String,
}

impl EvictedSlot {
    /// Convert this evicted working-memory slot into a Phase 53 [`EpisodeEvent`] candidate
    /// ready for long-term episodic storage and narrative replay.
    pub fn to_episode_event(&self) -> EpisodeEvent {
        let mut metadata = BTreeMap::new();
        metadata.insert("source".to_string(), "working_ring_eviction".to_string());
        metadata.insert("eviction_reason".to_string(), self.reason.as_str().to_string());
        metadata.insert(
            "attention_score".to_string(),
            format!("{:.4}", self.attention_score),
        );
        metadata.insert("salience".to_string(), format!("{:.4}", self.slot.salience));
        metadata.insert("access_count".to_string(), self.slot.access_count.to_string());
        metadata.insert(
            "token_estimate".to_string(),
            self.slot.token_estimate.to_string(),
        );
        metadata.insert("evicted_at".to_string(), self.evicted_at.clone());

        EpisodeEvent {
            id: format!("ev-ring-{}", self.slot.id),
            timestamp: self.slot.last_accessed_at.clone(),
            agent_id: self.slot.agent_id.clone(),
            namespace: self.slot.scope.clone(),
            task_id: None,
            topic: None,
            kind: EpisodeEventKind::Observation,
            summary: crate::redact::redact(&self.slot.content),
            detail: None,
            tags: self.slot.tags.clone(),
            metadata,
        }
    }
}

/// Cognitive-load pressure metrics for the working memory ring.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct WorkingLoadReport {
    pub used_slots: usize,
    pub capacity: usize,
    pub used_tokens: usize,
    pub token_budget: usize,
    pub pressure_ratio: f64,
    pub overloaded: bool,
    pub pinned_slots: usize,
    pub pinned_tokens: usize,
    pub diagnostic_en: String,
    pub diagnostic_th: String,
}

/// Result returned by [`push_slot`], [`push_slot_scoped`], or [`WorkingRing::push_slot_at`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct PushSlotResult {
    pub slot: WorkingSlot,
    pub evicted: Vec<EvictedSlot>,
    pub load_report: WorkingLoadReport,
}

/// Working-memory slot annotated with its live deterministic attention score and recency factor.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ScoredWorkingSlot {
    pub slot: WorkingSlot,
    pub attention_score: f64,
    pub recency_retention: f64,
}

/// Instant attention-ordered, token-budgeted working context snapshot.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingContextSnapshot {
    pub slots: Vec<ScoredWorkingSlot>,
    pub rendered_context: String,
    pub total_tokens: usize,
    pub budget_tokens: usize,
    pub omitted_slots: usize,
    pub load_report: WorkingLoadReport,
    pub summary_en: String,
    pub summary_th: String,
}

/// Bounded attention-weighted working memory ring persisted per store.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WorkingRing {
    pub version: u32,
    pub config: WorkingRingConfig,
    pub slots: Vec<WorkingSlot>,
    #[serde(default)]
    pub total_evictions: u64,
    pub updated_at: String,
}

impl Default for WorkingRing {
    fn default() -> Self {
        Self::with_config(WorkingRingConfig::default())
    }
}

impl WorkingRing {
    /// Construct a new empty ring with the specified configuration.
    pub fn with_config(config: WorkingRingConfig) -> Self {
        Self {
            version: WORKING_RING_VERSION,
            config,
            slots: Vec::new(),
            total_evictions: 0,
            updated_at: Utc::now().to_rfc3339(),
        }
    }

    /// Compute the cognitive-load pressure report across all currently held slots.
    pub fn load_report(&self) -> WorkingLoadReport {
        compute_load_report(&self.slots, &self.config)
    }

    /// Push (or update by explicit `id`) a slot at deterministic timestamp `now`, evicting
    /// lowest-attention non-pinned slots if slot capacity or token budget is exceeded.
    pub fn push_slot_at(
        &mut self,
        req: PushSlotRequest,
        now: DateTime<Utc>,
    ) -> Result<PushSlotResult> {
        self.push_slot_scoped_at(req, None, now)
    }

    /// Scoped variant of [`WorkingRing::push_slot_at`] with fail-closed scope authorization.
    pub fn push_slot_scoped_at(
        &mut self,
        req: PushSlotRequest,
        allowed_scopes: Option<&[String]>,
        now: DateTime<Utc>,
    ) -> Result<PushSlotResult> {
        if !req.salience.is_finite() {
            bail!("slot salience must be a finite number in [0.0, 1.0]");
        }
        let salience = req.salience.clamp(0.0, 1.0);
        let scope = resolve_write_scope(req.scope.as_deref(), allowed_scopes)?;
        let agent_id = validate_agent_id(req.agent_id.as_deref())?;
        let content = validate_and_redact_content(&req.content)?;
        let tags = sanitize_tags(&req.tags);
        let token_estimate = estimate_tokens(&content).max(1);
        let now_str = now.to_rfc3339();

        // Update in-place if an explicit ID already exists in the ring; otherwise insert a new slot.
        let target_id = if let Some(raw_id) = req
            .id
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            if raw_id.chars().any(char::is_control) {
                bail!("slot id must not contain control characters");
            }
            raw_id.to_string()
        } else {
            generate_slot_id(&self.slots, &scope, &agent_id, &content, &now_str)
        };

        if let Some(existing) = self.slots.iter_mut().find(|s| s.id == target_id) {
            // Prevent cross-scope overwrite when caller is scoped.
            if let Some(scopes) = allowed_scopes {
                if !scopes
                    .iter()
                    .any(|a| existing.scope.eq_ignore_ascii_case(a))
                {
                    bail!(
                        "forbidden scope: existing slot {:?} belongs to scope {:?}",
                        target_id,
                        existing.scope
                    );
                }
            }
            existing.agent_id = agent_id;
            existing.scope = scope;
            existing.content = content;
            existing.salience = salience;
            existing.pinned = req.pinned;
            existing.access_count = existing.access_count.saturating_add(1);
            existing.last_accessed_at = now_str.clone();
            existing.token_estimate = token_estimate;
            existing.tags = tags;
        } else {
            // Transactional check: if ring is already at capacity and every slot is pinned,
            // refuse before mutating so neither capacity nor pin protection is ever violated.
            if self.slots.len() >= self.config.capacity
                && self.slots.iter().all(|s| s.pinned)
            {
                bail!(
                    "working ring saturated with {} pinned slot(s) at capacity {}; unpin a slot or increase capacity",
                    self.slots.len(),
                    self.config.capacity
                );
            }

            let new_slot = WorkingSlot {
                id: target_id.clone(),
                agent_id,
                scope,
                content,
                salience,
                pinned: req.pinned,
                access_count: 1,
                created_at: now_str.clone(),
                last_accessed_at: now_str.clone(),
                token_estimate,
                tags,
            };
            self.slots.push(new_slot);
        }

        let mut evicted = Vec::new();

        // Phase 1: Evict lowest-attention non-pinned slots until slot count <= capacity.
        while self.slots.len() > self.config.capacity {
            match select_eviction_victim(&self.slots, &target_id, now, self.config.half_life_secs) {
                Some((victim_idx, score)) => {
                    let removed = self.slots.remove(victim_idx);
                    self.total_evictions = self.total_evictions.saturating_add(1);
                    evicted.push(EvictedSlot {
                        slot: removed,
                        attention_score: score,
                        reason: EvictionReason::SlotCapacityExceeded,
                        evicted_at: now_str.clone(),
                    });
                }
                None => break,
            }
        }

        // Phase 2: Evict lowest-attention non-pinned slots until used_tokens <= token_budget.
        while total_tokens(&self.slots) > self.config.token_budget {
            match select_eviction_victim(&self.slots, &target_id, now, self.config.half_life_secs) {
                Some((victim_idx, score)) => {
                    let removed = self.slots.remove(victim_idx);
                    self.total_evictions = self.total_evictions.saturating_add(1);
                    evicted.push(EvictedSlot {
                        slot: removed,
                        attention_score: score,
                        reason: EvictionReason::TokenBudgetExceeded,
                        evicted_at: now_str.clone(),
                    });
                }
                None => break,
            }
        }

        self.updated_at = now_str;
        let saved_slot = self
            .slots
            .iter()
            .find(|s| s.id == target_id)
            .cloned()
            .ok_or_else(|| anyhow!("pushed slot {target_id:?} unexpectedly missing"))?;
        let load_report = self.load_report();

        Ok(PushSlotResult {
            slot: saved_slot,
            evicted,
            load_report,
        })
    }

    /// Touch (reheat) a slot by ID at deterministic timestamp `now`, incrementing `access_count`,
    /// refreshing `last_accessed_at`, and optionally boosting `salience`.
    pub fn touch_slot_at(
        &mut self,
        slot_id: &str,
        salience_boost: Option<f64>,
        allowed_scopes: Option<&[String]>,
        now: DateTime<Utc>,
    ) -> Result<Option<WorkingSlot>> {
        let target = slot_id.trim();
        if target.is_empty() {
            return Ok(None);
        }
        if let Some(boost) = salience_boost {
            if !boost.is_finite() {
                bail!("salience_boost must be finite");
            }
        }
        let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)?;

        let Some(slot) = self.slots.iter_mut().find(|s| s.id == target) else {
            return Ok(None);
        };
        if let Some(scopes) = effective_scopes.as_deref() {
            if !scopes
                .iter()
                .any(|allowed| slot.scope.eq_ignore_ascii_case(allowed))
            {
                bail!(
                    "forbidden scope: slot {:?} belongs to scope {:?}",
                    target,
                    slot.scope
                );
            }
        }

        slot.access_count = slot.access_count.saturating_add(1);
        slot.last_accessed_at = now.to_rfc3339();
        if let Some(boost) = salience_boost {
            slot.salience = (slot.salience + boost).clamp(0.0, 1.0);
        }
        let updated = slot.clone();
        self.updated_at = now.to_rfc3339();
        Ok(Some(updated))
    }

    /// Build a deterministic, attention-ordered, token-budgeted context snapshot at `now` with
    /// fail-closed guest scope isolation and defensive secret redaction.
    pub fn snapshot_context_scoped_at(
        &self,
        scope: Option<&str>,
        agent_id: Option<&str>,
        max_tokens: Option<usize>,
        allowed_scopes: Option<&[String]>,
        now: DateTime<Utc>,
    ) -> Result<WorkingContextSnapshot> {
        let effective_scopes = crate::brain::tokens::narrow_scopes(scope, allowed_scopes)?;
        let agent_filter = agent_id
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_ascii_lowercase);

        let visible: Vec<WorkingSlot> = self
            .slots
            .iter()
            .filter(|slot| {
                if let Some(scopes) = effective_scopes.as_deref() {
                    if !scopes
                        .iter()
                        .any(|allowed| slot.scope.eq_ignore_ascii_case(allowed))
                    {
                        return false;
                    }
                }
                if let Some(ref wanted_agent) = agent_filter {
                    if !slot.agent_id.eq_ignore_ascii_case(wanted_agent) {
                        return false;
                    }
                }
                true
            })
            .cloned()
            .map(redact_slot_defensive)
            .collect();

        let load_report = compute_load_report(&visible, &self.config);
        let budget = max_tokens.unwrap_or(self.config.token_budget).max(1);

        let mut scored: Vec<ScoredWorkingSlot> = visible
            .into_iter()
            .map(|slot| {
                let (attention_score, recency_retention) =
                    compute_attention_components(&slot, now, self.config.half_life_secs);
                ScoredWorkingSlot {
                    slot,
                    attention_score,
                    recency_retention,
                }
            })
            .collect();

        scored.sort_by(compare_scored_slots_desc);

        let mut packed: Vec<ScoredWorkingSlot> = Vec::new();
        let mut total_toks = 0usize;
        let mut omitted = 0usize;

        for item in scored {
            let cost = item.slot.token_estimate.max(1);
            if total_toks + cost <= budget {
                total_toks += cost;
                packed.push(item);
            } else {
                omitted += 1;
            }
        }

        let mut rendered = String::new();
        for (idx, item) in packed.iter().enumerate() {
            if idx > 0 {
                rendered.push('\n');
            }
            let pin_marker = if item.slot.pinned { " [PINNED]" } else { "" };
            rendered.push_str(&format!(
                "- [{}] ({} / {}, score={:.3}{}){}: {}",
                item.slot.id,
                item.slot.scope,
                item.slot.agent_id,
                item.attention_score,
                pin_marker,
                if item.slot.tags.is_empty() {
                    String::new()
                } else {
                    format!(" #{}", item.slot.tags.join(" #"))
                },
                item.slot.content
            ));
        }
        let rendered_context = crate::redact::redact(&rendered);

        let summary_en = format!(
            "Working context snapshot: {} slot(s) packed ({}/{} tokens, {} omitted, pressure {:.1}%).",
            packed.len(),
            total_toks,
            budget,
            omitted,
            load_report.pressure_ratio * 100.0
        );
        let summary_th = format!(
            "สแนปช็อตหน่วยความจำทำงาน: เลือก {} ช่อง ({}/{} โทเค็น, ข้าม {} ช่อง, แรงกดภาระงาน {:.1}%)",
            packed.len(),
            total_toks,
            budget,
            omitted,
            load_report.pressure_ratio * 100.0
        );

        Ok(WorkingContextSnapshot {
            slots: packed,
            rendered_context,
            total_tokens: total_toks,
            budget_tokens: budget,
            omitted_slots: omitted,
            load_report,
            summary_en,
            summary_th,
        })
    }
}

/// Canonical JSON storage path for the working memory ring (`<store>/brain/working_ring.json`).
pub fn working_ring_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(WORKING_RING_FILE_NAME)
}

/// Deterministic attention score combining intrinsic salience, Ebbinghaus-style recency decay,
/// logarithmic access reinforcement, and pin protection.
///
/// - Non-pinned slots score in `[0.0, 1.0]`.
/// - Pinned slots receive a strict `+1.0` protection tier (`[1.0, 2.0]`) and are never evicted.
pub fn compute_attention_score(
    slot: &WorkingSlot,
    now: DateTime<Utc>,
    half_life_secs: f64,
) -> f64 {
    compute_attention_components(slot, now, half_life_secs).0
}

/// Load the persisted working memory ring from `<store>/brain/working_ring.json` (or default).
pub fn load_working_ring(paths: &StorePaths) -> Result<WorkingRing> {
    let path = working_ring_path(paths);
    if !path.exists() {
        return Ok(WorkingRing::default());
    }
    let bytes = read_bounded_file(&path, MAX_WORKING_RING_FILE_BYTES)?;
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(WorkingRing::default());
    }
    let ring: WorkingRing = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse working ring {}", path.display()))?;
    Ok(ring)
}

/// Persist the working memory ring atomically to `<store>/brain/working_ring.json`.
pub fn save_working_ring(paths: &StorePaths, ring: &WorkingRing) -> Result<()> {
    paths.ensure_dirs()?;
    let path = working_ring_path(paths);
    let json = serde_json::to_string_pretty(ring)
        .context("failed to serialize working memory ring")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to write working ring {}", path.display()))
}

/// Update working ring capacity/budget/decay configuration atomically.
pub fn configure_working_ring(
    paths: &StorePaths,
    config: WorkingRingConfig,
) -> Result<WorkingRing> {
    let valid_cfg = config.validated()?;
    let _guard = acquire_working_ring_lock(paths)?;
    let mut ring = load_working_ring(paths)?;
    ring.config = valid_cfg;
    ring.updated_at = Utc::now().to_rfc3339();
    save_working_ring(paths, &ring)?;
    Ok(ring)
}

/// Push a slot into the persisted working memory ring with automatic lowest-attention spillover
/// eviction and secret redaction.
pub fn push_slot(paths: &StorePaths, req: PushSlotRequest) -> Result<PushSlotResult> {
    push_slot_scoped(paths, req, None)
}

/// Push a slot into the persisted working memory ring with fail-closed guest scope isolation.
pub fn push_slot_scoped(
    paths: &StorePaths,
    req: PushSlotRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<PushSlotResult> {
    let _guard = acquire_working_ring_lock(paths)?;
    let mut ring = load_working_ring(paths)?;
    let result = ring.push_slot_scoped_at(req, allowed_scopes, Utc::now())?;
    save_working_ring(paths, &ring)?;
    Ok(result)
}

/// Touch (reheat) a slot in the persisted working memory ring, incrementing its access count
/// and refreshing its recency timestamp.
pub fn touch_slot(
    paths: &StorePaths,
    slot_id: &str,
    salience_boost: Option<f64>,
) -> Result<Option<WorkingSlot>> {
    touch_slot_scoped(paths, slot_id, salience_boost, None)
}

/// Scoped variant of [`touch_slot`] enforcing fail-closed scope authorization.
pub fn touch_slot_scoped(
    paths: &StorePaths,
    slot_id: &str,
    salience_boost: Option<f64>,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<WorkingSlot>> {
    let _guard = acquire_working_ring_lock(paths)?;
    let mut ring = load_working_ring(paths)?;
    let updated = ring.touch_slot_at(slot_id, salience_boost, allowed_scopes, Utc::now())?;
    if updated.is_some() {
        save_working_ring(paths, &ring)?;
    }
    Ok(updated)
}

/// Toggle pin protection on a persisted working-memory slot with fail-closed scope authorization.
pub fn set_pin_scoped(
    paths: &StorePaths,
    slot_id: &str,
    pinned: bool,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<WorkingSlot>> {
    let target = slot_id.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let effective_scopes = crate::brain::tokens::narrow_scopes(None, allowed_scopes)?;
    let _guard = acquire_working_ring_lock(paths)?;
    let mut ring = load_working_ring(paths)?;
    let Some(slot) = ring.slots.iter_mut().find(|s| s.id == target) else {
        return Ok(None);
    };
    if let Some(scopes) = effective_scopes.as_deref() {
        if !scopes
            .iter()
            .any(|allowed| slot.scope.eq_ignore_ascii_case(allowed))
        {
            bail!(
                "forbidden scope: slot {:?} belongs to scope {:?}",
                target,
                slot.scope
            );
        }
    }
    slot.pinned = pinned;
    slot.last_accessed_at = Utc::now().to_rfc3339();
    let cloned = slot.clone();
    ring.updated_at = Utc::now().to_rfc3339();
    save_working_ring(paths, &ring)?;
    Ok(Some(cloned))
}

/// Compute a scoped instant context snapshot from the persisted working memory ring.
pub fn snapshot_context_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    agent_id: Option<&str>,
    max_tokens: Option<usize>,
    allowed_scopes: Option<&[String]>,
) -> Result<WorkingContextSnapshot> {
    let ring = load_working_ring(paths)?;
    ring.snapshot_context_scoped_at(scope, agent_id, max_tokens, allowed_scopes, Utc::now())
}

/// Compute cognitive-load pressure metrics for the persisted working memory ring (scoped).
pub fn working_load_report_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<WorkingLoadReport> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(scope, allowed_scopes)?;
    let ring = load_working_ring(paths)?;
    let visible: Vec<WorkingSlot> = ring
        .slots
        .into_iter()
        .filter(|slot| {
            effective_scopes.as_deref().is_none_or(|scopes| {
                scopes
                    .iter()
                    .any(|allowed| slot.scope.eq_ignore_ascii_case(allowed))
            })
        })
        .collect();
    Ok(compute_load_report(&visible, &ring.config))
}

// ============================================================================
// Internal Scoring, Eviction, Validation & Storage Helpers
// ============================================================================

fn compute_attention_components(
    slot: &WorkingSlot,
    now: DateTime<Utc>,
    half_life_secs: f64,
) -> (f64, f64) {
    let salience = slot.salience.clamp(0.0, 1.0);
    let last_dt = parse_timestamp(&slot.last_accessed_at)
        .or_else(|| parse_timestamp(&slot.created_at))
        .unwrap_or(now);
    let elapsed_secs = (now - last_dt).num_seconds().max(0) as f64;

    // Ebbinghaus stability expands logarithmically with repeated access reinforcement.
    let access_ln = (1.0 + slot.access_count as f64).ln();
    let stability_secs = half_life_secs.max(1.0) * (1.0 + 0.5 * access_ln);
    let recency_retention = (-elapsed_secs * std::f64::consts::LN_2 / stability_secs)
        .exp()
        .clamp(0.0, 1.0);
    let reinforcement = (access_ln / (1.0 + access_ln)).clamp(0.0, 1.0);

    let base = (0.50 * salience + 0.35 * recency_retention + 0.15 * reinforcement).clamp(0.0, 1.0);
    let pinned_tier = if slot.pinned { 1.0 } else { 0.0 };

    let score = ((base + pinned_tier) * 10_000.0).round() / 10_000.0;
    let retention_rounded = (recency_retention * 10_000.0).round() / 10_000.0;
    (score, retention_rounded)
}

fn select_eviction_victim(
    slots: &[WorkingSlot],
    protected_id: &str,
    now: DateTime<Utc>,
    half_life_secs: f64,
) -> Option<(usize, f64)> {
    let mut best: Option<(usize, f64, &WorkingSlot)> = None;

    for (idx, slot) in slots.iter().enumerate() {
        if slot.pinned || slot.id == protected_id {
            continue;
        }
        let score = compute_attention_score(slot, now, half_life_secs);
        let is_lower = match best {
            None => true,
            Some((_, best_score, best_slot)) => compare_eviction_priority(
                score,
                slot,
                best_score,
                best_slot,
            ) == Ordering::Less,
        };
        if is_lower {
            best = Some((idx, score, slot));
        }
    }

    best.map(|(idx, score, _)| (idx, score))
}

fn compare_eviction_priority(
    score_a: f64,
    slot_a: &WorkingSlot,
    score_b: f64,
    slot_b: &WorkingSlot,
) -> Ordering {
    score_a
        .total_cmp(&score_b)
        .then_with(|| match (
            parse_timestamp(&slot_a.last_accessed_at),
            parse_timestamp(&slot_b.last_accessed_at),
        ) {
            (Some(ta), Some(tb)) => ta.cmp(&tb),
            _ => slot_a.last_accessed_at.cmp(&slot_b.last_accessed_at),
        })
        .then_with(|| slot_a.access_count.cmp(&slot_b.access_count))
        .then_with(|| slot_a.id.cmp(&slot_b.id))
}

fn compare_scored_slots_desc(a: &ScoredWorkingSlot, b: &ScoredWorkingSlot) -> Ordering {
    b.slot
        .pinned
        .cmp(&a.slot.pinned)
        .then_with(|| b.attention_score.total_cmp(&a.attention_score))
        .then_with(|| match (
            parse_timestamp(&b.slot.last_accessed_at),
            parse_timestamp(&a.slot.last_accessed_at),
        ) {
            (Some(tb), Some(ta)) => tb.cmp(&ta),
            _ => b.slot.last_accessed_at.cmp(&a.slot.last_accessed_at),
        })
        .then_with(|| a.slot.id.cmp(&b.slot.id))
}

fn compute_load_report(slots: &[WorkingSlot], config: &WorkingRingConfig) -> WorkingLoadReport {
    let used_slots = slots.len();
    let capacity = config.capacity.max(1);
    let used_tokens = total_tokens(slots);
    let token_budget = config.token_budget.max(1);
    let pinned_slots = slots.iter().filter(|s| s.pinned).count();
    let pinned_tokens: usize = slots
        .iter()
        .filter(|s| s.pinned)
        .map(|s| s.token_estimate)
        .sum();

    let slot_ratio = used_slots as f64 / capacity as f64;
    let token_ratio = used_tokens as f64 / token_budget as f64;
    let raw_pressure = slot_ratio.max(token_ratio);
    let pressure_ratio = (raw_pressure * 10_000.0).round() / 10_000.0;
    let overloaded = pressure_ratio >= config.overload_threshold
        || used_slots > capacity
        || used_tokens > token_budget;

    let diagnostic_en = if overloaded {
        format!(
            "OVERLOADED: {used_slots}/{capacity} slots, {used_tokens}/{token_budget} tokens (pressure {:.1}%, {pinned_slots} pinned).",
            pressure_ratio * 100.0
        )
    } else {
        format!(
            "Nominal: {used_slots}/{capacity} slots, {used_tokens}/{token_budget} tokens (pressure {:.1}%, {pinned_slots} pinned).",
            pressure_ratio * 100.0
        )
    };
    let diagnostic_th = if overloaded {
        format!(
            "ภาระงานเกินเกณฑ์: ใช้ {used_slots}/{capacity} ช่อง, {used_tokens}/{token_budget} โทเค็น (แรงกด {:.1}%, ปักหมุด {pinned_slots} ช่อง)",
            pressure_ratio * 100.0
        )
    } else {
        format!(
            "ปกติ: ใช้ {used_slots}/{capacity} ช่อง, {used_tokens}/{token_budget} โทเค็น (แรงกด {:.1}%, ปักหมุด {pinned_slots} ช่อง)",
            pressure_ratio * 100.0
        )
    };

    WorkingLoadReport {
        used_slots,
        capacity,
        used_tokens,
        token_budget,
        pressure_ratio,
        overloaded,
        pinned_slots,
        pinned_tokens,
        diagnostic_en,
        diagnostic_th,
    }
}

fn total_tokens(slots: &[WorkingSlot]) -> usize {
    slots.iter().map(|s| s.token_estimate).sum()
}

fn resolve_write_scope(
    requested: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<String> {
    let trimmed = requested.map(str::trim).filter(|s| !s.is_empty());
    match allowed_scopes {
        None => {
            let scope = trimmed.unwrap_or(DEFAULT_SCOPE);
            let validated = crate::brain::tokens::narrow_scopes(Some(scope), None)?
                .and_then(|mut v| v.pop())
                .unwrap_or_else(|| DEFAULT_SCOPE.to_string());
            Ok(validated)
        }
        Some(allowed) => {
            let narrowed = crate::brain::tokens::narrow_scopes(trimmed, Some(allowed))?
                .ok_or_else(|| anyhow!("forbidden scope: guest token has no allowed scopes"))?;
            narrowed
                .into_iter()
                .next()
                .ok_or_else(|| anyhow!("forbidden scope: guest token has no allowed scopes"))
        }
    }
}

fn validate_agent_id(raw: Option<&str>) -> Result<String> {
    let value = raw
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .unwrap_or(DEFAULT_AGENT);
    if value.chars().any(char::is_control) {
        bail!("agent_id must not contain control characters");
    }
    Ok(truncate_chars(&crate::redact::redact(value), 128))
}

fn validate_and_redact_content(raw: &str) -> Result<String> {
    if raw.contains('\0') {
        bail!("working slot content must not contain NUL bytes");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("working slot content must not be empty");
    }
    let bounded = truncate_utf8_bytes(trimmed, MAX_SLOT_CONTENT_BYTES);
    Ok(crate::redact::redact(bounded))
}

fn sanitize_tags(tags: &[String]) -> Vec<String> {
    tags.iter()
        .map(|t| crate::redact::redact(t.trim()))
        .filter(|t| !t.is_empty())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .take(MAX_SLOT_TAGS)
        .collect()
}

fn redact_slot_defensive(mut slot: WorkingSlot) -> WorkingSlot {
    slot.content = crate::redact::redact(&slot.content);
    slot.agent_id = crate::redact::redact(&slot.agent_id);
    slot.tags = slot.tags.iter().map(|t| crate::redact::redact(t)).collect();
    slot
}

fn generate_slot_id(
    existing: &[WorkingSlot],
    scope: &str,
    agent_id: &str,
    content: &str,
    now_str: &str,
) -> String {
    for salt in 0u64..1024 {
        let mut hasher = Sha256::new();
        hasher.update(scope.to_ascii_lowercase().as_bytes());
        hasher.update(b"\x1f");
        hasher.update(agent_id.to_ascii_lowercase().as_bytes());
        hasher.update(b"\x1f");
        hasher.update(now_str.as_bytes());
        hasher.update(b"\x1f");
        hasher.update(content.as_bytes());
        hasher.update(b"\x1f");
        hasher.update(salt.to_le_bytes());
        let hex_digest = hex::encode(hasher.finalize());
        let candidate = format!("ws-{}", &hex_digest[..12]);
        if !existing.iter().any(|s| s.id == candidate) {
            return candidate;
        }
    }
    let fallback = Uuid::new_v4().simple().to_string();
    format!("ws-{}", &fallback[..12])
}

fn parse_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    DateTime::parse_from_rfc3339(raw.trim())
        .ok()
        .map(|dt| dt.with_timezone(&Utc))
}

fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    &s[..end]
}

fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("failed to inspect {}", path.display()))?;
    if !meta.is_file() {
        bail!("path is not a regular file: {}", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "working ring file {} exceeds maximum size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let mut buf = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(0));
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        bail!(
            "working ring file {} exceeds maximum size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    Ok(buf)
}

fn acquire_working_ring_lock(paths: &StorePaths) -> Result<WorkingRingWriteGuard> {
    let in_process = WORKING_RING_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    paths.ensure_dirs()?;
    let lock_path = paths.brain.join(WORKING_RING_LOCK_FILE_NAME);
    let deadline = Instant::now() + StdDuration::from_millis(WORKING_RING_LOCK_TIMEOUT_MS);

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "{}:{}", std::process::id(), Uuid::new_v4());
                return Ok(WorkingRingWriteGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if let Ok(meta) = std::fs::metadata(&lock_path) {
                    if let Ok(modified) = meta.modified() {
                        if SystemTime::now()
                            .duration_since(modified)
                            .unwrap_or_default()
                            >= StdDuration::from_secs(WORKING_RING_LOCK_STALE_SECS)
                        {
                            let _ = std::fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                }
                if Instant::now() >= deadline {
                    bail!(
                        "timed out waiting for working ring lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(WORKING_RING_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire working ring lock {}", lock_path.display())
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::Duration;
    use tempfile::tempdir;

    #[test]
    fn attention_score_combines_salience_ebbinghaus_decay_reinforcement_and_pin() {
        let t0 = DateTime::parse_from_rfc3339("2026-06-01T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let t_later = t0 + Duration::minutes(60);

        let fresh = WorkingSlot {
            id: "ws-fresh".into(),
            agent_id: "claude".into(),
            scope: "alpha".into(),
            content: "Active task".into(),
            salience: 0.8,
            pinned: false,
            access_count: 1,
            created_at: t0.to_rfc3339(),
            last_accessed_at: t0.to_rfc3339(),
            token_estimate: 5,
            tags: Vec::new(),
        };

        let mut reinforced = fresh.clone();
        reinforced.access_count = 10;

        let mut pinned = fresh.clone();
        pinned.salience = 0.1;
        pinned.pinned = true;

        let score_fresh_now = compute_attention_score(&fresh, t0, 1800.0);
        let score_fresh_later = compute_attention_score(&fresh, t_later, 1800.0);
        let score_reinforced_later = compute_attention_score(&reinforced, t_later, 1800.0);
        let score_pinned_later = compute_attention_score(&pinned, t_later, 1800.0);

        assert!(score_fresh_now > score_fresh_later);
        assert!(score_reinforced_later > score_fresh_later);
        assert!(score_pinned_later > score_fresh_now);
        assert!(score_pinned_later >= 1.0);
    }

    #[test]
    fn evicts_lowest_attention_non_pinned_slot_on_capacity_spillover() {
        let t0 = DateTime::parse_from_rfc3339("2026-06-01T12:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let mut ring = WorkingRing::with_config(WorkingRingConfig {
            capacity: 3,
            token_budget: 2_048,
            half_life_secs: 1_800.0,
            overload_threshold: 0.85,
        });

        ring.push_slot_at(
            PushSlotRequest {
                id: Some("pin-low".into()),
                scope: Some("proj".into()),
                content: "Pinned critical invariant".into(),
                salience: 0.05,
                pinned: true,
                ..Default::default()
            },
            t0,
        )
        .unwrap();

        ring.push_slot_at(
            PushSlotRequest {
                id: Some("low-unpinned".into()),
                scope: Some("proj".into()),
                content: "Transient note".into(),
                salience: 0.10,
                pinned: false,
                ..Default::default()
            },
            t0 + Duration::seconds(1),
        )
        .unwrap();

        ring.push_slot_at(
            PushSlotRequest {
                id: Some("high-unpinned".into()),
                scope: Some("proj".into()),
                content: "Important debugging state".into(),
                salience: 0.90,
                pinned: false,
                ..Default::default()
            },
            t0 + Duration::seconds(2),
        )
        .unwrap();

        let pushed = ring
            .push_slot_at(
                PushSlotRequest {
                    id: Some("new-slot".into()),
                    scope: Some("proj".into()),
                    content: "Newest active step".into(),
                    salience: 0.70,
                    pinned: false,
                    ..Default::default()
                },
                t0 + Duration::seconds(3),
            )
            .unwrap();

        assert_eq!(pushed.evicted.len(), 1);
        assert_eq!(pushed.evicted[0].slot.id, "low-unpinned");
        assert_eq!(pushed.evicted[0].reason, EvictionReason::SlotCapacityExceeded);
        assert!(ring.slots.iter().any(|s| s.id == "pin-low"));
        assert!(ring.slots.iter().any(|s| s.id == "high-unpinned"));
        assert!(ring.slots.iter().any(|s| s.id == "new-slot"));
    }

    #[test]
    fn touch_reheats_slot_and_protects_it_from_eviction() {
        let t0 = DateTime::parse_from_rfc3339("2026-06-01T10:00:00Z")
            .unwrap()
            .with_timezone(&Utc);
        let mut ring = WorkingRing::with_config(WorkingRingConfig {
            capacity: 2,
            token_budget: 2_048,
            half_life_secs: 600.0,
            overload_threshold: 0.85,
        });

        ring.push_slot_at(
            PushSlotRequest {
                id: Some("slot-a".into()),
                scope: Some("alpha".into()),
                content: "Older note A".into(),
                salience: 0.4,
                ..Default::default()
            },
            t0,
        )
        .unwrap();

        ring.push_slot_at(
            PushSlotRequest {
                id: Some("slot-b".into()),
                scope: Some("alpha".into()),
                content: "Slightly newer note B".into(),
                salience: 0.45,
                ..Default::default()
            },
            t0 + Duration::minutes(5),
        )
        .unwrap();

        // Reheat slot-a much later so it outranks stale slot-b.
        let t_reheat = t0 + Duration::minutes(40);
        let touched = ring
            .touch_slot_at("slot-a", Some(0.2), None, t_reheat)
            .unwrap()
            .unwrap();
        assert_eq!(touched.access_count, 2);

        let res = ring
            .push_slot_at(
                PushSlotRequest {
                    id: Some("slot-c".into()),
                    scope: Some("alpha".into()),
                    content: "Incoming note C".into(),
                    salience: 0.6,
                    ..Default::default()
                },
                t_reheat + Duration::seconds(1),
            )
            .unwrap();

        assert_eq!(res.evicted.len(), 1);
        assert_eq!(res.evicted[0].slot.id, "slot-b");
        assert!(ring.slots.iter().any(|s| s.id == "slot-a"));
    }

    #[test]
    fn persisted_ring_enforces_scope_isolation_and_secret_redaction() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let pushed = push_slot(
            &paths,
            PushSlotRequest {
                id: Some("sec-1".into()),
                agent_id: Some("claude".into()),
                scope: Some("alpha".into()),
                content: concat!(
                    "Token is ghp",
                    "_1234567890abcdefghijklmnopqrstuvwxyz for alpha deploy"
                )
                .into(),
                salience: 0.85,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!pushed.slot.content.contains("ghp_"));
        assert!(pushed.slot.content.contains("[REDACTED]"));

        push_slot(
            &paths,
            PushSlotRequest {
                id: Some("beta-1".into()),
                agent_id: Some("codex".into()),
                scope: Some("beta".into()),
                content: "Secret beta work".into(),
                salience: 0.9,
                ..Default::default()
            },
        )
        .unwrap();

        let alpha_scope = vec!["alpha".to_string()];
        let snap = snapshot_context_scoped(&paths, None, None, None, Some(&alpha_scope)).unwrap();
        assert_eq!(snap.slots.len(), 1);
        assert_eq!(snap.slots[0].slot.id, "sec-1");
        assert!(!snap.rendered_context.contains("beta"));

        // Forbidden explicit scope fails closed.
        assert!(snapshot_context_scoped(&paths, Some("beta"), None, None, Some(&alpha_scope)).is_err());
        // Empty guest allowlist fails closed.
        assert!(snapshot_context_scoped(&paths, None, None, None, Some(&[])).is_err());
        // Cross-scope touch fails closed.
        assert!(touch_slot_scoped(&paths, "beta-1", Some(0.1), Some(&alpha_scope)).is_err());
    }
}
