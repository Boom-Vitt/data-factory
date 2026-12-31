//! Phase 55: Hierarchical Goal Decomposition DAG & Progress Tracker
//! (`<store>/brain/goal_dag.json`).
//!
//! Pure-Rust deterministic goal graph engine supporting:
//! 1. **Persisted Hierarchical Goal DAG:** Goals with explicit `depends_on` edges, optional
//!    `parent_id` hierarchy, positive weights, `resource_keys`, agent claims, and scope isolation.
//! 2. **Strict Cycle Rejection (Kahn + Deterministic DFS):** Rejects self-loops, multi-hop
//!    dependency cycles, and parent-hierarchy cycles before mutating persisted state.
//! 3. **Topological Execution Wave Planner (`compute_execution_waves`):** Groups ready,
//!    non-overlapping goals (respecting dependencies, resource overlap, and active agent
//!    exclusivity) into deterministic parallel execution waves.
//! 4. **Critical-Path Calculator (`compute_critical_path`):** Longest weighted path through the
//!    DAG with remaining-work tracking and active bottleneck identification.
//! 5. **Weighted Progress Rollup (`compute_progress_summary`):** Bilingual EN+TH progress metrics
//!    with deterministic status counters.
//! 6. **Safe Non-Overlapping Goal Claiming (`claim_goal`):** Rejects duplicate claims across
//!    agents, enforces dependency readiness, checks resource conflicts, redacts secrets, and
//!    enforces fail-closed scope isolation.

use crate::brain::tokens::narrow_scopes;
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{anyhow, bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, VecDeque};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use uuid::Uuid;

const GOAL_DAG_FILE_NAME: &str = "goal_dag.json";
const GOAL_DAG_LOCK_FILE_NAME: &str = "goal_dag.lock";
const GOAL_DAG_SCHEMA_VERSION: u32 = 1;
const GOAL_DAG_LOCK_RETRY_MS: u64 = 10;
const GOAL_DAG_LOCK_TIMEOUT_MS: u64 = 5_000;
const GOAL_DAG_LOCK_STALE_SECS: u64 = 30;
const MAX_GOAL_DAG_FILE_BYTES: u64 = 16 * 1024 * 1024;

const DEFAULT_SCOPE: &str = "default";
const DEFAULT_GOAL_WEIGHT: f64 = 1.0;
const MAX_GOAL_WEIGHT: f64 = 1_000_000.0;
const MAX_GOALS: usize = 4_096;
const MAX_ID_CHARS: usize = 128;
const MAX_SCOPE_CHARS: usize = 128;
const MAX_TITLE_CHARS: usize = 240;
const MAX_DESCRIPTION_BYTES: usize = 16 * 1024;
const MAX_DEPS_PER_GOAL: usize = 128;
const MAX_RESOURCE_KEYS_PER_GOAL: usize = 64;
const MAX_RESOURCE_KEY_CHARS: usize = 260;
const MAX_TAGS_PER_GOAL: usize = 32;
const MAX_TAG_CHARS: usize = 128;

static GOAL_DAG_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct GoalDagWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for GoalDagWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

// ============================================================================
// Data Models
// ============================================================================

/// Lifecycle status of a node in the hierarchical goal DAG.
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum GoalStatus {
    #[default]
    Pending,
    Ready,
    InProgress,
    Blocked,
    Completed,
    Failed,
    Skipped,
}

impl GoalStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Pending => "pending",
            Self::Ready => "ready",
            Self::InProgress => "in_progress",
            Self::Blocked => "blocked",
            Self::Completed => "completed",
            Self::Failed => "failed",
            Self::Skipped => "skipped",
        }
    }

    pub fn is_terminal(&self) -> bool {
        matches!(self, Self::Completed | Self::Failed | Self::Skipped)
    }

    /// Returns `true` when this goal's completion satisfies downstream `depends_on` edges.
    pub fn satisfies_dependents(&self) -> bool {
        matches!(self, Self::Completed | Self::Skipped)
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "ready" => Self::Ready,
            "in_progress" | "active" | "running" | "claimed" => Self::InProgress,
            "blocked" | "stuck" => Self::Blocked,
            "completed" | "done" | "finished" => Self::Completed,
            "failed" | "error" => Self::Failed,
            "skipped" | "bypassed" | "cancelled" | "canceled" => Self::Skipped,
            _ => Self::Pending,
        }
    }
}

/// Persisted node in `<store>/brain/goal_dag.json`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GoalNode {
    pub id: String,
    pub title: String,
    #[serde(default)]
    pub description: String,
    pub scope: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    pub status: GoalStatus,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub assigned_agent: Option<String>,
    pub weight: f64,
    #[serde(default)]
    pub progress: f64,
    #[serde(default)]
    pub resource_keys: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub completion_note: Option<String>,
    pub created_at: String,
    pub updated_at: String,
}

/// Request payload for inserting or updating a goal node in the DAG.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GoalCreateRequest {
    #[serde(default)]
    pub id: Option<String>,
    pub title: String,
    #[serde(default)]
    pub description: Option<String>,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub parent_id: Option<String>,
    #[serde(default)]
    pub depends_on: Vec<String>,
    #[serde(default)]
    pub weight: Option<f64>,
    #[serde(default)]
    pub resource_keys: Vec<String>,
    #[serde(default)]
    pub tags: Vec<String>,
}

/// A deterministic batch of ready, non-overlapping goals that can execute in parallel.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct ExecutionWave {
    pub wave_index: usize,
    pub goal_ids: Vec<String>,
}

/// Critical-path analysis result over the goal DAG.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct CriticalPathResult {
    pub path_goal_ids: Vec<String>,
    pub total_weight: f64,
    pub remaining_weight: f64,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub bottleneck_goal_id: Option<String>,
}

/// Weighted progress rollup with deterministic counters and bilingual EN+TH summaries.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GoalProgressSummary {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub scope: Option<String>,
    pub total_goals: usize,
    pub counts_by_status: BTreeMap<String, usize>,
    pub total_weight: f64,
    pub completed_weight: f64,
    pub effective_progress_weight: f64,
    pub completion_ratio: f64,
    pub weighted_progress_ratio: f64,
    pub ready_goal_ids: Vec<String>,
    pub blocked_goal_ids: Vec<String>,
    pub in_progress_goal_ids: Vec<String>,
    pub summary_en: String,
    pub summary_th: String,
}

/// Result returned when completing a goal, including downstream goals newly unlocked to `Ready`.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct GoalCompletionResult {
    pub completed_goal: GoalNode,
    pub newly_ready_goal_ids: Vec<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct GoalDagStore {
    version: u32,
    #[serde(default)]
    goals: BTreeMap<String, GoalNode>,
}

impl Default for GoalDagStore {
    fn default() -> Self {
        Self {
            version: GOAL_DAG_SCHEMA_VERSION,
            goals: BTreeMap::new(),
        }
    }
}

// ============================================================================
// Storage Path & Pure Graph Algorithms
// ============================================================================

/// Canonical JSON storage path for the persisted goal DAG (`<store>/brain/goal_dag.json`).
pub fn goal_dag_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(GOAL_DAG_FILE_NAME)
}

/// Deterministic cycle detector over `depends_on` edges using Kahn's algorithm followed by
/// sorted-order DFS to extract a concrete canonical cycle path (`[a, b, ..., a]`).
///
/// Returns `None` when the dependency graph is strictly acyclic.
pub fn detect_dependency_cycle(nodes: &BTreeMap<String, GoalNode>) -> Option<Vec<String>> {
    // Immediate self-dependency check in deterministic sorted key order.
    for (id, node) in nodes {
        if node.depends_on.iter().any(|dep| dep == id) {
            return Some(vec![id.clone(), id.clone()]);
        }
    }

    // Kahn's topological pass over edges present in `nodes` (dep -> node).
    let mut in_degree: BTreeMap<&str, usize> = BTreeMap::new();
    let mut dependents: BTreeMap<&str, Vec<&str>> = BTreeMap::new();
    for id in nodes.keys() {
        in_degree.insert(id.as_str(), 0);
        dependents.insert(id.as_str(), Vec::new());
    }

    for (id, node) in nodes {
        let mut unique_deps: BTreeSet<&str> = BTreeSet::new();
        for dep in &node.depends_on {
            if nodes.contains_key(dep.as_str()) && unique_deps.insert(dep.as_str()) {
                if let Some(deg) = in_degree.get_mut(id.as_str()) {
                    *deg += 1;
                }
                if let Some(children) = dependents.get_mut(dep.as_str()) {
                    children.push(id.as_str());
                }
            }
        }
    }

    let mut queue: VecDeque<&str> = in_degree
        .iter()
        .filter(|(_, deg)| **deg == 0)
        .map(|(id, _)| *id)
        .collect();
    let mut visited_count = 0usize;

    while let Some(curr) = queue.pop_front() {
        visited_count += 1;
        if let Some(next_ids) = dependents.get(curr) {
            for &nxt in next_ids {
                if let Some(deg) = in_degree.get_mut(nxt) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        queue.push_back(nxt);
                    }
                }
            }
        }
    }

    if visited_count == nodes.len() {
        return None;
    }

    // Deterministic DFS to produce the exact cycle witness.
    // State: 0 = unvisited, 1 = visiting (on stack), 2 = fully explored.
    let mut state: BTreeMap<&str, u8> = BTreeMap::new();
    let mut stack: Vec<&str> = Vec::new();

    fn dfs<'a>(
        curr: &'a str,
        nodes: &'a BTreeMap<String, GoalNode>,
        state: &mut BTreeMap<&'a str, u8>,
        stack: &mut Vec<&'a str>,
    ) -> Option<Vec<String>> {
        state.insert(curr, 1);
        stack.push(curr);

        if let Some(node) = nodes.get(curr) {
            let mut sorted_deps: Vec<&str> = node
                .depends_on
                .iter()
                .map(String::as_str)
                .filter(|d| nodes.contains_key(*d))
                .collect();
            sorted_deps.sort();
            sorted_deps.dedup();

            for dep in sorted_deps {
                match state.get(dep).copied().unwrap_or(0) {
                    1 => {
                        if let Some(pos) = stack.iter().position(|x| *x == dep) {
                            let mut cycle: Vec<String> =
                                stack[pos..].iter().map(|s| (*s).to_string()).collect();
                            cycle.push(dep.to_string());
                            return Some(cycle);
                        }
                    }
                    0 => {
                        if let Some(cycle) = dfs(dep, nodes, state, stack) {
                            return Some(cycle);
                        }
                    }
                    _ => {}
                }
            }
        }

        stack.pop();
        state.insert(curr, 2);
        None
    }

    for id in nodes.keys() {
        if state.get(id.as_str()).copied().unwrap_or(0) == 0 {
            if let Some(cycle) = dfs(id.as_str(), nodes, &mut state, &mut stack) {
                return Some(cycle);
            }
        }
    }

    // Fallback if cycle exists across remaining non-zero in-degree nodes.
    let remaining: Vec<String> = in_degree
        .into_iter()
        .filter(|(_, deg)| *deg > 0)
        .map(|(id, _)| id.to_string())
        .collect();
    Some(remaining)
}

/// Deterministic cycle detector over `parent_id` hierarchy links.
pub fn detect_parent_cycle(nodes: &BTreeMap<String, GoalNode>) -> Option<Vec<String>> {
    for id in nodes.keys() {
        let mut chain: Vec<String> = Vec::new();
        let mut seen: BTreeSet<&str> = BTreeSet::new();
        let mut curr = id.as_str();
        while seen.insert(curr) {
            chain.push(curr.to_string());
            let Some(node) = nodes.get(curr) else {
                break;
            };
            let Some(parent) = node.parent_id.as_deref() else {
                break;
            };
            if parent == curr {
                chain.push(parent.to_string());
                return Some(chain);
            }
            if seen.contains(parent) {
                if let Some(pos) = chain.iter().position(|x| x == parent) {
                    let mut cycle = chain[pos..].to_vec();
                    cycle.push(parent.to_string());
                    return Some(cycle);
                }
                chain.push(parent.to_string());
                return Some(chain);
            }
            curr = parent;
        }
    }
    None
}

/// Validate that both dependency edges (`depends_on`) and hierarchy links (`parent_id`)
/// are strictly acyclic.
pub fn validate_acyclic(nodes: &BTreeMap<String, GoalNode>) -> Result<()> {
    if let Some(cycle) = detect_dependency_cycle(nodes) {
        bail!(
            "cyclic goal dependency detected: {}",
            cycle.join(" -> ")
        );
    }
    if let Some(cycle) = detect_parent_cycle(nodes) {
        bail!(
            "cyclic goal parent hierarchy detected: {}",
            cycle.join(" -> ")
        );
    }
    Ok(())
}

/// Deterministic topological execution wave planner grouping ready, non-overlapping goals
/// into parallel waves.
///
/// - Rejects cyclic graphs before planning.
/// - When `include_completed` is `false`, already satisfied (`Completed`/`Skipped`) goals
///   are omitted from output waves and treated as already-satisfied prerequisites; `Failed`
///   goals and goals transitively dependent on a `Failed` goal are excluded from runnable waves.
/// - Within each wave, goals are sorted deterministically by `goal_id`, and any two goals with
///   overlapping `resource_keys` or the exact same explicit `assigned_agent` are separated into
///   consecutive waves so parallel agents never conflict.
pub fn compute_execution_waves(
    nodes: &BTreeMap<String, GoalNode>,
    include_completed: bool,
) -> Result<Vec<ExecutionWave>> {
    validate_acyclic(nodes)?;

    // Determine which goals are transitively poisoned by a Failed dependency when planning remaining work.
    let failed_poisoned = if include_completed {
        BTreeSet::new()
    } else {
        compute_failed_poisoned_set(nodes)
    };

    let mut schedulable: BTreeSet<String> = BTreeSet::new();
    for (id, node) in nodes {
        if !include_completed
            && (node.status.satisfies_dependents() || failed_poisoned.contains(id))
        {
            continue;
        }
        // Only schedule nodes whose unresolved dependencies exist inside `nodes` (or are satisfied).
        let has_missing_dep = node.depends_on.iter().any(|dep| !nodes.contains_key(dep));
        if has_missing_dep {
            continue;
        }
        schedulable.insert(id.clone());
    }

    if schedulable.is_empty() {
        return Ok(Vec::new());
    }

    let mut remaining_deps: BTreeMap<String, BTreeSet<String>> = BTreeMap::new();
    for id in &schedulable {
        let mut deps = BTreeSet::new();
        if let Some(node) = nodes.get(id) {
            for dep in &node.depends_on {
                if schedulable.contains(dep) {
                    deps.insert(dep.clone());
                }
            }
        }
        remaining_deps.insert(id.clone(), deps);
    }

    let mut waves: Vec<ExecutionWave> = Vec::new();
    let mut wave_index = 0usize;

    while !remaining_deps.is_empty() {
        let ready_candidates: Vec<String> = remaining_deps
            .iter()
            .filter(|(_, deps)| deps.is_empty())
            .map(|(id, _)| id.clone())
            .collect();

        if ready_candidates.is_empty() {
            bail!("unable to advance execution wave planner: unresolved cycle or missing dependency");
        }

        let mut selected: Vec<String> = Vec::new();
        let mut selected_resources: Vec<String> = Vec::new();
        let mut selected_agents: BTreeSet<String> = BTreeSet::new();

        for cand_id in ready_candidates {
            let Some(node) = nodes.get(&cand_id) else {
                continue;
            };
            let resource_conflict = node.resource_keys.iter().any(|rk| {
                selected_resources
                    .iter()
                    .any(|existing| resource_keys_overlap(rk, existing))
            });
            let agent_conflict = node
                .assigned_agent
                .as_deref()
                .map(str::to_ascii_lowercase)
                .is_some_and(|ag| selected_agents.contains(&ag));

            if resource_conflict || agent_conflict {
                continue;
            }

            selected_resources.extend(node.resource_keys.iter().cloned());
            if let Some(ag) = node.assigned_agent.as_deref() {
                selected_agents.insert(ag.to_ascii_lowercase());
            }
            selected.push(cand_id);
        }

        // Progress guarantee: if somehow all candidates conflicted (should never happen because
        // the first ready candidate has no prior wave selections), pick the first deterministically.
        if selected.is_empty() {
            if let Some((first_id, _)) = remaining_deps.iter().find(|(_, deps)| deps.is_empty()) {
                selected.push(first_id.clone());
            }
        }

        for done_id in &selected {
            remaining_deps.remove(done_id);
        }
        for deps in remaining_deps.values_mut() {
            for done_id in &selected {
                deps.remove(done_id);
            }
        }

        waves.push(ExecutionWave {
            wave_index,
            goal_ids: selected,
        });
        wave_index += 1;
    }

    Ok(waves)
}

/// Deterministic critical-path calculator (longest weighted dependency chain) across the DAG.
///
/// Computes both full `total_weight` and `remaining_weight` along the critical path, and
/// identifies the first unsatisfied `bottleneck_goal_id` on that path.
pub fn compute_critical_path(nodes: &BTreeMap<String, GoalNode>) -> Result<CriticalPathResult> {
    validate_acyclic(nodes)?;

    if nodes.is_empty() {
        return Ok(CriticalPathResult {
            path_goal_ids: Vec::new(),
            total_weight: 0.0,
            remaining_weight: 0.0,
            bottleneck_goal_id: None,
        });
    }

    let topo = deterministic_topological_order(nodes)?;
    let mut dist: BTreeMap<String, f64> = BTreeMap::new();
    let mut pred: BTreeMap<String, Option<String>> = BTreeMap::new();

    for id in &topo {
        let Some(node) = nodes.get(id) else {
            continue;
        };
        let w = sanitize_weight_value(node.weight);

        let mut best_prev: Option<String> = None;
        let mut best_prev_dist: f64 = 0.0;

        let mut sorted_deps: Vec<&str> = node
            .depends_on
            .iter()
            .map(String::as_str)
            .filter(|d| dist.contains_key(*d))
            .collect();
        sorted_deps.sort();
        sorted_deps.dedup();

        for dep in sorted_deps {
            let dep_dist = dist.get(dep).copied().unwrap_or(0.0);
            let better = match best_prev.as_deref() {
                None => true,
                Some(cur_best) => match dep_dist.partial_cmp(&best_prev_dist) {
                    Some(Ordering::Greater) => true,
                    Some(Ordering::Equal) => dep < cur_best,
                    _ => false,
                },
            };
            if better {
                best_prev = Some(dep.to_string());
                best_prev_dist = dep_dist;
            }
        }

        dist.insert(id.clone(), best_prev_dist + w);
        pred.insert(id.clone(), best_prev);
    }

    let mut end_node: Option<String> = None;
    let mut max_dist: f64 = -1.0;
    for (id, &d) in &dist {
        let better = match end_node.as_deref() {
            None => true,
            Some(cur) => match d.partial_cmp(&max_dist) {
                Some(Ordering::Greater) => true,
                Some(Ordering::Equal) => id.as_str() < cur,
                _ => false,
            },
        };
        if better {
            end_node = Some(id.clone());
            max_dist = d;
        }
    }

    let mut path: Vec<String> = Vec::new();
    let mut cursor = end_node;
    while let Some(curr) = cursor {
        path.push(curr.clone());
        cursor = pred.get(&curr).cloned().flatten();
    }
    path.reverse();

    let mut total_weight = 0.0;
    let mut remaining_weight = 0.0;
    let mut bottleneck_goal_id: Option<String> = None;

    for gid in &path {
        if let Some(node) = nodes.get(gid) {
            let w = sanitize_weight_value(node.weight);
            total_weight += w;
            let rem = remaining_node_weight(node);
            remaining_weight += rem;
            if bottleneck_goal_id.is_none() && !node.status.satisfies_dependents() {
                bottleneck_goal_id = Some(gid.clone());
            }
        }
    }

    Ok(CriticalPathResult {
        path_goal_ids: path,
        total_weight: round_score(total_weight),
        remaining_weight: round_score(remaining_weight),
        bottleneck_goal_id,
    })
}

/// Weighted progress rollup over a deterministic map of goals with bilingual EN+TH summary text.
pub fn compute_progress_summary(
    nodes: &BTreeMap<String, GoalNode>,
    scope: Option<&str>,
) -> GoalProgressSummary {
    let mut counts_by_status: BTreeMap<String, usize> = BTreeMap::new();
    for status in [
        GoalStatus::Pending,
        GoalStatus::Ready,
        GoalStatus::InProgress,
        GoalStatus::Blocked,
        GoalStatus::Completed,
        GoalStatus::Failed,
        GoalStatus::Skipped,
    ] {
        counts_by_status.insert(status.as_str().to_string(), 0);
    }

    let mut total_weight = 0.0;
    let mut completed_weight = 0.0;
    let mut effective_progress_weight = 0.0;
    let mut ready_goal_ids = Vec::new();
    let mut blocked_goal_ids = Vec::new();
    let mut in_progress_goal_ids = Vec::new();

    for (id, node) in nodes {
        let entry = counts_by_status
            .entry(node.status.as_str().to_string())
            .or_insert(0);
        *entry += 1;

        let w = sanitize_weight_value(node.weight);
        total_weight += w;

        match node.status {
            GoalStatus::Completed | GoalStatus::Skipped => {
                completed_weight += w;
                effective_progress_weight += w;
            }
            GoalStatus::InProgress => {
                let frac = clamp_progress(node.progress);
                effective_progress_weight += w * frac;
                in_progress_goal_ids.push(id.clone());
            }
            GoalStatus::Ready => {
                ready_goal_ids.push(id.clone());
            }
            GoalStatus::Blocked | GoalStatus::Failed => {
                blocked_goal_ids.push(id.clone());
            }
            GoalStatus::Pending => {}
        }
    }

    let completion_ratio = if total_weight > 0.0 {
        (completed_weight / total_weight).clamp(0.0, 1.0)
    } else {
        0.0
    };
    let weighted_progress_ratio = if total_weight > 0.0 {
        (effective_progress_weight / total_weight).clamp(0.0, 1.0)
    } else {
        0.0
    };

    let completed_count = counts_by_status.get("completed").copied().unwrap_or(0)
        + counts_by_status.get("skipped").copied().unwrap_or(0);
    let pct_complete = completion_ratio * 100.0;
    let pct_weighted = weighted_progress_ratio * 100.0;
    let scope_label = scope.unwrap_or("all");

    let summary_en = format!(
        "Goal DAG [scope={scope_label}]: {completed_count}/{} goals done ({pct_complete:.1}% completed weight, {pct_weighted:.1}% effective weighted progress); {} in_progress, {} ready, {} blocked/failed.",
        nodes.len(),
        in_progress_goal_ids.len(),
        ready_goal_ids.len(),
        blocked_goal_ids.len()
    );
    let summary_th = format!(
        "แผนเป้าหมาย DAG [ขอบเขต={scope_label}]: เสร็จแล้ว {completed_count}/{} เป้าหมาย ({pct_complete:.1}% ตามน้ำหนักที่เสร็จสมบูรณ์, {pct_weighted:.1}% ความคืบหน้าถ่วงน้ำหนักรวม); กำลังทำ {} งาน, พร้อมเริ่ม {} งาน, ติดขัด/ล้มเหลว {} งาน",
        nodes.len(),
        in_progress_goal_ids.len(),
        ready_goal_ids.len(),
        blocked_goal_ids.len()
    );

    GoalProgressSummary {
        scope: scope.map(ToString::to_string),
        total_goals: nodes.len(),
        counts_by_status,
        total_weight: round_score(total_weight),
        completed_weight: round_score(completed_weight),
        effective_progress_weight: round_score(effective_progress_weight),
        completion_ratio: round_score(completion_ratio),
        weighted_progress_ratio: round_score(weighted_progress_ratio),
        ready_goal_ids,
        blocked_goal_ids,
        in_progress_goal_ids,
        summary_en,
        summary_th,
    }
}

// ============================================================================
// Persisted Store-Backed APIs (Fail-Closed Scoped + Secret-Redacted)
// ============================================================================

/// Add or update a goal node in `<store>/brain/goal_dag.json`.
///
/// Rejects cyclic `depends_on` or `parent_id` edges deterministically BEFORE mutating persisted
/// state, enforces fail-closed scope isolation, and redacts secrets from all text fields.
pub fn add_goal(
    paths: &StorePaths,
    req: GoalCreateRequest,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let batch = add_goals_batch(paths, vec![req], allowed_scopes)?;
    batch
        .into_iter()
        .next()
        .ok_or_else(|| anyhow!("failed to insert goal node"))
}

/// Atomically add or update multiple goal nodes in one transaction.
///
/// Validates the entire resulting DAG for cycles, cross-scope references, and capacity bounds
/// BEFORE writing to disk — if any check fails, the store remains completely untouched.
pub fn add_goals_batch(
    paths: &StorePaths,
    reqs: Vec<GoalCreateRequest>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<GoalNode>> {
    if reqs.is_empty() {
        return Ok(Vec::new());
    }

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let mut candidate = store.goals.clone();
    let now_str = Utc::now().to_rfc3339();
    let mut inserted_ids = Vec::with_capacity(reqs.len());

    for req in reqs {
        let scope = validate_scope(req.scope.as_deref())?;
        ensure_scope_allowed(&scope, allowed_scopes)?;

        let id = match req.id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(explicit) => validate_required_ident(explicit, "goal.id")?,
            None => generate_unique_goal_id(&candidate),
        };

        if let Some(existing) = candidate.get(&id) {
            ensure_scope_allowed(&existing.scope, allowed_scopes)?;
            if !existing.scope.eq_ignore_ascii_case(&scope) {
                bail!(
                    "goal '{}' already exists in scope '{}' and cannot be overwritten from scope '{}'",
                    id,
                    existing.scope,
                    scope
                );
            }
        } else if candidate.len() >= MAX_GOALS {
            bail!("goal DAG capacity ceiling ({MAX_GOALS} goals) reached");
        }

        let title = truncate_chars(
            &validate_and_redact_text(&req.title, "goal.title", MAX_TITLE_CHARS * 4)?,
            MAX_TITLE_CHARS,
        );
        let description = match req.description.as_deref() {
            Some(raw) if !raw.trim().is_empty() => {
                validate_and_redact_text(raw, "goal.description", MAX_DESCRIPTION_BYTES)?
            }
            _ => String::new(),
        };
        let parent_id = match req.parent_id.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
            Some(raw) => Some(validate_required_ident(raw, "goal.parent_id")?),
            None => None,
        };
        let depends_on = validate_depends_on(&req.depends_on)?;
        let weight = validate_weight(req.weight)?;
        let resource_keys = validate_resource_keys(&req.resource_keys)?;
        let tags = validate_tags(&req.tags)?;

        // Enforce scope isolation across referenced parent and dependency goals.
        if let Some(pid) = parent_id.as_deref() {
            if let Some(parent) = candidate.get(pid) {
                if !parent.scope.eq_ignore_ascii_case(&scope) {
                    bail!(
                        "forbidden cross-scope parent reference: goal '{}' (scope '{}') cannot reference parent '{}' (scope '{}')",
                        id,
                        scope,
                        pid,
                        parent.scope
                    );
                }
            }
        }
        for dep_id in &depends_on {
            if let Some(dep) = candidate.get(dep_id) {
                if !dep.scope.eq_ignore_ascii_case(&scope) {
                    bail!(
                        "forbidden cross-scope dependency: goal '{}' (scope '{}') cannot depend on '{}' (scope '{}')",
                        id,
                        scope,
                        dep_id,
                        dep.scope
                    );
                }
            }
        }

        let prev = candidate.get(&id).cloned();
        let node = GoalNode {
            id: id.clone(),
            title,
            description,
            scope,
            parent_id,
            depends_on,
            status: prev.as_ref().map(|g| g.status).unwrap_or(GoalStatus::Pending),
            assigned_agent: prev.as_ref().and_then(|g| g.assigned_agent.clone()),
            weight,
            progress: prev.as_ref().map(|g| g.progress).unwrap_or(0.0),
            resource_keys,
            tags,
            completion_note: prev.as_ref().and_then(|g| g.completion_note.clone()),
            created_at: prev
                .as_ref()
                .map(|g| g.created_at.clone())
                .unwrap_or_else(|| now_str.clone()),
            updated_at: now_str.clone(),
        };

        candidate.insert(id.clone(), node);
        inserted_ids.push(id);
    }

    // Strict cycle detection BEFORE mutating persisted store.
    validate_acyclic(&candidate)?;
    refresh_derived_statuses(&mut candidate, &now_str);

    store.goals = candidate;
    save_store(paths, &store)?;

    let mut out = Vec::with_capacity(inserted_ids.len());
    for id in inserted_ids {
        if let Some(g) = store.goals.get(&id) {
            out.push(g.clone());
        }
    }
    Ok(out)
}

/// Add a dependency edge (`goal_id` depends on `depends_on_id`), rejecting cycles or
/// cross-scope edges deterministically before mutating persisted state.
pub fn add_dependency(
    paths: &StorePaths,
    goal_id: &str,
    depends_on_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let target_id = validate_required_ident(goal_id, "goal_id")?;
    let dep_id = validate_required_ident(depends_on_id, "depends_on_id")?;

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;

    let target_scope = store
        .goals
        .get(&target_id)
        .ok_or_else(|| anyhow!("goal '{target_id}' not found"))?
        .scope
        .clone();
    ensure_scope_allowed(&target_scope, allowed_scopes)?;

    let dep_scope = store
        .goals
        .get(&dep_id)
        .ok_or_else(|| anyhow!("dependency goal '{dep_id}' not found"))?
        .scope
        .clone();
    ensure_scope_allowed(&dep_scope, allowed_scopes)?;

    if !target_scope.eq_ignore_ascii_case(&dep_scope) {
        bail!(
            "forbidden cross-scope dependency: '{}' (scope '{}') cannot depend on '{}' (scope '{}')",
            target_id,
            target_scope,
            dep_id,
            dep_scope
        );
    }

    let mut candidate = store.goals.clone();
    let now_str = Utc::now().to_rfc3339();
    if let Some(goal) = candidate.get_mut(&target_id) {
        if !goal.depends_on.iter().any(|d| d == &dep_id) {
            if goal.depends_on.len() >= MAX_DEPS_PER_GOAL {
                bail!("goal '{target_id}' exceeds maximum of {MAX_DEPS_PER_GOAL} dependencies");
            }
            goal.depends_on.push(dep_id);
            goal.depends_on.sort();
            goal.depends_on.dedup();
            goal.updated_at = now_str.clone();
        }
    }

    validate_acyclic(&candidate)?;
    refresh_derived_statuses(&mut candidate, &now_str);

    store.goals = candidate;
    save_store(paths, &store)?;

    store
        .goals
        .get(&target_id)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{target_id}' missing after update"))
}

/// Safely claim a ready goal for `agent_id`, enforcing:
/// - Fail-closed scope isolation
/// - Dependency satisfaction (`Ready` status)
/// - Strict duplicate-claim rejection when another active agent already owns the goal
/// - Resource-key overlap conflict rejection against other active `InProgress` goals in the scope
pub fn claim_goal(
    paths: &StorePaths,
    agent_id: &str,
    goal_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let clean_agent = validate_required_ident(agent_id, "agent_id")?;
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let now_str = Utc::now().to_rfc3339();
    refresh_derived_statuses(&mut store.goals, &now_str);

    let target = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' not found"))?;
    ensure_scope_allowed(&target.scope, allowed_scopes)?;

    if target.status.is_terminal() {
        bail!(
            "cannot claim goal '{clean_goal}': goal is already in terminal status '{}'",
            target.status.as_str()
        );
    }

    // Strict duplicate-claim rejection across agents.
    if let Some(current_owner) = target.assigned_agent.as_deref() {
        if !current_owner.eq_ignore_ascii_case(&clean_agent) {
            bail!(
                "duplicate claim rejected: goal '{clean_goal}' is already claimed by active agent '{current_owner}'"
            );
        }
        if target.status == GoalStatus::InProgress {
            return Ok(target);
        }
    }

    if target.status != GoalStatus::Ready {
        let unsatisfied: Vec<String> = target
            .depends_on
            .iter()
            .filter(|dep_id| {
                store
                    .goals
                    .get(*dep_id)
                    .is_none_or(|d| !d.status.satisfies_dependents())
            })
            .cloned()
            .collect();
        bail!(
            "cannot claim goal '{clean_goal}': status is '{}' (unsatisfied dependencies: {:?})",
            target.status.as_str(),
            unsatisfied
        );
    }

    // Non-overlapping resource claim guard against other live InProgress goals in the same scope.
    if !target.resource_keys.is_empty() {
        for peer in store.goals.values() {
            if peer.id == target.id
                || peer.status != GoalStatus::InProgress
                || !peer.scope.eq_ignore_ascii_case(&target.scope)
            {
                continue;
            }
            let same_agent = peer
                .assigned_agent
                .as_deref()
                .is_some_and(|a| a.eq_ignore_ascii_case(&clean_agent));
            if same_agent {
                continue;
            }
            for rk in &target.resource_keys {
                if let Some(peer_rk) = peer
                    .resource_keys
                    .iter()
                    .find(|prk| resource_keys_overlap(rk, prk))
                {
                    let peer_owner = peer.assigned_agent.as_deref().unwrap_or("unknown");
                    bail!(
                        "resource overlap conflict: goal '{clean_goal}' resource '{rk}' overlaps active goal '{}' ('{peer_rk}') claimed by agent '{peer_owner}'",
                        peer.id
                    );
                }
            }
        }
    }

    if let Some(goal) = store.goals.get_mut(&clean_goal) {
        goal.assigned_agent = Some(clean_agent);
        goal.status = GoalStatus::InProgress;
        goal.updated_at = now_str;
    }

    save_store(paths, &store)?;
    store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' missing after claim"))
}

/// Release an `InProgress` goal claim back to `Ready` (only permitted for the claiming agent).
pub fn release_goal(
    paths: &StorePaths,
    agent_id: &str,
    goal_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let clean_agent = validate_required_ident(agent_id, "agent_id")?;
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let now_str = Utc::now().to_rfc3339();

    let target = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' not found"))?;
    ensure_scope_allowed(&target.scope, allowed_scopes)?;

    if target.status.is_terminal() {
        bail!(
            "cannot release goal '{clean_goal}': already terminal ('{}')",
            target.status.as_str()
        );
    }

    if let Some(owner) = target.assigned_agent.as_deref() {
        if !owner.eq_ignore_ascii_case(&clean_agent) {
            bail!(
                "cannot release goal '{clean_goal}': owned by agent '{owner}', not '{clean_agent}'"
            );
        }
    }

    if let Some(goal) = store.goals.get_mut(&clean_goal) {
        goal.assigned_agent = None;
        goal.status = GoalStatus::Pending;
        goal.updated_at = now_str.clone();
    }
    refresh_derived_statuses(&mut store.goals, &now_str);
    save_store(paths, &store)?;

    store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' missing after release"))
}

/// Update fractional progress (`0.0..=1.0`) for an active `InProgress` goal owned by `agent_id`.
pub fn update_goal_progress(
    paths: &StorePaths,
    agent_id: &str,
    goal_id: &str,
    progress: f64,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let clean_agent = validate_required_ident(agent_id, "agent_id")?;
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;
    if !progress.is_finite() || !(0.0..=1.0).contains(&progress) {
        bail!("goal progress must be finite and within 0.0..=1.0, got {progress}");
    }

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let now_str = Utc::now().to_rfc3339();

    let target = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' not found"))?;
    ensure_scope_allowed(&target.scope, allowed_scopes)?;

    if target.status != GoalStatus::InProgress {
        bail!(
            "cannot update progress for goal '{clean_goal}': status is '{}' (expected 'in_progress')",
            target.status.as_str()
        );
    }
    if let Some(owner) = target.assigned_agent.as_deref() {
        if !owner.eq_ignore_ascii_case(&clean_agent) {
            bail!(
                "cannot update progress for goal '{clean_goal}': owned by agent '{owner}', not '{clean_agent}'"
            );
        }
    }

    if let Some(goal) = store.goals.get_mut(&clean_goal) {
        goal.progress = round_score(progress);
        goal.updated_at = now_str;
    }
    save_store(paths, &store)?;

    store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' missing after progress update"))
}

/// Mark a goal as `Completed`, redact its completion note, unlock newly ready downstream goals,
/// and persist atomically.
pub fn complete_goal(
    paths: &StorePaths,
    agent_id: &str,
    goal_id: &str,
    completion_note: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalCompletionResult> {
    let clean_agent = validate_required_ident(agent_id, "agent_id")?;
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;
    let clean_note = match completion_note {
        Some(raw) if !raw.trim().is_empty() => Some(validate_and_redact_text(
            raw,
            "completion_note",
            MAX_DESCRIPTION_BYTES,
        )?),
        _ => None,
    };

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let now_str = Utc::now().to_rfc3339();
    refresh_derived_statuses(&mut store.goals, &now_str);

    let target = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' not found"))?;
    ensure_scope_allowed(&target.scope, allowed_scopes)?;

    if let Some(owner) = target.assigned_agent.as_deref() {
        if !owner.eq_ignore_ascii_case(&clean_agent) && target.status == GoalStatus::InProgress {
            bail!(
                "cannot complete goal '{clean_goal}': claimed by agent '{owner}', not '{clean_agent}'"
            );
        }
    }

    let previously_ready: BTreeSet<String> = store
        .goals
        .iter()
        .filter(|(_, g)| g.status == GoalStatus::Ready)
        .map(|(id, _)| id.clone())
        .collect();

    if let Some(goal) = store.goals.get_mut(&clean_goal) {
        goal.status = GoalStatus::Completed;
        goal.progress = 1.0;
        goal.assigned_agent = Some(clean_agent);
        if clean_note.is_some() {
            goal.completion_note = clean_note;
        }
        goal.updated_at = now_str.clone();
    }

    refresh_derived_statuses(&mut store.goals, &now_str);
    let newly_ready_goal_ids: Vec<String> = store
        .goals
        .iter()
        .filter(|(id, g)| g.status == GoalStatus::Ready && !previously_ready.contains(*id))
        .map(|(id, _)| id.clone())
        .collect();

    save_store(paths, &store)?;

    let completed_goal = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' missing after completion"))?;

    Ok(GoalCompletionResult {
        completed_goal,
        newly_ready_goal_ids,
    })
}

/// Mark a goal as `Failed` (with secret-redacted reason) and propagate `Blocked` to dependent
/// non-terminal goals.
pub fn fail_goal(
    paths: &StorePaths,
    agent_id: &str,
    goal_id: &str,
    reason: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let clean_agent = validate_required_ident(agent_id, "agent_id")?;
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;
    let clean_reason = match reason {
        Some(raw) if !raw.trim().is_empty() => Some(validate_and_redact_text(
            raw,
            "reason",
            MAX_DESCRIPTION_BYTES,
        )?),
        _ => None,
    };

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let now_str = Utc::now().to_rfc3339();

    let target = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' not found"))?;
    ensure_scope_allowed(&target.scope, allowed_scopes)?;

    if let Some(owner) = target.assigned_agent.as_deref() {
        if !owner.eq_ignore_ascii_case(&clean_agent) && target.status == GoalStatus::InProgress {
            bail!(
                "cannot fail goal '{clean_goal}': claimed by agent '{owner}', not '{clean_agent}'"
            );
        }
    }

    if let Some(goal) = store.goals.get_mut(&clean_goal) {
        goal.status = GoalStatus::Failed;
        goal.assigned_agent = Some(clean_agent);
        if clean_reason.is_some() {
            goal.completion_note = clean_reason;
        }
        goal.updated_at = now_str.clone();
    }

    refresh_derived_statuses(&mut store.goals, &now_str);
    save_store(paths, &store)?;

    store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' missing after fail update"))
}

/// Mark a goal as `Skipped` (unblocking dependents that treat `Skipped` as satisfied).
pub fn skip_goal(
    paths: &StorePaths,
    goal_id: &str,
    reason: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalNode> {
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;
    let clean_reason = match reason {
        Some(raw) if !raw.trim().is_empty() => Some(validate_and_redact_text(
            raw,
            "reason",
            MAX_DESCRIPTION_BYTES,
        )?),
        _ => None,
    };

    let _guard = acquire_goal_dag_lock(paths)?;
    let mut store = load_store(paths)?;
    let now_str = Utc::now().to_rfc3339();

    let target = store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' not found"))?;
    ensure_scope_allowed(&target.scope, allowed_scopes)?;

    if let Some(goal) = store.goals.get_mut(&clean_goal) {
        goal.status = GoalStatus::Skipped;
        goal.assigned_agent = None;
        goal.progress = 1.0;
        if clean_reason.is_some() {
            goal.completion_note = clean_reason;
        }
        goal.updated_at = now_str.clone();
    }

    refresh_derived_statuses(&mut store.goals, &now_str);
    save_store(paths, &store)?;

    store
        .goals
        .get(&clean_goal)
        .cloned()
        .ok_or_else(|| anyhow!("goal '{clean_goal}' missing after skip update"))
}

/// Read-only scoped listing of goals in deterministic sorted ID order.
pub fn list_goals_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<GoalNode>> {
    let nodes = load_scoped_nodes(paths, scope, allowed_scopes)?;
    Ok(nodes.into_values().collect())
}

/// Read-only fail-closed scoped lookup of a single goal node.
pub fn get_goal_scoped(
    paths: &StorePaths,
    goal_id: &str,
    allowed_scopes: Option<&[String]>,
) -> Result<Option<GoalNode>> {
    let clean_goal = validate_required_ident(goal_id, "goal_id")?;
    let store = load_store(paths)?;
    let Some(goal) = store.goals.get(&clean_goal) else {
        return Ok(None);
    };
    ensure_scope_allowed(&goal.scope, allowed_scopes)?;
    Ok(Some(goal.clone()))
}

/// Store-backed scoped execution wave planner.
pub fn plan_execution_waves_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
    include_completed: bool,
) -> Result<Vec<ExecutionWave>> {
    let nodes = load_scoped_nodes(paths, scope, allowed_scopes)?;
    compute_execution_waves(&nodes, include_completed)
}

/// Store-backed scoped critical-path calculation.
pub fn compute_critical_path_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<CriticalPathResult> {
    let nodes = load_scoped_nodes(paths, scope, allowed_scopes)?;
    compute_critical_path(&nodes)
}

/// Store-backed scoped weighted progress rollup.
pub fn compute_progress_summary_scoped(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<GoalProgressSummary> {
    let nodes = load_scoped_nodes(paths, scope, allowed_scopes)?;
    Ok(compute_progress_summary(&nodes, scope))
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn load_scoped_nodes(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<BTreeMap<String, GoalNode>> {
    let effective_scopes = narrow_scopes(scope, allowed_scopes)?;
    let store = load_store(paths)?;
    let filtered = store
        .goals
        .into_iter()
        .filter(|(_, g)| {
            effective_scopes
                .as_deref()
                .is_none_or(|allowed| allowed.iter().any(|s| g.scope.eq_ignore_ascii_case(s)))
        })
        .collect();
    Ok(filtered)
}

fn deterministic_topological_order(nodes: &BTreeMap<String, GoalNode>) -> Result<Vec<String>> {
    let mut in_degree: BTreeMap<String, usize> = BTreeMap::new();
    let mut children: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for id in nodes.keys() {
        in_degree.insert(id.clone(), 0);
        children.insert(id.clone(), Vec::new());
    }

    for (id, node) in nodes {
        let mut unique_deps = BTreeSet::new();
        for dep in &node.depends_on {
            if nodes.contains_key(dep) && unique_deps.insert(dep.as_str()) {
                if let Some(deg) = in_degree.get_mut(id) {
                    *deg += 1;
                }
                if let Some(ch) = children.get_mut(dep) {
                    ch.push(id.clone());
                }
            }
        }
    }

    let mut ready: BTreeSet<String> = in_degree
        .iter()
        .filter(|(_, deg)| **deg == 0)
        .map(|(id, _)| id.clone())
        .collect();

    let mut order = Vec::with_capacity(nodes.len());
    while let Some(curr) = ready.pop_first() {
        order.push(curr.clone());
        if let Some(ch) = children.get(&curr) {
            for next_id in ch {
                if let Some(deg) = in_degree.get_mut(next_id) {
                    *deg = deg.saturating_sub(1);
                    if *deg == 0 {
                        ready.insert(next_id.clone());
                    }
                }
            }
        }
    }

    if order.len() != nodes.len() {
        bail!("cannot compute topological order: graph contains a cycle");
    }
    Ok(order)
}

fn compute_failed_poisoned_set(nodes: &BTreeMap<String, GoalNode>) -> BTreeSet<String> {
    let mut poisoned: BTreeSet<String> = nodes
        .iter()
        .filter(|(_, g)| g.status == GoalStatus::Failed)
        .map(|(id, _)| id.clone())
        .collect();

    let mut changed = true;
    while changed {
        changed = false;
        for (id, node) in nodes {
            if poisoned.contains(id) {
                continue;
            }
            if node.depends_on.iter().any(|dep| poisoned.contains(dep)) {
                poisoned.insert(id.clone());
                changed = true;
            }
        }
    }
    poisoned
}

fn refresh_derived_statuses(nodes: &mut BTreeMap<String, GoalNode>, now_str: &str) {
    let poisoned = compute_failed_poisoned_set(nodes);
    let snapshot_statuses: BTreeMap<String, GoalStatus> = nodes
        .iter()
        .map(|(id, g)| (id.clone(), g.status))
        .collect();

    for (id, node) in nodes.iter_mut() {
        if node.status.is_terminal() || node.status == GoalStatus::InProgress {
            continue;
        }
        let next_status = if poisoned.contains(id) {
            GoalStatus::Blocked
        } else {
            let all_deps_satisfied = node.depends_on.iter().all(|dep_id| {
                snapshot_statuses
                    .get(dep_id)
                    .is_some_and(GoalStatus::satisfies_dependents)
            });
            if all_deps_satisfied {
                GoalStatus::Ready
            } else {
                GoalStatus::Pending
            }
        };

        if node.status != next_status {
            node.status = next_status;
            node.updated_at = now_str.to_string();
        }
    }
}

fn remaining_node_weight(node: &GoalNode) -> f64 {
    let w = sanitize_weight_value(node.weight);
    match node.status {
        GoalStatus::Completed | GoalStatus::Skipped => 0.0,
        GoalStatus::InProgress => w * (1.0 - clamp_progress(node.progress)),
        _ => w,
    }
}

fn sanitize_weight_value(weight: f64) -> f64 {
    if weight.is_finite() && weight > 0.0 {
        weight.min(MAX_GOAL_WEIGHT)
    } else {
        DEFAULT_GOAL_WEIGHT
    }
}

fn clamp_progress(progress: f64) -> f64 {
    if progress.is_finite() {
        progress.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn round_score(val: f64) -> f64 {
    if !val.is_finite() {
        return 0.0;
    }
    (val * 10_000.0).round() / 10_000.0
}

fn resource_keys_overlap(a: &str, b: &str) -> bool {
    let na = normalize_resource_key(a);
    let nb = normalize_resource_key(b);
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

fn normalize_resource_key(raw: &str) -> String {
    raw.trim()
        .replace('\\', "/")
        .trim_start_matches("./")
        .trim_end_matches('/')
        .to_ascii_lowercase()
}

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
    Ok(redact_secrets(s).0)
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
    Ok(redact_secrets(s).0)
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
    Ok(redact_secrets(trimmed).0)
}

fn validate_weight(weight: Option<f64>) -> Result<f64> {
    let w = weight.unwrap_or(DEFAULT_GOAL_WEIGHT);
    if !w.is_finite() || w <= 0.0 || w > MAX_GOAL_WEIGHT {
        bail!("goal weight must be finite and within (0.0, {MAX_GOAL_WEIGHT}], got {w}");
    }
    Ok(round_score(w))
}

fn validate_depends_on(deps: &[String]) -> Result<Vec<String>> {
    if deps.len() > MAX_DEPS_PER_GOAL {
        bail!("depends_on exceeds maximum of {MAX_DEPS_PER_GOAL} entries");
    }
    let mut set = BTreeSet::new();
    for raw in deps {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let valid = validate_required_ident(trimmed, "depends_on entry")?;
        set.insert(valid);
    }
    Ok(set.into_iter().collect())
}

fn validate_resource_keys(keys: &[String]) -> Result<Vec<String>> {
    if keys.len() > MAX_RESOURCE_KEYS_PER_GOAL {
        bail!("resource_keys exceeds maximum of {MAX_RESOURCE_KEYS_PER_GOAL} entries");
    }
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in keys {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains('\0') {
            bail!("resource_keys entry must not contain NUL bytes");
        }
        if trimmed.chars().count() > MAX_RESOURCE_KEY_CHARS {
            bail!(
                "resource_keys entry exceeds maximum length of {MAX_RESOURCE_KEY_CHARS} characters"
            );
        }
        let redacted = redact_secrets(trimmed).0;
        if seen.insert(redacted.to_ascii_lowercase()) {
            out.push(redacted);
        }
    }
    out.sort();
    Ok(out)
}

fn validate_tags(tags: &[String]) -> Result<Vec<String>> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();
    for raw in tags.iter().take(MAX_TAGS_PER_GOAL) {
        if raw.contains('\0') {
            bail!("tags must not contain NUL bytes");
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        let cleaned = truncate_chars(&redact_secrets(trimmed).0, MAX_TAG_CHARS);
        if seen.insert(cleaned.to_ascii_lowercase()) {
            out.push(cleaned);
        }
    }
    out.sort();
    Ok(out)
}

fn generate_unique_goal_id(existing: &BTreeMap<String, GoalNode>) -> String {
    for _ in 0..8 {
        let hex = Uuid::new_v4().simple().to_string();
        let candidate = format!("goal-{}", &hex[..12]);
        if !existing.contains_key(&candidate) {
            return candidate;
        }
    }
    format!("goal-{}", Uuid::new_v4().simple())
}

fn acquire_goal_dag_lock(paths: &StorePaths) -> Result<GoalDagWriteGuard> {
    let in_process = GOAL_DAG_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);

    std::fs::create_dir_all(&paths.brain)
        .with_context(|| format!("failed to create brain dir {}", paths.brain.display()))?;
    let lock_path = paths.brain.join(GOAL_DAG_LOCK_FILE_NAME);
    let start = Instant::now();

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut f) => {
                let _ = writeln!(f, "pid={}", std::process::id());
                return Ok(GoalDagWriteGuard {
                    lock_file: Some(lock_path),
                    _in_process: in_process,
                });
            }
            Err(err) if err.kind() == ErrorKind::AlreadyExists => {
                if is_lock_stale(&lock_path) {
                    let _ = std::fs::remove_file(&lock_path);
                    continue;
                }
                if start.elapsed() >= StdDuration::from_millis(GOAL_DAG_LOCK_TIMEOUT_MS) {
                    bail!(
                        "timed out waiting for goal DAG lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(GOAL_DAG_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire goal DAG lock {}", lock_path.display())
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
        .map(|age| age.as_secs() >= GOAL_DAG_LOCK_STALE_SECS)
        .unwrap_or(false)
}

fn load_store(paths: &StorePaths) -> Result<GoalDagStore> {
    let path = goal_dag_path(paths);
    if !path.is_file() {
        return Ok(GoalDagStore::default());
    }
    let meta = std::fs::metadata(&path)
        .with_context(|| format!("failed to stat goal DAG store {}", path.display()))?;
    if meta.len() > MAX_GOAL_DAG_FILE_BYTES {
        bail!(
            "goal DAG store {} exceeds safety ceiling of {} bytes",
            path.display(),
            MAX_GOAL_DAG_FILE_BYTES
        );
    }
    let mut raw = String::new();
    File::open(&path)
        .with_context(|| format!("failed to open goal DAG store {}", path.display()))?
        .take(MAX_GOAL_DAG_FILE_BYTES + 1)
        .read_to_string(&mut raw)
        .with_context(|| format!("failed to read goal DAG store {}", path.display()))?;
    if raw.trim().is_empty() {
        return Ok(GoalDagStore::default());
    }
    let store: GoalDagStore = serde_json::from_str(&raw)
        .with_context(|| format!("failed to parse goal DAG store {}", path.display()))?;
    Ok(store)
}

fn save_store(paths: &StorePaths, store: &GoalDagStore) -> Result<()> {
    let path = goal_dag_path(paths);
    let json = serde_json::to_string_pretty(store)
        .context("failed to serialize goal DAG store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to persist goal DAG store {}", path.display()))?;
    Ok(())
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::TempDir;

    fn test_paths() -> (TempDir, StorePaths) {
        let dir = TempDir::new().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().expect("ensure dirs");
        (dir, paths)
    }

    #[test]
    fn unit_cycle_detection_rejects_self_and_multi_hop_cycles() {
        let (_dir, paths) = test_paths();

        // Self cycle rejected immediately before persistence.
        let self_err = add_goal(
            &paths,
            GoalCreateRequest {
                id: Some("g-self".into()),
                title: "Self loop".into(),
                depends_on: vec!["g-self".into()],
                ..Default::default()
            },
            None,
        );
        assert!(self_err.is_err());
        assert!(list_goals_scoped(&paths, None, None).unwrap().is_empty());

        // 3-node cycle rejected deterministically without mutating existing DAG.
        add_goal(
            &paths,
            GoalCreateRequest {
                id: Some("a".into()),
                title: "Goal A".into(),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        add_goal(
            &paths,
            GoalCreateRequest {
                id: Some("b".into()),
                title: "Goal B".into(),
                depends_on: vec!["a".into()],
                ..Default::default()
            },
            None,
        )
        .unwrap();
        add_goal(
            &paths,
            GoalCreateRequest {
                id: Some("c".into()),
                title: "Goal C".into(),
                depends_on: vec!["b".into()],
                ..Default::default()
            },
            None,
        )
        .unwrap();

        let cyc = add_dependency(&paths, "a", "c", None);
        assert!(cyc.is_err());
        let msg = cyc.unwrap_err().to_string();
        assert!(msg.contains("cyclic goal dependency"), "unexpected error: {msg}");

        // State untouched: 'a' still has no dependencies.
        let a = get_goal_scoped(&paths, "a", None).unwrap().unwrap();
        assert!(a.depends_on.is_empty());
        assert_eq!(a.status, GoalStatus::Ready);
    }

    #[test]
    fn unit_wave_planner_separates_dependencies_and_overlapping_resources() {
        let (_dir, paths) = test_paths();

        add_goals_batch(
            &paths,
            vec![
                GoalCreateRequest {
                    id: Some("g1".into()),
                    title: "Edit schema".into(),
                    resource_keys: vec!["src/schema.rs".into()],
                    ..Default::default()
                },
                GoalCreateRequest {
                    id: Some("g2".into()),
                    title: "Edit tokenizer".into(),
                    resource_keys: vec!["src/tokenizer.rs".into()],
                    ..Default::default()
                },
                GoalCreateRequest {
                    id: Some("g3".into()),
                    title: "Also edit schema".into(),
                    resource_keys: vec!["src/schema.rs".into()],
                    ..Default::default()
                },
                GoalCreateRequest {
                    id: Some("g4".into()),
                    title: "Run integration suite".into(),
                    depends_on: vec!["g1".into(), "g2".into(), "g3".into()],
                    ..Default::default()
                },
            ],
            None,
        )
        .unwrap();

        let waves = plan_execution_waves_scoped(&paths, None, None, false).unwrap();
        assert_eq!(waves.len(), 3);
        // Wave 0: g1 + g2 (non-overlapping resources); g3 deferred due to src/schema.rs overlap.
        assert_eq!(waves[0].goal_ids, vec!["g1".to_string(), "g2".to_string()]);
        assert_eq!(waves[1].goal_ids, vec!["g3".to_string()]);
        assert_eq!(waves[2].goal_ids, vec!["g4".to_string()]);
    }

    #[test]
    fn unit_critical_path_and_weighted_rollup_are_deterministic() {
        let (_dir, paths) = test_paths();

        add_goals_batch(
            &paths,
            vec![
                GoalCreateRequest {
                    id: Some("root".into()),
                    title: "Design".into(),
                    weight: Some(2.0),
                    ..Default::default()
                },
                GoalCreateRequest {
                    id: Some("fast".into()),
                    title: "Docs".into(),
                    depends_on: vec!["root".into()],
                    weight: Some(1.0),
                    ..Default::default()
                },
                GoalCreateRequest {
                    id: Some("heavy".into()),
                    title: "Core engine".into(),
                    depends_on: vec!["root".into()],
                    weight: Some(5.0),
                    ..Default::default()
                },
                GoalCreateRequest {
                    id: Some("ship".into()),
                    title: "Release".into(),
                    depends_on: vec!["fast".into(), "heavy".into()],
                    weight: Some(2.0),
                    ..Default::default()
                },
            ],
            None,
        )
        .unwrap();

        let cp = compute_critical_path_scoped(&paths, None, None).unwrap();
        assert_eq!(
            cp.path_goal_ids,
            vec!["root".to_string(), "heavy".to_string(), "ship".to_string()]
        );
        assert!((cp.total_weight - 9.0).abs() < 1e-6);
        assert!((cp.remaining_weight - 9.0).abs() < 1e-6);
        assert_eq!(cp.bottleneck_goal_id.as_deref(), Some("root"));

        claim_goal(&paths, "agent-1", "root", None).unwrap();
        complete_goal(&paths, "agent-1", "root", Some("done"), None).unwrap();

        let cp2 = compute_critical_path_scoped(&paths, None, None).unwrap();
        assert!((cp2.remaining_weight - 7.0).abs() < 1e-6);
        assert_eq!(cp2.bottleneck_goal_id.as_deref(), Some("heavy"));

        claim_goal(&paths, "agent-2", "heavy", None).unwrap();
        update_goal_progress(&paths, "agent-2", "heavy", 0.5, None).unwrap();

        let summary = compute_progress_summary_scoped(&paths, None, None).unwrap();
        // Total weight = 10.0, completed = 2.0, effective = 2.0 + 0.5*5.0 = 4.5
        assert!((summary.total_weight - 10.0).abs() < 1e-6);
        assert!((summary.completed_weight - 2.0).abs() < 1e-6);
        assert!((summary.effective_progress_weight - 4.5).abs() < 1e-6);
        assert!((summary.completion_ratio - 0.2).abs() < 1e-6);
        assert!((summary.weighted_progress_ratio - 0.45).abs() < 1e-6);
        assert!(summary.summary_en.contains("1/4"));
        assert!(summary.summary_th.contains("1/4"));
    }

    #[test]
    fn unit_claim_goal_rejects_duplicate_claims_and_redacts_secrets() {
        let (_dir, paths) = test_paths();
        let secret_desc = concat!("Use key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456");

        let g = add_goal(
            &paths,
            GoalCreateRequest {
                id: Some("g-sec".into()),
                title: "Rotate creds".into(),
                description: Some(secret_desc.into()),
                ..Default::default()
            },
            None,
        )
        .unwrap();
        assert!(!g.description.contains("abcdefghijklmnopqrstuvwxyz"));
        assert!(g.description.contains("[REDACTED]"));

        let claimed = claim_goal(&paths, "agent-alpha", "g-sec", None).unwrap();
        assert_eq!(claimed.assigned_agent.as_deref(), Some("agent-alpha"));
        assert_eq!(claimed.status, GoalStatus::InProgress);

        // Second agent claiming same goal MUST fail.
        let dup = claim_goal(&paths, "agent-beta", "g-sec", None);
        assert!(dup.is_err());
        assert!(dup
            .unwrap_err()
            .to_string()
            .contains("duplicate claim rejected"));

        // Same agent re-claiming is idempotent.
        let again = claim_goal(&paths, "agent-alpha", "g-sec", None).unwrap();
        assert_eq!(again.assigned_agent.as_deref(), Some("agent-alpha"));
    }
}
