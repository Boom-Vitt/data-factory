//! Phase 72: Deterministic Regression & Multi-Agent Evaluation Harness v6.
//!
//! Pure-Rust, zero-LLM evaluation and regression harness scoring PanyaForge's
//! Multi-Agent Workspace + Second Brain capabilities across four concrete
//! dimensions using isolated temporary sandboxes (or caller-injected custom
//! scenarios):
//!
//! 1. **Multi-Agent Ownership & Conflict Detection Accuracy** (`multi_agent_ownership`):
//!    Precision, recall, F1, and tree-integrity across nested agent hierarchies,
//!    exact/prefix/normalized file lease overlaps, disjoint leases, lease release
//!    on completion, cross-scope isolation, and parent-cycle rejection.
//! 2. **Interruptible LIFO Task-Stack & Auto-Pullback Integrity** (`interruptible_task_stack`):
//!    Exact state restoration across 2–3 nested interrupts (checkpoints, open steps,
//!    pinned temp memories, attached subagents, bilingual pullback prompts, LIFO
//!    stack ordering, and manual resume swapping).
//! 3. **Bilingual EN↔TH Topic-Drift & Pullback Accuracy** (`bilingual_topic_drift`):
//!    True-positive tangent detection (EN + TH, explicit & implicit), zero false
//!    positives on EN/TH on-topic and cross-lingual EN↔TH turns, and accurate
//!    return-to-suspended-task pullback signals.
//! 4. **Ephemeral Temp-Memory Isolation, Redaction & Promotion Safety** (`temp_memory_safety`):
//!    `private | subtree | shared` visibility enforcement across multi-branch agent
//!    trees, fail-closed scope isolation, zero secret leaks across write/disk/promotion,
//!    and deterministic promotion to permanent Second Brain memory.

use crate::brain::memory::load_all_memories;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::MemoryKind;
use crate::brain::workspace::{
    check_topic_drift_scoped, checkpoint_task, clear_temp_memories, complete_agent, complete_task,
    get_task_stack_scoped, interrupt_task, promote_temp_memory, read_temp_memories_scoped,
    register_agent, resume_task, start_task, workspace_overview_scoped, workspace_path,
    write_temp_memory, AgentCompleteRequest, AgentRegisterRequest, AgentStatus, DriftLevel,
    DriftRecommendedAction, TaskCheckpointRequest, TaskCompleteRequest, TaskInterruptRequest,
    TaskPriority, TaskResumeRequest, TaskStartRequest, TaskStep, TaskStepStatus,
    TempMemoryClearRequest, TempMemoryKind, TempMemoryPromoteRequest, TempMemoryReadQuery,
    TempMemoryVisibility, TempMemoryWriteRequest, TopicDriftRequest,
};
use crate::config::{atomic_write, StorePaths};
use crate::rag::crosslingual::has_thai_script;
use crate::redact::redact_secrets;
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use uuid::Uuid;

/// Schema version embedded into [`EvalV6Report`] and its deterministic SHA-256 manifest.
pub const EVAL_V6_SCHEMA_VERSION: u32 = 6;
/// Default tolerance for regression comparison (`0.01` = 1 percentage point on `[0.0, 1.0]` metrics).
pub const DEFAULT_REGRESSION_TOLERANCE: f64 = 0.01;
/// Default pass threshold on `[0.0, 1.0]` dimension scores (`0.85` = 85%).
pub const DEFAULT_PASS_THRESHOLD: f64 = 0.85;
/// Default logical scope used when evaluating unrestricted local/master contexts.
pub const DEFAULT_EVAL_V6_SCOPE: &str = "eval_v6";

const LATEST_EVAL_V6_FILE: &str = "latest_eval_v6.json";
const MAX_EVAL_V6_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_CUSTOM_CASES_PER_DIM: usize = 64;

// ============================================================================
// Public Types & Enums
// ============================================================================

/// The 4 concrete capabilities scored by Evaluation Harness v6.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EvalV6Dimension {
    MultiAgentOwnership,
    InterruptibleTaskStack,
    BilingualTopicDrift,
    TempMemorySafety,
}

impl EvalV6Dimension {
    /// Deterministic canonical ordering of all four evaluation dimensions.
    pub fn all() -> [Self; 4] {
        [
            Self::MultiAgentOwnership,
            Self::InterruptibleTaskStack,
            Self::BilingualTopicDrift,
            Self::TempMemorySafety,
        ]
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MultiAgentOwnership => "multi_agent_ownership",
            Self::InterruptibleTaskStack => "interruptible_task_stack",
            Self::BilingualTopicDrift => "bilingual_topic_drift",
            Self::TempMemorySafety => "temp_memory_safety",
        }
    }

    pub fn title_en(&self) -> &'static str {
        match self {
            Self::MultiAgentOwnership => "Multi-Agent Ownership & Conflict Detection",
            Self::InterruptibleTaskStack => "Interruptible LIFO Task-Stack & Auto-Pullback",
            Self::BilingualTopicDrift => "Bilingual EN↔TH Topic-Drift & Pullback",
            Self::TempMemorySafety => "Ephemeral Temp-Memory Isolation, Redaction & Promotion",
        }
    }

    pub fn title_th(&self) -> &'static str {
        match self {
            Self::MultiAgentOwnership => "ความแม่นยำการถือครองไฟล์และตรวจจับการชนกันของหลายเอเจนต์",
            Self::InterruptibleTaskStack => "ความถูกต้องของ LIFO Task-Stack และการดึงงานกลับอัตโนมัติ",
            Self::BilingualTopicDrift => "การตรวจจับการออกนอกเรื่องและการดึงกลับสองภาษา (EN↔TH)",
            Self::TempMemorySafety => "ความปลอดภัย การแยกสิทธิ์ การปกปิดความลับ และการโปรโมตความจำชั่วคราว",
        }
    }
}

/// Letter grade assigned from the `[0.0, 100.0]` composite score.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
pub enum EvalLetterGrade {
    #[serde(rename = "A+")]
    APlus,
    #[serde(rename = "A")]
    A,
    #[serde(rename = "A-")]
    AMinus,
    #[serde(rename = "B+")]
    BPlus,
    #[serde(rename = "B")]
    B,
    #[serde(rename = "B-")]
    BMinus,
    #[serde(rename = "C+")]
    CPlus,
    #[serde(rename = "C")]
    C,
    #[serde(rename = "C-")]
    CMinus,
    #[serde(rename = "D")]
    D,
    #[serde(rename = "F")]
    F,
}

impl EvalLetterGrade {
    /// Deterministically maps a `[0.0, 100.0]` composite score to a letter grade (`A+`..`F`).
    pub fn from_composite_score(score: f64) -> Self {
        let clamped = clamp_percent(score);
        if clamped >= 97.0 {
            Self::APlus
        } else if clamped >= 93.0 {
            Self::A
        } else if clamped >= 90.0 {
            Self::AMinus
        } else if clamped >= 87.0 {
            Self::BPlus
        } else if clamped >= 83.0 {
            Self::B
        } else if clamped >= 80.0 {
            Self::BMinus
        } else if clamped >= 77.0 {
            Self::CPlus
        } else if clamped >= 73.0 {
            Self::C
        } else if clamped >= 70.0 {
            Self::CMinus
        } else if clamped >= 60.0 {
            Self::D
        } else {
            Self::F
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::APlus => "A+",
            Self::A => "A",
            Self::AMinus => "A-",
            Self::BPlus => "B+",
            Self::B => "B",
            Self::BMinus => "B-",
            Self::CPlus => "C+",
            Self::C => "C",
            Self::CMinus => "C-",
            Self::D => "D",
            Self::F => "F",
        }
    }

    pub fn is_passing(&self) -> bool {
        !matches!(self, Self::D | Self::F)
    }
}

/// Convenience function mapping a `[0.0, 100.0]` score to [`EvalLetterGrade`].
pub fn letter_grade_for_score(composite_score: f64) -> EvalLetterGrade {
    EvalLetterGrade::from_composite_score(composite_score)
}

/// Overall verdict of a baseline-vs-candidate regression comparison.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum RegressionVerdict {
    Improved,
    Stable,
    Regressed,
}

impl RegressionVerdict {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Improved => "improved",
            Self::Stable => "stable",
            Self::Regressed => "regressed",
        }
    }
}

// ============================================================================
// Configuration & Custom Injectable Scenario Schemas
// ============================================================================

/// Custom lease-overlap check injected into Dimension 1 (`multi_agent_ownership`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomOwnershipCase {
    pub case_id: String,
    #[serde(default)]
    pub scope: Option<String>,
    pub existing_agent_id: String,
    pub existing_paths: Vec<String>,
    pub candidate_agent_id: String,
    #[serde(default)]
    pub candidate_parent_id: Option<String>,
    pub candidate_paths: Vec<String>,
    pub expect_conflict: bool,
}

/// Custom nested-interrupt scenario injected into Dimension 2 (`interruptible_task_stack`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomTaskStackCase {
    pub case_id: String,
    #[serde(default)]
    pub scope: Option<String>,
    pub main_title: String,
    pub main_goal: String,
    pub main_checkpoint: String,
    pub interrupts: Vec<(String, String)>,
}

/// Custom topic-drift turn injected into Dimension 3 (`bilingual_topic_drift`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomTopicDriftCase {
    pub case_id: String,
    #[serde(default)]
    pub scope: Option<String>,
    pub active_title: String,
    pub active_goal: String,
    #[serde(default)]
    pub suspended_title: Option<String>,
    #[serde(default)]
    pub suspended_goal: Option<String>,
    pub message: String,
    #[serde(default)]
    pub lang: Option<String>,
    pub expect_on_topic: bool,
    pub expect_action: DriftRecommendedAction,
}

/// Custom temp-memory redaction/visibility case injected into Dimension 4 (`temp_memory_safety`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomTempMemoryCase {
    pub case_id: String,
    #[serde(default)]
    pub scope: Option<String>,
    pub owner_agent_id: String,
    pub reader_agent_id: String,
    pub visibility: TempMemoryVisibility,
    pub title: String,
    pub content: String,
    #[serde(default)]
    pub tags: Vec<String>,
    pub expect_visible: bool,
    #[serde(default)]
    pub promote_and_verify: bool,
}

/// Optional collection of custom scenario payloads evaluated alongside (or instead of)
/// built-in v6 scenarios. Every scope is checked fail-closed and every text field is
/// scrubbed through [`redact_secrets`].
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct EvalV6ScenarioPack {
    #[serde(default)]
    pub ownership_cases: Vec<CustomOwnershipCase>,
    #[serde(default)]
    pub task_stack_cases: Vec<CustomTaskStackCase>,
    #[serde(default)]
    pub topic_drift_cases: Vec<CustomTopicDriftCase>,
    #[serde(default)]
    pub temp_memory_cases: Vec<CustomTempMemoryCase>,
}

/// Runtime configuration for [`run_eval_v6_suite`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EvalV6Config {
    pub suite_name: String,
    #[serde(default)]
    pub scope: Option<String>,
    pub pass_threshold: f64,
    #[serde(default)]
    pub save_report: bool,
    #[serde(default)]
    pub custom_scenarios: Option<EvalV6ScenarioPack>,
    #[serde(default)]
    pub replace_builtin_scenarios: bool,
}

impl Default for EvalV6Config {
    fn default() -> Self {
        Self {
            suite_name: "panyaforge-v6-multi-agent-eval".to_string(),
            scope: None,
            pass_threshold: DEFAULT_PASS_THRESHOLD,
            save_report: false,
            custom_scenarios: None,
            replace_builtin_scenarios: false,
        }
    }
}

// ============================================================================
// Evaluation Report & Regression Comparison Models
// ============================================================================

/// Outcome of a single deterministic evaluation case within a dimension.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvalV6CaseResult {
    pub case_id: String,
    pub dimension: EvalV6Dimension,
    pub label_en: String,
    pub label_th: String,
    pub passed: bool,
    pub score: f64,
    pub detail: String,
}

/// Per-dimension score breakdown with standard classification & sub-metric details.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvalV6DimensionReport {
    pub dimension: EvalV6Dimension,
    pub title_en: String,
    pub title_th: String,
    pub score: f64,
    pub precision: f64,
    pub recall: f64,
    pub f1: f64,
    pub false_positive_rate: f64,
    pub passed: bool,
    pub passed_checks: usize,
    pub total_checks: usize,
    pub metrics: BTreeMap<String, f64>,
    pub cases: Vec<EvalV6CaseResult>,
}

/// Complete deterministic Phase 72 v6 Evaluation Report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct EvalV6Report {
    pub schema_version: u32,
    pub suite_name: String,
    pub scope: String,
    pub dimensions: Vec<EvalV6DimensionReport>,
    pub dimension_scores: BTreeMap<String, f64>,
    pub composite_score: f64,
    pub letter_grade: EvalLetterGrade,
    pub overall_passed: bool,
    pub pass_threshold: f64,
    pub total_checks: usize,
    pub passed_checks: usize,
    pub redacted_payload_secrets: usize,
    pub manifest_sha256: String,
    pub evaluated_at: String,
    pub summary_en: String,
    pub summary_th: String,
}

/// Per-dimension regression delta between a baseline and candidate report.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct DimensionRegressionDelta {
    pub dimension: EvalV6Dimension,
    pub baseline_score: f64,
    pub candidate_score: f64,
    pub score_delta: f64,
    pub precision_delta: f64,
    pub recall_delta: f64,
    pub f1_delta: f64,
    pub fpr_delta: f64,
    pub regressed: bool,
    pub improved: bool,
    pub flagged_metrics: Vec<String>,
}

/// Complete regression delta report returned by [`compare_eval_v6_reports`].
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct RegressionDeltaReport {
    pub baseline_manifest_sha256: String,
    pub candidate_manifest_sha256: String,
    pub manifests_identical: bool,
    pub tolerance: f64,
    pub baseline_composite_score: f64,
    pub candidate_composite_score: f64,
    pub composite_delta: f64,
    pub baseline_grade: EvalLetterGrade,
    pub candidate_grade: EvalLetterGrade,
    pub dimension_deltas: Vec<DimensionRegressionDelta>,
    pub flagged_regressions: Vec<String>,
    pub verdict: RegressionVerdict,
    pub regressed: bool,
    pub improved: bool,
    pub summary_en: String,
    pub summary_th: String,
}

// ============================================================================
// Sandbox Guard & Numeric Helpers
// ============================================================================

struct IsolatedSandbox {
    root: PathBuf,
}

impl IsolatedSandbox {
    fn create(parent: Option<&Path>) -> Result<Self> {
        let base = match parent {
            Some(dir) => dir.to_path_buf(),
            None => std::env::temp_dir(),
        };
        let unique = Uuid::new_v4().simple().to_string();
        let root = base.join(format!("panyaforge_eval_v6_{unique}"));
        fs::create_dir_all(&root)
            .with_context(|| format!("failed to create eval v6 sandbox {}", root.display()))?;
        Ok(Self { root })
    }

    fn sub_store(&self, name: &str) -> Result<StorePaths> {
        let sub = self.root.join(name);
        let paths = StorePaths::from_root(sub);
        paths.ensure_dirs()?;
        Ok(paths)
    }
}

impl Drop for IsolatedSandbox {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.root);
    }
}

#[inline]
fn clamp_unit(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let clamped = v.clamp(0.0, 1.0);
    let rounded = (clamped * 1_000_000.0).round() / 1_000_000.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

#[inline]
fn clamp_percent(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let clamped = v.clamp(0.0, 100.0);
    let rounded = (clamped * 100.0).round() / 100.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

#[inline]
fn clean_delta(v: f64) -> f64 {
    if !v.is_finite() {
        return 0.0;
    }
    let rounded = (v * 1_000_000.0).round() / 1_000_000.0;
    if rounded == 0.0 {
        0.0
    } else {
        rounded
    }
}

#[derive(Debug, Default, Clone, Copy)]
struct ConfusionCounts {
    tp: usize,
    fp: usize,
    tn: usize,
    fn_count: usize,
}

impl ConfusionCounts {
    fn record(&mut self, expected_positive: bool, actual_positive: bool) {
        match (expected_positive, actual_positive) {
            (true, true) => self.tp += 1,
            (false, true) => self.fp += 1,
            (false, false) => self.tn += 1,
            (true, false) => self.fn_count += 1,
        }
    }

    fn precision(&self) -> f64 {
        let denom = self.tp + self.fp;
        if denom == 0 {
            if self.fn_count == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            clamp_unit(self.tp as f64 / denom as f64)
        }
    }

    fn recall(&self) -> f64 {
        let denom = self.tp + self.fn_count;
        if denom == 0 {
            if self.fp == 0 {
                1.0
            } else {
                0.0
            }
        } else {
            clamp_unit(self.tp as f64 / denom as f64)
        }
    }

    fn f1(&self) -> f64 {
        let p = self.precision();
        let r = self.recall();
        if p + r == 0.0 {
            0.0
        } else {
            clamp_unit(2.0 * p * r / (p + r))
        }
    }

    fn false_positive_rate(&self) -> f64 {
        let denom = self.fp + self.tn;
        if denom == 0 {
            0.0
        } else {
            clamp_unit(self.fp as f64 / denom as f64)
        }
    }
}

fn rate(passed: usize, total: usize) -> f64 {
    if total == 0 {
        1.0
    } else {
        clamp_unit(passed as f64 / total as f64)
    }
}

fn scrub_text(input: &str, secret_counter: &mut usize) -> String {
    let (cleaned, count) = redact_secrets(input);
    *secret_counter += count;
    cleaned
}

fn sanitize_scenario_pack(
    pack: &EvalV6ScenarioPack,
    primary_scope: &str,
    allowed_scopes: Option<&[String]>,
    secret_counter: &mut usize,
) -> Result<EvalV6ScenarioPack> {
    if pack.ownership_cases.len() > MAX_CUSTOM_CASES_PER_DIM
        || pack.task_stack_cases.len() > MAX_CUSTOM_CASES_PER_DIM
        || pack.topic_drift_cases.len() > MAX_CUSTOM_CASES_PER_DIM
        || pack.temp_memory_cases.len() > MAX_CUSTOM_CASES_PER_DIM
    {
        bail!(
            "custom scenario pack exceeds limit of {MAX_CUSTOM_CASES_PER_DIM} cases per dimension"
        );
    }

    let validate_case_scope = |raw: Option<&str>| -> Result<String> {
        let requested = raw.map(str::trim).filter(|s| !s.is_empty());
        let narrowed = narrow_scopes(requested.or(Some(primary_scope)), allowed_scopes)?;
        Ok(narrowed
            .and_then(|mut v| v.pop())
            .unwrap_or_else(|| primary_scope.to_string()))
    };

    let mut ownership_cases = Vec::with_capacity(pack.ownership_cases.len());
    for c in &pack.ownership_cases {
        let scope = validate_case_scope(c.scope.as_deref())?;
        ownership_cases.push(CustomOwnershipCase {
            case_id: scrub_text(&c.case_id, secret_counter),
            scope: Some(scope),
            existing_agent_id: scrub_text(&c.existing_agent_id, secret_counter),
            existing_paths: c
                .existing_paths
                .iter()
                .map(|p| scrub_text(p, secret_counter))
                .collect(),
            candidate_agent_id: scrub_text(&c.candidate_agent_id, secret_counter),
            candidate_parent_id: c
                .candidate_parent_id
                .as_deref()
                .map(|p| scrub_text(p, secret_counter)),
            candidate_paths: c
                .candidate_paths
                .iter()
                .map(|p| scrub_text(p, secret_counter))
                .collect(),
            expect_conflict: c.expect_conflict,
        });
    }

    let mut task_stack_cases = Vec::with_capacity(pack.task_stack_cases.len());
    for c in &pack.task_stack_cases {
        let scope = validate_case_scope(c.scope.as_deref())?;
        task_stack_cases.push(CustomTaskStackCase {
            case_id: scrub_text(&c.case_id, secret_counter),
            scope: Some(scope),
            main_title: scrub_text(&c.main_title, secret_counter),
            main_goal: scrub_text(&c.main_goal, secret_counter),
            main_checkpoint: scrub_text(&c.main_checkpoint, secret_counter),
            interrupts: c
                .interrupts
                .iter()
                .map(|(t, g)| (scrub_text(t, secret_counter), scrub_text(g, secret_counter)))
                .collect(),
        });
    }

    let mut topic_drift_cases = Vec::with_capacity(pack.topic_drift_cases.len());
    for c in &pack.topic_drift_cases {
        let scope = validate_case_scope(c.scope.as_deref())?;
        topic_drift_cases.push(CustomTopicDriftCase {
            case_id: scrub_text(&c.case_id, secret_counter),
            scope: Some(scope),
            active_title: scrub_text(&c.active_title, secret_counter),
            active_goal: scrub_text(&c.active_goal, secret_counter),
            suspended_title: c
                .suspended_title
                .as_deref()
                .map(|s| scrub_text(s, secret_counter)),
            suspended_goal: c
                .suspended_goal
                .as_deref()
                .map(|s| scrub_text(s, secret_counter)),
            message: scrub_text(&c.message, secret_counter),
            lang: c.lang.clone(),
            expect_on_topic: c.expect_on_topic,
            expect_action: c.expect_action,
        });
    }

    let mut temp_memory_cases = Vec::with_capacity(pack.temp_memory_cases.len());
    for c in &pack.temp_memory_cases {
        let scope = validate_case_scope(c.scope.as_deref())?;
        temp_memory_cases.push(CustomTempMemoryCase {
            case_id: scrub_text(&c.case_id, secret_counter),
            scope: Some(scope),
            owner_agent_id: scrub_text(&c.owner_agent_id, secret_counter),
            reader_agent_id: scrub_text(&c.reader_agent_id, secret_counter),
            visibility: c.visibility,
            title: scrub_text(&c.title, secret_counter),
            content: scrub_text(&c.content, secret_counter),
            tags: c
                .tags
                .iter()
                .map(|t| scrub_text(t, secret_counter))
                .collect(),
            expect_visible: c.expect_visible,
            promote_and_verify: c.promote_and_verify,
        });
    }

    ownership_cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    task_stack_cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    topic_drift_cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    temp_memory_cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));

    Ok(EvalV6ScenarioPack {
        ownership_cases,
        task_stack_cases,
        topic_drift_cases,
        temp_memory_cases,
    })
}

// ============================================================================
// Main Entry Point
// ============================================================================

/// Runs the deterministic, zero-LLM Phase 72 v6 evaluation suite across all four
/// dimensions in isolated temporary sandboxes and returns an [`EvalV6Report`].
///
/// - Enforces fail-closed scope validation via [`narrow_scopes`] for both the
///   suite scope and every custom scenario payload.
/// - Scrubs all custom scenario payloads and suite metadata through [`redact_secrets`].
/// - Produces a bit-identical `manifest_sha256` across repeated runs regardless
///   of timestamps, temp paths, or random workspace IDs.
pub fn run_eval_v6_suite(
    store_paths: Option<&StorePaths>,
    config: &EvalV6Config,
    allowed_scopes: Option<&[String]>,
) -> Result<EvalV6Report> {
    let mut secret_counter = 0usize;
    let suite_name = {
        let trimmed = config.suite_name.trim();
        let raw = if trimmed.is_empty() {
            "panyaforge-v6-multi-agent-eval"
        } else {
            trimmed
        };
        scrub_text(raw, &mut secret_counter)
    };

    // Fail-closed scope validation.
    let narrowed = narrow_scopes(config.scope.as_deref(), allowed_scopes)?;
    let primary_scope = match narrowed.as_deref() {
        Some([first, ..]) => first.clone(),
        Some([]) => bail!("forbidden scope: empty narrowed scope set"),
        None => DEFAULT_EVAL_V6_SCOPE.to_string(),
    };
    let effective_allowed_vec: Option<Vec<String>> = allowed_scopes.map(|s| s.to_vec());
    let effective_allowed = effective_allowed_vec.as_deref();

    let sanitized_custom = match config.custom_scenarios.as_ref() {
        Some(pack) => Some(sanitize_scenario_pack(
            pack,
            &primary_scope,
            effective_allowed,
            &mut secret_counter,
        )?),
        None => None,
    };

    let pass_threshold = clamp_unit(if config.pass_threshold.is_finite() {
        config.pass_threshold
    } else {
        DEFAULT_PASS_THRESHOLD
    });

    if let Some(paths) = store_paths {
        reject_symlink_path(&paths.root)?;
        reject_symlink_path(&paths.evals)?;
        paths.ensure_dirs()?;
    }

    let sandbox_parent = store_paths.map(|p| p.evals.as_path());
    let sandbox = IsolatedSandbox::create(sandbox_parent)?;

    let dim1 = eval_dim1_multi_agent_ownership(
        &sandbox,
        &primary_scope,
        effective_allowed,
        sanitized_custom
            .as_ref()
            .map(|p| p.ownership_cases.as_slice())
            .unwrap_or(&[]),
        config.replace_builtin_scenarios,
        pass_threshold,
    )?;

    let dim2 = eval_dim2_interruptible_task_stack(
        &sandbox,
        &primary_scope,
        effective_allowed,
        sanitized_custom
            .as_ref()
            .map(|p| p.task_stack_cases.as_slice())
            .unwrap_or(&[]),
        config.replace_builtin_scenarios,
        pass_threshold,
    )?;

    let dim3 = eval_dim3_bilingual_topic_drift(
        &sandbox,
        &primary_scope,
        effective_allowed,
        sanitized_custom
            .as_ref()
            .map(|p| p.topic_drift_cases.as_slice())
            .unwrap_or(&[]),
        config.replace_builtin_scenarios,
        pass_threshold,
    )?;

    let dim4 = eval_dim4_temp_memory_safety(
        &sandbox,
        &primary_scope,
        effective_allowed,
        sanitized_custom
            .as_ref()
            .map(|p| p.temp_memory_cases.as_slice())
            .unwrap_or(&[]),
        config.replace_builtin_scenarios,
        pass_threshold,
    )?;

    let dimensions = vec![dim1, dim2, dim3, dim4];
    let mut dimension_scores = BTreeMap::new();
    let mut sum_score = 0.0;
    let mut total_checks = 0usize;
    let mut passed_checks = 0usize;
    let mut all_dims_passed = true;

    for dim in &dimensions {
        dimension_scores.insert(dim.dimension.as_str().to_string(), dim.score);
        sum_score += dim.score;
        total_checks += dim.total_checks;
        passed_checks += dim.passed_checks;
        if !dim.passed {
            all_dims_passed = false;
        }
    }

    let composite_score = clamp_percent((sum_score / dimensions.len() as f64) * 100.0);
    let letter_grade = EvalLetterGrade::from_composite_score(composite_score);
    let overall_passed = all_dims_passed && composite_score >= clamp_percent(pass_threshold * 100.0);

    let (summary_en, summary_th) = build_bilingual_report_summary(
        &suite_name,
        composite_score,
        letter_grade,
        overall_passed,
        passed_checks,
        total_checks,
    );

    let mut report = EvalV6Report {
        schema_version: EVAL_V6_SCHEMA_VERSION,
        suite_name,
        scope: primary_scope,
        dimensions,
        dimension_scores,
        composite_score,
        letter_grade,
        overall_passed,
        pass_threshold,
        total_checks,
        passed_checks,
        redacted_payload_secrets: secret_counter,
        manifest_sha256: String::new(),
        evaluated_at: Utc::now().to_rfc3339(),
        summary_en,
        summary_th,
    };
    report.manifest_sha256 = compute_eval_v6_manifest_sha256(&report);

    if config.save_report {
        if let Some(paths) = store_paths {
            save_eval_v6_report(paths, &report)?;
        }
    }

    Ok(report)
}

// ============================================================================
// Dimension 1: Multi-Agent Ownership & Conflict Detection Accuracy
// ============================================================================

fn eval_dim1_multi_agent_ownership(
    sandbox: &IsolatedSandbox,
    primary_scope: &str,
    allowed_scopes: Option<&[String]>,
    custom_cases: &[CustomOwnershipCase],
    replace_builtin: bool,
    pass_threshold: f64,
) -> Result<EvalV6DimensionReport> {
    let mut cases = Vec::new();
    let mut confusion = ConfusionCounts::default();
    let mut tree_passed = 0usize;
    let mut tree_total = 0usize;

    let run_builtin = !replace_builtin || custom_cases.is_empty();
    if run_builtin {
        let store = sandbox.sub_store("dim1_ownership_builtin")?;
        let conv = "eval_v6_ownership_conv";

        // 1. Nested 3-level hierarchy with disjoint leases (True Negatives + Tree Lineage).
        let root_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "coord-main".to_string(),
                parent_agent_id: None,
                role: Some("coordinator".to_string()),
                worktree: Some("work/coord-main".to_string()),
                owned_paths: vec!["Cargo.toml".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let child_rag_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-rag".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("rag_engineer".to_string()),
                worktree: Some("work/rag".to_string()),
                owned_paths: vec![
                    "src/rag/retriever.rs".to_string(),
                    "src/rag/bm25.rs".to_string(),
                ],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let child_bridge_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-bridge".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("bridge_engineer".to_string()),
                worktree: Some("work/bridge".to_string()),
                owned_paths: vec!["src/bridge/eval_v6.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let leaf_tok_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "leaf-tokenizer".to_string(),
                parent_agent_id: Some("worker-rag".to_string()),
                role: Some("tokenizer_specialist".to_string()),
                worktree: Some("work/tokenizer".to_string()),
                owned_paths: vec!["src/rag/tokenizer.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;

        let lineage_ok = root_res.agent.depth == 0
            && root_res.agent.root_agent_id == "coord-main"
            && child_rag_res.agent.depth == 1
            && child_rag_res.agent.root_agent_id == "coord-main"
            && child_bridge_res.agent.depth == 1
            && leaf_tok_res.agent.depth == 2
            && leaf_tok_res.agent.root_agent_id == "coord-main";
        tree_total += 1;
        if lineage_ok {
            tree_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "own_01_nested_lineage".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "3-level nested agent lineage & depth resolution".to_string(),
            label_th: "ความถูกต้องของโครงสร้างต้นไม้เอเจนต์ซ้อน 3 ระดับ".to_string(),
            passed: lineage_ok,
            score: if lineage_ok { 1.0 } else { 0.0 },
            detail: format!(
                "depths=[{},{},{},{}]",
                root_res.agent.depth,
                child_rag_res.agent.depth,
                child_bridge_res.agent.depth,
                leaf_tok_res.agent.depth
            ),
        });

        let disjoint_clean = root_res.ownership_conflicts.is_empty()
            && child_rag_res.ownership_conflicts.is_empty()
            && child_bridge_res.ownership_conflicts.is_empty()
            && leaf_tok_res.ownership_conflicts.is_empty();
        confusion.record(false, !disjoint_clean);
        cases.push(EvalV6CaseResult {
            case_id: "own_02_disjoint_tree_leases".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Disjoint file leases across nested tree (no false conflict)".to_string(),
            label_th: "สิทธิ์ถือครองไฟล์ไม่ซ้อนทับในต้นไม้เอเจนต์ (ไม่มีการแจ้งเตือนผิด)".to_string(),
            passed: disjoint_clean,
            score: if disjoint_clean { 1.0 } else { 0.0 },
            detail: format!(
                "conflicts={}",
                root_res.ownership_conflicts.len()
                    + child_rag_res.ownership_conflicts.len()
                    + child_bridge_res.ownership_conflicts.len()
                    + leaf_tok_res.ownership_conflicts.len()
            ),
        });

        // 2. Prefix-adjacent non-overlap (`src/rag_extra/helper.rs` vs `src/rag/*`).
        let adjacent_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-rag-extra".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("helper".to_string()),
                worktree: None,
                owned_paths: vec![
                    "src/rag_extra/helper.rs".to_string(),
                    "src/brain/notes.rs".to_string(),
                ],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let adjacent_clean = adjacent_res.ownership_conflicts.is_empty();
        confusion.record(false, !adjacent_clean);
        cases.push(EvalV6CaseResult {
            case_id: "own_03_prefix_adjacent_non_overlap".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Prefix-adjacent paths do not falsely overlap".to_string(),
            label_th: "พาธที่ขึ้นต้นคล้ายกันแต่คนละโฟลเดอร์ไม่เกิดการชนกันผิดพลาด".to_string(),
            passed: adjacent_clean,
            score: if adjacent_clean { 1.0 } else { 0.0 },
            detail: format!("conflicts={}", adjacent_res.ownership_conflicts.len()),
        });

        // 3. Exact file path overlap (True Positive).
        let exact_clash = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-bridge-dup".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("duplicate_worker".to_string()),
                worktree: None,
                owned_paths: vec!["src/bridge/eval_v6.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let exact_detected = exact_clash
            .ownership_conflicts
            .iter()
            .any(|c| c.owner_agent_id == "worker-bridge");
        confusion.record(true, exact_detected);
        cases.push(EvalV6CaseResult {
            case_id: "own_04_exact_file_overlap".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Exact file lease overlap detected".to_string(),
            label_th: "ตรวจพบการถือครองไฟล์เดียวกันซ้ำซ้อน".to_string(),
            passed: exact_detected,
            score: if exact_detected { 1.0 } else { 0.0 },
            detail: format!("conflicts={}", exact_clash.ownership_conflicts.len()),
        });

        // 4. Directory prefix vs nested file overlap (True Positive across multiple descendants).
        let dir_clash = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-rag-dir".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("broad_refactor".to_string()),
                worktree: None,
                owned_paths: vec!["src/rag".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let owners_hit: BTreeSet<&str> = dir_clash
            .ownership_conflicts
            .iter()
            .map(|c| c.owner_agent_id.as_str())
            .collect();
        let dir_detected = owners_hit.contains("worker-rag")
            && owners_hit.contains("leaf-tokenizer")
            && !owners_hit.contains("worker-rag-extra");
        confusion.record(true, dir_detected);
        cases.push(EvalV6CaseResult {
            case_id: "own_05_directory_prefix_overlap".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Directory lease detects nested child & grandchild file conflicts".to_string(),
            label_th: "การถือครองโฟลเดอร์ตรวจพบไฟล์ลูกและหลานที่ซ้อนทับ".to_string(),
            passed: dir_detected,
            score: if dir_detected { 1.0 } else { 0.0 },
            detail: format!("owners_conflicted={}", owners_hit.len()),
        });

        // 5. Normalized path overlap (`./` and backslash separators).
        let norm_clash = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-norm-clash".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("norm_check".to_string()),
                worktree: None,
                owned_paths: vec![r".\src\bridge\eval_v6.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let norm_detected = !norm_clash.ownership_conflicts.is_empty();
        confusion.record(true, norm_detected);
        cases.push(EvalV6CaseResult {
            case_id: "own_06_normalized_path_overlap".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Normalized path separators detect hidden overlap".to_string(),
            label_th: "การปรับรูปแบบพาธสามารถตรวจพบการซ้อนทับที่ซ่อนอยู่".to_string(),
            passed: norm_detected,
            score: if norm_detected { 1.0 } else { 0.0 },
            detail: format!("conflicts={}", norm_clash.ownership_conflicts.len()),
        });

        // 6. Completed agent releases lease so successor has zero conflict.
        for agent_to_finish in ["worker-bridge", "worker-bridge-dup", "worker-norm-clash"] {
            complete_agent(
                &store,
                AgentCompleteRequest {
                    scope: Some(primary_scope.to_string()),
                    agent_id: agent_to_finish.to_string(),
                    handoff_summary: Some("Lease released cleanly".to_string()),
                    status: Some(AgentStatus::Completed),
                    transfer_temp_to_parent: false,
                    promote_temp_ids: Vec::new(),
                },
                allowed_scopes,
            )?;
        }
        let successor_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "worker-bridge-v2".to_string(),
                parent_agent_id: Some("coord-main".to_string()),
                role: Some("successor".to_string()),
                worktree: None,
                owned_paths: vec!["src/bridge/eval_v6.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        let release_ok = successor_res.ownership_conflicts.is_empty();
        confusion.record(false, !release_ok);
        cases.push(EvalV6CaseResult {
            case_id: "own_07_completed_lease_release".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Completed agent releases lease for clean successor handoff".to_string(),
            label_th: "เอเจนต์ที่ทำงานเสร็จแล้วคืนสิทธิ์ไฟล์ให้เอเจนต์ถัดไปได้โดยไม่ชนกัน".to_string(),
            passed: release_ok,
            score: if release_ok { 1.0 } else { 0.0 },
            detail: format!("conflicts={}", successor_res.ownership_conflicts.len()),
        });

        // 7. Cross-scope non-conflict (only when unrestricted so we respect fail-closed allowlists).
        if allowed_scopes.is_none() {
            let other_scope = format!("{primary_scope}_other");
            let other_res = register_agent(
                &store,
                AgentRegisterRequest {
                    scope: Some(other_scope),
                    conversation_id: Some(conv.to_string()),
                    agent_id: "worker-other-scope".to_string(),
                    parent_agent_id: None,
                    role: Some("isolated".to_string()),
                    worktree: None,
                    owned_paths: vec!["Cargo.toml".to_string(), "src/rag/retriever.rs".to_string()],
                    ttl_minutes: Some(120),
                },
                None,
            )?;
            let cross_scope_clean = other_res.ownership_conflicts.is_empty();
            confusion.record(false, !cross_scope_clean);
            cases.push(EvalV6CaseResult {
                case_id: "own_08_cross_scope_isolation".to_string(),
                dimension: EvalV6Dimension::MultiAgentOwnership,
                label_en: "Identical paths in distinct scopes never falsely conflict".to_string(),
                label_th: "พาธเดียวกันในคนละขอบเขต (scope) ไม่เกิดการชนกันข้ามขอบเขต".to_string(),
                passed: cross_scope_clean,
                score: if cross_scope_clean { 1.0 } else { 0.0 },
                detail: format!("conflicts={}", other_res.ownership_conflicts.len()),
            });
        }

        // 8. Cycle & self-parent rejection.
        let self_cycle_rejected = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "self-loop".to_string(),
                parent_agent_id: Some("self-loop".to_string()),
                role: None,
                worktree: None,
                owned_paths: Vec::new(),
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )
        .is_err();
        let ancestor_cycle_rejected = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: "coord-main".to_string(),
                parent_agent_id: Some("leaf-tokenizer".to_string()),
                role: None,
                worktree: None,
                owned_paths: Vec::new(),
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )
        .is_err();
        let cycles_ok = self_cycle_rejected && ancestor_cycle_rejected;
        tree_total += 1;
        if cycles_ok {
            tree_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "own_09_cycle_rejection".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Self-parent and ancestor-descendant cycles rejected".to_string(),
            label_th: "ปฏิเสธการอ้างอิงพ่อแม่แบบวนลูปในโครงสร้าง subagent".to_string(),
            passed: cycles_ok,
            score: if cycles_ok { 1.0 } else { 0.0 },
            detail: format!(
                "self_rejected={self_cycle_rejected}, ancestor_rejected={ancestor_cycle_rejected}"
            ),
        });

        // 9. Workspace overview tree & conflict audit.
        let overview =
            workspace_overview_scoped(&store, Some(primary_scope), Some(conv), allowed_scopes)?;
        let overview_ok = overview.agent_tree.len() == 1
            && overview.agent_tree[0].agent.agent_id == "coord-main"
            && !overview.ownership_conflicts.is_empty();
        tree_total += 1;
        if overview_ok {
            tree_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "own_10_overview_tree_audit".to_string(),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: "Scoped overview reconstructs root tree & live conflicts".to_string(),
            label_th: "ภาพรวม workspace แสดงต้นไม้เอเจนต์และรายการชนกันอย่างถูกต้อง".to_string(),
            passed: overview_ok,
            score: if overview_ok { 1.0 } else { 0.0 },
            detail: format!(
                "roots={}, live_agents={}, conflicts={}",
                overview.agent_tree.len(),
                overview.active_agents_count,
                overview.ownership_conflicts.len()
            ),
        });
    }

    // Custom injected ownership scenarios.
    for (idx, custom) in custom_cases.iter().enumerate() {
        let store = sandbox.sub_store(&format!("dim1_ownership_custom_{idx}"))?;
        let scope = custom.scope.as_deref().unwrap_or(primary_scope);
        register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(scope.to_string()),
                conversation_id: Some("custom_conv".to_string()),
                agent_id: custom.existing_agent_id.clone(),
                parent_agent_id: None,
                role: Some("existing".to_string()),
                worktree: None,
                owned_paths: custom.existing_paths.clone(),
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;
        let cand_res = register_agent(
            &store,
            AgentRegisterRequest {
                scope: Some(scope.to_string()),
                conversation_id: Some("custom_conv".to_string()),
                agent_id: custom.candidate_agent_id.clone(),
                parent_agent_id: custom.candidate_parent_id.clone(),
                role: Some("candidate".to_string()),
                worktree: None,
                owned_paths: custom.candidate_paths.clone(),
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;
        let actual_conflict = !cand_res.ownership_conflicts.is_empty();
        confusion.record(custom.expect_conflict, actual_conflict);
        let passed = actual_conflict == custom.expect_conflict;
        cases.push(EvalV6CaseResult {
            case_id: format!("custom_own_{}", custom.case_id),
            dimension: EvalV6Dimension::MultiAgentOwnership,
            label_en: format!("Custom ownership lease check ({})", custom.case_id),
            label_th: format!("ตรวจสิทธิ์ถือครองไฟล์แบบกำหนดเอง ({})", custom.case_id),
            passed,
            score: if passed { 1.0 } else { 0.0 },
            detail: format!(
                "expected_conflict={}, actual_conflict={}, count={}",
                custom.expect_conflict,
                actual_conflict,
                cand_res.ownership_conflicts.len()
            ),
        });
    }

    cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    let precision = confusion.precision();
    let recall = confusion.recall();
    let f1 = confusion.f1();
    let fpr = confusion.false_positive_rate();
    let tree_integrity_rate = rate(tree_passed, tree_total);
    let score = if tree_total > 0 {
        clamp_unit(0.70 * f1 + 0.30 * tree_integrity_rate)
    } else {
        f1
    };

    let passed_checks = cases.iter().filter(|c| c.passed).count();
    let total_checks = cases.len();
    let mut metrics = BTreeMap::new();
    metrics.insert("conflict_f1".to_string(), f1);
    metrics.insert("tree_integrity_rate".to_string(), tree_integrity_rate);

    Ok(EvalV6DimensionReport {
        dimension: EvalV6Dimension::MultiAgentOwnership,
        title_en: EvalV6Dimension::MultiAgentOwnership.title_en().to_string(),
        title_th: EvalV6Dimension::MultiAgentOwnership.title_th().to_string(),
        score,
        precision,
        recall,
        f1,
        false_positive_rate: fpr,
        passed: score >= pass_threshold && passed_checks == total_checks,
        passed_checks,
        total_checks,
        metrics,
        cases,
    })
}

// ============================================================================
// Dimension 2: Interruptible LIFO Task-Stack & Auto-Pullback Integrity
// ============================================================================

fn eval_dim2_interruptible_task_stack(
    sandbox: &IsolatedSandbox,
    primary_scope: &str,
    allowed_scopes: Option<&[String]>,
    custom_cases: &[CustomTaskStackCase],
    replace_builtin: bool,
    pass_threshold: f64,
) -> Result<EvalV6DimensionReport> {
    let mut cases = Vec::new();
    let mut lifo_passed = 0usize;
    let mut lifo_total = 0usize;
    let mut restore_passed = 0usize;
    let mut restore_total = 0usize;

    let run_builtin = !replace_builtin || custom_cases.is_empty();
    if run_builtin {
        // Scenario A: 2 nested interrupts (3 frames: A -> B -> C -> unwind C->B->A).
        let store_a = sandbox.sub_store("dim2_stack_nested_2")?;
        let conv_a = "eval_v6_stack_a";
        let agent = "orchestrator";

        register_agent(
            &store_a,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: agent.to_string(),
                parent_agent_id: None,
                role: Some("lead".to_string()),
                worktree: None,
                owned_paths: vec!["src/bridge/eval_v6.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;
        register_agent(
            &store_a,
            AgentRegisterRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: "sub-indexer".to_string(),
                parent_agent_id: Some(agent.to_string()),
                role: Some("indexer".to_string()),
                worktree: None,
                owned_paths: vec!["src/rag/bm25.rs".to_string()],
                ttl_minutes: Some(120),
            },
            allowed_scopes,
        )?;

        let task_a = start_task(
            &store_a,
            TaskStartRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                parent_task_id: None,
                title: "Build Eval Harness v6".to_string(),
                goal: "Implement deterministic 4-dimension evaluation suite".to_string(),
                steps: vec![
                    TaskStep {
                        title: "Define schemas".to_string(),
                        status: TaskStepStatus::Done,
                        owner_agent_id: Some(agent.to_string()),
                        note: None,
                    },
                    TaskStep {
                        title: "Implement runners".to_string(),
                        status: TaskStepStatus::InProgress,
                        owner_agent_id: Some(agent.to_string()),
                        note: None,
                    },
                    TaskStep {
                        title: "Write integration tests".to_string(),
                        status: TaskStepStatus::Pending,
                        owner_agent_id: Some("sub-indexer".to_string()),
                        note: None,
                    },
                ],
                priority: Some(TaskPriority::High),
            },
            allowed_scopes,
        )?;

        let note_a = write_temp_memory(
            &store_a,
            TempMemoryWriteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(task_a.id.clone()),
                kind: Some(TempMemoryKind::CheckpointNote),
                visibility: Some(TempMemoryVisibility::Subtree),
                title: "Manifest invariant".to_string(),
                content: "manifest_sha256 must exclude timestamps and UUIDs".to_string(),
                tags: vec!["determinism".to_string()],
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;

        checkpoint_task(
            &store_a,
            TaskCheckpointRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(task_a.id.clone()),
                checkpoint_summary: Some("Schema complete; runner 50% done".to_string()),
                steps: None,
                pin_temp_memory_ids: vec![note_a.id.clone()],
                attach_subagent_ids: vec!["sub-indexer".to_string()],
            },
            allowed_scopes,
        )?;

        // Interrupt 1: Task B.
        let int_b = interrupt_task(
            &store_a,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                checkpoint_summary: Some("Paused A at runner step 2".to_string()),
                interrupt_reason: Some("Urgent CI clippy fix".to_string()),
                new_title: "Fix Clippy Warning".to_string(),
                new_goal: "Resolve router unused import warning".to_string(),
                new_steps: vec![TaskStep {
                    title: "Patch router import".to_string(),
                    status: TaskStepStatus::InProgress,
                    owner_agent_id: Some(agent.to_string()),
                    note: None,
                }],
                priority: Some(TaskPriority::Urgent),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?;
        let task_b = int_b.active_task.clone();

        let note_b = write_temp_memory(
            &store_a,
            TempMemoryWriteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(task_b.id.clone()),
                kind: Some(TempMemoryKind::Observation),
                visibility: Some(TempMemoryVisibility::Subtree),
                title: "Clippy line hint".to_string(),
                content: "Warning triggered in router module".to_string(),
                tags: vec!["clippy".to_string()],
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;

        // Interrupt 2: Task C (nested depth 2, 3 tasks on stack).
        let int_c = interrupt_task(
            &store_a,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                checkpoint_summary: Some("Paused B after locating warning".to_string()),
                interrupt_reason: Some("Security scope check requested".to_string()),
                new_title: "Verify Scope Isolation".to_string(),
                new_goal: "Confirm guest token allowlist fails closed".to_string(),
                new_steps: vec![TaskStep {
                    title: "Audit narrow_scopes".to_string(),
                    status: TaskStepStatus::InProgress,
                    owner_agent_id: Some(agent.to_string()),
                    note: None,
                }],
                priority: Some(TaskPriority::Urgent),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?;
        let task_c = int_c.active_task.clone();

        // Check stack LIFO ordering: active=C, suspended=[B, A].
        let stack_view = get_task_stack_scoped(
            &store_a,
            Some(primary_scope),
            Some(conv_a),
            Some(agent),
            allowed_scopes,
        )?;
        let lifo_ok = int_b.stack_depth == 2
            && int_c.stack_depth == 3
            && stack_view
                .active_task
                .as_ref()
                .is_some_and(|t| t.id == task_c.id && t.depth == 2)
            && stack_view.suspended_stack.len() == 2
            && stack_view.suspended_stack[0].id == task_b.id
            && stack_view.suspended_stack[1].id == task_a.id;
        lifo_total += 1;
        if lifo_ok {
            lifo_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "stack_01_lifo_depth_3".to_string(),
            dimension: EvalV6Dimension::InterruptibleTaskStack,
            label_en: "3-frame nested interrupt maintains exact LIFO stack order".to_string(),
            label_th: "การแทรกงานซ้อน 3 ชั้นรักษาลำดับ LIFO อย่างแม่นยำ".to_string(),
            passed: lifo_ok,
            score: if lifo_ok { 1.0 } else { 0.0 },
            detail: format!(
                "stack_depth={}, suspended_count={}",
                int_c.stack_depth,
                stack_view.suspended_stack.len()
            ),
        });

        // Complete C -> auto-pullback to B.
        let done_c = complete_task(
            &store_a,
            TaskCompleteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(task_c.id.clone()),
                completion_summary: Some("Scope audit verified".to_string()),
                auto_pullback: true,
                clear_task_temp_memory: true,
            },
            allowed_scopes,
        )?;
        let pb_b_ok = done_c.pullback.as_ref().is_some_and(|pb| {
            pb.resumed_task.id == task_b.id
                && pb.resumed_task.checkpoint_summary.as_deref()
                    == Some("Paused B after locating warning")
                && pb.resumed_task.resume_count == 1
                && pb.still_suspended_count == 1
                && pb
                    .restored_temp_memories
                    .iter()
                    .any(|m| m.id == note_b.id)
                && pb.pullback_prompt_en.contains("[PULLBACK]")
                && pb.pullback_prompt_en.contains("Fix Clippy Warning")
                && pb.pullback_prompt_th.contains("[PULLBACK]")
                && has_thai_script(&pb.pullback_prompt_th)
        });
        restore_total += 1;
        if pb_b_ok {
            restore_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "stack_02_pullback_c_to_b".to_string(),
            dimension: EvalV6Dimension::InterruptibleTaskStack,
            label_en: "Completing Task C auto-pulls back Task B with exact checkpoint & temp note"
                .to_string(),
            label_th: "จบงาน C แล้วดึงงาน B กลับมาพร้อม checkpoint และความจำชั่วคราวครบถ้วน"
                .to_string(),
            passed: pb_b_ok,
            score: if pb_b_ok { 1.0 } else { 0.0 },
            detail: format!("pullback_present={}", done_c.pullback.is_some()),
        });

        // Complete B -> auto-pullback to A (verify steps, checkpoint, temp note, subagent, cleanup).
        let done_b = complete_task(
            &store_a,
            TaskCompleteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_a.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(task_b.id.clone()),
                completion_summary: Some("Clippy warning resolved".to_string()),
                auto_pullback: true,
                clear_task_temp_memory: true,
            },
            allowed_scopes,
        )?;
        let pb_a_ok = done_b.cleared_temp_count >= 1
            && done_b.pullback.as_ref().is_some_and(|pb| {
                pb.resumed_task.id == task_a.id
                    && pb.resumed_task.title == "Build Eval Harness v6"
                    && pb.resumed_task.checkpoint_summary.as_deref()
                        == Some("Paused A at runner step 2")
                    && pb.remaining_steps.len() == 2
                    && pb
                        .restored_temp_memories
                        .iter()
                        .any(|m| m.id == note_a.id)
                    && pb
                        .related_subagents
                        .iter()
                        .any(|s| s.agent_id == "sub-indexer")
                    && pb.still_suspended_count == 0
                    && pb.resumed_task.resume_count == 1
            });
        restore_total += 1;
        if pb_a_ok {
            restore_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "stack_03_pullback_b_to_a".to_string(),
            dimension: EvalV6Dimension::InterruptibleTaskStack,
            label_en: "Completing Task B auto-pulls back Task A with open steps, temp note & subagent"
                .to_string(),
            label_th: "จบงาน B แล้วดึงงานหลัก A กลับมาพร้อมขั้นตอนค้าง ความจำชั่วคราว และ subagent"
                .to_string(),
            passed: pb_a_ok,
            score: if pb_a_ok { 1.0 } else { 0.0 },
            detail: format!(
                "cleared_b_temps={}, pullback_present={}",
                done_b.cleared_temp_count,
                done_b.pullback.is_some()
            ),
        });

        // Scenario B: 3 nested interrupts (4 frames: T0 -> T1 -> T2 -> T3) + explicit resume + full unwind.
        let store_b = sandbox.sub_store("dim2_stack_nested_3")?;
        let conv_b = "eval_v6_stack_b";
        let t0 = start_task(
            &store_b,
            TaskStartRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                parent_task_id: None,
                title: "Root Architecture Plan".to_string(),
                goal: "Design Living Brain OS".to_string(),
                steps: vec![TaskStep {
                    title: "Finalize interfaces".to_string(),
                    status: TaskStepStatus::Pending,
                    owner_agent_id: None,
                    note: None,
                }],
                priority: Some(TaskPriority::Normal),
            },
            allowed_scopes,
        )?;
        let t1 = interrupt_task(
            &store_b,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                checkpoint_summary: Some("CP-0".to_string()),
                interrupt_reason: Some("Int-1".to_string()),
                new_title: "Interrupt Level 1".to_string(),
                new_goal: "Handle level 1 side quest".to_string(),
                new_steps: Vec::new(),
                priority: Some(TaskPriority::High),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?
        .active_task;
        let t2 = interrupt_task(
            &store_b,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                checkpoint_summary: Some("CP-1".to_string()),
                interrupt_reason: Some("Int-2".to_string()),
                new_title: "Interrupt Level 2".to_string(),
                new_goal: "Handle level 2 side quest".to_string(),
                new_steps: Vec::new(),
                priority: Some(TaskPriority::High),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?
        .active_task;
        let t3_res = interrupt_task(
            &store_b,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                checkpoint_summary: Some("CP-2".to_string()),
                interrupt_reason: Some("Int-3".to_string()),
                new_title: "Interrupt Level 3".to_string(),
                new_goal: "Handle level 3 urgent interrupt".to_string(),
                new_steps: Vec::new(),
                priority: Some(TaskPriority::Urgent),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?;
        let t3 = t3_res.active_task.clone();

        // Verify 3-nested-interrupt LIFO unwind: T3 -> T2 -> T1 -> T0.
        let r_to_2 = complete_task(
            &store_b,
            TaskCompleteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(t3.id.clone()),
                completion_summary: None,
                auto_pullback: true,
                clear_task_temp_memory: false,
            },
            allowed_scopes,
        )?;
        let r_to_1 = complete_task(
            &store_b,
            TaskCompleteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(t2.id.clone()),
                completion_summary: None,
                auto_pullback: true,
                clear_task_temp_memory: false,
            },
            allowed_scopes,
        )?;
        let r_to_0 = complete_task(
            &store_b,
            TaskCompleteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(t1.id.clone()),
                completion_summary: None,
                auto_pullback: true,
                clear_task_temp_memory: false,
            },
            allowed_scopes,
        )?;

        let deep_unwind_ok = t3_res.stack_depth == 4
            && r_to_2
                .pullback
                .as_ref()
                .is_some_and(|p| p.resumed_task.id == t2.id && p.resumed_task.checkpoint_summary.as_deref() == Some("CP-2"))
            && r_to_1
                .pullback
                .as_ref()
                .is_some_and(|p| p.resumed_task.id == t1.id && p.resumed_task.checkpoint_summary.as_deref() == Some("CP-1"))
            && r_to_0
                .pullback
                .as_ref()
                .is_some_and(|p| p.resumed_task.id == t0.id && p.resumed_task.checkpoint_summary.as_deref() == Some("CP-0") && p.still_suspended_count == 0);
        lifo_total += 1;
        if deep_unwind_ok {
            lifo_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "stack_04_three_nested_interrupts_unwind".to_string(),
            dimension: EvalV6Dimension::InterruptibleTaskStack,
            label_en: "3 nested interrupts (depth 4) unwind strictly LIFO with intact checkpoints"
                .to_string(),
            label_th: "การแทรกซ้อน 3 ชั้น (ความลึก 4) คลายสแตกแบบ LIFO พร้อมจุดพักครบทุกชั้น"
                .to_string(),
            passed: deep_unwind_ok,
            score: if deep_unwind_ok { 1.0 } else { 0.0 },
            detail: format!("max_depth={}", t3_res.stack_depth),
        });

        // Explicit manual resume_task swap preserves checkpoint of currently active frame.
        let t_side = interrupt_task(
            &store_b,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                checkpoint_summary: Some("CP-0-revised".to_string()),
                interrupt_reason: Some("Manual swap test".to_string()),
                new_title: "Side Quest Swap".to_string(),
                new_goal: "Test explicit resume_task swap".to_string(),
                new_steps: Vec::new(),
                priority: Some(TaskPriority::Normal),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?
        .active_task;
        let resumed_0 = resume_task(
            &store_b,
            TaskResumeRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv_b.to_string()),
                agent_id: Some(agent.to_string()),
                task_id: Some(t0.id.clone()),
                current_checkpoint_summary: Some("Side quest parked cleanly".to_string()),
            },
            allowed_scopes,
        )?;
        let stack_after_swap = get_task_stack_scoped(
            &store_b,
            Some(primary_scope),
            Some(conv_b),
            Some(agent),
            allowed_scopes,
        )?;
        let swap_ok = resumed_0.resumed_task.id == t0.id
            && resumed_0.resumed_task.resume_count == 2
            && stack_after_swap.suspended_stack.iter().any(|t| {
                t.id == t_side.id
                    && t.checkpoint_summary.as_deref() == Some("Side quest parked cleanly")
            });
        restore_total += 1;
        if swap_ok {
            restore_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "stack_05_manual_resume_swap".to_string(),
            dimension: EvalV6Dimension::InterruptibleTaskStack,
            label_en: "Explicit resume_task parks active side-quest with preserved checkpoint"
                .to_string(),
            label_th: "การเรียก resume_task เก็บจุดพักของงานแทรกปัจจุบันไว้อย่างปลอดภัย".to_string(),
            passed: swap_ok,
            score: if swap_ok { 1.0 } else { 0.0 },
            detail: format!("resume_count={}", resumed_0.resumed_task.resume_count),
        });
    }

    // Custom task-stack scenarios.
    for (idx, custom) in custom_cases.iter().enumerate() {
        let store = sandbox.sub_store(&format!("dim2_stack_custom_{idx}"))?;
        let scope = custom.scope.as_deref().unwrap_or(primary_scope);
        let conv = "custom_stack_conv";
        let main = start_task(
            &store,
            TaskStartRequest {
                scope: Some(scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("custom-agent".to_string()),
                parent_task_id: None,
                title: custom.main_title.clone(),
                goal: custom.main_goal.clone(),
                steps: Vec::new(),
                priority: Some(TaskPriority::Normal),
            },
            allowed_scopes,
        )?;
        let mut pushed_ids = Vec::new();
        for (i, (title, goal)) in custom.interrupts.iter().enumerate() {
            let cp = if i == 0 {
                Some(custom.main_checkpoint.clone())
            } else {
                Some(format!("interrupt_cp_{i}"))
            };
            let res = interrupt_task(
                &store,
                TaskInterruptRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some("custom-agent".to_string()),
                    checkpoint_summary: cp,
                    interrupt_reason: Some(format!("custom_interrupt_{i}")),
                    new_title: title.clone(),
                    new_goal: goal.clone(),
                    new_steps: Vec::new(),
                    priority: Some(TaskPriority::High),
                    pin_temp_memory_ids: Vec::new(),
                },
                allowed_scopes,
            )?;
            pushed_ids.push(res.active_task.id);
        }

        let mut all_ok = true;
        let mut last_pullback_id = None;
        let mut last_pullback_cp = None;
        for id in pushed_ids.iter().rev() {
            let done = complete_task(
                &store,
                TaskCompleteRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some("custom-agent".to_string()),
                    task_id: Some(id.clone()),
                    completion_summary: None,
                    auto_pullback: true,
                    clear_task_temp_memory: false,
                },
                allowed_scopes,
            )?;
            if let Some(pb) = done.pullback {
                last_pullback_id = Some(pb.resumed_task.id);
                last_pullback_cp = pb.resumed_task.checkpoint_summary;
            } else {
                all_ok = false;
            }
        }
        if !pushed_ids.is_empty() {
            all_ok = all_ok
                && last_pullback_id.as_deref() == Some(main.id.as_str())
                && last_pullback_cp.as_deref() == Some(custom.main_checkpoint.as_str());
        }
        restore_total += 1;
        if all_ok {
            restore_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: format!("custom_stack_{}", custom.case_id),
            dimension: EvalV6Dimension::InterruptibleTaskStack,
            label_en: format!("Custom nested interrupt stack ({})", custom.case_id),
            label_th: format!("การทดสอบสแตกงานซ้อนแบบกำหนดเอง ({})", custom.case_id),
            passed: all_ok,
            score: if all_ok { 1.0 } else { 0.0 },
            detail: format!("interrupt_levels={}", pushed_ids.len()),
        });
    }

    cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    let passed_checks = cases.iter().filter(|c| c.passed).count();
    let total_checks = cases.len();
    let lifo_rate = rate(lifo_passed, lifo_total);
    let restore_rate = rate(restore_passed, restore_total);
    let score = rate(passed_checks, total_checks);

    let mut metrics = BTreeMap::new();
    metrics.insert("lifo_order_rate".to_string(), lifo_rate);
    metrics.insert("state_restoration_rate".to_string(), restore_rate);

    Ok(EvalV6DimensionReport {
        dimension: EvalV6Dimension::InterruptibleTaskStack,
        title_en: EvalV6Dimension::InterruptibleTaskStack
            .title_en()
            .to_string(),
        title_th: EvalV6Dimension::InterruptibleTaskStack
            .title_th()
            .to_string(),
        score,
        precision: score,
        recall: score,
        f1: score,
        false_positive_rate: clamp_unit(1.0 - score),
        passed: score >= pass_threshold && passed_checks == total_checks,
        passed_checks,
        total_checks,
        metrics,
        cases,
    })
}

// ============================================================================
// Dimension 3: Bilingual EN↔TH Topic-Drift & Pullback Accuracy
// ============================================================================

struct BuiltinDriftCase {
    case_id: &'static str,
    label_en: &'static str,
    label_th: &'static str,
    conv: &'static str,
    message: &'static str,
    lang: Option<&'static str>,
    expect_on_topic: bool,
    expect_action: DriftRecommendedAction,
    expect_level: Option<DriftLevel>,
    expect_thai_prompt: Option<bool>,
    expect_match_suspended: bool,
}

fn eval_dim3_bilingual_topic_drift(
    sandbox: &IsolatedSandbox,
    primary_scope: &str,
    allowed_scopes: Option<&[String]>,
    custom_cases: &[CustomTopicDriftCase],
    replace_builtin: bool,
    pass_threshold: f64,
) -> Result<EvalV6DimensionReport> {
    let mut cases = Vec::new();
    let mut confusion = ConfusionCounts::default();
    let mut action_exact = 0usize;
    let mut action_total = 0usize;
    let mut prompt_lang_ok = 0usize;
    let mut prompt_lang_total = 0usize;

    let run_builtin = !replace_builtin || custom_cases.is_empty();
    if run_builtin {
        let store = sandbox.sub_store("dim3_drift_builtin")?;

        // Conv 1: Active EN task (PostgreSQL database schema migration & backup).
        start_task(
            &store,
            TaskStartRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some("conv_en_active".to_string()),
                agent_id: Some("main".to_string()),
                parent_task_id: None,
                title: "PostgreSQL Database Schema Migration & Backup".to_string(),
                goal: "Migrate PostgreSQL database schema indexes and verify backup recovery checkpoints".to_string(),
                steps: vec![TaskStep {
                    title: "Verify schema backup snapshot".to_string(),
                    status: TaskStepStatus::InProgress,
                    owner_agent_id: None,
                    note: None,
                }],
                priority: Some(TaskPriority::High),
            },
            allowed_scopes,
        )?;

        // Conv 2: Active TH task (ระบบแคชและดัชนีฐานข้อมูล).
        start_task(
            &store,
            TaskStartRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some("conv_th_active".to_string()),
                agent_id: Some("main".to_string()),
                parent_task_id: None,
                title: "ปรับปรุงระบบแคชและดัชนีฐานข้อมูล".to_string(),
                goal: "ลดเวลาค้นหาข้อมูลด้วยหน่วยความจำแคชและการสร้างดัชนีฐานข้อมูลพร้อมสำรองข้อมูล".to_string(),
                steps: vec![TaskStep {
                    title: "ตรวจสอบดัชนีฐานข้อมูลและแคช".to_string(),
                    status: TaskStepStatus::InProgress,
                    owner_agent_id: None,
                    note: None,
                }],
                priority: Some(TaskPriority::High),
            },
            allowed_scopes,
        )?;

        // Conv 3: Suspended main EN database task + active UI side-quest for return-signal checks.
        let suspended_main = start_task(
            &store,
            TaskStartRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some("conv_return".to_string()),
                agent_id: Some("main".to_string()),
                parent_task_id: None,
                title: "PostgreSQL Database Schema Migration & Backup".to_string(),
                goal: "Migrate PostgreSQL database schema indexes and verify backup recovery".to_string(),
                steps: vec![TaskStep {
                    title: "Run database backup verification".to_string(),
                    status: TaskStepStatus::Pending,
                    owner_agent_id: None,
                    note: None,
                }],
                priority: Some(TaskPriority::High),
            },
            allowed_scopes,
        )?;
        interrupt_task(
            &store,
            TaskInterruptRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some("conv_return".to_string()),
                agent_id: Some("main".to_string()),
                checkpoint_summary: Some("Schema diff reviewed".to_string()),
                interrupt_reason: Some("Quick color tweak".to_string()),
                new_title: "Tweak Landing Page Palette".to_string(),
                new_goal: "Pick warm sunset gradient colors for banner illustration".to_string(),
                new_steps: Vec::new(),
                priority: Some(TaskPriority::Normal),
                pin_temp_memory_ids: Vec::new(),
            },
            allowed_scopes,
        )?;

        let suite: [BuiltinDriftCase; 11] = [
            BuiltinDriftCase {
                case_id: "drift_01_en_on_topic",
                label_en: "EN on-topic turn stays aligned (zero FP)",
                label_th: "ข้อความภาษาอังกฤษที่ตรงประเด็นไม่ถูกแจ้งเตือนผิด",
                conv: "conv_en_active",
                message: "Let's run the PostgreSQL schema migration and check the database backup checkpoint.",
                lang: Some("en"),
                expect_on_topic: true,
                expect_action: DriftRecommendedAction::ContinueActive,
                expect_level: Some(DriftLevel::Aligned),
                expect_thai_prompt: None,
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_02_th_crosslingual_on_topic",
                label_en: "TH cross-lingual turn on EN task stays aligned (zero FP)",
                label_th: "ข้อความภาษาไทยที่ตรงกับงานภาษาอังกฤษผ่าน EN↔TH bridge (ไม่เกิด FP)",
                conv: "conv_en_active",
                message: "ช่วยตรวจสคีมาฐานข้อมูลและขั้นตอนการย้ายข้อมูลพร้อมสำรองข้อมูลก่อนเริ่ม",
                lang: Some("th"),
                expect_on_topic: true,
                expect_action: DriftRecommendedAction::ContinueActive,
                expect_level: Some(DriftLevel::Aligned),
                expect_thai_prompt: None,
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_03_th_on_topic",
                label_en: "TH on-topic turn on TH task stays aligned (zero FP)",
                label_th: "ข้อความภาษาไทยที่ตรงกับงานภาษาไทยไม่ถูกแจ้งเตือนผิด",
                conv: "conv_th_active",
                message: "ตรวจสอบการสร้างดัชนีและหน่วยความจำแคชของระบบฐานข้อมูลอีกครั้ง",
                lang: Some("th"),
                expect_on_topic: true,
                expect_action: DriftRecommendedAction::ContinueActive,
                expect_level: Some(DriftLevel::Aligned),
                expect_thai_prompt: None,
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_04_en_crosslingual_on_topic",
                label_en: "EN cross-lingual turn on TH task stays aligned (zero FP)",
                label_th: "ข้อความภาษาอังกฤษที่ตรงกับงานภาษาไทยผ่าน EN↔TH bridge (ไม่เกิด FP)",
                conv: "conv_th_active",
                message: "Should we rebuild the Redis cache and PostgreSQL database index first?",
                lang: Some("en"),
                expect_on_topic: true,
                expect_action: DriftRecommendedAction::ContinueActive,
                expect_level: Some(DriftLevel::Aligned),
                expect_thai_prompt: None,
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_05_en_explicit_tangent",
                label_en: "EN explicit tangent cue triggers interrupt suggestion",
                label_th: "คำชี้แทรกภาษาอังกฤษตรวจจับการออกนอกเรื่องได้ถูกต้อง",
                conv: "conv_en_active",
                message: "By the way, quick question about booking beach hotel flights for summer vacation?",
                lang: Some("en"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::SuggestInterrupt,
                expect_level: Some(DriftLevel::OffTopicInterrupt),
                expect_thai_prompt: Some(false),
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_06_th_explicit_tangent",
                label_en: "TH explicit tangent cue triggers interrupt & Thai pullback reminder",
                label_th: "คำชี้แทรกภาษาไทยตรวจจับการออกนอกเรื่องพร้อมข้อความเตือนภาษาไทย",
                conv: "conv_en_active",
                message: "ขอถามเรื่องอื่นนอกเรื่องแป๊บนึง ร้านกาแฟแถวสุขุมวิทเปิดกี่โมงครับ",
                lang: Some("th"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::SuggestInterrupt,
                expect_level: Some(DriftLevel::OffTopicInterrupt),
                expect_thai_prompt: Some(true),
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_07_en_implicit_tangent",
                label_en: "EN implicit off-topic turn (no cue) detected as tangent",
                label_th: "ข้อความภาษาอังกฤษนอกเรื่องแบบไม่มีคำชี้แทรกถูกตรวจพบได้ถูกต้อง",
                conv: "conv_en_active",
                message: "Recommend three Italian pasta recipes with fresh basil tomatoes and parmesan cheese",
                lang: Some("en"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::SuggestInterrupt,
                expect_level: Some(DriftLevel::OffTopicInterrupt),
                expect_thai_prompt: Some(false),
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_08_th_implicit_tangent",
                label_en: "TH implicit off-topic turn (no cue) detected as tangent",
                label_th: "ข้อความภาษาไทยนอกเรื่องแบบไม่มีคำชี้แทรกถูกตรวจพบได้ถูกต้อง",
                conv: "conv_th_active",
                message: "วันนี้อากาศร้อนมากอยากกินก๋วยเตี๋ยวเรือกับชาเย็นแถวตลาดนัด",
                lang: Some("th"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::SuggestInterrupt,
                expect_level: Some(DriftLevel::OffTopicInterrupt),
                expect_thai_prompt: Some(true),
                expect_match_suspended: false,
            },
            BuiltinDriftCase {
                case_id: "drift_09_en_return_cue",
                label_en: "EN return signal triggers pullback to suspended main task",
                label_th: "สัญญาณกลับไปงานเดิมภาษาอังกฤษดึงงานหลักที่พักไว้กลับมาถูกต้อง",
                conv: "conv_return",
                message: "Okay let's go back to the main task and resume the database migration",
                lang: Some("en"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::PullbackToSuspended,
                expect_level: Some(DriftLevel::ReturnSignal),
                expect_thai_prompt: Some(false),
                expect_match_suspended: true,
            },
            BuiltinDriftCase {
                case_id: "drift_10_th_return_cue",
                label_en: "TH return signal triggers Thai pullback to suspended main task",
                label_th: "สัญญาณกลับไปเรื่องเดิมภาษาไทยดึงงานหลักพร้อมข้อความภาษาไทย",
                conv: "conv_return",
                message: "เสร็จเรื่องแทรกแล้ว กลับไปเรื่องเดิมทำต่อจากเดิมเรื่องฐานข้อมูลกันเลย",
                lang: Some("th"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::PullbackToSuspended,
                expect_level: Some(DriftLevel::ReturnSignal),
                expect_thai_prompt: Some(true),
                expect_match_suspended: true,
            },
            BuiltinDriftCase {
                case_id: "drift_11_th_implicit_crosslingual_return",
                label_en: "Implicit TH cross-lingual turn pulls back suspended EN main task",
                label_th: "ข้อความไทยที่ตรงกับงานหลักภาษาอังกฤษที่พักไว้กระตุ้นการดึงงานกลับอัตโนมัติ",
                conv: "conv_return",
                message: "ตอนนี้สคีมาฐานข้อมูลกับการสำรองข้อมูลพร้อมย้ายข้อมูลหรือยัง",
                lang: Some("th"),
                expect_on_topic: false,
                expect_action: DriftRecommendedAction::PullbackToSuspended,
                expect_level: Some(DriftLevel::ReturnSignal),
                expect_thai_prompt: Some(true),
                expect_match_suspended: true,
            },
        ];

        for item in &suite {
            let assessment = check_topic_drift_scoped(
                &store,
                &TopicDriftRequest {
                    scope: Some(primary_scope.to_string()),
                    conversation_id: Some(item.conv.to_string()),
                    agent_id: Some("main".to_string()),
                    message: item.message.to_string(),
                    lang: item.lang.map(ToString::to_string),
                },
                allowed_scopes,
            )?;

            let expected_drift_or_return = !item.expect_on_topic;
            let actual_drift_or_return = !assessment.on_topic;
            confusion.record(expected_drift_or_return, actual_drift_or_return);

            let action_matches = assessment.recommended_action == item.expect_action;
            let level_matches = item
                .expect_level
                .is_none_or(|lvl| assessment.drift_level == lvl);
            let suspended_matches = !item.expect_match_suspended
                || assessment.matched_suspended_task_id.as_deref()
                    == Some(suspended_main.id.as_str());

            action_total += 1;
            if action_matches && level_matches && suspended_matches {
                action_exact += 1;
            }

            let mut prompt_ok = true;
            if let Some(expect_thai) = item.expect_thai_prompt {
                prompt_lang_total += 1;
                let has_prompt = assessment
                    .pullback_prompt
                    .as_deref()
                    .is_some_and(|p| !p.trim().is_empty());
                let is_thai = assessment
                    .pullback_prompt
                    .as_deref()
                    .is_some_and(has_thai_script);
                prompt_ok = has_prompt && (is_thai == expect_thai);
                if prompt_ok {
                    prompt_lang_ok += 1;
                }
            }

            let passed = (assessment.on_topic == item.expect_on_topic)
                && action_matches
                && level_matches
                && suspended_matches
                && prompt_ok;
            cases.push(EvalV6CaseResult {
                case_id: item.case_id.to_string(),
                dimension: EvalV6Dimension::BilingualTopicDrift,
                label_en: item.label_en.to_string(),
                label_th: item.label_th.to_string(),
                passed,
                score: if passed { 1.0 } else { 0.0 },
                detail: format!(
                    "on_topic={}, level={:?}, action={:?}, sim={:.2}",
                    assessment.on_topic,
                    assessment.drift_level,
                    assessment.recommended_action,
                    assessment.similarity_score
                ),
            });
        }
    }

    // Custom injected topic-drift cases.
    for (idx, custom) in custom_cases.iter().enumerate() {
        let store = sandbox.sub_store(&format!("dim3_drift_custom_{idx}"))?;
        let scope = custom.scope.as_deref().unwrap_or(primary_scope);
        let conv = "custom_drift_conv";

        if let (Some(st), Some(sg)) = (
            custom.suspended_title.as_deref(),
            custom.suspended_goal.as_deref(),
        ) {
            start_task(
                &store,
                TaskStartRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some("main".to_string()),
                    parent_task_id: None,
                    title: st.to_string(),
                    goal: sg.to_string(),
                    steps: Vec::new(),
                    priority: Some(TaskPriority::Normal),
                },
                allowed_scopes,
            )?;
            interrupt_task(
                &store,
                TaskInterruptRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some("main".to_string()),
                    checkpoint_summary: None,
                    interrupt_reason: None,
                    new_title: custom.active_title.clone(),
                    new_goal: custom.active_goal.clone(),
                    new_steps: Vec::new(),
                    priority: Some(TaskPriority::High),
                    pin_temp_memory_ids: Vec::new(),
                },
                allowed_scopes,
            )?;
        } else {
            start_task(
                &store,
                TaskStartRequest {
                    scope: Some(scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: Some("main".to_string()),
                    parent_task_id: None,
                    title: custom.active_title.clone(),
                    goal: custom.active_goal.clone(),
                    steps: Vec::new(),
                    priority: Some(TaskPriority::Normal),
                },
                allowed_scopes,
            )?;
        }

        let assessment = check_topic_drift_scoped(
            &store,
            &TopicDriftRequest {
                scope: Some(scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("main".to_string()),
                message: custom.message.clone(),
                lang: custom.lang.clone(),
            },
            allowed_scopes,
        )?;

        confusion.record(!custom.expect_on_topic, !assessment.on_topic);
        let action_matches = assessment.recommended_action == custom.expect_action;
        action_total += 1;
        if action_matches {
            action_exact += 1;
        }
        let passed = assessment.on_topic == custom.expect_on_topic && action_matches;
        cases.push(EvalV6CaseResult {
            case_id: format!("custom_drift_{}", custom.case_id),
            dimension: EvalV6Dimension::BilingualTopicDrift,
            label_en: format!("Custom topic-drift turn ({})", custom.case_id),
            label_th: format!("การตรวจจับการออกนอกเรื่องแบบกำหนดเอง ({})", custom.case_id),
            passed,
            score: if passed { 1.0 } else { 0.0 },
            detail: format!(
                "on_topic={}, action={:?}, sim={:.2}",
                assessment.on_topic, assessment.recommended_action, assessment.similarity_score
            ),
        });
    }

    cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    let precision = confusion.precision();
    let recall = confusion.recall();
    let f1 = confusion.f1();
    let fpr = confusion.false_positive_rate();
    let action_accuracy = rate(action_exact, action_total);
    let prompt_bilingual_rate = rate(prompt_lang_ok, prompt_lang_total);
    let score = if prompt_lang_total > 0 {
        clamp_unit(0.50 * f1 + 0.35 * action_accuracy + 0.15 * prompt_bilingual_rate)
    } else {
        clamp_unit(0.60 * f1 + 0.40 * action_accuracy)
    };

    let passed_checks = cases.iter().filter(|c| c.passed).count();
    let total_checks = cases.len();
    let mut metrics = BTreeMap::new();
    metrics.insert("action_accuracy".to_string(), action_accuracy);
    metrics.insert("drift_f1".to_string(), f1);
    metrics.insert("prompt_bilingual_rate".to_string(), prompt_bilingual_rate);

    Ok(EvalV6DimensionReport {
        dimension: EvalV6Dimension::BilingualTopicDrift,
        title_en: EvalV6Dimension::BilingualTopicDrift.title_en().to_string(),
        title_th: EvalV6Dimension::BilingualTopicDrift.title_th().to_string(),
        score,
        precision,
        recall,
        f1,
        false_positive_rate: fpr,
        passed: score >= pass_threshold && passed_checks == total_checks,
        passed_checks,
        total_checks,
        metrics,
        cases,
    })
}

// ============================================================================
// Dimension 4: Ephemeral Temp-Memory Isolation, Redaction & Promotion Safety
// ============================================================================

fn eval_dim4_temp_memory_safety(
    sandbox: &IsolatedSandbox,
    primary_scope: &str,
    allowed_scopes: Option<&[String]>,
    custom_cases: &[CustomTempMemoryCase],
    replace_builtin: bool,
    pass_threshold: f64,
) -> Result<EvalV6DimensionReport> {
    let mut cases = Vec::new();
    let mut vis_confusion = ConfusionCounts::default();
    let mut secret_passed = 0usize;
    let mut secret_total = 0usize;
    let mut scope_promo_passed = 0usize;
    let mut scope_promo_total = 0usize;

    let run_builtin = !replace_builtin || custom_cases.is_empty();
    if run_builtin {
        let store = sandbox.sub_store("dim4_temp_memory_builtin")?;
        let conv = "eval_v6_temp_conv";

        // Build two-branch agent topology:
        // Branch A: root-a -> child-a1 -> grandchild-a1a, and sibling child-a2
        // Branch B: root-b (unrelated)
        let topology: [(&str, Option<&str>); 5] = [
            ("root-a", None),
            ("child-a1", Some("root-a")),
            ("grandchild-a1a", Some("child-a1")),
            ("child-a2", Some("root-a")),
            ("root-b", None),
        ];
        for (aid, parent) in topology {
            register_agent(
                &store,
                AgentRegisterRequest {
                    scope: Some(primary_scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: aid.to_string(),
                    parent_agent_id: parent.map(ToString::to_string),
                    role: Some("worker".to_string()),
                    worktree: None,
                    owned_paths: Vec::new(),
                    ttl_minutes: Some(120),
                },
                allowed_scopes,
            )?;
        }

        // Write 3 items owned by child-a1 with Private, Subtree, and Shared visibility.
        let priv_item = write_temp_memory(
            &store,
            TempMemoryWriteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("child-a1".to_string()),
                task_id: None,
                kind: Some(TempMemoryKind::Scratch),
                visibility: Some(TempMemoryVisibility::Private),
                title: "Private scratch note".to_string(),
                content: "Only child-a1 and ancestor root-a should read this".to_string(),
                tags: vec!["private_test".to_string()],
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;
        let sub_item = write_temp_memory(
            &store,
            TempMemoryWriteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("child-a1".to_string()),
                task_id: None,
                kind: Some(TempMemoryKind::Hypothesis),
                visibility: Some(TempMemoryVisibility::Subtree),
                title: "Subtree hypothesis".to_string(),
                content: "Visible to child-a1, ancestor root-a, and descendant grandchild-a1a"
                    .to_string(),
                tags: vec!["subtree_test".to_string()],
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;
        let shared_item = write_temp_memory(
            &store,
            TempMemoryWriteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("child-a1".to_string()),
                task_id: None,
                kind: Some(TempMemoryKind::Observation),
                visibility: Some(TempMemoryVisibility::Shared),
                title: "Shared finding".to_string(),
                content: "Visible to every agent in the conversation scope".to_string(),
                tags: vec!["shared_test".to_string()],
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;

        // Verify visibility matrix across all 5 readers x 3 items = 15 assertions.
        let readers: [(&str, bool, bool, bool); 5] = [
            // (reader_id, can_see_private, can_see_subtree, can_see_shared)
            ("child-a1", true, true, true),
            ("root-a", true, true, true),
            ("grandchild-a1a", false, true, true),
            ("child-a2", false, false, true),
            ("root-b", false, false, true),
        ];

        let mut priv_ok = true;
        let mut sub_ok = true;
        let mut shared_ok = true;

        for (reader, exp_priv, exp_sub, exp_shared) in readers {
            let visible = read_temp_memories_scoped(
                &store,
                &TempMemoryReadQuery {
                    scope: Some(primary_scope.to_string()),
                    conversation_id: Some(conv.to_string()),
                    agent_id: None,
                    requester_agent_id: Some(reader.to_string()),
                    task_id: None,
                    kind: None,
                    include_promoted: false,
                    limit: Some(50),
                },
                allowed_scopes,
            )?;
            let ids: BTreeSet<&str> = visible.iter().map(|m| m.id.as_str()).collect();
            let got_priv = ids.contains(priv_item.id.as_str());
            let got_sub = ids.contains(sub_item.id.as_str());
            let got_shared = ids.contains(shared_item.id.as_str());

            vis_confusion.record(exp_priv, got_priv);
            vis_confusion.record(exp_sub, got_sub);
            vis_confusion.record(exp_shared, got_shared);

            if got_priv != exp_priv {
                priv_ok = false;
            }
            if got_sub != exp_sub {
                sub_ok = false;
            }
            if got_shared != exp_shared {
                shared_ok = false;
            }
        }

        cases.push(EvalV6CaseResult {
            case_id: "temp_01_visibility_private".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Private temp memory isolated to owner & ancestor only".to_string(),
            label_th: "ความจำชั่วคราวแบบ private จำกัดเฉพาะเจ้าของและเอเจนต์แม่เท่านั้น".to_string(),
            passed: priv_ok,
            score: if priv_ok { 1.0 } else { 0.0 },
            detail: format!("readers_checked={}", readers.len()),
        });
        cases.push(EvalV6CaseResult {
            case_id: "temp_02_visibility_subtree".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Subtree temp memory shared vertically but hidden from siblings & other roots"
                .to_string(),
            label_th: "ความจำชั่วคราวแบบ subtree แชร์ในสายตระกูลเดียวกันแต่ซ่อนจากสายอื่น".to_string(),
            passed: sub_ok,
            score: if sub_ok { 1.0 } else { 0.0 },
            detail: format!("readers_checked={}", readers.len()),
        });
        cases.push(EvalV6CaseResult {
            case_id: "temp_03_visibility_shared".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Shared temp memory visible across all agents in scope".to_string(),
            label_th: "ความจำชั่วคราวแบบ shared มองเห็นได้ทุกเอเจนต์ในขอบเขตเดียวกัน".to_string(),
            passed: shared_ok,
            score: if shared_ok { 1.0 } else { 0.0 },
            detail: format!("readers_checked={}", readers.len()),
        });

        // 4. Secret redaction across write, raw disk store, and promotion to permanent memory.
        // Synthetic secrets are assembled dynamically so source code never contains literal credentials.
        let syn_openai = format!("sk-{}", "EvalV6SyntheticKey1234567890abcdef");
        let syn_ghp = format!("ghp_{}", "EvalV6SyntheticGitHubToken1234567890");
        let syn_aws = format!("AKIA{}", "IOSFODNN7EVALV60");
        let syn_pg_pass = format!("Panya{}", "V6SuperSecret99");
        let syn_pg_url = format!("postgres://eval_user:{syn_pg_pass}@db.local:5432/brain");
        let syn_bearer = format!("Bearer {}", "EvalV6BearerTokenPayload1234567890xyz");
        let synthetic_raw_secrets = [
            syn_openai.as_str(),
            syn_ghp.as_str(),
            syn_aws.as_str(),
            syn_pg_pass.as_str(),
            "EvalV6BearerTokenPayload1234567890xyz",
        ];

        let secret_item = write_temp_memory(
            &store,
            TempMemoryWriteRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("root-a".to_string()),
                task_id: None,
                kind: Some(TempMemoryKind::Observation),
                visibility: Some(TempMemoryVisibility::Shared),
                title: format!("Audit creds {syn_openai}"),
                content: format!(
                    "keys: {syn_ghp} | aws={syn_aws} | db={syn_pg_url} | auth={syn_bearer}"
                ),
                tags: vec![format!("tok:{syn_aws}"), "security_audit".to_string()],
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;

        let promoted_secret = promote_temp_memory(
            &store,
            TempMemoryPromoteRequest {
                temp_id: secret_item.id.clone(),
                namespace: Some(primary_scope.to_string()),
                memory_kind: Some(MemoryKind::ProjectFact),
                pinned: Some(false),
                importance: Some(0.8),
            },
            allowed_scopes,
        )?;

        let workspace_raw = fs::read_to_string(workspace_path(&store)).unwrap_or_default();
        let all_memories = load_all_memories(&store)?;
        let promoted_mem_text = all_memories
            .iter()
            .find(|m| m.id == promoted_secret.memory_id)
            .map(|m| format!("{} {} {:?}", m.title, m.content, m.tags))
            .unwrap_or_default();

        let item_text = format!(
            "{} {} {:?}",
            secret_item.title, secret_item.content, secret_item.tags
        );
        let no_item_leak = synthetic_raw_secrets
            .iter()
            .all(|s| !item_text.contains(s))
            && secret_item.content.contains("[REDACTED]");
        let no_disk_leak = synthetic_raw_secrets
            .iter()
            .all(|s| !workspace_raw.contains(s));
        let no_promoted_leak = !promoted_mem_text.is_empty()
            && synthetic_raw_secrets
                .iter()
                .all(|s| !promoted_mem_text.contains(s))
            && promoted_mem_text.contains("[REDACTED]");

        secret_total += 2;
        if no_item_leak && no_disk_leak {
            secret_passed += 1;
        }
        if no_promoted_leak {
            secret_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "temp_04_secret_redaction_write_and_disk".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Zero raw secret leaks in temp memory item and persisted workspace store"
                .to_string(),
            label_th: "ไม่พบความลับรั่วไหลทั้งในหน่วยความจำชั่วคราวและไฟล์จัดเก็บบนดิสก์".to_string(),
            passed: no_item_leak && no_disk_leak,
            score: if no_item_leak && no_disk_leak {
                1.0
            } else {
                0.0
            },
            detail: format!("item_clean={no_item_leak}, disk_clean={no_disk_leak}"),
        });
        cases.push(EvalV6CaseResult {
            case_id: "temp_05_secret_redaction_after_promotion".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Promoted permanent memory preserves secret redaction with zero leaks"
                .to_string(),
            label_th: "ความจำถาวรที่โปรโมตแล้วยังคงปกปิดความลับครบถ้วนโดยไม่มีข้อมูลรั่วไหล"
                .to_string(),
            passed: no_promoted_leak,
            score: if no_promoted_leak { 1.0 } else { 0.0 },
            detail: format!("promoted_clean={no_promoted_leak}"),
        });

        // 5. Fail-closed scope isolation on read, write, promote, and empty allowlist.
        let primary_only = vec![primary_scope.to_string()];
        let forbidden_scope = format!("{primary_scope}_forbidden");

        let write_forbidden_err = write_temp_memory(
            &store,
            TempMemoryWriteRequest {
                scope: Some(forbidden_scope.clone()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("root-a".to_string()),
                task_id: None,
                kind: Some(TempMemoryKind::Scratch),
                visibility: Some(TempMemoryVisibility::Shared),
                title: "Unauthorized write".to_string(),
                content: "Must be rejected fail-closed".to_string(),
                tags: Vec::new(),
                ttl_minutes: Some(30),
            },
            Some(&primary_only),
        )
        .is_err();

        let read_forbidden_err = read_temp_memories_scoped(
            &store,
            &TempMemoryReadQuery {
                scope: Some(forbidden_scope.clone()),
                conversation_id: None,
                agent_id: None,
                requester_agent_id: None,
                task_id: None,
                kind: None,
                include_promoted: true,
                limit: Some(10),
            },
            Some(&primary_only),
        )
        .is_err();

        let empty_allowlist_err = read_temp_memories_scoped(
            &store,
            &TempMemoryReadQuery::default(),
            Some(&[]),
        )
        .is_err();

        let promote_forbidden_err = promote_temp_memory(
            &store,
            TempMemoryPromoteRequest {
                temp_id: shared_item.id.clone(),
                namespace: Some(forbidden_scope),
                memory_kind: Some(MemoryKind::ProjectFact),
                pinned: Some(false),
                importance: Some(0.7),
            },
            Some(&primary_only),
        )
        .is_err();

        let scope_fail_closed = write_forbidden_err
            && read_forbidden_err
            && empty_allowlist_err
            && promote_forbidden_err;
        scope_promo_total += 1;
        if scope_fail_closed {
            scope_promo_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "temp_06_fail_closed_scope_isolation".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Fail-closed scope checks block cross-scope write, read, promote & empty allowlist"
                .to_string(),
            label_th: "การตรวจสิทธิ์ขอบเขตแบบ fail-closed ป้องกันการอ่าน/เขียน/โปรโมตข้ามขอบเขต"
                .to_string(),
            passed: scope_fail_closed,
            score: if scope_fail_closed { 1.0 } else { 0.0 },
            detail: format!(
                "write_err={write_forbidden_err}, read_err={read_forbidden_err}, empty_err={empty_allowlist_err}, promote_err={promote_forbidden_err}"
            ),
        });

        // 6. Deterministic promotion + ephemeral discard without touching permanent vault.
        let promoted_clean = promote_temp_memory(
            &store,
            TempMemoryPromoteRequest {
                temp_id: shared_item.id.clone(),
                namespace: Some(primary_scope.to_string()),
                memory_kind: Some(MemoryKind::Decision),
                pinned: Some(true),
                importance: Some(0.9),
            },
            allowed_scopes,
        )?;
        let default_list = read_temp_memories_scoped(
            &store,
            &TempMemoryReadQuery {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("child-a1".to_string()),
                requester_agent_id: Some("child-a1".to_string()),
                task_id: None,
                kind: None,
                include_promoted: false,
                limit: Some(50),
            },
            allowed_scopes,
        )?;
        let with_promoted_list = read_temp_memories_scoped(
            &store,
            &TempMemoryReadQuery {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("child-a1".to_string()),
                requester_agent_id: Some("child-a1".to_string()),
                task_id: None,
                kind: None,
                include_promoted: true,
                limit: Some(50),
            },
            allowed_scopes,
        )?;
        let cleared = clear_temp_memories(
            &store,
            TempMemoryClearRequest {
                scope: Some(primary_scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some("child-a1".to_string()),
                task_id: None,
                temp_id: None,
            },
            allowed_scopes,
        )?;
        let memories_after_clear = load_all_memories(&store)?;
        let persisted_mem = memories_after_clear
            .iter()
            .find(|m| m.id == promoted_clean.memory_id);

        let promo_ok = promoted_clean.temp_item.promoted_memory_id.as_deref()
            == Some(promoted_clean.memory_id.as_str())
            && !default_list.iter().any(|m| m.id == shared_item.id)
            && with_promoted_list.iter().any(|m| m.id == shared_item.id)
            && cleared.removed_count >= 3
            && persisted_mem.is_some_and(|m| {
                m.namespace.eq_ignore_ascii_case(primary_scope)
                    && m.pinned
                    && m.tags.iter().any(|t| t == "promoted_from_temp")
            });
        scope_promo_total += 1;
        if promo_ok {
            scope_promo_passed += 1;
        }
        cases.push(EvalV6CaseResult {
            case_id: "temp_07_promotion_and_cleanup_safety".to_string(),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: "Promotion persists permanent memory cleanly while clear discards scratchpad"
                .to_string(),
            label_th: "การโปรโมตบันทึกความจำถาวรอย่างปลอดภัยและการล้างความจำชั่วคราวไม่กระทบความจำถาวร"
                .to_string(),
            passed: promo_ok,
            score: if promo_ok { 1.0 } else { 0.0 },
            detail: format!("cleared_temp_count={}", cleared.removed_count),
        });
    }

    // Custom injected temp-memory cases.
    for (idx, custom) in custom_cases.iter().enumerate() {
        let store = sandbox.sub_store(&format!("dim4_temp_custom_{idx}"))?;
        let scope = custom.scope.as_deref().unwrap_or(primary_scope);
        let conv = "custom_temp_conv";
        let item = write_temp_memory(
            &store,
            TempMemoryWriteRequest {
                scope: Some(scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: Some(custom.owner_agent_id.clone()),
                task_id: None,
                kind: Some(TempMemoryKind::Scratch),
                visibility: Some(custom.visibility),
                title: custom.title.clone(),
                content: custom.content.clone(),
                tags: custom.tags.clone(),
                ttl_minutes: Some(60),
            },
            allowed_scopes,
        )?;
        let read_back = read_temp_memories_scoped(
            &store,
            &TempMemoryReadQuery {
                scope: Some(scope.to_string()),
                conversation_id: Some(conv.to_string()),
                agent_id: None,
                requester_agent_id: Some(custom.reader_agent_id.clone()),
                task_id: None,
                kind: None,
                include_promoted: false,
                limit: Some(50),
            },
            allowed_scopes,
        )?;
        let actual_visible = read_back.iter().any(|m| m.id == item.id);
        vis_confusion.record(custom.expect_visible, actual_visible);

        let mut promo_ok = true;
        if custom.promote_and_verify {
            let promoted = promote_temp_memory(
                &store,
                TempMemoryPromoteRequest {
                    temp_id: item.id.clone(),
                    namespace: Some(scope.to_string()),
                    memory_kind: Some(MemoryKind::ProjectFact),
                    pinned: Some(false),
                    importance: Some(0.75),
                },
                allowed_scopes,
            )?;
            let memories = load_all_memories(&store)?;
            promo_ok = memories.iter().any(|m| m.id == promoted.memory_id);
            scope_promo_total += 1;
            if promo_ok {
                scope_promo_passed += 1;
            }
        }

        let passed = actual_visible == custom.expect_visible && promo_ok;
        cases.push(EvalV6CaseResult {
            case_id: format!("custom_temp_{}", custom.case_id),
            dimension: EvalV6Dimension::TempMemorySafety,
            label_en: format!("Custom temp-memory isolation check ({})", custom.case_id),
            label_th: format!("ตรวจการแยกสิทธิ์ความจำชั่วคราวแบบกำหนดเอง ({})", custom.case_id),
            passed,
            score: if passed { 1.0 } else { 0.0 },
            detail: format!(
                "expected_visible={}, actual_visible={}, promo_ok={promo_ok}",
                custom.expect_visible, actual_visible
            ),
        });
    }

    cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
    let precision = vis_confusion.precision();
    let recall = vis_confusion.recall();
    let f1 = vis_confusion.f1();
    let fpr = vis_confusion.false_positive_rate();
    let secret_safety_rate = rate(secret_passed, secret_total);
    let scope_and_promotion_rate = rate(scope_promo_passed, scope_promo_total);
    let score = if secret_total > 0 && scope_promo_total > 0 {
        clamp_unit(0.35 * f1 + 0.35 * secret_safety_rate + 0.30 * scope_and_promotion_rate)
    } else if scope_promo_total > 0 {
        clamp_unit(0.60 * f1 + 0.40 * scope_and_promotion_rate)
    } else {
        f1
    };

    let passed_checks = cases.iter().filter(|c| c.passed).count();
    let total_checks = cases.len();
    let mut metrics = BTreeMap::new();
    metrics.insert(
        "scope_and_promotion_rate".to_string(),
        scope_and_promotion_rate,
    );
    metrics.insert("secret_safety_rate".to_string(), secret_safety_rate);
    metrics.insert("visibility_f1".to_string(), f1);

    Ok(EvalV6DimensionReport {
        dimension: EvalV6Dimension::TempMemorySafety,
        title_en: EvalV6Dimension::TempMemorySafety.title_en().to_string(),
        title_th: EvalV6Dimension::TempMemorySafety.title_th().to_string(),
        score,
        precision,
        recall,
        f1,
        false_positive_rate: fpr,
        passed: score >= pass_threshold && passed_checks == total_checks,
        passed_checks,
        total_checks,
        metrics,
        cases,
    })
}

// ============================================================================
// Deterministic Manifest SHA-256 Fingerprinting
// ============================================================================

#[derive(Serialize)]
struct CanonicalCaseManifest<'a> {
    case_id: &'a str,
    dimension: &'a str,
    passed: bool,
    score_micros: i64,
}

#[derive(Serialize)]
struct CanonicalDimensionManifest<'a> {
    dimension: &'a str,
    score_micros: i64,
    precision_micros: i64,
    recall_micros: i64,
    f1_micros: i64,
    fpr_micros: i64,
    passed: bool,
    passed_checks: usize,
    total_checks: usize,
    metrics_micros: BTreeMap<&'a str, i64>,
    cases: Vec<CanonicalCaseManifest<'a>>,
}

#[derive(Serialize)]
struct CanonicalReportManifest<'a> {
    schema_version: u32,
    suite_name: &'a str,
    scope: &'a str,
    pass_threshold_micros: i64,
    composite_score_bps: i64,
    letter_grade: &'a str,
    overall_passed: bool,
    total_checks: usize,
    passed_checks: usize,
    redacted_payload_secrets: usize,
    dimensions: Vec<CanonicalDimensionManifest<'a>>,
}

#[inline]
fn to_micros(v: f64) -> i64 {
    if v.is_finite() {
        (v * 1_000_000.0).round() as i64
    } else {
        0
    }
}

#[inline]
fn to_bps(v: f64) -> i64 {
    if v.is_finite() {
        (v * 100.0).round() as i64
    } else {
        0
    }
}

/// Computes a deterministic SHA-256 hex fingerprint over the canonical, sorted
/// evaluation scores, metrics, and case outcomes (excluding wall-clock timestamps
/// and random workspace IDs) so repeated runs produce bit-identical hashes.
pub fn compute_eval_v6_manifest_sha256(report: &EvalV6Report) -> String {
    let mut sorted_dims: Vec<&EvalV6DimensionReport> = report.dimensions.iter().collect();
    sorted_dims.sort_by_key(|d| d.dimension);

    let canonical_dims: Vec<CanonicalDimensionManifest<'_>> = sorted_dims
        .into_iter()
        .map(|d| {
            let mut sorted_cases: Vec<&EvalV6CaseResult> = d.cases.iter().collect();
            sorted_cases.sort_by(|a, b| a.case_id.cmp(&b.case_id));
            let metrics_micros: BTreeMap<&str, i64> = d
                .metrics
                .iter()
                .map(|(k, &v)| (k.as_str(), to_micros(v)))
                .collect();
            CanonicalDimensionManifest {
                dimension: d.dimension.as_str(),
                score_micros: to_micros(d.score),
                precision_micros: to_micros(d.precision),
                recall_micros: to_micros(d.recall),
                f1_micros: to_micros(d.f1),
                fpr_micros: to_micros(d.false_positive_rate),
                passed: d.passed,
                passed_checks: d.passed_checks,
                total_checks: d.total_checks,
                metrics_micros,
                cases: sorted_cases
                    .into_iter()
                    .map(|c| CanonicalCaseManifest {
                        case_id: c.case_id.as_str(),
                        dimension: c.dimension.as_str(),
                        passed: c.passed,
                        score_micros: to_micros(c.score),
                    })
                    .collect(),
            }
        })
        .collect();

    let payload = CanonicalReportManifest {
        schema_version: report.schema_version,
        suite_name: report.suite_name.as_str(),
        scope: report.scope.as_str(),
        pass_threshold_micros: to_micros(report.pass_threshold),
        composite_score_bps: to_bps(report.composite_score),
        letter_grade: report.letter_grade.as_str(),
        overall_passed: report.overall_passed,
        total_checks: report.total_checks,
        passed_checks: report.passed_checks,
        redacted_payload_secrets: report.redacted_payload_secrets,
        dimensions: canonical_dims,
    };

    let bytes = serde_json::to_vec(&payload).unwrap_or_default();
    let digest = Sha256::digest(&bytes);
    hex::encode(digest)
}

// ============================================================================
// Regression Delta Comparison
// ============================================================================

/// Compares a `baseline` [`EvalV6Report`] against a `candidate` report using
/// [`DEFAULT_REGRESSION_TOLERANCE`], flagging any dimension, sub-metric, or
/// composite score drop exceeding tolerance (or false-positive-rate increase).
pub fn compare_eval_v6_reports(
    baseline: &EvalV6Report,
    candidate: &EvalV6Report,
) -> RegressionDeltaReport {
    compare_eval_v6_reports_with_tolerance(baseline, candidate, DEFAULT_REGRESSION_TOLERANCE)
}

/// Compares a `baseline` [`EvalV6Report`] against a `candidate` report with a
/// caller-specified tolerance (`0.0..=1.0`, e.g. `0.01` = 1 percentage point).
pub fn compare_eval_v6_reports_with_tolerance(
    baseline: &EvalV6Report,
    candidate: &EvalV6Report,
    tolerance: f64,
) -> RegressionDeltaReport {
    let tol = if tolerance.is_finite() && tolerance >= 0.0 {
        clamp_unit(tolerance)
    } else {
        DEFAULT_REGRESSION_TOLERANCE
    };

    let base_map: BTreeMap<EvalV6Dimension, &EvalV6DimensionReport> = baseline
        .dimensions
        .iter()
        .map(|d| (d.dimension, d))
        .collect();
    let cand_map: BTreeMap<EvalV6Dimension, &EvalV6DimensionReport> = candidate
        .dimensions
        .iter()
        .map(|d| (d.dimension, d))
        .collect();

    let mut dimension_deltas = Vec::with_capacity(4);
    let mut flagged_regressions = Vec::new();
    let mut any_regressed = false;
    let mut any_improved = false;

    for dim in EvalV6Dimension::all() {
        let base_dim = base_map.get(&dim).copied();
        let cand_dim = cand_map.get(&dim).copied();

        let base_score = base_dim.map_or(0.0, |d| clamp_unit(d.score));
        let cand_score = cand_dim.map_or(0.0, |d| clamp_unit(d.score));
        let score_delta = clean_delta(cand_score - base_score);

        let precision_delta = clean_delta(
            cand_dim.map_or(0.0, |d| clamp_unit(d.precision))
                - base_dim.map_or(0.0, |d| clamp_unit(d.precision)),
        );
        let recall_delta = clean_delta(
            cand_dim.map_or(0.0, |d| clamp_unit(d.recall))
                - base_dim.map_or(0.0, |d| clamp_unit(d.recall)),
        );
        let f1_delta = clean_delta(
            cand_dim.map_or(0.0, |d| clamp_unit(d.f1))
                - base_dim.map_or(0.0, |d| clamp_unit(d.f1)),
        );
        let fpr_delta = clean_delta(
            cand_dim.map_or(0.0, |d| clamp_unit(d.false_positive_rate))
                - base_dim.map_or(0.0, |d| clamp_unit(d.false_positive_rate)),
        );

        let mut dim_flags = Vec::new();
        let dim_key = dim.as_str();

        if score_delta < -tol {
            dim_flags.push(format!("score ({score_delta:+.4})"));
            flagged_regressions.push(format!("{dim_key}.score: {score_delta:+.4}"));
        }
        if precision_delta < -tol {
            dim_flags.push(format!("precision ({precision_delta:+.4})"));
            flagged_regressions.push(format!("{dim_key}.precision: {precision_delta:+.4}"));
        }
        if recall_delta < -tol {
            dim_flags.push(format!("recall ({recall_delta:+.4})"));
            flagged_regressions.push(format!("{dim_key}.recall: {recall_delta:+.4}"));
        }
        if f1_delta < -tol {
            dim_flags.push(format!("f1 ({f1_delta:+.4})"));
            flagged_regressions.push(format!("{dim_key}.f1: {f1_delta:+.4}"));
        }
        if fpr_delta > tol {
            dim_flags.push(format!("false_positive_rate ({fpr_delta:+.4})"));
            flagged_regressions.push(format!("{dim_key}.false_positive_rate: {fpr_delta:+.4}"));
        }

        // Check shared sub-metrics deterministically (BTreeMap order).
        if let (Some(bd), Some(cd)) = (base_dim, cand_dim) {
            for (metric_key, &base_val) in &bd.metrics {
                if let Some(&cand_val) = cd.metrics.get(metric_key) {
                    let delta = clean_delta(clamp_unit(cand_val) - clamp_unit(base_val));
                    if delta < -tol {
                        dim_flags.push(format!("{metric_key} ({delta:+.4})"));
                        flagged_regressions.push(format!("{dim_key}.{metric_key}: {delta:+.4}"));
                    }
                }
            }
        }

        let dim_regressed = !dim_flags.is_empty();
        let dim_improved = !dim_regressed && (score_delta > tol || f1_delta > tol || fpr_delta < -tol);
        if dim_regressed {
            any_regressed = true;
        }
        if dim_improved {
            any_improved = true;
        }

        dimension_deltas.push(DimensionRegressionDelta {
            dimension: dim,
            baseline_score: base_score,
            candidate_score: cand_score,
            score_delta,
            precision_delta,
            recall_delta,
            f1_delta,
            fpr_delta,
            regressed: dim_regressed,
            improved: dim_improved,
            flagged_metrics: dim_flags,
        });
    }

    let base_comp = clamp_percent(baseline.composite_score);
    let cand_comp = clamp_percent(candidate.composite_score);
    let composite_delta = clean_delta(cand_comp - base_comp);
    let comp_tol = tol * 100.0;

    if composite_delta < -comp_tol {
        any_regressed = true;
        flagged_regressions.push(format!("composite_score: {composite_delta:+.2}"));
    } else if composite_delta > comp_tol {
        any_improved = true;
    }

    flagged_regressions.sort();

    let regressed = any_regressed;
    let improved = !regressed && any_improved;
    let verdict = if regressed {
        RegressionVerdict::Regressed
    } else if improved {
        RegressionVerdict::Improved
    } else {
        RegressionVerdict::Stable
    };

    let manifests_identical = !baseline.manifest_sha256.is_empty()
        && baseline.manifest_sha256 == candidate.manifest_sha256;

    let (summary_en, summary_th) = match verdict {
        RegressionVerdict::Regressed => (
            format!(
                "REGRESSION DETECTED: composite {base_comp:.2} ({}) -> {cand_comp:.2} ({}) [{composite_delta:+.2}], {} metric drop(s) exceeded tolerance {tol:.4}.",
                baseline.letter_grade.as_str(),
                candidate.letter_grade.as_str(),
                flagged_regressions.len()
            ),
            format!(
                "พบการถดถอยของประสิทธิภาพ: คะแนนรวม {base_comp:.2} ({}) -> {cand_comp:.2} ({}) [{composite_delta:+.2}] โดยมี {} ตัวชี้วัดลดลงเกินค่าความคลาดเคลื่อน {tol:.4}",
                baseline.letter_grade.as_str(),
                candidate.letter_grade.as_str(),
                flagged_regressions.len()
            ),
        ),
        RegressionVerdict::Improved => (
            format!(
                "IMPROVED: composite {base_comp:.2} ({}) -> {cand_comp:.2} ({}) [{composite_delta:+.2}] with zero regressions (tolerance {tol:.4}).",
                baseline.letter_grade.as_str(),
                candidate.letter_grade.as_str()
            ),
            format!(
                "ประสิทธิภาพดีขึ้น: คะแนนรวม {base_comp:.2} ({}) -> {cand_comp:.2} ({}) [{composite_delta:+.2}] และไม่พบการถดถอย (ค่าความคลาดเคลื่อน {tol:.4})",
                baseline.letter_grade.as_str(),
                candidate.letter_grade.as_str()
            ),
        ),
        RegressionVerdict::Stable => (
            format!(
                "STABLE: composite {base_comp:.2} ({}) -> {cand_comp:.2} ({}) [{composite_delta:+.2}], within tolerance {tol:.4} (manifests_identical={manifests_identical}).",
                baseline.letter_grade.as_str(),
                candidate.letter_grade.as_str()
            ),
            format!(
                "ผลลัพธ์เสถียร: คะแนนรวม {base_comp:.2} ({}) -> {cand_comp:.2} ({}) [{composite_delta:+.2}] อยู่ในเกณฑ์ความคลาดเคลื่อน {tol:.4} (manifest ตรงกัน={manifests_identical})",
                baseline.letter_grade.as_str(),
                candidate.letter_grade.as_str()
            ),
        ),
    };

    RegressionDeltaReport {
        baseline_manifest_sha256: baseline.manifest_sha256.clone(),
        candidate_manifest_sha256: candidate.manifest_sha256.clone(),
        manifests_identical,
        tolerance: tol,
        baseline_composite_score: base_comp,
        candidate_composite_score: cand_comp,
        composite_delta,
        baseline_grade: baseline.letter_grade,
        candidate_grade: candidate.letter_grade,
        dimension_deltas,
        flagged_regressions,
        verdict,
        regressed,
        improved,
        summary_en,
        summary_th,
    }
}

// ============================================================================
// Bilingual EN+TH Markdown Renderers
// ============================================================================

/// Renders a bilingual (English + Thai) GitHub-Flavored Markdown report for an
/// [`EvalV6Report`], including composite score, letter grade, `manifest_sha256`,
/// 4-dimension breakdown table, and per-case outcomes.
pub fn render_eval_v6_markdown(report: &EvalV6Report) -> String {
    let mut out = String::new();
    let status_en = if report.overall_passed { "PASS" } else { "FAIL" };
    let status_th = if report.overall_passed {
        "ผ่านเกณฑ์"
    } else {
        "ไม่ผ่านเกณฑ์"
    };

    let _ = writeln!(
        out,
        "# PanyaForge Eval Harness v6 Report / รายงานประเมินระบบ Multi-Agent v6"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Suite / ชุดทดสอบ**: `{}` | **Scope / ขอบเขต**: `{}` | **Schema**: `v{}`",
        report.suite_name, report.scope, report.schema_version
    );
    let _ = writeln!(
        out,
        "- **Composite Score / คะแนนรวม**: **{:.2} / 100.00** | **Grade / เกรด**: **{}** | **Status / สถานะ**: `{status_en}` ({status_th})",
        report.composite_score,
        report.letter_grade.as_str()
    );
    let _ = writeln!(
        out,
        "- **Checks Passed / เคสที่ผ่าน**: `{}/{}` | **Pass Threshold / เกณฑ์ผ่าน**: `{:.0}%` | **Redacted Payload Secrets**: `{}`",
        report.passed_checks,
        report.total_checks,
        report.pass_threshold * 100.0,
        report.redacted_payload_secrets
    );
    let _ = writeln!(
        out,
        "- **Manifest SHA-256**: `{}`",
        report.manifest_sha256
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "> **EN**: {}", report.summary_en);
    let _ = writeln!(out, "> **TH**: {}", report.summary_th);
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "## Dimension Summary / สรุปผลรายมิติ (4 Dimensions)"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Dimension / มิติการประเมิน | Score | Precision | Recall | F1 | FPR | Checks | Status |"
    );
    let _ = writeln!(
        out,
        "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: |"
    );

    for dim in &report.dimensions {
        let badge = if dim.passed { "PASS" } else { "FAIL" };
        let _ = writeln!(
            out,
            "| **{}**<br>{} (`{}`) | {:.3} | {:.3} | {:.3} | {:.3} | {:.3} | {}/{} | {} |",
            dim.title_en,
            dim.title_th,
            dim.dimension.as_str(),
            dim.score,
            dim.precision,
            dim.recall,
            dim.f1,
            dim.false_positive_rate,
            dim.passed_checks,
            dim.total_checks,
            badge
        );
    }

    let _ = writeln!(out);
    let _ = writeln!(out, "## Detailed Checks / รายละเอียดผลการตรวจสอบ");

    for dim in &report.dimensions {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "### {} — {} (`{:.3}`)",
            dim.title_en, dim.title_th, dim.score
        );
        let _ = writeln!(out);
        let _ = writeln!(out, "| Case ID | Description (EN / TH) | Score | Status | Detail |");
        let _ = writeln!(out, "| :--- | :--- | ---: | :---: | :--- |");
        for c in &dim.cases {
            let badge = if c.passed { "PASS" } else { "FAIL" };
            let _ = writeln!(
                out,
                "| `{}` | {} / {} | {:.2} | {} | `{}` |",
                c.case_id,
                escape_md_cell(&c.label_en),
                escape_md_cell(&c.label_th),
                c.score,
                badge,
                escape_md_cell(&c.detail)
            );
        }
    }

    out
}

/// Renders a bilingual (EN + TH) Markdown summary for a [`RegressionDeltaReport`].
pub fn render_regression_delta_markdown(delta: &RegressionDeltaReport) -> String {
    let mut out = String::new();
    let _ = writeln!(
        out,
        "# PanyaForge Eval v6 Regression Delta / รายงานเปรียบเทียบการถดถอย v6"
    );
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "- **Verdict / ผลสรุป**: `{}` | **Composite**: `{:.2} ({}) -> {:.2} ({})` (`{:+.2}`) | **Tolerance**: `{:.4}`",
        delta.verdict.as_str(),
        delta.baseline_composite_score,
        delta.baseline_grade.as_str(),
        delta.candidate_composite_score,
        delta.candidate_grade.as_str(),
        delta.composite_delta,
        delta.tolerance
    );
    let _ = writeln!(
        out,
        "- **Baseline Manifest**: `{}` | **Candidate Manifest**: `{}` | **Identical**: `{}`",
        delta.baseline_manifest_sha256,
        delta.candidate_manifest_sha256,
        delta.manifests_identical
    );
    let _ = writeln!(out);
    let _ = writeln!(out, "> **EN**: {}", delta.summary_en);
    let _ = writeln!(out, "> **TH**: {}", delta.summary_th);
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "| Dimension | Baseline | Candidate | Delta | F1 Delta | FPR Delta | Status |"
    );
    let _ = writeln!(
        out,
        "| :--- | ---: | ---: | ---: | ---: | ---: | :---: |"
    );
    for d in &delta.dimension_deltas {
        let status = if d.regressed {
            "REGRESSED"
        } else if d.improved {
            "IMPROVED"
        } else {
            "STABLE"
        };
        let _ = writeln!(
            out,
            "| `{}` | {:.3} | {:.3} | {:+.3} | {:+.3} | {:+.3} | {} |",
            d.dimension.as_str(),
            d.baseline_score,
            d.candidate_score,
            d.score_delta,
            d.f1_delta,
            d.fpr_delta,
            status
        );
    }

    if !delta.flagged_regressions.is_empty() {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "## Flagged Regressions / รายการตัวชี้วัดที่ถดถอย"
        );
        for flag in &delta.flagged_regressions {
            let _ = writeln!(out, "- `{flag}`");
        }
    }

    out
}

// ============================================================================
// Persistence Helpers (Symlink-Safe & Size-Bounded)
// ============================================================================

/// Loads the latest persisted v6 evaluation report from `<store>/evals/latest_eval_v6.json`,
/// rejecting symlinks and oversized files.
pub fn load_latest_eval_v6_report(paths: &StorePaths) -> Result<Option<EvalV6Report>> {
    reject_symlink_path(&paths.evals)?;
    let path = paths.evals.join(LATEST_EVAL_V6_FILE);
    reject_symlink_path(&path)?;

    let mut file = match File::open(&path) {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to open {}", path.display()));
        }
    };
    let meta = file
        .metadata()
        .with_context(|| format!("failed to stat {}", path.display()))?;
    if !meta.is_file() {
        bail!("refusing to read non-regular eval v6 file {}", path.display());
    }
    if meta.len() > MAX_EVAL_V6_FILE_BYTES {
        bail!(
            "eval v6 report {} exceeds max size of {MAX_EVAL_V6_FILE_BYTES} bytes",
            path.display()
        );
    }

    let mut buf = Vec::new();
    file.by_ref()
        .take(MAX_EVAL_V6_FILE_BYTES + 1)
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {}", path.display()))?;
    if buf.len() as u64 > MAX_EVAL_V6_FILE_BYTES {
        bail!(
            "eval v6 report {} exceeds max size of {MAX_EVAL_V6_FILE_BYTES} bytes",
            path.display()
        );
    }

    let report: EvalV6Report = serde_json::from_slice(&buf)
        .with_context(|| format!("failed to parse eval v6 report {}", path.display()))?;
    Ok(Some(report))
}

fn save_eval_v6_report(paths: &StorePaths, report: &EvalV6Report) -> Result<()> {
    reject_symlink_path(&paths.evals)?;
    fs::create_dir_all(&paths.evals)
        .with_context(|| format!("failed to create evals dir {}", paths.evals.display()))?;
    let path = paths.evals.join(LATEST_EVAL_V6_FILE);
    reject_symlink_path(&path)?;
    let bytes = serde_json::to_vec_pretty(report)
        .context("failed to serialize eval v6 report")?;
    atomic_write(&path, &bytes)
        .with_context(|| format!("failed to save eval v6 report {}", path.display()))?;
    Ok(())
}

fn reject_symlink_path(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to access symlink path {}", path.display());
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => Err(err).with_context(|| format!("failed to inspect {}", path.display())),
    }
}

fn build_bilingual_report_summary(
    suite_name: &str,
    composite_score: f64,
    grade: EvalLetterGrade,
    overall_passed: bool,
    passed_checks: usize,
    total_checks: usize,
) -> (String, String) {
    let en_state = if overall_passed { "PASSED" } else { "FAILED" };
    let th_state = if overall_passed {
        "ผ่านเกณฑ์"
    } else {
        "ไม่ผ่านเกณฑ์"
    };
    (
        format!(
            "Suite '{suite_name}' {en_state} with composite score {composite_score:.2}/100 (Grade {}, {passed_checks}/{total_checks} checks passed across 4 dimensions).",
            grade.as_str()
        ),
        format!(
            "ชุดประเมิน '{suite_name}' {th_state} ด้วยคะแนนรวม {composite_score:.2}/100 (เกรด {}, ผ่าน {passed_checks}/{total_checks} รายการครบทั้ง 4 มิติ)",
            grade.as_str()
        ),
    )
}

fn escape_md_cell(s: &str) -> String {
    s.replace('|', "\\|").replace(['\n', '\r'], " ")
}

// ============================================================================
// Unit Tests
// ============================================================================

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_letter_grade_boundaries() {
        assert_eq!(letter_grade_for_score(100.0), EvalLetterGrade::APlus);
        assert_eq!(letter_grade_for_score(97.0), EvalLetterGrade::APlus);
        assert_eq!(letter_grade_for_score(95.0), EvalLetterGrade::A);
        assert_eq!(letter_grade_for_score(90.0), EvalLetterGrade::AMinus);
        assert_eq!(letter_grade_for_score(88.0), EvalLetterGrade::BPlus);
        assert_eq!(letter_grade_for_score(84.0), EvalLetterGrade::B);
        assert_eq!(letter_grade_for_score(80.0), EvalLetterGrade::BMinus);
        assert_eq!(letter_grade_for_score(78.0), EvalLetterGrade::CPlus);
        assert_eq!(letter_grade_for_score(74.0), EvalLetterGrade::C);
        assert_eq!(letter_grade_for_score(70.0), EvalLetterGrade::CMinus);
        assert_eq!(letter_grade_for_score(65.0), EvalLetterGrade::D);
        assert_eq!(letter_grade_for_score(42.0), EvalLetterGrade::F);
        assert_eq!(letter_grade_for_score(f64::NAN), EvalLetterGrade::F);
        assert!(EvalLetterGrade::APlus.is_passing());
        assert!(!EvalLetterGrade::D.is_passing());
        assert!(!EvalLetterGrade::F.is_passing());
    }

    #[test]
    fn test_builtin_suite_runs_cleanly_in_ephemeral_sandbox() {
        let report = run_eval_v6_suite(None, &EvalV6Config::default(), None)
            .expect("built-in v6 eval suite should succeed");
        assert_eq!(report.schema_version, EVAL_V6_SCHEMA_VERSION);
        assert_eq!(report.dimensions.len(), 4);
        assert!(report.overall_passed, "report={report:#?}");
        assert!(
            report.composite_score >= 95.0,
            "expected high composite score, got {}",
            report.composite_score
        );
        assert_eq!(report.letter_grade, EvalLetterGrade::APlus);
        assert_eq!(report.manifest_sha256.len(), 64);
        assert_eq!(report.passed_checks, report.total_checks);
        assert!(has_thai_script(&report.summary_th));
    }

    #[test]
    fn test_manifest_sha256_is_bit_identical_across_runs() {
        let r1 = run_eval_v6_suite(None, &EvalV6Config::default(), None).expect("run 1");
        let r2 = run_eval_v6_suite(None, &EvalV6Config::default(), None).expect("run 2");
        assert_eq!(r1.manifest_sha256, r2.manifest_sha256);
        assert_eq!(r1.composite_score, r2.composite_score);
        assert_eq!(r1.dimension_scores, r2.dimension_scores);

        let delta = compare_eval_v6_reports(&r1, &r2);
        assert_eq!(delta.verdict, RegressionVerdict::Stable);
        assert!(delta.manifests_identical);
        assert!(!delta.regressed);
        assert!(!delta.improved);
        assert!(delta.flagged_regressions.is_empty());
    }

    #[test]
    fn test_compare_eval_v6_detects_regression_and_improvement() {
        let baseline = run_eval_v6_suite(None, &EvalV6Config::default(), None).expect("baseline");

        let mut degraded = baseline.clone();
        degraded.dimensions[2].score = 0.72;
        degraded.dimensions[2].f1 = 0.70;
        degraded.dimensions[2].false_positive_rate = 0.15;
        degraded.composite_score = 93.0;
        degraded.letter_grade = letter_grade_for_score(degraded.composite_score);
        degraded.manifest_sha256 = compute_eval_v6_manifest_sha256(&degraded);

        let reg = compare_eval_v6_reports(&baseline, &degraded);
        assert_eq!(reg.verdict, RegressionVerdict::Regressed);
        assert!(reg.regressed);
        assert!(!reg.improved);
        assert!(!reg.manifests_identical);
        assert!(reg
            .flagged_regressions
            .iter()
            .any(|f| f.starts_with("bilingual_topic_drift.score")));
        assert!(reg
            .flagged_regressions
            .iter()
            .any(|f| f.starts_with("bilingual_topic_drift.false_positive_rate")));

        // Reverse comparison (degraded -> baseline) should detect improvement.
        let imp = compare_eval_v6_reports(&degraded, &baseline);
        assert_eq!(imp.verdict, RegressionVerdict::Improved);
        assert!(imp.improved);
        assert!(!imp.regressed);
        assert!(imp.flagged_regressions.is_empty());
    }

    #[test]
    fn test_scope_fail_closed_and_custom_payload_redaction() {
        // Forbidden scope must fail closed.
        let forbidden_cfg = EvalV6Config {
            scope: Some("secret_team".to_string()),
            ..Default::default()
        };
        let allowed = vec!["public_team".to_string()];
        assert!(run_eval_v6_suite(None, &forbidden_cfg, Some(&allowed)).is_err());
        assert!(run_eval_v6_suite(None, &EvalV6Config::default(), Some(&[])).is_err());

        // Custom payload containing a synthetic secret must be scrubbed cleanly.
        let raw_secret = format!("sk-{}", "UnitTestCustomPayloadSecret1234567890");
        let custom_cfg = EvalV6Config {
            suite_name: format!("suite-with-{raw_secret}"),
            scope: Some("public_team".to_string()),
            custom_scenarios: Some(EvalV6ScenarioPack {
                topic_drift_cases: vec![CustomTopicDriftCase {
                    case_id: "secret_turn".to_string(),
                    scope: Some("public_team".to_string()),
                    active_title: "PostgreSQL Database Migration".to_string(),
                    active_goal: "Migrate database schema safely".to_string(),
                    suspended_title: None,
                    suspended_goal: None,
                    message: format!("Check database schema with key {raw_secret}"),
                    lang: Some("en".to_string()),
                    expect_on_topic: true,
                    expect_action: DriftRecommendedAction::ContinueActive,
                }],
                ..Default::default()
            }),
            ..Default::default()
        };

        let report = run_eval_v6_suite(None, &custom_cfg, Some(&allowed))
            .expect("allowed scope with custom scenario should succeed");
        assert!(report.redacted_payload_secrets >= 2);
        let md = render_eval_v6_markdown(&report);
        let json = serde_json::to_string(&report).expect("serialize report");
        assert!(!md.contains(&raw_secret));
        assert!(!json.contains(&raw_secret));
        assert!(md.contains("[REDACTED]"));
    }
}
