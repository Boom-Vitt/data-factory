//! Sleep-Time Active Memory Consolidation, Ebbinghaus Forgetting-Curve Retention &
//! Procedural Skill Mining Engine (`<store>/brain/skills.json`).
//!
//! Inspired by Letta/MemGPT sleep-time compute, implemented 100% deterministically in
//! offline Pure Rust with zero LLM calls, UTF-8/Thai safety, atomic persistence, and
//! fail-closed scope isolation.

use crate::brain::ingest::{remove_skill_from_corpus, sync_memory_to_corpus, sync_skill_to_corpus};
use crate::brain::memory::{list_active_memories, list_active_memories_scoped, remember};
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{IdeaStatus, MemoryItem, MemoryKind, RememberRequest};
use crate::collect::{read_bounded_line, BoundedLineRead, MAX_JSONL_LINE_BYTES};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::rag::tokenizer::{is_stopword, tokenize};
use crate::redact::redact_secrets;
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration as ChronoDuration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufReader, ErrorKind, Read};
use std::path::PathBuf;

const SKILLS_FILE_NAME: &str = "skills.json";
const SLEEP_CONSOLIDATED_TAG: &str = "sleep_consolidated";
const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_IMPORTANCE: f64 = 0.7;
const PINNED_STABILITY_DAYS: f64 = 3650.0;
const MIN_STABILITY_DAYS: f64 = 7.0;
const MAX_STABILITY_DAYS: f64 = 730.0;
const MIN_STALE_AGE_DAYS: f64 = 14.0;
const MIN_STALE_THRESHOLD: f64 = 0.01;
const MAX_STALE_THRESHOLD: f64 = 0.95;
const DEFAULT_MIN_CLUSTER_SIZE: usize = 2;
const MAX_MIN_CLUSTER_SIZE: usize = 20;
const DEFAULT_MIN_SIMILARITY: f64 = 0.35;
const MIN_SIMILARITY_CLAMP: f64 = 0.15;
const MAX_SIMILARITY_CLAMP: f64 = 0.95;
const DEFAULT_STALE_THRESHOLD: f64 = 0.25;
const SKILL_CLUSTER_MIN_SIMILARITY: f64 = 0.25;
const MAX_CONSOLIDATION_MEMORIES_PER_RUN: usize = 1_000;
const MAX_CONSOLIDATION_MEMORIES_PER_NAMESPACE: usize = 500;
const MAX_SIMILARITY_SAMPLE_MEMBERS: usize = 64;
const MAX_CARD_TITLE_CHARS: usize = 80;
const MAX_CARD_BULLETS: usize = 16;
const MAX_CARD_BULLET_CHARS: usize = 320;
const MAX_CARD_TAGS: usize = 64;
const MAX_SKILL_TITLE_CHARS: usize = 80;
const MAX_SKILL_KEYWORDS: usize = 6;
const MAX_SKILL_STEPS: usize = 8;
const MAX_SKILL_PITFALLS: usize = 5;
const MAX_SKILL_LINE_CHARS: usize = 240;
const MAX_SKILLS_FILE_BYTES: u64 = 16 * 1024 * 1024;
const SKILL_ID_HEX_CHARS: usize = 12;

const EN_PROCEDURAL_CUES: &[&str] = &[
    "step",
    "steps",
    "always",
    "never",
    "fix",
    "fixed",
    "run",
    "workflow",
    "checklist",
    "procedure",
];

const TH_PROCEDURAL_CUES: &[&str] = &[
    "ขั้นตอน",
    "ต้อง",
    "ห้าม",
    "วิธีแก้",
    "วิธีการ",
    "ระวัง",
    "อย่า",
    "แนวทาง",
];

const EN_STEP_VERBS: &[&str] = &[
    "step",
    "always",
    "run",
    "check",
    "verify",
    "ensure",
    "use",
    "set",
    "configure",
    "build",
    "test",
    "deploy",
    "restart",
    "backup",
    "migrate",
    "fix",
    "install",
    "enable",
    "disable",
    "add",
    "remove",
    "update",
    "create",
    "export",
    "keep",
    "must",
    "should",
];

const TH_STEP_CUES: &[&str] = &[
    "ขั้นตอน",
    "ต้อง",
    "รัน",
    "ตรวจสอบ",
    "ใช้",
    "ตั้งค่า",
    "แก้",
    "วิธีแก้",
    "สำรอง",
    "เปิด",
    "ปิด",
    "สร้าง",
    "อัปเดต",
    "ทดสอบ",
    "ควร",
];

const EN_PITFALL_WORDS: &[&str] = &[
    "avoid", "never", "bug", "bugs", "error", "errors", "fail", "failed", "failure", "dont",
    "pitfall", "gotcha", "warning",
];

const EN_PITFALL_PHRASES: &[&str] = &["don't", "do not", "must not", "should not"];

const TH_PITFALL_CUES: &[&str] = &["ห้าม", "ระวัง", "อย่า", "ผิดพลาด", "ข้อควรระวัง", "หลีกเลี่ยง"];

fn default_min_cluster_size() -> usize {
    DEFAULT_MIN_CLUSTER_SIZE
}

fn default_min_similarity() -> f64 {
    DEFAULT_MIN_SIMILARITY
}

fn default_stale_threshold() -> f64 {
    DEFAULT_STALE_THRESHOLD
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RetentionScore {
    pub memory_id: String,
    pub title: String,
    pub namespace: String,
    pub kind: MemoryKind,
    pub pinned: bool,
    pub age_days: f64,
    pub stability_days: f64,
    pub retention: f64, // 0.0..=1.0
    pub stale_candidate: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidationConfig {
    #[serde(default)]
    pub scope: Option<String>,
    /// Dry-run by default (commit=false never mutates memories.jsonl).
    #[serde(default)]
    pub commit: bool,
    /// Minimum cluster size to distill into a consolidated card (default 2, clamped 2..=20).
    #[serde(default = "default_min_cluster_size")]
    pub min_cluster_size: usize,
    /// Minimum Jaccard token similarity to cluster fragments (default 0.35, clamped 0.15..=0.95).
    #[serde(default = "default_min_similarity")]
    pub min_similarity: f64,
    /// Retention threshold below which unpinned memories are flagged as stale candidates (default 0.25).
    #[serde(default = "default_stale_threshold")]
    pub stale_threshold: f64,
    /// When commit=true, mark an unpinned source episodic fragment as superseded by the new
    /// consolidated card (pinned memories are never superseded).
    #[serde(default)]
    pub supersede_fragments: bool,
}

impl Default for ConsolidationConfig {
    fn default() -> Self {
        Self {
            scope: None,
            commit: false,
            min_cluster_size: default_min_cluster_size(),
            min_similarity: default_min_similarity(),
            stale_threshold: default_stale_threshold(),
            supersede_fragments: false,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConsolidatedCard {
    pub title: String,
    pub namespace: String,
    pub kind: MemoryKind,
    pub content: String,
    pub tags: Vec<String>,
    pub source_memory_ids: Vec<String>,
    pub committed_memory_id: Option<String>,
    pub avg_similarity: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct ConsolidationReport {
    pub dry_run: bool,
    pub total_active_memories: usize,
    pub clusters_found: usize,
    pub cards_created: usize,
    pub stale_candidates_count: usize,
    pub cards: Vec<ConsolidatedCard>,
    pub retention_scores: Vec<RetentionScore>,
    pub generated_at: String,
}

fn default_plasticity() -> f64 {
    1.0
}

fn default_playbook_level() -> SkillLevel {
    SkillLevel::Lv2Trusted
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SkillProvenance {
    #[default]
    MinedSession,
    FirstPartySop,
    ExternalVideo,
}

impl SkillProvenance {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::MinedSession => "mined_session",
            Self::FirstPartySop => "first_party_sop",
            Self::ExternalVideo => "external_video",
        }
    }
}

#[derive(
    Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize, Default,
)]
#[serde(rename_all = "snake_case")]
pub enum SkillLevel {
    #[default]
    Lv0Quarantined,
    Lv1Draft,
    Lv2Trusted,
    Lv3Verified,
}

impl SkillLevel {
    pub fn as_u8(&self) -> u8 {
        match self {
            Self::Lv0Quarantined => 0,
            Self::Lv1Draft => 1,
            Self::Lv2Trusted => 2,
            Self::Lv3Verified => 3,
        }
    }

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Lv0Quarantined => "lv0_quarantined",
            Self::Lv1Draft => "lv1_draft",
            Self::Lv2Trusted => "lv2_trusted",
            Self::Lv3Verified => "lv3_verified",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum SkillStatus {
    Quarantined,
    #[default]
    Active,
    Stale,
    Disputed,
}

impl SkillStatus {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Quarantined => "quarantined",
            Self::Active => "active",
            Self::Stale => "stale",
            Self::Disputed => "disputed",
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct ProofRef {
    #[serde(default)]
    pub t_sec: u64,
    #[serde(default)]
    pub source_uri: String,
    #[serde(default)]
    pub caption: String,
}

impl ProofRef {
    pub fn timestamp_fragment(&self) -> String {
        format!("t={:02}:{:02}", self.t_sec / 60, self.t_sec % 60)
    }

    pub fn timestamped_uri(&self) -> String {
        let frag = self.timestamp_fragment();
        let uri = self.source_uri.trim();
        if uri.is_empty() {
            format!("#{frag}")
        } else {
            format!("{uri}#{frag}")
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExecStats {
    #[serde(default)]
    pub worked_count: u64,
    #[serde(default)]
    pub outdated_count: u64,
    #[serde(default)]
    pub distinct_sessions: Vec<String>,
    #[serde(default = "default_plasticity")]
    pub plasticity: f64,
    #[serde(default)]
    pub last_outcome_at: Option<String>,
    #[serde(default)]
    pub last_ltd_at: Option<String>,
}

impl Default for ExecStats {
    fn default() -> Self {
        Self {
            worked_count: 0,
            outdated_count: 0,
            distinct_sessions: Vec::new(),
            plasticity: default_plasticity(),
            last_outcome_at: None,
            last_ltd_at: None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillPlaybook {
    pub id: String,
    pub title: String,
    pub scope: String,
    pub trigger_keywords: Vec<String>,
    pub steps: Vec<String>,
    pub pitfalls: Vec<String>,
    pub evidence_memory_ids: Vec<String>,
    pub confidence: f64,
    pub updated_at: String,

    // v0.3 Evolving Brain extensions (backward-compatible)
    #[serde(default)]
    pub provenance: SkillProvenance,
    #[serde(default = "default_playbook_level")]
    pub level: SkillLevel,
    #[serde(default)]
    pub status: SkillStatus,
    #[serde(default)]
    pub domain_lobe: u8,
    #[serde(default)]
    pub evergreen: bool,
    #[serde(default)]
    pub preconditions: Vec<String>,
    #[serde(default)]
    pub verification_checks: Vec<String>,
    #[serde(default)]
    pub proof_refs: Vec<ProofRef>,
    #[serde(default)]
    pub tool_versions: Vec<String>,
    #[serde(default)]
    pub source_uri: Option<String>,
    #[serde(default)]
    pub source_published_at: Option<String>,
    #[serde(default)]
    pub supersedes: Option<String>,
    #[serde(default)]
    pub requires_skill_ids: Vec<String>,
    #[serde(default)]
    pub safety_flags: Vec<String>,
    #[serde(default)]
    pub exec_stats: ExecStats,
}

impl Default for SkillPlaybook {
    fn default() -> Self {
        Self {
            id: String::new(),
            title: String::new(),
            scope: String::new(),
            trigger_keywords: Vec::new(),
            steps: Vec::new(),
            pitfalls: Vec::new(),
            evidence_memory_ids: Vec::new(),
            confidence: 0.5,
            updated_at: String::new(),
            provenance: SkillProvenance::default(),
            level: default_playbook_level(),
            status: SkillStatus::Active,
            domain_lobe: 0,
            evergreen: false,
            preconditions: Vec::new(),
            verification_checks: Vec::new(),
            proof_refs: Vec::new(),
            tool_versions: Vec::new(),
            source_uri: None,
            source_published_at: None,
            supersedes: None,
            requires_skill_ids: Vec::new(),
            safety_flags: Vec::new(),
            exec_stats: ExecStats::default(),
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkillGraphNode {
    pub id: String,
    pub title: String,
    pub scope: String,
    pub level: SkillLevel,
    pub level_num: u8,
    pub status: SkillStatus,
    pub provenance: SkillProvenance,
    pub domain_lobe: u8,
    pub retention: f64,
    pub stale_candidate: bool,
    pub plasticity: f64,
    pub worked_count: u64,
    pub outdated_count: u64,
    pub safety_flags: Vec<String>,
    pub proof_refs: Vec<ProofRef>,
    pub linked_entity_ids: Vec<String>,
}

/// Canonical JSON storage path for mined procedural skill playbooks (`<store>/brain/skills.json`).
pub fn skills_file_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(SKILLS_FILE_NAME)
}

/// Compute Ebbinghaus forgetting-curve retention scores across a slice of memories.
///
/// - Pinned memories never decay (`retention = 1.0`, `stability_days = 3650.0`,
///   `stale_candidate = false`).
/// - Unpinned memories decay exponentially with stability reinforced by `importance`
///   and `access_count`, and are flagged as `stale_candidate` only when both
///   `retention < threshold` and `age_days >= 14.0`.
/// - Output is sorted deterministically ascending by `retention` (most-stale first),
///   then `memory_id`.
pub fn compute_memory_retention(
    memories: &[MemoryItem],
    stale_threshold: f64,
) -> Vec<RetentionScore> {
    let now = Utc::now();
    let threshold = sanitize_f64(
        stale_threshold,
        DEFAULT_STALE_THRESHOLD,
        MIN_STALE_THRESHOLD,
        MAX_STALE_THRESHOLD,
    );

    let mut scores: Vec<RetentionScore> = memories
        .iter()
        .map(|item| {
            let age_days = compute_age_days(item, now);
            let (stability_days, retention, stale_candidate) = if item.pinned {
                (PINNED_STABILITY_DAYS, 1.0, false)
            } else {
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
                    .map_or(0.0, |v| (v.clamp(0.0, 1.0)) * 30.0);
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
                let ret = (-age_days.max(0.0) / stability).exp().clamp(0.0, 1.0);
                let stale = ret < threshold && age_days >= MIN_STALE_AGE_DAYS;
                (stability, ret, stale)
            };

            RetentionScore {
                memory_id: item.id.clone(),
                title: display_title(item, MAX_CARD_TITLE_CHARS),
                namespace: normalize_namespace(&item.namespace),
                kind: item.kind,
                pinned: item.pinned,
                age_days,
                stability_days,
                retention,
                stale_candidate,
            }
        })
        .collect();

    scores.sort_by(|a, b| {
        a.retention
            .total_cmp(&b.retention)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    scores
}

/// Run offline sleep-time memory consolidation and Ebbinghaus retention analysis.
///
/// Clusters active non-consolidated memories strictly within the same namespace using
/// greedy connected-component clustering over Thai+English tokenized Jaccard similarity.
/// Dry-run by default (`cfg.commit == false` never mutates `memories.jsonl`).
pub fn consolidate_memories_sleep(
    paths: &StorePaths,
    cfg: &ConsolidationConfig,
) -> Result<ConsolidationReport> {
    let min_cluster_size = cfg
        .min_cluster_size
        .clamp(DEFAULT_MIN_CLUSTER_SIZE, MAX_MIN_CLUSTER_SIZE);
    let min_similarity = sanitize_f64(
        cfg.min_similarity,
        DEFAULT_MIN_SIMILARITY,
        MIN_SIMILARITY_CLAMP,
        MAX_SIMILARITY_CLAMP,
    );
    let stale_threshold = sanitize_f64(
        cfg.stale_threshold,
        DEFAULT_STALE_THRESHOLD,
        MIN_STALE_THRESHOLD,
        MAX_STALE_THRESHOLD,
    );

    let active = list_active_memories(paths, cfg.scope.as_deref())?;
    let retention_scores = compute_memory_retention(&active, stale_threshold);
    let stale_candidates_count = retention_scores
        .iter()
        .filter(|score| score.stale_candidate)
        .count();

    let mut consolidated_sources_by_ns: HashMap<String, HashSet<&str>> = HashMap::new();
    for item in &active {
        if !is_already_consolidated(item) {
            continue;
        }
        if let Some(raw_sources) = item.metadata.get("consolidated_from") {
            let ns_key = normalize_namespace(&item.namespace).to_lowercase();
            let entry = consolidated_sources_by_ns.entry(ns_key).or_default();
            for src_id in raw_sources
                .split(',')
                .map(str::trim)
                .filter(|s| !s.is_empty())
            {
                entry.insert(src_id);
            }
        }
    }

    let mut by_namespace: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, item) in active.iter().enumerate() {
        if is_already_consolidated(item) {
            continue;
        }
        // Never collapse Falsified ideas into generic consolidated cards so their
        // exact `falsified_reason` remains crisp for the Dead-End Prevention Guard.
        if item.idea_status == Some(IdeaStatus::Falsified)
            || item
                .falsified_reason
                .as_deref()
                .is_some_and(|r| !r.trim().is_empty())
        {
            continue;
        }
        let ns_key = normalize_namespace(&item.namespace).to_lowercase();
        if consolidated_sources_by_ns
            .get(&ns_key)
            .is_some_and(|sources| sources.contains(item.id.as_str()))
        {
            continue;
        }
        by_namespace.entry(ns_key).or_default().push(idx);
    }

    let mut cards: Vec<ConsolidatedCard> = Vec::new();
    let mut cards_created = 0usize;
    let mut remaining_run_budget = MAX_CONSOLIDATION_MEMORIES_PER_RUN;

    for mut indices in by_namespace.into_values() {
        if indices.len() < min_cluster_size {
            continue;
        }
        if remaining_run_budget < min_cluster_size {
            break;
        }

        // Bound per-namespace and per-run clustering work deterministically on huge stores.
        let ns_cap = remaining_run_budget.min(MAX_CONSOLIDATION_MEMORIES_PER_NAMESPACE);
        if indices.len() > ns_cap {
            indices.sort_by(|&a, &b| member_priority_cmp(&active[a], &active[b]));
            indices.truncate(ns_cap);
        }
        remaining_run_budget = remaining_run_budget.saturating_sub(indices.len());

        indices.sort_by(|&a, &b| active[a].id.cmp(&active[b].id));
        let ns_tokens: Vec<HashSet<String>> = indices
            .iter()
            .map(|&idx| memory_token_set(&active[idx]))
            .collect();

        let components = jaccard_connected_components(&ns_tokens, min_similarity);

        for mut local_component in components {
            if local_component.len() < min_cluster_size {
                continue;
            }
            local_component.sort_by(|&a, &b| {
                member_priority_cmp(&active[indices[a]], &active[indices[b]])
            });
            let avg_similarity = average_pairwise_similarity(&local_component, &ns_tokens);
            let members: Vec<&MemoryItem> = local_component
                .iter()
                .map(|&local_idx| &active[indices[local_idx]])
                .collect();
            let mut card = synthesize_consolidated_card(&members, avg_similarity);

            if cfg.commit {
                let mut metadata = BTreeMap::new();
                metadata.insert(
                    "consolidated_from".to_string(),
                    card.source_memory_ids.join(","),
                );
                metadata.insert(
                    "consolidation_avg_similarity".to_string(),
                    format!("{:.4}", card.avg_similarity),
                );
                metadata.insert(
                    "consolidation_cluster_size".to_string(),
                    card.source_memory_ids.len().to_string(),
                );

                let max_importance = members
                    .iter()
                    .map(|m| {
                        if m.importance.is_finite() {
                            m.importance.clamp(0.0, 1.0)
                        } else {
                            DEFAULT_IMPORTANCE as f32
                        }
                    })
                    .fold(0.5_f32, f32::max);

                let supersedes = if cfg.supersede_fragments {
                    // Never supersede pinned standing rules during sleep consolidation.
                    members.iter().find(|m| !m.pinned).map(|m| m.id.clone())
                } else {
                    None
                };

                let has_concept_members = members.iter().any(|m| m.idea_status.is_some());
                let (idea_status, derived_from) = if has_concept_members {
                    (Some(IdeaStatus::Evolved), card.source_memory_ids.clone())
                } else {
                    (None, Vec::new())
                };

                let req = RememberRequest {
                    content: card.content.clone(),
                    title: Some(card.title.clone()),
                    kind: Some(card.kind),
                    namespace: Some(card.namespace.clone()),
                    tags: card.tags.clone(),
                    source_agent: Some("panyaforge-sleep-consolidator".to_string()),
                    source_ref: Some(format!("sleep-consolidation:{}", card.namespace)),
                    importance: Some((max_importance + 0.05).clamp(0.5, 0.95)),
                    pinned: false,
                    ttl_days: None,
                    supersedes,
                    metadata,
                    idea_status,
                    derived_from,
                    ..Default::default()
                };

                let saved = remember(paths, req)?;
                let _ = sync_memory_to_corpus(paths, &saved)?;
                card.committed_memory_id = Some(saved.id);
                cards_created += 1;
            }

            cards.push(card);
        }
    }

    Ok(ConsolidationReport {
        dry_run: !cfg.commit,
        total_active_memories: active.len(),
        clusters_found: cards.len(),
        cards_created,
        stale_candidates_count,
        cards,
        retention_scores,
        generated_at: Utc::now().to_rfc3339(),
    })
}

/// Mine reusable procedural skill playbooks from active memories with fail-closed
/// `allowed_scopes` isolation.
pub fn mine_procedural_skills(
    paths: &StorePaths,
    scope: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<SkillPlaybook>> {
    let mut active = list_active_memories_scoped(paths, allowed_scopes)?;
    if let Some(requested) = scope.map(str::trim).filter(|s| !s.is_empty()) {
        active.retain(|item| item.namespace.eq_ignore_ascii_case(requested));
    }

    let candidates: Vec<MemoryItem> = active
        .into_iter()
        .filter(is_procedural_candidate)
        .collect();
    if candidates.is_empty() {
        return Ok(Vec::new());
    }

    let token_sets: Vec<HashSet<String>> = candidates.iter().map(memory_token_set).collect();
    let tag_sets: Vec<HashSet<String>> = candidates.iter().map(normalized_topic_tags).collect();

    let mut by_namespace: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, item) in candidates.iter().enumerate() {
        let ns_key = normalize_namespace(&item.namespace).to_lowercase();
        by_namespace.entry(ns_key).or_default().push(idx);
    }

    let mut playbooks: Vec<SkillPlaybook> = Vec::new();
    let now_iso = Utc::now().to_rfc3339();

    for indices in by_namespace.values() {
        let mut sorted_indices = indices.clone();
        sorted_indices.sort_by(|&a, &b| candidates[a].id.cmp(&candidates[b].id));

        let components = connected_components(&sorted_indices, |a, b| {
            shares_any_tag(&tag_sets[a], &tag_sets[b])
                || jaccard_similarity(&token_sets[a], &token_sets[b])
                    >= SKILL_CLUSTER_MIN_SIMILARITY
        });

        for mut component in components {
            component.sort_by(|&a, &b| member_priority_cmp(&candidates[a], &candidates[b]));
            let members: Vec<&MemoryItem> = component.iter().map(|&idx| &candidates[idx]).collect();
            playbooks.push(build_skill_playbook(&members, &now_iso));
        }
    }

    playbooks.sort_by(|a, b| {
        b.confidence
            .total_cmp(&a.confidence)
            .then_with(|| a.scope.cmp(&b.scope))
            .then_with(|| a.id.cmp(&b.id))
    });

    Ok(playbooks)
}

/// Atomically persist mined procedural skill playbooks to `<store>/brain/skills.json`.
pub fn save_mined_skills(paths: &StorePaths, skills: &[SkillPlaybook]) -> Result<PathBuf> {
    let path = skills_file_path(paths);
    let bytes = serde_json::to_vec_pretty(skills).context("failed to serialize mined skills")?;
    atomic_write(&path, &bytes)?;
    Ok(path)
}

/// Safely load mined procedural skill playbooks from `<store>/brain/skills.json`,
/// filtering fail-closed by `allowed_scopes` when `Some`.
pub fn load_mined_skills(
    paths: &StorePaths,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<SkillPlaybook>> {
    let path = skills_file_path(paths);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open mined skills file {}", path.display()));
        }
    };

    if file
        .metadata()
        .is_ok_and(|meta| meta.len() > MAX_SKILLS_FILE_BYTES)
    {
        bail!(
            "mined skills file {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_SKILLS_FILE_BYTES
        );
    }

    let mut bytes = Vec::new();
    file.take(MAX_SKILLS_FILE_BYTES + 1)
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read mined skills file {}", path.display()))?;
    if bytes.len() as u64 > MAX_SKILLS_FILE_BYTES {
        bail!(
            "mined skills file {} exceeds maximum size of {} bytes",
            path.display(),
            MAX_SKILLS_FILE_BYTES
        );
    }

    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(Vec::new());
    }

    let mut skills: Vec<SkillPlaybook> = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse mined skills JSON in {}", path.display()))?;

    if let Some(scopes) = allowed_scopes {
        let allowed: HashSet<String> = scopes
            .iter()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if allowed.is_empty() {
            return Ok(Vec::new());
        }
        skills.retain(|skill| allowed.contains(&skill.scope.trim().to_lowercase()));
    }

    Ok(skills)
}

/// Build a unified, scope-isolated summary combining persisted mined procedural skills,
/// recurring workflows, and detected knowledge gaps.
pub fn consolidate_with_workflow_summary(
    paths: &StorePaths,
    namespace: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<serde_json::Value> {
    let effective_scopes = crate::brain::tokens::narrow_scopes(namespace, allowed_scopes)?;
    let skills = load_mined_skills(paths, effective_scopes.as_deref())?;
    let workflows = crate::brain::workflows::mine_recurring_workflows_scoped(
        paths,
        namespace,
        2,
        10,
        allowed_scopes,
    )?;
    let gaps = crate::brain::workflows::detect_knowledge_gaps_scoped(
        paths,
        namespace,
        10,
        allowed_scopes,
    )?;

    let skills_count = skills.len();
    Ok(serde_json::json!({
        "skills_count": skills_count,
        "skills": skills,
        "workflows": workflows,
        "gaps": gaps,
    }))
}

const SKILL_DRAFTS_FILE_NAME: &str = "skill_drafts.jsonl";
const SKILL_STALE_RETENTION_THRESHOLD: f64 = 0.45;
const MAX_LINKED_ENTITY_IDS: usize = 8;
const MAX_DISTINCT_SESSIONS_RECORDED: usize = 256;
const SKILL_CORROBORATION_MIN_SIMILARITY: f64 = 0.45;

#[derive(Debug, Deserialize)]
struct DraftCorroborationProbe {
    #[serde(default)]
    scope: String,
    #[serde(default)]
    title: String,
    #[serde(default)]
    source_uri: String,
    #[serde(default)]
    trigger_keywords: Vec<String>,
}

/// Compute retention freshness (`0.0..=1.0`) and `stale_candidate` (`retention < 0.45`)
/// for a [`SkillPlaybook`].
pub fn compute_skill_retention(skill: &SkillPlaybook) -> (f64, bool) {
    let now = Utc::now();
    let ts = skill
        .exec_stats
        .last_outcome_at
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .and_then(|raw| DateTime::parse_from_rfc3339(raw).ok())
        .or_else(|| {
            let updated = skill.updated_at.trim();
            if updated.is_empty() {
                None
            } else {
                DateTime::parse_from_rfc3339(updated).ok()
            }
        })
        .map(|dt| dt.with_timezone(&Utc));

    let age_days = match ts {
        Some(dt) => (now - dt).num_seconds().max(0) as f64 / 86_400.0,
        None => 0.0,
    };
    let plasticity = if skill.exec_stats.plasticity.is_finite() {
        skill.exec_stats.plasticity
    } else {
        1.0
    };
    let stability_days = (14.0
        + skill.exec_stats.worked_count as f64 * 12.0
        + (plasticity - 1.0).max(0.0) * 30.0)
        .clamp(MIN_STABILITY_DAYS, MAX_STABILITY_DAYS);
    let retention = (-age_days.max(0.0) / stability_days).exp().clamp(0.0, 1.0);
    let stale_candidate = retention < SKILL_STALE_RETENTION_THRESHOLD;
    (retention, stale_candidate)
}

/// Non-destructively merge `incoming` skill playbooks into `<store>/brain/skills.json`,
/// preserving existing `FirstPartySop` / `ExternalVideo` skills, `level`, `exec_stats`,
/// `proof_refs`, and governance fields while syncing non-`Lv.0` skills to the corpus.
pub fn upsert_merge_skills(
    paths: &StorePaths,
    incoming: &[SkillPlaybook],
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<SkillPlaybook>> {
    if let Some(scopes) = allowed_scopes {
        let _ = narrow_scopes(None, Some(scopes))?;
        for inc in incoming {
            let inc_scope = normalize_namespace(&inc.scope);
            let _ = narrow_scopes(Some(&inc_scope), Some(scopes))?;
        }
    }

    let mut existing = load_mined_skills(paths, None)?;
    let mut touched_ids: HashSet<String> = HashSet::new();

    for raw_inc in incoming {
        let mut inc = sanitize_and_redact_skill(raw_inc.clone());
        let inc_scope = normalize_namespace(&inc.scope);
        inc.scope = inc_scope.clone();
        let inc_title = inc.title.trim().to_string();

        let matched_idx = existing.iter().position(|ex| {
            (!inc.id.trim().is_empty() && ex.id == inc.id)
                || (ex.provenance == SkillProvenance::MinedSession
                    && inc.provenance == SkillProvenance::MinedSession
                    && !inc_title.is_empty()
                    && normalize_namespace(&ex.scope).eq_ignore_ascii_case(&inc_scope)
                    && ex.title.trim().eq_ignore_ascii_case(&inc_title))
        });

        if let Some(idx) = matched_idx {
            let ex = &mut existing[idx];
            if !inc.title.trim().is_empty() {
                ex.title = inc.title;
            }
            if ex.provenance == SkillProvenance::MinedSession
                && inc.provenance != SkillProvenance::MinedSession
            {
                ex.provenance = inc.provenance;
            }
            ex.level = ex.level.max(inc.level);
            if ex.status == SkillStatus::Quarantined
                && ex.level > SkillLevel::Lv0Quarantined
                && inc.status == SkillStatus::Active
            {
                ex.status = SkillStatus::Active;
            }
            if ex.domain_lobe == 0 && inc.domain_lobe > 0 {
                ex.domain_lobe = inc.domain_lobe.min(4);
            } else {
                ex.domain_lobe = ex.domain_lobe.min(4);
            }
            ex.evergreen |= inc.evergreen;
            merge_proof_refs(&mut ex.proof_refs, &inc.proof_refs);
            merge_unique_strings(&mut ex.tool_versions, &inc.tool_versions);
            merge_unique_strings(&mut ex.preconditions, &inc.preconditions);
            merge_unique_strings(&mut ex.verification_checks, &inc.verification_checks);
            merge_unique_strings(&mut ex.requires_skill_ids, &inc.requires_skill_ids);
            merge_unique_strings(&mut ex.safety_flags, &inc.safety_flags);
            if ex.source_uri.is_none() {
                ex.source_uri = inc.source_uri;
            }
            if ex.source_published_at.is_none() {
                ex.source_published_at = inc.source_published_at;
            }
            if ex.supersedes.is_none() {
                ex.supersedes = inc.supersedes;
            }
            if !inc.steps.is_empty() {
                ex.steps = inc.steps;
            }
            if !inc.pitfalls.is_empty() {
                ex.pitfalls = inc.pitfalls;
            }
            if !inc.trigger_keywords.is_empty() {
                ex.trigger_keywords = inc.trigger_keywords;
            }
            if !inc.evidence_memory_ids.is_empty() {
                ex.evidence_memory_ids = inc.evidence_memory_ids;
            }
            if inc.confidence.is_finite() {
                ex.confidence = inc.confidence.clamp(0.0, 1.0);
            }
            if !inc.updated_at.trim().is_empty() {
                ex.updated_at = inc.updated_at;
            }
            touched_ids.insert(ex.id.clone());
        } else {
            if inc.id.trim().is_empty() {
                inc.id = deterministic_skill_id(
                    &inc.scope,
                    &[inc.title.clone(), inc.updated_at.clone()],
                );
            }
            touched_ids.insert(inc.id.clone());
            existing.push(inc);
        }
    }

    existing.sort_by(|a, b| {
        b.level
            .cmp(&a.level)
            .then_with(|| b.confidence.total_cmp(&a.confidence))
            .then_with(|| a.scope.cmp(&b.scope))
            .then_with(|| a.id.cmp(&b.id))
    });

    save_mined_skills(paths, &existing)?;

    for skill in &existing {
        if !touched_ids.contains(&skill.id) {
            continue;
        }
        if skill.level == SkillLevel::Lv0Quarantined || skill.status == SkillStatus::Quarantined {
            let _ = remove_skill_from_corpus(paths, &skill.id)?;
        } else {
            let _ = sync_skill_to_corpus(paths, skill)?;
        }
    }

    if let Some(scopes) = allowed_scopes {
        let allowed: HashSet<String> = scopes
            .iter()
            .map(|s| s.trim().to_lowercase())
            .filter(|s| !s.is_empty())
            .collect();
        if allowed.is_empty() {
            return Ok(Vec::new());
        }
        existing.retain(|skill| allowed.contains(&skill.scope.trim().to_lowercase()));
    }

    Ok(existing)
}

/// Build [`SkillGraphNode`] summaries for UI / 3D Living Cortex rendering, resolving
/// read-only Knowledge Graph neighbors for `skill:<id>` entities when present.
pub fn build_skill_graph_nodes(
    paths: &StorePaths,
    skills: &[SkillPlaybook],
) -> Result<Vec<SkillGraphNode>> {
    let snapshot = crate::graphrag::graph::load_graph(paths)?;

    let mut entity_id_by_key: HashMap<String, String> = HashMap::new();
    let mut neighbors_by_entity: HashMap<String, BTreeSet<String>> = HashMap::new();

    if let Some(snap) = snapshot.as_ref() {
        for entity in &snap.entities {
            entity_id_by_key.insert(
                entity.canonical_key.trim().to_ascii_lowercase(),
                entity.id.clone(),
            );
        }
        for edge in &snap.edges {
            if edge.source_id != edge.target_id {
                neighbors_by_entity
                    .entry(edge.source_id.clone())
                    .or_default()
                    .insert(edge.target_id.clone());
                neighbors_by_entity
                    .entry(edge.target_id.clone())
                    .or_default()
                    .insert(edge.source_id.clone());
            }
        }
    }

    let nodes = skills
        .iter()
        .map(|skill| {
            let (retention, stale_candidate) = compute_skill_retention(skill);
            let skill_key = format!("skill:{}", skill.id.trim().to_ascii_lowercase());
            let linked_entity_ids = entity_id_by_key
                .get(&skill_key)
                .and_then(|ent_id| neighbors_by_entity.get(ent_id))
                .map(|neighbors| {
                    neighbors
                        .iter()
                        .take(MAX_LINKED_ENTITY_IDS)
                        .cloned()
                        .collect()
                })
                .unwrap_or_default();

            let plasticity = if skill.exec_stats.plasticity.is_finite() {
                skill.exec_stats.plasticity.clamp(0.25, 2.0)
            } else {
                1.0
            };

            SkillGraphNode {
                id: skill.id.clone(),
                title: skill.title.clone(),
                scope: skill.scope.clone(),
                level: skill.level,
                level_num: skill.level.as_u8(),
                status: skill.status,
                provenance: skill.provenance,
                domain_lobe: skill.domain_lobe.min(4),
                retention,
                stale_candidate,
                plasticity,
                worked_count: skill.exec_stats.worked_count,
                outdated_count: skill.exec_stats.outdated_count,
                safety_flags: skill.safety_flags.clone(),
                proof_refs: skill.proof_refs.clone(),
                linked_entity_ids,
            }
        })
        .collect();

    Ok(nodes)
}

/// Check whether an external skill is corroborated by >= 2 distinct `source_uri`s across
/// drafts/skills OR by an existing active non-`Lv.0` skill/memory in the same `scope`
/// with normalized title equality or Jaccard token similarity >= 0.45 and a distinct source.
pub fn is_corroborated_skill(
    paths: &StorePaths,
    scope: &str,
    title: &str,
    source_uri: &str,
    keywords: &[String],
) -> Result<bool> {
    let scope_norm = normalize_namespace(scope).to_lowercase();
    let title_norm = collapse_whitespace(title).to_lowercase();
    let incoming_uri = source_uri.trim().to_lowercase();

    let incoming_tokens = build_topic_token_set(title, keywords);
    let mut distinct_uris: HashSet<String> = HashSet::new();
    if !incoming_uri.is_empty() {
        distinct_uris.insert(incoming_uri.clone());
    }

    let topic_matches = |other_title: &str, other_keywords: &[String]| -> bool {
        let other_norm = collapse_whitespace(other_title).to_lowercase();
        if !title_norm.is_empty() && !other_norm.is_empty() && title_norm == other_norm {
            return true;
        }
        let other_tokens = build_topic_token_set(other_title, other_keywords);
        jaccard_similarity(&incoming_tokens, &other_tokens) >= SKILL_CORROBORATION_MIN_SIMILARITY
    };

    for ex in load_mined_skills(paths, None)? {
        if normalize_namespace(&ex.scope).to_lowercase() != scope_norm {
            continue;
        }
        if ex.level == SkillLevel::Lv0Quarantined || ex.status == SkillStatus::Quarantined {
            continue;
        }
        if !topic_matches(&ex.title, &ex.trigger_keywords) {
            continue;
        }
        let ex_uri = ex
            .source_uri
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .to_lowercase();
        if !ex_uri.is_empty() {
            distinct_uris.insert(ex_uri.clone());
        }
        if !incoming_uri.is_empty() {
            if !ex_uri.is_empty() && ex_uri != incoming_uri {
                return Ok(true);
            }
            if ex.provenance != SkillProvenance::ExternalVideo && ex_uri != incoming_uri {
                return Ok(true);
            }
        }
    }

    for mem in list_active_memories(paths, Some(scope))? {
        let mem_title = display_title(&mem, MAX_SKILL_TITLE_CHARS);
        if !topic_matches(&mem_title, &mem.tags) {
            continue;
        }
        let mem_uri = mem
            .source_ref
            .as_deref()
            .map(str::trim)
            .unwrap_or("")
            .to_lowercase();
        if !mem_uri.is_empty() {
            distinct_uris.insert(mem_uri.clone());
        }
        if !incoming_uri.is_empty() && mem_uri != incoming_uri {
            return Ok(true);
        }
    }

    let drafts_path = paths.brain.join(SKILL_DRAFTS_FILE_NAME);
    if let Ok(file) = File::open(&drafts_path) {
        let mut reader = BufReader::new(file);
        let mut buf = Vec::new();
        let mut lines_read = 0usize;
        while lines_read < 10_000 {
            match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES)? {
                BoundedLineRead::Eof => break,
                BoundedLineRead::Line => {
                    lines_read += 1;
                    let Ok(line) = std::str::from_utf8(&buf) else {
                        continue;
                    };
                    let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                    if trimmed.is_empty() {
                        continue;
                    }
                    let Ok(draft) = serde_json::from_str::<DraftCorroborationProbe>(trimmed) else {
                        continue;
                    };
                    if normalize_namespace(&draft.scope).to_lowercase() != scope_norm {
                        continue;
                    }
                    if !topic_matches(&draft.title, &draft.trigger_keywords) {
                        continue;
                    }
                    let draft_uri = draft.source_uri.trim().to_lowercase();
                    if !draft_uri.is_empty() {
                        distinct_uris.insert(draft_uri.clone());
                    }
                    if !incoming_uri.is_empty() && !draft_uri.is_empty() && draft_uri != incoming_uri
                    {
                        return Ok(true);
                    }
                }
                BoundedLineRead::TooLong => {
                    lines_read += 1;
                    continue;
                }
            }
        }
    }

    Ok(distinct_uris.len() >= 2)
}

/// Record `"worked"` (LTP) or `"outdated"` (asymmetric LTD) execution outcome for a skill,
/// enforcing scope isolation before mutating `<store>/brain/skills.json`, updating `Lv.2 <-> Lv.3`
/// / `Disputed` state, and syncing the updated skill to the RAG corpus.
pub fn report_skill_outcome(
    paths: &StorePaths,
    skill_id: &str,
    outcome: &str,
    session_id: Option<&str>,
    allowed_scopes: Option<&[String]>,
) -> Result<(SkillPlaybook, SkillGraphNode)> {
    let clean_id = skill_id.trim();
    if clean_id.is_empty()
        || clean_id
            .chars()
            .any(|ch| ch == '\0' || ch.is_control() || ch == '/' || ch == '\\')
    {
        bail!("invalid skill_id");
    }

    if let Some(scopes) = allowed_scopes {
        let _ = narrow_scopes(None, Some(scopes))?;
    }

    let mut skills = load_mined_skills(paths, None)?;
    let pos = match skills.iter().position(|s| s.id == clean_id) {
        Some(idx) => idx,
        None => {
            let mined = mine_procedural_skills(paths, None, allowed_scopes)?
                .into_iter()
                .find(|s| {
                    s.id == clean_id
                        && s.level != SkillLevel::Lv0Quarantined
                        && s.status != SkillStatus::Quarantined
                });
            let Some(skill) = mined else {
                bail!("skill '{clean_id}' not found");
            };
            skills.push(skill);
            skills.len() - 1
        }
    };

    if let Some(scopes) = allowed_scopes {
        let target_scope = normalize_namespace(&skills[pos].scope);
        let _ = narrow_scopes(Some(&target_scope), Some(scopes))?;
    }

    if skills[pos].level == SkillLevel::Lv0Quarantined
        || skills[pos].status == SkillStatus::Quarantined
    {
        bail!("cannot report outcome for quarantined skill '{clean_id}'");
    }

    let now = Utc::now();
    let now_iso = now.to_rfc3339();
    let normalized_outcome = outcome.trim().to_ascii_lowercase();

    let updated = &mut skills[pos];
    if !updated.exec_stats.plasticity.is_finite() {
        updated.exec_stats.plasticity = 1.0;
    }

    match normalized_outcome.as_str() {
        "worked" => {
            updated.exec_stats.worked_count = updated.exec_stats.worked_count.saturating_add(1);
            let session_key = session_id
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .unwrap_or("mcp-default");
            if !updated
                .exec_stats
                .distinct_sessions
                .iter()
                .any(|s| s == session_key)
            {
                if updated.exec_stats.distinct_sessions.len() < MAX_DISTINCT_SESSIONS_RECORDED {
                    updated
                        .exec_stats
                        .distinct_sessions
                        .push(session_key.to_string());
                }
                updated.exec_stats.plasticity =
                    (updated.exec_stats.plasticity + 0.18).clamp(0.25, 2.0);
            }
            updated.exec_stats.last_outcome_at = Some(now_iso.clone());
            updated.updated_at = now_iso.clone();

            if (updated.status == SkillStatus::Disputed && updated.exec_stats.plasticity >= 0.85)
                || updated.status == SkillStatus::Stale
            {
                updated.status = SkillStatus::Active;
            }

            let no_recent_ltd = updated
                .exec_stats
                .last_ltd_at
                .as_deref()
                .and_then(|raw| DateTime::parse_from_rfc3339(raw.trim()).ok())
                .is_none_or(|dt| dt.with_timezone(&Utc) < now - ChronoDuration::days(30));

            if updated.level == SkillLevel::Lv2Trusted
                && updated.exec_stats.distinct_sessions.len() >= 2
                && updated.exec_stats.plasticity >= 1.15
                && no_recent_ltd
            {
                updated.level = SkillLevel::Lv3Verified;
                updated.status = SkillStatus::Active;
            }
        }
        "outdated" => {
            updated.exec_stats.outdated_count =
                updated.exec_stats.outdated_count.saturating_add(1);
            updated.exec_stats.plasticity =
                (updated.exec_stats.plasticity - 0.32).clamp(0.25, 2.0);
            updated.exec_stats.last_outcome_at = Some(now_iso.clone());
            updated.exec_stats.last_ltd_at = Some(now_iso.clone());
            updated.updated_at = now_iso.clone();

            if updated.exec_stats.plasticity < 0.85 {
                updated.status = SkillStatus::Disputed;
                if updated.level == SkillLevel::Lv3Verified {
                    updated.level = SkillLevel::Lv2Trusted;
                } else if updated.level == SkillLevel::Lv2Trusted
                    && updated.provenance == SkillProvenance::ExternalVideo
                {
                    updated.level = SkillLevel::Lv1Draft;
                }
            }
        }
        other => bail!("unsupported outcome '{other}': expected 'worked' or 'outdated'"),
    }

    let result_skill = updated.clone();
    save_mined_skills(paths, &skills)?;
    let _ = sync_skill_to_corpus(paths, &result_skill)?;

    let node = build_skill_graph_nodes(paths, std::slice::from_ref(&result_skill))?
        .into_iter()
        .next()
        .context("failed to build SkillGraphNode for updated skill")?;
    Ok((result_skill, node))
}

/// Render a [`SkillPlaybook`] as a secret-redacted `SKILL.md` document (pure in-memory,
/// performing zero disk writes).
pub fn render_skill_markdown(skill: &SkillPlaybook) -> String {
    let clean = sanitize_and_redact_skill(skill.clone());
    let verified = clean.level >= SkillLevel::Lv2Trusted && clean.status != SkillStatus::Quarantined;
    let raw_title = if clean.title.trim().is_empty() {
        "Procedural Skill"
    } else {
        clean.title.trim()
    };
    let display_title = if clean.level == SkillLevel::Lv1Draft
        && !raw_title.to_ascii_lowercase().starts_with("[unverified]")
    {
        format!("[unverified] {raw_title}")
    } else {
        raw_title.to_string()
    };
    let name = if clean.id.trim().is_empty() {
        display_title.clone()
    } else {
        clean.id.trim().to_string()
    };
    let scope = normalize_namespace(&clean.scope);

    let mut out = String::with_capacity(512);
    out.push_str("---\n");
    let _ = writeln!(out, "name: \"{}\"", escape_yaml_double_quoted(&name));
    let _ = writeln!(
        out,
        "description: \"{}\"",
        escape_yaml_double_quoted(&display_title)
    );
    let _ = writeln!(out, "provenance: \"{}\"", clean.provenance.as_str());
    let _ = writeln!(out, "level: \"{}\"", clean.level.as_str());
    let _ = writeln!(out, "verified: {verified}");
    let _ = writeln!(out, "status: \"{}\"", clean.status.as_str());
    let _ = writeln!(out, "scope: \"{}\"", escape_yaml_double_quoted(&scope));
    if !clean.trigger_keywords.is_empty() {
        out.push_str("triggers:\n");
        for kw in &clean.trigger_keywords {
            let trimmed = kw.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "  - \"{}\"", escape_yaml_double_quoted(trimmed));
            }
        }
    }
    if !clean.tool_versions.is_empty() {
        out.push_str("tool_versions:\n");
        for tv in &clean.tool_versions {
            let trimmed = tv.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "  - \"{}\"", escape_yaml_double_quoted(trimmed));
            }
        }
    }
    out.push_str("---\n\n");
    let _ = writeln!(out, "# {display_title}\n");

    if !clean.preconditions.is_empty() {
        out.push_str("## Preconditions\n\n");
        for item in &clean.preconditions {
            let trimmed = item.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "- {trimmed}");
            }
        }
        out.push('\n');
    }

    if !clean.steps.is_empty() {
        out.push_str("## Steps\n\n");
        for (idx, step) in clean.steps.iter().enumerate() {
            let trimmed = step.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "{}. {trimmed}", idx + 1);
            }
        }
        out.push('\n');
    }

    if !clean.pitfalls.is_empty() {
        out.push_str("## Pitfalls\n\n");
        for pitfall in &clean.pitfalls {
            let trimmed = pitfall.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "- {trimmed}");
            }
        }
        out.push('\n');
    }

    if !clean.verification_checks.is_empty() {
        out.push_str("## Verification Checks\n\n");
        for check in &clean.verification_checks {
            let trimmed = check.trim();
            if !trimmed.is_empty() {
                let _ = writeln!(out, "- [ ] {trimmed}");
            }
        }
        out.push('\n');
    }

    if !clean.proof_refs.is_empty() {
        out.push_str("## Timestamp Proofs\n\n");
        for proof in &clean.proof_refs {
            let uri = proof.timestamped_uri();
            let caption = proof.caption.trim();
            if caption.is_empty() {
                let _ = writeln!(out, "- `{uri}`");
            } else {
                let _ = writeln!(out, "- `{uri}` — {caption}");
            }
        }
        out.push('\n');
    }

    out
}

fn escape_yaml_double_quoted(raw: &str) -> String {
    raw.replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace(['\r', '\n'], " ")
}

fn build_topic_token_set(title: &str, keywords: &[String]) -> HashSet<String> {
    let mut set = HashSet::new();
    for tok in tokenize(title) {
        if is_valid_keyword(&tok) {
            set.insert(tok);
        }
    }
    for kw in keywords {
        for tok in tokenize(kw) {
            if is_valid_keyword(&tok) {
                set.insert(tok);
            }
        }
    }
    set
}

fn merge_proof_refs(existing: &mut Vec<ProofRef>, incoming: &[ProofRef]) {
    let mut seen: HashSet<(u64, String)> = existing
        .iter()
        .map(|p| (p.t_sec, p.source_uri.trim().to_string()))
        .collect();
    for p in incoming {
        let key = (p.t_sec, p.source_uri.trim().to_string());
        if seen.insert(key) {
            existing.push(p.clone());
        }
    }
}

fn merge_unique_strings(existing: &mut Vec<String>, incoming: &[String]) {
    let mut seen: HashSet<String> = existing.iter().map(|s| s.trim().to_lowercase()).collect();
    for item in incoming {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        if seen.insert(trimmed.to_lowercase()) {
            existing.push(trimmed.to_string());
        }
    }
}

fn sanitize_and_redact_skill(mut skill: SkillPlaybook) -> SkillPlaybook {
    skill.id = redact_secrets(skill.id.trim()).0;
    skill.title = redact_secrets(&skill.title).0;
    skill.scope = redact_secrets(&skill.scope).0;
    skill.trigger_keywords = skill
        .trigger_keywords
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.steps = skill
        .steps
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.pitfalls = skill
        .pitfalls
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.evidence_memory_ids = skill
        .evidence_memory_ids
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.preconditions = skill
        .preconditions
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.verification_checks = skill
        .verification_checks
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.tool_versions = skill
        .tool_versions
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.safety_flags = skill
        .safety_flags
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.requires_skill_ids = skill
        .requires_skill_ids
        .into_iter()
        .map(|s| redact_secrets(&s).0)
        .collect();
    skill.source_uri = skill.source_uri.map(|s| redact_secrets(&s).0);
    skill.source_published_at = skill.source_published_at.map(|s| redact_secrets(&s).0);
    skill.supersedes = skill.supersedes.map(|s| redact_secrets(&s).0);
    for proof in &mut skill.proof_refs {
        proof.source_uri = redact_secrets(&proof.source_uri).0;
        proof.caption = redact_secrets(&proof.caption).0;
    }
    skill.domain_lobe = skill.domain_lobe.min(4);
    skill.confidence = if skill.confidence.is_finite() {
        skill.confidence.clamp(0.0, 1.0)
    } else {
        0.5
    };
    skill.exec_stats.plasticity = if skill.exec_stats.plasticity.is_finite() {
        skill.exec_stats.plasticity.clamp(0.25, 2.0)
    } else {
        1.0
    };
    skill
}

fn sanitize_f64(value: f64, default: f64, min: f64, max: f64) -> f64 {
    if value.is_finite() {
        value.clamp(min, max)
    } else {
        default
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

fn display_title(item: &MemoryItem, max_chars: usize) -> String {
    let trimmed = item.title.trim();
    if !trimmed.is_empty() {
        return truncate_chars(trimmed, max_chars);
    }
    let first_line = item
        .content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or("Untitled Memory");
    let collapsed = collapse_whitespace(first_line);
    truncate_chars(&collapsed, max_chars)
}

fn latest_activity_timestamp(item: &MemoryItem) -> Option<DateTime<Utc>> {
    let candidates = [
        item.last_accessed_at.as_deref(),
        Some(item.updated_at.as_str()),
        Some(item.created_at.as_str()),
    ];
    candidates
        .into_iter()
        .flatten()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .filter_map(|raw| DateTime::parse_from_rfc3339(raw).ok())
        .map(|dt| dt.with_timezone(&Utc))
        .max()
}

fn compute_age_days(item: &MemoryItem, now: DateTime<Utc>) -> f64 {
    match latest_activity_timestamp(item) {
        Some(ts) => {
            let secs = (now - ts).num_seconds().max(0) as f64;
            secs / 86_400.0
        }
        None => 0.0,
    }
}

fn is_already_consolidated(item: &MemoryItem) -> bool {
    item.tags
        .iter()
        .any(|tag| tag.trim().eq_ignore_ascii_case(SLEEP_CONSOLIDATED_TAG))
}

fn memory_token_set(item: &MemoryItem) -> HashSet<String> {
    let mut combined =
        String::with_capacity(item.title.len() + item.content.len() + item.tags.len() * 12 + 4);
    if !item.title.trim().is_empty() {
        combined.push_str(&item.title);
        combined.push(' ');
    }
    combined.push_str(&item.content);
    for tag in &item.tags {
        let trimmed = tag.trim();
        if !trimmed.is_empty() && !trimmed.eq_ignore_ascii_case(SLEEP_CONSOLIDATED_TAG) {
            combined.push(' ');
            combined.push_str(trimmed);
        }
    }
    tokenize(&combined).into_iter().collect()
}

fn normalized_topic_tags(item: &MemoryItem) -> HashSet<String> {
    item.tags
        .iter()
        .map(|t| t.trim().to_lowercase())
        .filter(|t| !t.is_empty() && t != SLEEP_CONSOLIDATED_TAG)
        .collect()
}

fn shares_any_tag(a: &HashSet<String>, b: &HashSet<String>) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    small.iter().any(|tag| large.contains(tag))
}

fn jaccard_similarity(a: &HashSet<String>, b: &HashSet<String>) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    let intersection = small.iter().filter(|tok| large.contains(*tok)).count();
    let union = a.len() + b.len() - intersection;
    if union == 0 {
        0.0
    } else {
        intersection as f64 / union as f64
    }
}

fn jaccard_meets_threshold(a: &HashSet<String>, b: &HashSet<String>, min_similarity: f64) -> bool {
    if a.is_empty() || b.is_empty() {
        return false;
    }
    let (small, large) = if a.len() <= b.len() { (a, b) } else { (b, a) };
    // Exact upper bound: |A ∩ B| / |A ∪ B| <= |small| / |large|.
    if (small.len() as f64 / large.len() as f64) < min_similarity {
        return false;
    }
    jaccard_similarity(small, large) >= min_similarity
}

struct DisjointSet {
    parent: Vec<usize>,
    rank: Vec<u8>,
}

impl DisjointSet {
    fn new(len: usize) -> Self {
        Self {
            parent: (0..len).collect(),
            rank: vec![0; len],
        }
    }

    fn find(&mut self, mut x: usize) -> usize {
        while self.parent[x] != x {
            self.parent[x] = self.parent[self.parent[x]];
            x = self.parent[x];
        }
        x
    }

    fn union(&mut self, a: usize, b: usize) {
        let root_a = self.find(a);
        let root_b = self.find(b);
        if root_a == root_b {
            return;
        }
        match self.rank[root_a].cmp(&self.rank[root_b]) {
            std::cmp::Ordering::Less => self.parent[root_a] = root_b,
            std::cmp::Ordering::Greater => self.parent[root_b] = root_a,
            std::cmp::Ordering::Equal => {
                self.parent[root_b] = root_a;
                self.rank[root_a] = self.rank[root_a].saturating_add(1);
            }
        }
    }
}

fn collect_dsu_components(n: usize, dsu: &mut DisjointSet) -> Vec<Vec<usize>> {
    let mut root_to_comp: HashMap<usize, usize> = HashMap::new();
    let mut components: Vec<Vec<usize>> = Vec::new();
    for local_idx in 0..n {
        let root = dsu.find(local_idx);
        let comp_idx = *root_to_comp.entry(root).or_insert_with(|| {
            let idx = components.len();
            components.push(Vec::new());
            idx
        });
        components[comp_idx].push(local_idx);
    }
    components
}

fn jaccard_connected_components(
    token_sets: &[HashSet<String>],
    min_similarity: f64,
) -> Vec<Vec<usize>> {
    let n = token_sets.len();
    if n == 0 {
        return Vec::new();
    }

    let mut postings: HashMap<&str, Vec<usize>> = HashMap::new();
    for (local_idx, tokens) in token_sets.iter().enumerate() {
        for tok in tokens {
            postings.entry(tok.as_str()).or_default().push(local_idx);
        }
    }

    let mut dsu = DisjointSet::new(n);
    let mut seen_epoch = vec![0usize; n];

    for (i, tokens_i) in token_sets.iter().enumerate() {
        if tokens_i.is_empty() {
            continue;
        }
        let epoch = i + 1;
        for tok in tokens_i {
            let Some(posting) = postings.get(tok.as_str()) else {
                continue;
            };
            // `posting` is strictly ascending because `local_idx` was pushed in 0..n order.
            for &j in posting.iter().rev() {
                if j <= i {
                    break;
                }
                if seen_epoch[j] == epoch {
                    continue;
                }
                seen_epoch[j] = epoch;
                if dsu.find(i) == dsu.find(j) {
                    continue;
                }
                if jaccard_meets_threshold(tokens_i, &token_sets[j], min_similarity) {
                    dsu.union(i, j);
                }
            }
        }
    }

    collect_dsu_components(n, &mut dsu)
}

fn connected_components<F>(indices: &[usize], mut connected: F) -> Vec<Vec<usize>>
where
    F: FnMut(usize, usize) -> bool,
{
    let n = indices.len();
    let mut dsu = DisjointSet::new(n);
    for (i, &idx_i) in indices.iter().enumerate() {
        for (offset, &idx_j) in indices[(i + 1)..].iter().enumerate() {
            let j = i + 1 + offset;
            if dsu.find(i) != dsu.find(j) && connected(idx_i, idx_j) {
                dsu.union(i, j);
            }
        }
    }

    collect_dsu_components(n, &mut dsu)
        .into_iter()
        .map(|comp| comp.into_iter().map(|local_idx| indices[local_idx]).collect())
        .collect()
}

fn average_pairwise_similarity(component: &[usize], token_sets: &[HashSet<String>]) -> f64 {
    if component.len() < 2 {
        return 1.0;
    }
    let sample = &component[..component.len().min(MAX_SIMILARITY_SAMPLE_MEMBERS)];
    let mut sum = 0.0;
    let mut pairs = 0usize;
    for (pos_a, &idx_a) in sample.iter().enumerate() {
        for &idx_b in &sample[(pos_a + 1)..] {
            sum += jaccard_similarity(&token_sets[idx_a], &token_sets[idx_b]);
            pairs += 1;
        }
    }
    if pairs == 0 {
        0.0
    } else {
        (sum / pairs as f64).clamp(0.0, 1.0)
    }
}

fn member_priority_cmp(a: &MemoryItem, b: &MemoryItem) -> std::cmp::Ordering {
    let imp_a = if a.importance.is_finite() {
        a.importance
    } else {
        DEFAULT_IMPORTANCE as f32
    };
    let imp_b = if b.importance.is_finite() {
        b.importance
    } else {
        DEFAULT_IMPORTANCE as f32
    };
    b.pinned
        .cmp(&a.pinned)
        .then_with(|| imp_b.total_cmp(&imp_a))
        .then_with(|| b.updated_at.cmp(&a.updated_at))
        .then_with(|| a.id.cmp(&b.id))
}

fn synthesize_consolidated_card(members: &[&MemoryItem], avg_similarity: f64) -> ConsolidatedCard {
    let namespace = members
        .first()
        .map_or_else(|| DEFAULT_NAMESPACE.to_string(), |m| normalize_namespace(&m.namespace));

    let kind = if members
        .iter()
        .any(|m| matches!(m.kind, MemoryKind::Procedural | MemoryKind::BugFix))
    {
        MemoryKind::Procedural
    } else if members.iter().any(|m| m.kind == MemoryKind::Decision) {
        MemoryKind::Decision
    } else {
        MemoryKind::Semantic
    };

    let primary_title = members
        .first()
        .map_or_else(|| "Consolidated Memory".to_string(), |m| display_title(m, MAX_CARD_TITLE_CHARS));
    let title = if primary_title
        .to_ascii_lowercase()
        .starts_with("consolidated:")
    {
        truncate_chars(&primary_title, MAX_CARD_TITLE_CHARS)
    } else {
        truncate_chars(
            &format!("Consolidated: {primary_title}"),
            MAX_CARD_TITLE_CHARS,
        )
    };

    let mut bullets: Vec<String> = Vec::new();
    let mut seen_sentences: HashSet<String> = HashSet::new();

    for member in members {
        for segment in extract_segments(&member.content) {
            if bullets.len() >= MAX_CARD_BULLETS {
                break;
            }
            let cleaned = truncate_chars(&segment.text, MAX_CARD_BULLET_CHARS);
            let norm_key = cleaned.to_lowercase();
            if norm_key.is_empty() || !seen_sentences.insert(norm_key) {
                continue;
            }
            bullets.push(format!("- {cleaned}"));
        }
    }

    if bullets.is_empty() {
        for member in members {
            if bullets.len() >= MAX_CARD_BULLETS {
                break;
            }
            let fallback = display_title(member, MAX_CARD_BULLET_CHARS);
            let norm_key = fallback.to_lowercase();
            if seen_sentences.insert(norm_key) {
                bullets.push(format!("- {fallback}"));
            }
        }
    }

    let content = bullets.join("\n");

    let mut tags: Vec<String> = Vec::new();
    let mut seen_tags: HashSet<String> = HashSet::new();
    for member in members {
        for raw in &member.tags {
            if tags.len() >= MAX_CARD_TAGS.saturating_sub(1) {
                break;
            }
            let trimmed = raw.trim();
            if trimmed.is_empty() {
                continue;
            }
            let key = trimmed.to_lowercase();
            if seen_tags.insert(key) {
                tags.push(trimmed.to_string());
            }
        }
    }
    if seen_tags.insert(SLEEP_CONSOLIDATED_TAG.to_string()) {
        tags.push(SLEEP_CONSOLIDATED_TAG.to_string());
    }

    let source_memory_ids: Vec<String> = members.iter().map(|m| m.id.clone()).collect();

    ConsolidatedCard {
        title,
        namespace,
        kind,
        content,
        tags,
        source_memory_ids,
        committed_memory_id: None,
        avg_similarity,
    }
}

fn is_procedural_candidate(item: &MemoryItem) -> bool {
    if matches!(
        item.kind,
        MemoryKind::Procedural | MemoryKind::BugFix | MemoryKind::Decision
    ) {
        return true;
    }

    let combined = format!("{} {}", item.title, item.content);
    if TH_PROCEDURAL_CUES.iter().any(|cue| combined.contains(cue)) {
        return true;
    }

    let lower = combined.to_lowercase();
    if EN_PROCEDURAL_CUES
        .iter()
        .any(|cue| contains_ascii_word(&lower, cue))
    {
        return true;
    }

    item.content
        .lines()
        .any(|line| strip_list_prefix(line.trim()).1)
}

fn build_skill_playbook(members: &[&MemoryItem], now_iso: &str) -> SkillPlaybook {
    let scope = members
        .first()
        .map_or_else(|| DEFAULT_NAMESPACE.to_string(), |m| normalize_namespace(&m.namespace));
    let title = members
        .first()
        .map_or_else(|| "Procedural Playbook".to_string(), |m| display_title(m, MAX_SKILL_TITLE_CHARS));

    let trigger_keywords = extract_trigger_keywords(members);
    let (steps, pitfalls) = extract_steps_and_pitfalls(members);

    let mut evidence_memory_ids: Vec<String> = members.iter().map(|m| m.id.clone()).collect();
    let mut id_seed_ids = evidence_memory_ids.clone();
    id_seed_ids.sort();
    id_seed_ids.dedup();
    let id = deterministic_skill_id(&scope, &id_seed_ids);

    // Preserve deterministic priority ordering while removing any accidental duplicates.
    let mut seen_ids = HashSet::new();
    evidence_memory_ids.retain(|mid| seen_ids.insert(mid.clone()));

    let avg_importance: f64 = members
        .iter()
        .map(|m| {
            if m.importance.is_finite() {
                f64::from(m.importance).clamp(0.0, 1.0)
            } else {
                DEFAULT_IMPORTANCE
            }
        })
        .sum::<f64>()
        / (members.len().max(1) as f64);

    let kind_bonus = if members
        .iter()
        .any(|m| matches!(m.kind, MemoryKind::Procedural | MemoryKind::BugFix))
    {
        0.12
    } else {
        0.05
    };
    let multi_bonus = (members.len().saturating_sub(1) as f64 * 0.12).min(0.30);
    let pin_bonus = if members.iter().any(|m| m.pinned) {
        0.15
    } else {
        0.0
    };
    let structure_bonus = if !steps.is_empty() { 0.06 } else { 0.0 };
    let confidence =
        (0.35 + avg_importance * 0.20 + kind_bonus + multi_bonus + pin_bonus + structure_bonus)
            .clamp(0.3, 0.98);

    let updated_at = members
        .iter()
        .filter_map(|m| latest_activity_timestamp(m))
        .max()
        .map_or_else(|| now_iso.to_string(), |dt| dt.to_rfc3339());

    SkillPlaybook {
        id,
        title,
        scope,
        trigger_keywords,
        steps,
        pitfalls,
        evidence_memory_ids,
        confidence,
        updated_at,
        ..Default::default()
    }
}

fn deterministic_skill_id(scope: &str, sorted_memory_ids: &[String]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(scope.trim().to_lowercase().as_bytes());
    hasher.update(b"\0");
    hasher.update(sorted_memory_ids.join(",").as_bytes());
    let digest = hex::encode(hasher.finalize());
    format!("skill-{}", &digest[..SKILL_ID_HEX_CHARS])
}

fn extract_trigger_keywords(members: &[&MemoryItem]) -> Vec<String> {
    let mut scores: HashMap<String, usize> = HashMap::new();

    for member in members {
        for tag in &member.tags {
            let trimmed = tag.trim();
            if trimmed.is_empty() || trimmed.eq_ignore_ascii_case(SLEEP_CONSOLIDATED_TAG) {
                continue;
            }
            for tok in tokenize(trimmed) {
                if is_valid_keyword(&tok) {
                    *scores.entry(tok).or_insert(0) += 4;
                }
            }
        }
        for tok in tokenize(&member.title) {
            if is_valid_keyword(&tok) {
                *scores.entry(tok).or_insert(0) += 3;
            }
        }
        for tok in tokenize(&member.content) {
            if is_valid_keyword(&tok) {
                *scores.entry(tok).or_insert(0) += 1;
            }
        }
    }

    let mut ranked: Vec<(String, usize)> = scores.into_iter().collect();
    ranked.sort_by(|(tok_a, score_a), (tok_b, score_b)| {
        score_b
            .cmp(score_a)
            .then_with(|| tok_b.chars().count().cmp(&tok_a.chars().count()))
            .then_with(|| tok_a.cmp(tok_b))
    });

    let mut selected: Vec<String> = Vec::with_capacity(MAX_SKILL_KEYWORDS);
    for (tok, _) in ranked {
        if selected.len() >= MAX_SKILL_KEYWORDS {
            break;
        }
        // Avoid filling keyword slots with short Thai n-gram fragments of an already-chosen term.
        if contains_thai(&tok)
            && selected
                .iter()
                .any(|existing| contains_thai(existing) && existing.contains(&tok))
        {
            continue;
        }
        selected.push(tok);
    }

    selected
}

fn is_valid_keyword(tok: &str) -> bool {
    if tok.is_empty() || tok == SLEEP_CONSOLIDATED_TAG || is_stopword(tok) {
        return false;
    }
    if tok.chars().all(|ch| ch.is_ascii_digit()) {
        return false;
    }
    if tok.is_ascii() && tok.len() < 2 {
        return false;
    }
    if contains_thai(tok) && tok.chars().count() < 2 {
        return false;
    }
    true
}

fn extract_steps_and_pitfalls(members: &[&MemoryItem]) -> (Vec<String>, Vec<String>) {
    let mut steps: Vec<String> = Vec::new();
    let mut pitfalls: Vec<String> = Vec::new();
    let mut fallback_steps: Vec<String> = Vec::new();
    let mut seen_steps: HashSet<String> = HashSet::new();
    let mut seen_pitfalls: HashSet<String> = HashSet::new();
    let mut seen_fallbacks: HashSet<String> = HashSet::new();

    for member in members {
        for segment in extract_segments(&member.content) {
            let line = truncate_chars(&segment.text, MAX_SKILL_LINE_CHARS);
            let norm = line.to_lowercase();
            if norm.is_empty() {
                continue;
            }

            if is_pitfall_sentence(&line, &norm) {
                if pitfalls.len() < MAX_SKILL_PITFALLS && seen_pitfalls.insert(norm) {
                    pitfalls.push(line);
                }
                continue;
            }

            if segment.explicit_step || is_actionable_step(&line, &norm) {
                if steps.len() < MAX_SKILL_STEPS && seen_steps.insert(norm) {
                    steps.push(line);
                }
            } else if fallback_steps.len() < MAX_SKILL_STEPS && seen_fallbacks.insert(norm) {
                fallback_steps.push(line);
            }
        }
    }

    if steps.is_empty() {
        for line in fallback_steps {
            if steps.len() >= MAX_SKILL_STEPS {
                break;
            }
            steps.push(line);
        }
    }

    (steps, pitfalls)
}

fn is_pitfall_sentence(raw: &str, lower: &str) -> bool {
    if TH_PITFALL_CUES.iter().any(|cue| raw.contains(cue)) {
        return true;
    }
    let normalized_apos: Cow<'_, str> = if lower.contains('\u{2019}') {
        Cow::Owned(lower.replace('\u{2019}', "'"))
    } else {
        Cow::Borrowed(lower)
    };
    if EN_PITFALL_PHRASES
        .iter()
        .any(|phrase| contains_ascii_word(&normalized_apos, phrase))
    {
        return true;
    }
    EN_PITFALL_WORDS
        .iter()
        .any(|word| contains_ascii_word(&normalized_apos, word))
}

fn is_actionable_step(raw: &str, lower: &str) -> bool {
    if TH_STEP_CUES.iter().any(|cue| raw.contains(cue)) {
        return true;
    }
    EN_STEP_VERBS
        .iter()
        .any(|verb| contains_ascii_word(lower, verb))
}

#[derive(Debug)]
struct TextSegment {
    text: String,
    explicit_step: bool,
}

fn extract_segments(content: &str) -> Vec<TextSegment> {
    let mut out = Vec::new();
    for raw_line in content.lines() {
        let trimmed = raw_line.trim();
        if trimmed.is_empty() {
            continue;
        }
        for piece in split_sentences_preserving_list_numbers(trimmed) {
            let (stripped, explicit_step) = strip_list_prefix(piece.trim());
            let cleaned = collapse_whitespace(stripped);
            if !cleaned.is_empty() {
                out.push(TextSegment {
                    text: cleaned,
                    explicit_step,
                });
            }
        }
    }
    out
}

fn split_sentences_preserving_list_numbers(line: &str) -> Vec<&str> {
    let mut parts = Vec::new();
    let mut start = 0usize;
    let bytes = line.as_bytes();
    let mut i = 0usize;

    while i < bytes.len() {
        let b = bytes[i];
        if matches!(b, b'.' | b'!' | b'?') {
            let next_is_ws = bytes
                .get(i + 1)
                .is_some_and(|next| next.is_ascii_whitespace());
            if next_is_ws && !(b == b'.' && is_list_number_before_dot(&line[start..i])) {
                let slice = line[start..=i].trim();
                if !slice.is_empty() {
                    parts.push(slice);
                }
                i += 1;
                while i < bytes.len() && bytes[i].is_ascii_whitespace() {
                    i += 1;
                }
                start = i;
                continue;
            }
        }
        i += 1;
    }

    if start < line.len() {
        let tail = line[start..].trim();
        if !tail.is_empty() {
            parts.push(tail);
        }
    }

    parts
}

fn is_list_number_before_dot(prefix: &str) -> bool {
    let trimmed = prefix.trim();
    if trimmed.is_empty() {
        return false;
    }
    let last_token = trimmed
        .rsplit_once(char::is_whitespace)
        .map_or(trimmed, |(_, tok)| tok);
    !last_token.is_empty()
        && last_token.len() <= 3
        && last_token.bytes().all(|b| b.is_ascii_digit())
}

fn strip_list_prefix(line: &str) -> (&str, bool) {
    let trimmed = line.trim();
    for bullet in ["- ", "* ", "• ", "▪ "] {
        if let Some(rest) = trimmed.strip_prefix(bullet) {
            return (rest.trim(), true);
        }
    }

    let digit_len = trimmed
        .bytes()
        .take_while(u8::is_ascii_digit)
        .count();
    if digit_len > 0 && digit_len <= 3 {
        let after_digits = &trimmed[digit_len..];
        if let Some(rest) = after_digits
            .strip_prefix(". ")
            .or_else(|| after_digits.strip_prefix(") "))
            .or_else(|| after_digits.strip_prefix(": "))
        {
            return (rest.trim(), true);
        }
    }

    for prefix in ["step ", "Step ", "STEP "] {
        if let Some(after) = trimmed.strip_prefix(prefix) {
            let d = after.bytes().take_while(u8::is_ascii_digit).count();
            if d > 0 && d <= 3 {
                let after_d = &after[d..];
                if let Some(rest) = after_d
                    .strip_prefix(": ")
                    .or_else(|| after_d.strip_prefix(". "))
                    .or_else(|| after_d.strip_prefix(" - "))
                {
                    return (rest.trim(), true);
                }
            }
        }
    }

    if let Some(after) = trimmed.strip_prefix("ขั้นตอนที่ ") {
        let d = after.bytes().take_while(u8::is_ascii_digit).count();
        if d > 0 && d <= 3 {
            let after_d = &after[d..];
            if let Some(rest) = after_d
                .strip_prefix(": ")
                .or_else(|| after_d.strip_prefix(' '))
            {
                return (rest.trim(), true);
            }
        }
    }

    (trimmed, false)
}

fn collapse_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn contains_thai(text: &str) -> bool {
    text.chars().any(|ch| ('\u{0E00}'..='\u{0E7F}').contains(&ch))
}

fn contains_ascii_word(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0usize;
    while let Some(rel) = haystack[start..].find(needle) {
        let abs = start + rel;
        let end = abs + needle.len();
        let before_alnum = haystack[..abs]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric);
        let after_alnum = haystack[end..]
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric);
        if !before_alnum && !after_alnum {
            return true;
        }
        start = abs + 1;
        while start < haystack.len() && !haystack.is_char_boundary(start) {
            start += 1;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::load_documents;
    use crate::brain::memory::remember_many;
    use chrono::Duration;
    use tempfile::tempdir;

    fn make_memory_item(
        id: &str,
        namespace: &str,
        kind: MemoryKind,
        pinned: bool,
        importance: f32,
        access_count: u64,
        age_days: i64,
    ) -> MemoryItem {
        let ts = (Utc::now() - Duration::days(age_days)).to_rfc3339();
        MemoryItem {
            id: id.to_string(),
            content: format!("Memory content for {id}"),
            title: format!("Title {id}"),
            kind,
            namespace: namespace.to_string(),
            tags: Vec::new(),
            source_agent: "test".to_string(),
            source_ref: None,
            importance,
            pinned,
            created_at: ts.clone(),
            updated_at: ts,
            last_accessed_at: None,
            access_count,
            expires_at: None,
            supersedes: None,
            content_hash: String::new(),
            metadata: BTreeMap::new(),
            ..Default::default()
        }
    }

    #[test]
    fn test_ebbinghaus_retention_pinned_never_decays_and_access_reinforces() {
        let pinned_old = make_memory_item("mem-pinned", "ops", MemoryKind::Decision, true, 0.2, 0, 180);
        let cold_old = make_memory_item("mem-cold", "ops", MemoryKind::Episodic, false, 0.5, 0, 90);
        let reinforced_old =
            make_memory_item("mem-reinforced", "ops", MemoryKind::Episodic, false, 0.5, 10, 90);
        let fresh_unpinned =
            make_memory_item("mem-fresh", "ops", MemoryKind::Episodic, false, 0.1, 0, 5);

        let scores = compute_memory_retention(
            &[pinned_old, cold_old, reinforced_old, fresh_unpinned],
            0.25,
        );
        assert_eq!(scores.len(), 4);

        // Most-stale memory is sorted first.
        assert_eq!(scores[0].memory_id, "mem-cold");
        assert!(scores[0].stale_candidate);
        assert!(scores[0].retention < 0.25);

        let reinforced = scores
            .iter()
            .find(|s| s.memory_id == "mem-reinforced")
            .expect("reinforced score present");
        assert!(reinforced.stability_days > scores[0].stability_days);
        assert!(reinforced.retention > scores[0].retention);
        assert!(!reinforced.stale_candidate);

        // Fresh unpinned memory (< 14 days) is never flagged stale.
        let fresh = scores
            .iter()
            .find(|s| s.memory_id == "mem-fresh")
            .expect("fresh score present");
        assert!(!fresh.stale_candidate);

        // Pinned standing rule never decays and is sorted last.
        let pinned = scores.last().expect("pinned score last");
        assert_eq!(pinned.memory_id, "mem-pinned");
        assert!((pinned.retention - 1.0).abs() < f64::EPSILON);
        assert!((pinned.stability_days - PINNED_STABILITY_DAYS).abs() < f64::EPSILON);
        assert!(!pinned.stale_candidate);
    }

    #[test]
    fn test_consolidate_sleep_dry_run_vs_commit_clusters_same_namespace_only() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let m1 = remember(
            &paths,
            RememberRequest {
                title: Some("Postgres PgBouncer pooling".to_string()),
                content: "Configure PgBouncer transaction pooling for Postgres database stability with pool_size 25.".to_string(),
                kind: Some(MemoryKind::Episodic),
                namespace: Some("backend".to_string()),
                tags: vec!["postgres".to_string(), "pgbouncer".to_string()],
                ..Default::default()
            },
        )
        .expect("remember m1");

        let m2 = remember(
            &paths,
            RememberRequest {
                title: Some("Postgres PgBouncer pooling limit".to_string()),
                content: "Tune PgBouncer transaction pooling for Postgres database stability with pool_size 50.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("backend".to_string()),
                tags: vec!["postgres".to_string(), "pgbouncer".to_string()],
                ..Default::default()
            },
        )
        .expect("remember m2");

        // Identical topic in a DIFFERENT namespace must NEVER be merged with `backend`.
        let m3 = remember(
            &paths,
            RememberRequest {
                title: Some("Postgres PgBouncer pooling sandbox".to_string()),
                content: "Configure PgBouncer transaction pooling for Postgres database stability with pool_size 25.".to_string(),
                kind: Some(MemoryKind::Episodic),
                namespace: Some("sandbox".to_string()),
                tags: vec!["postgres".to_string(), "pgbouncer".to_string()],
                ..Default::default()
            },
        )
        .expect("remember m3");

        // 1) Dry run must NOT mutate memories.jsonl.
        let dry_cfg = ConsolidationConfig::default();
        let dry_report = consolidate_memories_sleep(&paths, &dry_cfg).expect("dry run");
        assert!(dry_report.dry_run);
        assert_eq!(dry_report.total_active_memories, 3);
        assert_eq!(dry_report.clusters_found, 1);
        assert_eq!(dry_report.cards_created, 0);
        assert_eq!(dry_report.cards.len(), 1);
        assert_eq!(dry_report.cards[0].namespace, "backend");
        assert_eq!(dry_report.cards[0].kind, MemoryKind::Procedural);
        assert!(dry_report.cards[0].committed_memory_id.is_none());
        assert!(dry_report.cards[0].source_memory_ids.contains(&m1.id));
        assert!(dry_report.cards[0].source_memory_ids.contains(&m2.id));
        assert!(!dry_report.cards[0].source_memory_ids.contains(&m3.id));
        assert_eq!(list_active_memories(&paths, None).expect("active").len(), 3);

        // 2) Commit persists consolidated card, supersedes first fragment, and syncs corpus.
        let commit_cfg = ConsolidationConfig {
            commit: true,
            supersede_fragments: true,
            ..Default::default()
        };
        let commit_report = consolidate_memories_sleep(&paths, &commit_cfg).expect("commit run");
        assert!(!commit_report.dry_run);
        assert_eq!(commit_report.clusters_found, 1);
        assert_eq!(commit_report.cards_created, 1);

        let committed_id = commit_report.cards[0]
            .committed_memory_id
            .as_deref()
            .expect("committed memory id");
        let active_after = list_active_memories(&paths, None).expect("active after");
        let saved = active_after
            .iter()
            .find(|m| m.id == committed_id)
            .expect("consolidated card persisted");
        assert!(saved
            .tags
            .iter()
            .any(|t| t.eq_ignore_ascii_case(SLEEP_CONSOLIDATED_TAG)));
        assert!(saved.metadata.contains_key("consolidated_from"));
        assert_eq!(
            saved.supersedes.as_deref(),
            commit_report.cards[0].source_memory_ids.first().map(String::as_str)
        );

        let docs = load_documents(&paths).expect("load corpus docs");
        assert!(docs.iter().any(|d| d.id == format!("memdoc:{committed_id}")));
    }

    #[test]
    fn test_consolidate_sleep_skips_already_consolidated_cards() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        remember(
            &paths,
            RememberRequest {
                title: Some("Consolidated: Redis cache eviction".to_string()),
                content: "- Configure Redis allkeys-lru eviction policy for session cache cluster.".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("infra".to_string()),
                tags: vec!["redis".to_string(), SLEEP_CONSOLIDATED_TAG.to_string()],
                ..Default::default()
            },
        )
        .expect("remember consolidated 1");

        remember(
            &paths,
            RememberRequest {
                title: Some("Consolidated: Redis cache tuning".to_string()),
                content: "- Configure Redis allkeys-lru eviction policy and maxmemory 4gb for session cache cluster.".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("infra".to_string()),
                tags: vec!["redis".to_string(), "SLEEP_CONSOLIDATED".to_string()],
                ..Default::default()
            },
        )
        .expect("remember consolidated 2");

        let report = consolidate_memories_sleep(
            &paths,
            &ConsolidationConfig {
                commit: false,
                min_cluster_size: 2,
                min_similarity: 0.25,
                ..Default::default()
            },
        )
        .expect("consolidate");

        assert_eq!(report.total_active_memories, 2);
        assert_eq!(report.clusters_found, 0);
        assert_eq!(report.cards_created, 0);
        assert!(report.cards.is_empty());
    }

    #[test]
    fn test_mine_procedural_skills_extracts_thai_and_english_playbooks_and_pitfalls() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let en_1 = remember(
            &paths,
            RememberRequest {
                title: Some("Release Deployment Checklist".to_string()),
                content: "1. Run cargo test across the workspace before tagging.\n2. Build release binary and verify health endpoint.\nNever deploy directly to production without a database backup.".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("ops".to_string()),
                tags: vec!["deploy".to_string(), "release".to_string()],
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember en_1");

        let en_2 = remember(
            &paths,
            RememberRequest {
                title: Some("Release Rollback Pitfall".to_string()),
                content: "3. Check migration status after deployment.\nAvoid skipping schema rollback tests because silent errors fail later.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("ops".to_string()),
                tags: vec!["deploy".to_string()],
                ..Default::default()
            },
        )
        .expect("remember en_2");

        let th_1 = remember(
            &paths,
            RememberRequest {
                title: Some("ขั้นตอนการอัปเกรดฐานข้อมูล".to_string()),
                content: "1. ตรวจสอบพื้นที่ดิสก์และคอนฟิกฐานข้อมูลก่อนเริ่มอัปเกรด\n2. รันคำสั่งสำรองข้อมูลทุกครั้งก่อนย้ายโครงสร้างตาราง\nห้ามลบไฟล์สำรองฐานข้อมูลก่อนตรวจสอบระบบเสร็จสิ้น\nระวังปัญหาหน่วยความจำเต็มระหว่างดัชนีทำงาน".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("thai-ops".to_string()),
                tags: vec!["ฐานข้อมูล".to_string(), "อัปเกรด".to_string()],
                ..Default::default()
            },
        )
        .expect("remember th_1");

        let skills = mine_procedural_skills(&paths, None, None).expect("mine skills");
        assert_eq!(skills.len(), 2);

        let ops_skill = skills
            .iter()
            .find(|s| s.scope == "ops")
            .expect("English ops skill mined");
        assert!(ops_skill.id.starts_with("skill-"));
        assert_eq!(ops_skill.id.len(), 6 + SKILL_ID_HEX_CHARS);
        assert!(ops_skill.evidence_memory_ids.contains(&en_1.id));
        assert!(ops_skill.evidence_memory_ids.contains(&en_2.id));
        assert!(!ops_skill.trigger_keywords.is_empty());
        assert!(ops_skill.trigger_keywords.len() <= MAX_SKILL_KEYWORDS);
        assert!(ops_skill.steps.len() >= 2 && ops_skill.steps.len() <= MAX_SKILL_STEPS);
        assert!(ops_skill.pitfalls.len() >= 2 && ops_skill.pitfalls.len() <= MAX_SKILL_PITFALLS);
        assert!((0.3..=0.98).contains(&ops_skill.confidence));

        let thai_skill = skills
            .iter()
            .find(|s| s.scope == "thai-ops")
            .expect("Thai skill mined via procedural cues");
        assert!(thai_skill.id.starts_with("skill-"));
        assert_eq!(thai_skill.evidence_memory_ids, [th_1.id]);
        assert!(!thai_skill.trigger_keywords.is_empty());
        assert!(thai_skill.steps.len() >= 2);
        assert!(thai_skill.pitfalls.len() >= 2);
        assert!(thai_skill.pitfalls.iter().any(|p| p.contains("ห้าม")));
        assert!(thai_skill.pitfalls.iter().any(|p| p.contains("ระวัง")));
        assert!((0.3..=0.98).contains(&thai_skill.confidence));
        // Multi-memory + pinned ops playbook should score higher confidence than single unpinned Thai memory.
        assert!(ops_skill.confidence > thai_skill.confidence);

        let saved_path = save_mined_skills(&paths, &skills).expect("save skills");
        assert_eq!(saved_path, skills_file_path(&paths));
        let reloaded = load_mined_skills(&paths, None).expect("reload skills");
        assert_eq!(reloaded.len(), 2);
        assert_eq!(reloaded[0].id, skills[0].id);
    }

    #[test]
    fn test_mine_and_load_skills_enforces_scope_isolation() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        remember(
            &paths,
            RememberRequest {
                title: Some("Alpha CI Runbook".to_string()),
                content: "1. Run lint checks.\nNever merge failing builds.".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("alpha".to_string()),
                tags: vec!["ci".to_string()],
                ..Default::default()
            },
        )
        .expect("remember alpha");

        remember(
            &paths,
            RememberRequest {
                title: Some("Beta Secret Runbook".to_string()),
                content: "1. Rotate internal signing keys quarterly.\nAvoid logging key digests.".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("beta".to_string()),
                tags: vec!["security".to_string()],
                ..Default::default()
            },
        )
        .expect("remember beta");

        let alpha_only = ["alpha".to_string()];
        let mined_alpha =
            mine_procedural_skills(&paths, None, Some(&alpha_only)).expect("mine alpha");
        assert_eq!(mined_alpha.len(), 1);
        assert_eq!(mined_alpha[0].scope, "alpha");

        // Requesting forbidden scope fails closed with zero items.
        let mined_forbidden =
            mine_procedural_skills(&paths, Some("beta"), Some(&alpha_only)).expect("mine beta");
        assert!(mined_forbidden.is_empty());

        // Empty allowlist fails closed.
        let empty_scopes: [String; 0] = [];
        let mined_empty =
            mine_procedural_skills(&paths, None, Some(&empty_scopes)).expect("mine empty");
        assert!(mined_empty.is_empty());

        // Persist all skills, then verify load_mined_skills enforces scope filtering fail-closed.
        let all_skills = mine_procedural_skills(&paths, None, None).expect("mine all");
        assert_eq!(all_skills.len(), 2);
        save_mined_skills(&paths, &all_skills).expect("save all");

        let loaded_alpha = load_mined_skills(&paths, Some(&alpha_only)).expect("load alpha");
        assert_eq!(loaded_alpha.len(), 1);
        assert_eq!(loaded_alpha[0].scope, "alpha");

        let loaded_empty = load_mined_skills(&paths, Some(&empty_scopes)).expect("load empty");
        assert!(loaded_empty.is_empty());
    }

    #[test]
    fn test_consolidate_empty_store_safe() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        assert!(compute_memory_retention(&[], 0.25).is_empty());

        let report = consolidate_memories_sleep(&paths, &ConsolidationConfig::default())
            .expect("empty store consolidate");
        assert!(report.dry_run);
        assert_eq!(report.total_active_memories, 0);
        assert_eq!(report.clusters_found, 0);
        assert_eq!(report.cards_created, 0);
        assert_eq!(report.stale_candidates_count, 0);
        assert!(report.cards.is_empty());
        assert!(report.retention_scores.is_empty());
        assert!(!report.generated_at.is_empty());

        assert!(mine_procedural_skills(&paths, None, None)
            .expect("empty mine")
            .is_empty());
        assert!(load_mined_skills(&paths, None)
            .expect("empty load")
            .is_empty());
    }

    #[test]
    fn test_consolidate_with_workflow_summary_scoped_and_empty_safe() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Empty store returns well-formed summary with zero skills.
        let empty =
            consolidate_with_workflow_summary(&paths, None, None).expect("empty summary");
        assert_eq!(empty["skills_count"].as_u64(), Some(0));
        assert_eq!(empty["skills"].as_array().map(Vec::len), Some(0));
        assert!(empty["workflows"].is_object());
        assert!(empty["gaps"].is_object());

        // Seed two isolated namespaces and persist mined skills.
        remember(
            &paths,
            RememberRequest {
                title: Some("Alpha Deploy Playbook".to_string()),
                content: "1. Run alpha lint checks.\nNever skip alpha smoke tests.".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("alpha".to_string()),
                tags: vec!["deploy".to_string()],
                ..Default::default()
            },
        )
        .expect("remember alpha");

        remember(
            &paths,
            RememberRequest {
                title: Some("Beta Secret Playbook".to_string()),
                content: "1. Rotate beta-only-secret-key quarterly.\nNever log beta-only-secret-key."
                    .to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("beta".to_string()),
                tags: vec!["security".to_string()],
                ..Default::default()
            },
        )
        .expect("remember beta");

        let all_skills = mine_procedural_skills(&paths, None, None).expect("mine all");
        assert_eq!(all_skills.len(), 2);
        save_mined_skills(&paths, &all_skills).expect("save all");

        // Namespace filter without token allowlist narrows skills to requested scope.
        let alpha_ns =
            consolidate_with_workflow_summary(&paths, Some("alpha"), None).expect("alpha ns");
        assert_eq!(alpha_ns["skills_count"].as_u64(), Some(1));
        assert_eq!(alpha_ns["skills"][0]["scope"].as_str(), Some("alpha"));
        assert!(!alpha_ns.to_string().contains("beta-only-secret-key"));

        // Token allowlist enforces scope isolation.
        let alpha_only = ["alpha".to_string()];
        let alpha_scoped = consolidate_with_workflow_summary(&paths, None, Some(&alpha_only))
            .expect("alpha scoped");
        assert_eq!(alpha_scoped["skills_count"].as_u64(), Some(1));
        assert_eq!(alpha_scoped["skills"][0]["scope"].as_str(), Some("alpha"));
        assert!(alpha_scoped["workflows"].is_object());
        assert!(alpha_scoped["gaps"].is_object());
        assert!(!alpha_scoped.to_string().contains("beta-only-secret-key"));

        // Explicit matching namespace + allowlist succeeds.
        let alpha_exact =
            consolidate_with_workflow_summary(&paths, Some("alpha"), Some(&alpha_only))
                .expect("alpha exact");
        assert_eq!(alpha_exact["skills_count"].as_u64(), Some(1));
        assert_eq!(alpha_exact["skills"][0]["scope"].as_str(), Some("alpha"));

        // Forbidden namespace fails closed via narrow_scopes.
        let forbidden_err =
            consolidate_with_workflow_summary(&paths, Some("beta"), Some(&alpha_only))
                .expect_err("forbidden scope must fail closed");
        assert!(forbidden_err.to_string().contains("forbidden scope"));

        // Empty allowlist fails closed via narrow_scopes.
        let empty_scopes: [String; 0] = [];
        let denied_err = consolidate_with_workflow_summary(&paths, None, Some(&empty_scopes))
            .expect_err("empty allowlist must fail closed");
        assert!(denied_err.to_string().contains("forbidden scope"));
    }

    #[test]
    fn test_consolidate_sleep_scale_200_memories_multi_namespace_isolated() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let namespaces = ["alpha", "beta", "gamma", "delta"];
        let topics = [
            (
                "postgres",
                "Postgres PgBouncer pooling",
                "Optimize Postgres PgBouncer transaction pooling connection limits",
            ),
            (
                "kubernetes",
                "Kubernetes ingress routing",
                "Configure Kubernetes ingress envoy canary traffic routing",
            ),
            (
                "kafka",
                "Kafka partition rebalance",
                "Monitor Kafka broker partition consumer rebalance throughput",
            ),
            (
                "redis",
                "Redis sentinel eviction",
                "Tune Redis sentinel eviction slab memory threshold",
            ),
            (
                "terraform",
                "Terraform backend locking",
                "Verify Terraform workspace backend dynamodb state locking",
            ),
        ];
        let variants = [
            "amber", "bravo", "cedar", "drift", "ember", "frost", "grove", "haven", "ivory",
            "juniper",
        ];

        let mut reqs = Vec::with_capacity(namespaces.len() * topics.len() * variants.len());
        for ns in namespaces {
            for (tag, title_prefix, body) in topics {
                for (variant_idx, variant) in variants.iter().enumerate() {
                    reqs.push(RememberRequest {
                        title: Some(format!("{title_prefix} {variant}")),
                        content: format!("{body} {variant} {ns}."),
                        kind: Some(if variant_idx < 5 {
                            MemoryKind::Episodic
                        } else {
                            MemoryKind::Semantic
                        }),
                        namespace: Some(ns.to_string()),
                        tags: vec![tag.to_string()],
                        ..Default::default()
                    });
                }
            }
        }
        assert_eq!(reqs.len(), 200);

        let seeded = remember_many(&paths, reqs).expect("seed 200 memories");
        assert_eq!(seeded.len(), 200);
        let id_to_ns: HashMap<String, String> = seeded
            .iter()
            .map(|m| (m.id.clone(), m.namespace.clone()))
            .collect();

        // 1) Dry-run across 200 memories is deterministic and preserves strict namespace isolation.
        let dry_cfg = ConsolidationConfig::default();
        let dry_1 = consolidate_memories_sleep(&paths, &dry_cfg).expect("dry run 1");
        let dry_2 = consolidate_memories_sleep(&paths, &dry_cfg).expect("dry run 2");

        assert!(dry_1.dry_run);
        assert_eq!(dry_1.total_active_memories, 200);
        assert_eq!(dry_1.clusters_found, 20);
        assert_eq!(dry_1.cards_created, 0);
        assert_eq!(dry_1.cards.len(), 20);
        assert_eq!(dry_2.cards.len(), 20);
        assert!(dry_1.cards.windows(2).all(|w| w[0].namespace <= w[1].namespace));

        let mut ns_card_counts: BTreeMap<String, usize> = BTreeMap::new();
        for (c1, c2) in dry_1.cards.iter().zip(dry_2.cards.iter()) {
            assert_eq!(c1.namespace, c2.namespace);
            assert_eq!(c1.title, c2.title);
            assert_eq!(c1.source_memory_ids, c2.source_memory_ids);
            assert_eq!(c1.content, c2.content);
            assert_eq!(c1.source_memory_ids.len(), 10);
            *ns_card_counts.entry(c1.namespace.clone()).or_insert(0) += 1;

            for src_id in &c1.source_memory_ids {
                assert_eq!(
                    id_to_ns.get(src_id).map(String::as_str),
                    Some(c1.namespace.as_str()),
                    "cross-namespace source leakage detected"
                );
            }
            for other_ns in namespaces {
                if other_ns != c1.namespace {
                    assert!(
                        !c1.content.contains(other_ns),
                        "card in {} leaked content from {}",
                        c1.namespace,
                        other_ns
                    );
                }
            }
        }
        assert_eq!(ns_card_counts.len(), 4);
        for ns in namespaces {
            assert_eq!(ns_card_counts.get(ns), Some(&5));
        }

        // 2) Commit run consolidates all 20 clusters cleanly without cross-namespace contamination.
        let commit_cfg = ConsolidationConfig {
            commit: true,
            supersede_fragments: true,
            ..Default::default()
        };
        let commit_1 = consolidate_memories_sleep(&paths, &commit_cfg).expect("commit run 1");
        assert!(!commit_1.dry_run);
        assert_eq!(commit_1.total_active_memories, 200);
        assert_eq!(commit_1.clusters_found, 20);
        assert_eq!(commit_1.cards_created, 20);
        assert_eq!(commit_1.cards.len(), 20);

        for card in &commit_1.cards {
            assert!(card.committed_memory_id.is_some());
            assert_eq!(card.source_memory_ids.len(), 10);
            for src_id in &card.source_memory_ids {
                assert_eq!(
                    id_to_ns.get(src_id).map(String::as_str),
                    Some(card.namespace.as_str())
                );
            }
            for other_ns in namespaces {
                if other_ns != card.namespace {
                    assert!(!card.content.contains(other_ns));
                }
            }
        }

        let active_after_1 = list_active_memories(&paths, None).expect("active after commit 1");
        assert_eq!(active_after_1.len(), 200);
        let consolidated_after_1 = active_after_1
            .iter()
            .filter(|m| is_already_consolidated(m))
            .count();
        assert_eq!(consolidated_after_1, 20);

        // 3) Repeat commit run is strictly idempotent (zero new clusters or cards, unchanged active IDs).
        let commit_2 = consolidate_memories_sleep(&paths, &commit_cfg).expect("commit run 2");
        assert!(!commit_2.dry_run);
        assert_eq!(commit_2.total_active_memories, 200);
        assert_eq!(commit_2.clusters_found, 0);
        assert_eq!(commit_2.cards_created, 0);
        assert!(commit_2.cards.is_empty());

        let active_after_2 = list_active_memories(&paths, None).expect("active after commit 2");
        let ids_after_1: HashSet<&str> = active_after_1.iter().map(|m| m.id.as_str()).collect();
        let ids_after_2: HashSet<&str> = active_after_2.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(ids_after_1, ids_after_2);
    }

    #[test]
    fn test_consolidate_sleep_never_supersedes_or_unpins_pinned_memories() {
        let dir = tempdir().expect("tempdir");
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        // Case 1: Mixed cluster (pinned standing rule + unpinned fragment).
        let pinned_rule = remember(
            &paths,
            RememberRequest {
                title: Some("Postgres PgBouncer production rule".to_string()),
                content: "Always enforce PgBouncer transaction pooling for Postgres database stability.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("mixed".to_string()),
                tags: vec!["postgres".to_string(), "pgbouncer".to_string()],
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember pinned_rule");

        let unpinned_fragment = remember(
            &paths,
            RememberRequest {
                title: Some("Postgres PgBouncer staging note".to_string()),
                content: "Observed PgBouncer transaction pooling for Postgres database stability today.".to_string(),
                kind: Some(MemoryKind::Episodic),
                namespace: Some("mixed".to_string()),
                tags: vec!["postgres".to_string(), "pgbouncer".to_string()],
                pinned: false,
                ..Default::default()
            },
        )
        .expect("remember unpinned_fragment");

        // Case 2: All-pinned cluster (no unpinned member eligible to supersede).
        let pinned_a = remember(
            &paths,
            RememberRequest {
                title: Some("Redis sentinel failover rule".to_string()),
                content: "Always verify Redis sentinel quorum failover threshold before maintenance.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("all-pinned".to_string()),
                tags: vec!["redis".to_string(), "sentinel".to_string()],
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember pinned_a");

        let pinned_b = remember(
            &paths,
            RememberRequest {
                title: Some("Redis sentinel failover checklist".to_string()),
                content: "Always verify Redis sentinel quorum failover threshold after maintenance.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("all-pinned".to_string()),
                tags: vec!["redis".to_string(), "sentinel".to_string()],
                pinned: true,
                ..Default::default()
            },
        )
        .expect("remember pinned_b");

        let report = consolidate_memories_sleep(
            &paths,
            &ConsolidationConfig {
                commit: true,
                supersede_fragments: true,
                ..Default::default()
            },
        )
        .expect("consolidate with supersede_fragments");
        assert_eq!(report.clusters_found, 2);
        assert_eq!(report.cards_created, 2);

        let mixed_card = report
            .cards
            .iter()
            .find(|c| c.namespace == "mixed")
            .expect("mixed card");
        let mixed_committed_id = mixed_card
            .committed_memory_id
            .as_deref()
            .expect("mixed committed id");
        let mixed_active = list_active_memories(&paths, Some("mixed")).expect("mixed active");
        let saved_mixed = mixed_active
            .iter()
            .find(|m| m.id == mixed_committed_id)
            .expect("saved mixed card");
        assert_eq!(
            saved_mixed.supersedes.as_deref(),
            Some(unpinned_fragment.id.as_str())
        );
        let retained_pinned = mixed_active
            .iter()
            .find(|m| m.id == pinned_rule.id)
            .expect("pinned standing rule must remain active");
        assert!(retained_pinned.pinned);
        assert!(mixed_active.iter().all(|m| m.id != unpinned_fragment.id));

        let all_pinned_card = report
            .cards
            .iter()
            .find(|c| c.namespace == "all-pinned")
            .expect("all-pinned card");
        let all_pinned_committed_id = all_pinned_card
            .committed_memory_id
            .as_deref()
            .expect("all-pinned committed id");
        let all_pinned_active =
            list_active_memories(&paths, Some("all-pinned")).expect("all-pinned active");
        let saved_all_pinned = all_pinned_active
            .iter()
            .find(|m| m.id == all_pinned_committed_id)
            .expect("saved all-pinned card");
        assert!(saved_all_pinned.supersedes.is_none());
        let retained_a = all_pinned_active
            .iter()
            .find(|m| m.id == pinned_a.id)
            .expect("pinned_a must remain active");
        let retained_b = all_pinned_active
            .iter()
            .find(|m| m.id == pinned_b.id)
            .expect("pinned_b must remain active");
        assert!(retained_a.pinned);
        assert!(retained_b.pinned);
    }
}
