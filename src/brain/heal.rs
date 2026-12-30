//! Autonomous Brain Health & Self-Healing Engine (PanyaForge v0.6 · Pillar 3).
//!
//! Pure-Rust, zero-LLM deterministic diagnostics and self-healing for the Second Brain
//! memory vault (`<store>/brain/memories.jsonl`) and procedural skills (`<store>/brain/skills.json`):
//! - **Safe-by-default `dry_run = true`** performs strictly ZERO disk writes while returning
//!   complete diagnostics (`health_score`, `health_grade`, MemShift stale repair briefs with
//!   live upstream snippets, contradiction candidates, duplicate clusters, expired residue).
//! - **Fail-closed guest scope isolation** via [`crate::brain::tokens::narrow_scopes`]:
//!   out-of-scope memories are never read, counted, reported, or mutated.
//! - **Protected compaction**: `IdeaStatus::Falsified` dead-end cards, standing rules, and
//!   pinned memories are NEVER compacted, superseded, or modified during duplicate compaction.
//! - **MemShift Stale Repair Briefs**: pairs every stale derived memory with the live,
//!   redacted upstream memory snippets so agents and users immediately see updated truth.
//! - **RAM Session Eviction**: flushes compacted and expired memory IDs from in-RAM
//!   stratified working-memory sessions via [`crate::rag::budget::evict_memory_ids_from_stratified_sessions`].

use crate::brain::consolidate::{mine_procedural_skills, upsert_merge_skills};
use crate::brain::ingest::remove_memory_from_corpus;
use crate::brain::memory::{compute_dependency_key, load_all_memories, memories_file};
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{ConceptEdgeKind, IdeaStatus, MemoryItem, MemoryKind, RepairState};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::rag::budget::evict_memory_ids_from_stratified_sessions;
use crate::redact::redact;
use anyhow::{Context, Result};
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use std::borrow::Cow;
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet, VecDeque};

const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_IMPORTANCE: f32 = 0.7;
const DEFAULT_DUPLICATE_THRESHOLD: f64 = 0.78;
const MIN_DUPLICATE_THRESHOLD: f64 = 0.50;
const MAX_DUPLICATE_THRESHOLD: f64 = 0.99;
const DEFAULT_MAX_REPAIR_BRIEFS: usize = 50;
const MAX_CONTRADICTIONS_REPORTED: usize = 100;
const CONTRADICTION_TOPIC_OVERLAP_MIN: f64 = 0.45;
const NUMERIC_CONTRADICTION_TOPIC_OVERLAP_MIN: f64 = 0.60;
const SNIPPET_MAX_CHARS: usize = 220;
const TITLE_FALLBACK_MAX_CHARS: usize = 80;
const MAX_TAGS_PER_MEMORY: usize = 64;
const IGNORABLE_ZW_CHARS: [char; 4] = ['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'];

const EN_NEGATION_PHRASES: [&str; 15] = [
    "don't",
    "do not",
    "doesn't",
    "does not",
    "must not",
    "should not",
    "shouldn't",
    "can't",
    "no longer",
    "stop using",
    "not use",
    "rather than",
    "turn off",
    "turned off",
    "opt out",
];

const EN_NEGATION_TOKENS: [&str; 22] = [
    "never",
    "avoid",
    "dont",
    "cannot",
    "deprecated",
    "forbid",
    "forbidden",
    "prohibit",
    "prohibited",
    "disable",
    "disabled",
    "deny",
    "denied",
    "reject",
    "rejected",
    "block",
    "blocked",
    "disallow",
    "disallowed",
    "unsupported",
    "false",
    "off",
];

const TH_NEGATION_CUES: [&str; 12] = [
    "ห้าม",
    "ไม่ใช้",
    "อย่า",
    "ไม่ควร",
    "ไม่ต้อง",
    "งดใช้",
    "เลิกใช้",
    "แทนที่จะ",
    "หลีกเลี่ยง",
    "ยกเลิกการใช้",
    "ปิดการใช้งาน",
    "ไม่อนุญาต",
];

const ANTONYM_PAIRS: [(&str, &str); 18] = [
    ("enable", "disable"),
    ("enabled", "disabled"),
    ("allow", "deny"),
    ("allowed", "denied"),
    ("allow", "block"),
    ("allow", "forbid"),
    ("always", "never"),
    ("use", "avoid"),
    ("prefer", "avoid"),
    ("true", "false"),
    ("on", "off"),
    ("require", "forbid"),
    ("required", "optional"),
    ("mandatory", "optional"),
    ("recommended", "deprecated"),
    ("active", "deprecated"),
    ("supported", "unsupported"),
    ("public", "private"),
];

const TH_ANTONYM_PAIRS: [(&str, &str); 3] = [
    ("เปิดการใช้งาน", "ปิดการใช้งาน"),
    ("อนุญาต", "ไม่อนุญาต"),
    ("อนุญาต", "ห้าม"),
];

const EN_TOPIC_STOPWORDS: [&str; 42] = [
    "a", "an", "and", "are", "as", "at", "be", "by", "can", "do", "does", "for", "from", "has",
    "have", "in", "into", "is", "it", "its", "must", "not", "of", "on", "or", "our", "should",
    "that", "the", "their", "this", "to", "we", "will", "with", "use", "using", "always", "never",
    "enable", "disable", "allow",
];

/// Configuration for [`run_brain_heal_scoped`] and [`run_brain_heal`].
///
/// Defaults to `dry_run = true` (zero disk writes) for safe inspection before mutation.
#[derive(Debug, Clone, Serialize, Deserialize)]
#[serde(default)]
pub struct BrainHealConfig {
    pub dry_run: bool,
    pub scope: Option<String>,
    pub auto_compact_duplicates: bool,
    pub auto_prune_expired: bool,
    pub auto_compile_skills: bool,
    pub duplicate_threshold: f64,
    pub max_repair_briefs: usize,
}

impl Default for BrainHealConfig {
    fn default() -> Self {
        Self {
            dry_run: true,
            scope: None,
            auto_compact_duplicates: true,
            auto_prune_expired: true,
            auto_compile_skills: true,
            duplicate_threshold: DEFAULT_DUPLICATE_THRESHOLD,
            max_repair_briefs: DEFAULT_MAX_REPAIR_BRIEFS,
        }
    }
}

/// Actionable MemShift repair brief for a stale derived memory, enriched with live
/// upstream memory snippets so callers see the exact updated truth.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct StaleRepairBrief {
    pub memory_id: String,
    pub title: String,
    pub scope: String,
    pub dependency_key: Option<String>,
    pub stale_reasons: Vec<String>,
    pub upstream_memory_ids: Vec<String>,
    pub upstream_current_snippets: Vec<String>,
    pub recommended_action: String,
}

/// Pair of active same-scope memories exhibiting conflicting assertions on a shared
/// `dependency_key` or high-overlap topic.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ContradictionCandidate {
    pub memory_a_id: String,
    pub memory_b_id: String,
    pub scope: String,
    pub shared_key_or_topic: String,
    pub reason: String,
    pub snippet_a: String,
    pub snippet_b: String,
}

/// Cluster of near-duplicate unprotected active memories within the same scope and `MemoryKind`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct DuplicateCluster {
    pub canonical_id: String,
    pub duplicate_ids: Vec<String>,
    pub scope: String,
    pub max_similarity: f64,
}

/// Deterministic health diagnostic and self-healing execution report for the Second Brain vault.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BrainHealthReport {
    pub dry_run: bool,
    pub computed_at: String,
    pub health_score: u8,
    pub health_grade: String,
    pub total_memories: usize,
    pub active_memories: usize,
    pub stale_count: usize,
    pub falsified_dead_ends_count: usize,
    pub standing_rules_count: usize,
    pub expired_found: usize,
    pub expired_pruned: usize,
    pub duplicate_clusters_found: usize,
    pub duplicates_compacted: usize,
    pub skills_compiled: usize,
    pub ram_sessions_evicted: usize,
    pub stale_repair_briefs: Vec<StaleRepairBrief>,
    pub contradictions: Vec<ContradictionCandidate>,
    pub duplicate_clusters: Vec<DuplicateCluster>,
    pub recommendations: Vec<String>,
}

/// Run autonomous health diagnostics and optional self-healing across all scopes.
pub fn run_brain_heal(paths: &StorePaths, cfg: &BrainHealConfig) -> Result<BrainHealthReport> {
    run_brain_heal_scoped(paths, cfg, None)
}

/// Run deterministic zero-LLM brain health diagnostics and optional self-healing,
/// strictly enforcing fail-closed guest scope isolation via `allowed_scopes`.
///
/// - When `cfg.dry_run == true`, performs **ZERO disk writes** and returns full
///   diagnostics with `expired_pruned == 0`, `duplicates_compacted == 0`, and
///   `skills_compiled == 0`.
/// - When `cfg.dry_run == false`, compacts unprotected duplicate clusters, prunes
///   expired memories, evicts affected IDs from in-RAM stratified sessions, optionally
///   compiles procedural skills, and recomputes `health_score` post-mutation.
pub fn run_brain_heal_scoped(
    paths: &StorePaths,
    cfg: &BrainHealConfig,
    allowed_scopes: Option<&[String]>,
) -> Result<BrainHealthReport> {
    // 1. Fail-closed guest scope resolution.
    let effective_scopes = narrow_scopes(cfg.scope.as_deref(), allowed_scopes)?;
    let dup_threshold = if cfg.duplicate_threshold.is_finite() {
        cfg.duplicate_threshold
            .clamp(MIN_DUPLICATE_THRESHOLD, MAX_DUPLICATE_THRESHOLD)
    } else {
        DEFAULT_DUPLICATE_THRESHOLD
    };

    let now = Utc::now();
    let now_str = now.to_rfc3339();

    let mut all_items = load_all_memories(paths)?;

    // 2. Pre-mutation scoped diagnostic pass (strictly restricted to `effective_scopes`).
    let pre_scoped: Vec<&MemoryItem> = all_items
        .iter()
        .filter(|m| scope_allows(effective_scopes.as_deref(), &m.namespace))
        .collect();

    let expired_ids: Vec<String> = pre_scoped
        .iter()
        .filter(|m| is_expired(m, now))
        .map(|m| m.id.clone())
        .collect();
    let expired_found = expired_ids.len();

    let pre_superseded = collect_superseded_ids_from_refs(&pre_scoped);
    let pre_active: Vec<&MemoryItem> = pre_scoped
        .iter()
        .copied()
        .filter(|m| !is_expired(m, now) && !pre_superseded.contains(m.id.as_str()))
        .collect();

    let pre_contradictions = detect_contradictions(&pre_active);
    let pre_contradiction_pairs: HashSet<(String, String)> = pre_contradictions
        .iter()
        .map(|c| ordered_pair(&c.memory_a_id, &c.memory_b_id))
        .collect();

    let pre_duplicate_clusters =
        detect_duplicate_clusters(&pre_active, dup_threshold, &pre_contradiction_pairs);
    let duplicate_clusters_found = pre_duplicate_clusters.len();

    // 3. Dry-run short-circuit: strictly ZERO disk writes, ZERO RAM evictions.
    if cfg.dry_run {
        let (stale_count, stale_repair_briefs) =
            build_stale_repair_briefs(&pre_active, &pre_scoped, cfg.max_repair_briefs);
        let falsified_dead_ends_count = pre_active
            .iter()
            .filter(|m| is_falsified_dead_end(m))
            .count();
        let standing_rules_count = pre_active.iter().filter(|m| is_standing_rule(m)).count();

        let dup_item_count: usize = pre_duplicate_clusters
            .iter()
            .map(|c| c.duplicate_ids.len())
            .sum();
        let health_score = compute_health_score(
            pre_active.len(),
            stale_count,
            pre_contradictions.len(),
            duplicate_clusters_found,
            dup_item_count,
            expired_found,
        );
        let health_grade = grade_from_score(health_score);
        let recommendations = build_recommendations(
            true,
            stale_count,
            pre_contradictions.len(),
            duplicate_clusters_found,
            expired_found,
        );

        return Ok(BrainHealthReport {
            dry_run: true,
            computed_at: now_str,
            health_score,
            health_grade,
            total_memories: pre_scoped.len(),
            active_memories: pre_active.len(),
            stale_count,
            falsified_dead_ends_count,
            standing_rules_count,
            expired_found,
            expired_pruned: 0,
            duplicate_clusters_found,
            duplicates_compacted: 0,
            skills_compiled: 0,
            ram_sessions_evicted: 0,
            stale_repair_briefs,
            contradictions: pre_contradictions,
            duplicate_clusters: pre_duplicate_clusters,
            recommendations,
        });
    }

    // 4. Live self-healing mutations (strictly confined to in-scope records).
    let mut memories_dirty = false;
    let mut expired_pruned = 0usize;
    let mut duplicates_compacted = 0usize;
    let mut evict_ids: Vec<String> = Vec::new();
    let mut evict_seen: HashSet<String> = HashSet::new();

    // 4a. Prune expired TTL memories in scope.
    if cfg.auto_prune_expired && !expired_ids.is_empty() {
        let expired_set: HashSet<&str> = expired_ids.iter().map(String::as_str).collect();
        let before = all_items.len();
        all_items.retain(|m| {
            let remove = scope_allows(effective_scopes.as_deref(), &m.namespace)
                && expired_set.contains(m.id.as_str());
            !remove
        });
        expired_pruned = before.saturating_sub(all_items.len());
        if expired_pruned > 0 {
            memories_dirty = true;
            for id in &expired_ids {
                if evict_seen.insert(id.clone()) {
                    evict_ids.push(id.clone());
                }
            }
        }
    }

    // 4b. Compact unprotected near-duplicate clusters in scope.
    if cfg.auto_compact_duplicates && !pre_duplicate_clusters.is_empty() {
        for cluster in &pre_duplicate_clusters {
            let compacted = compact_duplicate_cluster(
                &mut all_items,
                cluster,
                effective_scopes.as_deref(),
                &now_str,
            );
            if !compacted.is_empty() {
                memories_dirty = true;
                duplicates_compacted += compacted.len();
                for id in compacted {
                    if evict_seen.insert(id.clone()) {
                        evict_ids.push(id);
                    }
                }
            }
        }
    }

    // 4c. Persist mutated memories.jsonl atomically and clean corpus + RAM sessions.
    if memories_dirty {
        paths.ensure_dirs()?;
        save_all_memories_atomic(paths, &all_items)?;
        for id in &evict_ids {
            let _ = remove_memory_from_corpus(paths, id);
        }
    }

    let ram_sessions_evicted = if !evict_ids.is_empty() {
        evict_memory_ids_from_stratified_sessions(paths, &evict_ids);
        evict_ids.len()
    } else {
        0
    };

    // 4d. Deterministically compile procedural skills when enabled.
    let skills_compiled = if cfg.auto_compile_skills {
        let mined = mine_procedural_skills(paths, cfg.scope.as_deref(), allowed_scopes)?;
        if !mined.is_empty() {
            let count = mined.len();
            let _ = upsert_merge_skills(paths, &mined, allowed_scopes)?;
            count
        } else {
            0
        }
    } else {
        0
    };

    // 5. Post-mutation health re-evaluation so healing measurably improves `health_score`.
    let post_scoped: Vec<&MemoryItem> = all_items
        .iter()
        .filter(|m| scope_allows(effective_scopes.as_deref(), &m.namespace))
        .collect();
    let post_expired = post_scoped.iter().filter(|m| is_expired(m, now)).count();
    let post_superseded = collect_superseded_ids_from_refs(&post_scoped);
    let post_active: Vec<&MemoryItem> = post_scoped
        .iter()
        .copied()
        .filter(|m| !is_expired(m, now) && !post_superseded.contains(m.id.as_str()))
        .collect();

    let (stale_count, stale_repair_briefs) =
        build_stale_repair_briefs(&post_active, &post_scoped, cfg.max_repair_briefs);
    let post_contradictions = detect_contradictions(&post_active);
    let post_contradiction_pairs: HashSet<(String, String)> = post_contradictions
        .iter()
        .map(|c| ordered_pair(&c.memory_a_id, &c.memory_b_id))
        .collect();
    let post_dup_clusters =
        detect_duplicate_clusters(&post_active, dup_threshold, &post_contradiction_pairs);
    let post_dup_item_count: usize = post_dup_clusters.iter().map(|c| c.duplicate_ids.len()).sum();

    let falsified_dead_ends_count = post_active
        .iter()
        .filter(|m| is_falsified_dead_end(m))
        .count();
    let standing_rules_count = post_active.iter().filter(|m| is_standing_rule(m)).count();

    let health_score = compute_health_score(
        post_active.len(),
        stale_count,
        post_contradictions.len(),
        post_dup_clusters.len(),
        post_dup_item_count,
        post_expired,
    );
    let health_grade = grade_from_score(health_score);
    let recommendations = build_recommendations(
        false,
        stale_count,
        post_contradictions.len(),
        post_dup_clusters.len(),
        post_expired,
    );

    Ok(BrainHealthReport {
        dry_run: false,
        computed_at: now_str,
        health_score,
        health_grade,
        total_memories: post_scoped.len(),
        active_memories: post_active.len(),
        stale_count,
        falsified_dead_ends_count,
        standing_rules_count,
        expired_found,
        expired_pruned,
        duplicate_clusters_found,
        duplicates_compacted,
        skills_compiled,
        ram_sessions_evicted,
        stale_repair_briefs,
        contradictions: post_contradictions,
        duplicate_clusters: pre_duplicate_clusters,
        recommendations,
    })
}

// ============================================================================
// Protection, Scope, and Persistence Helpers
// ============================================================================

fn normalize_namespace(ns: &str) -> String {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        DEFAULT_NAMESPACE.to_string()
    } else {
        trimmed.to_string()
    }
}

fn scope_allows(effective_scopes: Option<&[String]>, namespace: &str) -> bool {
    let Some(allowed) = effective_scopes else {
        return true;
    };
    let ns = normalize_namespace(namespace);
    allowed.iter().any(|s| s.eq_ignore_ascii_case(&ns))
}

fn is_expired(item: &MemoryItem, now: DateTime<Utc>) -> bool {
    let Some(raw) = item.expires_at.as_deref() else {
        return false;
    };
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    DateTime::parse_from_rfc3339(trimmed)
        .map(|dt| dt.with_timezone(&Utc) <= now)
        .unwrap_or(false)
}

fn is_falsified_dead_end(item: &MemoryItem) -> bool {
    item.idea_status == Some(IdeaStatus::Falsified)
        || item
            .falsified_reason
            .as_deref()
            .is_some_and(|r| !r.trim().is_empty())
}

fn is_standing_rule(item: &MemoryItem) -> bool {
    item.tags.iter().any(|t| {
        let lower = t.trim().to_ascii_lowercase();
        matches!(
            lower.as_str(),
            "standing_rule" | "standing-rule" | "rule" | "definition"
        )
    }) || (item.pinned
        && matches!(
            item.kind,
            MemoryKind::Decision | MemoryKind::Preference | MemoryKind::Procedural
        ))
}

/// Strict protection guard: Falsified dead-end cards, standing rules, and pinned
/// memories are NEVER compacted, deleted, or superseded during duplicate compaction.
fn is_protected_from_compaction(item: &MemoryItem) -> bool {
    item.pinned || is_falsified_dead_end(item) || is_standing_rule(item)
}

fn collect_superseded_ids_from_refs(items: &[&MemoryItem]) -> HashSet<String> {
    items
        .iter()
        .filter_map(|item| {
            let target = item.supersedes.as_deref()?.trim();
            if target.is_empty() || target == item.id {
                None
            } else {
                Some(target.to_string())
            }
        })
        .collect()
}

fn save_all_memories_atomic(paths: &StorePaths, items: &[MemoryItem]) -> Result<()> {
    let mut out = String::new();
    for item in items {
        let line = serde_json::to_string(item).context("failed to serialize memory item")?;
        out.push_str(&line);
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes())
}

fn sanitize_importance(value: f32) -> f32 {
    if value.is_finite() {
        value.clamp(0.0, 1.0)
    } else {
        DEFAULT_IMPORTANCE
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

fn effective_timestamp_str(item: &MemoryItem) -> &str {
    let updated = item.updated_at.trim();
    if !updated.is_empty() {
        updated
    } else {
        item.created_at.trim()
    }
}

fn compare_recency_desc(a: &MemoryItem, b: &MemoryItem) -> Ordering {
    let ts_a = effective_timestamp_str(a);
    let ts_b = effective_timestamp_str(b);
    match (parse_timestamp(ts_a), parse_timestamp(ts_b)) {
        (Some(dt_a), Some(dt_b)) => dt_b.cmp(&dt_a),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => ts_b.cmp(ts_a),
    }
}

fn make_redacted_snippet(text: &str, max_chars: usize) -> String {
    let redacted = redact(text.trim());
    let single_line = redacted.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&single_line, max_chars)
}

fn display_title(item: &MemoryItem) -> String {
    let raw = item.title.trim();
    if raw.is_empty() {
        make_redacted_snippet(&item.content, TITLE_FALLBACK_MAX_CHARS)
    } else {
        make_redacted_snippet(raw, TITLE_FALLBACK_MAX_CHARS)
    }
}

fn ordered_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

fn merge_tags_ci(target: &mut Vec<String>, incoming: &[String]) {
    for raw in incoming {
        if target.len() >= MAX_TAGS_PER_MEMORY {
            break;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !target
            .iter()
            .any(|existing| existing.eq_ignore_ascii_case(trimmed))
        {
            target.push(trimmed.to_string());
        }
    }
}

// ============================================================================
// MemShift Stale Repair Briefs
// ============================================================================

fn should_track_dependencies(item: &MemoryItem) -> bool {
    !item.derived_from.is_empty()
        || !item.concept_edges.is_empty()
        || item.idea_status.is_some()
        || item
            .source_ref
            .as_deref()
            .is_some_and(|s| !s.trim().is_empty())
}

fn build_stale_repair_briefs(
    active: &[&MemoryItem],
    scoped_all: &[&MemoryItem],
    max_briefs: usize,
) -> (usize, Vec<StaleRepairBrief>) {
    if active.is_empty() {
        return (0, Vec::new());
    }

    let scoped_owned: Vec<MemoryItem> = scoped_all.iter().map(|m| (*m).clone()).collect();

    // Index live active memories strictly by `(normalized_ns_lower, id)`.
    let mut live_by_ns_and_id: HashMap<(String, String), &MemoryItem> =
        HashMap::with_capacity(active.len());
    let mut live_by_ns_and_dep_key: HashMap<(String, String), Vec<&MemoryItem>> = HashMap::new();
    let mut live_rules_by_ns: HashMap<String, Vec<&MemoryItem>> = HashMap::new();

    for &item in active {
        let ns_lower = normalize_namespace(&item.namespace).to_ascii_lowercase();
        live_by_ns_and_id.insert((ns_lower.clone(), item.id.clone()), item);
        if let Some(dep_key) = item
            .dependency_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            live_by_ns_and_dep_key
                .entry((ns_lower.clone(), dep_key.to_string()))
                .or_default()
                .push(item);
        }
        if is_standing_rule(item) {
            live_rules_by_ns.entry(ns_lower).or_default().push(item);
        }
    }

    let mut briefs: Vec<StaleRepairBrief> = Vec::new();

    for &item in active {
        let ns_norm = normalize_namespace(&item.namespace);
        let ns_lower = ns_norm.to_ascii_lowercase();

        let persisted_stale = !item.repair_state.is_fresh() || !item.stale_reasons.is_empty();
        let key_drifted = if should_track_dependencies(item) {
            item.dependency_key
                .as_deref()
                .map(str::trim)
                .filter(|k| !k.is_empty())
                .is_some_and(|stored| compute_dependency_key(item, &scoped_owned) != stored)
        } else {
            false
        };
        let writer_switched = item
            .metadata
            .get("original_writer_agent")
            .is_some_and(|orig| !orig.eq_ignore_ascii_case(&item.source_agent));

        if !persisted_stale && !key_drifted && !writer_switched {
            continue;
        }

        let mut reasons: Vec<String> = item.stale_reasons.clone();
        if writer_switched {
            let reason = format!("writer_switched:{}", item.source_agent);
            if !reasons.contains(&reason) {
                reasons.push(reason);
            }
        }
        if key_drifted && reasons.is_empty() {
            reasons.push("dependency_key_mismatch".to_string());
        }
        if reasons.is_empty() && !item.repair_state.is_fresh() {
            reasons.push(item.repair_state.as_str().to_string());
        }

        let effective_state = if !item.repair_state.is_fresh() {
            item.repair_state
        } else if writer_switched {
            RepairState::StaleWriterSwitch
        } else {
            RepairState::StaleUpstreamChanged
        };

        // Collect upstream memory IDs strictly inside the same namespace & allowed scopes.
        let mut upstream_ids: Vec<String> = Vec::new();
        let mut seen_up: HashSet<String> = HashSet::new();
        let mut push_upstream = |candidate: &str| {
            let clean = candidate.trim();
            if !clean.is_empty() && clean != item.id && seen_up.insert(clean.to_string()) {
                upstream_ids.push(clean.to_string());
            }
        };

        for up_id in &item.derived_from {
            push_upstream(up_id);
        }
        for edge in &item.concept_edges {
            if live_by_ns_and_id.contains_key(&(ns_lower.clone(), edge.target_id.clone())) {
                push_upstream(&edge.target_id);
            }
        }
        if let Some(sref) = item.source_ref.as_deref().map(str::trim) {
            if live_by_ns_and_id.contains_key(&(ns_lower.clone(), sref.to_string())) {
                push_upstream(sref);
            }
        }
        for reason in &reasons {
            if let Some((_, id_part)) = reason.split_once(':') {
                let candidate = id_part.trim();
                if candidate.starts_with("mem-")
                    || live_by_ns_and_id.contains_key(&(ns_lower.clone(), candidate.to_string()))
                {
                    push_upstream(candidate);
                }
            }
        }
        if let Some(dep_key) = item
            .dependency_key
            .as_deref()
            .map(str::trim)
            .filter(|k| !k.is_empty())
        {
            if let Some(peers) = live_by_ns_and_dep_key.get(&(ns_lower.clone(), dep_key.to_string()))
            {
                let mut sorted_peers: Vec<&MemoryItem> = peers.clone();
                sorted_peers.sort_by(|a, b| a.id.cmp(&b.id));
                for peer in sorted_peers {
                    if peer.id != item.id {
                        push_upstream(&peer.id);
                    }
                }
            }
        }
        drop(push_upstream);
        if effective_state == RepairState::StaleDefinitionChanged && upstream_ids.is_empty() {
            if let Some(rules) = live_rules_by_ns.get(&ns_lower) {
                let mut sorted_rules: Vec<&MemoryItem> = rules.clone();
                sorted_rules.sort_by(|a, b| a.id.cmp(&b.id));
                for rule in sorted_rules {
                    let clean = rule.id.trim();
                    if !clean.is_empty() && clean != item.id && seen_up.insert(clean.to_string()) {
                        upstream_ids.push(clean.to_string());
                    }
                }
            }
        }

        let mut live_snippets: Vec<String> = Vec::new();
        for up_id in &upstream_ids {
            if let Some(&up) = live_by_ns_and_id.get(&(ns_lower.clone(), up_id.clone())) {
                let snippet = format!(
                    "[{}] {}: {}",
                    up.id,
                    display_title(up),
                    make_redacted_snippet(&up.content, SNIPPET_MAX_CHARS)
                );
                live_snippets.push(snippet);
            }
        }

        let recommended_action = match effective_state {
            RepairState::StaleUpstreamDeleted => {
                "Upstream source was deleted; verify whether this derived memory should be forgotten or re-derived via repair_derived_memory.".to_string()
            }
            RepairState::StaleDefinitionChanged => {
                "Standing rule or definition changed; re-validate this derived memory against the live rule snippet(s) and call repair_derived_memory.".to_string()
            }
            RepairState::StaleWriterSwitch => {
                "Writer agent changed; confirm ownership and refresh dependency_key via repair_derived_memory.".to_string()
            }
            RepairState::StaleUpstreamChanged | RepairState::Fresh => {
                if live_snippets.is_empty() {
                    "Re-verify upstream dependencies and call repair_derived_memory to restore Fresh state.".to_string()
                } else {
                    "Update this memory using the live upstream snippet(s) and call repair_derived_memory to restore Fresh state.".to_string()
                }
            }
        };

        briefs.push(StaleRepairBrief {
            memory_id: item.id.clone(),
            title: display_title(item),
            scope: ns_norm,
            dependency_key: item.dependency_key.clone(),
            stale_reasons: reasons,
            upstream_memory_ids: upstream_ids,
            upstream_current_snippets: live_snippets,
            recommended_action,
        });
    }

    briefs.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.memory_id.cmp(&b.memory_id))
    });
    let total_stale = briefs.len();
    briefs.truncate(max_briefs);
    (total_stale, briefs)
}

// ============================================================================
// Bilingual Tokenization & Contradiction Detection
// ============================================================================

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

fn is_thai_token(tok: &str) -> bool {
    tok.chars().any(is_thai_char)
}

fn normalize_for_match(text: &str) -> String {
    if text.contains(IGNORABLE_ZW_CHARS) {
        let stripped: String = text
            .chars()
            .filter(|ch| !IGNORABLE_ZW_CHARS.contains(ch))
            .collect();
        stripped.to_lowercase()
    } else {
        text.to_lowercase()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CharClass {
    Thai,
    Alnum,
    Sep,
}

fn classify_char(ch: char) -> CharClass {
    if is_thai_char(ch) {
        CharClass::Thai
    } else if ch.is_alphanumeric() {
        CharClass::Alnum
    } else {
        CharClass::Sep
    }
}

fn tokenize_normalized(norm: &str) -> Vec<String> {
    let mut tokens = Vec::new();
    let mut current = String::new();
    let mut prev_class = CharClass::Sep;

    for ch in norm.chars() {
        let class = classify_char(ch);
        if class == CharClass::Sep {
            if !current.is_empty() {
                tokens.push(std::mem::take(&mut current));
            }
            prev_class = CharClass::Sep;
            continue;
        }
        if prev_class != CharClass::Sep && prev_class != class && !current.is_empty() {
            tokens.push(std::mem::take(&mut current));
        }
        current.push(ch);
        prev_class = class;
    }

    if !current.is_empty() {
        tokens.push(current);
    }
    tokens
}

fn char_trigrams(text: &str) -> HashSet<String> {
    let chars: Vec<char> = text.chars().collect();
    let mut out = HashSet::new();
    if chars.len() < 3 {
        if !chars.is_empty() {
            out.insert(chars.into_iter().collect());
        }
        return out;
    }
    for window in chars.windows(3) {
        out.insert(window.iter().collect());
    }
    out
}

fn combined_normalized_text(item: &MemoryItem) -> String {
    if item.title.trim().is_empty() {
        normalize_for_match(&item.content)
    } else {
        let mut combined = String::with_capacity(item.title.len() + item.content.len() + 1);
        combined.push_str(&item.title);
        combined.push(' ');
        combined.push_str(&item.content);
        normalize_for_match(&combined)
    }
}

fn similarity_token_set(norm: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for tok in tokenize_normalized(norm) {
        if is_thai_token(&tok) {
            set.extend(char_trigrams(&tok));
        } else {
            set.insert(tok);
        }
    }
    set
}

fn topic_token_set(norm: &str) -> HashSet<String> {
    let mut set = HashSet::new();
    for tok in tokenize_normalized(norm) {
        if is_thai_token(&tok) {
            set.extend(char_trigrams(&tok));
        } else if !is_pure_number_or_version(&tok)
            && !EN_TOPIC_STOPWORDS.contains(&tok.as_str())
            && !EN_NEGATION_TOKENS.contains(&tok.as_str())
            && tok.chars().count() >= 2
        {
            set.insert(tok);
        }
    }
    set
}

fn is_pure_number_or_version(tok: &str) -> bool {
    let stripped = tok.strip_prefix('v').unwrap_or(tok);
    !stripped.is_empty()
        && stripped.chars().any(|c| c.is_ascii_digit())
        && stripped.chars().all(|c| {
            c.is_ascii_digit()
                || matches!(c, '.' | 'k' | 'm' | 'g' | 'b' | 's' | 'h' | 'd' | '%')
        })
}

/// Extracts normalized numeric / version / port / size tokens from normalized text
/// (e.g. `8080`, `v2.1.0`, `16gb`, `500ms`, `3.12`).
fn extract_numeric_assertions(norm: &str) -> BTreeSet<String> {
    let mut nums = BTreeSet::new();
    for raw in norm.split(|c: char| {
        c.is_whitespace()
            || matches!(
                c,
                ',' | ';' | '(' | ')' | '[' | ']' | '{' | '}' | '"' | '\'' | '/' | '\\'
            )
    }) {
        let trimmed = raw
            .trim_matches(|c: char| matches!(c, '.' | ':' | '!' | '?' | '`' | '*' | '#' | '='))
            .trim();
        if trimmed.is_empty() {
            continue;
        }
        // Handle `host:port` or `key=value` suffixes like `localhost:5432` or `port=8080`.
        let candidate = trimmed
            .rsplit_once(':')
            .map(|(_, rhs)| rhs)
            .or_else(|| trimmed.rsplit_once('=').map(|(_, rhs)| rhs))
            .unwrap_or(trimmed);
        if is_pure_number_or_version(candidate) {
            nums.insert(candidate.to_string());
        }
    }
    nums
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

fn contains_word_bounded_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(needle) {
        let abs_idx = start + rel_idx;
        let end_idx = abs_idx + needle.len();
        let before_is_alnum = haystack[..abs_idx]
            .chars()
            .next_back()
            .is_some_and(char::is_alphanumeric);
        let after_is_alnum = haystack[end_idx..]
            .chars()
            .next()
            .is_some_and(char::is_alphanumeric);
        if !before_is_alnum && !after_is_alnum {
            return true;
        }
        if let Some(ch) = haystack[abs_idx..].chars().next() {
            start = abs_idx + ch.len_utf8();
        } else {
            break;
        }
    }
    false
}

fn contains_thai_cue(haystack: &str, cue: &str) -> bool {
    if cue.is_empty() {
        return false;
    }
    let starts_with_po_pla = cue.starts_with('ป');
    let guard_mai_prefix = cue == "อนุญาต";
    let mut start = 0;
    while let Some(rel_idx) = haystack[start..].find(cue) {
        let abs_idx = start + rel_idx;
        let preceded_by_sara_e = starts_with_po_pla
            && haystack[..abs_idx]
                .chars()
                .next_back()
                .is_some_and(|ch| ch == 'เ');
        let preceded_by_mai = guard_mai_prefix && haystack[..abs_idx].ends_with("ไม่");
        if !preceded_by_sara_e && !preceded_by_mai {
            return true;
        }
        if let Some(ch) = haystack[abs_idx..].chars().next() {
            start = abs_idx + ch.len_utf8();
        } else {
            break;
        }
    }
    false
}

fn has_negation_cue(norm: &str, tokens: &HashSet<String>) -> bool {
    let text: Cow<'_, str> = if norm.contains('\u{2019}') {
        Cow::Owned(norm.replace('\u{2019}', "'"))
    } else {
        Cow::Borrowed(norm)
    };
    if TH_NEGATION_CUES
        .iter()
        .any(|cue| contains_thai_cue(&text, cue))
    {
        return true;
    }
    if EN_NEGATION_PHRASES
        .iter()
        .any(|phrase| contains_word_bounded_phrase(&text, phrase))
    {
        return true;
    }
    tokens
        .iter()
        .any(|tok| EN_NEGATION_TOKENS.contains(&tok.as_str()))
}

fn find_antonym_conflict(
    norm_a: &str,
    tokens_a: &HashSet<String>,
    norm_b: &str,
    tokens_b: &HashSet<String>,
) -> Option<String> {
    for (pos, neg) in ANTONYM_PAIRS {
        let a_pos = tokens_a.contains(pos);
        let a_neg = tokens_a.contains(neg);
        let b_pos = tokens_b.contains(pos);
        let b_neg = tokens_b.contains(neg);
        if (a_pos && !a_neg && b_neg && !b_pos) || (a_neg && !a_pos && b_pos && !b_neg) {
            return Some(format!("opposing assertions ('{pos}' vs '{neg}')"));
        }
    }
    for (pos, neg) in TH_ANTONYM_PAIRS {
        let a_pos = contains_thai_cue(norm_a, pos);
        let a_neg = contains_thai_cue(norm_a, neg);
        let b_pos = contains_thai_cue(norm_b, pos);
        let b_neg = contains_thai_cue(norm_b, neg);
        if (a_pos && !a_neg && b_neg && !b_pos) || (a_neg && !a_pos && b_pos && !b_neg) {
            return Some(format!("opposing assertions ('{pos}' vs '{neg}')"));
        }
    }
    None
}

struct PreparedMemory {
    norm: String,
    all_tokens: HashSet<String>,
    topic_tokens: HashSet<String>,
    numbers: BTreeSet<String>,
    negated: bool,
}

impl PreparedMemory {
    fn from_item(item: &MemoryItem) -> Self {
        let norm = combined_normalized_text(item);
        let all_tokens = similarity_token_set(&norm);
        let topic_tokens = topic_token_set(&norm);
        let numbers = extract_numeric_assertions(&norm);
        let negated = has_negation_cue(&norm, &all_tokens);
        Self {
            norm,
            all_tokens,
            topic_tokens,
            numbers,
            negated,
        }
    }
}

fn has_falsifies_edge_between(a: &MemoryItem, b: &MemoryItem) -> bool {
    a.concept_edges
        .iter()
        .any(|e| e.kind == ConceptEdgeKind::Falsifies && e.target_id == b.id)
        || b.concept_edges
            .iter()
            .any(|e| e.kind == ConceptEdgeKind::Falsifies && e.target_id == a.id)
}

fn detect_contradictions(active: &[&MemoryItem]) -> Vec<ContradictionCandidate> {
    if active.len() < 2 {
        return Vec::new();
    }

    let prepared: Vec<PreparedMemory> = active
        .iter()
        .map(|item| PreparedMemory::from_item(item))
        .collect();

    let mut by_ns: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, item) in active.iter().enumerate() {
        let ns_key = normalize_namespace(&item.namespace).to_ascii_lowercase();
        by_ns.entry(ns_key).or_default().push(idx);
    }

    let mut results: Vec<ContradictionCandidate> = Vec::new();

    for mut indices in by_ns.into_values() {
        if indices.len() < 2 {
            continue;
        }
        indices.sort_by(|&a, &b| active[a].id.cmp(&active[b].id));

        for (pos_a, &idx_a) in indices.iter().enumerate() {
            let item_a = active[idx_a];
            let prep_a = &prepared[idx_a];

            for &idx_b in &indices[(pos_a + 1)..] {
                let item_b = active[idx_b];
                let prep_b = &prepared[idx_b];

                // Never flag identical hashes as contradictions.
                if !item_a.content_hash.is_empty() && item_a.content_hash == item_b.content_hash {
                    continue;
                }

                // Never flag a Falsified dead-end record as contradicting a Proven (or live) memory.
                if is_falsified_dead_end(item_a) || is_falsified_dead_end(item_b) {
                    continue;
                }
                if has_falsifies_edge_between(item_a, item_b) {
                    continue;
                }

                let shared_dep_key = match (
                    item_a
                        .dependency_key
                        .as_deref()
                        .map(str::trim)
                        .filter(|k| !k.is_empty()),
                    item_b
                        .dependency_key
                        .as_deref()
                        .map(str::trim)
                        .filter(|k| !k.is_empty()),
                ) {
                    (Some(ka), Some(kb)) if ka == kb => Some(ka),
                    _ => None,
                };

                let topic_overlap = jaccard_similarity(&prep_a.topic_tokens, &prep_b.topic_tokens);
                let raw_overlap = jaccard_similarity(&prep_a.all_tokens, &prep_b.all_tokens);
                let effective_overlap = topic_overlap.max(raw_overlap);

                let mut shared_topics: Vec<&str> = prep_a
                    .topic_tokens
                    .intersection(&prep_b.topic_tokens)
                    .map(String::as_str)
                    .collect();
                shared_topics.sort_unstable();

                let topic_matches = shared_dep_key.is_some()
                    || (effective_overlap >= CONTRADICTION_TOPIC_OVERLAP_MIN
                        && shared_topics.len() >= 2);
                if !topic_matches {
                    continue;
                }

                let antonym_reason = find_antonym_conflict(
                    &prep_a.norm,
                    &prep_a.all_tokens,
                    &prep_b.norm,
                    &prep_b.all_tokens,
                );
                let negation_asymmetry = prep_a.negated != prep_b.negated;
                let numeric_conflict = !prep_a.numbers.is_empty()
                    && !prep_b.numbers.is_empty()
                    && prep_a.numbers != prep_b.numbers
                    && (shared_dep_key.is_some()
                        || (topic_overlap >= NUMERIC_CONTRADICTION_TOPIC_OVERLAP_MIN
                            && shared_topics.len() >= 2));

                let reason = if let Some(antonym) = antonym_reason {
                    format!(
                        "{antonym} ({:.0}% topical overlap)",
                        effective_overlap * 100.0
                    )
                } else if negation_asymmetry {
                    format!(
                        "polarity contradiction (affirmative vs negative assertion, {:.0}% topical overlap)",
                        effective_overlap * 100.0
                    )
                } else if numeric_conflict {
                    let vals_a: Vec<&str> = prep_a.numbers.iter().map(String::as_str).collect();
                    let vals_b: Vec<&str> = prep_b.numbers.iter().map(String::as_str).collect();
                    if shared_dep_key.is_some() {
                        format!(
                            "conflicting numeric/version values on shared dependency_key ([{}] vs [{}])",
                            vals_a.join(", "),
                            vals_b.join(", ")
                        )
                    } else {
                        format!(
                            "conflicting numeric/version values ([{}] vs [{}], {:.0}% topical overlap)",
                            vals_a.join(", "),
                            vals_b.join(", "),
                            topic_overlap * 100.0
                        )
                    }
                } else {
                    continue;
                };

                let shared_key_or_topic = if let Some(dep_key) = shared_dep_key {
                    format!("dependency_key:{dep_key}")
                } else {
                    shared_topics
                        .into_iter()
                        .take(5)
                        .collect::<Vec<_>>()
                        .join(", ")
                };

                let (first, second) = if item_a.id <= item_b.id {
                    (item_a, item_b)
                } else {
                    (item_b, item_a)
                };

                results.push(ContradictionCandidate {
                    memory_a_id: first.id.clone(),
                    memory_b_id: second.id.clone(),
                    scope: normalize_namespace(&first.namespace),
                    shared_key_or_topic,
                    reason,
                    snippet_a: make_redacted_snippet(&first.content, SNIPPET_MAX_CHARS),
                    snippet_b: make_redacted_snippet(&second.content, SNIPPET_MAX_CHARS),
                });
            }
        }
    }

    results.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.memory_a_id.cmp(&b.memory_a_id))
            .then_with(|| a.memory_b_id.cmp(&b.memory_b_id))
    });
    results.truncate(MAX_CONTRADICTIONS_REPORTED);
    results
}

// ============================================================================
// Near-Duplicate Cluster Detection & Protected Compaction
// ============================================================================

fn detect_duplicate_clusters(
    active: &[&MemoryItem],
    threshold: f64,
    contradiction_pairs: &HashSet<(String, String)>,
) -> Vec<DuplicateCluster> {
    // Only group unprotected active memories within the SAME `(scope, kind)`.
    let mut buckets: BTreeMap<(String, String), Vec<&MemoryItem>> = BTreeMap::new();
    for &item in active {
        if is_protected_from_compaction(item) {
            continue;
        }
        let ns_key = normalize_namespace(&item.namespace).to_ascii_lowercase();
        let kind_key = item.kind.as_str().to_string();
        buckets.entry((ns_key, kind_key)).or_default().push(item);
    }

    let mut clusters: Vec<DuplicateCluster> = Vec::new();

    for mut members in buckets.into_values() {
        if members.len() < 2 {
            continue;
        }
        members.sort_by(|a, b| a.id.cmp(&b.id));
        let token_sets: Vec<HashSet<String>> = members
            .iter()
            .map(|item| similarity_token_set(&combined_normalized_text(item)))
            .collect();

        let n = members.len();
        let mut adj: Vec<Vec<(usize, f64)>> = vec![Vec::new(); n];
        for i in 0..n {
            for j in (i + 1)..n {
                let pair_key = ordered_pair(&members[i].id, &members[j].id);
                if contradiction_pairs.contains(&pair_key) {
                    continue;
                }
                let sim = if !members[i].content_hash.is_empty()
                    && members[i].content_hash == members[j].content_hash
                {
                    1.0
                } else {
                    jaccard_similarity(&token_sets[i], &token_sets[j])
                };
                if sim >= threshold {
                    adj[i].push((j, sim));
                    adj[j].push((i, sim));
                }
            }
        }

        let mut visited = vec![false; n];
        for start in 0..n {
            if visited[start] || adj[start].is_empty() {
                continue;
            }
            let mut queue = VecDeque::new();
            let mut comp_indices = Vec::new();
            visited[start] = true;
            queue.push_back(start);

            while let Some(cur) = queue.pop_front() {
                comp_indices.push(cur);
                for &(next, _) in &adj[cur] {
                    if !visited[next] {
                        visited[next] = true;
                        queue.push_back(next);
                    }
                }
            }

            if comp_indices.len() < 2 {
                continue;
            }

            let mut max_sim = 0.0_f64;
            for &u in &comp_indices {
                for &(v, sim) in &adj[u] {
                    if u < v && sim > max_sim {
                        max_sim = sim;
                    }
                }
            }

            // Pick canonical winner deterministically:
            // 1) highest salience/importance
            // 2) newest updated_at / created_at
            // 3) lexical ID tie-break ascending
            comp_indices.sort_by(|&ia, &ib| {
                let a = members[ia];
                let b = members[ib];
                sanitize_importance(b.importance)
                    .total_cmp(&sanitize_importance(a.importance))
                    .then_with(|| compare_recency_desc(a, b))
                    .then_with(|| a.id.cmp(&b.id))
            });

            let winner = members[comp_indices[0]];
            let mut duplicate_ids: Vec<String> = comp_indices[1..]
                .iter()
                .map(|&idx| members[idx].id.clone())
                .collect();
            duplicate_ids.sort();

            clusters.push(DuplicateCluster {
                canonical_id: winner.id.clone(),
                duplicate_ids,
                scope: normalize_namespace(&winner.namespace),
                max_similarity: (max_sim * 10_000.0).round() / 10_000.0,
            });
        }
    }

    clusters.sort_by(|a, b| {
        a.scope
            .cmp(&b.scope)
            .then_with(|| a.canonical_id.cmp(&b.canonical_id))
    });
    clusters
}

/// Compacts all unprotected duplicates in `cluster` onto `cluster.canonical_id`
/// using cycle-safe, non-resurrecting `supersedes` chain insertion so every
/// compacted duplicate becomes superseded in `memories.jsonl` without losing
/// prior supersede history.
fn compact_duplicate_cluster(
    all_items: &mut [MemoryItem],
    cluster: &DuplicateCluster,
    effective_scopes: Option<&[String]>,
    now_str: &str,
) -> Vec<String> {
    let Some(canonical_pos) = all_items.iter().position(|m| {
        m.id == cluster.canonical_id
            && scope_allows(effective_scopes, &m.namespace)
            && !is_protected_from_compaction(m)
    }) else {
        return Vec::new();
    };

    let mut compacted_ids: Vec<String> = Vec::new();

    for dup_id in &cluster.duplicate_ids {
        let Some(dup_pos) = all_items.iter().position(|m| {
            m.id == *dup_id
                && scope_allows(effective_scopes, &m.namespace)
                && !is_protected_from_compaction(m)
        }) else {
            continue;
        };
        if dup_pos == canonical_pos {
            continue;
        }

        // Merge tags and salience from duplicate into canonical winner.
        let dup_tags = all_items[dup_pos].tags.clone();
        let dup_importance = sanitize_importance(all_items[dup_pos].importance);
        let dup_access = all_items[dup_pos].access_count;

        merge_tags_ci(&mut all_items[canonical_pos].tags, &dup_tags);
        let cur_imp = sanitize_importance(all_items[canonical_pos].importance);
        all_items[canonical_pos].importance = cur_imp.max(dup_importance);
        all_items[canonical_pos].access_count = all_items[canonical_pos]
            .access_count
            .saturating_add(dup_access);

        // Annotate duplicate with deterministic audit metadata.
        all_items[dup_pos]
            .metadata
            .insert("superseded_by".to_string(), cluster.canonical_id.clone());
        all_items[dup_pos]
            .metadata
            .insert("compacted_by_heal".to_string(), "true".to_string());
        all_items[dup_pos]
            .metadata
            .insert("compacted_at".to_string(), now_str.to_string());

        // Splice `dup_id` directly after `canonical_pos` in the `supersedes` chain
        // while preserving any prior `canonical.supersedes` target at the tail of `dup`'s chain.
        splice_superseded_duplicate(all_items, canonical_pos, dup_pos);
        compacted_ids.push(dup_id.clone());
    }

    if !compacted_ids.is_empty() {
        all_items[canonical_pos].updated_at = now_str.to_string();
        let existing_list = all_items[canonical_pos]
            .metadata
            .get("compacted_duplicates")
            .cloned()
            .unwrap_or_default();
        let mut merged_ids: BTreeSet<String> = existing_list
            .split(',')
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(str::to_string)
            .collect();
        merged_ids.extend(compacted_ids.iter().cloned());
        all_items[canonical_pos].metadata.insert(
            "compacted_duplicates".to_string(),
            merged_ids.into_iter().collect::<Vec<_>>().join(","),
        );
        all_items[canonical_pos]
            .metadata
            .insert("last_healed_at".to_string(), now_str.to_string());
    }

    compacted_ids
}

fn splice_superseded_duplicate(all_items: &mut [MemoryItem], canonical_pos: usize, dup_pos: usize) {
    let dup_id = all_items[dup_pos].id.clone();
    let old_canonical_sup = all_items[canonical_pos]
        .supersedes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && *s != dup_id)
        .map(str::to_string);

    let id_to_idx: HashMap<String, usize> = all_items
        .iter()
        .enumerate()
        .map(|(i, m)| (m.id.clone(), i))
        .collect();

    // Walk `dup`'s existing supersede chain to find its tail without looping.
    let mut visited: HashSet<usize> = HashSet::new();
    let mut tail_pos = dup_pos;
    visited.insert(canonical_pos);
    visited.insert(dup_pos);

    while let Some(next_id) = all_items[tail_pos]
        .supersedes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        let Some(&next_idx) = id_to_idx.get(next_id) else {
            break;
        };
        if !visited.insert(next_idx) {
            break;
        }
        tail_pos = next_idx;
    }

    all_items[canonical_pos].supersedes = Some(dup_id);

    if let Some(old_sup_id) = old_canonical_sup {
        let already_in_chain = id_to_idx
            .get(&old_sup_id)
            .is_some_and(|idx| visited.contains(idx));
        if !already_in_chain && all_items[tail_pos].id != old_sup_id {
            all_items[tail_pos].supersedes = Some(old_sup_id);
        }
    }
}

// ============================================================================
// Health Scoring & Recommendations
// ============================================================================

fn compute_health_score(
    active_memories: usize,
    stale_count: usize,
    contradictions_count: usize,
    duplicate_clusters_count: usize,
    duplicate_items_count: usize,
    expired_count: usize,
) -> u8 {
    let denom = active_memories.max(1) as f64;

    let stale_penalty = if stale_count == 0 {
        0.0
    } else {
        let stale_ratio = (stale_count as f64 / denom).min(1.0);
        (stale_ratio * 25.0 + (stale_count.min(10) as f64) * 1.5).min(30.0)
    };

    let contradiction_penalty = if contradictions_count == 0 {
        0.0
    } else {
        ((contradictions_count as f64) * 8.0).min(30.0)
    };

    let duplicate_penalty = if duplicate_clusters_count == 0 && duplicate_items_count == 0 {
        0.0
    } else {
        let dup_ratio = (duplicate_items_count as f64 / denom).min(1.0);
        (dup_ratio * 20.0 + (duplicate_clusters_count as f64) * 5.0).min(25.0)
    };

    let expired_penalty = if expired_count == 0 {
        0.0
    } else {
        ((expired_count as f64) * 3.0).min(15.0)
    };

    let raw = 100.0 - stale_penalty - contradiction_penalty - duplicate_penalty - expired_penalty;
    raw.round().clamp(0.0, 100.0) as u8
}

fn grade_from_score(score: u8) -> String {
    match score {
        90..=100 => "A",
        80..=89 => "B",
        70..=79 => "C",
        60..=69 => "D",
        _ => "F",
    }
    .to_string()
}

fn build_recommendations(
    dry_run: bool,
    stale_count: usize,
    contradictions_count: usize,
    duplicate_clusters_count: usize,
    expired_count: usize,
) -> Vec<String> {
    let mut recs = Vec::new();
    if stale_count > 0 {
        recs.push(format!(
            "Review {stale_count} stale repair brief(s) and update affected memories via repair_derived_memory."
        ));
    }
    if contradictions_count > 0 {
        recs.push(format!(
            "Resolve {contradictions_count} contradiction candidate(s) by updating or superseding outdated statements."
        ));
    }
    if duplicate_clusters_count > 0 {
        if dry_run {
            recs.push(format!(
                "Run brain_heal with dry_run=false and auto_compact_duplicates=true to compact {duplicate_clusters_count} near-duplicate cluster(s)."
            ));
        } else {
            recs.push(format!(
                "Enable auto_compact_duplicates=true to compact {duplicate_clusters_count} remaining near-duplicate cluster(s)."
            ));
        }
    }
    if expired_count > 0 {
        if dry_run {
            recs.push(format!(
                "Run brain_heal with dry_run=false and auto_prune_expired=true to prune {expired_count} expired TTL memory record(s)."
            ));
        } else {
            recs.push(format!(
                "Enable auto_prune_expired=true to prune {expired_count} remaining expired TTL memory record(s)."
            ));
        }
    }
    if recs.is_empty() {
        recs.push("Brain vault is healthy; no immediate healing actions required.".to_string());
    }
    recs
}
