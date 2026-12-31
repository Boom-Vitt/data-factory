//! Phase 53: Hierarchical Episodic Memory Replay & Narrative Compression (`<store>/brain/episodes.json`).
//!
//! Records structured chronological episodes (`Episode`, `EpisodeEvent`, `CausalLink`),
//! deterministically segments raw event streams into episodes by time gaps, namespace/agent/task
//! boundaries, or topic shifts, extracts bilingual (EN+TH) salient keyframes weighted by causal
//! graph degree, compresses narratives under strict character budgets while preserving key
//! `cause -> action -> outcome` causal chains and exact source event IDs, and serves fail-closed
//! scoped replay queries with secret redaction.

use crate::config::{atomic_write, truncate_chars, StorePaths};
use anyhow::{anyhow, bail, Context, Result};
use chrono::{DateTime, NaiveDate, TimeZone, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::cmp::Ordering;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fs::{File, OpenOptions};
use std::io::{ErrorKind, Read, Write};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration as StdDuration, Instant, SystemTime};
use uuid::Uuid;

const EPISODES_FILE_NAME: &str = "episodes.json";
const EPISODES_LOCK_FILE_NAME: &str = "episodes.lock";
const EPISODES_LOCK_RETRY_MS: u64 = 10;
const EPISODES_LOCK_TIMEOUT_MS: u64 = 5_000;
const EPISODES_LOCK_STALE_SECS: u64 = 30;
const EPISODES_STORE_VERSION: u32 = 1;
const MAX_EPISODES_FILE_BYTES: u64 = 32 * 1024 * 1024;
const MAX_STORED_EPISODES: usize = 1_000;
const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_AGENT: &str = "agent";
const MAX_SUMMARY_BYTES: usize = 8 * 1024;
const MAX_DETAIL_BYTES: usize = 32 * 1024;
const MAX_TAGS: usize = 32;
const DEFAULT_KEYFRAME_LIMIT: usize = 8;

/// Default gap threshold in seconds (30 minutes) between events before starting a new episode.
pub const DEFAULT_GAP_THRESHOLD_SECS: i64 = 1_800;
/// Default bounded narrative character limit.
pub const DEFAULT_NARRATIVE_MAX_CHARS: usize = 640;
/// Default maximum events grouped into a single episode.
pub const DEFAULT_MAX_EVENTS_PER_EPISODE: usize = 200;

static EPISODES_LOCK: OnceLock<Mutex<()>> = OnceLock::new();

struct EpisodesWriteGuard {
    lock_file: Option<PathBuf>,
    _in_process: MutexGuard<'static, ()>,
}

impl Drop for EpisodesWriteGuard {
    fn drop(&mut self) {
        if let Some(path) = self.lock_file.take() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Semantic category of an individual episodic event.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum EpisodeEventKind {
    #[default]
    Observation,
    Decision,
    Action,
    Error,
    Fix,
    Milestone,
    Outcome,
    Note,
}

impl EpisodeEventKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Observation => "observation",
            Self::Decision => "decision",
            Self::Action => "action",
            Self::Error => "error",
            Self::Fix => "fix",
            Self::Milestone => "milestone",
            Self::Outcome => "outcome",
            Self::Note => "note",
        }
    }

    pub fn parse_loose(raw: &str) -> Self {
        match raw
            .trim()
            .to_ascii_lowercase()
            .replace(['-', ' '], "_")
            .as_str()
        {
            "decision" | "adr" | "choice" | "decide" => Self::Decision,
            "action" | "step" | "tool" | "exec" | "command" => Self::Action,
            "error" | "bug" | "failure" | "incident" | "crash" | "panic" => Self::Error,
            "fix" | "patch" | "mitigation" | "repair" | "hotfix" => Self::Fix,
            "milestone" | "release" | "deploy" | "checkpoint" => Self::Milestone,
            "outcome" | "result" | "resolution" | "verified" => Self::Outcome,
            "note" | "memo" | "comment" => Self::Note,
            _ => Self::Observation,
        }
    }

    fn base_salience(&self) -> f64 {
        match self {
            Self::Decision => 0.36,
            Self::Fix => 0.35,
            Self::Milestone => 0.35,
            Self::Error => 0.33,
            Self::Outcome => 0.28,
            Self::Action => 0.16,
            Self::Observation => 0.08,
            Self::Note => 0.06,
        }
    }
}

/// Directed causal relationship connecting two events inside an episode.
#[derive(Debug, Clone, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
pub struct CausalLink {
    pub cause_event_id: String,
    pub effect_event_id: String,
    pub relation: String,
}

impl CausalLink {
    pub fn new(
        cause_event_id: impl Into<String>,
        effect_event_id: impl Into<String>,
        relation: impl Into<String>,
    ) -> Self {
        Self {
            cause_event_id: cause_event_id.into(),
            effect_event_id: effect_event_id.into(),
            relation: relation.into(),
        }
    }
}

/// A single chronological event recorded inside an episodic timeline.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct EpisodeEvent {
    pub id: String,
    pub timestamp: String,
    #[serde(default = "default_agent")]
    pub agent_id: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    #[serde(default)]
    pub kind: EpisodeEventKind,
    pub summary: String,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub detail: Option<String>,
    #[serde(default)]
    pub tags: Vec<String>,
    #[serde(default)]
    pub metadata: BTreeMap<String, String>,
}

fn default_agent() -> String {
    DEFAULT_AGENT.to_string()
}

fn default_namespace() -> String {
    DEFAULT_NAMESPACE.to_string()
}

/// Salience breakdown for a keyframe event extracted from an episode.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct KeyframeScore {
    pub event_id: String,
    pub score: f64,
    pub causal_in_degree: usize,
    pub causal_out_degree: usize,
    pub reasons: Vec<String>,
}

/// Reason a deterministic segmentation boundary was placed between events.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum BoundaryReason {
    Initial,
    TimeGap,
    NamespaceChange,
    AgentBoundary,
    TaskBoundary,
    TopicShift,
    MaxEventsReached,
}

impl BoundaryReason {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Initial => "initial",
            Self::TimeGap => "time_gap",
            Self::NamespaceChange => "namespace_change",
            Self::AgentBoundary => "agent_boundary",
            Self::TaskBoundary => "task_boundary",
            Self::TopicShift => "topic_shift",
            Self::MaxEventsReached => "max_events_reached",
        }
    }
}

/// A structured, persisted episode grouping causally related chronological events.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Episode {
    pub id: String,
    pub title: String,
    #[serde(default = "default_namespace")]
    pub namespace: String,
    #[serde(default)]
    pub agent_ids: Vec<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub task_id: Option<String>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub topic: Option<String>,
    pub started_at: String,
    pub ended_at: String,
    #[serde(default)]
    pub boundary_reason: Option<BoundaryReason>,
    #[serde(default)]
    pub events: Vec<EpisodeEvent>,
    #[serde(default)]
    pub causal_links: Vec<CausalLink>,
    #[serde(default)]
    pub keyframes: Vec<KeyframeScore>,
    #[serde(default)]
    pub narrative: String,
    pub created_at: String,
    pub updated_at: String,
}

/// Configuration for deterministic chronological episode segmentation.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SegmentationConfig {
    pub gap_threshold_secs: i64,
    pub split_on_agent_change: bool,
    pub split_on_task_change: bool,
    pub split_on_topic_shift: bool,
    pub max_events_per_episode: usize,
    pub narrative_max_chars: usize,
}

impl Default for SegmentationConfig {
    fn default() -> Self {
        Self {
            gap_threshold_secs: DEFAULT_GAP_THRESHOLD_SECS,
            split_on_agent_change: true,
            split_on_task_change: true,
            split_on_topic_shift: true,
            max_events_per_episode: DEFAULT_MAX_EVENTS_PER_EPISODE,
            narrative_max_chars: DEFAULT_NARRATIVE_MAX_CHARS,
        }
    }
}

/// Result of loss-bounded narrative compression for an episode.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompressedNarrative {
    pub episode_id: String,
    pub text: String,
    pub max_chars: usize,
    pub original_chars: usize,
    pub compression_ratio: f64,
    pub preserved_event_ids: Vec<String>,
    pub preserved_causal_chains: Vec<String>,
    pub summary_en: String,
    pub summary_th: String,
}

/// Query parameters for scoped episodic replay.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodicReplayQuery {
    #[serde(default)]
    pub namespace: Option<String>,
    #[serde(default)]
    pub agent_id: Option<String>,
    #[serde(default)]
    pub after: Option<String>,
    #[serde(default)]
    pub before: Option<String>,
    #[serde(default)]
    pub topic: Option<String>,
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default = "default_replay_limit")]
    pub limit: usize,
    #[serde(default)]
    pub narrative_max_chars: Option<usize>,
}

fn default_replay_limit() -> usize {
    20
}

impl Default for EpisodicReplayQuery {
    fn default() -> Self {
        Self {
            namespace: None,
            agent_id: None,
            after: None,
            before: None,
            topic: None,
            query: None,
            limit: default_replay_limit(),
            narrative_max_chars: None,
        }
    }
}

/// Single replayed episode paired with its bounded narrative and top keyframes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeReplayItem {
    pub episode: Episode,
    pub compressed: CompressedNarrative,
    pub top_keyframes: Vec<KeyframeScore>,
}

/// Response returned by [`replay_episodes_scoped`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EpisodeReplayResponse {
    pub items: Vec<EpisodeReplayItem>,
    pub total_matched: usize,
    pub scoped_namespaces: Option<Vec<String>>,
    pub summary_en: String,
    pub summary_th: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
struct EpisodeStoreFile {
    version: u32,
    episodes: Vec<Episode>,
}

impl Default for EpisodeStoreFile {
    fn default() -> Self {
        Self {
            version: EPISODES_STORE_VERSION,
            episodes: Vec::new(),
        }
    }
}

/// Canonical JSON storage path for persisted episodes (`<store>/brain/episodes.json`).
pub fn episodes_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join(EPISODES_FILE_NAME)
}

/// Deterministically segment a chronological stream of events and causal links into structured
/// [`Episode`]s based on namespace changes, time gaps, task/agent boundaries, and topic shifts.
pub fn segment_events_into_episodes(
    events: &[EpisodeEvent],
    causal_links: &[CausalLink],
    cfg: &SegmentationConfig,
) -> Result<Vec<Episode>> {
    if events.is_empty() {
        return Ok(Vec::new());
    }

    let mut sanitized: Vec<EpisodeEvent> = Vec::with_capacity(events.len());
    for (idx, raw) in events.iter().enumerate() {
        sanitized.push(sanitize_event(raw, idx)?);
    }

    sanitized.sort_by(compare_events_chronological);

    let max_per_ep = cfg.max_events_per_episode.max(1);
    let gap_threshold = cfg.gap_threshold_secs.max(0);
    let narrative_limit = cfg.narrative_max_chars.max(64);

    let mut buckets: Vec<(BoundaryReason, Vec<EpisodeEvent>)> = Vec::new();
    for event in sanitized {
        let boundary = match buckets.last() {
            None => Some(BoundaryReason::Initial),
            Some((_, current)) => detect_boundary(current, &event, gap_threshold, max_per_ep, cfg),
        };

        if let Some(reason) = boundary {
            buckets.push((reason, vec![event]));
        } else if let Some((_, current)) = buckets.last_mut() {
            current.push(event);
        }
    }

    let mut episodes = Vec::with_capacity(buckets.len());
    for (reason, ep_events) in buckets {
        let ep = build_episode_from_segment(ep_events, causal_links, reason, narrative_limit)?;
        episodes.push(ep);
    }

    Ok(episodes)
}

/// Score and extract the most salient keyframes from an episode using event kind, bilingual
/// EN+TH salient keywords (decision/error/fix/milestone), causal graph degree, and anchor
/// positions.
pub fn extract_salient_keyframes(episode: &Episode, max_keyframes: usize) -> Vec<KeyframeScore> {
    if episode.events.is_empty() || max_keyframes == 0 {
        return Vec::new();
    }

    let mut in_deg: BTreeMap<&str, usize> = BTreeMap::new();
    let mut out_deg: BTreeMap<&str, usize> = BTreeMap::new();
    let event_ids: HashSet<&str> = episode.events.iter().map(|e| e.id.as_str()).collect();

    for link in &episode.causal_links {
        if event_ids.contains(link.cause_event_id.as_str())
            && event_ids.contains(link.effect_event_id.as_str())
        {
            *out_deg.entry(link.cause_event_id.as_str()).or_insert(0) += 1;
            *in_deg.entry(link.effect_event_id.as_str()).or_insert(0) += 1;
        }
    }

    let last_idx = episode.events.len().saturating_sub(1);
    let mut scores: Vec<(usize, KeyframeScore)> = Vec::with_capacity(episode.events.len());

    for (idx, ev) in episode.events.iter().enumerate() {
        let mut score = ev.kind.base_salience();
        let mut reasons: BTreeSet<String> = BTreeSet::new();
        reasons.insert(format!("kind:{}", ev.kind.as_str()));

        let combined = match ev.detail.as_deref() {
            Some(detail) if !detail.trim().is_empty() => format!("{} {}", ev.summary, detail),
            _ => ev.summary.clone(),
        };
        let lower_en = combined.to_ascii_lowercase();

        let (kw_boost, kw_reasons) = score_bilingual_keywords(&combined, &lower_en);
        score += kw_boost;
        for r in kw_reasons {
            reasons.insert(r);
        }

        let in_d = in_deg.get(ev.id.as_str()).copied().unwrap_or(0);
        let out_d = out_deg.get(ev.id.as_str()).copied().unwrap_or(0);
        let total_deg = in_d + out_d;
        if total_deg > 0 {
            let deg_boost = 0.12 * (total_deg.min(4) as f64);
            score += deg_boost;
            reasons.insert(format!("causal_degree:{total_deg}"));
        }
        if in_d > 0 && out_d > 0 {
            score += 0.10;
            reasons.insert("causal_bridge".to_string());
        }

        if idx == 0 {
            score += 0.05;
            reasons.insert("anchor:start".to_string());
        }
        if idx == last_idx && last_idx > 0 {
            score += 0.05;
            reasons.insert("anchor:end".to_string());
        }

        let normalized = (score.clamp(0.0, 1.0) * 10_000.0).round() / 10_000.0;
        scores.push((
            idx,
            KeyframeScore {
                event_id: ev.id.clone(),
                score: normalized,
                causal_in_degree: in_d,
                causal_out_degree: out_d,
                reasons: reasons.into_iter().collect(),
            },
        ));
    }

    scores.sort_by(|(idx_a, a), (idx_b, b)| {
        b.score
            .total_cmp(&a.score)
            .then_with(|| (b.causal_in_degree + b.causal_out_degree).cmp(&(a.causal_in_degree + a.causal_out_degree)))
            .then_with(|| idx_a.cmp(idx_b))
            .then_with(|| a.event_id.cmp(&b.event_id))
    });

    scores
        .into_iter()
        .take(max_keyframes)
        .map(|(_, kf)| kf)
        .collect()
}

/// Compress an episode into a deterministic, loss-bounded narrative fitting within `max_chars`
/// Unicode characters while prioritizing causal chains (`cause -> action -> outcome`) and
/// preserving exact source event IDs (`[event_id]`).
pub fn compress_episode_narrative(episode: &Episode, max_chars: usize) -> CompressedNarrative {
    let original_chars: usize = episode
        .events
        .iter()
        .map(|e| {
            e.summary.chars().count()
                + e.detail.as_deref().map_or(0, |d| d.chars().count())
                + e.id.chars().count()
        })
        .sum();

    if max_chars == 0 || episode.events.is_empty() {
        return CompressedNarrative {
            episode_id: episode.id.clone(),
            text: String::new(),
            max_chars,
            original_chars,
            compression_ratio: 0.0,
            preserved_event_ids: Vec::new(),
            preserved_causal_chains: Vec::new(),
            summary_en: format!("Episode {} has 0 rendered characters.", episode.id),
            summary_th: format!("ตอนเหตุการณ์ {} ไม่มีเนื้อหาที่บีบอัดได้", episode.id),
        };
    }

    let event_map: HashMap<&str, &EpisodeEvent> = episode
        .events
        .iter()
        .map(|e| (e.id.as_str(), e))
        .collect();
    let event_order: HashMap<&str, usize> = episode
        .events
        .iter()
        .enumerate()
        .map(|(i, e)| (e.id.as_str(), i))
        .collect();

    let chains = extract_causal_chains(episode, &event_map, &event_order);
    let keyframes = if episode.keyframes.is_empty() {
        extract_salient_keyframes(episode, DEFAULT_KEYFRAME_LIMIT)
    } else {
        episode.keyframes.clone()
    };

    let mut chain_event_ids: HashSet<String> = HashSet::new();
    for chain in &chains {
        for id in &chain.event_ids {
            chain_event_ids.insert(id.clone());
        }
    }

    // Build compact header, causal chain lines, and supplemental keyframe lines.
    let clean_title = crate::redact::redact(episode.title.trim());
    let header_full = format!(
        "Episode {} ({}): {}",
        episode.id,
        episode.namespace,
        truncate_chars(&clean_title, 72)
    );

    // Determine dynamic snippet length based on available character budget so causal chains and
    // exact event IDs survive even tight budgets.
    let snippet_budget = if max_chars <= 180 {
        18
    } else if max_chars <= 360 {
        36
    } else if max_chars <= 700 {
        64
    } else {
        110
    };

    let mut rendered_chain_lines: Vec<(String, Vec<String>, String)> = Vec::new();
    for chain in &chains {
        let line = format_causal_chain_line(chain, &event_map, snippet_budget);
        let compact_id_chain = chain
            .event_ids
            .iter()
            .map(|id| format!("[{id}]"))
            .collect::<Vec<_>>()
            .join(" -> ");
        rendered_chain_lines.push((line, chain.event_ids.clone(), compact_id_chain));
    }

    let mut extra_keyframe_lines: Vec<(String, String)> = Vec::new();
    let mut selected_extra: Vec<(&EpisodeEvent, usize)> = keyframes
        .iter()
        .filter(|kf| !chain_event_ids.contains(&kf.event_id))
        .filter_map(|kf| {
            let ev = event_map.get(kf.event_id.as_str())?;
            let order = event_order.get(kf.event_id.as_str()).copied().unwrap_or(usize::MAX);
            Some((*ev, order))
        })
        .collect();
    selected_extra.sort_by_key(|(_, order)| *order);

    for (ev, _) in selected_extra {
        let clean_summary = crate::redact::redact(&collapse_whitespace(&ev.summary));
        let snippet = truncate_chars(&clean_summary, snippet_budget);
        let line = format!("KEY [{}] ({}): {}", ev.id, ev.kind.as_str(), snippet);
        extra_keyframe_lines.push((line, ev.id.clone()));
    }

    let mut out = String::new();
    let mut preserved_chains: Vec<String> = Vec::new();

    // Always prioritize causal chains first so tight character budgets never drop the causal graph.
    if !rendered_chain_lines.is_empty() {
        let header_with_nl = format!("{header_full}\n");
        let first_chain_len = rendered_chain_lines[0].0.chars().count();
        if header_with_nl.chars().count() + first_chain_len <= max_chars {
            out.push_str(&header_with_nl);
        }

        for (line, ids, id_chain) in &rendered_chain_lines {
            let sep = if out.is_empty() { "" } else { "\n" };
            let candidate_len = out.chars().count() + sep.chars().count() + line.chars().count();
            if candidate_len <= max_chars {
                out.push_str(sep);
                out.push_str(line);
                preserved_chains.push(id_chain.clone());
            } else if preserved_chains.is_empty() {
                // Ultra-tight budget fallback: emit compact cause -> action -> outcome ID chain.
                let compact = format_compact_chain(ids, &event_map, max_chars.saturating_sub(out.chars().count() + sep.chars().count()));
                if !compact.is_empty()
                    && out.chars().count() + sep.chars().count() + compact.chars().count() <= max_chars
                {
                    out.push_str(sep);
                    out.push_str(&compact);
                    preserved_chains.push(id_chain.clone());
                }
            }
        }
    } else if header_full.chars().count() <= max_chars {
        out.push_str(&header_full);
    }

    // Append salient keyframes within remaining budget.
    for (line, _) in &extra_keyframe_lines {
        let sep = if out.is_empty() { "" } else { "\n" };
        if out.chars().count() + sep.chars().count() + line.chars().count() <= max_chars {
            out.push_str(sep);
            out.push_str(line);
        }
    }

    // If still empty (very tiny budget), include the top keyframe or truncated header.
    if out.is_empty() {
        if let Some(top_kf) = keyframes.first() {
            let ev_tag = format!("[{}]", top_kf.event_id);
            let summary = event_map
                .get(top_kf.event_id.as_str())
                .map(|e| crate::redact::redact(&collapse_whitespace(&e.summary)))
                .unwrap_or_default();
            let raw = format!("{ev_tag} {summary}");
            out = truncate_chars(&raw, max_chars);
        } else {
            out = truncate_chars(&header_full, max_chars);
        }
    }

    // Final hard guarantee on max_chars and secret redaction.
    let redacted = crate::redact::redact(&out);
    let final_text = if redacted.chars().count() > max_chars {
        truncate_chars(&redacted, max_chars)
    } else {
        redacted
    };

    // Determine exact source event IDs present in final_text (chronological order).
    let mut preserved_event_ids: Vec<String> = Vec::new();
    for ev in &episode.events {
        let needle = format!("[{}]", ev.id);
        if final_text.contains(&needle) {
            preserved_event_ids.push(ev.id.clone());
        }
    }

    let compressed_chars = final_text.chars().count();
    let compression_ratio = if original_chars == 0 {
        1.0
    } else {
        ((compressed_chars as f64 / original_chars as f64) * 10_000.0).round() / 10_000.0
    };

    let summary_en = format!(
        "Compressed episode {} ({} events -> {} preserved IDs, {} causal chain(s), {}/{} chars).",
        episode.id,
        episode.events.len(),
        preserved_event_ids.len(),
        preserved_chains.len(),
        compressed_chars,
        max_chars
    );
    let summary_th = format!(
        "บีบอัดตอนเหตุการณ์ {} ({} เหตุการณ์ -> คงไว้ {} รหัสเหตุการณ์, {} สายเหตุ-ผล, {}/{} ตัวอักษร)",
        episode.id,
        episode.events.len(),
        preserved_event_ids.len(),
        preserved_chains.len(),
        compressed_chars,
        max_chars
    );

    CompressedNarrative {
        episode_id: episode.id.clone(),
        text: final_text,
        max_chars,
        original_chars,
        compression_ratio,
        preserved_event_ids,
        preserved_causal_chains: preserved_chains,
        summary_en,
        summary_th,
    }
}

/// Record (upsert) a structured [`Episode`] into `<store>/brain/episodes.json` with secret
/// redaction, deterministic sorting, keyframe extraction, and atomic persistence.
pub fn record_episode(paths: &StorePaths, episode: Episode) -> Result<Episode> {
    record_episode_scoped(paths, episode, None)
}

/// Record (upsert) an [`Episode`] with fail-closed scope authorization.
pub fn record_episode_scoped(
    paths: &StorePaths,
    episode: Episode,
    allowed_scopes: Option<&[String]>,
) -> Result<Episode> {
    let mut sanitized = sanitize_episode(episode)?;
    let _ = crate::brain::tokens::narrow_scopes(Some(&sanitized.namespace), allowed_scopes)?;

    if sanitized.keyframes.is_empty() {
        sanitized.keyframes = extract_salient_keyframes(&sanitized, DEFAULT_KEYFRAME_LIMIT);
    }
    if sanitized.narrative.trim().is_empty() {
        sanitized.narrative =
            compress_episode_narrative(&sanitized, DEFAULT_NARRATIVE_MAX_CHARS).text;
    }

    let _guard = acquire_episodes_lock(paths)?;
    let mut store = load_store(paths)?;
    upsert_episode_in_store(&mut store, sanitized.clone());
    save_store(paths, &store)?;
    Ok(sanitized)
}

/// Segment raw events + causal links into episodes and persist them atomically.
pub fn ingest_events_as_episodes(
    paths: &StorePaths,
    events: &[EpisodeEvent],
    causal_links: &[CausalLink],
    cfg: &SegmentationConfig,
) -> Result<Vec<Episode>> {
    ingest_events_as_episodes_scoped(paths, events, causal_links, cfg, None)
}

/// Segment raw events + causal links into episodes and persist them atomically with fail-closed
/// scope authorization.
pub fn ingest_events_as_episodes_scoped(
    paths: &StorePaths,
    events: &[EpisodeEvent],
    causal_links: &[CausalLink],
    cfg: &SegmentationConfig,
    allowed_scopes: Option<&[String]>,
) -> Result<Vec<Episode>> {
    let episodes = segment_events_into_episodes(events, causal_links, cfg)?;
    for ep in &episodes {
        let _ = crate::brain::tokens::narrow_scopes(Some(&ep.namespace), allowed_scopes)?;
    }
    if episodes.is_empty() {
        return Ok(Vec::new());
    }

    let _guard = acquire_episodes_lock(paths)?;
    let mut store = load_store(paths)?;
    for ep in &episodes {
        upsert_episode_in_store(&mut store, ep.clone());
    }
    save_store(paths, &store)?;
    Ok(episodes)
}

/// Load all persisted episodes sorted newest-first.
pub fn load_episodes(paths: &StorePaths) -> Result<Vec<Episode>> {
    let mut episodes = load_store(paths)?.episodes;
    episodes.sort_by(compare_episodes_newest_first);
    Ok(episodes)
}

/// Replay episodes matching the given time window, agent, namespace, topic, and text filter
/// under strict fail-closed guest scope isolation and defensive secret redaction.
pub fn replay_episodes_scoped(
    paths: &StorePaths,
    query: &EpisodicReplayQuery,
    allowed_scopes: Option<&[String]>,
) -> Result<EpisodeReplayResponse> {
    let effective_scopes =
        crate::brain::tokens::narrow_scopes(query.namespace.as_deref(), allowed_scopes)?;

    let after_dt = match query.after.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(parse_timestamp_bound(raw, false)?),
        None => None,
    };
    let before_dt = match query.before.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        Some(raw) => Some(parse_timestamp_bound(raw, true)?),
        None => None,
    };
    if let (Some(a), Some(b)) = (after_dt, before_dt) {
        if a > b {
            bail!("invalid replay time window: 'after' timestamp is later than 'before'");
        }
    }

    let agent_filter = query
        .agent_id
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let topic_filter = query
        .topic
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_ascii_lowercase);
    let text_filter = query
        .query
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let store = load_store(paths)?;
    let mut matched: Vec<Episode> = store
        .episodes
        .into_iter()
        .filter(|ep| {
            // Fail-closed namespace check.
            if let Some(scopes) = effective_scopes.as_deref() {
                if !scopes
                    .iter()
                    .any(|allowed| ep.namespace.eq_ignore_ascii_case(allowed))
                {
                    return false;
                }
            }

            // Agent filter.
            if let Some(ref wanted_agent) = agent_filter {
                let agent_hit = ep
                    .agent_ids
                    .iter()
                    .any(|a| a.eq_ignore_ascii_case(wanted_agent))
                    || ep
                        .events
                        .iter()
                        .any(|ev| ev.agent_id.eq_ignore_ascii_case(wanted_agent));
                if !agent_hit {
                    return false;
                }
            }

            // Topic filter.
            if let Some(ref wanted_topic) = topic_filter {
                let topic_hit = ep
                    .topic
                    .as_deref()
                    .is_some_and(|t| t.to_ascii_lowercase().contains(wanted_topic))
                    || ep.events.iter().any(|ev| {
                        ev.topic
                            .as_deref()
                            .is_some_and(|t| t.to_ascii_lowercase().contains(wanted_topic))
                    });
                if !topic_hit {
                    return false;
                }
            }

            // Time-window overlap filter: episode [ep_start, ep_end] overlaps [after_dt, before_dt].
            if after_dt.is_some() || before_dt.is_some() {
                let ep_start = parse_timestamp(&ep.started_at);
                let ep_end = parse_timestamp(&ep.ended_at).or(ep_start);
                let Some(end_dt) = ep_end else {
                    return false;
                };
                let start_dt = ep_start.unwrap_or(end_dt);
                if let Some(after) = after_dt {
                    if end_dt < after {
                        return false;
                    }
                }
                if let Some(before) = before_dt {
                    if start_dt > before {
                        return false;
                    }
                }
            }

            // Free-text query filter.
            if let Some(ref needle) = text_filter {
                let hit = ep.title.to_lowercase().contains(needle)
                    || ep.narrative.to_lowercase().contains(needle)
                    || ep
                        .topic
                        .as_deref()
                        .is_some_and(|t| t.to_lowercase().contains(needle))
                    || ep.events.iter().any(|ev| {
                        ev.summary.to_lowercase().contains(needle)
                            || ev
                                .detail
                                .as_deref()
                                .is_some_and(|d| d.to_lowercase().contains(needle))
                            || ev.tags.iter().any(|t| t.to_lowercase().contains(needle))
                    });
                if !hit {
                    return false;
                }
            }

            true
        })
        .map(redact_episode_defensive)
        .collect();

    matched.sort_by(compare_episodes_newest_first);
    let total_matched = matched.len();
    let limit = query.limit.max(1);
    let narrative_max = query
        .narrative_max_chars
        .unwrap_or(DEFAULT_NARRATIVE_MAX_CHARS)
        .max(32);

    let items: Vec<EpisodeReplayItem> = matched
        .into_iter()
        .take(limit)
        .map(|mut ep| {
            let top_keyframes = extract_salient_keyframes(&ep, DEFAULT_KEYFRAME_LIMIT);
            ep.keyframes = top_keyframes.clone();
            let compressed = compress_episode_narrative(&ep, narrative_max);
            ep.narrative = compressed.text.clone();
            EpisodeReplayItem {
                episode: ep,
                compressed,
                top_keyframes,
            }
        })
        .collect();

    let summary_en = format!(
        "Replayed {} of {} matched episode(s).",
        items.len(),
        total_matched
    );
    let summary_th = format!(
        "เล่นซ้ำตอนเหตุการณ์จำนวน {} จากทั้งหมด {} ตอนที่ตรงเงื่อนไข",
        items.len(),
        total_matched
    );

    Ok(EpisodeReplayResponse {
        items,
        total_matched,
        scoped_namespaces: effective_scopes,
        summary_en,
        summary_th,
    })
}

// ============================================================================
// Internal Helpers: Segmentation, Causal Chains, Bilingual Salience & Storage
// ============================================================================

#[derive(Debug, Clone)]
struct CausalChain {
    event_ids: Vec<String>,
    relations: Vec<String>,
}

fn detect_boundary(
    current: &[EpisodeEvent],
    next: &EpisodeEvent,
    gap_threshold_secs: i64,
    max_events_per_episode: usize,
    cfg: &SegmentationConfig,
) -> Option<BoundaryReason> {
    if current.len() >= max_events_per_episode {
        return Some(BoundaryReason::MaxEventsReached);
    }
    let prev = current.last()?;

    if !prev.namespace.eq_ignore_ascii_case(&next.namespace) {
        return Some(BoundaryReason::NamespaceChange);
    }

    if let (Some(prev_dt), Some(next_dt)) = (
        parse_timestamp(&prev.timestamp),
        parse_timestamp(&next.timestamp),
    ) {
        let delta = (next_dt - prev_dt).num_seconds();
        if delta > gap_threshold_secs {
            return Some(BoundaryReason::TimeGap);
        }
    }

    if cfg.split_on_task_change {
        let prev_task = normalize_opt_str(prev.task_id.as_deref());
        let next_task = normalize_opt_str(next.task_id.as_deref());
        if prev_task != next_task && (prev_task.is_some() || next_task.is_some()) {
            return Some(BoundaryReason::TaskBoundary);
        }
    }

    if cfg.split_on_agent_change && !prev.agent_id.eq_ignore_ascii_case(&next.agent_id) {
        // If both events share an explicit task_id, keep collaborating agents together unless
        // task_change was disabled. Otherwise split on agent boundary.
        let shared_task = normalize_opt_str(prev.task_id.as_deref()).is_some()
            && normalize_opt_str(prev.task_id.as_deref())
                == normalize_opt_str(next.task_id.as_deref());
        if !shared_task {
            return Some(BoundaryReason::AgentBoundary);
        }
    }

    if cfg.split_on_topic_shift {
        let prev_topic = normalize_opt_str(prev.topic.as_deref());
        let next_topic = normalize_opt_str(next.topic.as_deref());
        if let (Some(pt), Some(nt)) = (prev_topic, next_topic) {
            if !pt.eq_ignore_ascii_case(&nt) {
                return Some(BoundaryReason::TopicShift);
            }
        } else if has_explicit_topic_shift_marker(&next.summary) {
            return Some(BoundaryReason::TopicShift);
        }
    }

    None
}

fn has_explicit_topic_shift_marker(text: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    const EN_MARKERS: [&str; 6] = [
        "switching to",
        "switch topic",
        "new topic:",
        "moving on to",
        "unrelated:",
        "pivoting to",
    ];
    const TH_MARKERS: [&str; 5] = [
        "เปลี่ยนเรื่อง",
        "หัวข้อใหม่",
        "ย้ายไปเรื่อง",
        "เปลี่ยนหัวข้อ",
        "สลับไปทำเรื่อง",
    ];
    EN_MARKERS.iter().any(|m| lower.contains(m)) || TH_MARKERS.iter().any(|m| text.contains(m))
}

fn build_episode_from_segment(
    mut ep_events: Vec<EpisodeEvent>,
    all_links: &[CausalLink],
    reason: BoundaryReason,
    narrative_max_chars: usize,
) -> Result<Episode> {
    ep_events.sort_by(compare_events_chronological);
    let first = ep_events
        .first()
        .ok_or_else(|| anyhow!("cannot build episode from empty segment"))?;
    let last = ep_events
        .last()
        .ok_or_else(|| anyhow!("cannot build episode from empty segment"))?;

    let namespace = first.namespace.clone();
    let started_at = first.timestamp.clone();
    let ended_at = last.timestamp.clone();

    let agent_ids: Vec<String> = ep_events
        .iter()
        .map(|e| e.agent_id.clone())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let task_id = ep_events.iter().find_map(|e| e.task_id.clone());
    let topic = ep_events.iter().find_map(|e| e.topic.clone());

    let event_ids: HashSet<&str> = ep_events.iter().map(|e| e.id.as_str()).collect();
    let mut causal_links: Vec<CausalLink> = all_links
        .iter()
        .filter(|link| {
            let cause = link.cause_event_id.trim();
            let effect = link.effect_event_id.trim();
            !cause.is_empty()
                && !effect.is_empty()
                && cause != effect
                && event_ids.contains(cause)
                && event_ids.contains(effect)
        })
        .map(|link| CausalLink {
            cause_event_id: link.cause_event_id.trim().to_string(),
            effect_event_id: link.effect_event_id.trim().to_string(),
            relation: sanitize_relation(&link.relation),
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();
    causal_links.sort();

    let id = compute_deterministic_episode_id(&namespace, &started_at, &ep_events);
    let title = derive_episode_title(&ep_events, topic.as_deref());
    let now_str = Utc::now().to_rfc3339();

    let mut episode = Episode {
        id,
        title,
        namespace,
        agent_ids,
        task_id,
        topic,
        started_at,
        ended_at,
        boundary_reason: Some(reason),
        events: ep_events,
        causal_links,
        keyframes: Vec::new(),
        narrative: String::new(),
        created_at: now_str.clone(),
        updated_at: now_str,
    };

    episode.keyframes = extract_salient_keyframes(&episode, DEFAULT_KEYFRAME_LIMIT);
    episode.narrative = compress_episode_narrative(&episode, narrative_max_chars).text;
    Ok(episode)
}

fn derive_episode_title(events: &[EpisodeEvent], topic: Option<&str>) -> String {
    if let Some(t) = topic.map(str::trim).filter(|s| !s.is_empty()) {
        return truncate_chars(&crate::redact::redact(t), 120);
    }
    let anchor = events
        .iter()
        .find(|e| {
            matches!(
                e.kind,
                EpisodeEventKind::Milestone
                    | EpisodeEventKind::Decision
                    | EpisodeEventKind::Error
                    | EpisodeEventKind::Fix
            )
        })
        .or_else(|| events.first());
    match anchor {
        Some(ev) => truncate_chars(&collapse_whitespace(&ev.summary), 120),
        None => "Untitled Episode".to_string(),
    }
}

fn compute_deterministic_episode_id(
    namespace: &str,
    started_at: &str,
    events: &[EpisodeEvent],
) -> String {
    let mut hasher = Sha256::new();
    hasher.update(namespace.to_ascii_lowercase().as_bytes());
    hasher.update(b"\x1f");
    hasher.update(started_at.as_bytes());
    for ev in events {
        hasher.update(b"\x1f");
        hasher.update(ev.id.as_bytes());
    }
    let digest = hex::encode(hasher.finalize());
    let short: String = digest.chars().take(12).collect();
    format!("ep-{short}")
}

fn score_bilingual_keywords(text: &str, lower_en: &str) -> (f64, Vec<String>) {
    const DECISION_EN: [&str; 8] = [
        "decided",
        "decision",
        "approved",
        "chose",
        "architecture",
        "tradeoff",
        "adr",
        "selected",
    ];
    const DECISION_TH: [&str; 6] = [
        "ตัดสินใจ",
        "ข้อสรุป",
        "เลือกใช้",
        "อนุมัติ",
        "สถาปัตยกรรม",
        "มติ",
    ];
    const ERROR_EN: [&str; 10] = [
        "error",
        "failed",
        "failure",
        "panic",
        "crash",
        "timeout",
        "regression",
        "root cause",
        "outage",
        "bug",
    ];
    const ERROR_TH: [&str; 8] = [
        "ผิดพลาด",
        "ล้มเหลว",
        "สาเหตุหลัก",
        "บั๊ก",
        "ข้อผิดพลาด",
        "ล่ม",
        "ปัญหา",
        "ขัดข้อง",
    ];
    const FIX_EN: [&str; 8] = [
        "fixed",
        "resolved",
        "patched",
        "mitigated",
        "rollback",
        "recovered",
        "repaired",
        "workaround",
    ];
    const FIX_TH: [&str; 7] = [
        "แก้ไข",
        "แก้แล้ว",
        "ซ่อม",
        "บรรเทา",
        "ย้อนกลับ",
        "กู้คืน",
        "แก้ปัญหา",
    ];
    const MILESTONE_EN: [&str; 8] = [
        "milestone",
        "released",
        "deployed",
        "shipped",
        "completed",
        "merged",
        "verified",
        "benchmark",
    ];
    const MILESTONE_TH: [&str; 7] = [
        "เสร็จสิ้น",
        "ปล่อยเวอร์ชัน",
        "ดีพลอย",
        "ผ่านการทดสอบ",
        "สำเร็จ",
        "เป้าหมายหลัก",
        "ยืนยันแล้ว",
    ];

    let mut boost: f64 = 0.0;
    let mut reasons = Vec::new();

    if let Some(kw) = DECISION_EN.iter().find(|k| lower_en.contains(**k)) {
        boost += 0.16;
        reasons.push(format!("keyword_en:{kw}"));
    }
    if let Some(kw) = DECISION_TH.iter().find(|k| text.contains(**k)) {
        boost += 0.16;
        reasons.push(format!("keyword_th:{kw}"));
    }
    if let Some(kw) = ERROR_EN.iter().find(|k| lower_en.contains(**k)) {
        boost += 0.16;
        reasons.push(format!("keyword_en:{kw}"));
    }
    if let Some(kw) = ERROR_TH.iter().find(|k| text.contains(**k)) {
        boost += 0.16;
        reasons.push(format!("keyword_th:{kw}"));
    }
    if let Some(kw) = FIX_EN.iter().find(|k| lower_en.contains(**k)) {
        boost += 0.16;
        reasons.push(format!("keyword_en:{kw}"));
    }
    if let Some(kw) = FIX_TH.iter().find(|k| text.contains(**k)) {
        boost += 0.16;
        reasons.push(format!("keyword_th:{kw}"));
    }
    if let Some(kw) = MILESTONE_EN.iter().find(|k| lower_en.contains(**k)) {
        boost += 0.15;
        reasons.push(format!("keyword_en:{kw}"));
    }
    if let Some(kw) = MILESTONE_TH.iter().find(|k| text.contains(**k)) {
        boost += 0.15;
        reasons.push(format!("keyword_th:{kw}"));
    }

    (boost.min(0.45), reasons)
}

fn extract_causal_chains(
    episode: &Episode,
    event_map: &HashMap<&str, &EpisodeEvent>,
    event_order: &HashMap<&str, usize>,
) -> Vec<CausalChain> {
    let mut adj: BTreeMap<String, Vec<(String, String)>> = BTreeMap::new();
    let mut in_deg: BTreeMap<String, usize> = BTreeMap::new();
    let mut nodes: BTreeSet<String> = BTreeSet::new();

    for link in &episode.causal_links {
        if event_map.contains_key(link.cause_event_id.as_str())
            && event_map.contains_key(link.effect_event_id.as_str())
            && link.cause_event_id != link.effect_event_id
        {
            nodes.insert(link.cause_event_id.clone());
            nodes.insert(link.effect_event_id.clone());
            adj.entry(link.cause_event_id.clone())
                .or_default()
                .push((link.effect_event_id.clone(), link.relation.clone()));
            *in_deg.entry(link.effect_event_id.clone()).or_insert(0) += 1;
            in_deg.entry(link.cause_event_id.clone()).or_insert(0);
        }
    }

    if nodes.is_empty() {
        return Vec::new();
    }

    for edges in adj.values_mut() {
        edges.sort_by(|(a_id, a_rel), (b_id, b_rel)| {
            let oa = event_order.get(a_id.as_str()).copied().unwrap_or(usize::MAX);
            let ob = event_order.get(b_id.as_str()).copied().unwrap_or(usize::MAX);
            oa.cmp(&ob).then_with(|| a_id.cmp(b_id)).then_with(|| a_rel.cmp(b_rel))
        });
        edges.dedup();
    }

    let mut roots: Vec<String> = nodes
        .iter()
        .filter(|id| in_deg.get(id.as_str()).copied().unwrap_or(0) == 0)
        .cloned()
        .collect();
    if roots.is_empty() {
        // Pure cycle fallback: start from earliest chronological node.
        roots.extend(nodes.iter().cloned());
    }
    roots.sort_by(|a, b| {
        let oa = event_order.get(a.as_str()).copied().unwrap_or(usize::MAX);
        let ob = event_order.get(b.as_str()).copied().unwrap_or(usize::MAX);
        oa.cmp(&ob).then_with(|| a.cmp(b))
    });

    let mut chains: Vec<CausalChain> = Vec::new();
    for root in roots {
        let mut path_ids = vec![root.clone()];
        let mut path_rels = Vec::new();
        let mut visited = HashSet::new();
        visited.insert(root);
        dfs_causal_chains(&adj, &mut path_ids, &mut path_rels, &mut visited, &mut chains);
    }

    // Sort longest chains first, then earliest root chronologically, then deterministically by IDs.
    chains.sort_by(|a, b| {
        b.event_ids
            .len()
            .cmp(&a.event_ids.len())
            .then_with(|| {
                let oa = a
                    .event_ids
                    .first()
                    .and_then(|id| event_order.get(id.as_str()))
                    .copied()
                    .unwrap_or(usize::MAX);
                let ob = b
                    .event_ids
                    .first()
                    .and_then(|id| event_order.get(id.as_str()))
                    .copied()
                    .unwrap_or(usize::MAX);
                oa.cmp(&ob)
            })
            .then_with(|| a.event_ids.cmp(&b.event_ids))
    });
    chains.dedup_by(|a, b| a.event_ids == b.event_ids && a.relations == b.relations);
    chains
}

fn dfs_causal_chains(
    adj: &BTreeMap<String, Vec<(String, String)>>,
    path_ids: &mut Vec<String>,
    path_rels: &mut Vec<String>,
    visited: &mut HashSet<String>,
    out: &mut Vec<CausalChain>,
) {
    // Bound combinatorial blowup on dense graphs while preserving deterministic order.
    if out.len() >= 16 {
        return;
    }
    let Some(curr) = path_ids.last().cloned() else {
        return;
    };
    let nexts = adj.get(&curr);
    let mut extended = false;

    if let Some(edges) = nexts {
        for (target, rel) in edges {
            if visited.contains(target) || path_ids.len() >= 8 {
                continue;
            }
            extended = true;
            visited.insert(target.clone());
            path_ids.push(target.clone());
            path_rels.push(rel.clone());
            dfs_causal_chains(adj, path_ids, path_rels, visited, out);
            path_rels.pop();
            path_ids.pop();
            visited.remove(target);
        }
    }

    if !extended && path_ids.len() >= 2 {
        out.push(CausalChain {
            event_ids: path_ids.clone(),
            relations: path_rels.clone(),
        });
    }
}

fn causal_role_label(index: usize, total: usize) -> &'static str {
    if index == 0 {
        "cause"
    } else if index + 1 == total {
        "outcome"
    } else {
        "action"
    }
}

fn format_causal_chain_line(
    chain: &CausalChain,
    event_map: &HashMap<&str, &EpisodeEvent>,
    snippet_budget: usize,
) -> String {
    let total = chain.event_ids.len();
    let mut parts = Vec::with_capacity(total);

    for (idx, ev_id) in chain.event_ids.iter().enumerate() {
        let role = causal_role_label(idx, total);
        let snippet = event_map
            .get(ev_id.as_str())
            .map(|ev| {
                let clean = crate::redact::redact(&collapse_whitespace(&ev.summary));
                truncate_chars(&clean, snippet_budget)
            })
            .unwrap_or_default();
        let node = format!("[{ev_id}]({role}: {snippet})");
        if idx > 0 {
            let rel = chain
                .relations
                .get(idx - 1)
                .map(String::as_str)
                .unwrap_or("led_to");
            parts.push(format!("-[{rel}]-> {node}"));
        } else {
            parts.push(node);
        }
    }

    format!("CHAIN {}", parts.join(" "))
}

fn format_compact_chain(
    ids: &[String],
    event_map: &HashMap<&str, &EpisodeEvent>,
    budget: usize,
) -> String {
    if budget == 0 || ids.is_empty() {
        return String::new();
    }
    let total = ids.len();
    let role_chain = ids
        .iter()
        .enumerate()
        .map(|(i, id)| format!("[{id}]({})", causal_role_label(i, total)))
        .collect::<Vec<_>>()
        .join(" -> ");
    if role_chain.chars().count() <= budget {
        // Append brief cause/outcome context if room permits.
        let remaining = budget.saturating_sub(role_chain.chars().count());
        if remaining > 12 {
            if let Some(last_id) = ids.last() {
                if let Some(ev) = event_map.get(last_id.as_str()) {
                    let clean = crate::redact::redact(&collapse_whitespace(&ev.summary));
                    let note = truncate_chars(&clean, remaining.saturating_sub(2));
                    return format!("{role_chain}: {note}");
                }
            }
        }
        return role_chain;
    }

    let bare_chain = ids
        .iter()
        .map(|id| format!("[{id}]"))
        .collect::<Vec<_>>()
        .join("->");
    truncate_chars(&bare_chain, budget)
}

fn sanitize_event(raw: &EpisodeEvent, fallback_idx: usize) -> Result<EpisodeEvent> {
    if raw.summary.contains('\0') {
        bail!("episode event summary must not contain NUL bytes");
    }
    let trimmed_summary = raw.summary.trim();
    if trimmed_summary.is_empty() {
        bail!("episode event summary must not be empty");
    }
    let bounded_summary = truncate_utf8_bytes(trimmed_summary, MAX_SUMMARY_BYTES);
    let summary = crate::redact::redact(bounded_summary);

    let detail = match raw.detail.as_deref() {
        Some(d) => {
            if d.contains('\0') {
                bail!("episode event detail must not contain NUL bytes");
            }
            let trimmed = d.trim();
            if trimmed.is_empty() {
                None
            } else {
                Some(crate::redact::redact(truncate_utf8_bytes(
                    trimmed,
                    MAX_DETAIL_BYTES,
                )))
            }
        }
        None => None,
    };

    let namespace = validate_namespace(Some(&raw.namespace))?;
    let agent_id = validate_agent_id(Some(&raw.agent_id))?;
    let timestamp = normalize_timestamp(&raw.timestamp)?;

    let id = {
        let trimmed = raw.id.trim();
        if trimmed.is_empty() {
            let mut hasher = Sha256::new();
            hasher.update(namespace.as_bytes());
            hasher.update(b"\x1f");
            hasher.update(timestamp.as_bytes());
            hasher.update(b"\x1f");
            hasher.update(agent_id.as_bytes());
            hasher.update(b"\x1f");
            hasher.update(summary.as_bytes());
            hasher.update(b"\x1f");
            hasher.update(fallback_idx.to_le_bytes());
            let hex_id = hex::encode(hasher.finalize());
            format!("ev-{}", &hex_id[..12])
        } else {
            if trimmed.chars().any(char::is_control) {
                bail!("episode event id must not contain control characters");
            }
            trimmed.to_string()
        }
    };

    let task_id = normalize_opt_str(raw.task_id.as_deref()).map(|s| crate::redact::redact(&s));
    let topic = normalize_opt_str(raw.topic.as_deref()).map(|s| crate::redact::redact(&s));

    let tags: Vec<String> = raw
        .tags
        .iter()
        .map(|t| crate::redact::redact(t.trim()))
        .filter(|t| !t.is_empty())
        .collect::<BTreeSet<_>>()
        .into_iter()
        .take(MAX_TAGS)
        .collect();

    let metadata: BTreeMap<String, String> = raw
        .metadata
        .iter()
        .filter(|(k, _)| !k.trim().is_empty())
        .map(|(k, v)| (crate::redact::redact(k.trim()), crate::redact::redact(v.trim())))
        .collect();

    Ok(EpisodeEvent {
        id,
        timestamp,
        agent_id,
        namespace,
        task_id,
        topic,
        kind: raw.kind,
        summary,
        detail,
        tags,
        metadata,
    })
}

fn sanitize_episode(mut ep: Episode) -> Result<Episode> {
    ep.namespace = validate_namespace(Some(&ep.namespace))?;
    if ep.events.is_empty() {
        bail!("episode must contain at least one event");
    }

    let mut clean_events = Vec::with_capacity(ep.events.len());
    for (idx, ev) in ep.events.iter().enumerate() {
        let mut clean = sanitize_event(ev, idx)?;
        // Enforce uniform episode namespace for strict scope isolation.
        clean.namespace = ep.namespace.clone();
        clean_events.push(clean);
    }
    clean_events.sort_by(compare_events_chronological);

    let event_ids: HashSet<&str> = clean_events.iter().map(|e| e.id.as_str()).collect();
    let causal_links: Vec<CausalLink> = ep
        .causal_links
        .into_iter()
        .filter(|link| {
            let cause = link.cause_event_id.trim();
            let effect = link.effect_event_id.trim();
            !cause.is_empty()
                && !effect.is_empty()
                && cause != effect
                && event_ids.contains(cause)
                && event_ids.contains(effect)
        })
        .map(|link| CausalLink {
            cause_event_id: link.cause_event_id.trim().to_string(),
            effect_event_id: link.effect_event_id.trim().to_string(),
            relation: sanitize_relation(&link.relation),
        })
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let started_at = clean_events
        .first()
        .map(|e| e.timestamp.clone())
        .unwrap_or_else(|| Utc::now().to_rfc3339());
    let ended_at = clean_events
        .last()
        .map(|e| e.timestamp.clone())
        .unwrap_or_else(|| started_at.clone());

    let agent_ids: Vec<String> = clean_events
        .iter()
        .map(|e| e.agent_id.clone())
        .chain(ep.agent_ids.iter().filter_map(|a| validate_agent_id(Some(a)).ok()))
        .collect::<BTreeSet<_>>()
        .into_iter()
        .collect();

    let id = {
        let trimmed = ep.id.trim();
        if trimmed.is_empty() {
            compute_deterministic_episode_id(&ep.namespace, &started_at, &clean_events)
        } else {
            if trimmed.chars().any(char::is_control) {
                bail!("episode id must not contain control characters");
            }
            trimmed.to_string()
        }
    };

    let topic = normalize_opt_str(ep.topic.as_deref()).map(|t| crate::redact::redact(&t));
    let task_id = normalize_opt_str(ep.task_id.as_deref()).map(|t| crate::redact::redact(&t));
    let title = if ep.title.trim().is_empty() {
        derive_episode_title(&clean_events, topic.as_deref())
    } else {
        truncate_chars(&crate::redact::redact(ep.title.trim()), 160)
    };
    let now_str = Utc::now().to_rfc3339();
    let created_at = if ep.created_at.trim().is_empty() {
        now_str.clone()
    } else {
        ep.created_at
    };

    ep.id = id;
    ep.title = title;
    ep.agent_ids = agent_ids;
    ep.task_id = task_id;
    ep.topic = topic;
    ep.started_at = started_at;
    ep.ended_at = ended_at;
    ep.events = clean_events;
    ep.causal_links = causal_links;
    ep.narrative = crate::redact::redact(ep.narrative.trim());
    ep.created_at = created_at;
    ep.updated_at = now_str;
    Ok(ep)
}

fn redact_episode_defensive(mut ep: Episode) -> Episode {
    ep.title = crate::redact::redact(&ep.title);
    ep.topic = ep.topic.as_deref().map(crate::redact::redact);
    ep.task_id = ep.task_id.as_deref().map(crate::redact::redact);
    ep.narrative = crate::redact::redact(&ep.narrative);
    for ev in &mut ep.events {
        ev.summary = crate::redact::redact(&ev.summary);
        ev.detail = ev.detail.as_deref().map(crate::redact::redact);
        ev.topic = ev.topic.as_deref().map(crate::redact::redact);
        ev.task_id = ev.task_id.as_deref().map(crate::redact::redact);
        ev.tags = ev.tags.iter().map(|t| crate::redact::redact(t)).collect();
        ev.metadata = ev
            .metadata
            .iter()
            .map(|(k, v)| (crate::redact::redact(k), crate::redact::redact(v)))
            .collect();
    }
    ep
}

fn sanitize_relation(raw: &str) -> String {
    let cleaned = crate::redact::redact(raw.trim());
    let normalized = cleaned.replace(['\r', '\n', '\t'], " ");
    let trimmed = normalized.trim();
    if trimmed.is_empty() {
        "led_to".to_string()
    } else {
        truncate_chars(trimmed, 48)
    }
}

fn validate_namespace(raw: Option<&str>) -> Result<String> {
    let value = raw.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_NAMESPACE);
    // Delegate exact scope-character validation via narrow_scopes(Some(value), None).
    let validated = crate::brain::tokens::narrow_scopes(Some(value), None)?
        .and_then(|mut v| v.pop())
        .unwrap_or_else(|| DEFAULT_NAMESPACE.to_string());
    Ok(validated)
}

fn validate_agent_id(raw: Option<&str>) -> Result<String> {
    let value = raw.map(str::trim).filter(|s| !s.is_empty()).unwrap_or(DEFAULT_AGENT);
    if value.chars().any(char::is_control) {
        bail!("agent_id must not contain control characters");
    }
    Ok(truncate_chars(&crate::redact::redact(value), 128))
}

fn normalize_opt_str(raw: Option<&str>) -> Option<String> {
    raw.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(ToString::to_string)
}

fn collapse_whitespace(s: &str) -> String {
    s.split_whitespace().collect::<Vec<_>>().join(" ")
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

fn normalize_timestamp(raw: &str) -> Result<String> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(Utc::now().to_rfc3339());
    }
    let dt = parse_timestamp(trimmed)
        .ok_or_else(|| anyhow!("invalid timestamp {trimmed:?}: expected RFC-3339 or YYYY-MM-DD"))?;
    Ok(dt.to_rfc3339())
}

fn parse_timestamp(raw: &str) -> Option<DateTime<Utc>> {
    let trimmed = raw.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Some(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let naive = date.and_hms_opt(0, 0, 0)?;
        return Some(Utc.from_utc_datetime(&naive));
    }
    None
}

fn parse_timestamp_bound(raw: &str, end_of_day: bool) -> Result<DateTime<Utc>> {
    let trimmed = raw.trim();
    if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
        return Ok(dt.with_timezone(&Utc));
    }
    if let Ok(date) = NaiveDate::parse_from_str(trimmed, "%Y-%m-%d") {
        let naive = if end_of_day {
            date.and_hms_opt(23, 59, 59)
        } else {
            date.and_hms_opt(0, 0, 0)
        }
        .ok_or_else(|| anyhow!("invalid date boundary {trimmed:?}"))?;
        return Ok(Utc.from_utc_datetime(&naive));
    }
    bail!("invalid timestamp {trimmed:?}: expected RFC-3339 or YYYY-MM-DD");
}

fn compare_events_chronological(a: &EpisodeEvent, b: &EpisodeEvent) -> Ordering {
    match (parse_timestamp(&a.timestamp), parse_timestamp(&b.timestamp)) {
        (Some(ta), Some(tb)) => ta.cmp(&tb).then_with(|| a.id.cmp(&b.id)),
        _ => a.timestamp.cmp(&b.timestamp).then_with(|| a.id.cmp(&b.id)),
    }
}

fn compare_episodes_newest_first(a: &Episode, b: &Episode) -> Ordering {
    let end_cmp = match (parse_timestamp(&b.ended_at), parse_timestamp(&a.ended_at)) {
        (Some(tb), Some(ta)) => tb.cmp(&ta),
        _ => b.ended_at.cmp(&a.ended_at),
    };
    end_cmp
        .then_with(|| match (parse_timestamp(&b.started_at), parse_timestamp(&a.started_at)) {
            (Some(tb), Some(ta)) => tb.cmp(&ta),
            _ => b.started_at.cmp(&a.started_at),
        })
        .then_with(|| a.id.cmp(&b.id))
}

fn upsert_episode_in_store(store: &mut EpisodeStoreFile, ep: Episode) {
    if let Some(existing) = store.episodes.iter_mut().find(|e| e.id == ep.id) {
        *existing = ep;
    } else {
        store.episodes.push(ep);
    }
    store.episodes.sort_by(compare_episodes_newest_first);
    if store.episodes.len() > MAX_STORED_EPISODES {
        store.episodes.truncate(MAX_STORED_EPISODES);
    }
}

fn load_store(paths: &StorePaths) -> Result<EpisodeStoreFile> {
    let path = episodes_path(paths);
    if !path.exists() {
        return Ok(EpisodeStoreFile::default());
    }
    let bytes = read_bounded_file(&path, MAX_EPISODES_FILE_BYTES)?;
    if bytes.iter().all(u8::is_ascii_whitespace) {
        return Ok(EpisodeStoreFile::default());
    }
    let store: EpisodeStoreFile = serde_json::from_slice(&bytes)
        .with_context(|| format!("failed to parse episodic store {}", path.display()))?;
    Ok(store)
}

fn save_store(paths: &StorePaths, store: &EpisodeStoreFile) -> Result<()> {
    paths.ensure_dirs()?;
    let path = episodes_path(paths);
    let json = serde_json::to_string_pretty(store)
        .context("failed to serialize episodic replay store")?;
    atomic_write(&path, json.as_bytes())
        .with_context(|| format!("failed to write episodic store {}", path.display()))
}

fn read_bounded_file(path: &Path, max_bytes: u64) -> Result<Vec<u8>> {
    let meta = std::fs::metadata(path)
        .with_context(|| format!("failed to inspect {}", path.display()))?;
    if !meta.is_file() {
        bail!("path is not a regular file: {}", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "episodic store {} exceeds maximum size of {} bytes",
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
            "episodic store {} exceeds maximum size of {} bytes",
            path.display(),
            max_bytes
        );
    }
    Ok(buf)
}

fn acquire_episodes_lock(paths: &StorePaths) -> Result<EpisodesWriteGuard> {
    let in_process = EPISODES_LOCK
        .get_or_init(|| Mutex::new(()))
        .lock()
        .unwrap_or_else(PoisonError::into_inner);
    paths.ensure_dirs()?;
    let lock_path = paths.brain.join(EPISODES_LOCK_FILE_NAME);
    let deadline = Instant::now() + StdDuration::from_millis(EPISODES_LOCK_TIMEOUT_MS);

    loop {
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&lock_path)
        {
            Ok(mut file) => {
                let _ = writeln!(file, "{}:{}", std::process::id(), Uuid::new_v4());
                return Ok(EpisodesWriteGuard {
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
                            >= StdDuration::from_secs(EPISODES_LOCK_STALE_SECS)
                        {
                            let _ = std::fs::remove_file(&lock_path);
                            continue;
                        }
                    }
                }
                if Instant::now() >= deadline {
                    bail!(
                        "timed out waiting for episodic store lock {}",
                        lock_path.display()
                    );
                }
                std::thread::sleep(StdDuration::from_millis(EPISODES_LOCK_RETRY_MS));
            }
            Err(err) => {
                return Err(err).with_context(|| {
                    format!("failed to acquire episodic store lock {}", lock_path.display())
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    fn make_event(
        id: &str,
        ts: &str,
        agent: &str,
        ns: &str,
        kind: EpisodeEventKind,
        summary: &str,
    ) -> EpisodeEvent {
        EpisodeEvent {
            id: id.to_string(),
            timestamp: ts.to_string(),
            agent_id: agent.to_string(),
            namespace: ns.to_string(),
            task_id: None,
            topic: None,
            kind,
            summary: summary.to_string(),
            detail: None,
            tags: Vec::new(),
            metadata: BTreeMap::new(),
        }
    }

    #[test]
    fn segments_events_deterministically_by_gap_agent_and_topic() {
        let mut e1 = make_event(
            "ev-1",
            "2026-06-01T10:00:00Z",
            "claude",
            "alpha",
            EpisodeEventKind::Error,
            "Database timeout on pool checkout",
        );
        e1.topic = Some("db-pool".into());

        let mut e2 = make_event(
            "ev-2",
            "2026-06-01T10:05:00Z",
            "claude",
            "alpha",
            EpisodeEventKind::Fix,
            "Raised pool limit and fixed connection leak",
        );
        e2.topic = Some("db-pool".into());

        // Large time gap (> 30 min) triggers TimeGap boundary.
        let mut e3 = make_event(
            "ev-3",
            "2026-06-01T12:00:00Z",
            "claude",
            "alpha",
            EpisodeEventKind::Decision,
            "Decided to adopt pure Rust SSR",
        );
        e3.topic = Some("ssr".into());

        // Different agent within 5 min triggers AgentBoundary.
        let e4 = make_event(
            "ev-4",
            "2026-06-01T12:04:00Z",
            "codex",
            "alpha",
            EpisodeEventKind::Milestone,
            "Shipped SSR router tests",
        );

        let links = vec![CausalLink::new("ev-1", "ev-2", "fixed_by")];
        let cfg = SegmentationConfig::default();

        let eps_run1 = segment_events_into_episodes(&[e3.clone(), e1.clone(), e4.clone(), e2.clone()], &links, &cfg).unwrap();
        let eps_run2 = segment_events_into_episodes(&[e1, e2, e3, e4], &links, &cfg).unwrap();

        assert_eq!(eps_run1.len(), 3);
        assert_eq!(eps_run1[0].id, eps_run2[0].id);
        assert_eq!(eps_run1[1].id, eps_run2[1].id);
        assert_eq!(eps_run1[2].id, eps_run2[2].id);
        assert_eq!(eps_run1[0].events.len(), 2);
        assert_eq!(eps_run1[0].causal_links.len(), 1);
        assert_eq!(eps_run1[1].boundary_reason, Some(BoundaryReason::TimeGap));
        assert_eq!(eps_run1[2].boundary_reason, Some(BoundaryReason::AgentBoundary));
    }

    #[test]
    fn bilingual_keyframe_scoring_elevates_thai_and_english_salient_events() {
        let events = vec![
            make_event(
                "ev-chatter",
                "2026-06-01T09:00:00Z",
                "claude",
                "prod",
                EpisodeEventKind::Observation,
                "Checked directory listing",
            ),
            make_event(
                "ev-th-root",
                "2026-06-01T09:02:00Z",
                "claude",
                "prod",
                EpisodeEventKind::Error,
                "พบสาเหตุหลักของระบบล่มและข้อผิดพลาดในคิวงาน",
            ),
            make_event(
                "ev-en-fix",
                "2026-06-01T09:05:00Z",
                "claude",
                "prod",
                EpisodeEventKind::Fix,
                "Patched worker deadlock and verified benchmark regression fixed",
            ),
        ];
        let links = vec![CausalLink::new("ev-th-root", "ev-en-fix", "fixed_by")];
        let eps = segment_events_into_episodes(&events, &links, &SegmentationConfig::default()).unwrap();
        let keyframes = extract_salient_keyframes(&eps[0], 3);

        assert_eq!(keyframes.len(), 3);
        assert_ne!(keyframes[0].event_id, "ev-chatter");
        assert_eq!(keyframes[2].event_id, "ev-chatter");
        let th_kf = keyframes.iter().find(|k| k.event_id == "ev-th-root").unwrap();
        assert!(th_kf.reasons.iter().any(|r| r.starts_with("keyword_th:")));
        assert!(th_kf.score > keyframes[2].score);
    }

    #[test]
    fn compresses_narrative_within_bound_preserving_causal_chain_and_ids() {
        let events = vec![
            make_event(
                "ev-cause",
                "2026-06-01T08:00:00Z",
                "claude",
                "core",
                EpisodeEventKind::Error,
                "Memory leak root cause identified in cache table with unbounded growth",
            ),
            make_event(
                "ev-act",
                "2026-06-01T08:05:00Z",
                "claude",
                "core",
                EpisodeEventKind::Action,
                "Implemented bounded LRU ring buffer eviction policy with atomic writes",
            ),
            make_event(
                "ev-out",
                "2026-06-01T08:10:00Z",
                "claude",
                "core",
                EpisodeEventKind::Outcome,
                "Verified heap usage stabilized and all integration benchmarks passed",
            ),
        ];
        let links = vec![
            CausalLink::new("ev-cause", "ev-act", "triggered"),
            CausalLink::new("ev-act", "ev-out", "resolved"),
        ];
        let eps = segment_events_into_episodes(&events, &links, &SegmentationConfig::default()).unwrap();
        let compressed = compress_episode_narrative(&eps[0], 260);

        assert!(compressed.text.chars().count() <= 260);
        assert!(compressed.text.contains("[ev-cause]"));
        assert!(compressed.text.contains("[ev-act]"));
        assert!(compressed.text.contains("[ev-out]"));
        assert_eq!(
            compressed.preserved_event_ids,
            vec!["ev-cause", "ev-act", "ev-out"]
        );
        assert_eq!(compressed.preserved_causal_chains.len(), 1);
    }

    #[test]
    fn scoped_replay_is_fail_closed_and_redacts_secrets() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret_event = make_event(
            "ev-sec",
            "2026-06-01T10:00:00Z",
            "claude",
            "alpha",
            EpisodeEventKind::Decision,
            concat!("Rotated key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456 on prod"),
        );
        let beta_event = make_event(
            "ev-beta",
            "2026-06-01T10:01:00Z",
            "codex",
            "beta",
            EpisodeEventKind::Milestone,
            "Beta private milestone",
        );

        ingest_events_as_episodes(
            &paths,
            &[secret_event, beta_event],
            &[],
            &SegmentationConfig::default(),
        )
        .unwrap();

        let alpha_scope = vec!["alpha".to_string()];
        let resp = replay_episodes_scoped(
            &paths,
            &EpisodicReplayQuery::default(),
            Some(&alpha_scope),
        )
        .unwrap();
        assert_eq!(resp.total_matched, 1);
        assert_eq!(resp.items[0].episode.namespace, "alpha");
        assert!(!resp.items[0].episode.events[0].summary.contains("sk-proj-"));
        assert!(resp.items[0].episode.events[0].summary.contains("[REDACTED]"));

        // Requesting forbidden scope fails closed.
        let forbidden = replay_episodes_scoped(
            &paths,
            &EpisodicReplayQuery {
                namespace: Some("beta".into()),
                ..Default::default()
            },
            Some(&alpha_scope),
        );
        assert!(forbidden.is_err());

        // Empty allowlist fails closed.
        let empty = replay_episodes_scoped(&paths, &EpisodicReplayQuery::default(), Some(&[]));
        assert!(empty.is_err());
    }
}
