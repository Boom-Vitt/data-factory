//! Persistent Second Brain Explicit Memory Vault (`<store>/brain/memories.jsonl`).
//!
//! Stores user- and agent-authored explicit memories with secret redaction,
//! SHA-256 content-hash deduplication per namespace, TTL expiry, pinning,
//! supersede metadata, and UTF-8-safe Thai + English recall ranking.

use super::types::{MemoryItem, MemoryKind, MemoryRecallHit, RecallQuery, RememberRequest};
use crate::collect::{read_bounded_line, BoundedLineRead, MAX_JSONL_LINE_BYTES};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Duration, Utc};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::File;
use std::io::BufReader;
use std::path::PathBuf;
use uuid::Uuid;

/// Per-namespace summary statistics for the explicit Second Brain memory vault.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct MemoryNamespaceStats {
    pub namespace: String,
    pub total: usize,
    pub active: usize,
    pub pinned: usize,
    pub superseded: usize,
    pub expired: usize,
    pub by_kind: BTreeMap<String, usize>,
}

/// A pair of active memories within the same namespace flagged as near-duplicates
/// or potential contradictions.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MemoryConflict {
    pub id_a: String,
    pub id_b: String,
    pub namespace: String,
    pub similarity: f64,
    pub reason: String,
}

/// Request payload for in-place partial updates to an existing memory item.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct UpdateMemoryRequest {
    pub content: Option<String>,
    pub title: Option<String>,
    pub kind: Option<MemoryKind>,
    pub namespace: Option<String>,
    pub tags: Option<Vec<String>>,
    pub importance: Option<f32>,
    pub pinned: Option<bool>,
}

const DEFAULT_NAMESPACE: &str = "default";
const DEFAULT_SOURCE_AGENT: &str = "user";
const DEFAULT_IMPORTANCE: f32 = 0.7;
const DERIVED_TITLE_MAX_CHARS: usize = 80;
const MAX_MEMORY_CONTENT_BYTES: usize = 64 * 1024;
const MAX_TAGS_PER_MEMORY: usize = 64;
const MAX_TAG_CHARS: usize = 128;
const MAX_NAMESPACE_CHARS: usize = 128;
pub(crate) const MAX_REMEMBER_BATCH_SIZE: usize = 500;
/// Maximum explicit memory TTL in days (10 years), preventing `chrono` date overflow panics.
pub const MAX_TTL_DAYS: u32 = 3_650;
const RECENCY_HALF_LIFE_DAYS: f64 = 30.0;
const THAI_NGRAM_MIN_OVERLAP: f64 = 0.35;
const IGNORABLE_ZW_CHARS: [char; 4] = ['\u{200B}', '\u{200C}', '\u{200D}', '\u{FEFF}'];
const CONFLICT_MIN_THRESHOLD: f64 = 0.25;
const CONFLICT_MAX_THRESHOLD: f64 = 0.99;
const CONFLICT_DEFAULT_THRESHOLD: f64 = 0.5;
const CONFLICT_MAX_PAIRS: usize = 50;

const EN_NEGATION_PHRASES: [&str; 12] = [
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
];

const EN_NEGATION_TOKENS: [&str; 10] = [
    "never",
    "instead",
    "avoid",
    "dont",
    "cannot",
    "deprecated",
    "forbid",
    "forbidden",
    "prohibit",
    "disable",
];

const TH_NEGATION_CUES: [&str; 10] = [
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
];

const MEMORY_KIND_EXPORT_ORDER: [MemoryKind; 8] = [
    MemoryKind::Decision,
    MemoryKind::Preference,
    MemoryKind::ProjectFact,
    MemoryKind::Procedural,
    MemoryKind::BugFix,
    MemoryKind::Semantic,
    MemoryKind::Episodic,
    MemoryKind::Bookmark,
];

/// Canonical JSONL storage path for explicit Second Brain memories.
pub fn memories_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join("memories.jsonl")
}

/// Load all persisted explicit memories from `<store>/brain/memories.jsonl`.
/// Returns an empty list if the vault file does not yet exist.
/// Corrupted, truncated, oversized, or non-UTF-8 JSONL lines are skipped safely
/// so valid records are never lost.
pub fn load_all_memories(paths: &StorePaths) -> Result<Vec<MemoryItem>> {
    let path = memories_file(paths);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open memories vault {}", path.display()));
        }
    };

    let mut reader = BufReader::new(file);
    let mut items = Vec::new();
    let mut buf = Vec::new();
    loop {
        match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES)
            .with_context(|| format!("failed to read {}", path.display()))?
        {
            BoundedLineRead::Eof => break,
            BoundedLineRead::TooLong => continue,
            BoundedLineRead::Line => {
                let Ok(line) = std::str::from_utf8(&buf) else {
                    continue;
                };
                let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(item) = serde_json::from_str::<MemoryItem>(trimmed) {
                    items.push(item);
                }
            }
        }
    }
    Ok(items)
}

/// Persist an explicit memory into the vault with secret redaction, SHA-256
/// deduplication within the same namespace, optional TTL expiry, and atomic write.
pub fn remember(paths: &StorePaths, req: RememberRequest) -> Result<MemoryItem> {
    validate_remember_request(&req)?;

    let mut items = load_all_memories(paths)?;
    let idx = apply_remember_request(&mut items, req, Utc::now())?;
    save_all_memories(paths, &items)?;
    Ok(items[idx].clone())
}

/// Atomically ingest a batch of explicit memories in a single disk write.
///
/// Validates all requests up front and deduplicates both against existing vault
/// records and earlier entries in the same batch before writing once atomically.
/// If any request fails validation, nothing in the batch is written to disk.
pub fn remember_many(paths: &StorePaths, reqs: Vec<RememberRequest>) -> Result<Vec<MemoryItem>> {
    if reqs.is_empty() {
        return Ok(Vec::new());
    }
    if reqs.len() > MAX_REMEMBER_BATCH_SIZE {
        bail!(
            "remember_many batch size {} exceeds maximum of {MAX_REMEMBER_BATCH_SIZE}",
            reqs.len()
        );
    }
    for (idx, req) in reqs.iter().enumerate() {
        validate_remember_request(req)
            .with_context(|| format!("invalid memory request at batch index {idx}"))?;
    }

    let mut items = load_all_memories(paths)?;
    let now = Utc::now();
    let mut result_indices = Vec::with_capacity(reqs.len());

    for req in reqs {
        let idx = apply_remember_request(&mut items, req, now)?;
        result_indices.push(idx);
    }

    save_all_memories(paths, &items)?;
    Ok(result_indices
        .into_iter()
        .map(|idx| items[idx].clone())
        .collect())
}

fn validate_remember_request(req: &RememberRequest) -> Result<()> {
    validate_content(&req.content)?;
    validate_namespace(req.namespace.as_deref())?;
    validate_and_normalize_tags(&req.tags)?;
    if let Some(days) = req.ttl_days {
        if days > MAX_TTL_DAYS {
            bail!("ttl_days must be at most {MAX_TTL_DAYS}, got {days}");
        }
    }
    Ok(())
}

fn apply_remember_request(
    items: &mut Vec<MemoryItem>,
    req: RememberRequest,
    now: DateTime<Utc>,
) -> Result<usize> {
    let raw_content = validate_content(&req.content)?;

    let content = crate::redact::redact(raw_content);
    let explicit_title = req
        .title
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let namespace = validate_namespace(req.namespace.as_deref())?;
    let tags = validate_and_normalize_tags(&req.tags)?;
    let explicit_source_agent = req
        .source_agent
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let source_ref = req
        .source_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let supersedes = req
        .supersedes
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(crate::redact::redact);
    let importance_opt = req.importance.map(sanitize_importance);
    let redacted_metadata: BTreeMap<String, String> = req
        .metadata
        .into_iter()
        .map(|(k, v)| (crate::redact::redact(&k), crate::redact::redact(&v)))
        .collect();

    let now_str = now.to_rfc3339();
    let expires_at = match req.ttl_days {
        Some(days) => {
            if days > MAX_TTL_DAYS {
                bail!("ttl_days must be at most {MAX_TTL_DAYS}, got {days}");
            }
            let dt = Duration::try_days(i64::from(days))
                .and_then(|d| now.checked_add_signed(d))
                .ok_or_else(|| anyhow::anyhow!("ttl_days {days} overflows timestamp range"))?;
            Some(dt.to_rfc3339())
        }
        None => None,
    };
    let content_hash = sha256_hex(&content);

    if let Some((idx, existing)) = items.iter_mut().enumerate().find(|(_, item)| {
        item.namespace.eq_ignore_ascii_case(&namespace) && item.content_hash == content_hash
    }) {
        existing.updated_at = now_str;
        if let Some(title) = explicit_title {
            existing.title = title;
        }
        if let Some(kind) = req.kind {
            existing.kind = kind;
        }
        merge_tags(&mut existing.tags, &tags);
        if let Some(importance) = importance_opt {
            existing.importance = importance;
        }
        if req.pinned {
            existing.pinned = true;
        }
        if let Some(sup) = supersedes {
            existing.supersedes = Some(sup);
        }
        if let Some(exp) = expires_at {
            existing.expires_at = Some(exp);
        }
        if let Some(agent) = explicit_source_agent {
            existing.source_agent = agent;
        }
        if let Some(sref) = source_ref {
            existing.source_ref = Some(sref);
        }
        existing.metadata.extend(redacted_metadata);

        return Ok(idx);
    }

    let short_uuid: String = Uuid::new_v4().simple().to_string().chars().take(12).collect();
    let title = explicit_title.unwrap_or_else(|| derive_title(&content));
    let item = MemoryItem {
        id: format!("mem-{short_uuid}"),
        content,
        title,
        kind: req.kind.unwrap_or_default(),
        namespace,
        tags,
        source_agent: explicit_source_agent.unwrap_or_else(|| DEFAULT_SOURCE_AGENT.to_string()),
        source_ref,
        importance: importance_opt.unwrap_or(DEFAULT_IMPORTANCE),
        pinned: req.pinned,
        created_at: now_str.clone(),
        updated_at: now_str,
        last_accessed_at: None,
        access_count: 0,
        expires_at,
        supersedes,
        content_hash,
        metadata: redacted_metadata,
    };

    items.push(item);
    Ok(items.len() - 1)
}

/// Recall memories matching `query` with metadata filters, Thai+English lexical
/// scoring, importance & pinned boosts, and 30-day half-life recency decay
/// (pinned memories never decay). Updates `access_count` and `last_accessed_at`
/// for returned hits when persistence succeeds cleanly.
pub fn recall(paths: &StorePaths, query: &RecallQuery) -> Result<Vec<MemoryRecallHit>> {
    let items = load_all_memories(paths)?;
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let now = Utc::now();
    let now_str = now.to_rfc3339();
    let ns_filter = query
        .namespace
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let agent_filter = query
        .source_agent
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());
    let required_tags = normalize_tags(&query.tags);

    let normalized_query = normalize_for_match(&query.query);
    let query_phrase = normalized_query.trim();
    let query_tokens = unique_tokens(query_phrase);
    let has_text_query = !query_tokens.is_empty();
    let superseded_ids = collect_superseded_ids(&items);

    let mut scored: Vec<(usize, f64, Vec<String>)> = Vec::new();

    for (idx, item) in items.iter().enumerate() {
        if !query.include_expired && is_expired(item, now) {
            continue;
        }
        if superseded_ids.contains(item.id.as_str()) {
            continue;
        }
        if ns_filter.is_some_and(|ns| !item.namespace.eq_ignore_ascii_case(ns)) {
            continue;
        }
        if query.kind.is_some_and(|kind| item.kind != kind) {
            continue;
        }
        if agent_filter.is_some_and(|agent| !item.source_agent.eq_ignore_ascii_case(agent)) {
            continue;
        }
        if query.pinned_only && !item.pinned {
            continue;
        }
        if !required_tags.is_empty()
            && !required_tags
                .iter()
                .all(|req_tag| item.tags.iter().any(|t| t.eq_ignore_ascii_case(req_tag)))
        {
            continue;
        }

        let importance = f64::from(sanitize_importance(item.importance));
        let decay_multiplier = recency_decay_multiplier(item, now);
        let pinned_bonus = if item.pinned { 2.0 } else { 0.0 };

        if !has_text_query {
            let score = (1.0 + importance) * decay_multiplier + pinned_bonus;
            scored.push((idx, score, Vec::new()));
            continue;
        }

        let (lexical, matched_terms) = score_lexical(item, query_phrase, &query_tokens);
        if lexical <= 0.0 {
            continue;
        }

        let importance_multiplier = 0.7 + 0.6 * importance;
        let score = lexical * decay_multiplier * importance_multiplier + pinned_bonus;
        scored.push((idx, score, matched_terms));
    }

    if scored.is_empty() {
        return Ok(Vec::new());
    }

    scored.sort_by(|a, b| {
        b.1.total_cmp(&a.1)
            .then_with(|| items[b.0].updated_at.cmp(&items[a.0].updated_at))
            .then_with(|| items[a.0].id.cmp(&items[b.0].id))
    });
    scored.truncate(query.top_k.max(1));

    let mut updated_items = items.clone();
    for &(idx, _, _) in &scored {
        updated_items[idx].access_count = updated_items[idx].access_count.saturating_add(1);
        updated_items[idx].last_accessed_at = Some(now_str.clone());
    }

    let final_items = if save_all_memories(paths, &updated_items).is_ok() {
        updated_items
    } else {
        items
    };

    let hits = scored
        .into_iter()
        .map(|(idx, score, matched_terms)| MemoryRecallHit {
            item: final_items[idx].clone(),
            score,
            matched_terms,
        })
        .collect();
    Ok(hits)
}

/// Remove a memory by ID. Returns `Ok(true)` if an item was deleted.
pub fn forget(paths: &StorePaths, id: &str) -> Result<bool> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(false);
    }
    let mut items = load_all_memories(paths)?;
    let before = items.len();
    items.retain(|item| item.id != target);
    if items.len() == before {
        return Ok(false);
    }
    save_all_memories(paths, &items)?;
    Ok(true)
}

/// Update the pinned flag of a memory by ID, returning the updated item if found.
pub fn set_pinned(paths: &StorePaths, id: &str, pinned: bool) -> Result<Option<MemoryItem>> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let mut items = load_all_memories(paths)?;
    let Some(item) = items.iter_mut().find(|item| item.id == target) else {
        return Ok(None);
    };
    item.pinned = pinned;
    item.updated_at = Utc::now().to_rfc3339();
    let updated = item.clone();
    save_all_memories(paths, &items)?;
    Ok(Some(updated))
}

/// Update fields of an existing memory in place by ID, returning the updated item if found.
///
/// Validates non-empty content when provided, redacts secrets in content and title,
/// recalculates `content_hash`, clamps `importance` to `[0.0, 1.0]`, updates `updated_at`,
/// and atomically persists `memories.jsonl`.
pub fn update_memory(
    paths: &StorePaths,
    id: &str,
    patch: UpdateMemoryRequest,
) -> Result<Option<MemoryItem>> {
    let target = id.trim();
    if target.is_empty() {
        return Ok(None);
    }
    let mut items = load_all_memories(paths)?;
    let Some(item) = items.iter_mut().find(|item| item.id == target) else {
        return Ok(None);
    };

    let new_content = patch
        .content
        .as_deref()
        .map(|raw| validate_content(raw).map(crate::redact::redact))
        .transpose()?;
    let new_namespace = patch
        .namespace
        .as_deref()
        .map(|raw| validate_namespace(Some(raw)))
        .transpose()?;
    let new_tags = patch
        .tags
        .as_deref()
        .map(validate_and_normalize_tags)
        .transpose()?;

    if let Some(redacted) = new_content {
        item.content_hash = sha256_hex(&redacted);
        item.content = redacted;
    }
    if let Some(raw_title) = patch.title {
        let trimmed = raw_title.trim();
        item.title = if trimmed.is_empty() {
            derive_title(&item.content)
        } else {
            crate::redact::redact(trimmed)
        };
    }
    if let Some(kind) = patch.kind {
        item.kind = kind;
    }
    if let Some(ns) = new_namespace {
        item.namespace = ns;
    }
    if let Some(tags) = new_tags {
        item.tags = tags;
    }
    if let Some(importance) = patch.importance {
        item.importance = sanitize_importance(importance);
    }
    if let Some(pinned) = patch.pinned {
        item.pinned = pinned;
    }

    item.updated_at = Utc::now().to_rfc3339();
    let updated = item.clone();
    save_all_memories(paths, &items)?;
    Ok(Some(updated))
}

/// List memories optionally filtered by namespace and expiry status,
/// ordered by pinned first, then most recently updated.
pub fn list_memories(
    paths: &StorePaths,
    namespace: Option<&str>,
    include_expired: bool,
) -> Result<Vec<MemoryItem>> {
    let items = load_all_memories(paths)?;
    let now = Utc::now();
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());

    let mut filtered: Vec<MemoryItem> = items
        .into_iter()
        .filter(|item| {
            if !include_expired && is_expired(item, now) {
                return false;
            }
            if let Some(ns) = ns_filter {
                item.namespace.eq_ignore_ascii_case(ns)
            } else {
                true
            }
        })
        .collect();

    sort_memory_list(&mut filtered);
    Ok(filtered)
}

/// List currently active memories (excluding expired and superseded items),
/// optionally filtered by namespace, ordered by pinned first, then most recently updated.
pub fn list_active_memories(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<Vec<MemoryItem>> {
    let items = load_all_memories(paths)?;
    let now = Utc::now();
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());
    let superseded_ids = collect_superseded_ids(&items);

    let mut filtered: Vec<MemoryItem> = items
        .into_iter()
        .filter(|item| {
            if is_expired(item, now) || superseded_ids.contains(item.id.as_str()) {
                return false;
            }
            if let Some(ns) = ns_filter {
                item.namespace.eq_ignore_ascii_case(ns)
            } else {
                true
            }
        })
        .collect();

    sort_memory_list(&mut filtered);
    Ok(filtered)
}

/// Walk the `supersedes` chain starting from `id` (newest to oldest).
/// Tracks visited IDs in a `HashSet` so malformed or cyclic chains always terminate.
pub fn memory_history(paths: &StorePaths, id: &str) -> Result<Vec<MemoryItem>> {
    let start = id.trim();
    if start.is_empty() {
        return Ok(Vec::new());
    }

    let items = load_all_memories(paths)?;
    let by_id: HashMap<&str, &MemoryItem> =
        items.iter().map(|item| (item.id.as_str(), item)).collect();

    let mut history = Vec::new();
    let mut visited: HashSet<&str> = HashSet::new();
    let mut current = Some(start);

    while let Some(curr_id) = current {
        if !visited.insert(curr_id) {
            break;
        }
        let Some(item) = by_id.get(curr_id).copied() else {
            break;
        };
        history.push(item.clone());
        current = item
            .supersedes
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty());
    }

    Ok(history)
}

/// Compute per-namespace memory counts (`total`, `active`, `pinned`, `superseded`,
/// `expired`, and breakdown `by_kind`), sorted alphabetically by namespace.
pub fn memory_stats(paths: &StorePaths) -> Result<Vec<MemoryNamespaceStats>> {
    let items = load_all_memories(paths)?;
    if items.is_empty() {
        return Ok(Vec::new());
    }

    let now = Utc::now();
    let superseded_ids = collect_superseded_ids(&items);
    let mut by_ns: BTreeMap<String, MemoryNamespaceStats> = BTreeMap::new();

    for item in &items {
        let ns = normalize_namespace(Some(&item.namespace));
        let entry = by_ns.entry(ns).or_insert_with_key(|key| MemoryNamespaceStats {
            namespace: key.clone(),
            ..Default::default()
        });

        let expired = is_expired(item, now);
        let superseded = superseded_ids.contains(item.id.as_str());

        entry.total += 1;
        if expired {
            entry.expired += 1;
        }
        if superseded {
            entry.superseded += 1;
        }
        if !expired && !superseded {
            entry.active += 1;
        }
        if item.pinned {
            entry.pinned += 1;
        }
        *entry
            .by_kind
            .entry(item.kind.as_str().to_string())
            .or_insert(0) += 1;
    }

    Ok(by_ns.into_values().collect())
}

/// Return a sorted list of distinct namespaces present in the memory vault.
pub fn list_namespaces(paths: &StorePaths) -> Result<Vec<String>> {
    let items = load_all_memories(paths)?;
    let mut namespaces = BTreeSet::new();
    for item in items {
        let trimmed = item.namespace.trim();
        if !trimmed.is_empty() {
            namespaces.insert(trimmed.to_string());
        }
    }
    Ok(namespaces.into_iter().collect())
}

/// Aggregate normalized (trimmed, lowercased) tags across all active
/// (non-expired, non-superseded) memories, optionally filtered by namespace.
/// Returns `(tag, count)` pairs sorted by count descending, then tag ascending.
pub fn list_tags_with_counts(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<Vec<(String, usize)>> {
    let active = list_active_memories(paths, namespace)?;
    let mut counts: HashMap<String, usize> = HashMap::new();

    for item in active {
        let mut seen: HashSet<String> = HashSet::new();
        for raw in item.tags {
            let tag = raw.trim().to_lowercase();
            if !tag.is_empty() {
                seen.insert(tag);
            }
        }
        for tag in seen {
            *counts.entry(tag).or_insert(0) += 1;
        }
    }

    let mut ranked: Vec<(String, usize)> = counts.into_iter().collect();
    ranked.sort_by(|(tag_a, count_a), (tag_b, count_b)| {
        count_b.cmp(count_a).then_with(|| tag_a.cmp(tag_b))
    });
    Ok(ranked)
}

/// Detect near-duplicate and potentially contradictory active (non-expired,
/// non-superseded) memories within the same namespace using Thai+English token
/// Jaccard similarity. Identical content hashes are skipped. Flags pairs with
/// similarity `>= threshold.clamp(0.25, 0.99)`, highlighting higher-priority
/// contradictions when both items are `Decision` or `Preference` with negation
/// vs positive cues. Results are sorted descending by similarity and capped at 50.
pub fn find_potential_conflicts(
    paths: &StorePaths,
    namespace: Option<&str>,
    threshold: f64,
) -> Result<Vec<MemoryConflict>> {
    let active = list_active_memories(paths, namespace)?;
    if active.len() < 2 {
        return Ok(Vec::new());
    }

    let min_similarity = if threshold.is_nan() {
        CONFLICT_DEFAULT_THRESHOLD
    } else {
        threshold.clamp(CONFLICT_MIN_THRESHOLD, CONFLICT_MAX_THRESHOLD)
    };

    let mut by_namespace: BTreeMap<String, Vec<usize>> = BTreeMap::new();
    for (idx, item) in active.iter().enumerate() {
        let key = normalize_namespace(Some(&item.namespace)).to_ascii_lowercase();
        by_namespace.entry(key).or_default().push(idx);
    }

    let prepared: Vec<(HashSet<String>, bool)> = active
        .iter()
        .map(|item| {
            let norm = combined_normalized_text(item);
            let tokens = similarity_token_set(&norm);
            let negated = has_negation_cue(&norm);
            (tokens, negated)
        })
        .collect();

    let mut ranked: Vec<(MemoryConflict, bool)> = Vec::new();

    for indices in by_namespace.values() {
        if indices.len() < 2 {
            continue;
        }
        for (pos_a, &idx_a) in indices.iter().enumerate() {
            let item_a = &active[idx_a];
            let (tokens_a, neg_a) = &prepared[idx_a];
            if tokens_a.is_empty() {
                continue;
            }

            for &idx_b in &indices[(pos_a + 1)..] {
                let item_b = &active[idx_b];
                if !item_a.content_hash.is_empty() && item_a.content_hash == item_b.content_hash {
                    continue;
                }
                let (tokens_b, neg_b) = &prepared[idx_b];
                if tokens_b.is_empty() {
                    continue;
                }

                let similarity = jaccard_similarity(tokens_a, tokens_b);
                if similarity < min_similarity {
                    continue;
                }

                let polarity_conflict = *neg_a != *neg_b;
                let both_policy = is_policy_kind(item_a.kind) && is_policy_kind(item_b.kind);
                let high_priority = both_policy && polarity_conflict;

                let reason = build_conflict_reason(
                    item_a.kind,
                    item_b.kind,
                    similarity,
                    polarity_conflict,
                    high_priority,
                );

                ranked.push((
                    MemoryConflict {
                        id_a: item_a.id.clone(),
                        id_b: item_b.id.clone(),
                        namespace: normalize_namespace(Some(&item_a.namespace)),
                        similarity,
                        reason,
                    },
                    high_priority,
                ));
            }
        }
    }

    ranked.sort_by(|(a, prio_a), (b, prio_b)| {
        b.similarity
            .total_cmp(&a.similarity)
            .then_with(|| prio_b.cmp(prio_a))
            .then_with(|| a.namespace.cmp(&b.namespace))
            .then_with(|| a.id_a.cmp(&b.id_a))
            .then_with(|| a.id_b.cmp(&b.id_b))
    });
    ranked.truncate(CONFLICT_MAX_PAIRS);

    Ok(ranked.into_iter().map(|(conflict, _)| conflict).collect())
}

/// Export active (non-expired, non-superseded) memories grouped by namespace and
/// `MemoryKind` (pinned first) into clean YAML-frontmatter Markdown suitable for
/// Obsidian vaults or `AGENTS.md` / `MEMORY.md` handoffs.
pub fn export_memories_markdown(
    paths: &StorePaths,
    namespace: Option<&str>,
) -> Result<String> {
    let active = list_active_memories(paths, namespace)?;
    let ns_filter = namespace.map(str::trim).filter(|s| !s.is_empty());
    let exported_at = Utc::now().to_rfc3339();

    let mut by_namespace: BTreeMap<String, Vec<MemoryItem>> = BTreeMap::new();
    for item in active {
        let ns = normalize_namespace(Some(&item.namespace));
        by_namespace.entry(ns).or_default().push(item);
    }

    let total_active: usize = by_namespace.values().map(Vec::len).sum();
    let namespace_names: Vec<&str> = by_namespace.keys().map(String::as_str).collect();

    let mut out = String::new();
    let _ = writeln!(out, "---");
    let _ = writeln!(out, "title: \"Second Brain Memory Export\"");
    let _ = writeln!(out, "exported_at: {}", yaml_quote(&exported_at));
    let _ = writeln!(
        out,
        "namespace_filter: {}",
        yaml_quote(ns_filter.unwrap_or("all"))
    );
    if namespace_names.is_empty() {
        let _ = writeln!(out, "namespaces: []");
    } else {
        let _ = writeln!(out, "namespaces:");
        for ns in &namespace_names {
            let _ = writeln!(out, "  - {}", yaml_quote(ns));
        }
    }
    let _ = writeln!(out, "total_active: {total_active}");
    let _ = writeln!(out, "tags:");
    let _ = writeln!(out, "  - second-brain");
    let _ = writeln!(out, "  - memory-export");
    let _ = writeln!(out, "---");
    let _ = writeln!(out);
    let _ = writeln!(out, "# Second Brain Memory Vault");
    let _ = writeln!(out);

    if total_active == 0 {
        let _ = writeln!(out, "_No active memories found._");
        return Ok(out);
    }

    let mem_noun = if total_active == 1 {
        "memory"
    } else {
        "memories"
    };
    let ns_noun = if namespace_names.len() == 1 {
        "namespace"
    } else {
        "namespaces"
    };
    let _ = writeln!(
        out,
        "> Exported {total_active} active {mem_noun} across {} {ns_noun}.",
        namespace_names.len()
    );

    for (ns, items) in by_namespace {
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "## Namespace: {}",
            md_inline_code(&crate::redact::redact(&ns))
        );

        for kind in MEMORY_KIND_EXPORT_ORDER {
            let mut kind_items: Vec<&MemoryItem> =
                items.iter().filter(|item| item.kind == kind).collect();
            if kind_items.is_empty() {
                continue;
            }
            kind_items.sort_by(|a, b| {
                b.pinned
                    .cmp(&a.pinned)
                    .then_with(|| b.updated_at.cmp(&a.updated_at))
                    .then_with(|| a.id.cmp(&b.id))
            });

            let _ = writeln!(out);
            let _ = writeln!(
                out,
                "### {} (`{}`)",
                memory_kind_heading(kind),
                kind.as_str()
            );

            for item in kind_items {
                let raw_title = item.title.trim();
                let title_source = if raw_title.is_empty() {
                    derive_title(&item.content)
                } else {
                    raw_title.to_string()
                };
                let title = sanitize_markdown_heading(&crate::redact::redact(&title_source));
                let pin_prefix = if item.pinned { "[PINNED] " } else { "" };

                let _ = writeln!(out);
                let _ = writeln!(out, "#### {pin_prefix}{title}");

                let source_agent = if item.source_agent.trim().is_empty() {
                    DEFAULT_SOURCE_AGENT
                } else {
                    item.source_agent.trim()
                };
                let updated = if item.updated_at.trim().is_empty() {
                    item.created_at.trim()
                } else {
                    item.updated_at.trim()
                };
                let _ = write!(
                    out,
                    "- **ID**: {} | **Importance**: `{:.2}` | **Source**: {}",
                    md_inline_code(&item.id),
                    sanitize_importance(item.importance),
                    md_inline_code(&crate::redact::redact(source_agent))
                );
                if !updated.is_empty() {
                    let _ = write!(out, " | **Updated**: {}", md_inline_code(updated));
                }
                if let Some(sup) = item
                    .supersedes
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let _ = write!(
                        out,
                        " | **Supersedes**: {}",
                        md_inline_code(&crate::redact::redact(sup))
                    );
                }
                let _ = writeln!(out);

                if !item.tags.is_empty() {
                    let formatted_tags: Vec<String> = item
                        .tags
                        .iter()
                        .map(String::as_str)
                        .map(format_obsidian_tag)
                        .filter(|t| !t.is_empty())
                        .collect();
                    if !formatted_tags.is_empty() {
                        let _ = writeln!(out, "- **Tags**: {}", formatted_tags.join(" "));
                    }
                }

                if let Some(sref) = item
                    .source_ref
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    let _ = writeln!(
                        out,
                        "- **Source Ref**: {}",
                        md_inline_code(&crate::redact::redact(sref))
                    );
                }

                let _ = writeln!(out);
                let _ = writeln!(out, "{}", sanitize_markdown_body(&item.content));
            }
        }
    }

    Ok(out)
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

fn has_negation_cue(norm: &str) -> bool {
    let text: Cow<'_, str> = if norm.contains('\u{2019}') {
        Cow::Owned(norm.replace('\u{2019}', "'"))
    } else {
        Cow::Borrowed(norm)
    };
    if TH_NEGATION_CUES.iter().any(|cue| text.contains(cue)) {
        return true;
    }
    if EN_NEGATION_PHRASES
        .iter()
        .any(|phrase| contains_word_bounded_phrase(&text, phrase))
    {
        return true;
    }
    tokenize_normalized(&text)
        .iter()
        .any(|tok| EN_NEGATION_TOKENS.contains(&tok.as_str()))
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

fn is_policy_kind(kind: MemoryKind) -> bool {
    matches!(kind, MemoryKind::Decision | MemoryKind::Preference)
}

fn build_conflict_reason(
    kind_a: MemoryKind,
    kind_b: MemoryKind,
    similarity: f64,
    polarity_conflict: bool,
    high_priority: bool,
) -> String {
    let pct = format!("{:.0}", similarity * 100.0);
    let pair_label = if kind_a == kind_b {
        format!("{} memories", kind_a.as_str())
    } else {
        format!("{} and {}", kind_a.as_str(), kind_b.as_str())
    };

    if high_priority {
        format!(
            "high-priority contradiction between {pair_label} (negation vs positive statement, {pct}% token overlap)"
        )
    } else if polarity_conflict {
        format!(
            "potential contradiction between {pair_label} (negation vs positive statement, {pct}% token overlap)"
        )
    } else if is_policy_kind(kind_a) && is_policy_kind(kind_b) {
        format!("overlapping {pair_label} ({pct}% token overlap)")
    } else {
        format!("near-duplicate memories ({pct}% token overlap)")
    }
}

fn memory_kind_heading(kind: MemoryKind) -> &'static str {
    match kind {
        MemoryKind::Decision => "Decisions",
        MemoryKind::Preference => "Preferences",
        MemoryKind::ProjectFact => "Project Facts",
        MemoryKind::Procedural => "Procedures",
        MemoryKind::BugFix => "Bug Fixes",
        MemoryKind::Semantic => "Semantic Knowledge",
        MemoryKind::Episodic => "Episodic Notes",
        MemoryKind::Bookmark => "Bookmarks",
    }
}

fn is_line_separator(ch: char) -> bool {
    matches!(ch, '\n' | '\r' | '\u{0085}' | '\u{2028}' | '\u{2029}')
}

fn sanitize_single_line(value: &str) -> String {
    let mut cleaned = String::with_capacity(value.len());
    for ch in value.chars() {
        if is_line_separator(ch) || ch == '\t' {
            cleaned.push(' ');
        } else if !ch.is_control() {
            cleaned.push(ch);
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn neutralize_yaml_fences(text: &str) -> String {
    let mut out = text.to_string();
    while out.contains("---") {
        out = out.replace("---", "- - -");
    }
    out
}

fn yaml_quote(value: &str) -> String {
    let redacted = crate::redact::redact(value);
    let single_line = sanitize_single_line(&redacted);
    let safe = neutralize_yaml_fences(&single_line);
    let mut escaped = String::with_capacity(safe.len() + 2);
    escaped.push('"');
    for ch in safe.chars() {
        match ch {
            '\\' => escaped.push_str("\\\\"),
            '"' => escaped.push_str("\\\""),
            other => escaped.push(other),
        }
    }
    escaped.push('"');
    escaped
}

fn md_inline_code(value: &str) -> String {
    let clean = sanitize_single_line(value);
    let mut max_run = 0usize;
    let mut cur_run = 0usize;
    for ch in clean.chars() {
        if ch == '`' {
            cur_run += 1;
            max_run = max_run.max(cur_run);
        } else {
            cur_run = 0;
        }
    }
    let delim = "`".repeat(max_run + 1);
    if max_run > 0
        && (clean.starts_with('`')
            || clean.ends_with('`')
            || clean.starts_with(' ')
            || clean.ends_with(' '))
    {
        format!("{delim} {clean} {delim}")
    } else {
        format!("{delim}{clean}{delim}")
    }
}

fn sanitize_markdown_heading(value: &str) -> String {
    let single = sanitize_single_line(value);
    let stripped = single.trim_start_matches('#').trim();
    let base = if stripped.is_empty() {
        "Untitled"
    } else {
        stripped
    };
    let mut out = String::with_capacity(base.len());
    let mut chars = base.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            ']' if chars.peek() == Some(&'(') => out.push_str("]\\"),
            other => out.push(other),
        }
    }
    neutralize_yaml_fences(&out)
}

fn neutralize_dangerous_html_and_links(line: &str) -> String {
    let mut out = String::with_capacity(line.len());
    let mut i = 0;
    while i < line.len() {
        let rest = &line[i..];
        if let Some(after_lt) = rest.strip_prefix('<') {
            let after_ws = after_lt.trim_start();
            let after_slash = after_ws.strip_prefix('/').unwrap_or(after_ws);
            let tag_name: String = after_slash
                .chars()
                .take_while(char::is_ascii_alphabetic)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if matches!(
                tag_name.as_str(),
                "script"
                    | "iframe"
                    | "object"
                    | "embed"
                    | "svg"
                    | "style"
                    | "form"
                    | "meta"
                    | "base"
            ) {
                out.push_str("&lt;");
                i += 1;
                continue;
            }
        }
        if let Some(after_paren) = rest.strip_prefix("](") {
            let trimmed = after_paren.trim_start();
            let lower_prefix: String = trimmed
                .chars()
                .take(16)
                .map(|c| c.to_ascii_lowercase())
                .collect();
            if lower_prefix.starts_with("javascript:")
                || lower_prefix.starts_with("vbscript:")
                || lower_prefix.starts_with("data:")
            {
                out.push_str("]\\(");
                i += 2;
                continue;
            }
        }
        let Some(ch) = rest.chars().next() else {
            break;
        };
        out.push(ch);
        i += ch.len_utf8();
    }
    out
}

fn sanitize_markdown_body(content: &str) -> String {
    let redacted = crate::redact::redact(content.trim());
    let mut normalized = String::with_capacity(redacted.len());
    let mut chars = redacted.chars().peekable();
    while let Some(ch) = chars.next() {
        match ch {
            '\r' => {
                chars.next_if_eq(&'\n');
                normalized.push('\n');
            }
            '\u{0085}' | '\u{2028}' | '\u{2029}' => normalized.push('\n'),
            '\n' | '\t' => normalized.push(ch),
            other if other.is_control() => {}
            other => normalized.push(other),
        }
    }

    normalized
        .lines()
        .map(|line| {
            let trimmed = line.trim();
            if trimmed == "---" || trimmed == "..." {
                format!("\\{trimmed}")
            } else {
                neutralize_dangerous_html_and_links(line)
            }
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn format_obsidian_tag(raw: &str) -> String {
    let redacted = crate::redact::redact(raw);
    let mut cleaned = String::with_capacity(redacted.len());
    for ch in redacted.chars() {
        if is_line_separator(ch) || ch == '\t' {
            cleaned.push(' ');
        } else if ch.is_control()
            || matches!(
                ch,
                '#' | '<'
                    | '>'
                    | '['
                    | ']'
                    | '('
                    | ')'
                    | '`'
                    | '"'
                    | '\''
                    | '\\'
                    | '*'
                    | '~'
                    | '|'
                    | '!'
            )
        {
            continue;
        } else {
            cleaned.push(ch);
        }
    }
    let mut safe = cleaned.split_whitespace().collect::<Vec<_>>().join("-");
    while safe.contains("---") {
        safe = safe.replace("---", "-");
    }
    let safe = safe.trim_matches('-');
    if safe.is_empty() {
        return String::new();
    }
    format!("#{safe}")
}

fn collect_superseded_ids(items: &[MemoryItem]) -> HashSet<String> {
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

fn sort_memory_list(items: &mut [MemoryItem]) {
    items.sort_by(|a, b| {
        b.pinned
            .cmp(&a.pinned)
            .then_with(|| b.updated_at.cmp(&a.updated_at))
            .then_with(|| a.id.cmp(&b.id))
    });
}

fn save_all_memories(paths: &StorePaths, items: &[MemoryItem]) -> Result<()> {
    let mut out = String::new();
    for item in items {
        let line = serde_json::to_string(item).context("failed to serialize memory item")?;
        out.push_str(&line);
        out.push('\n');
    }
    atomic_write(&memories_file(paths), out.as_bytes())
}

fn sha256_hex(text: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(text.as_bytes());
    hex::encode(hasher.finalize())
}

fn validate_content(raw: &str) -> Result<&str> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("memory content must not be empty");
    }
    if trimmed.len() > MAX_MEMORY_CONTENT_BYTES {
        bail!(
            "memory content exceeds maximum size of {MAX_MEMORY_CONTENT_BYTES} bytes (got {} bytes)",
            trimmed.len()
        );
    }
    Ok(trimmed)
}

fn validate_namespace(ns: Option<&str>) -> Result<String> {
    let Some(raw) = ns else {
        return Ok(DEFAULT_NAMESPACE.to_string());
    };
    if raw.chars().any(|ch| ch.is_control() || is_line_separator(ch)) {
        bail!("memory namespace must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return Ok(DEFAULT_NAMESPACE.to_string());
    }
    if trimmed.chars().count() > MAX_NAMESPACE_CHARS {
        bail!("memory namespace exceeds maximum length of {MAX_NAMESPACE_CHARS} characters");
    }
    if trimmed == "."
        || trimmed.contains("..")
        || trimmed.contains('/')
        || trimmed.contains('\\')
    {
        bail!("memory namespace must not contain path separators or traversal segments");
    }
    Ok(crate::redact::redact(trimmed))
}

fn validate_and_normalize_tags(tags: &[String]) -> Result<Vec<String>> {
    if tags.len() > MAX_TAGS_PER_MEMORY {
        bail!(
            "memory cannot have more than {MAX_TAGS_PER_MEMORY} tags (got {})",
            tags.len()
        );
    }
    let mut out = Vec::new();
    for raw in tags {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.chars().count() > MAX_TAG_CHARS {
            bail!("memory tag exceeds maximum length of {MAX_TAG_CHARS} characters");
        }
        let redacted = crate::redact::redact(trimmed);
        let clean = redacted.trim();
        if clean.is_empty() {
            continue;
        }
        if !out
            .iter()
            .any(|existing: &String| existing.eq_ignore_ascii_case(clean))
        {
            out.push(clean.to_string());
        }
    }
    Ok(out)
}

fn normalize_namespace(ns: Option<&str>) -> String {
    ns.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .unwrap_or_else(|| DEFAULT_NAMESPACE.to_string())
}

fn sanitize_importance(value: f32) -> f32 {
    if value.is_nan() {
        DEFAULT_IMPORTANCE
    } else {
        value.clamp(0.0, 1.0)
    }
}

fn derive_title(content: &str) -> String {
    let first_line = content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .unwrap_or(content);
    let collapsed = first_line.split_whitespace().collect::<Vec<_>>().join(" ");
    truncate_chars(&collapsed, DERIVED_TITLE_MAX_CHARS)
}

fn normalize_tags(tags: &[String]) -> Vec<String> {
    let mut out = Vec::new();
    merge_tags(&mut out, tags);
    out
}

fn merge_tags(target: &mut Vec<String>, incoming: &[String]) {
    for raw in incoming {
        if target.len() >= MAX_TAGS_PER_MEMORY {
            break;
        }
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if !target.iter().any(|existing| existing.eq_ignore_ascii_case(trimmed)) {
            target.push(trimmed.to_string());
        }
    }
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

fn parse_item_timestamp(item: &MemoryItem) -> Option<DateTime<Utc>> {
    for raw in [item.updated_at.as_str(), item.created_at.as_str()] {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(dt) = DateTime::parse_from_rfc3339(trimmed) {
            return Some(dt.with_timezone(&Utc));
        }
    }
    None
}

/// Exponential recency decay with a 30-day half-life; pinned items never decay.
fn recency_decay_multiplier(item: &MemoryItem, now: DateTime<Utc>) -> f64 {
    if item.pinned {
        return 1.0;
    }
    let recency_factor = match parse_item_timestamp(item) {
        Some(ts) => {
            let age_secs = (now - ts).num_seconds().max(0) as f64;
            let age_days = age_secs / 86_400.0;
            0.5_f64.powf(age_days / RECENCY_HALF_LIFE_DAYS)
        }
        None => 0.5,
    };
    0.25 + 0.75 * recency_factor
}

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

/// Split normalized text into script-aware tokens, separating Thai runs from
/// ASCII/Latin/numeric words even when written without intervening spaces.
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

fn unique_tokens(norm: &str) -> Vec<String> {
    let mut seen = HashSet::new();
    let mut out = Vec::new();
    for tok in tokenize_normalized(norm) {
        if seen.insert(tok.clone()) {
            out.push(tok);
        }
    }
    out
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

fn score_lexical(
    item: &MemoryItem,
    query_phrase: &str,
    query_tokens: &[String],
) -> (f64, Vec<String>) {
    let title_norm = normalize_for_match(&item.title);
    let content_norm = normalize_for_match(&item.content);
    let tag_norms: Vec<String> = item.tags.iter().map(|t| normalize_for_match(t)).collect();

    let title_tokens: HashSet<String> = tokenize_normalized(&title_norm).into_iter().collect();
    let mut doc_tokens: HashSet<String> = tokenize_normalized(&content_norm).into_iter().collect();
    doc_tokens.extend(title_tokens.iter().cloned());
    for tag in &tag_norms {
        doc_tokens.extend(tokenize_normalized(tag));
    }

    let mut doc_thai_trigrams: Option<HashSet<String>> = None;
    let mut token_score_sum = 0.0_f64;
    let mut title_hits = 0usize;
    let mut tag_hits = 0usize;
    let mut matched_terms = Vec::new();

    for qtok in query_tokens {
        let mut best_match = 0.0_f64;
        let qtok_is_thai = is_thai_token(qtok);

        if qtok_is_thai {
            if content_norm.contains(qtok.as_str())
                || title_norm.contains(qtok.as_str())
                || tag_norms.iter().any(|t| t.contains(qtok.as_str()))
            {
                best_match = 1.0;
            } else {
                let q_grams = char_trigrams(qtok);
                if !q_grams.is_empty() {
                    let d_grams = doc_thai_trigrams.get_or_insert_with(|| {
                        let mut grams = HashSet::new();
                        for tok in &doc_tokens {
                            if is_thai_token(tok) {
                                grams.extend(char_trigrams(tok));
                            }
                        }
                        grams
                    });
                    if !d_grams.is_empty() {
                        let overlap = q_grams.iter().filter(|g| d_grams.contains(*g)).count();
                        let ratio = overlap as f64 / q_grams.len() as f64;
                        if ratio >= THAI_NGRAM_MIN_OVERLAP {
                            best_match = 0.6 * ratio;
                        }
                    }
                }
            }
        } else if doc_tokens.contains(qtok.as_str()) {
            best_match = 1.0;
        } else if qtok.chars().count() >= 3
            && (content_norm.contains(qtok.as_str())
                || title_norm.contains(qtok.as_str())
                || tag_norms.iter().any(|t| t.contains(qtok.as_str())))
        {
            best_match = 0.65;
        }

        if best_match > 0.0 {
            token_score_sum += best_match;
            matched_terms.push(qtok.clone());

            let matched_title = if qtok_is_thai {
                title_norm.contains(qtok.as_str())
            } else {
                title_tokens.contains(qtok.as_str())
                    || (qtok.chars().count() >= 3 && title_norm.contains(qtok.as_str()))
            };
            if matched_title {
                title_hits += 1;
            }

            if tag_norms.iter().any(|t| t == qtok || t.contains(qtok.as_str())) {
                tag_hits += 1;
            }
        }
    }

    if matched_terms.is_empty() {
        return (0.0, matched_terms);
    }

    let token_count = query_tokens.len() as f64;
    let token_overlap = token_score_sum / token_count;
    let title_ratio = title_hits as f64 / token_count;
    let tag_ratio = tag_hits as f64 / token_count;

    let exact_in_content = !query_phrase.is_empty() && content_norm.contains(query_phrase);
    let exact_in_title = !query_phrase.is_empty() && title_norm.contains(query_phrase);
    let exact_boost = if exact_in_content || exact_in_title {
        1.5
    } else {
        0.0
    };
    let title_exact_bonus = if exact_in_title { 0.75 } else { 0.0 };

    let lexical =
        token_overlap * 4.0 + exact_boost + title_ratio * 1.5 + title_exact_bonus + tag_ratio;
    (lexical, matched_terms)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;
    use tempfile::tempdir;

    fn test_paths() -> (tempfile::TempDir, StorePaths) {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        (dir, paths)
    }

    #[test]
    fn test_remember_validation_persistence_and_dedup_per_namespace() {
        let (_dir, paths) = test_paths();

        // Reject empty / whitespace-only content.
        assert!(remember(
            &paths,
            RememberRequest {
                content: "   \n\t ".to_string(),
                ..Default::default()
            }
        )
        .is_err());

        // First insert creates a new item with mem-* id, SHA-256 hash, derived title.
        let first = remember(
            &paths,
            RememberRequest {
                content: "Use SQLite WAL mode for local indexing.\nSecond line detail.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("engineering".to_string()),
                tags: vec!["sqlite".to_string(), "Perf".to_string()],
                source_agent: Some("claude".to_string()),
                importance: Some(0.6),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        assert!(first.id.starts_with("mem-"));
        assert_eq!(first.namespace, "engineering");
        assert_eq!(first.title, "Use SQLite WAL mode for local indexing.");
        assert_eq!(first.content_hash.len(), 64);
        assert_eq!(first.access_count, 0);
        assert!(!first.pinned);
        assert!(memories_file(&paths).is_file());

        // Exact duplicate in same namespace updates metadata instead of creating duplicate.
        let dup = remember(
            &paths,
            RememberRequest {
                content: "  Use SQLite WAL mode for local indexing.\nSecond line detail.  "
                    .to_string(),
                namespace: Some("engineering".to_string()),
                tags: vec!["perf".to_string(), "storage".to_string()],
                importance: Some(0.95),
                pinned: true,
                supersedes: Some("mem-old123".to_string()),
                ttl_days: Some(30),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(dup.id, first.id);
        assert_eq!(dup.created_at, first.created_at);
        assert_eq!(dup.tags, vec!["sqlite", "Perf", "storage"]);
        assert!((dup.importance - 0.95).abs() < f32::EPSILON);
        assert!(dup.pinned);
        assert_eq!(dup.supersedes.as_deref(), Some("mem-old123"));
        assert!(dup.expires_at.is_some());

        // Same content in a different namespace creates a separate item.
        let other_ns = remember(
            &paths,
            RememberRequest {
                content: "Use SQLite WAL mode for local indexing.\nSecond line detail.".to_string(),
                namespace: Some("personal".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        assert_ne!(other_ns.id, first.id);
        assert_eq!(load_all_memories(&paths).unwrap().len(), 2);
        assert_eq!(
            list_namespaces(&paths).unwrap(),
            vec!["engineering".to_string(), "personal".to_string()]
        );
    }

    #[test]
    fn test_remember_redacts_secrets_and_preserves_thai_text() {
        let (_dir, paths) = test_paths();

        let saved = remember(
            &paths,
            RememberRequest {
                title: Some("คีย์ผลิต sk-proj-abcdefghijklmnopqrstuvwxyz123456".to_string()),
                content: concat!(
                    "ตั้งค่าฐานข้อมูล postgres://app_admin:SuperSecret99!@db.local:5432/panya ",
                    "และโทเคน ghp_1234567890abcdefghijklmnopqrstuvwxyz กับ AWS AKIAIOSFODNN7EXAMPLE"
                )
                .to_string(),
                metadata: BTreeMap::from([(
                    "token_note".to_string(),
                    "Bearer abcdefghij0123456789._~+/-".to_string(),
                )]),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(saved.title, "คีย์ผลิต [REDACTED]");
        assert!(saved.content.contains("ตั้งค่าฐานข้อมูล"));
        assert!(saved
            .content
            .contains("postgres://app_admin:[REDACTED]@db.local:5432/panya"));
        assert!(!saved.content.contains("SuperSecret99!"));
        assert!(!saved.content.contains("ghp_1234567890"));
        assert!(!saved.content.contains("AKIAIOSFODNN7EXAMPLE"));
        assert_eq!(
            saved.metadata.get("token_note").map(String::as_str),
            Some("Bearer [REDACTED]")
        );

        let raw_file = fs::read_to_string(memories_file(&paths)).unwrap();
        assert!(!raw_file.contains("SuperSecret99!"));
        assert!(!raw_file.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"));
        assert!(!raw_file.contains("ghp_1234567890abcdefghijklmnopqrstuvwxyz"));
    }

    #[test]
    fn test_recall_thai_english_ranking_filters_and_access_tracking() {
        let (_dir, paths) = test_paths();

        // Title + exact substring match in mixed Thai/English (even without spaces around English).
        let best = remember(
            &paths,
            RememberRequest {
                title: Some("ฐานข้อมูล PostgreSQL สำหรับโรงงานปัญญา".to_string()),
                content: "ระบบหลักใช้PostgreSQLกับRustสำหรับจัดเก็บข้อมูลลูกค้าและค้นหาภาษาไทย"
                    .to_string(),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("panya".to_string()),
                tags: vec!["database".to_string(), "ภาษาไทย".to_string()],
                source_agent: Some("codex".to_string()),
                importance: Some(0.7),
                ..Default::default()
            },
        )
        .unwrap();

        // Partial match only (no title match, only one token).
        let partial = remember(
            &paths,
            RememberRequest {
                title: Some("บันทึกทั่วไป".to_string()),
                content: "ทดลองเชื่อม PostgreSQL ในเครื่องทดสอบ".to_string(),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("panya".to_string()),
                tags: vec!["database".to_string()],
                source_agent: Some("codex".to_string()),
                importance: Some(0.7),
                ..Default::default()
            },
        )
        .unwrap();

        // Unrelated memory in another namespace.
        let _other = remember(
            &paths,
            RememberRequest {
                title: Some("สูตรกาแฟดริป".to_string()),
                content: "ใช้น้ำอุณหภูมิ 92 องศาเซลเซียส".to_string(),
                namespace: Some("life".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Query with invisible Thai ZWSP + mixed Thai/EN tokens.
        let hits = recall(
            &paths,
            &RecallQuery {
                query: "ฐาน\u{200B}ข้อมูล PostgreSQL".to_string(),
                namespace: Some("panya".to_string()),
                kind: Some(MemoryKind::ProjectFact),
                tags: vec!["database".to_string()],
                source_agent: Some("codex".to_string()),
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].item.id, best.id);
        assert_eq!(hits[1].item.id, partial.id);
        assert!(hits[0].score > hits[1].score);
        assert_eq!(hits[0].item.access_count, 1);
        assert!(hits[0].item.last_accessed_at.is_some());

        // Compound Thai query matching via Thai char trigrams even when not a verbatim substring.
        let thai_ngram_hits = recall(
            &paths,
            &RecallQuery {
                query: "ข้อมูลลูกค้าภาษาไทย".to_string(),
                namespace: Some("panya".to_string()),
                top_k: 3,
                ..Default::default()
            },
        )
        .unwrap();
        assert!(!thai_ngram_hits.is_empty());
        assert_eq!(thai_ngram_hits[0].item.id, best.id);

        // Verify persisted access_count incremented across both recalls.
        let reloaded = load_all_memories(&paths).unwrap();
        let best_reloaded = reloaded.iter().find(|m| m.id == best.id).unwrap();
        assert_eq!(best_reloaded.access_count, 2);
        assert!(best_reloaded.last_accessed_at.is_some());
    }

    #[test]
    fn test_recall_pinned_importance_and_recency_decay() {
        let (_dir, paths) = test_paths();

        let now = Utc::now();
        let make_item = |id: &str, importance: f32, pinned: bool, age_days: i64| MemoryItem {
            id: id.to_string(),
            content: "Rust hybrid RAG ranking pipeline architecture".to_string(),
            title: "RAG ranking".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "bench".to_string(),
            tags: vec!["rag".to_string()],
            source_agent: "user".to_string(),
            source_ref: None,
            importance,
            pinned,
            created_at: (now - Duration::days(age_days)).to_rfc3339(),
            updated_at: (now - Duration::days(age_days)).to_rfc3339(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex(&format!("hash-{id}")),
            metadata: BTreeMap::new(),
        };

        let items = vec![
            make_item("mem-old-low", 0.2, false, 90),
            make_item("mem-fresh-low", 0.2, false, 0),
            make_item("mem-fresh-high", 0.95, false, 0),
            make_item("mem-old-pinned", 0.7, true, 180),
        ];
        save_all_memories(&paths, &items).unwrap();

        let hits = recall(
            &paths,
            &RecallQuery {
                query: "RAG ranking".to_string(),
                namespace: Some("bench".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();

        let ids: Vec<&str> = hits.iter().map(|h| h.item.id.as_str()).collect();
        // Old pinned never decays and gets pinned boost -> #1;
        // Fresh high importance -> #2; Fresh low importance -> #3; Old low importance -> #4.
        assert_eq!(
            ids,
            vec![
                "mem-old-pinned",
                "mem-fresh-high",
                "mem-fresh-low",
                "mem-old-low"
            ]
        );

        // Verify pinned_only filter and set_pinned toggle.
        let pinned_hits = recall(
            &paths,
            &RecallQuery {
                query: "RAG".to_string(),
                namespace: Some("bench".to_string()),
                pinned_only: true,
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(pinned_hits.len(), 1);
        assert_eq!(pinned_hits[0].item.id, "mem-old-pinned");

        let unpinned = set_pinned(&paths, "mem-old-pinned", false)
            .unwrap()
            .unwrap();
        assert!(!unpinned.pinned);
        assert!(set_pinned(&paths, "mem-does-not-exist", true)
            .unwrap()
            .is_none());
    }

    #[test]
    fn test_ttl_expiry_and_include_expired_flag() {
        let (_dir, paths) = test_paths();

        let active = remember(
            &paths,
            RememberRequest {
                content: "Active deployment checklist for Q4 release".to_string(),
                namespace: Some("ops".to_string()),
                ttl_days: Some(14),
                ..Default::default()
            },
        )
        .unwrap();

        let mut expired = remember(
            &paths,
            RememberRequest {
                content: "Expired deployment checklist for Q3 release".to_string(),
                namespace: Some("ops".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        // Ensure strictly in the past even on fast clocks.
        let mut all = load_all_memories(&paths).unwrap();
        for item in &mut all {
            if item.id == expired.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(5)).to_rfc3339());
                expired = item.clone();
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let visible_list = list_memories(&paths, Some("ops"), false).unwrap();
        assert_eq!(visible_list.len(), 1);
        assert_eq!(visible_list[0].id, active.id);

        let full_list = list_memories(&paths, Some("ops"), true).unwrap();
        assert_eq!(full_list.len(), 2);

        let hits_active = recall(
            &paths,
            &RecallQuery {
                query: "deployment checklist".to_string(),
                namespace: Some("ops".to_string()),
                include_expired: false,
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits_active.len(), 1);
        assert_eq!(hits_active[0].item.id, active.id);

        let hits_all = recall(
            &paths,
            &RecallQuery {
                query: "deployment checklist".to_string(),
                namespace: Some("ops".to_string()),
                include_expired: true,
                top_k: 5,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits_all.len(), 2);
        assert!(hits_all.iter().any(|h| h.item.id == expired.id));
    }

    #[test]
    fn test_supersedes_metadata_and_forget() {
        let (_dir, paths) = test_paths();

        let v1 = remember(
            &paths,
            RememberRequest {
                title: Some("Embedding dim v1".to_string()),
                content: "Default local hash embedding dimension is 128".to_string(),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let v2 = remember(
            &paths,
            RememberRequest {
                title: Some("Embedding dim v2".to_string()),
                content: "Default local hash embedding dimension is 256".to_string(),
                namespace: Some("arch".to_string()),
                supersedes: Some(v1.id.clone()),
                metadata: BTreeMap::from([
                    ("adr".to_string(), "ADR-011".to_string()),
                    ("author".to_string(), "team".to_string()),
                ]),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(v2.supersedes.as_deref(), Some(v1.id.as_str()));
        assert_eq!(v2.metadata.get("adr").map(String::as_str), Some("ADR-011"));

        assert!(forget(&paths, &v1.id).unwrap());
        assert!(!forget(&paths, &v1.id).unwrap());
        assert!(!forget(&paths, "   ").unwrap());

        let remaining = list_memories(&paths, Some("arch"), true).unwrap();
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, v2.id);
        assert_eq!(remaining[0].supersedes.as_deref(), Some(v1.id.as_str()));
    }

    #[test]
    fn test_supersede_hiding_in_recall_and_list_active() {
        let (_dir, paths) = test_paths();

        let v1 = remember(
            &paths,
            RememberRequest {
                title: Some("Primary database choice v1".to_string()),
                content: "Primary database engine is MySQL 8".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.95),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let v2 = remember(
            &paths,
            RememberRequest {
                title: Some("Primary database choice v2".to_string()),
                content: "Primary database engine is PostgreSQL 16".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.8),
                supersedes: Some(v1.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let v3 = remember(
            &paths,
            RememberRequest {
                title: Some("Primary database choice v3".to_string()),
                content: "Primary database engine is PostgreSQL 17 with pgvector".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.75),
                supersedes: Some(v2.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let other = remember(
            &paths,
            RememberRequest {
                title: Some("CI policy".to_string()),
                content: "Run clippy and unit tests on every pull request".to_string(),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Both v1 (even though pinned!) and v2 are hidden from active list and recall.
        let active = list_active_memories(&paths, Some("arch")).unwrap();
        let active_ids: Vec<&str> = active.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(active_ids.len(), 2);
        assert!(active_ids.contains(&v3.id.as_str()));
        assert!(active_ids.contains(&other.id.as_str()));
        assert!(!active_ids.contains(&v1.id.as_str()));
        assert!(!active_ids.contains(&v2.id.as_str()));

        // Existing list_memories still shows all non-expired memories for history inspection.
        assert_eq!(list_memories(&paths, Some("arch"), false).unwrap().len(), 4);

        let hits = recall(
            &paths,
            &RecallQuery {
                query: "Primary database engine".to_string(),
                namespace: Some("arch".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits.len(), 1);
        assert_eq!(hits[0].item.id, v3.id);

        // Empty-query recall also excludes superseded memories.
        let browse_hits = recall(
            &paths,
            &RecallQuery {
                query: String::new(),
                namespace: Some("arch".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(browse_hits.len(), 2);
        assert!(browse_hits.iter().all(|h| h.item.id != v1.id && h.item.id != v2.id));

        // Forgetting v3 restores v2 as the active decision (v1 remains superseded by v2).
        assert!(forget(&paths, &v3.id).unwrap());
        let after_forget = recall(
            &paths,
            &RecallQuery {
                query: "Primary database engine".to_string(),
                namespace: Some("arch".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(after_forget.len(), 1);
        assert_eq!(after_forget[0].item.id, v2.id);
    }

    #[test]
    fn test_memory_history_chain_and_cycle_safety() {
        let (_dir, paths) = test_paths();

        let v1 = remember(
            &paths,
            RememberRequest {
                content: "Decision v1".to_string(),
                namespace: Some("history".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let v2 = remember(
            &paths,
            RememberRequest {
                content: "Decision v2".to_string(),
                namespace: Some("history".to_string()),
                supersedes: Some(v1.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        let v3 = remember(
            &paths,
            RememberRequest {
                content: "Decision v3".to_string(),
                namespace: Some("history".to_string()),
                supersedes: Some(v2.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let full_chain = memory_history(&paths, &v3.id).unwrap();
        let chain_ids: Vec<&str> = full_chain.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(chain_ids, vec![v3.id.as_str(), v2.id.as_str(), v1.id.as_str()]);

        assert!(memory_history(&paths, "   ").unwrap().is_empty());
        assert!(memory_history(&paths, "mem-missing").unwrap().is_empty());

        // Broken link terminates cleanly after forgetting v1.
        assert!(forget(&paths, &v1.id).unwrap());
        let partial_chain = memory_history(&paths, &v3.id).unwrap();
        let partial_ids: Vec<&str> = partial_chain.iter().map(|m| m.id.as_str()).collect();
        assert_eq!(partial_ids, vec![v3.id.as_str(), v2.id.as_str()]);

        // Malformed cyclic chains (self-cycle, 2-node cycle, lasso) must never loop infinitely.
        let now = Utc::now().to_rfc3339();
        let make_node = |id: &str, sup: Option<&str>| MemoryItem {
            id: id.to_string(),
            content: format!("node {id}"),
            title: format!("node {id}"),
            kind: MemoryKind::Semantic,
            namespace: "cycle".to_string(),
            tags: Vec::new(),
            source_agent: "user".to_string(),
            source_ref: None,
            importance: 0.7,
            pinned: false,
            created_at: now.clone(),
            updated_at: now.clone(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: sup.map(str::to_string),
            content_hash: sha256_hex(id),
            metadata: BTreeMap::new(),
        };
        save_all_memories(
            &paths,
            &[
                make_node("mem-self", Some("mem-self")),
                make_node("mem-a", Some("mem-b")),
                make_node("mem-b", Some("mem-a")),
                make_node("mem-entry", Some("mem-a")),
            ],
        )
        .unwrap();

        let self_hist: Vec<String> = memory_history(&paths, "mem-self")
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(self_hist, vec!["mem-self"]);

        let two_cycle: Vec<String> = memory_history(&paths, "mem-a")
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(two_cycle, vec!["mem-a", "mem-b"]);

        let lasso: Vec<String> = memory_history(&paths, "mem-entry")
            .unwrap()
            .into_iter()
            .map(|m| m.id)
            .collect();
        assert_eq!(lasso, vec!["mem-entry", "mem-a", "mem-b"]);
    }

    #[test]
    fn test_remember_many_atomicity_and_dedup() {
        let (_dir, paths) = test_paths();

        // Empty batch is a no-op and does not create the vault file.
        assert!(remember_many(&paths, Vec::new()).unwrap().is_empty());
        assert!(!memories_file(&paths).exists());

        let existing = remember(
            &paths,
            RememberRequest {
                content: "Use Rust 2021 edition".to_string(),
                namespace: Some("eng".to_string()),
                tags: vec!["rust".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        // Failing batch (contains empty content) must write nothing to disk.
        let bad_batch = remember_many(
            &paths,
            vec![
                RememberRequest {
                    content: "Should not be persisted".to_string(),
                    namespace: Some("eng".to_string()),
                    ..Default::default()
                },
                RememberRequest {
                    content: "   \t\n ".to_string(),
                    namespace: Some("eng".to_string()),
                    ..Default::default()
                },
            ],
        );
        assert!(bad_batch.is_err());
        let after_fail = load_all_memories(&paths).unwrap();
        assert_eq!(after_fail.len(), 1);
        assert_eq!(after_fail[0].id, existing.id);

        // Valid batch deduplicates against both persisted records and earlier batch items,
        // separates different namespaces, and redacts secrets.
        let saved = remember_many(
            &paths,
            vec![
                RememberRequest {
                    content: "  Use Rust 2021 edition  ".to_string(),
                    namespace: Some("eng".to_string()),
                    tags: vec!["toolchain".to_string()],
                    pinned: true,
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch fact alpha".to_string(),
                    namespace: Some("eng".to_string()),
                    tags: vec!["alpha".to_string()],
                    importance: Some(0.6),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch fact alpha".to_string(),
                    namespace: Some("eng".to_string()),
                    tags: vec!["beta".to_string()],
                    importance: Some(0.9),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch fact alpha".to_string(),
                    namespace: Some("ops".to_string()),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Prod key sk-proj-abcdefghijklmnopqrstuvwxyz123456".to_string(),
                    namespace: Some("ops".to_string()),
                    ..Default::default()
                },
            ],
        )
        .unwrap();

        assert_eq!(saved.len(), 5);
        assert_eq!(saved[0].id, existing.id);
        assert!(saved[0].pinned);
        assert_eq!(saved[0].tags, vec!["rust", "toolchain"]);

        assert_eq!(saved[1].id, saved[2].id);
        assert_eq!(saved[1].tags, vec!["alpha", "beta"]);
        assert!((saved[2].importance - 0.9).abs() < f32::EPSILON);

        assert_ne!(saved[3].id, saved[1].id);
        assert_eq!(saved[3].namespace, "ops");
        assert_eq!(saved[4].content, "Prod key [REDACTED]");

        assert_eq!(load_all_memories(&paths).unwrap().len(), 4);
    }

    #[test]
    fn test_memory_stats_per_namespace() {
        let (_dir, paths) = test_paths();
        assert!(memory_stats(&paths).unwrap().is_empty());

        let v1 = remember(
            &paths,
            RememberRequest {
                content: "Old deployment strategy".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let _v2 = remember(
            &paths,
            RememberRequest {
                content: "New blue-green deployment strategy".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("work".to_string()),
                supersedes: Some(v1.id),
                ..Default::default()
            },
        )
        .unwrap();

        let _bug = remember(
            &paths,
            RememberRequest {
                content: "Fix UTF-8 char boundary panic in Thai snippet".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("work".to_string()),
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let exp = remember(
            &paths,
            RememberRequest {
                content: "Temporary Q3 release freeze".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        let _pref = remember(
            &paths,
            RememberRequest {
                content: "Prefer concise Thai explanations".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("personal".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Force `exp` strictly into the past.
        let mut all = load_all_memories(&paths).unwrap();
        for item in &mut all {
            if item.id == exp.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let stats = memory_stats(&paths).unwrap();
        assert_eq!(stats.len(), 2);

        assert_eq!(stats[0].namespace, "personal");
        assert_eq!(stats[0].total, 1);
        assert_eq!(stats[0].active, 1);
        assert_eq!(stats[0].pinned, 0);
        assert_eq!(stats[0].superseded, 0);
        assert_eq!(stats[0].expired, 0);
        assert_eq!(stats[0].by_kind.get("preference"), Some(&1));

        assert_eq!(stats[1].namespace, "work");
        assert_eq!(stats[1].total, 4);
        assert_eq!(stats[1].active, 2);
        assert_eq!(stats[1].pinned, 2);
        assert_eq!(stats[1].superseded, 1);
        assert_eq!(stats[1].expired, 1);
        assert_eq!(stats[1].by_kind.get("decision"), Some(&2));
        assert_eq!(stats[1].by_kind.get("bug_fix"), Some(&1));
        assert_eq!(stats[1].by_kind.get("semantic"), Some(&1));
    }

    #[test]
    fn test_find_potential_conflicts_near_duplicates_and_thai_en_contradictions() {
        let (_dir, paths) = test_paths();

        // Empty vault has no conflicts.
        assert!(find_potential_conflicts(&paths, None, 0.5)
            .unwrap()
            .is_empty());

        // English Decision contradiction (positive vs "never").
        let en_pos = remember(
            &paths,
            RememberRequest {
                content: "Always use PostgreSQL for primary application storage".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let en_neg = remember(
            &paths,
            RememberRequest {
                content: "Never use PostgreSQL for primary application storage".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Semantic near-duplicate pair in the same namespace.
        let dup_a = remember(
            &paths,
            RememberRequest {
                content: "Rust hybrid search combines BM25 and vector similarity".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let dup_b = remember(
            &paths,
            RememberRequest {
                content: "Rust hybrid search combines BM25 and dense vector similarity".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Thai Decision/Preference contradiction ("ใช้..." vs "ห้ามใช้...").
        let th_pos = remember(
            &paths,
            RememberRequest {
                content: "ใช้ฐานข้อมูลหลักแบบรวมศูนย์สำหรับการเก็บข้อมูลลูกค้า".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("thai_ops".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let th_neg = remember(
            &paths,
            RememberRequest {
                content: "ห้ามใช้ฐานข้อมูลหลักแบบรวมศูนย์สำหรับการเก็บข้อมูลลูกค้า".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("thai_ops".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Cross-namespace copy should NOT conflict with "arch".
        let isolated_item = remember(
            &paths,
            RememberRequest {
                content: "Never use PostgreSQL for primary application storage".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("isolated".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        // Superseded memory should be ignored.
        let old_v1 = remember(
            &paths,
            RememberRequest {
                content: "Don't enable automatic schema migration on server startup".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let _new_v2 = remember(
            &paths,
            RememberRequest {
                content: "Enable automatic schema migration on server startup".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                supersedes: Some(old_v1.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        // Expired memory should also be ignored.
        let exp = remember(
            &paths,
            RememberRequest {
                content: "Always use PostgreSQL for primary application storage daily".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        // Inject an identical content_hash clone in "isolated" to verify identical hashes are skipped.
        let mut all = load_all_memories(&paths).unwrap();
        let mut same_hash_clone = isolated_item.clone();
        same_hash_clone.id = "mem-samehash001".to_string();
        all.push(same_hash_clone);
        for item in &mut all {
            if item.id == exp.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            }
        }
        save_all_memories(&paths, &all).unwrap();

        assert!(has_negation_cue("don't use legacy parser"));
        assert!(has_negation_cue("use sqlx instead of diesel"));
        assert!(has_negation_cue("ไม่ใช้แคชแบบเก่าในระบบ"));
        assert!(!has_negation_cue("use postgresql for storage"));

        let conflicts = find_potential_conflicts(&paths, None, 0.5).unwrap();
        assert_eq!(conflicts.len(), 3);

        // Strictly sorted descending by similarity.
        assert!(conflicts.windows(2).all(|w| w[0].similarity >= w[1].similarity));

        let matches_pair = |c: &MemoryConflict, a: &str, b: &str| {
            (c.id_a == a && c.id_b == b) || (c.id_a == b && c.id_b == a)
        };

        let th_conflict = conflicts
            .iter()
            .find(|c| matches_pair(c, &th_pos.id, &th_neg.id))
            .expect("expected Thai contradiction conflict");
        assert_eq!(th_conflict.namespace, "thai_ops");
        assert!(th_conflict.reason.contains("high-priority contradiction"));

        let en_conflict = conflicts
            .iter()
            .find(|c| matches_pair(c, &en_pos.id, &en_neg.id))
            .expect("expected English contradiction conflict");
        assert_eq!(en_conflict.namespace, "arch");
        assert!(en_conflict.reason.contains("high-priority contradiction"));

        let dup_conflict = conflicts
            .iter()
            .find(|c| matches_pair(c, &dup_a.id, &dup_b.id))
            .expect("expected near-duplicate conflict");
        assert_eq!(dup_conflict.namespace, "arch");
        assert!(dup_conflict.reason.contains("near-duplicate"));

        // Identical hash clone, expired item, and superseded item must not appear.
        assert!(conflicts
            .iter()
            .all(|c| c.id_a != "mem-samehash001" && c.id_b != "mem-samehash001"));
        assert!(conflicts
            .iter()
            .all(|c| c.id_a != exp.id && c.id_b != exp.id));
        assert!(conflicts
            .iter()
            .all(|c| c.id_a != old_v1.id && c.id_b != old_v1.id));

        // Namespace filter restricts results to the requested namespace.
        let arch_only = find_potential_conflicts(&paths, Some("arch"), 0.5).unwrap();
        assert_eq!(arch_only.len(), 2);
        assert!(arch_only.iter().all(|c| c.namespace == "arch"));

        // Threshold clamping at 0.99 filters out all partial overlaps.
        assert!(find_potential_conflicts(&paths, None, 2.0)
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_find_potential_conflicts_caps_at_50_pairs() {
        let (_dir, paths) = test_paths();

        // 12 overlapping memories yield C(12, 2) = 66 candidate pairs, capped at 50.
        let reqs: Vec<RememberRequest> = (0..12)
            .map(|i| RememberRequest {
                content: format!(
                    "Standardize Rust workspace clippy lints and unit test policy variant{i}"
                ),
                kind: Some(MemoryKind::Decision),
                namespace: Some("cap_test".to_string()),
                ..Default::default()
            })
            .collect();
        remember_many(&paths, reqs).unwrap();

        let conflicts = find_potential_conflicts(&paths, Some("cap_test"), 0.1).unwrap();
        assert_eq!(conflicts.len(), 50);
        assert!(conflicts.windows(2).all(|w| w[0].similarity >= w[1].similarity));
    }

    #[test]
    fn test_export_memories_markdown_grouping_frontmatter_and_filters() {
        let (_dir, paths) = test_paths();

        // Empty vault still renders clean YAML-frontmatter Markdown.
        let empty_md = export_memories_markdown(&paths, None).unwrap();
        assert!(empty_md.starts_with("---\n"));
        assert!(empty_md.contains("total_active: 0"));
        assert!(empty_md.contains("namespaces: []"));
        assert!(empty_md.contains("_No active memories found._"));

        // Populate multiple namespaces, kinds, pinned vs unpinned, superseded, and expired items.
        let old_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Legacy DB choice".to_string()),
                content: "Use MySQL 5.7 for analytics".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let pinned_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Primary DB choice".to_string()),
                content: "Use PostgreSQL 17 with WAL enabled.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                tags: vec!["postgres".to_string(), "core db".to_string()],
                source_agent: Some("claude".to_string()),
                source_ref: Some("docs/adr/001.md".to_string()),
                importance: Some(0.95),
                pinned: true,
                supersedes: Some(old_dec.id.clone()),
                ..Default::default()
            },
        )
        .unwrap();

        let unpinned_dec = remember(
            &paths,
            RememberRequest {
                title: Some("Secondary cache choice".to_string()),
                content: "Use local LRU cache for hot queries.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("arch".to_string()),
                importance: Some(0.7),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        let _bug = remember(
            &paths,
            RememberRequest {
                title: Some("Fix Thai char boundary slicing".to_string()),
                content: "Always use truncate_chars instead of byte slicing.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("arch".to_string()),
                tags: vec!["utf8".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        let _thai_pref = remember(
            &paths,
            RememberRequest {
                title: Some("แนวทางการตอบภาษาไทย".to_string()),
                content: "ตอบเป็นภาษาไทยแบบกระชับพร้อมยกตัวอย่างคำสั่งจริง".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("thai_notes".to_string()),
                tags: vec!["ภาษาไทย".to_string()],
                pinned: true,
                ..Default::default()
            },
        )
        .unwrap();

        let exp = remember(
            &paths,
            RememberRequest {
                title: Some("Expired freeze".to_string()),
                content: "Temporary freeze note that expired".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("arch".to_string()),
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        // Force `exp` into the past and ensure `unpinned_dec` has a strictly newer timestamp
        // than `pinned_dec` so pinned-first ordering is explicitly verified.
        let mut all = load_all_memories(&paths).unwrap();
        let now = Utc::now();
        for item in &mut all {
            if item.id == exp.id {
                item.expires_at = Some((now - Duration::minutes(15)).to_rfc3339());
            } else if item.id == pinned_dec.id {
                item.updated_at = (now - Duration::days(5)).to_rfc3339();
            } else if item.id == unpinned_dec.id {
                item.updated_at = now.to_rfc3339();
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let md = export_memories_markdown(&paths, None).unwrap();
        assert!(md.starts_with("---\n"));
        assert!(md.contains("namespace_filter: \"all\""));
        assert!(md.contains("total_active: 4"));
        assert!(md.contains("  - \"arch\""));
        assert!(md.contains("  - \"thai_notes\""));
        assert!(md.contains("## Namespace: `arch`"));
        assert!(md.contains("## Namespace: `thai_notes`"));
        assert!(md.contains("### Decisions (`decision`)"));
        assert!(md.contains("### Bug Fixes (`bug_fix`)"));
        assert!(md.contains("### Preferences (`preference`)"));
        assert!(md.contains("#### [PINNED] Primary DB choice"));
        assert!(md.contains("#postgres #core-db"));
        assert!(md.contains("#ภาษาไทย"));
        assert!(md.contains("- **Source Ref**: `docs/adr/001.md`"));
        assert!(md.contains(&format!("**Supersedes**: `{}`", old_dec.id)));
        assert!(md.contains("ตอบเป็นภาษาไทยแบบกระชับพร้อมยกตัวอย่างคำสั่งจริง"));

        // Superseded and expired memories must be omitted from the export.
        assert!(!md.contains("Use MySQL 5.7 for analytics"));
        assert!(!md.contains("Temporary freeze note that expired"));

        // Namespaces sorted alphabetically and pinned items precede unpinned items.
        let arch_pos = md.find("## Namespace: `arch`").unwrap();
        let thai_pos = md.find("## Namespace: `thai_notes`").unwrap();
        assert!(arch_pos < thai_pos);

        let pinned_pos = md.find(&pinned_dec.id).unwrap();
        let unpinned_pos = md.find(&unpinned_dec.id).unwrap();
        assert!(pinned_pos < unpinned_pos);

        // Namespace filter exports only that namespace.
        let filtered = export_memories_markdown(&paths, Some("thai_notes")).unwrap();
        assert!(filtered.contains("namespace_filter: \"thai_notes\""));
        assert!(filtered.contains("total_active: 1"));
        assert!(filtered.contains("## Namespace: `thai_notes`"));
        assert!(!filtered.contains("## Namespace: `arch`"));
    }

    #[test]
    fn test_update_memory_partial_updates_and_persistence() {
        let (_dir, paths) = test_paths();

        let initial = remember(
            &paths,
            RememberRequest {
                title: Some("Original title".to_string()),
                content: "Initial architecture note".to_string(),
                kind: Some(MemoryKind::Semantic),
                namespace: Some("work".to_string()),
                tags: vec!["rust".to_string(), "cli".to_string()],
                importance: Some(0.5),
                pinned: false,
                ..Default::default()
            },
        )
        .unwrap();

        // Backdate updated_at so we can deterministically verify it advances.
        let old_updated_at = (Utc::now() - Duration::minutes(5)).to_rfc3339();
        let mut all = load_all_memories(&paths).unwrap();
        all[0].updated_at = old_updated_at.clone();
        save_all_memories(&paths, &all).unwrap();

        // Partial update #1: title, importance (clamped to 1.0), and pinned only.
        let updated = update_memory(
            &paths,
            &initial.id,
            UpdateMemoryRequest {
                title: Some("  Updated title  ".to_string()),
                importance: Some(1.75),
                pinned: Some(true),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected existing memory to be updated");

        assert_eq!(updated.id, initial.id);
        assert_eq!(updated.created_at, initial.created_at);
        assert_eq!(updated.content, initial.content);
        assert_eq!(updated.content_hash, initial.content_hash);
        assert_eq!(updated.title, "Updated title");
        assert_eq!(updated.kind, MemoryKind::Semantic);
        assert_eq!(updated.namespace, "work");
        assert_eq!(updated.tags, vec!["rust", "cli"]);
        assert!((updated.importance - 1.0).abs() < f32::EPSILON);
        assert!(updated.pinned);
        assert_ne!(updated.updated_at, old_updated_at);

        // Partial update #2: kind, namespace, normalized tags, importance (clamped to 0.0), pinned.
        let updated2 = update_memory(
            &paths,
            &initial.id,
            UpdateMemoryRequest {
                kind: Some(MemoryKind::Decision),
                namespace: Some("  arch  ".to_string()),
                tags: Some(vec![
                    " brain ".to_string(),
                    "BRAIN".to_string(),
                    "edit".to_string(),
                    "   ".to_string(),
                ]),
                importance: Some(-0.4),
                pinned: Some(false),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected existing memory to be updated");

        assert_eq!(updated2.title, "Updated title");
        assert_eq!(updated2.content, initial.content);
        assert_eq!(updated2.kind, MemoryKind::Decision);
        assert_eq!(updated2.namespace, "arch");
        assert_eq!(updated2.tags, vec!["brain", "edit"]);
        assert!(updated2.importance.abs() < f32::EPSILON);
        assert!(!updated2.pinned);

        // Reload from disk to verify atomic persistence.
        let reloaded = load_all_memories(&paths).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].id, initial.id);
        assert_eq!(reloaded[0].title, "Updated title");
        assert_eq!(reloaded[0].kind, MemoryKind::Decision);
        assert_eq!(reloaded[0].namespace, "arch");
        assert_eq!(reloaded[0].tags, vec!["brain", "edit"]);
        assert!(reloaded[0].importance.abs() < f32::EPSILON);
        assert!(!reloaded[0].pinned);
    }

    #[test]
    fn test_update_memory_redacts_secrets_and_recalculates_hash() {
        let (_dir, paths) = test_paths();

        let initial = remember(
            &paths,
            RememberRequest {
                title: Some("Deploy config".to_string()),
                content: "Initial note about deployment".to_string(),
                ..Default::default()
            },
        )
        .unwrap();
        let original_hash = initial.content_hash.clone();

        let updated = update_memory(
            &paths,
            &initial.id,
            UpdateMemoryRequest {
                title: Some(
                    "Production key sk-proj-abcdefghijklmnopqrstuvwxyz123456".to_string(),
                ),
                content: Some(concat!(
                    "Connect to postgres://app_admin:SuperSecret99!@db.local:5432/panya ",
                    "with ghp_1234567890abcdefghijklmnopqrstuvwxyz"
                )
                .to_string()),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected existing memory to be updated");

        assert_eq!(updated.title, "Production key [REDACTED]");
        assert!(updated
            .content
            .contains("postgres://app_admin:[REDACTED]@db.local:5432/panya"));
        assert!(!updated.content.contains("SuperSecret99!"));
        assert!(!updated.content.contains("ghp_1234567890"));
        assert_ne!(updated.content_hash, original_hash);
        assert_eq!(updated.content_hash, sha256_hex(&updated.content));

        let raw_file = fs::read_to_string(memories_file(&paths)).unwrap();
        assert!(!raw_file.contains("SuperSecret99!"));
        assert!(!raw_file.contains("sk-proj-abcdefghijklmnopqrstuvwxyz123456"));
        assert!(!raw_file.contains("ghp_1234567890abcdefghijklmnopqrstuvwxyz"));
    }

    #[test]
    fn test_update_memory_missing_id_and_empty_content_rejected() {
        let (_dir, paths) = test_paths();

        assert!(update_memory(&paths, "mem-doesnotexist", UpdateMemoryRequest::default())
            .unwrap()
            .is_none());
        assert!(update_memory(&paths, "   ", UpdateMemoryRequest::default())
            .unwrap()
            .is_none());

        let saved = remember(
            &paths,
            RememberRequest {
                content: "Keep this intact".to_string(),
                ..Default::default()
            },
        )
        .unwrap();

        assert!(update_memory(&paths, "mem-missing123", UpdateMemoryRequest::default())
            .unwrap()
            .is_none());

        assert!(update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                content: Some(String::new()),
                ..Default::default()
            },
        )
        .is_err());

        assert!(update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                content: Some("  \n\t ".to_string()),
                ..Default::default()
            },
        )
        .is_err());

        let reloaded = load_all_memories(&paths).unwrap();
        assert_eq!(reloaded.len(), 1);
        assert_eq!(reloaded[0].content, saved.content);
        assert_eq!(reloaded[0].content_hash, saved.content_hash);
        assert_eq!(reloaded[0].updated_at, saved.updated_at);
    }

    #[test]
    fn test_list_tags_with_counts_empty_store() {
        let (_dir, paths) = test_paths();

        assert!(list_tags_with_counts(&paths, None).unwrap().is_empty());
        assert!(list_tags_with_counts(&paths, Some("work"))
            .unwrap()
            .is_empty());

        remember(
            &paths,
            RememberRequest {
                content: "Untagged active note".to_string(),
                namespace: Some("work".to_string()),
                tags: vec!["   ".to_string(), String::new()],
                ..Default::default()
            },
        )
        .unwrap();

        assert!(list_tags_with_counts(&paths, None).unwrap().is_empty());
        assert!(list_tags_with_counts(&paths, Some("work"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_list_tags_with_counts_namespaces_and_exclusions() {
        let (_dir, paths) = test_paths();

        remember(
            &paths,
            RememberRequest {
                content: "Work CLI design note".to_string(),
                namespace: Some("work".to_string()),
                tags: vec![
                    "Rust".to_string(),
                    "  CLI  ".to_string(),
                    "zeta".to_string(),
                    "   ".to_string(),
                ],
                ..Default::default()
            },
        )
        .unwrap();

        let superseded = remember(
            &paths,
            RememberRequest {
                content: "Old architecture decision".to_string(),
                namespace: Some("work".to_string()),
                tags: vec!["rust".to_string(), "superseded-only".to_string()],
                ..Default::default()
            },
        )
        .unwrap();

        let replacement = remember(
            &paths,
            RememberRequest {
                content: "New architecture decision".to_string(),
                namespace: Some("work".to_string()),
                tags: vec!["RUST".to_string(), "alpha".to_string()],
                supersedes: Some(superseded.id),
                ..Default::default()
            },
        )
        .unwrap();

        let expired = remember(
            &paths,
            RememberRequest {
                content: "Temporary sprint reminder".to_string(),
                namespace: Some("work".to_string()),
                tags: vec![
                    "rust".to_string(),
                    "cli".to_string(),
                    "expired-only".to_string(),
                ],
                ttl_days: Some(0),
                ..Default::default()
            },
        )
        .unwrap();

        remember(
            &paths,
            RememberRequest {
                content: "Personal Thai Rust notes".to_string(),
                namespace: Some("personal".to_string()),
                tags: vec![
                    "rust".to_string(),
                    "cli".to_string(),
                    "ภาษาไทย".to_string(),
                ],
                ..Default::default()
            },
        )
        .unwrap();

        // Force `expired` strictly into the past and inject unnormalized duplicate
        // tags on `replacement` to verify per-memory deduplication during aggregation.
        let mut all = load_all_memories(&paths).unwrap();
        for item in &mut all {
            if item.id == expired.id {
                item.expires_at = Some((Utc::now() - Duration::minutes(10)).to_rfc3339());
            } else if item.id == replacement.id {
                item.tags = vec![
                    " RUST ".to_string(),
                    "rust".to_string(),
                    "Alpha".to_string(),
                    "ALPHA".to_string(),
                    "  ".to_string(),
                ];
            }
        }
        save_all_memories(&paths, &all).unwrap();

        let expected_all = vec![
            ("rust".to_string(), 3),
            ("cli".to_string(), 2),
            ("alpha".to_string(), 1),
            ("zeta".to_string(), 1),
            ("ภาษาไทย".to_string(), 1),
        ];
        assert_eq!(list_tags_with_counts(&paths, None).unwrap(), expected_all);
        assert_eq!(
            list_tags_with_counts(&paths, Some("   ")).unwrap(),
            expected_all
        );

        let expected_work = vec![
            ("rust".to_string(), 2),
            ("alpha".to_string(), 1),
            ("cli".to_string(), 1),
            ("zeta".to_string(), 1),
        ];
        assert_eq!(
            list_tags_with_counts(&paths, Some("work")).unwrap(),
            expected_work
        );
        assert_eq!(
            list_tags_with_counts(&paths, Some("WORK")).unwrap(),
            expected_work
        );

        assert_eq!(
            list_tags_with_counts(&paths, Some("personal")).unwrap(),
            vec![
                ("cli".to_string(), 1),
                ("rust".to_string(), 1),
                ("ภาษาไทย".to_string(), 1),
            ]
        );

        assert!(list_tags_with_counts(&paths, Some("nonexistent"))
            .unwrap()
            .is_empty());
    }

    #[test]
    fn test_secret_redaction_in_tags_source_agent_source_ref_and_metadata() {
        let (_dir, paths) = test_paths();

        let openai_key = "sk-proj-abcdefghijklmnopqrstuvwxyz123456";
        let gh_token = "ghp_1234567890abcdefghijklmnopqrstuvwxyz";
        let aws_key = "AKIAIOSFODNN7EXAMPLE";
        let bearer = "Bearer abcdefghij0123456789._~+/-";
        let db_url = "postgres://app_admin:SuperSecret99!@db.local:5432/panya";

        let saved = remember(
            &paths,
            RememberRequest {
                content: "Routine architecture decision".to_string(),
                namespace: Some(format!("proj-{openai_key}")),
                tags: vec![
                    "security".to_string(),
                    gh_token.to_string(),
                    format!("key:{openai_key}"),
                ],
                source_agent: Some(format!("agent-{aws_key}")),
                source_ref: Some(db_url.to_string()),
                metadata: BTreeMap::from([
                    ("project".to_string(), bearer.to_string()),
                    ("token".to_string(), gh_token.to_string()),
                    (format!("k-{aws_key}"), "value".to_string()),
                ]),
                ..Default::default()
            },
        )
        .unwrap();

        assert_eq!(saved.namespace, "proj-[REDACTED]");
        assert_eq!(
            saved.tags,
            vec!["security", "[REDACTED]", "key:[REDACTED]"]
        );
        assert_eq!(saved.source_agent, "agent-[REDACTED]");
        assert_eq!(
            saved.source_ref.as_deref(),
            Some("postgres://app_admin:[REDACTED]@db.local:5432/panya")
        );
        assert_eq!(
            saved.metadata.get("project").map(String::as_str),
            Some("Bearer [REDACTED]")
        );
        assert_eq!(
            saved.metadata.get("token").map(String::as_str),
            Some("[REDACTED]")
        );
        assert_eq!(
            saved.metadata.get("k-[REDACTED]").map(String::as_str),
            Some("value")
        );

        let updated = update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                namespace: Some(format!("ns-{aws_key}")),
                tags: Some(vec![format!("secret-{gh_token}")]),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected memory to update");

        assert_eq!(updated.namespace, "ns-[REDACTED]");
        assert_eq!(updated.tags, vec!["secret-[REDACTED]"]);

        let raw_file = fs::read_to_string(memories_file(&paths)).unwrap();
        for leaked in [openai_key, gh_token, aws_key, "SuperSecret99!", "abcdefghij0123456789"] {
            assert!(
                !raw_file.contains(leaked),
                "raw vault file leaked secret fragment: {leaked}"
            );
        }
    }

    #[test]
    fn test_namespace_validation_rejects_traversal_control_and_oversized() {
        let (_dir, paths) = test_paths();

        let base = remember(
            &paths,
            RememberRequest {
                content: "Valid baseline memory".to_string(),
                namespace: Some("work space".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(base.namespace, "work space");

        // Thai and exact max-length namespaces are allowed.
        let thai_ns = remember(
            &paths,
            RememberRequest {
                content: "Thai namespace memory".to_string(),
                namespace: Some("โปรเจกต์-ไทย".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(thai_ns.namespace, "โปรเจกต์-ไทย");

        let max_ns = "n".repeat(MAX_NAMESPACE_CHARS);
        let max_ns_item = remember(
            &paths,
            RememberRequest {
                content: "Exact max namespace length".to_string(),
                namespace: Some(max_ns.clone()),
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(max_ns_item.namespace, max_ns);

        let oversized_ns = "x".repeat(MAX_NAMESPACE_CHARS + 1);
        let invalid_namespaces = [
            "../etc/passwd",
            "..\\windows",
            "team/sub",
            "team\\sub",
            "..",
            ".",
            "team\0prod",
            "team\n---\nevil: true",
            "team\r\nprod",
            "team\u{2028}prod",
            "team\x1b[31m",
            oversized_ns.as_str(),
        ];

        for bad_ns in invalid_namespaces {
            assert!(
                remember(
                    &paths,
                    RememberRequest {
                        content: "Should be rejected".to_string(),
                        namespace: Some(bad_ns.to_string()),
                        ..Default::default()
                    },
                )
                .is_err(),
                "remember should reject namespace {bad_ns:?}"
            );

            assert!(
                update_memory(
                    &paths,
                    &base.id,
                    UpdateMemoryRequest {
                        namespace: Some(bad_ns.to_string()),
                        ..Default::default()
                    },
                )
                .is_err(),
                "update_memory should reject namespace {bad_ns:?}"
            );
        }

        // Batch containing a traversal namespace writes nothing.
        let count_before = load_all_memories(&paths).unwrap().len();
        assert!(remember_many(
            &paths,
            vec![
                RememberRequest {
                    content: "Batch valid item".to_string(),
                    namespace: Some("clean".to_string()),
                    ..Default::default()
                },
                RememberRequest {
                    content: "Batch bad namespace item".to_string(),
                    namespace: Some("../escape".to_string()),
                    ..Default::default()
                },
            ],
        )
        .is_err());
        assert_eq!(load_all_memories(&paths).unwrap().len(), count_before);
    }

    #[test]
    fn test_oversized_content_tags_and_batch_bounds() {
        let (_dir, paths) = test_paths();

        // Exact 64 KiB content succeeds; 64 KiB + 1 byte is rejected.
        let exact_content = "a".repeat(MAX_MEMORY_CONTENT_BYTES);
        let saved = remember(
            &paths,
            RememberRequest {
                content: exact_content,
                namespace: Some("bounds".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let oversized_content = "a".repeat(MAX_MEMORY_CONTENT_BYTES + 1);
        assert!(remember(
            &paths,
            RememberRequest {
                content: oversized_content.clone(),
                namespace: Some("bounds".to_string()),
                ..Default::default()
            },
        )
        .is_err());
        assert!(update_memory(
            &paths,
            &saved.id,
            UpdateMemoryRequest {
                content: Some(oversized_content),
                ..Default::default()
            },
        )
        .is_err());

        // Exact 64 tags of 128 chars succeed; 65 tags or a 129-char tag fail.
        let exact_tags: Vec<String> = (0..MAX_TAGS_PER_MEMORY)
            .map(|i| format!("tag-{i}"))
            .collect();
        let tagged = remember(
            &paths,
            RememberRequest {
                content: "Max tags boundary check".to_string(),
                namespace: Some("bounds".to_string()),
                tags: exact_tags,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(tagged.tags.len(), MAX_TAGS_PER_MEMORY);

        let too_many_tags: Vec<String> = (0..=MAX_TAGS_PER_MEMORY)
            .map(|i| format!("tag-{i}"))
            .collect();
        assert!(remember(
            &paths,
            RememberRequest {
                content: "Too many tags".to_string(),
                tags: too_many_tags.clone(),
                ..Default::default()
            },
        )
        .is_err());
        assert!(update_memory(
            &paths,
            &tagged.id,
            UpdateMemoryRequest {
                tags: Some(too_many_tags),
                ..Default::default()
            },
        )
        .is_err());

        let exact_len_tag = "t".repeat(MAX_TAG_CHARS);
        assert!(remember(
            &paths,
            RememberRequest {
                content: "Exact max tag length".to_string(),
                tags: vec![exact_len_tag],
                ..Default::default()
            },
        )
        .is_ok());
        assert!(remember(
            &paths,
            RememberRequest {
                content: "Oversized tag".to_string(),
                tags: vec!["t".repeat(MAX_TAG_CHARS + 1)],
                ..Default::default()
            },
        )
        .is_err());

        // remember_many batch > 500 items is rejected without modifying disk.
        let before_batch = load_all_memories(&paths).unwrap().len();
        let oversized_batch: Vec<RememberRequest> = (0..=MAX_REMEMBER_BATCH_SIZE)
            .map(|i| RememberRequest {
                content: format!("Batch item {i}"),
                namespace: Some("batch".to_string()),
                ..Default::default()
            })
            .collect();
        assert!(remember_many(&paths, oversized_batch).is_err());
        assert_eq!(load_all_memories(&paths).unwrap().len(), before_batch);
    }

    #[test]
    fn test_export_memories_markdown_frontmatter_and_injection_safety() {
        let (_dir, paths) = test_paths();

        let now = Utc::now().to_rfc3339();
        let gh_token = "ghp_1234567890abcdefghijklmnopqrstuvwxyz";
        // Simulate a legacy/tampered JSONL record containing frontmatter and Markdown payloads.
        let crafted = MemoryItem {
            id: "mem-inject`1\n## Fake".to_string(),
            content: concat!(
                "Safe intro line\n",
                "---\n",
                "<script>alert(1)</script>\n",
                "[click](javascript:alert(1))\n",
                "Keep Rust Vec<String> intact."
            )
            .to_string(),
            title: "# Fake H1\n---\nTitle <script>x</script> [link](javascript:alert(1))"
                .to_string(),
            kind: MemoryKind::Decision,
            namespace: "evil\"\n---\nadmin: true".to_string(),
            tags: vec![
                "safe-tag".to_string(),
                "bad\n---\n# Injected".to_string(),
                "[evil](javascript:alert(1))".to_string(),
                "<script>bad</script>".to_string(),
                gh_token.to_string(),
            ],
            source_agent: "bot` [x](javascript:alert(1))".to_string(),
            source_ref: Some("ref`\n## Injected".to_string()),
            importance: 0.9,
            pinned: true,
            created_at: now.clone(),
            updated_at: now,
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: sha256_hex("crafted"),
            metadata: BTreeMap::new(),
        };
        save_all_memories(&paths, &[crafted]).unwrap();

        let md = export_memories_markdown(&paths, None).unwrap();
        assert!(md.starts_with("---\n"));

        // Frontmatter must close cleanly at the first `\n---\n` with no injected YAML keys or `---`.
        let rest = md.strip_prefix("---\n").unwrap();
        let (frontmatter, body) = rest
            .split_once("\n---\n")
            .expect("expected single YAML frontmatter block");
        assert!(!frontmatter.contains("---"));
        assert!(!frontmatter.lines().any(|line| line.trim_start().starts_with("admin:")));
        assert!(frontmatter.contains("  - \"evil\\\" - - - admin: true\""));

        // Body must neutralize raw HTML scripts, javascript: links, bare `---` lines, and secrets.
        assert!(!md.contains("<script>"));
        assert!(!md.contains("</script>"));
        assert!(!body.contains("[link](javascript:"));
        assert!(!body.contains("[click](javascript:"));
        assert!(!body.contains("[evil](javascript:"));
        assert!(body.contains("[link]\\(javascript:alert(1))"));
        assert!(body.contains("[click]\\(javascript:alert(1))"));
        assert!(body.contains("``bot` [x](javascript:alert(1))``"));
        assert!(body.contains("``ref` ## Injected``"));
        assert!(!md.contains(gh_token));
        assert!(!body.lines().any(|line| line.trim() == "---"));
        assert!(body.contains("\\---"));
        assert!(body.contains("Keep Rust Vec<String> intact."));
        assert!(body.contains("#safe-tag"));
        assert!(!body.lines().any(|line| line == "## Injected" || line == "## Fake"));

        // Malicious namespace filter parameter must also be safely escaped in YAML frontmatter.
        let filtered =
            export_memories_markdown(&paths, Some("filt\"\n---\nevil: true")).unwrap();
        let filtered_rest = filtered.strip_prefix("---\n").unwrap();
        let (filtered_fm, _) = filtered_rest
            .split_once("\n---\n")
            .expect("expected frontmatter in filtered export");
        assert!(!filtered_fm.contains("---"));
        assert!(!filtered_fm.lines().any(|line| line.trim_start().starts_with("evil:")));
        assert!(filtered_fm.contains("namespace_filter: \"filt\\\" - - - evil: true\""));
    }

    #[test]
    fn test_corrupted_jsonl_recovery_across_read_update_and_forget() {
        let (_dir, paths) = test_paths();

        let m1 = remember(
            &paths,
            RememberRequest {
                title: Some("First valid memory".to_string()),
                content: "Keep first valid memory safe during JSONL recovery".to_string(),
                namespace: Some("recovery".to_string()),
                ..Default::default()
            },
        )
        .unwrap();
        let m2 = remember(
            &paths,
            RememberRequest {
                title: Some("Second valid memory".to_string()),
                content: "Keep second valid memory safe during JSONL recovery".to_string(),
                namespace: Some("recovery".to_string()),
                ..Default::default()
            },
        )
        .unwrap();

        let valid_lines: Vec<String> = fs::read_to_string(memories_file(&paths))
            .unwrap()
            .lines()
            .map(str::to_string)
            .collect();
        assert_eq!(valid_lines.len(), 2);

        // Interleave truncated JSON, garbage text, invalid UTF-8 bytes, and blank lines.
        let mut corrupted: Vec<u8> = Vec::new();
        corrupted.extend_from_slice(b"{\"id\":\"mem-truncated\",\"content\":\"cut off mid-write\n");
        corrupted.extend_from_slice(valid_lines[0].as_bytes());
        corrupted.push(b'\n');
        corrupted.extend_from_slice(b"not-json-at-all\n");
        corrupted.extend_from_slice(b"\xff\xfe{\"id\":\"mem-bad-utf8\",\"content\":\"bad\"}\n");
        corrupted.extend_from_slice(b"   \n");
        corrupted.extend_from_slice(valid_lines[1].as_bytes());
        corrupted.extend_from_slice(b"\n{\"truncated_eof\":");
        fs::write(memories_file(&paths), &corrupted).unwrap();

        // Read paths skip corrupted lines and recover both valid records.
        let loaded = load_all_memories(&paths).unwrap();
        assert_eq!(loaded.len(), 2);
        assert_eq!(loaded[0].id, m1.id);
        assert_eq!(loaded[1].id, m2.id);

        let hits = recall(
            &paths,
            &RecallQuery {
                query: "valid memory".to_string(),
                namespace: Some("recovery".to_string()),
                top_k: 10,
                ..Default::default()
            },
        )
        .unwrap();
        assert_eq!(hits.len(), 2);

        // Re-corrupt before update_memory to verify update preserves valid records.
        fs::write(memories_file(&paths), &corrupted).unwrap();
        let updated = update_memory(
            &paths,
            &m1.id,
            UpdateMemoryRequest {
                title: Some("First updated safely".to_string()),
                ..Default::default()
            },
        )
        .unwrap()
        .expect("expected m1 to be updated");
        assert_eq!(updated.title, "First updated safely");

        let after_update = load_all_memories(&paths).unwrap();
        assert_eq!(after_update.len(), 2);
        assert!(after_update.iter().any(|item| item.id == m2.id));

        // Re-corrupt before forget to verify forget removes only m1 and keeps m2 intact.
        let mut corrupted_again = fs::read(memories_file(&paths)).unwrap();
        corrupted_again.extend_from_slice(b"{\"corrupted_tail\":\n");
        fs::write(memories_file(&paths), &corrupted_again).unwrap();

        assert!(forget(&paths, &m1.id).unwrap());
        let after_forget = load_all_memories(&paths).unwrap();
        assert_eq!(after_forget.len(), 1);
        assert_eq!(after_forget[0].id, m2.id);
        assert_eq!(after_forget[0].content, m2.content);
    }
}
