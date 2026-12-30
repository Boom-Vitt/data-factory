//! Pure-Rust Self-Learning Rules & Lessons Engine (`<store>/brain/drafts.jsonl`).
//!
//! Scans collected AI agent sessions for messages where the user corrected an
//! assistant, extracts candidate standing rules and procedural lessons strictly
//! offline by default (nothing leaves the machine automatically), verifies that
//! every draft carries a verbatim `quote` from the user's actual correction, and
//! keeps drafts isolated in `brain/drafts.jsonl` (invisible to RAG/Recall) until
//! explicitly approved into the Memory Vault via review.

use crate::brain::memory::{list_active_memories, remember, remember_many};
use crate::brain::types::{MemoryItem, MemoryKind, RememberRequest};
use crate::collect::{
    read_bounded_line, read_jsonl_records, BoundedLineRead, MAX_JSONL_LINE_BYTES,
};
use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::rag::tokenizer::tokenize;
use crate::redact::{is_harness_chatter, redact};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, Utc};
use regex::Regex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Component, Path, PathBuf};
use std::sync::OnceLock;
use std::time::SystemTime;
use uuid::Uuid;
use walkdir::WalkDir;

const DRAFTS_FILENAME: &str = "drafts.jsonl";
const LEARNED_FILENAME: &str = "learned.txt";
const EXCLUDE_FILENAME: &str = "exclude.json";
const DEFAULT_SCOPE: &str = "default";
const CLIP_CHARS: usize = 800;
const MAX_USER_CORRECTION_CHARS: usize = 2_000;
const MAX_DRAFT_CONTENT_CHARS: usize = 600;
const MIN_QUOTE_CHARS: usize = 4;
const LOCAL_QUOTE_MAX_CHARS: usize = 240;
const MAX_TITLE_WORDS: usize = 8;
const MAX_TITLE_CHARS: usize = 72;
const MAX_SCOPE_CHARS: usize = 120;
const PREVIEW_LIMIT: usize = 20;
const DUPLICATE_MEMORY_JACCARD_THRESHOLD: f64 = 0.75;
const MAX_BATCH_APPROVE_IDS: usize = 100;

/// Classification of a learning draft extracted from a user correction.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum DraftKind {
    Rule,
    Lesson,
}

impl DraftKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Rule => "rule",
            Self::Lesson => "lesson",
        }
    }
}

/// A detected user correction paired with the preceding assistant reply.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct CorrectionCandidate {
    pub key: String,
    pub source: String,
    pub scope: String,
    pub before: String,
    pub said: String,
    pub folder: Option<String>,
    pub timestamp: String,
}

/// A pending rule or lesson waiting in `brain/drafts.jsonl` for user review.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LearningDraft {
    pub id: String,
    pub key: String,
    pub kind: DraftKind,
    pub title: String,
    pub content: String,
    pub scope: String,
    pub source: String,
    pub quote: String,
    pub folder: Option<String>,
    pub created_at: String,
}

/// Summary returned by a local correction scan / draft generation run.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct LearnScanReport {
    pub total_candidates: usize,
    pub new_drafts_created: usize,
    pub pending_drafts_total: usize,
    pub skipped_already_seen: usize,
    pub candidates_preview: Vec<CorrectionCandidate>,
}

fn correction_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(concat!(
            r"(?i)",
            r"^\W*(?:no|nope|wrong|stop|don['’]t|do not|not (?:that|what|like))\b",
            r"|\b(?:i (?:already )?(?:said|told you|meant)|already said|told you",
            r"|that['’]s (?:wrong|not)|you (?:forgot|missed)",
            r"|instead of|never (?:do|use)|always (?:do|use)|next time|again you)\b",
            r"|^\W*ไม่(?:ใช่|ต้อง|เอา|ๆ)",
            r"|บอก(?:แล้ว|ไปแล้ว)|ผิด(?:แล้ว|อีก)|อย่า|ห้าม|ทำไมยัง|คราวหน้า|ครั้งหน้า|ลืม(?:อีก|แล้ว)|ไม่ได้(?:บอก|ให้|สั่ง)",
        ))
        .expect("valid correction regex")
    })
}

fn rule_kind_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?i)\b(?:always|never)\b|ห้าม|อย่า|เสมอ").expect("valid rule kind regex")
    })
}

fn machine_prompt_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:another claude session sent a message|<teammate-message|──── from:|you have \d+ orchestration|please carry out this task from my|read (?:and fully execute )?/\S+|background \(from the session|you are )",
        )
        .expect("valid machine prompt regex")
    })
}

fn ocr_prompt_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:transcribe|ocr|read) (?:all |the )?text (?:in|from) (?:this|the) (?:image|photo|scan|picture)",
        )
        .expect("valid ocr prompt regex")
    })
}

fn leading_filler_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^(?:(?:no|nope|wrong|stop|wait|hey|actually|sorry|ไม่ใช่|ไม่ๆ|เดี๋ยว|เฮ้ย|ผิดแล้ว|ผิดอีก)[\s,!.:;—–-]+)+",
        )
        .expect("valid leading filler regex")
    })
}

/// Bilingual English + Thai correction detector matching upstream `learn.py`.
pub fn is_correction_message(text: &str) -> bool {
    let collapsed = collapse_whitespace(text);
    if collapsed.is_empty() {
        return false;
    }
    correction_regex().is_match(&collapsed)
}

/// Scan collected sessions (`paths.sessions/*/*.jsonl`) for user corrections,
/// skipping keys already recorded in `brain/learned.txt`, skipping folders listed
/// in `brain/exclude.json`, redacting secrets, and pairing each correction (`said`,
/// capped at 800 chars) with the immediately preceding assistant reply (`before`,
/// capped at 800 chars).
///
/// Returns up to `limit` newest unseen candidates (empty if `limit == 0`).
pub fn scan_corrections(paths: &StorePaths, limit: usize) -> Result<Vec<CorrectionCandidate>> {
    let (candidates, _) = scan_corrections_with_stats(paths, limit)?;
    Ok(candidates)
}

/// Deterministic 100%-offline local rule/lesson drafter.
///
/// Classifies corrections containing `always`/`never`/`ห้าม`/`อย่า`/`เสมอ` as
/// [`DraftKind::Rule`] and all others as [`DraftKind::Lesson`], extracts a
/// concise title (`<= 8` words), attaches an exact verified `quote` from `said`,
/// and deduplicates against existing pending drafts, `brain/learned.txt`, and
/// existing active memories in the same scope (token Jaccard `>= 0.75`).
///
/// Writes to `brain/drafts.jsonl` and `brain/learned.txt` ONLY when `!dry_run`.
pub fn draft_from_corrections_local(
    paths: &StorePaths,
    limit: usize,
    dry_run: bool,
) -> Result<LearnScanReport> {
    let (candidates, mut skipped_already_seen) = scan_corrections_with_stats(paths, limit)?;
    let mut existing_drafts = load_all_drafts(paths)?;
    let existing_keys: HashSet<String> = existing_drafts
        .iter()
        .map(|draft| draft.key.clone())
        .collect();
    let mut existing_fingerprints: HashSet<String> = existing_drafts
        .iter()
        .map(|draft| draft_fingerprint(draft.kind, &draft.scope, &draft.content))
        .collect();
    let active_memory_tokens = if candidates.is_empty() {
        HashMap::new()
    } else {
        load_active_memory_tokens_by_scope(paths)?
    };

    let total_candidates = candidates.len();
    let candidates_preview: Vec<CorrectionCandidate> = candidates
        .iter()
        .take(PREVIEW_LIMIT)
        .cloned()
        .collect();

    let now_str = Utc::now().to_rfc3339();
    let mut new_drafts = Vec::new();
    let mut newly_seen_keys = Vec::new();

    for cand in &candidates {
        if existing_keys.contains(&cand.key) {
            skipped_already_seen += 1;
            continue;
        }
        newly_seen_keys.push(cand.key.clone());

        if let Some(draft) = build_local_draft(cand, &now_str) {
            if is_duplicate_of_active_memory(&draft, &active_memory_tokens) {
                skipped_already_seen += 1;
                continue;
            }
            let fp = draft_fingerprint(draft.kind, &draft.scope, &draft.content);
            if existing_fingerprints.insert(fp) {
                new_drafts.push(draft);
            } else {
                skipped_already_seen += 1;
            }
        }
    }

    if dry_run {
        return Ok(LearnScanReport {
            total_candidates,
            new_drafts_created: 0,
            pending_drafts_total: existing_drafts.len(),
            skipped_already_seen,
            candidates_preview,
        });
    }

    let created = new_drafts.len();
    if !new_drafts.is_empty() {
        existing_drafts.extend(new_drafts);
        save_all_drafts(paths, &existing_drafts)?;
    }
    if !newly_seen_keys.is_empty() {
        append_learned_keys(paths, &newly_seen_keys)?;
    }

    Ok(LearnScanReport {
        total_candidates,
        new_drafts_created: created,
        pending_drafts_total: existing_drafts.len(),
        skipped_already_seen,
        candidates_preview,
    })
}

/// Strictly parse an external (opt-in) JSON array of draft objects and verify
/// every candidate against exact quote containment, secret redaction, and the
/// 600-character content cap.
///
/// Malformed entries or drafts whose `quote` does not appear verbatim inside
/// the referenced candidate's `said` message are silently dropped.
pub fn parse_and_validate_drafts(
    raw_json: &str,
    candidates: &[CorrectionCandidate],
) -> Vec<LearningDraft> {
    if candidates.is_empty() {
        return Vec::new();
    }
    let Some(start) = raw_json.find('[') else {
        return Vec::new();
    };
    let Some(end) = raw_json.rfind(']') else {
        return Vec::new();
    };
    if start >= end {
        return Vec::new();
    }

    let Ok(rows) = serde_json::from_str::<Vec<serde_json::Value>>(&raw_json[start..=end]) else {
        return Vec::new();
    };

    let now_str = Utc::now().to_rfc3339();
    let mut accepted: BTreeMap<usize, LearningDraft> = BTreeMap::new();

    for row in rows {
        let Some(obj) = row.as_object() else {
            continue;
        };
        let Some(n_u64) = obj.get("n").and_then(serde_json::Value::as_u64) else {
            continue;
        };
        let Ok(n) = usize::try_from(n_u64) else {
            continue;
        };
        if !(1..=candidates.len()).contains(&n) {
            continue;
        }

        let raw_kind = obj
            .get("type")
            .or_else(|| obj.get("kind"))
            .and_then(serde_json::Value::as_str)
            .map(str::trim);
        let kind = match raw_kind {
            Some(k) if k.eq_ignore_ascii_case("rule") => DraftKind::Rule,
            Some(k) if k.eq_ignore_ascii_case("lesson") => DraftKind::Lesson,
            _ => continue,
        };

        let Some(raw_title) = obj.get("title").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(raw_content) = obj.get("content").and_then(serde_json::Value::as_str) else {
            continue;
        };
        let Some(raw_quote) = obj.get("quote").and_then(serde_json::Value::as_str) else {
            continue;
        };

        let title = redact(&collapse_whitespace(raw_title));
        let content = redact(&collapse_whitespace(raw_content));
        let quote = redact(&collapse_whitespace(raw_quote));

        if title.is_empty()
            || content.is_empty()
            || content.chars().count() > MAX_DRAFT_CONTENT_CHARS
        {
            continue;
        }

        let candidate = &candidates[n - 1];
        if !verify_exact_quote(&quote, &candidate.said) {
            continue;
        }

        accepted.insert(
            n,
            LearningDraft {
                id: format!("draft-{}", short_uuid()),
                key: candidate.key.clone(),
                kind,
                title,
                content,
                scope: sanitize_scope(&candidate.scope),
                source: candidate.source.clone(),
                quote,
                folder: candidate.folder.clone(),
                created_at: now_str.clone(),
            },
        );
    }

    accepted.into_values().collect()
}

/// List pending drafts waiting in `brain/drafts.jsonl`, optionally filtered by scope.
pub fn list_pending_drafts(
    paths: &StorePaths,
    scope: Option<&str>,
) -> Result<Vec<LearningDraft>> {
    let drafts = load_all_drafts(paths)?;
    let scope_filter = scope.map(str::trim).filter(|s| !s.is_empty());
    Ok(drafts
        .into_iter()
        .filter(|draft| match scope_filter {
            Some(ns) => draft.scope.trim().eq_ignore_ascii_case(ns),
            None => true,
        })
        .collect())
}

/// Approve a pending draft by ID, saving it into the explicit Memory Vault via
/// [`crate::brain::memory::remember`] and atomically removing it from
/// `brain/drafts.jsonl`.
///
/// - [`DraftKind::Rule`] -> `MemoryKind::Decision`, `pinned = true`, tags `["standing_rule", "learned"]`
/// - [`DraftKind::Lesson`] -> `MemoryKind::Procedural`, `pinned = false`, tags `["lesson", "learned"]`
/// - Always stores `quote` and `source` in `metadata`.
pub fn approve_draft(
    paths: &StorePaths,
    draft_id: &str,
    edited_content: Option<&str>,
    edited_title: Option<&str>,
) -> Result<MemoryItem> {
    let target_id = draft_id.trim();
    if target_id.is_empty() {
        bail!("draft_id must not be empty");
    }

    let mut drafts = load_all_drafts(paths)?;
    let Some(pos) = drafts.iter().position(|d| d.id == target_id) else {
        bail!("learning draft not found: {target_id}");
    };
    let draft = drafts[pos].clone();
    let req = build_remember_request_for_draft(&draft, edited_content, edited_title);

    // Persist to Memory Vault before removing the draft so a write error cannot lose it.
    let saved = remember(paths, req)?;
    drafts.remove(pos);
    save_all_drafts(paths, &drafts)?;
    if !draft.key.trim().is_empty() {
        append_learned_keys(paths, &[draft.key])?;
    }

    Ok(saved)
}

/// Approve up to 100 pending drafts by ID in a single batch.
///
/// Blank, duplicate, or unknown draft IDs are skipped cleanly while each valid
/// matching draft is saved into the Memory Vault via [`remember_many`], removed
/// atomically from `brain/drafts.jsonl`, and recorded in `brain/learned.txt`.
pub fn batch_approve_drafts(paths: &StorePaths, draft_ids: &[String]) -> Result<Vec<MemoryItem>> {
    if draft_ids.is_empty() {
        return Ok(Vec::new());
    }
    if draft_ids.len() > MAX_BATCH_APPROVE_IDS {
        bail!(
            "batch_approve_drafts size {} exceeds maximum of {MAX_BATCH_APPROVE_IDS}",
            draft_ids.len()
        );
    }

    let drafts = load_all_drafts(paths)?;
    if drafts.is_empty() {
        return Ok(Vec::new());
    }

    let mut seen_ids: HashSet<&str> = HashSet::new();
    let mut matched_indices = Vec::new();
    for raw_id in draft_ids {
        let target_id = raw_id.trim();
        if target_id.is_empty() || !seen_ids.insert(target_id) {
            continue;
        }
        if let Some(pos) = drafts.iter().position(|d| d.id == target_id) {
            matched_indices.push(pos);
        }
    }

    if matched_indices.is_empty() {
        return Ok(Vec::new());
    }

    let reqs: Vec<RememberRequest> = matched_indices
        .iter()
        .map(|&idx| build_remember_request_for_draft(&drafts[idx], None, None))
        .collect();

    // Persist to Memory Vault before removing drafts so a write error cannot lose them.
    let saved = remember_many(paths, reqs)?;

    let approved_positions: HashSet<usize> = matched_indices.iter().copied().collect();
    let mut remaining = Vec::with_capacity(drafts.len() - approved_positions.len());
    let mut learned_keys = Vec::with_capacity(approved_positions.len());
    for (idx, draft) in drafts.into_iter().enumerate() {
        if approved_positions.contains(&idx) {
            if !draft.key.trim().is_empty() {
                learned_keys.push(draft.key);
            }
        } else {
            remaining.push(draft);
        }
    }

    save_all_drafts(paths, &remaining)?;
    if !learned_keys.is_empty() {
        append_learned_keys(paths, &learned_keys)?;
    }

    Ok(saved)
}

/// Clear all pending drafts (when `scope` is `None` or blank) or only those
/// matching `scope` (case-insensitive), atomically persisting any remaining
/// drafts and returning the number of drafts removed.
pub fn clear_pending_drafts(paths: &StorePaths, scope: Option<&str>) -> Result<usize> {
    let drafts = load_all_drafts(paths)?;
    if drafts.is_empty() {
        return Ok(0);
    }

    let scope_filter = scope.map(str::trim).filter(|s| !s.is_empty());
    let before = drafts.len();
    let kept: Vec<LearningDraft> = match scope_filter {
        Some(ns) => drafts
            .into_iter()
            .filter(|draft| !draft.scope.trim().eq_ignore_ascii_case(ns))
            .collect(),
        None => Vec::new(),
    };

    let removed = before - kept.len();
    if removed > 0 {
        save_all_drafts(paths, &kept)?;
    }
    Ok(removed)
}

/// Export pending learning drafts as a clean, secret-redacted Markdown review
/// checklist in English (`thai = false`) or Thai (`thai = true`), optionally
/// filtered to `scope`.
pub fn export_drafts_review_markdown(
    paths: &StorePaths,
    scope: Option<&str>,
    thai: bool,
) -> Result<String> {
    let drafts = list_pending_drafts(paths, scope)?;
    let scope_filter = scope.map(str::trim).filter(|s| !s.is_empty());
    let scope_label = match scope_filter {
        Some(ns) => redact(&collapse_whitespace(ns)),
        None if thai => "ทั้งหมด".to_string(),
        None => "all".to_string(),
    };

    let mut out = String::new();
    if thai {
        let _ = writeln!(out, "# รายการร่างกฎและบทเรียนรอตรวจสอบ");
    } else {
        let _ = writeln!(out, "# Pending Learning Drafts Review");
    }
    let _ = writeln!(out);

    if drafts.is_empty() {
        if thai {
            let _ = writeln!(
                out,
                "_ไม่มีร่างกฎหรือบทเรียนที่รอตรวจสอบ (ขอบเขต: {scope_label})_"
            );
        } else {
            let _ = writeln!(
                out,
                "_No pending learning drafts to review (scope: {scope_label})._"
            );
        }
        return Ok(out);
    }

    let count = drafts.len();
    if thai {
        let _ = writeln!(
            out,
            "> มีร่างรอตรวจสอบทั้งหมด {count} รายการ (ขอบเขต: {scope_label})"
        );
    } else {
        let noun = if count == 1 { "draft" } else { "drafts" };
        let _ = writeln!(
            out,
            "> {count} pending {noun} awaiting review (scope: {scope_label})."
        );
    }
    let _ = writeln!(out);

    for draft in &drafts {
        let badge = match draft.kind {
            DraftKind::Rule => "RULE",
            DraftKind::Lesson => "LESSON",
        };
        let title = redact(&collapse_whitespace(&draft.title));
        let draft_scope = redact(&collapse_whitespace(&draft.scope));
        let content = redact(&collapse_whitespace(&draft.content));
        let quote = redact(&collapse_whitespace(&draft.quote));
        let id = redact(&collapse_whitespace(&draft.id));
        let source = redact(&collapse_whitespace(&draft.source));

        let _ = writeln!(
            out,
            "- [ ] [{badge}] **{title}** ({draft_scope}) — {content}"
        );
        if source.is_empty() {
            let _ = writeln!(out, "  > \"{quote}\" (`{id}`)");
        } else {
            let _ = writeln!(out, "  > \"{quote}\" (`{id}`, `{source}`)");
        }
    }

    Ok(out)
}

/// Reject and remove a pending draft by ID from `brain/drafts.jsonl`.
/// Returns `Ok(true)` if a draft was removed, or `Ok(false)` if no matching draft existed.
pub fn reject_draft(paths: &StorePaths, draft_id: &str) -> Result<bool> {
    let target_id = draft_id.trim();
    if target_id.is_empty() {
        return Ok(false);
    }

    let mut drafts = load_all_drafts(paths)?;
    let Some(pos) = drafts.iter().position(|d| d.id == target_id) else {
        return Ok(false);
    };
    let removed = drafts.remove(pos);
    save_all_drafts(paths, &drafts)?;
    if !removed.key.trim().is_empty() {
        append_learned_keys(paths, &[removed.key])?;
    }
    Ok(true)
}

/// Remove any pending drafts whose originating `folder` matches or sits inside
/// `excluded_folder`, atomically rewriting `brain/drafts.jsonl` when changed.
/// Returns the number of drafts pruned.
pub fn prune_drafts_for_folder(paths: &StorePaths, excluded_folder: &Path) -> Result<usize> {
    if excluded_folder.as_os_str().is_empty() {
        return Ok(0);
    }

    let drafts = load_all_drafts(paths)?;
    if drafts.is_empty() {
        return Ok(0);
    }

    let before = drafts.len();
    let kept: Vec<LearningDraft> = drafts
        .into_iter()
        .filter(|draft| {
            let Some(folder) = draft.folder.as_deref().map(str::trim).filter(|s| !s.is_empty())
            else {
                return true;
            };
            !path_is_within_folder(Path::new(folder), excluded_folder)
        })
        .collect();

    let pruned = before - kept.len();
    if pruned > 0 {
        save_all_drafts(paths, &kept)?;
    }
    Ok(pruned)
}

// ============================================================================
// Internal Helpers
// ============================================================================

fn build_remember_request_for_draft(
    draft: &LearningDraft,
    edited_content: Option<&str>,
    edited_title: Option<&str>,
) -> RememberRequest {
    let final_content = edited_content
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| redact(&draft.content), redact);
    let final_title = edited_title
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map_or_else(|| redact(&draft.title), redact);

    let (kind, pinned, importance, tags) = match draft.kind {
        DraftKind::Rule => (
            MemoryKind::Decision,
            true,
            0.95,
            vec!["standing_rule".to_string(), "learned".to_string()],
        ),
        DraftKind::Lesson => (
            MemoryKind::Procedural,
            false,
            0.8,
            vec!["lesson".to_string(), "learned".to_string()],
        ),
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("quote".to_string(), draft.quote.clone());
    metadata.insert("source".to_string(), draft.source.clone());
    metadata.insert("draft_id".to_string(), draft.id.clone());
    metadata.insert("draft_kind".to_string(), draft.kind.as_str().to_string());
    if let Some(folder) = draft.folder.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
        metadata.insert("folder".to_string(), folder.to_string());
    }

    RememberRequest {
        content: final_content,
        title: Some(final_title),
        kind: Some(kind),
        namespace: Some(sanitize_scope(&draft.scope)),
        tags,
        source_agent: Some("brain-learn".to_string()),
        source_ref: non_empty_trimmed(&draft.source),
        importance: Some(importance),
        pinned,
        ttl_days: None,
        supersedes: None,
        metadata,
        ..Default::default()
    }
}

fn load_active_memory_tokens_by_scope(
    paths: &StorePaths,
) -> Result<HashMap<String, Vec<HashSet<String>>>> {
    let active = list_active_memories(paths, None)?;
    let mut by_scope: HashMap<String, Vec<HashSet<String>>> = HashMap::new();
    for mem in active {
        let tokens = token_set(&mem.content);
        if tokens.is_empty() {
            continue;
        }
        let scope_key = mem.namespace.trim().to_ascii_lowercase();
        by_scope.entry(scope_key).or_default().push(tokens);
    }
    Ok(by_scope)
}

fn is_duplicate_of_active_memory(
    draft: &LearningDraft,
    active_by_scope: &HashMap<String, Vec<HashSet<String>>>,
) -> bool {
    let scope_key = draft.scope.trim().to_ascii_lowercase();
    let Some(existing_sets) = active_by_scope.get(&scope_key) else {
        return false;
    };
    let draft_tokens = token_set(&draft.content);
    if draft_tokens.is_empty() {
        return false;
    }
    existing_sets.iter().any(|mem_tokens| {
        jaccard_similarity(&draft_tokens, mem_tokens) >= DUPLICATE_MEMORY_JACCARD_THRESHOLD
    })
}

fn token_set(text: &str) -> HashSet<String> {
    tokenize(text).into_iter().collect()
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

fn drafts_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join(DRAFTS_FILENAME)
}

fn learned_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join(LEARNED_FILENAME)
}

fn exclude_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join(EXCLUDE_FILENAME)
}

fn scan_corrections_with_stats(
    paths: &StorePaths,
    limit: usize,
) -> Result<(Vec<CorrectionCandidate>, usize)> {
    if limit == 0 || !paths.sessions.is_dir() {
        return Ok((Vec::new(), 0));
    }

    let mut seen = load_learned_keys(paths)?;
    let excluded_folders = load_excluded_folders(paths);
    let session_files = list_session_files_oldest_first(paths);

    let mut candidates = Vec::new();
    let mut skipped_already_seen = 0usize;

    for (mtime, path) in session_files {
        let file_name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("unknown.jsonl");
        if file_name.starts_with("agent-") {
            continue;
        }

        let records = read_jsonl_records(&path);
        if records.is_empty() {
            continue;
        }

        if !excluded_folders.is_empty()
            && records
                .iter()
                .any(|rec| is_folder_excluded(rec.cwd.as_deref(), &excluded_folders))
        {
            continue;
        }

        let fallback_source = path
            .parent()
            .and_then(|p| p.file_name())
            .and_then(|n| n.to_str())
            .unwrap_or("unknown");
        let fallback_session = path
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("unknown");
        let fallback_ts = DateTime::<Utc>::from(mtime).to_rfc3339();
        let folders = propagate_folders(&records);

        let mut before: Option<String> = None;

        for (rec, effective_folder) in records.iter().zip(folders) {
            if rec.role == "assistant" {
                let cleaned = redact(&collapse_whitespace(&rec.text));
                if !cleaned.is_empty() {
                    before = Some(cleaned);
                }
                continue;
            }

            if rec.role != "user" {
                continue;
            }

            let prev_before = before.take();
            if is_harness_chatter(&rec.text) {
                continue;
            }

            let Some(assistant_reply) = prev_before else {
                continue;
            };

            let user_text = redact(&collapse_whitespace(&rec.text));
            if user_text.is_empty()
                || user_text.chars().count() >= MAX_USER_CORRECTION_CHARS
                || !is_human_correction_turn(&user_text)
            {
                continue;
            }

            if !correction_regex().is_match(&user_text) {
                continue;
            }

            let folder = effective_folder.map(|f| redact(&f));
            let scope = derive_scope(folder.as_deref());
            let key_source = if scope == "default" {
                file_name.to_string()
            } else {
                format!("{file_name}#{scope}")
            };
            let key = correction_key(&key_source, &user_text);
            if !seen.insert(key.clone()) {
                skipped_already_seen += 1;
                continue;
            }

            let source_name = non_empty_trimmed(&rec.source)
                .unwrap_or_else(|| fallback_source.to_string());
            let session_name = non_empty_trimmed(&rec.session)
                .unwrap_or_else(|| fallback_session.to_string());
            let timestamp = rec
                .ts
                .as_deref()
                .and_then(non_empty_trimmed)
                .unwrap_or_else(|| fallback_ts.clone());

            candidates.push(CorrectionCandidate {
                key,
                source: format!("{source_name} {session_name}"),
                scope,
                before: tail_chars(&assistant_reply, CLIP_CHARS),
                said: truncate_chars(&user_text, CLIP_CHARS),
                folder,
                timestamp,
            });
        }
    }

    if candidates.len() > limit {
        let drop_oldest = candidates.len() - limit;
        candidates.drain(..drop_oldest);
    }

    Ok((candidates, skipped_already_seen))
}

fn list_session_files_oldest_first(paths: &StorePaths) -> Vec<(SystemTime, PathBuf)> {
    let mut files: Vec<(SystemTime, PathBuf)> = WalkDir::new(&paths.sessions)
        .min_depth(1)
        .max_depth(2)
        .into_iter()
        .filter_map(Result::ok)
        .map(walkdir::DirEntry::into_path)
        .filter(|p| {
            p.is_file()
                && p.extension().and_then(|e| e.to_str()) == Some("jsonl")
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with('.'))
        })
        .map(|p| {
            let mtime = fs::metadata(&p)
                .and_then(|m| m.modified())
                .unwrap_or(SystemTime::UNIX_EPOCH);
            (mtime, p)
        })
        .collect();

    files.sort_by(|(mt_a, p_a), (mt_b, p_b)| mt_a.cmp(mt_b).then_with(|| p_a.cmp(p_b)));
    files
}

fn propagate_folders(records: &[crate::types::MessageRecord]) -> Vec<Option<String>> {
    let first_known = records
        .iter()
        .find_map(|r| r.cwd.as_deref().and_then(non_empty_trimmed));
    let mut current = first_known;
    let mut out = Vec::with_capacity(records.len());
    for rec in records {
        if let Some(cwd) = rec.cwd.as_deref().and_then(non_empty_trimmed) {
            current = Some(cwd);
        }
        out.push(current.clone());
    }
    out
}

fn is_human_correction_turn(normalized_text: &str) -> bool {
    let lo = normalized_text.to_lowercase();
    if lo.starts_with("this session is being continued") {
        return false;
    }
    if ocr_prompt_regex().is_match(&lo) || machine_prompt_regex().is_match(&lo) {
        return false;
    }
    true
}

fn build_local_draft(cand: &CorrectionCandidate, created_at: &str) -> Option<LearningDraft> {
    let said = redact(&collapse_whitespace(&cand.said));
    let quote = truncate_chars(&said, LOCAL_QUOTE_MAX_CHARS);
    if !verify_exact_quote(&quote, &cand.said) {
        return None;
    }

    let kind = classify_draft_kind(&said);
    let content = redact(&truncate_chars(&said, MAX_DRAFT_CONTENT_CHARS));
    if content.is_empty() {
        return None;
    }

    let title = extract_concise_title(&said);
    if title.is_empty() {
        return None;
    }

    Some(LearningDraft {
        id: format!("draft-{}", short_uuid()),
        key: cand.key.clone(),
        kind,
        title,
        content,
        scope: sanitize_scope(&cand.scope),
        source: cand.source.clone(),
        quote,
        folder: cand.folder.clone(),
        created_at: created_at.to_string(),
    })
}

fn classify_draft_kind(text: &str) -> DraftKind {
    if rule_kind_regex().is_match(text) {
        DraftKind::Rule
    } else {
        DraftKind::Lesson
    }
}

fn extract_concise_title(text: &str) -> String {
    let collapsed = collapse_whitespace(text);
    let stripped = leading_filler_regex().replace(&collapsed, "");
    let base = if stripped.trim().chars().count() >= MIN_QUOTE_CHARS {
        stripped.trim()
    } else {
        collapsed.trim()
    };

    let words_capped: String = base
        .split_whitespace()
        .take(MAX_TITLE_WORDS)
        .collect::<Vec<_>>()
        .join(" ");
    let char_capped = truncate_chars(&words_capped, MAX_TITLE_CHARS);
    let cleaned = char_capped
        .trim()
        .trim_end_matches([',', ';', ':', '.', '-', '–', '—']);
    if cleaned.is_empty() {
        redact(char_capped.trim())
    } else {
        redact(cleaned)
    }
}

fn verify_exact_quote(quote: &str, said: &str) -> bool {
    if quote.chars().count() < MIN_QUOTE_CHARS {
        return false;
    }
    if said.contains(quote) {
        return true;
    }
    let normalized_said = redact(&collapse_whitespace(said));
    normalized_said.contains(quote)
}

fn draft_fingerprint(kind: DraftKind, scope: &str, content: &str) -> String {
    let key = format!(
        "{}|{}|{}",
        kind.as_str(),
        scope.trim().to_ascii_lowercase(),
        collapse_whitespace(content).to_lowercase()
    );
    sha256_hex(&key)
}

fn load_all_drafts(paths: &StorePaths) -> Result<Vec<LearningDraft>> {
    let path = drafts_file(paths);
    let file = match File::open(&path) {
        Ok(file) => file,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to open drafts store {}", path.display()));
        }
    };

    let mut reader = BufReader::new(file);
    let mut drafts = Vec::new();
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
                if let Ok(draft) = serde_json::from_str::<LearningDraft>(trimmed) {
                    drafts.push(draft);
                }
            }
        }
    }
    Ok(drafts)
}

fn save_all_drafts(paths: &StorePaths, drafts: &[LearningDraft]) -> Result<()> {
    let mut buf = String::new();
    for draft in drafts {
        let line = serde_json::to_string(draft).context("failed to serialize learning draft")?;
        buf.push_str(&line);
        buf.push('\n');
    }
    atomic_write(&drafts_file(paths), buf.as_bytes())
}

fn load_learned_keys(paths: &StorePaths) -> Result<HashSet<String>> {
    let path = learned_file(paths);
    let content = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => return Ok(HashSet::new()),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to read learned keys {}", path.display()));
        }
    };
    Ok(content
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_string)
        .collect())
}

fn append_learned_keys(paths: &StorePaths, new_keys: &[String]) -> Result<()> {
    let path = learned_file(paths);
    let existing_text = match fs::read_to_string(&path) {
        Ok(text) => text,
        Err(err) if err.kind() == std::io::ErrorKind::NotFound => String::new(),
        Err(err) => {
            return Err(err)
                .with_context(|| format!("failed to read learned keys {}", path.display()));
        }
    };

    let mut ordered = Vec::new();
    let mut seen = HashSet::new();
    for line in existing_text.lines().map(str::trim).filter(|l| !l.is_empty()) {
        if seen.insert(line.to_string()) {
            ordered.push(line.to_string());
        }
    }

    let mut added_any = false;
    for key in new_keys {
        let trimmed = key.trim();
        if !trimmed.is_empty() && seen.insert(trimmed.to_string()) {
            ordered.push(trimmed.to_string());
            added_any = true;
        }
    }

    if !added_any && path.exists() {
        return Ok(());
    }

    let mut out = String::new();
    for key in &ordered {
        out.push_str(key);
        out.push('\n');
    }
    atomic_write(&path, out.as_bytes())
}

fn load_excluded_folders(paths: &StorePaths) -> Vec<PathBuf> {
    let path = exclude_file(paths);
    let Ok(raw) = fs::read_to_string(&path) else {
        return Vec::new();
    };
    let Ok(val) = serde_json::from_str::<serde_json::Value>(&raw) else {
        return Vec::new();
    };

    let mut out = Vec::new();
    match &val {
        serde_json::Value::Array(items) => extract_folder_entries(items, &mut out),
        serde_json::Value::Object(map) => {
            for key in [
                "folders",
                "excluded",
                "excluded_folders",
                "paths",
                "entries",
                "items",
            ] {
                if let Some(serde_json::Value::Array(items)) = map.get(key) {
                    extract_folder_entries(items, &mut out);
                }
            }
        }
        _ => {}
    }
    out
}

fn extract_folder_entries(items: &[serde_json::Value], out: &mut Vec<PathBuf>) {
    for item in items {
        match item {
            serde_json::Value::String(s) => {
                let trimmed = s.trim();
                if !trimmed.is_empty() {
                    out.push(PathBuf::from(trimmed));
                }
            }
            serde_json::Value::Object(map) => {
                for field in ["path", "folder", "canonical_path", "dir"] {
                    if let Some(trimmed) = map
                        .get(field)
                        .and_then(serde_json::Value::as_str)
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                    {
                        out.push(PathBuf::from(trimmed));
                    }
                }
            }
            _ => {}
        }
    }
}

fn is_folder_excluded(folder: Option<&str>, excluded_folders: &[PathBuf]) -> bool {
    let Some(raw) = folder.map(str::trim).filter(|s| !s.is_empty()) else {
        return false;
    };
    let candidate = Path::new(raw);
    excluded_folders
        .iter()
        .any(|excluded| path_is_within_folder(candidate, excluded))
}

fn path_is_within_folder(candidate: &Path, excluded: &Path) -> bool {
    if candidate.as_os_str().is_empty() || excluded.as_os_str().is_empty() {
        return false;
    }
    let cand_forms = path_forms(candidate);
    let excl_forms = path_forms(excluded);
    cand_forms.iter().any(|cand| {
        excl_forms
            .iter()
            .any(|excl| !excl.as_os_str().is_empty() && cand.starts_with(excl))
    })
}

fn path_forms(path: &Path) -> Vec<PathBuf> {
    let lexical = normalize_lexical(path);
    let mut forms = vec![lexical.clone()];

    if let Ok(canon) = fs::canonicalize(&lexical) {
        if !forms.contains(&canon) {
            forms.push(canon);
        }
        return forms;
    }

    // Resolve symlinks on the deepest existing ancestor (e.g. macOS /var -> /private/var)
    // when checking paths that no longer exist on disk.
    let mut ancestor = lexical.as_path();
    let mut tail_parts = Vec::new();
    while let Some(parent) = ancestor.parent() {
        if let Some(name) = ancestor.file_name() {
            tail_parts.push(name.to_os_string());
        }
        if parent.as_os_str().is_empty() {
            break;
        }
        if let Ok(mut canon_parent) = fs::canonicalize(parent) {
            for part in tail_parts.iter().rev() {
                canon_parent.push(part);
            }
            if !forms.contains(&canon_parent) {
                forms.push(canon_parent);
            }
            break;
        }
        ancestor = parent;
    }

    forms
}

fn normalize_lexical(path: &Path) -> PathBuf {
    let expanded = expand_tilde(path);
    let mut out = PathBuf::new();
    for comp in expanded.components() {
        match comp {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                if !out.pop() {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }
    out
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if s == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    if let Some((rest, home)) = s.strip_prefix("~/").zip(dirs::home_dir()) {
        return home.join(rest);
    }
    path.to_path_buf()
}

fn derive_scope(folder: Option<&str>) -> String {
    let Some(raw) = folder.map(str::trim).filter(|s| !s.is_empty()) else {
        return DEFAULT_SCOPE.to_string();
    };
    let normalized = normalize_lexical(Path::new(raw));
    let basename = normalized
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(raw);
    sanitize_scope(basename)
}

fn sanitize_scope(raw: &str) -> String {
    let cleaned: String = raw
        .trim()
        .chars()
        .filter(|ch| !ch.is_control() && !matches!(ch, '\u{2028}' | '\u{2029}'))
        .map(|ch| if matches!(ch, '/' | '\\') { '-' } else { ch })
        .collect();
    let without_traversal = cleaned.replace("..", "-");
    let trimmed = without_traversal.trim().trim_matches(|c| c == '.' || c == '-');
    if trimmed.is_empty() {
        DEFAULT_SCOPE.to_string()
    } else {
        truncate_chars(&redact(trimmed), MAX_SCOPE_CHARS)
    }
}

fn collapse_whitespace(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    for (idx, part) in text.split_whitespace().enumerate() {
        if idx > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
    out
}

fn is_thai_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

fn tail_chars(s: &str, max_chars: usize) -> String {
    if max_chars == 0 || s.is_empty() {
        return String::new();
    }
    let total = s.chars().count();
    if total <= max_chars {
        return s.to_string();
    }
    let skip = total - max_chars;
    let mut start_byte = s.char_indices().nth(skip).map_or(s.len(), |(idx, _)| idx);
    while let Some(ch) = s[start_byte..]
        .chars()
        .next()
        .filter(|&ch| is_thai_combining_mark(ch))
    {
        start_byte += ch.len_utf8();
    }
    s[start_byte..].to_string()
}

fn correction_key(file_name: &str, normalized_text: &str) -> String {
    let raw = format!("{file_name} {}", normalized_text.to_lowercase());
    sha256_hex(&raw).chars().take(32).collect()
}

fn sha256_hex(input: &str) -> String {
    hex::encode(Sha256::digest(input.as_bytes()))
}

fn short_uuid() -> String {
    Uuid::new_v4().simple().to_string().chars().take(12).collect()
}

fn non_empty_trimmed(value: &str) -> Option<String> {
    let trimmed = value.trim();
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::memory::load_all_memories;
    use crate::types::MessageRecord;
    use tempfile::tempdir;

    fn make_store() -> (tempfile::TempDir, StorePaths) {
        let dir = tempdir().expect("create tempdir");
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().expect("ensure store dirs");
        (dir, paths)
    }

    fn write_session(
        paths: &StorePaths,
        source: &str,
        session: &str,
        records: &[MessageRecord],
    ) -> PathBuf {
        let dir = paths.sessions.join(source);
        fs::create_dir_all(&dir).expect("create session dir");
        let file_path = dir.join(format!("{session}.jsonl"));
        let mut buf = String::new();
        for rec in records {
            buf.push_str(&serde_json::to_string(rec).expect("serialize message"));
            buf.push('\n');
        }
        fs::write(&file_path, buf).expect("write session file");
        file_path
    }

    fn msg(
        source: &str,
        session: &str,
        role: &str,
        text: &str,
        cwd: Option<&str>,
        ts: Option<&str>,
    ) -> MessageRecord {
        MessageRecord {
            source: source.to_string(),
            session: session.to_string(),
            role: role.to_string(),
            text: text.to_string(),
            ts: ts.map(str::to_string),
            model: None,
            cwd: cwd.map(str::to_string),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn test_is_correction_message_english_and_thai() {
        let positive = [
            "No, use pnpm instead of npm",
            "Nope, wrong branch",
            "Wrong! Check the Rust implementation",
            "Stop! Don't touch Cargo.lock",
            "Do not use unwrap() in production code",
            "Not that file, edit src/brain/learn.rs",
            "I already said to keep responses concise",
            "Already said we need atomic writes",
            "Told you to validate the quote verbatim",
            "That's wrong, the delimiter is newline",
            "You forgot to redact API tokens",
            "Use serde_json instead of manual parsing",
            "Please never use fs::write directly here",
            "Always use atomic_write for JSONL files",
            "Next time run the Thai test cases too",
            "Again you skipped the error check",
            "Don’t skip combining marks in Thai",
            "ไม่ใช่แบบนั้นครับ ต้องใช้ atomic_write",
            "ไม่ต้องสร้างไฟล์ใหม่ ให้แก้ที่เดิม",
            "ไม่เอาแบบ mock ให้ใช้ข้อมูลจริง",
            "ไม่ๆ หยุดก่อนเลยครับ",
            "บอกแล้วว่าให้ตอบเป็นภาษาไทย",
            "บอกไปแล้วไงว่าไม่ใช้ npm",
            "ผิดแล้วครับ ต้องใช้ serde_json",
            "ผิดอีกแล้ว ลองตรวจเช็คใหม่",
            "อย่าใช้ unwrap ในโค้ดจริง",
            "ห้ามแก้ไฟล์อื่นนอกจาก learn.rs",
            "ทำไมยังเรียก API ภายนอกอยู่",
            "คราวหน้าช่วยเช็ค UTF-8 ด้วย",
            "ครั้งหน้าไม่ต้องสร้าง wrapper เพิ่ม",
            "ลืมอีกแล้วนะเรื่อง secret redaction",
            "ลืมแล้วเหรอว่าต้อง pin กฎสำคัญ",
            "ไม่ได้บอกให้ลบ draft ทิ้ง",
            "ไม่ได้ให้แก้ไฟล์ config",
            "ไม่ได้สั่งให้รัน cargo",
        ];
        for text in positive {
            assert!(
                is_correction_message(text),
                "expected correction to be detected: {text}"
            );
        }

        let negative = [
            "",
            "   \n\t ",
            "Can you explain how BM25 scoring works?",
            "Please write a helper function for JSONL reading",
            "Thanks, that looks great!",
            "ช่วยอธิบายโครงสร้างของ Second Brain หน่อยครับ",
            "ขอบคุณครับ โค้ดทำงานได้ถูกต้องแล้ว",
            "สร้างฟังก์ชันสำหรับอ่านไฟล์ภาษาไทยให้หน่อย",
        ];
        for text in negative {
            assert!(
                !is_correction_message(text),
                "expected ordinary message not to trigger correction: {text}"
            );
        }
    }

    #[test]
    fn test_scan_corrections_redacts_caps_and_skips_excluded_and_seen() {
        let (dir, paths) = make_store();
        let kept_dir = dir.path().join("projects").join("panyaforge");
        let secret_dir = dir.path().join("projects").join("client-secret");
        fs::create_dir_all(&kept_dir).expect("create kept dir");
        fs::create_dir_all(&secret_dir).expect("create secret dir");

        let exclude_json = serde_json::json!({
            "folders": [secret_dir.to_string_lossy()]
        });
        fs::write(
            paths.brain.join("exclude.json"),
            serde_json::to_string_pretty(&exclude_json).expect("serialize exclude.json"),
        )
        .expect("write exclude.json");

        let long_before = format!("prefix {} suffix-end", "กี้".repeat(450));
        let long_said = format!(
            concat!("No, never leak sk-", "proj-abcdefghijklmnopqrstuvwxyz123456 in logs {}"),
            "ทดสอบ".repeat(250)
        );
        let kept_cwd = kept_dir.to_string_lossy().to_string();
        let secret_cwd = secret_dir.to_string_lossy().to_string();

        write_session(
            &paths,
            "claude-code",
            "sess-main",
            &[
                msg(
                    "claude-code",
                    "sess-main",
                    "assistant",
                    &long_before,
                    Some(&kept_cwd),
                    Some("2026-12-26T10:00:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-main",
                    "user",
                    &long_said,
                    Some(&kept_cwd),
                    Some("2026-12-26T10:01:00Z"),
                ),
            ],
        );

        // Session from an excluded folder must be skipped completely.
        write_session(
            &paths,
            "codex",
            "sess-secret",
            &[
                msg(
                    "codex",
                    "sess-secret",
                    "assistant",
                    "Using secret client data.",
                    Some(&secret_cwd),
                    Some("2026-12-26T10:02:00Z"),
                ),
                msg(
                    "codex",
                    "sess-secret",
                    "user",
                    "Stop! Never use mock data here.",
                    Some(&secret_cwd),
                    Some("2026-12-26T10:03:00Z"),
                ),
            ],
        );

        // Subagent worker transcript (`agent-*.jsonl`) must be skipped.
        write_session(
            &paths,
            "claude-code",
            "agent-worker-1",
            &[
                msg(
                    "claude-code",
                    "agent-worker-1",
                    "assistant",
                    "Running task.",
                    Some(&kept_cwd),
                    None,
                ),
                msg(
                    "claude-code",
                    "agent-worker-1",
                    "user",
                    "No, wrong output from worker.",
                    Some(&kept_cwd),
                    None,
                ),
            ],
        );

        let found = scan_corrections(&paths, 20).expect("scan corrections");
        assert_eq!(found.len(), 1);
        let cand = &found[0];
        assert_eq!(cand.source, "claude-code sess-main");
        assert_eq!(cand.scope, "panyaforge");
        assert_eq!(cand.folder.as_deref(), Some(kept_cwd.as_str()));
        assert!(!cand.said.contains("sk-proj-"));
        assert!(cand.said.contains("[REDACTED]"));
        assert!(cand.before.ends_with("suffix-end"));
        assert!(cand.before.chars().count() <= CLIP_CHARS);
        // `truncate_chars` may include trailing Thai combining marks on the last base char.
        assert!(cand.said.chars().count() <= CLIP_CHARS + 4);

        // Recording the key in learned.txt causes subsequent scans to skip it.
        fs::write(paths.brain.join("learned.txt"), format!("{}\n", cand.key))
            .expect("write learned.txt");
        let after_seen = scan_corrections(&paths, 20).expect("rescan after learned.txt");
        assert!(after_seen.is_empty());
    }

    #[test]
    fn test_draft_from_corrections_local_dry_run_vs_commit() {
        let (_dir, paths) = make_store();
        let cwd = "/workspace/panya-app";

        write_session(
            &paths,
            "claude-code",
            "sess-1",
            &[
                msg(
                    "claude-code",
                    "sess-1",
                    "assistant",
                    "I wrote the file using fs::write.",
                    Some(cwd),
                    Some("2026-12-26T11:00:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-1",
                    "user",
                    "No, always use atomic_write when updating JSONL files",
                    Some(cwd),
                    Some("2026-12-26T11:01:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-1",
                    "assistant",
                    "Added unwrap() on line 42.",
                    Some(cwd),
                    Some("2026-12-26T11:02:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-1",
                    "user",
                    "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอ",
                    Some(cwd),
                    Some("2026-12-26T11:03:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-1",
                    "assistant",
                    "I looked in src/main.rs for memory validation.",
                    Some(cwd),
                    Some("2026-12-26T11:04:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-1",
                    "user",
                    "Wrong file, check src/brain/memory.rs next time",
                    Some(cwd),
                    Some("2026-12-26T11:05:00Z"),
                ),
            ],
        );

        // Dry run inspects candidates without writing drafts.jsonl or learned.txt.
        let dry = draft_from_corrections_local(&paths, 20, true).expect("dry run");
        assert_eq!(dry.total_candidates, 3);
        assert_eq!(dry.new_drafts_created, 0);
        assert_eq!(dry.pending_drafts_total, 0);
        assert_eq!(dry.candidates_preview.len(), 3);
        assert!(!paths.brain.join("drafts.jsonl").exists());
        assert!(!paths.brain.join("learned.txt").exists());

        // Commit writes drafts and records keys in learned.txt.
        let committed = draft_from_corrections_local(&paths, 20, false).expect("commit");
        assert_eq!(committed.total_candidates, 3);
        assert_eq!(committed.new_drafts_created, 3);
        assert_eq!(committed.pending_drafts_total, 3);
        assert_eq!(committed.skipped_already_seen, 0);
        assert!(paths.brain.join("drafts.jsonl").is_file());
        assert!(paths.brain.join("learned.txt").is_file());

        let pending = list_pending_drafts(&paths, Some("panya-app")).expect("list pending");
        assert_eq!(pending.len(), 3);
        assert_eq!(pending[0].kind, DraftKind::Rule);
        assert_eq!(pending[1].kind, DraftKind::Rule);
        assert_eq!(pending[2].kind, DraftKind::Lesson);

        for (draft, cand) in pending.iter().zip(committed.candidates_preview.iter()) {
            assert!(
                draft.title.split_whitespace().count() <= MAX_TITLE_WORDS,
                "title exceeds 8 words: {}",
                draft.title
            );
            assert!(draft.quote.chars().count() >= MIN_QUOTE_CHARS);
            assert!(
                cand.said.contains(&draft.quote),
                "quote {:?} must appear verbatim in {:?}",
                draft.quote,
                cand.said
            );
        }

        // Running again skips all 3 previously seen corrections.
        let repeat = draft_from_corrections_local(&paths, 20, false).expect("repeat commit");
        assert_eq!(repeat.total_candidates, 0);
        assert_eq!(repeat.new_drafts_created, 0);
        assert_eq!(repeat.skipped_already_seen, 3);
        assert_eq!(repeat.pending_drafts_total, 3);
    }

    #[test]
    fn test_parse_and_validate_drafts_rejects_hallucinated_quotes_and_oversized() {
        let candidates = vec![
            CorrectionCandidate {
                key: "k1".to_string(),
                source: "claude-code s1".to_string(),
                scope: "panyaforge".to_string(),
                before: "Ran npm install.".to_string(),
                said: "No, always use pnpm instead of npm in this repo".to_string(),
                folder: Some("/work/panyaforge".to_string()),
                timestamp: "2026-12-26T12:00:00Z".to_string(),
            },
            CorrectionCandidate {
                key: "k2".to_string(),
                source: "codex s2".to_string(),
                scope: "thai-app".to_string(),
                before: "Used plain string split.".to_string(),
                said: "คราวหน้าต้องระวังสระลอยภาษาไทยเวลาตัดคำด้วย".to_string(),
                folder: Some("/work/thai-app".to_string()),
                timestamp: "2026-12-26T12:05:00Z".to_string(),
            },
        ];

        let too_long = "x".repeat(MAX_DRAFT_CONTENT_CHARS + 1);
        let raw_reply = format!(
            "```json\n{}\n```",
            serde_json::json!([
                {
                    "n": 1,
                    "type": "rule",
                    "title": "Use pnpm instead of npm",
                    "content": concat!("Always use pnpm instead of npm; never embed sk-", "proj-abcdefghijklmnopqrstuvwxyz123456."),
                    "quote": "always use pnpm instead of npm"
                },
                {
                    "n": 2,
                    "type": "lesson",
                    "title": "ระวังสระลอยภาษาไทย",
                    "content": "เวลาตัดข้อความภาษาไทยต้องไม่แยกสระหรือวรรณยุกต์ออกจากพยัญชนะต้น",
                    "quote": "ระวังสระลอยภาษาไทยเวลาตัดคำ"
                },
                {
                    "n": 1,
                    "type": "rule",
                    "title": "Hallucinated rule",
                    "content": "Fabricated rule that was never said",
                    "quote": "never touch the database without backup"
                },
                {
                    "n": 1,
                    "type": "lesson",
                    "title": "Too short quote",
                    "content": "Valid content but quote is too short",
                    "quote": "No,"
                },
                {
                    "n": 2,
                    "type": "lesson",
                    "title": "Oversized content",
                    "content": too_long,
                    "quote": "คราวหน้าต้องระวังสระลอยภาษาไทย"
                },
                {
                    "n": 99,
                    "type": "rule",
                    "title": "Out of range",
                    "content": "Should be ignored",
                    "quote": "always use pnpm"
                }
            ])
        );

        let parsed = parse_and_validate_drafts(&raw_reply, &candidates);
        assert_eq!(parsed.len(), 2);

        assert_eq!(parsed[0].kind, DraftKind::Rule);
        assert_eq!(parsed[0].scope, "panyaforge");
        assert_eq!(parsed[0].quote, "always use pnpm instead of npm");
        assert!(!parsed[0].content.contains("sk-proj-"));
        assert!(parsed[0].content.contains("[REDACTED]"));

        assert_eq!(parsed[1].kind, DraftKind::Lesson);
        assert_eq!(parsed[1].scope, "thai-app");
        assert_eq!(parsed[1].quote, "ระวังสระลอยภาษาไทยเวลาตัดคำ");

        // Completely fabricated quote array produces zero drafts.
        let all_hallucinated = r#"[{"n":1,"type":"rule","title":"Fake","content":"Fake rule","quote":"invented quote not present"}]"#;
        assert!(parse_and_validate_drafts(all_hallucinated, &candidates).is_empty());
        assert!(parse_and_validate_drafts("not json at all", &candidates).is_empty());
    }

    #[test]
    fn test_approve_draft_saves_pinned_rule_and_procedural_lesson() {
        let (_dir, paths) = make_store();
        write_session(
            &paths,
            "claude-code",
            "sess-approve",
            &[
                msg(
                    "claude-code",
                    "sess-approve",
                    "assistant",
                    "Modified unrelated files.",
                    Some("/work/forge"),
                    None,
                ),
                msg(
                    "claude-code",
                    "sess-approve",
                    "user",
                    "No, never do edits outside your assigned ownership scope",
                    Some("/work/forge"),
                    None,
                ),
                msg(
                    "claude-code",
                    "sess-approve",
                    "assistant",
                    "Checked the wrong test path.",
                    Some("/work/forge"),
                    None,
                ),
                msg(
                    "claude-code",
                    "sess-approve",
                    "user",
                    "Wrong path, check tests under src/brain next time",
                    Some("/work/forge"),
                    None,
                ),
            ],
        );

        let report = draft_from_corrections_local(&paths, 10, false).expect("draft local");
        assert_eq!(report.new_drafts_created, 2);

        let pending = list_pending_drafts(&paths, None).expect("list pending");
        let rule_draft = pending
            .iter()
            .find(|d| d.kind == DraftKind::Rule)
            .expect("rule draft");
        let lesson_draft = pending
            .iter()
            .find(|d| d.kind == DraftKind::Lesson)
            .expect("lesson draft");

        let rule_mem = approve_draft(&paths, &rule_draft.id, None, None).expect("approve rule");
        assert_eq!(rule_mem.kind, MemoryKind::Decision);
        assert!(rule_mem.pinned);
        assert_eq!(rule_mem.namespace, "forge");
        assert!(rule_mem.tags.iter().any(|t| t == "standing_rule"));
        assert!(rule_mem.tags.iter().any(|t| t == "learned"));
        assert_eq!(
            rule_mem.metadata.get("quote").map(String::as_str),
            Some(rule_draft.quote.as_str())
        );
        assert_eq!(
            rule_mem.metadata.get("source").map(String::as_str),
            Some("claude-code sess-approve")
        );

        let lesson_mem =
            approve_draft(&paths, &lesson_draft.id, None, None).expect("approve lesson");
        assert_eq!(lesson_mem.kind, MemoryKind::Procedural);
        assert!(!lesson_mem.pinned);
        assert!(lesson_mem.tags.iter().any(|t| t == "lesson"));
        assert!(lesson_mem.tags.iter().any(|t| t == "learned"));
        assert_eq!(
            lesson_mem.metadata.get("quote").map(String::as_str),
            Some(lesson_draft.quote.as_str())
        );
        assert_eq!(
            lesson_mem.metadata.get("source").map(String::as_str),
            Some("claude-code sess-approve")
        );

        assert!(list_pending_drafts(&paths, None).expect("empty pending").is_empty());
        assert_eq!(load_all_memories(&paths).expect("load memories").len(), 2);
        assert!(approve_draft(&paths, "draft-missing", None, None).is_err());
    }

    #[test]
    fn test_edit_and_approve_draft_overrides_title_and_content() {
        let (_dir, paths) = make_store();
        write_session(
            &paths,
            "codex",
            "sess-edit",
            &[
                msg("codex", "sess-edit", "assistant", "Used raw write.", Some("/work/app"), None),
                msg(
                    "codex",
                    "sess-edit",
                    "user",
                    "No, always use atomic writes via temp file + rename",
                    Some("/work/app"),
                    None,
                ),
            ],
        );

        draft_from_corrections_local(&paths, 10, false).expect("create draft");
        let draft = list_pending_drafts(&paths, None)
            .expect("list drafts")
            .into_iter()
            .next()
            .expect("one draft");

        let saved = approve_draft(
            &paths,
            &draft.id,
            Some(concat!("Use atomic_write for all JSONL updates; never store ghp", "_1234567890abcdefghijklmnopqrstuvwxyz.")),
            Some("Atomic JSONL Persistence"),
        )
        .expect("edit and approve");

        assert_eq!(saved.title, "Atomic JSONL Persistence");
        assert_eq!(saved.kind, MemoryKind::Decision);
        assert!(saved.pinned);
        assert!(saved.content.contains("Use atomic_write for all JSONL updates"));
        assert!(!saved.content.contains("ghp_"));
        assert!(saved.content.contains("[REDACTED]"));
        assert_eq!(
            saved.metadata.get("quote").map(String::as_str),
            Some(draft.quote.as_str())
        );
        assert!(list_pending_drafts(&paths, None).expect("after approve").is_empty());
    }

    #[test]
    fn test_reject_draft_deletes_without_saving_memory() {
        let (_dir, paths) = make_store();
        write_session(
            &paths,
            "gemini",
            "sess-reject",
            &[
                msg("gemini", "sess-reject", "assistant", "Outputted English.", None, None),
                msg(
                    "gemini",
                    "sess-reject",
                    "user",
                    "ไม่ใช่ครับ ตอบเป็นภาษาไทย",
                    None,
                    None,
                ),
            ],
        );

        draft_from_corrections_local(&paths, 10, false).expect("create draft");
        let draft = list_pending_drafts(&paths, None)
            .expect("list drafts")
            .into_iter()
            .next()
            .expect("one draft");

        assert!(reject_draft(&paths, &draft.id).expect("reject existing"));
        assert!(!reject_draft(&paths, &draft.id).expect("reject second time"));
        assert!(!reject_draft(&paths, "   ").expect("reject blank"));
        assert!(list_pending_drafts(&paths, None).expect("empty drafts").is_empty());
        assert!(load_all_memories(&paths).expect("no memories").is_empty());

        // Rejected key stays in learned.txt so it is not re-proposed on rescan.
        let rescan = draft_from_corrections_local(&paths, 10, false).expect("rescan");
        assert_eq!(rescan.new_drafts_created, 0);
        assert_eq!(rescan.skipped_already_seen, 1);
    }

    #[test]
    fn test_prune_drafts_for_folder_removes_exact_and_nested_only() {
        let (dir, paths) = make_store();
        let secret_root = dir.path().join("secret-client");
        let secret_sub = secret_root.join("backend");
        let sibling_public = dir.path().join("secret-client-public");
        let other_project = dir.path().join("panyaforge");

        for folder in [&secret_root, &secret_sub, &sibling_public, &other_project] {
            fs::create_dir_all(folder).expect("create project folder");
        }

        let drafts = vec![
            LearningDraft {
                id: "draft-1".to_string(),
                key: "k1".to_string(),
                kind: DraftKind::Rule,
                title: "Secret root rule".to_string(),
                content: "Never expose internal client keys".to_string(),
                scope: "secret-client".to_string(),
                source: "claude-code s1".to_string(),
                quote: "Never expose internal client keys".to_string(),
                folder: Some(secret_root.to_string_lossy().to_string()),
                created_at: "2026-12-26T12:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-2".to_string(),
                key: "k2".to_string(),
                kind: DraftKind::Lesson,
                title: "Secret nested lesson".to_string(),
                content: "Check staging DB before migrations".to_string(),
                scope: "backend".to_string(),
                source: "codex s2".to_string(),
                quote: "Check staging DB".to_string(),
                folder: Some(secret_sub.to_string_lossy().to_string()),
                created_at: "2026-12-26T12:01:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-3".to_string(),
                key: "k3".to_string(),
                kind: DraftKind::Rule,
                title: "Sibling public rule".to_string(),
                content: "Always document public APIs".to_string(),
                scope: "secret-client-public".to_string(),
                source: "claude-code s3".to_string(),
                quote: "Always document public APIs".to_string(),
                folder: Some(sibling_public.to_string_lossy().to_string()),
                created_at: "2026-12-26T12:02:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-4".to_string(),
                key: "k4".to_string(),
                kind: DraftKind::Lesson,
                title: "Other project lesson".to_string(),
                content: "Run Thai normalization tests".to_string(),
                scope: "panyaforge".to_string(),
                source: "gemini s4".to_string(),
                quote: "Run Thai normalization tests".to_string(),
                folder: Some(other_project.to_string_lossy().to_string()),
                created_at: "2026-12-26T12:03:00Z".to_string(),
            },
        ];
        save_all_drafts(&paths, &drafts).expect("seed drafts");

        let pruned = prune_drafts_for_folder(&paths, &secret_root).expect("prune secret folder");
        assert_eq!(pruned, 2);

        let remaining = list_pending_drafts(&paths, None).expect("list remaining");
        let remaining_ids: Vec<&str> = remaining.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(remaining_ids, vec!["draft-3", "draft-4"]);

        // Second prune is a clean no-op.
        assert_eq!(
            prune_drafts_for_folder(&paths, &secret_root).expect("second prune"),
            0
        );
    }

    #[test]
    fn test_draft_from_corrections_local_suppresses_duplicates_of_active_memories() {
        let (_dir, paths) = make_store();

        // Seed existing approved active rules in scope `panyaforge` (English + Thai).
        remember(
            &paths,
            RememberRequest {
                content: "Always use atomic_write when updating JSONL files in brain store"
                    .to_string(),
                title: Some("Atomic JSONL writes".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("panyaforge".to_string()),
                tags: vec!["standing_rule".to_string(), "learned".to_string()],
                source_agent: Some("brain-learn".to_string()),
                source_ref: None,
                importance: Some(0.95),
                pinned: true,
                ttl_days: None,
                supersedes: None,
                metadata: BTreeMap::new(),
                ..Default::default()
            },
        )
        .expect("seed english active memory");

        remember(
            &paths,
            RememberRequest {
                content: "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอ"
                    .to_string(),
                title: Some("ห้ามใช้ unwrap".to_string()),
                kind: Some(MemoryKind::Decision),
                namespace: Some("panyaforge".to_string()),
                tags: vec!["standing_rule".to_string(), "learned".to_string()],
                source_agent: Some("brain-learn".to_string()),
                source_ref: None,
                importance: Some(0.95),
                pinned: true,
                ttl_days: None,
                supersedes: None,
                metadata: BTreeMap::new(),
                ..Default::default()
            },
        )
        .expect("seed thai active memory");

        write_session(
            &paths,
            "claude-code",
            "sess-dup",
            &[
                // Duplicate English rule in same scope -> suppressed (Jaccard >= 0.75).
                msg(
                    "claude-code",
                    "sess-dup",
                    "assistant",
                    "Used fs::write directly.",
                    Some("/work/panyaforge"),
                    Some("2026-12-26T13:00:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-dup",
                    "user",
                    "No, always use atomic_write when updating JSONL files in brain store",
                    Some("/work/panyaforge"),
                    Some("2026-12-26T13:01:00Z"),
                ),
                // Duplicate Thai rule in same scope -> suppressed (Jaccard >= 0.75).
                msg(
                    "claude-code",
                    "sess-dup",
                    "assistant",
                    "Added unwrap() here.",
                    Some("/work/panyaforge"),
                    Some("2026-12-26T13:02:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-dup",
                    "user",
                    "ห้ามใช้ unwrap ในโค้ด production ให้จัดการ error ด้วย Result เสมอ",
                    Some("/work/panyaforge"),
                    Some("2026-12-26T13:03:00Z"),
                ),
                // Distinct correction in same scope -> drafted.
                msg(
                    "claude-code",
                    "sess-dup",
                    "assistant",
                    "Edited src/main.rs.",
                    Some("/work/panyaforge"),
                    Some("2026-12-26T13:04:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-dup",
                    "user",
                    "Wrong file, check src/brain/memory.rs for vault validation next time",
                    Some("/work/panyaforge"),
                    Some("2026-12-26T13:05:00Z"),
                ),
                // Same English rule in a different scope -> NOT suppressed.
                msg(
                    "claude-code",
                    "sess-dup",
                    "assistant",
                    "Used fs::write in other repo.",
                    Some("/work/other-repo"),
                    Some("2026-12-26T13:06:00Z"),
                ),
                msg(
                    "claude-code",
                    "sess-dup",
                    "user",
                    "No, always use atomic_write when updating JSONL files in brain store",
                    Some("/work/other-repo"),
                    Some("2026-12-26T13:07:00Z"),
                ),
            ],
        );

        let report = draft_from_corrections_local(&paths, 20, false).expect("draft local");
        assert_eq!(report.total_candidates, 4);
        assert_eq!(report.new_drafts_created, 2);
        assert_eq!(report.skipped_already_seen, 2);
        assert_eq!(report.pending_drafts_total, 2);

        let pending = list_pending_drafts(&paths, None).expect("list pending");
        assert_eq!(pending.len(), 2);
        assert!(pending
            .iter()
            .any(|d| d.scope == "panyaforge" && d.content.contains("src/brain/memory.rs")));
        assert!(pending
            .iter()
            .any(|d| d.scope == "other-repo" && d.content.contains("atomic_write")));
    }

    #[test]
    fn test_batch_approve_drafts_approves_valid_matches_and_enforces_cap() {
        let (_dir, paths) = make_store();
        let drafts = [
            LearningDraft {
                id: "draft-r1".to_string(),
                key: "key-r1".to_string(),
                kind: DraftKind::Rule,
                title: "Use atomic writes".to_string(),
                content: "Always use atomic_write for JSONL persistence".to_string(),
                scope: "panyaforge".to_string(),
                source: "claude-code s1".to_string(),
                quote: "Always use atomic_write".to_string(),
                folder: Some("/work/panyaforge".to_string()),
                created_at: "2026-12-26T14:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-l1".to_string(),
                key: "key-l1".to_string(),
                kind: DraftKind::Lesson,
                title: "Check memory vault path".to_string(),
                content: "Inspect src/brain/memory.rs when debugging recall".to_string(),
                scope: "panyaforge".to_string(),
                source: "codex s2".to_string(),
                quote: "Inspect src/brain/memory.rs".to_string(),
                folder: Some("/work/panyaforge".to_string()),
                created_at: "2026-12-26T14:01:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-keep".to_string(),
                key: "key-keep".to_string(),
                kind: DraftKind::Rule,
                title: "Keep pending".to_string(),
                content: "Never push directly to main".to_string(),
                scope: "other-app".to_string(),
                source: "gemini s3".to_string(),
                quote: "Never push directly to main".to_string(),
                folder: None,
                created_at: "2026-12-26T14:02:00Z".to_string(),
            },
        ];
        save_all_drafts(&paths, &drafts).expect("seed drafts");

        // Empty batch is a clean no-op.
        assert!(batch_approve_drafts(&paths, &[]).expect("empty batch").is_empty());

        // Exceeding 100 IDs is rejected without mutating pending drafts.
        let oversized: Vec<String> = (0..=MAX_BATCH_APPROVE_IDS)
            .map(|i| format!("draft-{i}"))
            .collect();
        let err = batch_approve_drafts(&paths, &oversized).expect_err("oversized batch must fail");
        assert!(err.to_string().contains("100"));
        assert_eq!(list_pending_drafts(&paths, None).expect("still 3").len(), 3);

        // Mixed valid, whitespace-padded, duplicate, blank, and missing IDs.
        let requested = [
            " draft-r1 ".to_string(),
            "draft-missing".to_string(),
            "draft-r1".to_string(),
            "   ".to_string(),
            "draft-l1".to_string(),
        ];
        let saved = batch_approve_drafts(&paths, &requested).expect("batch approve");
        assert_eq!(saved.len(), 2);

        assert_eq!(saved[0].kind, MemoryKind::Decision);
        assert!(saved[0].pinned);
        assert!(saved[0].tags.iter().any(|t| t == "standing_rule"));
        assert_eq!(
            saved[0].metadata.get("quote").map(String::as_str),
            Some("Always use atomic_write")
        );

        assert_eq!(saved[1].kind, MemoryKind::Procedural);
        assert!(!saved[1].pinned);
        assert!(saved[1].tags.iter().any(|t| t == "lesson"));
        assert_eq!(
            saved[1].metadata.get("quote").map(String::as_str),
            Some("Inspect src/brain/memory.rs")
        );

        let remaining = list_pending_drafts(&paths, None).expect("remaining drafts");
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "draft-keep");
        assert_eq!(load_all_memories(&paths).expect("saved memories").len(), 2);

        let learned = load_learned_keys(&paths).expect("load learned keys");
        assert!(learned.contains("key-r1"));
        assert!(learned.contains("key-l1"));
        assert!(!learned.contains("key-keep"));
    }

    #[test]
    fn test_clear_pending_drafts_scoped_and_all() {
        let (_dir, paths) = make_store();
        assert_eq!(clear_pending_drafts(&paths, None).expect("empty clear"), 0);

        let drafts = [
            LearningDraft {
                id: "draft-1".to_string(),
                key: "k1".to_string(),
                kind: DraftKind::Rule,
                title: "Rule 1".to_string(),
                content: "Always check UTF-8 boundaries".to_string(),
                scope: "panyaforge".to_string(),
                source: "claude-code s1".to_string(),
                quote: "Always check UTF-8 boundaries".to_string(),
                folder: None,
                created_at: "2026-12-26T15:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-2".to_string(),
                key: "k2".to_string(),
                kind: DraftKind::Lesson,
                title: "Lesson 2".to_string(),
                content: "Check tokenizer tests".to_string(),
                scope: "PanyaForge".to_string(),
                source: "codex s2".to_string(),
                quote: "Check tokenizer tests".to_string(),
                folder: None,
                created_at: "2026-12-26T15:01:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-3".to_string(),
                key: "k3".to_string(),
                kind: DraftKind::Rule,
                title: "Other scope rule".to_string(),
                content: "Never commit .env files".to_string(),
                scope: "other-app".to_string(),
                source: "gemini s3".to_string(),
                quote: "Never commit .env files".to_string(),
                folder: None,
                created_at: "2026-12-26T15:02:00Z".to_string(),
            },
        ];
        save_all_drafts(&paths, &drafts).expect("seed drafts");

        assert_eq!(
            clear_pending_drafts(&paths, Some("nonexistent")).expect("clear nonexistent"),
            0
        );
        assert_eq!(list_pending_drafts(&paths, None).expect("still 3").len(), 3);

        // Scoped clear removes matching scope case-insensitively and preserves other scopes.
        assert_eq!(
            clear_pending_drafts(&paths, Some("panyaforge")).expect("clear scoped"),
            2
        );
        let remaining = list_pending_drafts(&paths, None).expect("remaining after scoped clear");
        assert_eq!(remaining.len(), 1);
        assert_eq!(remaining[0].id, "draft-3");

        // Unscoped clear removes all remaining drafts.
        assert_eq!(clear_pending_drafts(&paths, None).expect("clear all"), 1);
        assert!(list_pending_drafts(&paths, None)
            .expect("empty after clear all")
            .is_empty());
        assert_eq!(clear_pending_drafts(&paths, None).expect("clear empty again"), 0);
    }

    #[test]
    fn test_export_drafts_review_markdown_en_th_and_redaction() {
        let (_dir, paths) = make_store();

        let empty_en = export_drafts_review_markdown(&paths, None, false).expect("empty en");
        assert!(empty_en.contains("# Pending Learning Drafts Review"));
        assert!(empty_en.contains("_No pending learning drafts to review (scope: all)._"));

        let empty_th = export_drafts_review_markdown(&paths, None, true).expect("empty th");
        assert!(empty_th.contains("# รายการร่างกฎและบทเรียนรอตรวจสอบ"));
        assert!(empty_th.contains("_ไม่มีร่างกฎหรือบทเรียนที่รอตรวจสอบ (ขอบเขต: ทั้งหมด)_"));

        let drafts = [
            LearningDraft {
                id: "draft-sec-1".to_string(),
                key: "ks1".to_string(),
                kind: DraftKind::Rule,
                title: "Never log OpenAI keys".to_string(),
                content: concat!("Never print sk-", "proj-abcdefghijklmnopqrstuvwxyz123456 in debug logs")
                    .to_string(),
                scope: "panyaforge".to_string(),
                source: "claude-code s1".to_string(),
                quote: concat!("Never print sk-", "proj-abcdefghijklmnopqrstuvwxyz123456").to_string(),
                folder: Some("/work/panyaforge".to_string()),
                created_at: "2026-12-26T16:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-sec-2".to_string(),
                key: "ks2".to_string(),
                kind: DraftKind::Lesson,
                title: concat!("Rotate GitHub token ghp", "_1234567890abcdefghijklmnopqrstuvwxyz").to_string(),
                content: "Check token scope before calling API".to_string(),
                scope: "other-app".to_string(),
                source: "codex s2".to_string(),
                quote: "Check token scope before calling API".to_string(),
                folder: None,
                created_at: "2026-12-26T16:01:00Z".to_string(),
            },
        ];
        save_all_drafts(&paths, &drafts).expect("seed drafts");

        let md_en = export_drafts_review_markdown(&paths, None, false).expect("export en");
        assert!(md_en.contains("# Pending Learning Drafts Review"));
        assert!(md_en.contains("> 2 pending drafts awaiting review (scope: all)."));
        assert!(md_en.contains("- [ ] [RULE] **Never log OpenAI keys** (panyaforge) — "));
        assert!(md_en.contains("- [ ] [LESSON] **Rotate GitHub token [REDACTED]** (other-app) — Check token scope before calling API"));
        assert!(md_en.contains("  > \"Never print [REDACTED]\" (`draft-sec-1`, `claude-code s1`)"));
        assert!(!md_en.contains("sk-proj-"));
        assert!(!md_en.contains("ghp_"));
        assert!(md_en.contains("[REDACTED]"));

        let md_th =
            export_drafts_review_markdown(&paths, Some("panyaforge"), true).expect("export th");
        assert!(md_th.contains("# รายการร่างกฎและบทเรียนรอตรวจสอบ"));
        assert!(md_th.contains("> มีร่างรอตรวจสอบทั้งหมด 1 รายการ (ขอบเขต: panyaforge)"));
        assert!(md_th.contains("- [ ] [RULE] **Never log OpenAI keys** (panyaforge) — "));
        assert!(!md_th.contains("[LESSON]"));
        assert!(!md_th.contains("other-app"));
        assert!(!md_th.contains("sk-proj-"));
        assert!(md_th.contains("[REDACTED]"));
    }
}
