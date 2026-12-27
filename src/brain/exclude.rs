//! Pure-Rust Folder Exclusion Engine for the Second Brain (`<store>/brain/exclude.json`).
//!
//! Keeps sensitive folders out of collection, ingestion, and search while preserving
//! user-authored explicit memories. Supports atomic JSON persistence, read-compat
//! with legacy newline-delimited `<store>/exclude.txt`, strict path component
//! boundary matching, and macOS `/var` <-> `/private/var` canonicalization.

use crate::brain::ingest::{chunks_file, documents_file, load_chunks, load_documents};
use crate::brain::memory::load_all_memories;
use crate::brain::types::BrainDocKind;
use crate::config::{atomic_write, StorePaths};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashSet, VecDeque};
use std::env;
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use unicode_normalization::UnicodeNormalization;

const MAX_EXCLUDE_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_AUX_PURGE_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_SYMLINK_FOLLOWS: usize = 40;

/// Persisted exclusion list stored atomically at `<paths.brain>/exclude.json`.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludeList {
    #[serde(default)]
    pub folders: Vec<String>,
    #[serde(default)]
    pub updated_at: String,
}

/// Public view of an excluded folder entry with its recorded timestamp.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludeEntry {
    pub path: String,
    pub added_at: String,
}

/// Summary returned by [`purge_excluded_from_brain`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ExcludePurgeReport {
    pub folder: String,
    pub docs_removed: usize,
    pub chunks_removed: usize,
    pub quoting_memories: Vec<String>,
}

/// Full summary returned by [`purge_excluded_everywhere`].
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct DeepExcludePurgeReport {
    pub folder: String,
    pub docs_removed: usize,
    pub chunks_removed: usize,
    pub rag_chunks_evicted: usize,
    pub drafts_removed: usize,
    pub quoting_memories: Vec<String>,
}

/// Canonical JSON storage path for excluded folders (`<paths.brain>/exclude.json`).
pub fn exclude_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join("exclude.json")
}

fn legacy_exclude_txt_file(paths: &StorePaths) -> PathBuf {
    paths.root.join("exclude.txt")
}

/// List all excluded folders as sorted, deduplicated canonical path strings.
///
/// Reads `<paths.brain>/exclude.json` and also merges any valid entries from a
/// legacy newline-delimited `<paths.root>/exclude.txt` if present.
pub fn list_excluded_folders(paths: &StorePaths) -> Result<Vec<String>> {
    let json_list = load_exclude_json(paths)?;
    let txt_folders = load_legacy_exclude_txt(paths)?;
    Ok(merge_dedup_sorted(&json_list.folders, &txt_folders))
}

/// List all excluded folders paired with the exclusion list's timestamp.
pub fn list_excluded_entries(paths: &StorePaths) -> Result<Vec<ExcludeEntry>> {
    let json_list = load_exclude_json(paths)?;
    let txt_folders = load_legacy_exclude_txt(paths)?;
    let folders = merge_dedup_sorted(&json_list.folders, &txt_folders);
    let added_at = json_list.updated_at;
    Ok(folders
        .into_iter()
        .map(|path| ExcludeEntry {
            path,
            added_at: added_at.clone(),
        })
        .collect())
}

/// Add a folder to the exclusion list and persist atomically to `exclude.json`.
///
/// Rejects empty/whitespace-only paths and paths containing control characters
/// (`\0`, `\r`, `\n`, and other C0/DEL/C1 control characters) or Unicode
/// bidirectional override/isolate controls. Resolves symlinks
/// and macOS `/var` <-> `/private/var` aliases cleanly when the path or any
/// ancestor exists on disk. Returns the updated sorted, deduplicated list.
pub fn add_excluded_folder(paths: &StorePaths, folder: &Path) -> Result<Vec<String>> {
    validate_folder_input(folder)?;
    let normalized = normalize_folder_path(folder)?;
    let json_list = load_exclude_json(paths)?;
    let txt_folders = load_legacy_exclude_txt(paths)?;

    let mut folders = merge_dedup_sorted(&json_list.folders, &txt_folders);
    let target_cmp = comparison_path(Path::new(&normalized));
    let already_present = folders
        .iter()
        .any(|existing| comparison_path(Path::new(existing)) == target_cmp);

    let file = exclude_file(paths);
    if !already_present {
        folders.push(normalized);
        folders = dedup_sorted(folders);
        save_exclude_json(&file, &folders)?;
    } else if !file.exists() {
        save_exclude_json(&file, &folders)?;
    }

    Ok(folders)
}

/// Remove a folder from the exclusion list (matching canonicalized/normalized paths).
///
/// Returns `Ok(true)` if a matching folder was removed, or `Ok(false)` if it was not
/// present. Also cleans matching lines out of legacy `<paths.root>/exclude.txt` if
/// present so removed entries do not reappear on subsequent reads.
pub fn remove_excluded_folder(paths: &StorePaths, folder: &Path) -> Result<bool> {
    validate_folder_input(folder)?;
    let normalized = normalize_folder_path(folder)?;
    let target_cmp = comparison_path(Path::new(&normalized));

    let json_path = exclude_file(paths);
    let json_exists = json_path.exists();
    let json_list = load_exclude_json(paths)?;
    let mut kept_json = Vec::with_capacity(json_list.folders.len());
    let mut removed_from_json = false;

    for raw in json_list.folders {
        match normalize_folder_path(Path::new(&raw)) {
            Ok(norm) if comparison_path(Path::new(&norm)) == target_cmp => {
                removed_from_json = true;
            }
            Ok(norm) => kept_json.push(norm),
            Err(_) => {
                if comparison_path(Path::new(&raw)) == target_cmp {
                    removed_from_json = true;
                }
            }
        }
    }

    let removed_from_txt = remove_from_legacy_exclude_txt(paths, &target_cmp)?;

    if !removed_from_json && !removed_from_txt {
        return Ok(false);
    }

    if removed_from_json || json_exists {
        let updated = dedup_sorted(kept_json);
        save_exclude_json(&json_path, &updated)?;
    }

    Ok(true)
}

/// Check whether `candidate` falls inside any excluded folder configured for `paths`.
pub fn is_path_excluded(paths: &StorePaths, candidate: &Path) -> bool {
    let Ok(excluded) = list_excluded_folders(paths) else {
        return false;
    };
    is_path_excluded_against(&excluded, candidate)
}

/// Check whether `candidate` falls inside any folder in `excluded` using strict
/// path-component boundary matching (`Path::starts_with`).
///
/// For example, excluding `/tmp/app` matches `/tmp/app` and `/tmp/app/file.rs`,
/// but does NOT match `/tmp/app2` or `/tmp/app2/file.rs`. Canonicalizes existing
/// paths and ancestors (handling macOS `/var` <-> `/private/var` and symlinks),
/// using case-insensitive comparison on macOS/Windows and case-sensitive on Linux.
pub fn is_path_excluded_against(excluded: &[String], candidate: &Path) -> bool {
    if excluded.is_empty() {
        return false;
    }
    let Ok(norm_candidate) = normalize_folder_path(candidate) else {
        return false;
    };
    let cand_cmp = comparison_path(Path::new(&norm_candidate));
    if cand_cmp.as_os_str().is_empty() {
        return false;
    }

    for raw_excl in excluded {
        let excl_path = Path::new(raw_excl);
        if path_contains_control_chars(excl_path) {
            continue;
        }
        let Ok(norm_excl) = normalize_folder_path(excl_path) else {
            continue;
        };
        let excl_cmp = comparison_path(Path::new(&norm_excl));
        if excl_cmp.as_os_str().is_empty() {
            continue;
        }
        if cand_cmp.starts_with(&excl_cmp) {
            return true;
        }
    }

    false
}

/// Purge previously-ingested documents and chunks whose source falls inside `folder`
/// from `documents.jsonl` and `chunks.jsonl`, while preserving user explicit memories.
///
/// Scans `memories.jsonl` for any memory whose `source_ref` points inside `folder`
/// and reports their IDs/titles in `ExcludePurgeReport::quoting_memories` without
/// deleting them.
pub fn purge_excluded_from_brain(paths: &StorePaths, folder: &Path) -> Result<ExcludePurgeReport> {
    let (report, _, _) = purge_excluded_from_brain_inner(paths, folder)?;
    Ok(report)
}

/// Record `folder` into `exclude.json` and purge all derived artifacts belonging to
/// `folder` across the Second Brain store:
/// - `documents.jsonl` and `chunks.jsonl`
/// - persisted BM25F and dense vector RAG indexes (plus `stats.json`)
/// - pending learning drafts in `drafts.jsonl`
/// - matching records in `evals/retrieval_feedback.jsonl` and `brain/blackboard.json`
///   that reference evicted chunk IDs or paths inside `folder` (without altering the
///   existing [`DeepExcludePurgeReport`] count fields)
/// - persisted `graph/graph.json`, `graph/hippo_dual_graph.json`,
///   `graph/synaptic_weights.json`, `rag/raptor_tree.json`, and
///   `graph/code_impact.json` when present on disk
///
/// Preserves user-authored explicit memories in `memories.jsonl` (and their
/// `memdoc:` mirrors), returning any memories whose `source_ref` points inside
/// `folder` in [`DeepExcludePurgeReport::quoting_memories`].
pub fn purge_excluded_everywhere(
    paths: &StorePaths,
    folder: &Path,
) -> Result<DeepExcludePurgeReport> {
    add_excluded_folder(paths, folder)?;

    let (brain_report, removed_chunk_ids, removed_doc_ids) =
        purge_excluded_from_brain_inner(paths, folder)?;

    let mut rag_chunks_evicted = 0usize;
    for chunk_id in &removed_chunk_ids {
        if crate::rag::remove_chunk_from_indexes(paths, chunk_id)? {
            rag_chunks_evicted += 1;
        }
    }

    let mut drafts_removed =
        crate::brain::learn::prune_drafts_for_folder(paths, Path::new(&brain_report.folder))?;
    drafts_removed += prune_remaining_excluded_drafts(paths, &brain_report.folder)?;

    prune_excluded_retrieval_feedback(paths, &brain_report.folder, &removed_chunk_ids)?;
    prune_excluded_blackboard_entries(paths, &brain_report.folder)?;
    prune_excluded_graph(
        paths,
        &brain_report.folder,
        &removed_doc_ids,
        &removed_chunk_ids,
    )?;
    let purged_hippo_ids =
        prune_excluded_hippo_dual_graph(paths, &brain_report.folder, &removed_doc_ids)?;
    prune_excluded_synaptic_weights(
        paths,
        &brain_report.folder,
        &removed_doc_ids,
        &removed_chunk_ids,
        &purged_hippo_ids,
    )?;
    refresh_raptor_tree_after_purge(paths)?;
    prune_excluded_code_impact(paths, &brain_report.folder)?;

    Ok(DeepExcludePurgeReport {
        folder: brain_report.folder,
        docs_removed: brain_report.docs_removed,
        chunks_removed: brain_report.chunks_removed,
        rag_chunks_evicted,
        drafts_removed,
        quoting_memories: brain_report.quoting_memories,
    })
}

fn candidate_path_matches_excluded(raw: &str, target: &[String]) -> bool {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return false;
    }
    extract_local_path_ref(trimmed).is_some_and(|path| is_path_excluded_against(target, &path))
}

pub(crate) fn text_references_excluded_folder(text: &str, target: &[String]) -> bool {
    let trimmed = text.trim();
    if trimmed.is_empty() || target.is_empty() {
        return false;
    }

    if candidate_path_matches_excluded(trimmed, target) {
        return true;
    }

    for quote in ['"', '\'', '`'] {
        if trimmed.contains(quote)
            && trimmed
                .split(quote)
                .skip(1)
                .step_by(2)
                .any(|segment| candidate_path_matches_excluded(segment, target))
        {
            return true;
        }
    }

    let trim_lead = |ch: char| {
        is_bidi_control(ch) || matches!(ch, '"' | '\'' | '`' | '(' | '[' | '{' | '<')
    };
    let trim_trail = |ch: char| {
        is_bidi_control(ch)
            || matches!(ch, '"' | '\'' | '`' | ')' | ']' | '}' | '>' | ',' | ';' | ':')
    };

    for token in trimmed.split_whitespace() {
        let cleaned = token.trim_start_matches(trim_lead).trim_end_matches(trim_trail);
        if cleaned.is_empty() {
            continue;
        }

        let check_candidate = |cand: &str| -> bool {
            let cand = cand.trim_start_matches(trim_lead).trim_end_matches(trim_trail);
            candidate_path_matches_excluded(cand, target)
                || cand
                    .strip_suffix('.')
                    .is_some_and(|without_dot| candidate_path_matches_excluded(without_dot, target))
        };

        if check_candidate(cleaned) {
            return true;
        }

        if cleaned
            .find("file://")
            .is_some_and(|pos| pos > 0 && check_candidate(&cleaned[pos..]))
        {
            return true;
        }

        if !cleaned.contains("://") {
            if cleaned
                .split_once('=')
                .is_some_and(|(_, rhs)| check_candidate(rhs))
            {
                return true;
            }
            if cleaned.split_once(':').is_some_and(|(lhs, rhs)| {
                let is_windows_drive = lhs.len() == 1 && lhs.as_bytes()[0].is_ascii_alphabetic();
                !is_windows_drive && check_candidate(rhs)
            }) {
                return true;
            }
        }
    }

    false
}

fn json_value_references_excluded(
    value: &serde_json::Value,
    target: &[String],
    removed_chunk_ids: Option<&BTreeSet<String>>,
    text_fields: &[&str],
    list_fields: &[&str],
) -> bool {
    let Some(obj) = value.as_object() else {
        return false;
    };

    if let Some(removed_ids) = removed_chunk_ids.filter(|ids| !ids.is_empty()) {
        for field in ["correct_chunk_ids", "wrong_chunk_ids"] {
            let references_removed_chunk = obj
                .get(field)
                .and_then(serde_json::Value::as_array)
                .is_some_and(|arr| {
                    arr.iter()
                        .filter_map(serde_json::Value::as_str)
                        .any(|id| removed_ids.contains(id))
                });
            if references_removed_chunk {
                return true;
            }
        }
    }

    for &field in text_fields {
        let matches_text = obj
            .get(field)
            .and_then(serde_json::Value::as_str)
            .is_some_and(|s| text_references_excluded_folder(s, target));
        if matches_text {
            return true;
        }
    }

    for &field in list_fields {
        let matches_list = obj
            .get(field)
            .and_then(serde_json::Value::as_array)
            .is_some_and(|arr| {
                arr.iter()
                    .filter_map(serde_json::Value::as_str)
                    .any(|s| text_references_excluded_folder(s, target))
            });
        if matches_list {
            return true;
        }
    }

    false
}

fn prune_excluded_retrieval_feedback(
    paths: &StorePaths,
    normalized_folder: &str,
    removed_chunk_ids: &BTreeSet<String>,
) -> Result<()> {
    let path = paths.evals.join("retrieval_feedback.jsonl");
    let Some(raw) = read_optional_bounded_string(&path, MAX_AUX_PURGE_FILE_BYTES)? else {
        return Ok(());
    };
    if raw.trim().is_empty() {
        return Ok(());
    }

    const FEEDBACK_TEXT_FIELDS: &[&str] = &[
        "note",
        "source",
        "source_path",
        "content",
        "query",
        "expected_answer",
        "bad_answer",
    ];
    let target = [normalized_folder.to_string()];
    let mut kept_lines: Vec<&str> = Vec::new();
    let mut removed = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        match serde_json::from_str::<serde_json::Value>(trimmed) {
            Ok(val)
                if json_value_references_excluded(
                    &val,
                    &target,
                    Some(removed_chunk_ids),
                    FEEDBACK_TEXT_FIELDS,
                    &[],
                ) =>
            {
                removed += 1;
            }
            _ => kept_lines.push(line),
        }
    }

    if removed > 0 {
        let mut buf = kept_lines.join("\n");
        if !buf.is_empty() {
            buf.push('\n');
        }
        atomic_write(&path, buf.as_bytes()).with_context(|| {
            format!(
                "failed to update retrieval feedback store {}",
                path.display()
            )
        })?;
    }

    Ok(())
}

fn prune_excluded_blackboard_entries(paths: &StorePaths, normalized_folder: &str) -> Result<()> {
    let path = paths.brain.join("blackboard.json");
    let Some(raw) = read_optional_bounded_string(&path, MAX_AUX_PURGE_FILE_BYTES)? else {
        return Ok(());
    };
    if raw.trim().is_empty() {
        return Ok(());
    }

    let Ok(entries) = serde_json::from_str::<Vec<serde_json::Value>>(&raw) else {
        return Ok(());
    };

    const BLACKBOARD_TEXT_FIELDS: &[&str] = &[
        "title",
        "content",
        "note",
        "source",
        "source_path",
        "scope",
    ];
    const BLACKBOARD_LIST_FIELDS: &[&str] = &["tags"];

    let target = [normalized_folder.to_string()];
    let before = entries.len();
    let kept: Vec<serde_json::Value> = entries
        .into_iter()
        .filter(|entry| {
            !json_value_references_excluded(
                entry,
                &target,
                None,
                BLACKBOARD_TEXT_FIELDS,
                BLACKBOARD_LIST_FIELDS,
            )
        })
        .collect();

    if kept.len() < before {
        let json = serde_json::to_string_pretty(&kept)
            .context("failed to serialize pruned blackboard store")?;
        atomic_write(&path, json.as_bytes())
            .with_context(|| format!("failed to update blackboard store {}", path.display()))?;
    }

    Ok(())
}

fn prune_remaining_excluded_drafts(paths: &StorePaths, normalized_folder: &str) -> Result<usize> {
    let drafts = crate::brain::learn::list_pending_drafts(paths, None)?;
    if drafts.is_empty() {
        return Ok(0);
    }

    let target = [normalized_folder.to_string()];
    let before = drafts.len();
    let kept: Vec<_> = drafts
        .into_iter()
        .filter(|draft| {
            let Some(raw_folder) = draft
                .folder
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty())
            else {
                return true;
            };
            let Some(path) = extract_local_path_ref(raw_folder)
                .or_else(|| (!raw_folder.contains("://")).then(|| PathBuf::from(raw_folder)))
            else {
                return true;
            };
            !is_path_excluded_against(&target, &path)
        })
        .collect();

    let pruned = before - kept.len();
    if pruned > 0 {
        save_jsonl_atomic(&paths.brain.join("drafts.jsonl"), &kept)?;
    }
    Ok(pruned)
}

fn prune_excluded_graph(
    paths: &StorePaths,
    normalized_folder: &str,
    removed_doc_ids: &[String],
    removed_chunk_ids: &BTreeSet<String>,
) -> Result<()> {
    let graph_path = crate::graphrag::graph::graph_file_path(paths);
    if !graph_path.exists() {
        return Ok(());
    }
    if fs::metadata(&graph_path).is_ok_and(|meta| meta.len() == 0) {
        return Ok(());
    }

    if !removed_doc_ids.is_empty() {
        crate::graphrag::patch::patch_graph_for_changed_docs(paths, &[], removed_doc_ids)?;
    }

    let Some(mut snapshot) = crate::graphrag::graph::load_graph(paths)? else {
        return Ok(());
    };

    let target = [normalized_folder.to_string()];

    let kept_doc_ids: HashSet<String> = load_documents(paths)?
        .into_iter()
        .map(|doc| doc.id)
        .collect();
    let mut extra_removed_doc_ids: BTreeSet<String> = BTreeSet::new();
    for entity in &snapshot.entities {
        let references_excluded = text_references_excluded_folder(&entity.name, &target)
            || text_references_excluded_folder(&entity.canonical_key, &target)
            || text_references_excluded_folder(&entity.description, &target)
            || entity
                .aliases
                .iter()
                .any(|alias| text_references_excluded_folder(alias, &target))
            || entity
                .source_chunk_ids
                .iter()
                .any(|chunk_id| removed_chunk_ids.contains(chunk_id));
        if references_excluded {
            for doc_id in &entity.source_doc_ids {
                let trimmed = doc_id.trim();
                if !trimmed.is_empty() && !kept_doc_ids.contains(trimmed) {
                    extra_removed_doc_ids.insert(trimmed.to_string());
                }
            }
        }
    }
    if !extra_removed_doc_ids.is_empty() {
        let extra_vec: Vec<String> = extra_removed_doc_ids.into_iter().collect();
        crate::graphrag::patch::patch_graph_for_changed_docs(paths, &[], &extra_vec)?;
        let Some(reloaded) = crate::graphrag::graph::load_graph(paths)? else {
            return Ok(());
        };
        snapshot = reloaded;
    }

    let mut mutated = false;
    let mut dropped_entity_ids: HashSet<String> = HashSet::new();
    let mut dropped_entity_keys: HashSet<String> = HashSet::new();

    let mut kept_entities = Vec::with_capacity(snapshot.entities.len());
    for mut entity in snapshot.entities {
        let name_or_key_excluded = text_references_excluded_folder(&entity.name, &target)
            || text_references_excluded_folder(&entity.canonical_key, &target);

        let prev_chunk_len = entity.source_chunk_ids.len();
        if !removed_chunk_ids.is_empty() {
            entity
                .source_chunk_ids
                .retain(|id| !removed_chunk_ids.contains(id));
        }
        let chunks_pruned = entity.source_chunk_ids.len() < prev_chunk_len;
        if chunks_pruned {
            mutated = true;
        }

        let drop_for_chunks =
            chunks_pruned && entity.source_chunk_ids.is_empty() && entity.source_doc_ids.is_empty();
        if name_or_key_excluded || drop_for_chunks {
            dropped_entity_ids.insert(entity.id);
            let key = entity.canonical_key.trim();
            if !key.is_empty() {
                dropped_entity_keys.insert(key.to_string());
            }
            mutated = true;
            continue;
        }

        let prev_aliases = entity.aliases.len();
        entity
            .aliases
            .retain(|alias| !text_references_excluded_folder(alias, &target));
        if entity.aliases.len() < prev_aliases {
            mutated = true;
        }
        if text_references_excluded_folder(&entity.description, &target) {
            entity.description.clear();
            mutated = true;
        }

        kept_entities.push(entity);
    }
    snapshot.entities = kept_entities;

    let mut kept_edges = Vec::with_capacity(snapshot.edges.len());
    for mut edge in snapshot.edges {
        if dropped_entity_ids.contains(&edge.source_id)
            || dropped_entity_ids.contains(&edge.target_id)
        {
            mutated = true;
            continue;
        }
        let prev_chunks = edge.source_chunk_ids.len();
        if !removed_chunk_ids.is_empty() {
            edge.source_chunk_ids
                .retain(|id| !removed_chunk_ids.contains(id));
        }
        let edge_chunks_pruned = edge.source_chunk_ids.len() < prev_chunks;
        if edge_chunks_pruned {
            mutated = true;
            if edge.source_chunk_ids.is_empty() {
                continue;
            }
        }
        let prev_ev = edge.evidence.len();
        edge.evidence
            .retain(|ev| !text_references_excluded_folder(ev, &target));
        if edge.evidence.len() < prev_ev {
            mutated = true;
        }
        kept_edges.push(edge);
    }
    snapshot.edges = kept_edges;

    let prev_claims = snapshot.claims.len();
    snapshot.claims.retain(|claim| {
        !dropped_entity_ids.contains(&claim.subject_id)
            && !dropped_entity_keys.contains(&claim.subject_id)
            && (claim.source_chunk_id.is_empty()
                || !removed_chunk_ids.contains(&claim.source_chunk_id))
            && !text_references_excluded_folder(&claim.object_text, &target)
    });
    if snapshot.claims.len() < prev_claims {
        mutated = true;
    }

    if mutated {
        let mut degrees: BTreeMap<String, usize> = BTreeMap::new();
        for edge in &snapshot.edges {
            if edge.source_id != edge.target_id {
                *degrees.entry(edge.source_id.clone()).or_insert(0) += 1;
                *degrees.entry(edge.target_id.clone()).or_insert(0) += 1;
            }
        }
        for entity in &mut snapshot.entities {
            entity.degree = degrees.get(&entity.id).copied().unwrap_or(0);
        }
        snapshot.built_at = Utc::now().to_rfc3339();
        crate::graphrag::graph::compute_pagerank(&mut snapshot, 20, 0.85);
        crate::graphrag::community::build_hierarchical_communities(&mut snapshot, 20);
        crate::graphrag::graph::save_graph(paths, &snapshot)?;
    }

    Ok(())
}

fn prune_excluded_hippo_dual_graph(
    paths: &StorePaths,
    normalized_folder: &str,
    removed_doc_ids: &[String],
) -> Result<BTreeSet<String>> {
    let mut purged_ids: BTreeSet<String> = BTreeSet::new();
    let hippo_path = crate::graphrag::hippo::hippo_dual_graph_path(paths);
    if !hippo_path.exists() {
        return Ok(purged_ids);
    }
    if fs::metadata(&hippo_path).is_ok_and(|meta| meta.len() == 0) {
        return Ok(purged_ids);
    }

    let mut deleted_doc_ids: BTreeSet<String> = removed_doc_ids
        .iter()
        .map(|id| id.trim())
        .filter(|id| !id.is_empty())
        .map(str::to_string)
        .collect();

    let mut pre_phrase_ids: BTreeSet<String> = BTreeSet::new();

    if let Some(graph) = crate::graphrag::hippo::load_hippo_dual_graph(paths)? {
        for phrase in &graph.phrases {
            let trimmed = phrase.id.trim();
            if !trimmed.is_empty() {
                pre_phrase_ids.insert(trimmed.to_string());
            }
        }
        let mut excluded = list_excluded_folders(paths).unwrap_or_default();
        if !excluded.iter().any(|p| p == normalized_folder) {
            excluded.push(normalized_folder.to_string());
        }
        for passage in &graph.passages {
            if passage.doc_id.starts_with("memdoc:") {
                continue;
            }
            if passage
                .source_path
                .as_deref()
                .is_some_and(|raw| candidate_path_matches_excluded(raw, &excluded))
            {
                let trimmed = passage.doc_id.trim();
                if !trimmed.is_empty() {
                    deleted_doc_ids.insert(trimmed.to_string());
                }
            }
        }
        for passage in &graph.passages {
            if passage.doc_id.starts_with("memdoc:") {
                continue;
            }
            let doc_id_trimmed = passage.doc_id.trim();
            if deleted_doc_ids.contains(doc_id_trimmed) {
                insert_purged_synaptic_id(&mut purged_ids, &passage.id);
                insert_purged_synaptic_id(&mut purged_ids, &passage.chunk_id);
                insert_purged_synaptic_id(&mut purged_ids, doc_id_trimmed);
            }
        }
    }

    if !deleted_doc_ids.is_empty() {
        let deleted_vec: Vec<String> = deleted_doc_ids.into_iter().collect();
        crate::graphrag::hippo::patch_hippo_dual_graph_for_docs(paths, &[], &deleted_vec)?;
        if !pre_phrase_ids.is_empty() {
            let post_phrase_ids: BTreeSet<String> =
                crate::graphrag::hippo::load_hippo_dual_graph(paths)?
                    .map(|g| {
                        g.phrases
                            .into_iter()
                            .map(|p| p.id.trim().to_string())
                            .filter(|id| !id.is_empty())
                            .collect()
                    })
                    .unwrap_or_default();
            for removed_phrase_id in pre_phrase_ids.difference(&post_phrase_ids) {
                insert_purged_synaptic_id(&mut purged_ids, removed_phrase_id);
            }
        }
    }

    Ok(purged_ids)
}

fn insert_purged_synaptic_id(target_ids: &mut BTreeSet<String>, raw: &str) {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return;
    }
    target_ids.insert(trimmed.to_string());
    match trimmed.strip_prefix("passage:") {
        Some("") => {}
        Some(stripped) => {
            target_ids.insert(stripped.to_string());
        }
        None if !trimmed.starts_with("phrase:") => {
            target_ids.insert(crate::graphrag::hippo::passage_node_id(trimmed));
        }
        None => {}
    }
}

fn prune_excluded_synaptic_weights(
    paths: &StorePaths,
    normalized_folder: &str,
    removed_doc_ids: &[String],
    removed_chunk_ids: &BTreeSet<String>,
    purged_hippo_ids: &BTreeSet<String>,
) -> Result<()> {
    let weights_path = crate::graphrag::hippo::synaptic_weights_path(paths);
    if !weights_path.exists() {
        return Ok(());
    }
    if fs::metadata(&weights_path).is_ok_and(|meta| meta.len() == 0) {
        return Ok(());
    }

    let mut target_ids: BTreeSet<String> = BTreeSet::new();
    for chunk_id in removed_chunk_ids {
        insert_purged_synaptic_id(&mut target_ids, chunk_id);
    }
    for doc_id in removed_doc_ids {
        insert_purged_synaptic_id(&mut target_ids, doc_id);
    }
    for id in purged_hippo_ids {
        insert_purged_synaptic_id(&mut target_ids, id);
    }

    // Even when docs/chunks were already removed earlier, inspect persisted
    // synaptic edges for any endpoints referencing the excluded folder pattern.
    if let Some(store) = crate::graphrag::hippo::load_synaptic_store(paths)? {
        let mut excluded = list_excluded_folders(paths).unwrap_or_default();
        if !excluded.iter().any(|p| p == normalized_folder) {
            excluded.push(normalized_folder.to_string());
        }

        for edge in store.edges.values() {
            for endpoint in [&edge.node_a, &edge.node_b] {
                let ep = endpoint.trim();
                if !ep.is_empty() && text_references_excluded_folder(ep, &excluded) {
                    insert_purged_synaptic_id(&mut target_ids, ep);
                }
            }
            if text_references_excluded_folder(&edge.last_reason, &excluded) {
                for endpoint in [&edge.node_a, &edge.node_b] {
                    let ep = endpoint.trim();
                    if !ep.is_empty() {
                        insert_purged_synaptic_id(&mut target_ids, ep);
                    }
                }
            }
        }
    }

    if target_ids.is_empty() {
        return Ok(());
    }

    let removed_ids: Vec<String> = target_ids.into_iter().collect();
    let _ = crate::graphrag::hippo::purge_synaptic_edges_for_passages(paths, &removed_ids)?;
    Ok(())
}

fn refresh_raptor_tree_after_purge(paths: &StorePaths) -> Result<()> {
    let raptor_path = crate::rag::raptor::raptor_tree_path(paths);
    if !raptor_path.exists() {
        return Ok(());
    }
    let docs = load_documents(paths)?;
    let chunks = load_chunks(paths)?;
    if docs.is_empty() && chunks.is_empty() {
        match fs::remove_file(&raptor_path) {
            Ok(()) => Ok(()),
            Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
            Err(err) => Err(err).with_context(|| {
                format!(
                    "failed to remove empty RAPTOR tree {}",
                    raptor_path.display()
                )
            }),
        }
    } else {
        crate::rag::raptor::build_and_save_raptor_tree(paths)?;
        Ok(())
    }
}

fn code_impact_path_is_excluded(
    raw_file_path: &str,
    root_dir: Option<&Path>,
    excluded: &[String],
) -> bool {
    let trimmed = raw_file_path.trim();
    if trimmed.is_empty() {
        return false;
    }
    if let Some(local_path) = extract_local_path_ref(trimmed) {
        return is_path_excluded_against(excluded, &local_path);
    }
    if trimmed.contains("://") {
        return false;
    }
    let candidate = match root_dir {
        Some(root) => root.join(trimmed),
        None => PathBuf::from(trimmed),
    };
    is_path_excluded_against(excluded, &candidate)
}

fn prune_excluded_code_impact(paths: &StorePaths, normalized_folder: &str) -> Result<()> {
    let impact_path = crate::graphrag::code_impact::code_impact_path(paths);
    if !impact_path.exists() {
        return Ok(());
    }
    let Some(mut index) = crate::graphrag::code_impact::load_code_impact(paths)? else {
        return Ok(());
    };

    let mut excluded = list_excluded_folders(paths).unwrap_or_default();
    if !excluded.iter().any(|p| p == normalized_folder) {
        excluded.push(normalized_folder.to_string());
    }

    let root_dir = index
        .root_dir
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|raw| extract_local_path_ref(raw).unwrap_or_else(|| PathBuf::from(raw)));

    let before_files = index.files_indexed.len();
    let before_symbols = index.symbols.len();
    let before_edges = index.edges.len();
    let before_routes = index.routes.len();
    let before_mcp_tools = index.mcp_tools.len();

    index
        .files_indexed
        .retain(|file| !code_impact_path_is_excluded(file, root_dir.as_deref(), &excluded));
    index
        .symbols
        .retain(|sym| !code_impact_path_is_excluded(&sym.file_path, root_dir.as_deref(), &excluded));
    index.edges.retain(|edge| {
        !code_impact_path_is_excluded(&edge.from_file, root_dir.as_deref(), &excluded)
            && !code_impact_path_is_excluded(&edge.to_file, root_dir.as_deref(), &excluded)
    });
    index
        .routes
        .retain(|(_, file)| !code_impact_path_is_excluded(file, root_dir.as_deref(), &excluded));
    index
        .mcp_tools
        .retain(|(_, file)| !code_impact_path_is_excluded(file, root_dir.as_deref(), &excluded));

    let mut root_dir_cleared = false;
    if root_dir
        .as_deref()
        .is_some_and(|root| is_path_excluded_against(&excluded, root))
    {
        index.root_dir = None;
        root_dir_cleared = true;
    }

    let changed = index.files_indexed.len() < before_files
        || index.symbols.len() < before_symbols
        || index.edges.len() < before_edges
        || index.routes.len() < before_routes
        || index.mcp_tools.len() < before_mcp_tools
        || root_dir_cleared;

    if changed {
        crate::graphrag::code_impact::save_code_impact(paths, &index)?;
    }

    Ok(())
}

fn purge_excluded_from_brain_inner(
    paths: &StorePaths,
    folder: &Path,
) -> Result<(ExcludePurgeReport, BTreeSet<String>, Vec<String>)> {
    validate_folder_input(folder)?;
    let normalized_folder = normalize_folder_path(folder)?;
    let target = [normalized_folder.clone()];

    let docs = load_documents(paths)?;
    let mut kept_docs = Vec::with_capacity(docs.len());
    let mut removed_doc_ids = HashSet::new();

    for doc in docs {
        let is_user_memory_mirror =
            doc.kind == BrainDocKind::Memory && doc.id.starts_with("memdoc:");
        let matches_source = !is_user_memory_mirror
            && (doc
                .source_path
                .as_deref()
                .and_then(extract_local_path_ref)
                .is_some_and(|p| is_path_excluded_against(&target, &p))
                || doc
                    .metadata
                    .get("cwd")
                    .map(String::as_str)
                    .and_then(extract_local_path_ref)
                    .is_some_and(|p| is_path_excluded_against(&target, &p)));

        if matches_source {
            removed_doc_ids.insert(doc.id);
        } else {
            kept_docs.push(doc);
        }
    }

    let docs_removed = removed_doc_ids.len();

    let chunks = load_chunks(paths)?;
    let mut kept_chunks = Vec::with_capacity(chunks.len());
    let mut chunks_removed = 0usize;
    let mut removed_chunk_ids = BTreeSet::new();

    for chunk in chunks {
        let is_user_memory_mirror =
            chunk.kind == BrainDocKind::Memory && chunk.doc_id.starts_with("memdoc:");
        let matches_chunk = removed_doc_ids.contains(&chunk.doc_id)
            || (!is_user_memory_mirror
                && chunk
                    .source_path
                    .as_deref()
                    .and_then(extract_local_path_ref)
                    .is_some_and(|p| is_path_excluded_against(&target, &p)));

        if matches_chunk {
            chunks_removed += 1;
            removed_chunk_ids.insert(chunk.id);
        } else {
            kept_chunks.push(chunk);
        }
    }

    if docs_removed > 0 {
        save_jsonl_atomic(&documents_file(paths), &kept_docs)?;
    }
    if chunks_removed > 0 {
        save_jsonl_atomic(&chunks_file(paths), &kept_chunks)?;
    }

    let memories = load_all_memories(paths)?;
    let mut quoting_memories = Vec::new();
    for mem in memories {
        let quotes_excluded = mem
            .source_ref
            .as_deref()
            .and_then(extract_local_path_ref)
            .is_some_and(|p| is_path_excluded_against(&target, &p));

        if quotes_excluded {
            let title = mem.title.trim();
            if title.is_empty() {
                quoting_memories.push(mem.id);
            } else {
                quoting_memories.push(format!("{}: {title}", mem.id));
            }
        }
    }

    let mut removed_doc_ids_vec: Vec<String> = removed_doc_ids.into_iter().collect();
    removed_doc_ids_vec.sort();

    Ok((
        ExcludePurgeReport {
            folder: normalized_folder,
            docs_removed,
            chunks_removed,
            quoting_memories,
        },
        removed_chunk_ids,
        removed_doc_ids_vec,
    ))
}

fn load_exclude_json(paths: &StorePaths) -> Result<ExcludeList> {
    let path = exclude_file(paths);
    let Some(raw) = read_optional_bounded_string(&path, MAX_EXCLUDE_FILE_BYTES)? else {
        return Ok(ExcludeList::default());
    };
    if raw.trim().is_empty() {
        return Ok(ExcludeList::default());
    }
    serde_json::from_str::<ExcludeList>(&raw)
        .with_context(|| format!("failed to parse exclusion list {}", path.display()))
}

fn save_exclude_json(path: &Path, folders: &[String]) -> Result<()> {
    let list = ExcludeList {
        folders: folders.to_vec(),
        updated_at: Utc::now().to_rfc3339(),
    };
    let json = serde_json::to_string_pretty(&list).context("failed to serialize exclusion list")?;
    atomic_write(path, json.as_bytes())
        .with_context(|| format!("failed to write exclusion list {}", path.display()))
}

fn load_legacy_exclude_txt(paths: &StorePaths) -> Result<Vec<String>> {
    let path = legacy_exclude_txt_file(paths);
    let Some(raw) = read_optional_bounded_string(&path, MAX_EXCLUDE_FILE_BYTES)? else {
        return Ok(Vec::new());
    };

    let mut out = Vec::new();
    for (idx, line) in raw.lines().enumerate() {
        let cleaned = if idx == 0 {
            line.trim_start_matches('\u{feff}')
        } else {
            line
        };
        let trimmed = cleaned.trim();
        if trimmed.is_empty()
            || trimmed.starts_with('#')
            || path_contains_control_chars(Path::new(trimmed))
        {
            continue;
        }
        if let Ok(norm) = normalize_folder_path(Path::new(trimmed)) {
            out.push(norm);
        }
    }
    Ok(out)
}

fn remove_from_legacy_exclude_txt(paths: &StorePaths, target_cmp: &Path) -> Result<bool> {
    let path = legacy_exclude_txt_file(paths);
    let Some(raw) = read_optional_bounded_string(&path, MAX_EXCLUDE_FILE_BYTES)? else {
        return Ok(false);
    };

    let mut kept_lines = Vec::new();
    let mut removed = false;

    for (idx, line) in raw.lines().enumerate() {
        let cleaned = if idx == 0 {
            line.trim_start_matches('\u{feff}')
        } else {
            line
        };
        let trimmed = cleaned.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            kept_lines.push(line);
            continue;
        }
        let matches = !path_contains_control_chars(Path::new(trimmed))
            && normalize_folder_path(Path::new(trimmed))
                .is_ok_and(|norm| comparison_path(Path::new(&norm)) == target_cmp);
        if matches {
            removed = true;
        } else {
            kept_lines.push(line);
        }
    }

    if removed {
        let mut content = kept_lines.join("\n");
        if !content.is_empty() {
            content.push('\n');
        }
        atomic_write(&path, content.as_bytes())
            .with_context(|| format!("failed to update legacy exclusion file {}", path.display()))?;
    }

    Ok(removed)
}

fn read_optional_bounded_string(path: &Path, max_bytes: u64) -> Result<Option<String>> {
    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to open {}", path.display()));
        }
    };

    let mut buf = Vec::new();
    let mut limited = file.take(max_bytes + 1);
    limited
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        bail!(
            "exclusion file {} exceeds maximum size of {} bytes",
            path.display(),
            max_bytes
        );
    }

    let text = String::from_utf8(buf)
        .with_context(|| format!("exclusion file {} is not valid UTF-8", path.display()))?;
    Ok(Some(text))
}

fn save_jsonl_atomic<T: Serialize>(path: &Path, items: &[T]) -> Result<()> {
    let mut buf = String::new();
    for item in items {
        let line = serde_json::to_string(item)
            .with_context(|| format!("failed to serialize record for {}", path.display()))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    atomic_write(path, buf.as_bytes())
}

fn merge_dedup_sorted(primary: &[String], secondary: &[String]) -> Vec<String> {
    let mut by_key: BTreeMap<PathBuf, String> = BTreeMap::new();
    for raw in primary.iter().chain(secondary.iter()) {
        let raw_path = Path::new(raw);
        if path_contains_control_chars(raw_path) {
            continue;
        }
        if let Ok(norm) = normalize_folder_path(raw_path) {
            let key = comparison_path(Path::new(&norm));
            by_key.entry(key).or_insert(norm);
        }
    }
    let mut out: Vec<String> = by_key.into_values().collect();
    out.sort();
    out
}

fn dedup_sorted(items: Vec<String>) -> Vec<String> {
    let mut by_key: BTreeMap<PathBuf, String> = BTreeMap::new();
    for item in items {
        let key = comparison_path(Path::new(&item));
        by_key.entry(key).or_insert(item);
    }
    let mut out: Vec<String> = by_key.into_values().collect();
    out.sort();
    out
}

fn path_contains_nul(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        path.as_os_str().as_bytes().contains(&0)
    }
    #[cfg(not(unix))]
    {
        path.as_os_str().to_string_lossy().contains('\0')
    }
}

fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}'
            | '\u{200E}'
            | '\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2066}'..='\u{2069}'
    )
}

fn path_contains_control_chars(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::ffi::OsStrExt;
        if path
            .as_os_str()
            .as_bytes()
            .iter()
            .any(|&b| b < 0x20 || b == 0x7f)
        {
            return true;
        }
    }
    path.as_os_str()
        .to_string_lossy()
        .chars()
        .any(|ch| ch.is_control() || is_bidi_control(ch))
}

fn validate_folder_input(folder: &Path) -> Result<()> {
    if folder.as_os_str().is_empty() || folder.to_str().is_some_and(|s| s.trim().is_empty()) {
        bail!("excluded folder path must not be empty");
    }
    if path_contains_nul(folder) {
        bail!("excluded folder path must not contain NUL bytes");
    }
    if path_contains_control_chars(folder) {
        bail!("excluded folder path must not contain control characters or Unicode bidi overrides");
    }
    Ok(())
}

fn expand_tilde(path: &Path) -> PathBuf {
    let Some(s) = path.to_str() else {
        return path.to_path_buf();
    };
    if s == "~" {
        return dirs::home_dir().unwrap_or_else(|| path.to_path_buf());
    }
    let Some(rest) = s.strip_prefix("~/").or_else(|| s.strip_prefix("~\\")) else {
        return path.to_path_buf();
    };
    let rest = rest.trim_start_matches(['/', '\\']);
    match dirs::home_dir() {
        Some(home) if rest.is_empty() => home,
        Some(home) => home.join(rest),
        None => path.to_path_buf(),
    }
}

fn normalize_folder_path(folder: &Path) -> Result<String> {
    if folder.as_os_str().is_empty() || folder.to_str().is_some_and(|s| s.trim().is_empty()) {
        bail!("excluded folder path must not be empty");
    }
    if path_contains_nul(folder) {
        bail!("excluded folder path must not contain NUL bytes");
    }

    let expanded = expand_tilde(folder);
    let abs = if expanded.is_absolute() {
        expanded
    } else {
        env::current_dir()
            .context("failed to determine current working directory")?
            .join(expanded)
    };

    let resolved = canonicalize_best_effort(&abs);
    let Some(as_str) = resolved.to_str() else {
        bail!(
            "excluded folder path is not valid UTF-8: {}",
            resolved.display()
        );
    };
    if as_str.is_empty() {
        bail!("excluded folder path resolved to empty string");
    }
    Ok(as_str.to_string())
}

/// Normalize redundant `.`, repeated slashes `//`, trailing slashes, and safe
/// `..` segments without turning relative paths into absolute paths or altering
/// already-canonicalized paths.
fn normalize_path_for_exclude(path: &Path) -> PathBuf {
    let cleaned = strip_windows_verbatim(path.to_path_buf());
    if cleaned.as_os_str().is_empty() {
        return PathBuf::new();
    }

    let mut out = PathBuf::new();
    for comp in cleaned.components() {
        match comp {
            Component::Prefix(prefix) => out.push(prefix.as_os_str()),
            Component::RootDir => out.push(comp.as_os_str()),
            Component::CurDir => {}
            Component::ParentDir => {
                // Only pop a normal segment; never traverse above root or drive prefix.
                let can_pop = matches!(out.components().next_back(), Some(Component::Normal(_)));
                if can_pop {
                    out.pop();
                } else if !out.has_root() {
                    out.push(comp.as_os_str());
                }
            }
            Component::Normal(part) => out.push(part),
        }
    }

    if out.as_os_str().is_empty() {
        out.push(".");
    }

    out
}

enum OwnedComponent {
    Prefix(OsString),
    RootDir,
    CurDir,
    ParentDir,
    Normal(OsString),
}

impl From<Component<'_>> for OwnedComponent {
    fn from(comp: Component<'_>) -> Self {
        match comp {
            Component::Prefix(prefix) => Self::Prefix(prefix.as_os_str().to_os_string()),
            Component::RootDir => Self::RootDir,
            Component::CurDir => Self::CurDir,
            Component::ParentDir => Self::ParentDir,
            Component::Normal(part) => Self::Normal(part.to_os_string()),
        }
    }
}

fn push_components_front(queue: &mut VecDeque<OwnedComponent>, path: &Path) {
    for comp in path.components().rev() {
        queue.push_front(OwnedComponent::from(comp));
    }
}

/// Walk path components left-to-right, resolving symlinks (including nested chains,
/// dangling symlinks, and symlinks followed by `..`) up to [`MAX_SYMLINK_FOLLOWS`].
fn resolve_symlinks_and_lexical(abs: &Path) -> PathBuf {
    let mut pending: VecDeque<OwnedComponent> =
        abs.components().map(OwnedComponent::from).collect();
    let mut resolved = PathBuf::new();
    let mut symlinks_followed = 0usize;

    while let Some(comp) = pending.pop_front() {
        match comp {
            OwnedComponent::Prefix(prefix) => resolved.push(prefix),
            OwnedComponent::RootDir => resolved.push(Component::RootDir.as_os_str()),
            OwnedComponent::CurDir => {}
            OwnedComponent::ParentDir => {
                if let Ok(canon) = fs::canonicalize(&resolved) {
                    resolved = strip_windows_verbatim(canon);
                }
                let can_pop = matches!(
                    resolved.components().next_back(),
                    Some(Component::Normal(_))
                );
                if can_pop {
                    resolved.pop();
                } else if !resolved.has_root() {
                    resolved.push(Component::ParentDir.as_os_str());
                }
            }
            OwnedComponent::Normal(part) => {
                resolved.push(part);
                if symlinks_followed < MAX_SYMLINK_FOLLOWS
                    && fs::symlink_metadata(&resolved)
                        .is_ok_and(|meta| meta.file_type().is_symlink())
                {
                    let Ok(target) = fs::read_link(&resolved) else {
                        continue;
                    };
                    let target = strip_windows_verbatim(target);
                    symlinks_followed += 1;
                    if target.is_absolute() {
                        resolved.clear();
                    } else {
                        resolved.pop();
                    }
                    push_components_front(&mut pending, &target);
                }
            }
        }
    }

    normalize_path_for_exclude(&resolved)
}

fn canonicalize_deepest_existing_ancestor(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return normalize_path_for_exclude(&strip_windows_verbatim(canon));
    }

    // Canonicalize the deepest existing ancestor (e.g. resolving macOS /var -> /private/var
    // or case-canonicalized parent folders) and re-append the remaining normalized components.
    let mut tail: Vec<&OsStr> = Vec::new();
    let mut cur = path;
    while let Some(parent) = cur.parent() {
        if let Some(name) = cur.file_name() {
            tail.push(name);
        } else {
            break;
        }
        if let Ok(canon_parent) = fs::canonicalize(parent) {
            let mut resolved = strip_windows_verbatim(canon_parent);
            for part in tail.into_iter().rev() {
                resolved.push(part);
            }
            return normalize_path_for_exclude(&resolved);
        }
        cur = parent;
    }

    normalize_path_for_exclude(path)
}

fn canonicalize_best_effort(abs: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(abs) {
        return normalize_path_for_exclude(&strip_windows_verbatim(canon));
    }

    let resolved = resolve_symlinks_and_lexical(abs);
    canonicalize_deepest_existing_ancestor(&resolved)
}

#[cfg(windows)]
fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    if let Some(s) = path.to_str() {
        if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
            return PathBuf::from(format!(r"\\{rest}"));
        }
        if let Some(rest) = s.strip_prefix(r"\\?\") {
            return PathBuf::from(rest);
        }
    }
    path
}

#[cfg(not(windows))]
fn strip_windows_verbatim(path: PathBuf) -> PathBuf {
    path
}

fn normalize_component_for_comparison(s: &str) -> String {
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        s.to_lowercase().nfc().collect()
    }
    #[cfg(not(any(target_os = "macos", target_os = "windows")))]
    {
        s.nfc().collect()
    }
}

fn comparison_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => {
                if let Some(s) = part.to_str() {
                    out.push(normalize_component_for_comparison(s));
                } else {
                    out.push(part);
                }
            }
            Component::Prefix(prefix) => {
                if let Some(s) = prefix.as_os_str().to_str() {
                    out.push(normalize_component_for_comparison(s));
                } else {
                    out.push(prefix.as_os_str());
                }
            }
            Component::CurDir => {}
            other => out.push(other.as_os_str()),
        }
    }
    out
}

fn extract_local_path_ref(raw: &str) -> Option<PathBuf> {
    let trimmed = raw
        .trim()
        .trim_matches(|ch: char| ch.is_whitespace() || is_bidi_control(ch));
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }

    let stripped = if let Some(rest) = trimmed.strip_prefix("file://") {
        let rest = rest
            .strip_prefix("localhost")
            .filter(|r| r.starts_with('/'))
            .unwrap_or(rest);
        // Strip leading slash before Windows drive letter (e.g. file:///C:/foo -> C:/foo).
        let bytes = rest.as_bytes();
        if bytes.len() >= 3
            && bytes[0] == b'/'
            && bytes[1].is_ascii_alphabetic()
            && bytes[2] == b':'
        {
            &rest[1..]
        } else {
            rest
        }
    } else if trimmed.contains("://") {
        return None;
    } else {
        trimmed
    };

    let candidate = Path::new(stripped);
    if candidate.is_absolute()
        || stripped == "~"
        || stripped.starts_with("~/")
        || stripped.starts_with("~\\")
    {
        Some(candidate.to_path_buf())
    } else {
        None
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::memory::remember;
    use crate::brain::types::{BrainChunk, BrainDocument, RememberRequest};
    use tempfile::tempdir;

    fn make_doc(
        id: &str,
        kind: BrainDocKind,
        source_path: Option<&str>,
        cwd: Option<&str>,
    ) -> BrainDocument {
        let mut metadata = BTreeMap::new();
        if let Some(c) = cwd {
            metadata.insert("cwd".to_string(), c.to_string());
        }
        BrainDocument {
            id: id.to_string(),
            title: format!("Title {id}"),
            content: "sample content".to_string(),
            kind,
            namespace: "default".to_string(),
            source: "file:test".to_string(),
            source_path: source_path.map(str::to_string),
            tags: Vec::new(),
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            updated_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: format!("hash-{id}"),
            metadata,
        }
    }

    fn make_chunk(
        id: &str,
        doc_id: &str,
        kind: BrainDocKind,
        source_path: Option<&str>,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: format!("Title {doc_id}"),
            kind,
            namespace: "default".to_string(),
            source: "file:test".to_string(),
            source_path: source_path.map(str::to_string),
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: "chunk text".to_string(),
            token_estimate: 2,
            char_start: 0,
            char_end: 10,
            tags: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: format!("chash-{id}"),
        }
    }

    #[test]
    fn test_add_list_remove_idempotency() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        assert!(list_excluded_folders(&paths).unwrap().is_empty());
        assert!(!exclude_file(&paths).exists());

        let folder_b = dir.path().join("vault-b");
        let folder_a = dir.path().join("vault-a");
        fs::create_dir_all(&folder_b).unwrap();
        fs::create_dir_all(&folder_a).unwrap();

        let after_first = add_excluded_folder(&paths, &folder_b).unwrap();
        assert_eq!(after_first.len(), 1);
        assert!(exclude_file(&paths).exists());

        let after_second = add_excluded_folder(&paths, &folder_a).unwrap();
        assert_eq!(after_second.len(), 2);
        // Stored sorted alphabetically.
        assert!(after_second[0] < after_second[1]);

        // Re-adding with redundant slash / parent traversal is idempotent.
        let with_dot = folder_a.join(".");
        let after_dup = add_excluded_folder(&paths, &with_dot).unwrap();
        assert_eq!(after_dup, after_second);

        let entries = list_excluded_entries(&paths).unwrap();
        assert_eq!(entries.len(), 2);
        assert!(!entries[0].added_at.is_empty());

        // Removing existing folder returns true; removing again returns false.
        assert!(remove_excluded_folder(&paths, &folder_a).unwrap());
        assert!(!remove_excluded_folder(&paths, &folder_a).unwrap());

        let remaining = list_excluded_folders(&paths).unwrap();
        assert_eq!(remaining.len(), 1);
        assert!(is_path_excluded(&paths, &folder_b.join("note.md")));
        assert!(!is_path_excluded(&paths, &folder_a.join("note.md")));
    }

    #[test]
    fn test_legacy_exclude_txt_read_compat_and_remove() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret = dir.path().join("legacy-secret");
        let other = dir.path().join("legacy-other");
        fs::create_dir_all(&secret).unwrap();
        fs::create_dir_all(&other).unwrap();

        let txt_content = format!(
            "# legacy exclude list\n\n{}\n{}\n{}\n",
            secret.display(),
            other.display(),
            secret.display()
        );
        fs::write(paths.root.join("exclude.txt"), txt_content).unwrap();

        let listed = list_excluded_folders(&paths).unwrap();
        assert_eq!(listed.len(), 2);
        assert!(is_path_excluded(&paths, &secret.join("keys.env")));
        assert!(is_path_excluded(&paths, &other.join("private.txt")));

        // Removing a folder that only existed in exclude.txt cleans it up completely.
        assert!(remove_excluded_folder(&paths, &secret).unwrap());
        assert!(!remove_excluded_folder(&paths, &secret).unwrap());
        assert!(!is_path_excluded(&paths, &secret.join("keys.env")));
        assert!(is_path_excluded(&paths, &other.join("private.txt")));
    }

    #[test]
    fn test_strict_component_boundary_matching() {
        let excluded = ["/work/app".to_string()];

        assert!(is_path_excluded_against(&excluded, Path::new("/work/app")));
        assert!(is_path_excluded_against(
            &excluded,
            Path::new("/work/app/src/main.rs")
        ));
        assert!(is_path_excluded_against(
            &excluded,
            Path::new("/work/other/../app/secret.txt")
        ));

        // Sibling prefix "/work/app2" MUST NOT match "/work/app".
        assert!(!is_path_excluded_against(
            &excluded,
            Path::new("/work/app2")
        ));
        assert!(!is_path_excluded_against(
            &excluded,
            Path::new("/work/app2/src/main.rs")
        ));
        assert!(!is_path_excluded_against(
            &excluded,
            Path::new("/work/app-prod/config.toml")
        ));
        assert!(!is_path_excluded_against(
            &excluded,
            Path::new("/work/app/../app2/file.rs")
        ));
    }

    #[test]
    fn test_symlink_and_canonical_matching() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret = dir.path().join("secret");
        let sibling = dir.path().join("secret2");
        fs::create_dir_all(&secret).unwrap();
        fs::create_dir_all(&sibling).unwrap();

        let existing_file = secret.join("token.txt");
        fs::write(&existing_file, "top-secret").unwrap();

        // Add using raw (possibly /var/... on macOS) path.
        add_excluded_folder(&paths, &secret).unwrap();

        // Both raw and canonical (/private/var/... on macOS) paths must match.
        let canon_secret = fs::canonicalize(&secret).unwrap();
        assert!(is_path_excluded(&paths, &existing_file));
        assert!(is_path_excluded(&paths, &canon_secret.join("token.txt")));
        // Non-existent descendant inside excluded folder must also match.
        assert!(is_path_excluded(&paths, &secret.join("future/sub/a.md")));
        assert!(is_path_excluded(
            &paths,
            &canon_secret.join("future/sub/a.md")
        ));
        // Sibling folder must not match.
        assert!(!is_path_excluded(&paths, &sibling.join("public.md")));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let link = dir.path().join("secret_link");
            symlink(&secret, &link).unwrap();

            assert!(is_path_excluded(&paths, &link.join("token.txt")));
            assert!(is_path_excluded(&paths, &link.join("future/new.md")));

            // Removing via the symlink resolves to the same canonical target.
            assert!(remove_excluded_folder(&paths, &link).unwrap());
            assert!(!is_path_excluded(&paths, &existing_file));
        }
    }

    #[test]
    fn test_case_sensitivity_by_platform() {
        let excluded = ["/work/SecretVault".to_string()];
        let candidate = Path::new("/work/secretvault/notes.md");

        #[cfg(any(target_os = "macos", target_os = "windows"))]
        assert!(is_path_excluded_against(&excluded, candidate));

        #[cfg(not(any(target_os = "macos", target_os = "windows")))]
        assert!(!is_path_excluded_against(&excluded, candidate));
    }

    #[test]
    fn test_rejects_empty_and_nul_paths() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        assert!(add_excluded_folder(&paths, Path::new("")).is_err());
        assert!(add_excluded_folder(&paths, Path::new("   ")).is_err());
        assert!(add_excluded_folder(&paths, Path::new("/tmp/bad\0dir")).is_err());

        assert!(remove_excluded_folder(&paths, Path::new("")).is_err());
        assert!(remove_excluded_folder(&paths, Path::new("/tmp/bad\0dir")).is_err());

        assert!(purge_excluded_from_brain(&paths, Path::new("")).is_err());
        assert!(purge_excluded_from_brain(&paths, Path::new("/tmp/bad\0dir")).is_err());

        assert!(purge_excluded_everywhere(&paths, Path::new("")).is_err());
        assert!(purge_excluded_everywhere(&paths, Path::new("/tmp/bad\0dir")).is_err());

        let excluded = ["/work/app".to_string(), "/bad\0entry".to_string()];
        assert!(!is_path_excluded_against(&excluded, Path::new("")));
        assert!(!is_path_excluded_against(
            &excluded,
            Path::new("/work/app\0/file.rs")
        ));
    }

    #[test]
    fn test_purge_excluded_from_brain() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret = dir.path().join("client-secret");
        let sibling = dir.path().join("client-secret2");
        fs::create_dir_all(&secret).unwrap();
        fs::create_dir_all(&sibling).unwrap();

        let secret_file = secret.join("keys.md");
        let sibling_file = sibling.join("readme.md");
        let session_file = paths.sessions.join("claude/s1.jsonl");

        let secret_str = secret.to_string_lossy();
        let secret_file_str = secret_file.to_string_lossy();
        let sibling_file_str = sibling_file.to_string_lossy();
        let session_file_str = session_file.to_string_lossy();

        // Create two memories: one quoting the excluded folder, one unrelated.
        let quoting_mem = remember(
            &paths,
            RememberRequest {
                content: "Remember API rotation steps from client doc".to_string(),
                title: Some("Client key rotation".to_string()),
                source_ref: Some(secret_file_str.to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let unrelated_mem = remember(
            &paths,
            RememberRequest {
                content: "Prefer Rust over Python for CLI tools".to_string(),
                title: Some("Language preference".to_string()),
                source_ref: Some("https://example.com/notes".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let memdoc_id = format!("memdoc:{}", quoting_mem.id);
        let docs = [
            make_doc(
                "doc-secret-file",
                BrainDocKind::Markdown,
                Some(secret_file_str.as_ref()),
                None,
            ),
            make_doc(
                "doc-secret-session",
                BrainDocKind::Session,
                Some(session_file_str.as_ref()),
                Some(secret_str.as_ref()),
            ),
            make_doc(
                "doc-sibling-file",
                BrainDocKind::Markdown,
                Some(sibling_file_str.as_ref()),
                None,
            ),
            make_doc(
                &memdoc_id,
                BrainDocKind::Memory,
                Some(secret_file_str.as_ref()),
                None,
            ),
        ];
        save_jsonl_atomic(&documents_file(&paths), &docs).unwrap();

        let chunks = [
            make_chunk(
                "chunk-secret-1",
                "doc-secret-file",
                BrainDocKind::Markdown,
                Some(secret_file_str.as_ref()),
            ),
            make_chunk(
                "chunk-secret-2",
                "doc-secret-file",
                BrainDocKind::Markdown,
                Some(secret_file_str.as_ref()),
            ),
            make_chunk(
                "chunk-session-1",
                "doc-secret-session",
                BrainDocKind::Session,
                Some(session_file_str.as_ref()),
            ),
            make_chunk(
                "chunk-sibling-1",
                "doc-sibling-file",
                BrainDocKind::Markdown,
                Some(sibling_file_str.as_ref()),
            ),
            make_chunk(
                "chunk-mem-1",
                &memdoc_id,
                BrainDocKind::Memory,
                Some(secret_file_str.as_ref()),
            ),
        ];
        save_jsonl_atomic(&chunks_file(&paths), &chunks).unwrap();

        let report = purge_excluded_from_brain(&paths, &secret).unwrap();
        assert_eq!(report.docs_removed, 2);
        assert_eq!(report.chunks_removed, 3);
        assert_eq!(report.quoting_memories.len(), 1);
        assert!(report.quoting_memories[0].contains(&quoting_mem.id));
        assert!(report.quoting_memories[0].contains("Client key rotation"));

        // Sibling doc/chunk and user memory mirror remain intact.
        let remaining_docs = load_documents(&paths).unwrap();
        let remaining_doc_ids: Vec<&str> = remaining_docs.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(remaining_doc_ids.len(), 2);
        assert!(remaining_doc_ids.contains(&"doc-sibling-file"));
        assert!(remaining_doc_ids.contains(&memdoc_id.as_str()));

        let remaining_chunks = load_chunks(&paths).unwrap();
        let remaining_chunk_ids: Vec<&str> =
            remaining_chunks.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(remaining_chunk_ids.len(), 2);
        assert!(remaining_chunk_ids.contains(&"chunk-sibling-1"));
        assert!(remaining_chunk_ids.contains(&"chunk-mem-1"));

        // Explicit memories in memories.jsonl are never deleted.
        let all_memories = load_all_memories(&paths).unwrap();
        assert_eq!(all_memories.len(), 2);
        assert!(all_memories.iter().any(|m| m.id == quoting_mem.id));
        assert!(all_memories.iter().any(|m| m.id == unrelated_mem.id));
    }

    #[test]
    fn test_purge_excluded_everywhere() {
        use crate::brain::learn::{list_pending_drafts, DraftKind, LearningDraft};
        use crate::rag::bm25::Bm25Index;
        use crate::rag::vector::VectorIndex;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret = dir.path().join("client-secret");
        let secret_sub = secret.join("nested");
        let sibling = dir.path().join("client-secret2");
        fs::create_dir_all(&secret_sub).unwrap();
        fs::create_dir_all(&sibling).unwrap();

        let secret_file = secret.join("keys.md");
        let sibling_file = sibling.join("readme.md");
        let session_file = paths.sessions.join("claude/s1.jsonl");

        let secret_str = secret.to_string_lossy();
        let secret_sub_str = secret_sub.to_string_lossy();
        let secret_file_str = secret_file.to_string_lossy();
        let sibling_str = sibling.to_string_lossy();
        let sibling_file_str = sibling_file.to_string_lossy();
        let session_file_str = session_file.to_string_lossy();

        // Explicit memories: one quoting the excluded folder, one unrelated.
        let quoting_mem = remember(
            &paths,
            RememberRequest {
                content: "Remember API rotation steps from client doc".to_string(),
                title: Some("Client key rotation".to_string()),
                source_ref: Some(secret_file_str.to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let unrelated_mem = remember(
            &paths,
            RememberRequest {
                content: "Prefer Rust over Python for CLI tools".to_string(),
                title: Some("Language preference".to_string()),
                source_ref: Some("https://example.com/notes".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let memdoc_id = format!("memdoc:{}", quoting_mem.id);
        let docs = [
            make_doc(
                "doc-secret-file",
                BrainDocKind::Markdown,
                Some(secret_file_str.as_ref()),
                None,
            ),
            make_doc(
                "doc-secret-session",
                BrainDocKind::Session,
                Some(session_file_str.as_ref()),
                Some(secret_str.as_ref()),
            ),
            make_doc(
                "doc-sibling-file",
                BrainDocKind::Markdown,
                Some(sibling_file_str.as_ref()),
                None,
            ),
            make_doc(
                &memdoc_id,
                BrainDocKind::Memory,
                Some(secret_file_str.as_ref()),
                None,
            ),
        ];
        save_jsonl_atomic(&documents_file(&paths), &docs).unwrap();

        let mut chunk_secret_1 = make_chunk(
            "chunk-secret-1",
            "doc-secret-file",
            BrainDocKind::Markdown,
            Some(secret_file_str.as_ref()),
        );
        chunk_secret_1.text = "secretalpha confidential token".to_string();

        let mut chunk_secret_2 = make_chunk(
            "chunk-secret-2",
            "doc-secret-file",
            BrainDocKind::Markdown,
            Some(secret_file_str.as_ref()),
        );
        chunk_secret_2.text = "secretbeta private credential".to_string();

        let mut chunk_session_1 = make_chunk(
            "chunk-session-1",
            "doc-secret-session",
            BrainDocKind::Session,
            Some(session_file_str.as_ref()),
        );
        chunk_session_1.text = "secretgamma session transcript".to_string();

        let mut chunk_sibling_1 = make_chunk(
            "chunk-sibling-1",
            "doc-sibling-file",
            BrainDocKind::Markdown,
            Some(sibling_file_str.as_ref()),
        );
        chunk_sibling_1.text = "siblingdelta public handbook".to_string();

        let mut chunk_mem_1 = make_chunk(
            "chunk-mem-1",
            &memdoc_id,
            BrainDocKind::Memory,
            Some(secret_file_str.as_ref()),
        );
        chunk_mem_1.text = "memoryepsilon explicit note".to_string();

        save_jsonl_atomic(
            &chunks_file(&paths),
            &[
                chunk_secret_1,
                chunk_secret_2,
                chunk_session_1,
                chunk_sibling_1,
                chunk_mem_1,
            ],
        )
        .unwrap();

        // Build persisted BM25 + dense vector RAG indexes for all 5 chunks.
        let initial_stats = crate::rag::index_brain(&paths).unwrap();
        assert_eq!(initial_stats.chunks_indexed, 5);

        // Seed pending drafts covering excluded root, excluded subdir, sibling folder, and global.
        let drafts = [
            LearningDraft {
                id: "draft-secret-root".to_string(),
                key: "key-secret-root".to_string(),
                kind: DraftKind::Rule,
                title: "Never leak secret keys".to_string(),
                content: "Always keep client secret keys offline".to_string(),
                scope: "client-secret".to_string(),
                source: "claude s1".to_string(),
                quote: "Always keep client secret keys offline".to_string(),
                folder: Some(secret_str.to_string()),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-secret-sub".to_string(),
                key: "key-secret-sub".to_string(),
                kind: DraftKind::Lesson,
                title: "Nested secret workflow".to_string(),
                content: "Use local vault in nested secret folder".to_string(),
                scope: "nested".to_string(),
                source: "claude s2".to_string(),
                quote: "Use local vault in nested secret folder".to_string(),
                folder: Some(secret_sub_str.to_string()),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-sibling".to_string(),
                key: "key-sibling".to_string(),
                kind: DraftKind::Rule,
                title: "Sibling repo rule".to_string(),
                content: "Always run sibling checks".to_string(),
                scope: "client-secret2".to_string(),
                source: "claude s3".to_string(),
                quote: "Always run sibling checks".to_string(),
                folder: Some(sibling_str.to_string()),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-global".to_string(),
                key: "key-global".to_string(),
                kind: DraftKind::Lesson,
                title: "Global lesson".to_string(),
                content: "Keep responses concise".to_string(),
                scope: "default".to_string(),
                source: "claude s4".to_string(),
                quote: "Keep responses concise".to_string(),
                folder: None,
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
        ];
        save_jsonl_atomic(&paths.brain.join("drafts.jsonl"), &drafts).unwrap();

        let report = purge_excluded_everywhere(&paths, &secret).unwrap();
        assert_eq!(report.folder, normalize_folder_path(&secret).unwrap());
        assert_eq!(report.docs_removed, 2);
        assert_eq!(report.chunks_removed, 3);
        assert_eq!(report.rag_chunks_evicted, 3);
        assert_eq!(report.drafts_removed, 2);
        assert_eq!(report.quoting_memories.len(), 1);
        assert!(report.quoting_memories[0].contains(&quoting_mem.id));
        assert!(report.quoting_memories[0].contains("Client key rotation"));

        // Folder is persisted in exclude.json while sibling remains unexcluded.
        assert!(is_path_excluded(&paths, &secret_file));
        assert!(!is_path_excluded(&paths, &sibling_file));
        assert!(list_excluded_folders(&paths)
            .unwrap()
            .contains(&report.folder));

        // documents.jsonl and chunks.jsonl keep sibling + user memory mirror only.
        let remaining_docs = load_documents(&paths).unwrap();
        let remaining_doc_ids: Vec<&str> = remaining_docs.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(remaining_doc_ids.len(), 2);
        assert!(remaining_doc_ids.contains(&"doc-sibling-file"));
        assert!(remaining_doc_ids.contains(&memdoc_id.as_str()));

        let remaining_chunks = load_chunks(&paths).unwrap();
        let remaining_chunk_ids: Vec<&str> =
            remaining_chunks.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(remaining_chunk_ids.len(), 2);
        assert!(remaining_chunk_ids.contains(&"chunk-sibling-1"));
        assert!(remaining_chunk_ids.contains(&"chunk-mem-1"));

        // BM25 index evicted all 3 excluded chunks and retained sibling + memory chunks.
        let bm25 = Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25.doc_count(), 2);
        assert!(bm25.search("secretalpha", 5).is_empty());
        assert!(bm25.search("secretbeta", 5).is_empty());
        assert!(bm25.search("secretgamma", 5).is_empty());
        let sibling_hits = bm25.search("siblingdelta", 5);
        assert_eq!(sibling_hits.len(), 1);
        assert_eq!(sibling_hits[0].0, "chunk-sibling-1");
        let mem_hits = bm25.search("memoryepsilon", 5);
        assert_eq!(mem_hits.len(), 1);
        assert_eq!(mem_hits[0].0, "chunk-mem-1");

        // Vector index evicted all 3 excluded chunks and retained sibling + memory chunks.
        let vectors = VectorIndex::load(&paths).unwrap().unwrap();
        assert_eq!(vectors.len(), 2);
        assert!(vectors.vector_for("chunk-secret-1").is_none());
        assert!(vectors.vector_for("chunk-secret-2").is_none());
        assert!(vectors.vector_for("chunk-session-1").is_none());
        assert!(vectors.vector_for("chunk-sibling-1").is_some());
        assert!(vectors.vector_for("chunk-mem-1").is_some());

        // RAG stats.json reflects the updated index count.
        let refreshed_stats = crate::rag::load_stats(&paths).unwrap();
        assert_eq!(refreshed_stats.chunks_indexed, 2);

        // drafts.jsonl dropped both secret drafts while keeping sibling + global drafts.
        let remaining_drafts = list_pending_drafts(&paths, None).unwrap();
        let remaining_draft_ids: Vec<&str> =
            remaining_drafts.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(remaining_draft_ids, ["draft-sibling", "draft-global"]);

        // Explicit user memories in memories.jsonl are never deleted.
        let all_memories = load_all_memories(&paths).unwrap();
        assert_eq!(all_memories.len(), 2);
        assert!(all_memories.iter().any(|m| m.id == quoting_mem.id));
        assert!(all_memories.iter().any(|m| m.id == unrelated_mem.id));

        // Second invocation is idempotent and preserves warning + remaining data.
        let second = purge_excluded_everywhere(&paths, &secret).unwrap();
        assert_eq!(second.docs_removed, 0);
        assert_eq!(second.chunks_removed, 0);
        assert_eq!(second.rag_chunks_evicted, 0);
        assert_eq!(second.drafts_removed, 0);
        assert_eq!(second.quoting_memories, report.quoting_memories);
    }

    #[test]
    fn test_exclude_matches_unicode_nfd_vs_nfc_paths_on_macos() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // Latin NFC (é = U+00E9) vs macOS NFD decomposed (e + U+0301).
        let excluded_nfc = ["/work/caf\u{00e9}".to_string()];
        assert!(is_path_excluded_against(
            &excluded_nfc,
            Path::new("/work/cafe\u{0301}/secret.md")
        ));
        assert!(!is_path_excluded_against(
            &excluded_nfc,
            Path::new("/work/cafe\u{0301}2/public.md")
        ));

        let excluded_nfd = ["/work/cafe\u{0301}".to_string()];
        assert!(is_path_excluded_against(
            &excluded_nfd,
            Path::new("/work/caf\u{00e9}/notes.md")
        ));

        // Thai combining mark canonical ordering:
        // U+0E38 (SARA U, ccc=103) + U+0E48 (MAI EK, ccc=107) vs reversed order.
        let excluded_thai_nfc = ["/work/\u{0e17}\u{0e38}\u{0e48}\u{0e21}".to_string()];
        assert!(is_path_excluded_against(
            &excluded_thai_nfc,
            Path::new("/work/\u{0e17}\u{0e48}\u{0e38}\u{0e21}/private.md")
        ));
        let excluded_thai_reordered = ["/work/\u{0e17}\u{0e48}\u{0e38}\u{0e21}".to_string()];
        assert!(is_path_excluded_against(
            &excluded_thai_reordered,
            Path::new("/work/\u{0e17}\u{0e38}\u{0e48}\u{0e21}/private.md")
        ));

        // Case-insensitive + NFD/NFC combination on macOS/Windows.
        #[cfg(any(target_os = "macos", target_os = "windows"))]
        {
            let upper_nfd = ["/work/CAFE\u{0301}".to_string()];
            assert!(is_path_excluded_against(
                &upper_nfd,
                Path::new("/work/caf\u{00e9}/secret.md")
            ));
        }

        // On-disk round-trip: add NFC directory, match/dedup/remove with NFD form.
        let on_disk_nfc = dir.path().join("caf\u{00e9}");
        fs::create_dir_all(&on_disk_nfc).unwrap();

        let after_add = add_excluded_folder(&paths, &on_disk_nfc).unwrap();
        assert_eq!(after_add.len(), 1);

        let nfd_dir = dir.path().join("cafe\u{0301}");
        assert!(is_path_excluded(&paths, &nfd_dir.join("future/secret.md")));

        // Re-adding via NFD form deduplicates cleanly.
        let after_nfd_add = add_excluded_folder(&paths, &nfd_dir).unwrap();
        assert_eq!(after_nfd_add.len(), 1);

        // Removing via NFD form removes the NFC entry.
        assert!(remove_excluded_folder(&paths, &nfd_dir).unwrap());
        assert!(!is_path_excluded(&paths, &on_disk_nfc.join("secret.md")));
    }

    #[test]
    fn test_exclude_rejects_control_chars_and_handles_redundant_slashes_dots() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        for bad in [
            "/tmp/bad\rdir",
            "/tmp/bad\ndir",
            "/tmp/bad\r\ndir",
            "/tmp/bad\0dir",
            "/tmp/bad\x07dir",
            "/tmp/bad\x1bdir",
        ] {
            let p = Path::new(bad);
            assert!(
                add_excluded_folder(&paths, p).is_err(),
                "add_excluded_folder must reject {bad:?}"
            );
            assert!(
                remove_excluded_folder(&paths, p).is_err(),
                "remove_excluded_folder must reject {bad:?}"
            );
            assert!(
                purge_excluded_from_brain(&paths, p).is_err(),
                "purge_excluded_from_brain must reject {bad:?}"
            );
            assert!(
                purge_excluded_everywhere(&paths, p).is_err(),
                "purge_excluded_everywhere must reject {bad:?}"
            );
        }

        // Lexical normalization must collapse redundant `.`, `//`, and trailing `/`
        // without breaking relative or canonicalized paths.
        assert_eq!(
            normalize_path_for_exclude(Path::new("/work//app///./sub/./")),
            PathBuf::from("/work/app/sub")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new("///")),
            PathBuf::from("/")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new("//work//app/")),
            PathBuf::from("/work/app")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new("./rel//sub/./dir///")),
            PathBuf::from("rel/sub/dir")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new(".")),
            PathBuf::from(".")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new("././")),
            PathBuf::from(".")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new("a/..")),
            PathBuf::from(".")
        );
        assert_eq!(
            normalize_path_for_exclude(Path::new("../rel//a/./")),
            PathBuf::from("../rel/a")
        );

        let secret = dir.path().join("vault-clean");
        fs::create_dir_all(&secret).unwrap();
        let canon_secret = fs::canonicalize(&secret).unwrap();
        assert_eq!(normalize_path_for_exclude(&canon_secret), canon_secret);

        // Add with redundant slashes/dots, match with another non-canonical spelling, and dedup.
        let noisy_add = format!("{}//./", secret.display());
        let added = add_excluded_folder(&paths, Path::new(&noisy_add)).unwrap();
        assert_eq!(added.len(), 1);
        assert_eq!(added[0], normalize_folder_path(&secret).unwrap());

        let noisy_dup = format!("{}///./.", secret.display());
        assert_eq!(
            add_excluded_folder(&paths, Path::new(&noisy_dup)).unwrap(),
            added
        );

        let noisy_candidate = format!("{}//./nested///file.md", secret.display());
        assert!(is_path_excluded(&paths, Path::new(&noisy_candidate)));

        // A filename containing a newline inside an excluded directory cannot bypass exclusion.
        assert!(is_path_excluded(
            &paths,
            &secret.join("sneaky\nfilename.txt")
        ));

        let noisy_remove = format!("{}///", secret.display());
        assert!(remove_excluded_folder(&paths, Path::new(&noisy_remove)).unwrap());
        assert!(!is_path_excluded(&paths, Path::new(&noisy_candidate)));
    }

    #[test]
    fn test_exclude_catches_nested_symlink_pointing_into_excluded_dir() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let excluded = dir.path().join("vault").join("secret");
        let excluded_inner = excluded.join("inner");
        let public_nested = dir.path().join("public").join("a").join("b");
        let hop_dir = dir.path().join("public").join("c");
        fs::create_dir_all(&excluded_inner).unwrap();
        fs::create_dir_all(&public_nested).unwrap();
        fs::create_dir_all(&hop_dir).unwrap();

        let secret_file = excluded_inner.join("token.env");
        fs::write(&secret_file, "API_KEY=secret").unwrap();
        let public_file = public_nested.join("readme.md");
        fs::write(&public_file, "public docs").unwrap();

        add_excluded_folder(&paths, &excluded).unwrap();
        assert!(is_path_excluded(&paths, &secret_file));
        assert!(!is_path_excluded(&paths, &public_file));

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            // Two-hop nested relative symlink chain: public/a/b/hop1 -> ../../c/hop2 -> ../../vault/secret/inner.
            let hop2 = hop_dir.join("hop2");
            symlink(Path::new("../../vault/secret/inner"), &hop2).unwrap();
            let hop1 = public_nested.join("hop1");
            symlink(Path::new("../../c/hop2"), &hop1).unwrap();

            // Existing file reached through nested symlink chain.
            assert!(is_path_excluded(&paths, &hop1.join("token.env")));

            // Non-existent descendant reached through nested symlink chain.
            assert!(is_path_excluded(
                &paths,
                &hop1.join("future").join("deep.md")
            ));

            // Symlink followed by `..` staying inside the excluded directory (non-existent target).
            assert!(is_path_excluded(
                &paths,
                &hop1.join("..").join("other_sub").join("creds.json")
            ));

            // Dangling symlink inside public pointing to a not-yet-created path inside excluded.
            let dangling = public_nested.join("dangling_secret");
            symlink(
                Path::new("../../../vault/secret/not_created_yet/keys.pem"),
                &dangling,
            )
            .unwrap();
            assert!(is_path_excluded(&paths, &dangling));
            assert!(is_path_excluded(&paths, &dangling.join("child.txt")));

            // Symlink loop in public must terminate safely without matching excluded.
            let loop_a = public_nested.join("loop_a");
            let loop_b = public_nested.join("loop_b");
            symlink(&loop_b, &loop_a).unwrap();
            symlink(&loop_a, &loop_b).unwrap();
            assert!(!is_path_excluded(&paths, &loop_a));
        }
    }

    #[test]
    fn test_purge_excluded_everywhere_evicts_symlinked_and_non_canonical_paths() {
        use crate::brain::learn::{list_pending_drafts, DraftKind, LearningDraft};
        use crate::rag::bm25::Bm25Index;
        use crate::rag::vector::VectorIndex;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret = dir.path().join("vault-secret");
        let secret_nested = secret.join("nested");
        let sibling = dir.path().join("vault-secret2");
        let public = dir.path().join("public");
        fs::create_dir_all(&secret_nested).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::create_dir_all(&public).unwrap();

        let secret_file = secret.join("keys.md");
        fs::write(&secret_file, "top secret").unwrap();
        let sibling_file = sibling.join("readme.md");
        fs::write(&sibling_file, "public sibling").unwrap();

        let non_canon_file = format!("{}//./keys.md", secret.display());
        let non_canon_secret_folder = format!("{}//./", secret.display());
        let non_canon_draft_folder = format!("{}//./nested///", secret.display());
        let sibling_str = sibling.to_string_lossy().to_string();
        let sibling_file_str = sibling_file.to_string_lossy().to_string();

        #[cfg(unix)]
        let (dir_link, file_link, dangling_link) = {
            use std::os::unix::fs::symlink;
            let dlink = public.join("secret_dir_link");
            symlink(&secret, &dlink).unwrap();
            let flink = public.join("secret_file_link.md");
            symlink(&secret_file, &flink).unwrap();
            let dangle = public.join("dangling_secret_sub");
            symlink(secret.join("future_sub"), &dangle).unwrap();
            (dlink, flink, dangle)
        };

        #[cfg(unix)]
        let mem_source_ref = dir_link.join("keys.md").to_string_lossy().to_string();
        #[cfg(not(unix))]
        let mem_source_ref = non_canon_file.clone();

        let quoting_mem = remember(
            &paths,
            RememberRequest {
                content: "Keep rotation audit trail from symlinked secret doc".to_string(),
                title: Some("Symlinked secret ref".to_string()),
                source_ref: Some(mem_source_ref.clone()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        let memdoc_id = format!("memdoc:{}", quoting_mem.id);

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut docs = vec![
            make_doc(
                "doc-non-canon",
                BrainDocKind::Markdown,
                Some(&non_canon_file),
                None,
            ),
            make_doc(
                "doc-sibling",
                BrainDocKind::Markdown,
                Some(&sibling_file_str),
                None,
            ),
            make_doc(
                &memdoc_id,
                BrainDocKind::Memory,
                Some(&mem_source_ref),
                None,
            ),
        ];

        let mut chunk_non_canon = make_chunk(
            "chunk-non-canon",
            "doc-non-canon",
            BrainDocKind::Markdown,
            Some(&non_canon_file),
        );
        chunk_non_canon.text = "evictnoncanon private key".to_string();

        let mut chunk_sibling = make_chunk(
            "chunk-sibling",
            "doc-sibling",
            BrainDocKind::Markdown,
            Some(&sibling_file_str),
        );
        chunk_sibling.text = "keepsibling public notes".to_string();

        let mut chunk_mem = make_chunk(
            "chunk-mem-1",
            &memdoc_id,
            BrainDocKind::Memory,
            Some(&mem_source_ref),
        );
        chunk_mem.text = "keepmemory explicit user note".to_string();

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut chunks = vec![chunk_non_canon, chunk_sibling, chunk_mem];
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut drafts = vec![
            LearningDraft {
                id: "draft-non-canon".to_string(),
                key: "key-non-canon".to_string(),
                kind: DraftKind::Rule,
                title: "Non-canonical folder draft".to_string(),
                content: "Secret draft with redundant slashes".to_string(),
                scope: "vault-secret".to_string(),
                source: "claude s1".to_string(),
                quote: "Secret draft with redundant slashes".to_string(),
                folder: Some(non_canon_draft_folder),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-sibling".to_string(),
                key: "key-sibling".to_string(),
                kind: DraftKind::Rule,
                title: "Sibling draft".to_string(),
                content: "Keep sibling draft".to_string(),
                scope: "vault-secret2".to_string(),
                source: "claude s2".to_string(),
                quote: "Keep sibling draft".to_string(),
                folder: Some(sibling_str),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-global".to_string(),
                key: "key-global".to_string(),
                kind: DraftKind::Lesson,
                title: "Global draft".to_string(),
                content: "Keep global draft".to_string(),
                scope: "default".to_string(),
                source: "claude s3".to_string(),
                quote: "Keep global draft".to_string(),
                folder: None,
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
        ];

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut expected_docs_removed = 1usize;
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut expected_chunks_removed = 1usize;
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut expected_drafts_removed = 1usize;

        #[cfg(unix)]
        {
            let dir_link_str = dir_link.to_string_lossy().to_string();
            let dir_link_file_str = dir_link.join("keys.md").to_string_lossy().to_string();
            let file_link_str = file_link.to_string_lossy().to_string();
            let dangling_link_str = dangling_link.to_string_lossy().to_string();
            let session_file_str = paths
                .sessions
                .join("claude/s_link.jsonl")
                .to_string_lossy()
                .to_string();

            docs.push(make_doc(
                "doc-dir-symlink",
                BrainDocKind::Markdown,
                Some(&dir_link_file_str),
                None,
            ));
            docs.push(make_doc(
                "doc-file-symlink",
                BrainDocKind::Markdown,
                Some(&file_link_str),
                None,
            ));
            docs.push(make_doc(
                "doc-session-symlink",
                BrainDocKind::Session,
                Some(&session_file_str),
                Some(&dir_link_str),
            ));

            let mut chunk_dir_sym = make_chunk(
                "chunk-dir-symlink",
                "doc-dir-symlink",
                BrainDocKind::Markdown,
                Some(&dir_link_file_str),
            );
            chunk_dir_sym.text = "evictdirsym confidential payload".to_string();

            let mut chunk_file_sym = make_chunk(
                "chunk-file-symlink",
                "doc-file-symlink",
                BrainDocKind::Markdown,
                Some(&file_link_str),
            );
            chunk_file_sym.text = "evictfilesym confidential token".to_string();

            let mut chunk_sess_sym = make_chunk(
                "chunk-session-symlink",
                "doc-session-symlink",
                BrainDocKind::Session,
                Some(&session_file_str),
            );
            chunk_sess_sym.text = "evictsesssym confidential transcript".to_string();

            chunks.push(chunk_dir_sym);
            chunks.push(chunk_file_sym);
            chunks.push(chunk_sess_sym);

            drafts.push(LearningDraft {
                id: "draft-dir-symlink".to_string(),
                key: "key-dir-symlink".to_string(),
                kind: DraftKind::Rule,
                title: "Symlinked folder draft".to_string(),
                content: "Draft recorded via symlink".to_string(),
                scope: "vault-secret".to_string(),
                source: "claude s4".to_string(),
                quote: "Draft recorded via symlink".to_string(),
                folder: Some(dir_link_str),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            });
            drafts.push(LearningDraft {
                id: "draft-dangling-symlink".to_string(),
                key: "key-dangling-symlink".to_string(),
                kind: DraftKind::Lesson,
                title: "Dangling symlink folder draft".to_string(),
                content: "Draft recorded via dangling symlink".to_string(),
                scope: "vault-secret".to_string(),
                source: "claude s5".to_string(),
                quote: "Draft recorded via dangling symlink".to_string(),
                folder: Some(dangling_link_str),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            });

            expected_docs_removed += 3;
            expected_chunks_removed += 3;
            expected_drafts_removed += 2;
        }

        save_jsonl_atomic(&documents_file(&paths), &docs).unwrap();
        save_jsonl_atomic(&chunks_file(&paths), &chunks).unwrap();
        save_jsonl_atomic(&paths.brain.join("drafts.jsonl"), &drafts).unwrap();

        let initial_stats = crate::rag::index_brain(&paths).unwrap();
        assert_eq!(initial_stats.chunks_indexed, chunks.len());

        let report =
            purge_excluded_everywhere(&paths, Path::new(&non_canon_secret_folder)).unwrap();
        assert_eq!(report.folder, normalize_folder_path(&secret).unwrap());
        assert_eq!(report.docs_removed, expected_docs_removed);
        assert_eq!(report.chunks_removed, expected_chunks_removed);
        assert_eq!(report.rag_chunks_evicted, expected_chunks_removed);
        assert_eq!(report.drafts_removed, expected_drafts_removed);
        assert_eq!(report.quoting_memories.len(), 1);
        assert!(report.quoting_memories[0].contains(&quoting_mem.id));

        let remaining_docs = load_documents(&paths).unwrap();
        let remaining_doc_ids: Vec<&str> = remaining_docs.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(remaining_doc_ids.len(), 2);
        assert!(remaining_doc_ids.contains(&"doc-sibling"));
        assert!(remaining_doc_ids.contains(&memdoc_id.as_str()));

        let remaining_chunks = load_chunks(&paths).unwrap();
        let remaining_chunk_ids: Vec<&str> =
            remaining_chunks.iter().map(|c| c.id.as_str()).collect();
        assert_eq!(remaining_chunk_ids.len(), 2);
        assert!(remaining_chunk_ids.contains(&"chunk-sibling"));
        assert!(remaining_chunk_ids.contains(&"chunk-mem-1"));

        let bm25 = Bm25Index::load(&paths).unwrap().unwrap();
        assert_eq!(bm25.doc_count(), 2);
        assert!(bm25.search("evictnoncanon", 5).is_empty());
        assert!(bm25.search("evictdirsym", 5).is_empty());
        assert!(bm25.search("evictfilesym", 5).is_empty());
        assert!(bm25.search("evictsesssym", 5).is_empty());
        assert_eq!(bm25.search("keepsibling", 5).len(), 1);
        assert_eq!(bm25.search("keepmemory", 5).len(), 1);

        let vectors = VectorIndex::load(&paths).unwrap().unwrap();
        assert_eq!(vectors.len(), 2);
        assert!(vectors.vector_for("chunk-non-canon").is_none());
        assert!(vectors.vector_for("chunk-dir-symlink").is_none());
        assert!(vectors.vector_for("chunk-file-symlink").is_none());
        assert!(vectors.vector_for("chunk-session-symlink").is_none());
        assert!(vectors.vector_for("chunk-sibling").is_some());
        assert!(vectors.vector_for("chunk-mem-1").is_some());

        let refreshed_stats = crate::rag::load_stats(&paths).unwrap();
        assert_eq!(refreshed_stats.chunks_indexed, 2);

        let remaining_drafts = list_pending_drafts(&paths, None).unwrap();
        let remaining_draft_ids: Vec<&str> =
            remaining_drafts.iter().map(|d| d.id.as_str()).collect();
        assert_eq!(remaining_draft_ids, ["draft-sibling", "draft-global"]);

        // Explicit user memory referencing the excluded symlinked path is preserved.
        let all_memories = load_all_memories(&paths).unwrap();
        assert_eq!(all_memories.len(), 1);
        assert_eq!(all_memories[0].id, quoting_mem.id);
    }

    #[test]
    fn test_phase38_exclude_handles_dangling_symlink_into_excluded_dir_and_bidi() {
        use crate::brain::learn::{list_pending_drafts, DraftKind, LearningDraft};
        use crate::rag::bm25::Bm25Index;
        use crate::rag::vector::VectorIndex;
        use serde_json::json;

        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        // 1. BiDi override/isolate/mark characters must be rejected in exclusion inputs.
        for bad in [
            "/tmp/bad\u{202E}dir",
            "/tmp/bad\u{2066}dir\u{2069}",
            "/tmp/bad\u{200E}dir",
            "/tmp/bad\u{200F}dir",
            "/tmp/bad\u{061C}dir",
        ] {
            let p = Path::new(bad);
            for err in [
                add_excluded_folder(&paths, p).unwrap_err(),
                remove_excluded_folder(&paths, p).unwrap_err(),
                purge_excluded_from_brain(&paths, p).unwrap_err(),
                purge_excluded_everywhere(&paths, p).unwrap_err(),
            ] {
                assert!(
                    err.to_string().contains("control characters"),
                    "unexpected error for {bad:?}: {err}"
                );
            }
        }

        let secret = dir.path().join("vault-secret");
        let sibling = dir.path().join("vault-secret2");
        let public = dir.path().join("public");
        fs::create_dir_all(&secret).unwrap();
        fs::create_dir_all(&sibling).unwrap();
        fs::create_dir_all(&public).unwrap();

        let secret_file = secret.join("keys.md");
        fs::write(&secret_file, "top secret").unwrap();
        let sibling_file = sibling.join("readme.md");
        fs::write(&sibling_file, "public sibling").unwrap();

        let secret_file_str = secret_file.to_string_lossy().to_string();
        let sibling_str = sibling.to_string_lossy().to_string();
        let sibling_file_str = sibling_file.to_string_lossy().to_string();
        let bidi_wrapped_secret_file = format!("\u{202E}{}\u{202C}", secret_file.display());
        let bidi_inner_secret_file = secret.join("report\u{202E}fdp.txt");
        let bidi_inner_secret_str = bidi_inner_secret_file.to_string_lossy().to_string();

        #[cfg(unix)]
        let (dangling_rel, dangling_abs, dangling_sibling, loop_a) = {
            use std::os::unix::fs::symlink;
            let rel = public.join("dangling_into_secret.md");
            symlink(Path::new("../vault-secret/missing_sub/keys.md"), &rel).unwrap();
            let abs = public.join("dangling_abs_secret.md");
            symlink(secret.join("ghost/creds.env"), &abs).unwrap();
            let sib = public.join("dangling_into_sibling.md");
            symlink(Path::new("../vault-secret2/missing_sub/readme.md"), &sib).unwrap();
            let la = public.join("broken_loop_a");
            let lb = public.join("broken_loop_b");
            symlink(&lb, &la).unwrap();
            symlink(&la, &lb).unwrap();

            assert!(fs::canonicalize(&rel).is_err());
            assert!(fs::canonicalize(&abs).is_err());
            assert!(fs::canonicalize(&sib).is_err());
            assert!(fs::canonicalize(&la).is_err());
            (rel, abs, sib, la)
        };

        let quoting_mem = remember(
            &paths,
            RememberRequest {
                content: "Keep explicit rotation reminder".to_string(),
                title: Some("Explicit secret ref".to_string()),
                source_ref: Some(secret_file_str.clone()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        let memdoc_id = format!("memdoc:{}", quoting_mem.id);

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut docs = vec![
            make_doc(
                "doc-bidi-wrapped",
                BrainDocKind::Markdown,
                Some(&bidi_wrapped_secret_file),
                None,
            ),
            make_doc(
                "doc-bidi-inner",
                BrainDocKind::Markdown,
                Some(&bidi_inner_secret_str),
                None,
            ),
            make_doc(
                "doc-sibling",
                BrainDocKind::Markdown,
                Some(&sibling_file_str),
                None,
            ),
            make_doc(
                &memdoc_id,
                BrainDocKind::Memory,
                Some(&secret_file_str),
                None,
            ),
        ];

        let mut chunk_bidi_wrapped = make_chunk(
            "chunk-bidi-wrapped",
            "doc-bidi-wrapped",
            BrainDocKind::Markdown,
            Some(&bidi_wrapped_secret_file),
        );
        chunk_bidi_wrapped.text = "evictbidiwrapped confidential token".to_string();

        let mut chunk_bidi_inner = make_chunk(
            "chunk-bidi-inner",
            "doc-bidi-inner",
            BrainDocKind::Markdown,
            Some(&bidi_inner_secret_str),
        );
        chunk_bidi_inner.text = "evictbidiinner confidential token".to_string();

        let mut chunk_sibling = make_chunk(
            "chunk-sibling",
            "doc-sibling",
            BrainDocKind::Markdown,
            Some(&sibling_file_str),
        );
        chunk_sibling.text = "keepsibling public notes".to_string();

        let mut chunk_mem = make_chunk(
            "chunk-mem-1",
            &memdoc_id,
            BrainDocKind::Memory,
            Some(&secret_file_str),
        );
        chunk_mem.text = "keepmemory explicit user note".to_string();

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut chunks = vec![
            chunk_bidi_wrapped,
            chunk_bidi_inner,
            chunk_sibling,
            chunk_mem,
        ];

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut drafts = vec![
            LearningDraft {
                id: "draft-bidi-wrapped".to_string(),
                key: "key-bidi-wrapped".to_string(),
                kind: DraftKind::Rule,
                title: "BiDi wrapped secret draft".to_string(),
                content: "Secret draft wrapped in BiDi isolates".to_string(),
                scope: "vault-secret".to_string(),
                source: "claude s1".to_string(),
                quote: "Secret draft wrapped in BiDi isolates".to_string(),
                folder: Some(format!("\u{2066}{}\u{2069}", secret.display())),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
            LearningDraft {
                id: "draft-sibling".to_string(),
                key: "key-sibling".to_string(),
                kind: DraftKind::Rule,
                title: "Sibling draft".to_string(),
                content: "Keep sibling draft".to_string(),
                scope: "vault-secret2".to_string(),
                source: "claude s2".to_string(),
                quote: "Keep sibling draft".to_string(),
                folder: Some(sibling_str),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            },
        ];

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut feedback_records = vec![
            json!({
                "id": "fb-note-secret",
                "timestamp": "2026-01-01T00:00:00Z",
                "kind": "wrong_citation",
                "query": "where are keys",
                "namespace": "default",
                "note": format!("leaked from {secret_file_str}")
            }),
            json!({
                "id": "fb-chunk-ref",
                "timestamp": "2026-01-01T00:00:00Z",
                "kind": "wrong_citation",
                "query": "rotation policy",
                "namespace": "default",
                "wrong_chunk_ids": ["chunk-bidi-wrapped"],
                "note": "evicted chunk ref"
            }),
            json!({
                "id": "fb-bidi-note",
                "timestamp": "2026-01-01T00:00:00Z",
                "kind": "user_correction",
                "query": "check source",
                "namespace": "default",
                "note": format!("source: {bidi_wrapped_secret_file}")
            }),
            json!({
                "id": "fb-sibling",
                "timestamp": "2026-01-01T00:00:00Z",
                "kind": "positive_signal",
                "query": "public docs",
                "namespace": "default",
                "note": format!("reference {sibling_file_str}")
            }),
        ];

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut blackboard_entries = vec![
            json!({
                "id": "bb-content-secret",
                "scope": "default",
                "agent": "codex",
                "kind": "finding",
                "title": "Secret key location",
                "content": format!("Found keys at {secret_file_str}."),
                "tags": ["audit"],
                "resolved": false,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "expires_at": "2099-01-01T00:00:00Z"
            }),
            json!({
                "id": "bb-bidi-secret",
                "scope": "default",
                "agent": "codex",
                "kind": "warning",
                "title": "BiDi ref",
                "content": format!("Check \u{2066}{secret_file_str}\u{2069} now"),
                "tags": ["security"],
                "resolved": false,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "expires_at": "2099-01-01T00:00:00Z"
            }),
            json!({
                "id": "bb-sibling",
                "scope": "default",
                "agent": "codex",
                "kind": "finding",
                "title": "Sibling docs",
                "content": format!("Safe docs at {sibling_file_str}"),
                "tags": ["docs"],
                "resolved": false,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "expires_at": "2099-01-01T00:00:00Z"
            }),
        ];

        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut expected_docs_removed = 2usize;
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut expected_chunks_removed = 2usize;
        #[cfg_attr(not(unix), allow(unused_mut))]
        let mut expected_drafts_removed = 1usize;

        #[cfg(unix)]
        {
            let dangling_rel_str = dangling_rel.to_string_lossy().to_string();
            let dangling_abs_str = dangling_abs.to_string_lossy().to_string();
            let dangling_sib_str = dangling_sibling.to_string_lossy().to_string();

            docs.push(make_doc(
                "doc-dangling-rel",
                BrainDocKind::Markdown,
                Some(&dangling_rel_str),
                None,
            ));
            docs.push(make_doc(
                "doc-dangling-abs",
                BrainDocKind::Markdown,
                Some(&dangling_abs_str),
                None,
            ));
            docs.push(make_doc(
                "doc-dangling-sibling",
                BrainDocKind::Markdown,
                Some(&dangling_sib_str),
                None,
            ));

            let mut chunk_dangling_rel = make_chunk(
                "chunk-dangling-rel",
                "doc-dangling-rel",
                BrainDocKind::Markdown,
                Some(&dangling_rel_str),
            );
            chunk_dangling_rel.text = "evictdanglingrel confidential token".to_string();

            let mut chunk_dangling_abs = make_chunk(
                "chunk-dangling-abs",
                "doc-dangling-abs",
                BrainDocKind::Markdown,
                Some(&dangling_abs_str),
            );
            chunk_dangling_abs.text = "evictdanglingabs confidential token".to_string();

            let mut chunk_dangling_sib = make_chunk(
                "chunk-dangling-sibling",
                "doc-dangling-sibling",
                BrainDocKind::Markdown,
                Some(&dangling_sib_str),
            );
            chunk_dangling_sib.text = "keepdanglingsibling public notes".to_string();

            chunks.push(chunk_dangling_rel);
            chunks.push(chunk_dangling_abs);
            chunks.push(chunk_dangling_sib);

            drafts.push(LearningDraft {
                id: "draft-dangling-rel".to_string(),
                key: "key-dangling-rel".to_string(),
                kind: DraftKind::Lesson,
                title: "Dangling secret draft".to_string(),
                content: "Draft via dangling symlink into excluded folder".to_string(),
                scope: "vault-secret".to_string(),
                source: "claude s3".to_string(),
                quote: "Draft via dangling symlink into excluded folder".to_string(),
                folder: Some(dangling_rel_str.clone()),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            });
            drafts.push(LearningDraft {
                id: "draft-dangling-sibling".to_string(),
                key: "key-dangling-sibling".to_string(),
                kind: DraftKind::Lesson,
                title: "Dangling sibling draft".to_string(),
                content: "Draft via dangling symlink into sibling folder".to_string(),
                scope: "vault-secret2".to_string(),
                source: "claude s4".to_string(),
                quote: "Draft via dangling symlink into sibling folder".to_string(),
                folder: Some(dangling_sib_str.clone()),
                created_at: "2026-01-01T00:00:00Z".to_string(),
            });

            feedback_records.push(json!({
                "id": "fb-dangling-secret",
                "timestamp": "2026-01-01T00:00:00Z",
                "kind": "low_confidence_miss",
                "query": "dangling key ref",
                "namespace": "default",
                "note": format!("see {dangling_rel_str}")
            }));
            feedback_records.push(json!({
                "id": "fb-dangling-sibling",
                "timestamp": "2026-01-01T00:00:00Z",
                "kind": "positive_signal",
                "query": "dangling sibling ref",
                "namespace": "default",
                "note": format!("see {dangling_sib_str}")
            }));

            blackboard_entries.push(json!({
                "id": "bb-dangling-secret",
                "scope": "default",
                "agent": "codex",
                "kind": "artifact",
                "title": "Dangling secret link",
                "content": format!("Inspect {dangling_abs_str}"),
                "tags": ["symlink"],
                "resolved": false,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "expires_at": "2099-01-01T00:00:00Z"
            }));
            blackboard_entries.push(json!({
                "id": "bb-dangling-sibling",
                "scope": "default",
                "agent": "codex",
                "kind": "artifact",
                "title": "Dangling sibling link",
                "content": format!("Inspect {dangling_sib_str}"),
                "tags": ["symlink"],
                "resolved": false,
                "created_at": "2026-01-01T00:00:00Z",
                "updated_at": "2026-01-01T00:00:00Z",
                "expires_at": "2099-01-01T00:00:00Z"
            }));

            expected_docs_removed += 2;
            expected_chunks_removed += 2;
            expected_drafts_removed += 1;
        }

        save_jsonl_atomic(&documents_file(&paths), &docs).unwrap();
        save_jsonl_atomic(&chunks_file(&paths), &chunks).unwrap();
        save_jsonl_atomic(&paths.brain.join("drafts.jsonl"), &drafts).unwrap();
        save_jsonl_atomic(
            &paths.evals.join("retrieval_feedback.jsonl"),
            &feedback_records,
        )
        .unwrap();
        fs::write(
            paths.brain.join("blackboard.json"),
            serde_json::to_string_pretty(&blackboard_entries).unwrap(),
        )
        .unwrap();

        let initial_stats = crate::rag::index_brain(&paths).unwrap();
        assert_eq!(initial_stats.chunks_indexed, chunks.len());

        // 2. Purge excluded folder everywhere and verify existing purge counts stay exact.
        let report = purge_excluded_everywhere(&paths, &secret).unwrap();
        assert_eq!(report.folder, normalize_folder_path(&secret).unwrap());
        assert_eq!(report.docs_removed, expected_docs_removed);
        assert_eq!(report.chunks_removed, expected_chunks_removed);
        assert_eq!(report.rag_chunks_evicted, expected_chunks_removed);
        assert_eq!(report.drafts_removed, expected_drafts_removed);
        assert_eq!(report.quoting_memories.len(), 1);
        assert!(report.quoting_memories[0].contains(&quoting_mem.id));

        // Filename with BiDi override inside excluded folder cannot bypass exclusion.
        assert!(is_path_excluded(&paths, &bidi_inner_secret_file));

        #[cfg(unix)]
        {
            assert!(is_path_excluded(&paths, &dangling_rel));
            assert!(is_path_excluded(&paths, &dangling_rel.join("child.txt")));
            assert!(is_path_excluded(&paths, &dangling_abs));
            assert!(!is_path_excluded(&paths, &dangling_sibling));
            assert!(!is_path_excluded(&paths, &loop_a));
        }

        // Verify RAG indexes evicted all excluded/dangling/BiDi chunks.
        let bm25 = Bm25Index::load(&paths).unwrap().unwrap();
        assert!(bm25.search("evictbidiwrapped", 5).is_empty());
        assert!(bm25.search("evictbidiinner", 5).is_empty());
        assert!(bm25.search("evictdanglingrel", 5).is_empty());
        assert!(bm25.search("evictdanglingabs", 5).is_empty());
        assert_eq!(bm25.search("keepsibling", 5).len(), 1);
        assert_eq!(bm25.search("keepmemory", 5).len(), 1);

        let vectors = VectorIndex::load(&paths).unwrap().unwrap();
        assert!(vectors.vector_for("chunk-bidi-wrapped").is_none());
        assert!(vectors.vector_for("chunk-bidi-inner").is_none());
        assert!(vectors.vector_for("chunk-dangling-rel").is_none());
        assert!(vectors.vector_for("chunk-dangling-abs").is_none());
        assert!(vectors.vector_for("chunk-sibling").is_some());
        assert!(vectors.vector_for("chunk-mem-1").is_some());
        #[cfg(unix)]
        {
            assert_eq!(bm25.search("keepdanglingsibling", 5).len(), 1);
            assert!(vectors.vector_for("chunk-dangling-sibling").is_some());
        }

        // Verify drafts pruned excluded dangling/BiDi entries while preserving sibling drafts.
        let remaining_draft_ids: Vec<String> = list_pending_drafts(&paths, None)
            .unwrap()
            .into_iter()
            .map(|d| d.id)
            .collect();
        #[cfg(unix)]
        assert_eq!(
            remaining_draft_ids,
            ["draft-sibling", "draft-dangling-sibling"]
        );
        #[cfg(not(unix))]
        assert_eq!(remaining_draft_ids, ["draft-sibling"]);

        // Verify retrieval_feedback.jsonl pruned excluded/dangling/BiDi/evicted-chunk records.
        let fb_raw = fs::read_to_string(paths.evals.join("retrieval_feedback.jsonl")).unwrap();
        let remaining_fb_ids: Vec<String> = fb_raw
            .lines()
            .filter(|line| !line.trim().is_empty())
            .map(|line| {
                serde_json::from_str::<serde_json::Value>(line).unwrap()["id"]
                    .as_str()
                    .unwrap()
                    .to_string()
            })
            .collect();
        #[cfg(unix)]
        assert_eq!(remaining_fb_ids, ["fb-sibling", "fb-dangling-sibling"]);
        #[cfg(not(unix))]
        assert_eq!(remaining_fb_ids, ["fb-sibling"]);

        // Verify blackboard.json pruned excluded/dangling/BiDi entries while keeping sibling entries.
        let bb_raw = fs::read_to_string(paths.brain.join("blackboard.json")).unwrap();
        let remaining_bb: Vec<serde_json::Value> = serde_json::from_str(&bb_raw).unwrap();
        let remaining_bb_ids: Vec<&str> = remaining_bb
            .iter()
            .map(|entry| entry["id"].as_str().unwrap())
            .collect();
        #[cfg(unix)]
        assert_eq!(remaining_bb_ids, ["bb-sibling", "bb-dangling-sibling"]);
        #[cfg(not(unix))]
        assert_eq!(remaining_bb_ids, ["bb-sibling"]);

        // Second invocation is idempotent and preserves sibling records + explicit memory.
        let second = purge_excluded_everywhere(&paths, &secret).unwrap();
        assert_eq!(second.docs_removed, 0);
        assert_eq!(second.chunks_removed, 0);
        assert_eq!(second.rag_chunks_evicted, 0);
        assert_eq!(second.drafts_removed, 0);
        assert_eq!(second.quoting_memories, report.quoting_memories);
    }

    #[test]
    fn test_purge_excluded_everywhere_cleans_graph_raptor_and_code_impact() {
        use crate::graphrag::code_impact::{
            load_code_impact, save_code_impact, CodeEdge, CodeImpactIndex, CodeLanguage, CodeSymbol,
        };
        use crate::graphrag::graph::{build_graph_snapshot, load_graph, save_graph};
        use crate::graphrag::hippo::{build_and_save_hippo_dual_graph, load_hippo_dual_graph};
        use crate::rag::raptor::{build_and_save_raptor_tree, load_raptor_tree, raptor_tree_path};

        let store_dir = tempdir().unwrap();
        let workspace_dir = tempdir().unwrap();
        let paths = StorePaths::from_root(store_dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let repo = workspace_dir.path().join("repo");
        let secret_dir = repo.join("secret");
        let sibling_dir = repo.join("secret2");
        fs::create_dir_all(&secret_dir).unwrap();
        fs::create_dir_all(&sibling_dir).unwrap();

        let secret_file = secret_dir.join("vault.rs");
        let sibling_file = sibling_dir.join("public.rs");
        fs::write(&secret_file, "pub fn vault_secret() {}\n").unwrap();
        fs::write(&sibling_file, "pub fn public_api() {}\n").unwrap();

        let secret_file_str = secret_file.to_string_lossy().to_string();
        let sibling_file_str = sibling_file.to_string_lossy().to_string();

        let mut secret_doc = make_doc(
            "doc-secret",
            BrainDocKind::CodeFile,
            Some(&secret_file_str),
            None,
        );
        secret_doc.title = "VaultSecretService".to_string();
        secret_doc.content =
            "VaultSecretService uses SecretCipherEngine for confidential vault keys.".to_string();

        let mut sibling_doc = make_doc(
            "doc-sibling",
            BrainDocKind::CodeFile,
            Some(&sibling_file_str),
            None,
        );
        sibling_doc.title = "PublicCatalogService".to_string();
        sibling_doc.content =
            "PublicCatalogService uses PublicSearchIndex for catalog queries.".to_string();

        let mut secret_chunk = make_chunk(
            "chunk-secret",
            "doc-secret",
            BrainDocKind::CodeFile,
            Some(&secret_file_str),
        );
        secret_chunk.text = secret_doc.content.clone();

        let mut sibling_chunk = make_chunk(
            "chunk-sibling",
            "doc-sibling",
            BrainDocKind::CodeFile,
            Some(&sibling_file_str),
        );
        sibling_chunk.text = sibling_doc.content.clone();

        save_jsonl_atomic(&documents_file(&paths), &[secret_doc.clone(), sibling_doc.clone()])
            .unwrap();
        save_jsonl_atomic(&chunks_file(&paths), &[secret_chunk.clone(), sibling_chunk.clone()])
            .unwrap();

        let graph_snapshot = build_graph_snapshot(
            &[secret_doc.clone(), sibling_doc.clone()],
            &[secret_chunk.clone(), sibling_chunk.clone()],
        );
        save_graph(&paths, &graph_snapshot).unwrap();
        build_and_save_hippo_dual_graph(&paths).unwrap();
        build_and_save_raptor_tree(&paths).unwrap();

        let impact = CodeImpactIndex {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            root_dir: Some(repo.to_string_lossy().to_string()),
            files_indexed: vec![
                "secret/vault.rs".to_string(),
                "secret2/public.rs".to_string(),
            ],
            symbols: vec![
                CodeSymbol {
                    id: "sym-secret".to_string(),
                    name: "vault_secret".to_string(),
                    kind: "fn".to_string(),
                    file_path: "secret/vault.rs".to_string(),
                    line: 1,
                    language: CodeLanguage::Rust,
                    exported: true,
                },
                CodeSymbol {
                    id: "sym-public".to_string(),
                    name: "public_api".to_string(),
                    kind: "fn".to_string(),
                    file_path: "secret2/public.rs".to_string(),
                    line: 1,
                    language: CodeLanguage::Rust,
                    exported: true,
                },
            ],
            edges: vec![
                CodeEdge {
                    from_file: "secret2/public.rs".to_string(),
                    to_file: "secret/vault.rs".to_string(),
                    relation: "calls_symbol".to_string(),
                    symbol_or_ref: "vault_secret".to_string(),
                },
                CodeEdge {
                    from_file: "secret2/public.rs".to_string(),
                    to_file: "secret2/public.rs".to_string(),
                    relation: "imports".to_string(),
                    symbol_or_ref: "public_api".to_string(),
                },
            ],
            routes: vec![
                ("/api/vault".to_string(), "secret/vault.rs".to_string()),
                ("/api/public".to_string(), "secret2/public.rs".to_string()),
            ],
            mcp_tools: vec![
                ("brain_vault".to_string(), "secret/vault.rs".to_string()),
                ("brain_public".to_string(), "secret2/public.rs".to_string()),
            ],
        };
        save_code_impact(&paths, &impact).unwrap();

        let report = purge_excluded_everywhere(&paths, &secret_dir).unwrap();
        assert_eq!(report.docs_removed, 1);
        assert_eq!(report.chunks_removed, 1);

        // 1. graph/graph.json patched: secret doc evicted, sibling doc preserved.
        let patched_graph = load_graph(&paths).unwrap().unwrap();
        assert!(patched_graph
            .entities
            .iter()
            .all(|e| !e.source_doc_ids.iter().any(|id| id == "doc-secret")));
        assert!(patched_graph
            .entities
            .iter()
            .any(|e| e.source_doc_ids.iter().any(|id| id == "doc-sibling")));

        // 1b. graph/hippo_dual_graph.json patched: secret doc/passages/phrases evicted, sibling preserved.
        let patched_hippo = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert!(patched_hippo
            .passages
            .iter()
            .all(|p| p.doc_id != "doc-secret"));
        assert!(patched_hippo
            .passages
            .iter()
            .any(|p| p.doc_id == "doc-sibling"));
        assert!(patched_hippo
            .triples
            .iter()
            .all(|t| t.doc_id != "doc-secret"));
        assert!(patched_hippo
            .phrases
            .iter()
            .all(|ph| !ph.passage_ids.iter().any(|pid| pid == "passage:chunk-secret")));

        // 2. rag/raptor_tree.json rebuilt cleanly without doc-secret.
        let rebuilt_raptor = load_raptor_tree(&paths).unwrap().unwrap();
        assert!(rebuilt_raptor
            .nodes
            .iter()
            .all(|n| !n.source_doc_ids.iter().any(|id| id == "doc-secret")));
        assert!(rebuilt_raptor
            .nodes
            .iter()
            .any(|n| n.source_doc_ids.iter().any(|id| id == "doc-sibling")));

        // 3. graph/code_impact.json pruned of secret/vault.rs while keeping secret2/public.rs.
        let pruned_impact = load_code_impact(&paths).unwrap().unwrap();
        assert_eq!(pruned_impact.files_indexed, vec!["secret2/public.rs"]);
        assert_eq!(pruned_impact.symbols.len(), 1);
        assert_eq!(pruned_impact.symbols[0].file_path, "secret2/public.rs");
        assert_eq!(pruned_impact.edges.len(), 1);
        assert_eq!(pruned_impact.edges[0].from_file, "secret2/public.rs");
        assert_eq!(pruned_impact.edges[0].to_file, "secret2/public.rs");
        assert_eq!(
            pruned_impact.routes,
            vec![("/api/public".to_string(), "secret2/public.rs".to_string())]
        );
        assert_eq!(
            pruned_impact.mcp_tools,
            vec![("brain_public".to_string(), "secret2/public.rs".to_string())]
        );

        // 4. Purging the last remaining folder removes rag/raptor_tree.json cleanly
        //    and leaves zero passages/phrases/triples in graph/hippo_dual_graph.json.
        let final_report = purge_excluded_everywhere(&paths, &sibling_dir).unwrap();
        assert_eq!(final_report.docs_removed, 1);
        assert!(!raptor_tree_path(&paths).exists());
        if let Some(final_hippo) = load_hippo_dual_graph(&paths).unwrap() {
            assert!(final_hippo.passages.is_empty());
            assert!(final_hippo.phrases.is_empty());
            assert!(final_hippo.triples.is_empty());
        }
    }

    #[test]
    fn test_purge_excluded_everywhere_evicts_stale_hippo_passages_when_docs_already_removed() {
        use crate::graphrag::hippo::{build_and_save_hippo_dual_graph, load_hippo_dual_graph};

        let store_dir = tempdir().unwrap();
        let workspace_dir = tempdir().unwrap();
        let paths = StorePaths::from_root(store_dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret_dir = workspace_dir.path().join("repo").join("secret");
        let sibling_dir = workspace_dir.path().join("repo").join("secret2");
        fs::create_dir_all(&secret_dir).unwrap();
        fs::create_dir_all(&sibling_dir).unwrap();

        let secret_file = secret_dir.join("vault.rs");
        let sibling_file = sibling_dir.join("public.rs");
        fs::write(&secret_file, "pub fn vault_secret() {}\n").unwrap();
        fs::write(&sibling_file, "pub fn public_api() {}\n").unwrap();

        let secret_file_str = secret_file.to_string_lossy().to_string();
        let sibling_file_str = sibling_file.to_string_lossy().to_string();

        let mut secret_doc = make_doc(
            "doc-secret-stale",
            BrainDocKind::CodeFile,
            Some(&secret_file_str),
            None,
        );
        secret_doc.title = "VaultSecretService".to_string();
        secret_doc.content =
            "VaultSecretService uses SecretCipherEngine for confidential vault operations."
                .to_string();

        let mut sibling_doc = make_doc(
            "doc-sibling-keep",
            BrainDocKind::CodeFile,
            Some(&sibling_file_str),
            None,
        );
        sibling_doc.title = "PublicCatalogService".to_string();
        sibling_doc.content =
            "PublicCatalogService uses PublicSearchIndex for catalog queries.".to_string();

        let mut secret_chunk = make_chunk(
            "chunk-secret-stale",
            "doc-secret-stale",
            BrainDocKind::CodeFile,
            Some(&secret_file_str),
        );
        secret_chunk.text = secret_doc.content.clone();

        let mut sibling_chunk = make_chunk(
            "chunk-sibling-keep",
            "doc-sibling-keep",
            BrainDocKind::CodeFile,
            Some(&sibling_file_str),
        );
        sibling_chunk.text = sibling_doc.content.clone();

        save_jsonl_atomic(&documents_file(&paths), &[secret_doc, sibling_doc.clone()]).unwrap();
        save_jsonl_atomic(&chunks_file(&paths), &[secret_chunk, sibling_chunk.clone()]).unwrap();
        build_and_save_hippo_dual_graph(&paths).unwrap();

        // Simulate documents.jsonl / chunks.jsonl already lacking doc-secret-stale while
        // hippo_dual_graph.json still carries stale passages referencing the excluded path.
        save_jsonl_atomic(&documents_file(&paths), &[sibling_doc]).unwrap();
        save_jsonl_atomic(&chunks_file(&paths), &[sibling_chunk]).unwrap();

        let report = purge_excluded_everywhere(&paths, &secret_dir).unwrap();
        assert_eq!(report.docs_removed, 0);

        let patched_hippo = load_hippo_dual_graph(&paths).unwrap().unwrap();
        assert!(patched_hippo
            .passages
            .iter()
            .all(|p| p.doc_id != "doc-secret-stale"));
        assert!(patched_hippo
            .passages
            .iter()
            .any(|p| p.doc_id == "doc-sibling-keep"));
        assert!(patched_hippo
            .triples
            .iter()
            .all(|t| t.doc_id != "doc-secret-stale"));
    }

    #[test]
    fn test_phase45_purge_excluded_removes_orphaned_synaptic_weights() {
        use crate::graphrag::hippo::{
            build_and_save_hippo_dual_graph, canonical_synaptic_edge_key, load_synaptic_store,
            save_synaptic_store, synaptic_weights_path, SynapticEdgeRecord, SynapticWeightStore,
            SYNAPTIC_WEIGHT_STORE_VERSION,
        };

        // 1. When synaptic_weights.json does not exist, purge creates zero synaptic_weights.json.
        let no_weights_store_dir = tempdir().unwrap();
        let no_weights_ws = tempdir().unwrap();
        let no_weights_paths = StorePaths::from_root(no_weights_store_dir.path().to_path_buf());
        no_weights_paths.ensure_dirs().unwrap();

        let nw_secret_dir = no_weights_ws.path().join("repo").join("private");
        fs::create_dir_all(&nw_secret_dir).unwrap();
        let nw_secret_file = nw_secret_dir.join("notes.rs");
        fs::write(&nw_secret_file, "pub fn private_note() {}\n").unwrap();
        let nw_secret_str = nw_secret_file.to_string_lossy().to_string();

        let nw_doc = make_doc(
            "doc-nw-secret",
            BrainDocKind::CodeFile,
            Some(&nw_secret_str),
            None,
        );
        let nw_chunk = make_chunk(
            "chunk-nw-secret",
            "doc-nw-secret",
            BrainDocKind::CodeFile,
            Some(&nw_secret_str),
        );
        save_jsonl_atomic(&documents_file(&no_weights_paths), &[nw_doc]).unwrap();
        save_jsonl_atomic(&chunks_file(&no_weights_paths), &[nw_chunk]).unwrap();

        assert!(!synaptic_weights_path(&no_weights_paths).exists());
        let nw_report = purge_excluded_everywhere(&no_weights_paths, &nw_secret_dir).unwrap();
        assert_eq!(nw_report.docs_removed, 1);
        assert_eq!(nw_report.chunks_removed, 1);
        assert!(!synaptic_weights_path(&no_weights_paths).exists());

        // 2. When synaptic_weights.json exists, excluding a folder purges its synaptic edges
        //    while keeping surviving docs' edges intact (even across shared phrases).
        let store_dir = tempdir().unwrap();
        let workspace_dir = tempdir().unwrap();
        let paths = StorePaths::from_root(store_dir.path().to_path_buf());
        paths.ensure_dirs().unwrap();

        let secret_dir = workspace_dir.path().join("repo").join("secret");
        let sibling_dir = workspace_dir.path().join("repo").join("secret2");
        fs::create_dir_all(&secret_dir).unwrap();
        fs::create_dir_all(&sibling_dir).unwrap();

        let secret_file = secret_dir.join("vault.rs");
        let sibling_file = sibling_dir.join("public.rs");
        fs::write(&secret_file, "pub fn vault_cipher() {}\n").unwrap();
        fs::write(&sibling_file, "pub fn public_catalog() {}\n").unwrap();

        let secret_file_str = secret_file.to_string_lossy().to_string();
        let sibling_file_str = sibling_file.to_string_lossy().to_string();

        let mut secret_doc = make_doc(
            "doc-secret-syn",
            BrainDocKind::CodeFile,
            Some(&secret_file_str),
            None,
        );
        secret_doc.title = "VaultCipherService".to_string();
        secret_doc.content =
            "VaultCipherService routes internal requests via SharedRouter.".to_string();

        let mut sibling_doc = make_doc(
            "doc-sibling-syn",
            BrainDocKind::CodeFile,
            Some(&sibling_file_str),
            None,
        );
        sibling_doc.title = "PublicCatalogService".to_string();
        sibling_doc.content =
            "PublicCatalogService serves catalog queries via SharedRouter.".to_string();

        let mut secret_chunk = make_chunk(
            "chunk-secret-syn",
            "doc-secret-syn",
            BrainDocKind::CodeFile,
            Some(&secret_file_str),
        );
        secret_chunk.text = secret_doc.content.clone();

        let mut sibling_chunk = make_chunk(
            "chunk-sibling-syn",
            "doc-sibling-syn",
            BrainDocKind::CodeFile,
            Some(&sibling_file_str),
        );
        sibling_chunk.text = sibling_doc.content.clone();

        save_jsonl_atomic(&documents_file(&paths), &[secret_doc, sibling_doc]).unwrap();
        save_jsonl_atomic(&chunks_file(&paths), &[secret_chunk, sibling_chunk]).unwrap();
        build_and_save_hippo_dual_graph(&paths).unwrap();

        let make_edge = |ns: &str, a: &str, b: &str, multiplier: f64, reason: &str| {
            let (edge_key, node_a, node_b) = canonical_synaptic_edge_key(ns, a, b);
            (
                edge_key.clone(),
                SynapticEdgeRecord {
                    edge_key,
                    node_a,
                    node_b,
                    namespace: ns.to_string(),
                    multiplier,
                    ltp_count: 2,
                    ltd_count: 0,
                    last_updated: "2026-12-27T04:55:00Z".to_string(),
                    last_reason: reason.to_string(),
                },
            )
        };

        let mut edges = BTreeMap::new();
        for (k, v) in [
            make_edge(
                "default",
                "phrase:sharedrouter",
                "passage:chunk-secret-syn",
                1.45,
                "positive_signal",
            ),
            make_edge(
                "default",
                "phrase:vaultcipherservice",
                "passage:chunk-secret-syn",
                0.65,
                "wrong_citation",
            ),
            make_edge(
                "default",
                "phrase:sharedrouter",
                "passage:chunk-sibling-syn",
                1.60,
                "positive_signal",
            ),
            make_edge(
                "default",
                "phrase:publiccatalogservice",
                "passage:chunk-sibling-syn",
                1.30,
                "positive_signal",
            ),
        ] {
            edges.insert(k, v);
        }

        let seeded = SynapticWeightStore {
            version: SYNAPTIC_WEIGHT_STORE_VERSION,
            updated_at: "2026-12-27T04:55:00Z".to_string(),
            total_ltp_events: 6,
            total_ltd_events: 2,
            total_decay_runs: 0,
            edges,
        };
        save_synaptic_store(&paths, &seeded).unwrap();

        let report = purge_excluded_everywhere(&paths, &secret_dir).unwrap();
        assert_eq!(report.docs_removed, 1);
        assert_eq!(report.chunks_removed, 1);

        let after_first = load_synaptic_store(&paths).unwrap().unwrap();
        assert_eq!(after_first.edges.len(), 2);
        assert!(after_first.edges.values().all(|e| {
            e.node_a != "passage:chunk-secret-syn"
                && e.node_b != "passage:chunk-secret-syn"
                && e.node_a != "chunk-secret-syn"
                && e.node_b != "chunk-secret-syn"
        }));

        let (shared_sibling_key, _, _) = canonical_synaptic_edge_key(
            "default",
            "phrase:sharedrouter",
            "passage:chunk-sibling-syn",
        );
        let (catalog_sibling_key, _, _) = canonical_synaptic_edge_key(
            "default",
            "phrase:publiccatalogservice",
            "passage:chunk-sibling-syn",
        );
        let shared_edge = after_first
            .edges
            .get(&shared_sibling_key)
            .expect("surviving shared-phrase sibling edge must remain intact");
        assert!((shared_edge.multiplier - 1.60).abs() < 1e-6);
        let catalog_edge = after_first
            .edges
            .get(&catalog_sibling_key)
            .expect("surviving catalog sibling edge must remain intact");
        assert!((catalog_edge.multiplier - 1.30).abs() < 1e-6);

        // 3. Even when docs/chunks were already removed earlier (removed_ids empty),
        //    stale synaptic edges referencing the excluded folder path are purged cleanly.
        let mut stale_store = after_first;
        let stale_node = format!("passage:{secret_file_str}");
        let (stale_key, stale_edge) = make_edge(
            "default",
            "phrase:orphan",
            &stale_node,
            1.25,
            "positive_signal",
        );
        stale_store.edges.insert(stale_key.clone(), stale_edge);
        save_synaptic_store(&paths, &stale_store).unwrap();

        let second_report = purge_excluded_everywhere(&paths, &secret_dir).unwrap();
        assert_eq!(second_report.docs_removed, 0);
        assert_eq!(second_report.chunks_removed, 0);

        let after_second = load_synaptic_store(&paths).unwrap().unwrap();
        assert_eq!(after_second.edges.len(), 2);
        assert!(!after_second.edges.contains_key(&stale_key));
        assert!(after_second.edges.contains_key(&shared_sibling_key));
        assert!(after_second.edges.contains_key(&catalog_sibling_key));
    }
}
