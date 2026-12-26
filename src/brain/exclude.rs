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
use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::env;
use std::ffi::OsStr;
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Component, Path, PathBuf};

const MAX_EXCLUDE_FILE_BYTES: u64 = 4 * 1024 * 1024;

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
/// Rejects empty/whitespace-only paths and paths containing NUL bytes. Resolves
/// symlinks and macOS `/var` <-> `/private/var` aliases cleanly when the path or
/// any ancestor exists on disk. Returns the updated sorted, deduplicated list.
pub fn add_excluded_folder(paths: &StorePaths, folder: &Path) -> Result<Vec<String>> {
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
        let Ok(norm_excl) = normalize_folder_path(Path::new(raw_excl)) else {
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
    let (report, _) = purge_excluded_from_brain_inner(paths, folder)?;
    Ok(report)
}

/// Record `folder` into `exclude.json` and purge all derived artifacts belonging to
/// `folder` across the Second Brain store:
/// - `documents.jsonl` and `chunks.jsonl`
/// - persisted BM25F and dense vector RAG indexes (plus `stats.json`)
/// - pending learning drafts in `drafts.jsonl`
///
/// Preserves user-authored explicit memories in `memories.jsonl` (and their
/// `memdoc:` mirrors), returning any memories whose `source_ref` points inside
/// `folder` in [`DeepExcludePurgeReport::quoting_memories`].
pub fn purge_excluded_everywhere(
    paths: &StorePaths,
    folder: &Path,
) -> Result<DeepExcludePurgeReport> {
    add_excluded_folder(paths, folder)?;

    let (brain_report, removed_chunk_ids) = purge_excluded_from_brain_inner(paths, folder)?;

    let mut rag_chunks_evicted = 0usize;
    for chunk_id in &removed_chunk_ids {
        if crate::rag::remove_chunk_from_indexes(paths, chunk_id)? {
            rag_chunks_evicted += 1;
        }
    }

    let drafts_removed =
        crate::brain::learn::prune_drafts_for_folder(paths, Path::new(&brain_report.folder))?;

    Ok(DeepExcludePurgeReport {
        folder: brain_report.folder,
        docs_removed: brain_report.docs_removed,
        chunks_removed: brain_report.chunks_removed,
        rag_chunks_evicted,
        drafts_removed,
        quoting_memories: brain_report.quoting_memories,
    })
}

fn purge_excluded_from_brain_inner(
    paths: &StorePaths,
    folder: &Path,
) -> Result<(ExcludePurgeReport, BTreeSet<String>)> {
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

    Ok((
        ExcludePurgeReport {
            folder: normalized_folder,
            docs_removed,
            chunks_removed,
            quoting_memories,
        },
        removed_chunk_ids,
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
        if trimmed.is_empty() || trimmed.starts_with('#') || trimmed.contains('\0') {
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
        let matches = !trimmed.contains('\0')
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
        if let Ok(norm) = normalize_folder_path(Path::new(raw)) {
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
    match dirs::home_dir() {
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

fn normalize_lexical(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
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
    out
}

fn canonicalize_best_effort(abs: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(abs) {
        return strip_windows_verbatim(canon);
    }

    let lexical = normalize_lexical(abs);
    if let Ok(canon) = fs::canonicalize(&lexical) {
        return strip_windows_verbatim(canon);
    }

    // Canonicalize the deepest existing ancestor (e.g. resolving macOS /var -> /private/var
    // or a symlinked parent folder) and re-append the remaining normalized components.
    let mut tail: Vec<&OsStr> = Vec::new();
    let mut cur = lexical.as_path();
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
            return resolved;
        }
        cur = parent;
    }

    lexical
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

#[cfg(any(target_os = "macos", target_os = "windows"))]
fn comparison_path(path: &Path) -> PathBuf {
    let mut out = PathBuf::new();
    for comp in path.components() {
        match comp {
            Component::Normal(part) => {
                if let Some(s) = part.to_str() {
                    out.push(s.to_lowercase());
                } else {
                    out.push(part);
                }
            }
            Component::Prefix(prefix) => {
                if let Some(s) = prefix.as_os_str().to_str() {
                    out.push(s.to_lowercase());
                } else {
                    out.push(prefix.as_os_str());
                }
            }
            other => out.push(other.as_os_str()),
        }
    }
    out
}

#[cfg(not(any(target_os = "macos", target_os = "windows")))]
fn comparison_path(path: &Path) -> PathBuf {
    path.to_path_buf()
}

fn extract_local_path_ref(raw: &str) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return None;
    }

    let stripped = if let Some(rest) = trimmed.strip_prefix("file://") {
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
}
