//! Pure-Rust Live Vault / Repo File Watcher & Incremental Sync Engine.
//!
//! Tracks watched local directories and files via lightweight `(size_bytes, modified_epoch_ms)`
//! metadata polling with lazy SHA-256 content hashing (0 content reads for unchanged files),
//! enforces folder exclusion rules (`exclude.json`) and bounded non-symlink traversal, and
//! drives incremental Second Brain ingestion, Hybrid RAG chunk patching, and Knowledge Graph
//! patching.

use crate::config::{atomic_write, verify_within_base, StorePaths};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::collections::{BTreeMap, BTreeSet};
use std::ffi::{OsStr, OsString};
use std::fs::{self, File};
use std::io::{ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::time::{Instant, UNIX_EPOCH};
use walkdir::WalkDir;

const DEFAULT_WATCH_INTERVAL_SECS: u64 = 30;
const MAX_WATCH_ROOTS: usize = 64;
const MAX_WATCH_DEPTH: usize = 8;
const MAX_WATCH_OPEN_FDS: usize = 64;
const MAX_WATCH_FILES: usize = 2_000;
const MAX_WATCH_FILE_BYTES: u64 = 2 * 1024 * 1024;
const MAX_WATCH_JSON_BYTES: u64 = 16 * 1024 * 1024;
const HASH_BUF_BYTES: usize = 8 * 1024;

const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    "venv",
    ".obsidian",
    ".next",
    ".nuxt",
    ".turbo",
    ".cache",
    ".idea",
    ".vscode",
];

fn default_watch_namespace() -> String {
    "default".to_string()
}

fn default_watch_interval_secs() -> u64 {
    DEFAULT_WATCH_INTERVAL_SECS
}

fn default_true_watch() -> bool {
    true
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct WatchConfig {
    #[serde(default)]
    pub paths: Vec<String>,
    #[serde(default = "default_watch_namespace")]
    pub namespace: String,
    #[serde(default = "default_watch_interval_secs")]
    pub interval_secs: u64,
    #[serde(default = "default_true_watch")]
    pub redact_pii: bool,
    #[serde(default = "default_true_watch")]
    pub auto_patch_graph: bool,
    #[serde(default = "default_true_watch")]
    pub auto_patch_rag: bool,
}

impl Default for WatchConfig {
    fn default() -> Self {
        Self {
            paths: Vec::new(),
            namespace: default_watch_namespace(),
            interval_secs: default_watch_interval_secs(),
            redact_pii: default_true_watch(),
            auto_patch_graph: default_true_watch(),
            auto_patch_rag: default_true_watch(),
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct FileFingerprint {
    pub path: String,
    pub size_bytes: u64,
    pub modified_epoch_ms: u128,
    pub content_hash: String,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct WatchState {
    pub updated_at: String,
    pub files: BTreeMap<String, FileFingerprint>,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct WatchDelta {
    pub added: Vec<String>,
    pub modified: Vec<String>,
    pub removed: Vec<String>,
    pub unchanged: usize,
    pub excluded_skipped: usize,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize, Default)]
pub struct WatchSyncReport {
    pub delta: WatchDelta,
    pub docs_updated: usize,
    pub docs_removed: usize,
    pub rag_chunks_synced: usize,
    pub graph_entities_total: usize,
    pub graph_edges_total: usize,
    pub synced_at: String,
    pub elapsed_ms: u64,
}

/// Canonical on-disk JSON path for watcher configuration (`<paths.brain>/watch_config.json`).
pub fn watch_config_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join("watch_config.json")
}

/// Canonical on-disk JSON path for persisted file fingerprints (`<paths.brain>/watch_state.json`).
pub fn watch_state_path(paths: &StorePaths) -> PathBuf {
    paths.brain.join("watch_state.json")
}

/// Load persisted watcher configuration from `<paths.brain>/watch_config.json`,
/// returning [`WatchConfig::default`] when no configuration file exists yet.
pub fn load_watch_config(paths: &StorePaths) -> Result<WatchConfig> {
    let path = watch_config_path(paths);
    let Some(mut cfg) = read_bounded_json::<WatchConfig>(&path, MAX_WATCH_JSON_BYTES)? else {
        return Ok(WatchConfig::default());
    };
    cfg.namespace = normalize_watch_namespace(&cfg.namespace)?;
    if cfg.interval_secs == 0 {
        cfg.interval_secs = default_watch_interval_secs();
    }
    Ok(cfg)
}

/// Validate and atomically persist watcher configuration to `<paths.brain>/watch_config.json`.
pub fn save_watch_config(paths: &StorePaths, cfg: &WatchConfig) -> Result<()> {
    let sanitized = WatchConfig {
        paths: validate_watch_paths(&cfg.paths)?,
        namespace: normalize_watch_namespace(&cfg.namespace)?,
        interval_secs: if cfg.interval_secs == 0 {
            default_watch_interval_secs()
        } else {
            cfg.interval_secs
        },
        redact_pii: cfg.redact_pii,
        auto_patch_graph: cfg.auto_patch_graph,
        auto_patch_rag: cfg.auto_patch_rag,
    };

    paths.ensure_dirs()?;
    let json = serde_json::to_string_pretty(&sanitized)
        .context("failed to serialize watcher configuration")?;
    let target = watch_config_path(paths);
    atomic_write(&target, json.as_bytes())
        .with_context(|| format!("failed to persist watch config to {}", target.display()))
}

/// Load the last persisted file fingerprint table from `<paths.brain>/watch_state.json`,
/// returning an empty [`WatchState`] if none exists yet.
pub fn load_watch_state(paths: &StorePaths) -> Result<WatchState> {
    let path = watch_state_path(paths);
    Ok(read_bounded_json::<WatchState>(&path, MAX_WATCH_JSON_BYTES)?.unwrap_or_default())
}

/// Scan all configured watch roots and compute the incremental [`WatchDelta`] and next
/// [`WatchState`] relative to the persisted state on disk.
///
/// Enforces strict path validation (max 64 roots, no NUL/control characters), bounded
/// non-symlink traversal (`max_depth(8)`, `follow_links(false)`), build/hidden directory
/// skipping, `exclude.json` enforcement, max 2,000 files, max 2 MiB per file, and lazy
/// SHA-256 hashing (0 content reads when `(size_bytes, modified_epoch_ms)` is unchanged).
pub fn scan_watch_delta(paths: &StorePaths, cfg: &WatchConfig) -> Result<(WatchDelta, WatchState)> {
    let prev_state = load_watch_state(paths)?;
    scan_watch_delta_with_state(paths, cfg, &prev_state)
}

/// Run a single incremental watcher synchronization pass over `cfg.paths`.
///
/// - When no files were added, modified, or removed, persists updated metadata in
///   `watch_state.json` if needed (e.g. after a same-content `touch`) and returns
///   immediately with zero ingest, RAG, or Knowledge Graph work.
/// - Otherwise performs incremental delta ingestion, optional incremental Hybrid RAG
///   chunk patching (`cfg.auto_patch_rag`), optional incremental Knowledge Graph patching
///   (`cfg.auto_patch_graph`), and atomically persists the updated [`WatchState`].
pub fn sync_watched_paths_once(paths: &StorePaths, cfg: &WatchConfig) -> Result<WatchSyncReport> {
    let started = Instant::now();
    let namespace = normalize_watch_namespace(&cfg.namespace)?;
    let prev_state = load_watch_state(paths)?;
    let (delta, next_state) = scan_watch_delta_with_state(paths, cfg, &prev_state)?;

    let has_changes =
        !delta.added.is_empty() || !delta.modified.is_empty() || !delta.removed.is_empty();
    if !has_changes {
        if next_state.files != prev_state.files
            || (!watch_state_path(paths).exists() && !next_state.files.is_empty())
        {
            save_watch_state(paths, &next_state)?;
        }
        return Ok(WatchSyncReport {
            delta,
            docs_updated: 0,
            docs_removed: 0,
            rag_chunks_synced: 0,
            graph_entities_total: 0,
            graph_edges_total: 0,
            synced_at: Utc::now().to_rfc3339(),
            elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
        });
    }

    let mut changed_paths: Vec<PathBuf> =
        Vec::with_capacity(delta.added.len() + delta.modified.len());
    changed_paths.extend(delta.added.iter().map(PathBuf::from));
    changed_paths.extend(delta.modified.iter().map(PathBuf::from));
    let removed_paths: Vec<PathBuf> = delta.removed.iter().map(PathBuf::from).collect();

    let delta_ingest = crate::brain::ingest::ingest_delta_paths(
        paths,
        &changed_paths,
        &removed_paths,
        &namespace,
        cfg.redact_pii,
    )?;

    let rag_chunks_synced = if cfg.auto_patch_rag
        && (!delta_ingest.removed_chunk_ids.is_empty() || !delta_ingest.added_chunks.is_empty())
    {
        let rag_stats = crate::rag::sync_doc_chunks_incremental(
            paths,
            &delta_ingest.removed_chunk_ids,
            &delta_ingest.added_chunks,
        )?;
        rag_stats.chunks_indexed
    } else {
        0
    };

    let (graph_entities_total, graph_edges_total) = if cfg.auto_patch_graph
        && (!delta_ingest.changed_doc_ids.is_empty() || !delta_ingest.removed_doc_ids.is_empty())
    {
        let _patch = crate::graphrag::patch_graph_incremental(
            paths,
            &delta_ingest.changed_doc_ids,
            &delta_ingest.removed_doc_ids,
        )?;
        // Incremental HippoRAG dual-graph patch when an index already exists; propagate errors
        // so watch_state.json does not advance past a failed graph patch.
        if crate::graphrag::hippo::hippo_dual_graph_path(paths).exists() {
            crate::graphrag::hippo::patch_hippo_dual_graph_for_docs(
                paths,
                &delta_ingest.changed_doc_ids,
                &delta_ingest.removed_doc_ids,
            )?;
        }
        match crate::graphrag::graph::load_graph(paths)? {
            Some(snapshot) => (snapshot.entities.len(), snapshot.edges.len()),
            None => (0, 0),
        }
    } else {
        (0, 0)
    };

    if !delta_ingest.removed_chunk_ids.is_empty()
        && crate::graphrag::hippo::synaptic_weights_path(paths).exists()
    {
        crate::graphrag::hippo::purge_synaptic_edges_for_passages(
            paths,
            &delta_ingest.removed_chunk_ids,
        )?;
    }

    save_watch_state(paths, &next_state)?;

    Ok(WatchSyncReport {
        delta,
        docs_updated: delta_ingest.docs_updated,
        docs_removed: delta_ingest.docs_removed,
        rag_chunks_synced,
        graph_entities_total,
        graph_edges_total,
        synced_at: Utc::now().to_rfc3339(),
        elapsed_ms: u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX),
    })
}

fn save_watch_state(paths: &StorePaths, state: &WatchState) -> Result<()> {
    paths.ensure_dirs()?;
    let json =
        serde_json::to_string_pretty(state).context("failed to serialize watcher state")?;
    let target = watch_state_path(paths);
    atomic_write(&target, json.as_bytes())
        .with_context(|| format!("failed to persist watch state to {}", target.display()))
}

struct ScanAccumulator<'a> {
    prev_state: &'a WatchState,
    excluded_folders: Vec<String>,
    guarded_roots: Vec<PathBuf>,
    seen: BTreeSet<String>,
    next_files: BTreeMap<String, FileFingerprint>,
    delta: WatchDelta,
}

impl<'a> ScanAccumulator<'a> {
    fn new(paths: &StorePaths, prev_state: &'a WatchState) -> Result<Self> {
        let excluded_folders = crate::brain::exclude::list_excluded_folders(paths)?;
        let guarded_roots = collect_guarded_store_roots(paths);
        Ok(Self {
            prev_state,
            excluded_folders,
            guarded_roots,
            seen: BTreeSet::new(),
            next_files: BTreeMap::new(),
            delta: WatchDelta::default(),
        })
    }

    fn is_at_file_limit(&self) -> bool {
        self.next_files.len() >= MAX_WATCH_FILES
    }

    fn consider_file(&mut self, canon_file: &Path, root_canon: Option<&Path>) -> Result<()> {
        if self.is_at_file_limit() {
            return Ok(());
        }
        if root_canon.is_some_and(|base| !canon_file.starts_with(base)) {
            return Ok(());
        }
        // Never self-watch persisted store artifacts (root, brain, rag, graph).
        if is_guarded_store_path(canon_file, &self.guarded_roots) {
            return Ok(());
        }
        if !is_supported_watch_file(canon_file) {
            return Ok(());
        }

        let Ok(meta) = fs::symlink_metadata(canon_file) else {
            return Ok(());
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            return Ok(());
        }
        let size_bytes = meta.len();
        if size_bytes > MAX_WATCH_FILE_BYTES {
            return Ok(());
        }

        let path_str = canon_file.to_string_lossy().into_owned();
        if !self.seen.insert(path_str.clone()) {
            return Ok(());
        }

        if crate::brain::exclude::is_path_excluded_against(&self.excluded_folders, canon_file) {
            self.delta.excluded_skipped += 1;
            return Ok(());
        }

        let modified_ms = modified_epoch_ms(&meta);
        if let Some(prev) = self.prev_state.files.get(&path_str) {
            if prev.size_bytes == size_bytes
                && modified_ms > 0
                && prev.modified_epoch_ms == modified_ms
                && !prev.content_hash.is_empty()
            {
                self.delta.unchanged += 1;
                self.next_files.insert(
                    path_str.clone(),
                    FileFingerprint {
                        path: path_str,
                        size_bytes,
                        modified_epoch_ms: modified_ms,
                        content_hash: prev.content_hash.clone(),
                    },
                );
                return Ok(());
            }

            let Some(content_hash) = compute_file_sha256(canon_file, MAX_WATCH_FILE_BYTES)? else {
                return Ok(());
            };
            if prev.content_hash == content_hash {
                self.delta.unchanged += 1;
            } else {
                self.delta.modified.push(path_str.clone());
            }
            self.next_files.insert(
                path_str.clone(),
                FileFingerprint {
                    path: path_str,
                    size_bytes,
                    modified_epoch_ms: modified_ms,
                    content_hash,
                },
            );
            return Ok(());
        }

        let Some(content_hash) = compute_file_sha256(canon_file, MAX_WATCH_FILE_BYTES)? else {
            return Ok(());
        };
        self.delta.added.push(path_str.clone());
        self.next_files.insert(
            path_str.clone(),
            FileFingerprint {
                path: path_str,
                size_bytes,
                modified_epoch_ms: modified_ms,
                content_hash,
            },
        );
        Ok(())
    }
}

fn scan_watch_delta_with_state(
    paths: &StorePaths,
    cfg: &WatchConfig,
    prev_state: &WatchState,
) -> Result<(WatchDelta, WatchState)> {
    let validated_roots = validate_watch_paths(&cfg.paths)?;
    let mut acc = ScanAccumulator::new(paths, prev_state)?;

    for raw_root in &validated_roots {
        if acc.is_at_file_limit() {
            break;
        }
        let root_path = Path::new(raw_root);
        let Ok(meta) = fs::symlink_metadata(root_path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }

        if meta.is_file() {
            let Ok(canon_file) = fs::canonicalize(root_path) else {
                continue;
            };
            acc.consider_file(&canon_file, None)?;
            continue;
        }

        if !meta.is_dir() {
            continue;
        }

        let Ok(canon_root) = fs::canonicalize(root_path) else {
            continue;
        };

        scan_watched_dir(&mut acc, &canon_root)?;
    }

    for old_path in prev_state.files.keys() {
        if !acc.next_files.contains_key(old_path) {
            acc.delta.removed.push(old_path.clone());
        }
    }

    acc.delta.added.sort();
    acc.delta.modified.sort();
    acc.delta.removed.sort();

    let next_state = WatchState {
        updated_at: Utc::now().to_rfc3339(),
        files: acc.next_files,
    };
    Ok((acc.delta, next_state))
}

fn scan_watched_dir(acc: &mut ScanAccumulator<'_>, root_canon: &Path) -> Result<()> {
    if is_guarded_store_path(root_canon, &acc.guarded_roots) {
        return Ok(());
    }
    let mut visited_dirs = BTreeSet::new();
    visited_dirs.insert(root_canon.to_path_buf());
    let guarded_roots = acc.guarded_roots.clone();

    let walker = WalkDir::new(root_canon)
        .follow_links(false)
        .max_depth(MAX_WATCH_DEPTH)
        .max_open(MAX_WATCH_OPEN_FDS)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(move |entry| {
            should_descend_entry(entry, root_canon, &mut visited_dirs, &guarded_roots)
        });

    for entry_res in walker {
        if acc.is_at_file_limit() {
            break;
        }
        let Ok(entry) = entry_res else {
            continue;
        };
        if entry.path_is_symlink() || !entry.file_type().is_file() {
            continue;
        }
        let Ok(verified) = verify_within_base(root_canon, entry.path()) else {
            continue;
        };
        acc.consider_file(&verified, Some(root_canon))?;
    }

    Ok(())
}

fn validate_watch_paths(raw_paths: &[String]) -> Result<Vec<String>> {
    if raw_paths.len() > MAX_WATCH_ROOTS {
        bail!(
            "watch path count {} exceeds maximum allowed {}",
            raw_paths.len(),
            MAX_WATCH_ROOTS
        );
    }

    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(raw_paths.len());
    for raw in raw_paths {
        let valid = validate_watch_path(raw)?;
        if seen.insert(valid.clone()) {
            out.push(valid);
        }
    }
    Ok(out)
}

fn validate_watch_path(raw: &str) -> Result<String> {
    if raw.chars().any(char::is_control) {
        bail!("watch path must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        bail!("watch path must not be empty");
    }
    Ok(trimmed.to_string())
}

fn normalize_watch_namespace(raw: &str) -> Result<String> {
    if raw.chars().any(char::is_control) {
        bail!("watch namespace must not contain NUL or control characters");
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        Ok(default_watch_namespace())
    } else {
        Ok(trimmed.to_string())
    }
}

fn read_bounded_json<T: DeserializeOwned>(path: &Path, max_bytes: u64) -> Result<Option<T>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to inspect {}", path.display()));
        }
    };
    if meta.file_type().is_symlink() {
        bail!("refusing to read symlink file: {}", path.display());
    }
    if !meta.is_file() {
        bail!("expected regular file at {}", path.display());
    }
    if meta.len() > max_bytes {
        bail!(
            "file {} exceeds maximum size ({} > {} bytes)",
            path.display(),
            meta.len(),
            max_bytes
        );
    }

    let file = File::open(path).with_context(|| format!("failed to open {}", path.display()))?;
    let cap = usize::try_from(meta.len()).unwrap_or(4096).min(1024 * 1024);
    let mut buf = Vec::with_capacity(cap);
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .with_context(|| format!("failed to read {}", path.display()))?;
    if buf.len() as u64 > max_bytes {
        bail!(
            "file {} grew beyond maximum size ({} bytes)",
            path.display(),
            max_bytes
        );
    }

    let parsed = serde_json::from_slice(&buf)
        .with_context(|| format!("failed to parse JSON from {}", path.display()))?;
    Ok(Some(parsed))
}

fn canonicalize_with_fallback(path: &Path) -> PathBuf {
    if let Ok(canon) = fs::canonicalize(path) {
        return canon;
    }
    let mut suffix: Vec<OsString> = Vec::new();
    let mut current = path;
    while let Some(parent) = current.parent() {
        if let Some(name) = current.file_name() {
            suffix.push(name.to_os_string());
        } else {
            break;
        }
        if let Ok(mut canon_parent) = fs::canonicalize(parent) {
            for part in suffix.into_iter().rev() {
                canon_parent.push(part);
            }
            return canon_parent;
        }
        current = parent;
    }
    path.to_path_buf()
}

fn collect_guarded_store_roots(paths: &StorePaths) -> Vec<PathBuf> {
    let mut roots = BTreeSet::new();
    for raw in [&paths.root, &paths.brain, &paths.rag, &paths.graph] {
        if raw.as_os_str().is_empty() {
            continue;
        }
        roots.insert(canonicalize_with_fallback(raw));
        roots.insert(raw.clone());
    }
    roots.into_iter().collect()
}

fn is_guarded_store_path(path: &Path, guarded_roots: &[PathBuf]) -> bool {
    guarded_roots.iter().any(|guarded| path.starts_with(guarded))
}

fn should_descend_entry(
    entry: &walkdir::DirEntry,
    root_canon: &Path,
    visited_dirs: &mut BTreeSet<PathBuf>,
    guarded_roots: &[PathBuf],
) -> bool {
    if entry.depth() == 0 {
        return !is_guarded_store_path(root_canon, guarded_roots);
    }
    if entry.path_is_symlink() {
        return false;
    }
    let Ok(meta) = fs::symlink_metadata(entry.path()) else {
        return false;
    };
    if meta.file_type().is_symlink() {
        return false;
    }
    if meta.is_dir() {
        if is_skipped_dir(entry.file_name()) {
            return false;
        }
        let Ok(canon_dir) = verify_within_base(root_canon, entry.path()) else {
            return false;
        };
        if is_guarded_store_path(&canon_dir, guarded_roots) {
            return false;
        }
        // Prevent symlink or mount cycles from revisiting an already-walked directory.
        return visited_dirs.insert(canon_dir);
    }
    true
}

fn is_skipped_dir(name: &OsStr) -> bool {
    name.to_str()
        .is_some_and(|s| s.starts_with('.') || SKIPPED_DIRS.contains(&s))
}

fn is_supported_watch_file(path: &Path) -> bool {
    let file_name_lower = path
        .file_name()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if file_name_lower.is_empty() {
        return false;
    }
    if file_name_lower.ends_with(".env.example")
        || file_name_lower == "dockerfile"
        || file_name_lower == ".dockerfile"
        || file_name_lower.starts_with("dockerfile.")
        || file_name_lower == "makefile"
        || file_name_lower == "gnumakefile"
    {
        return true;
    }
    if file_name_lower.starts_with('.') {
        return false;
    }

    let ext = path
        .extension()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    matches!(
        ext.as_str(),
        "md" | "markdown"
            | "mdx"
            | "rst"
            | "org"
            | "adoc"
            | "rs"
            | "py"
            | "js"
            | "jsx"
            | "ts"
            | "tsx"
            | "go"
            | "java"
            | "c"
            | "h"
            | "cpp"
            | "sh"
            | "toml"
            | "yaml"
            | "yml"
            | "sql"
            | "dockerfile"
            | "txt"
            | "csv"
            | "tsv"
            | "json"
            | "jsonl"
            | "html"
            | "htm"
    )
}

fn modified_epoch_ms(meta: &fs::Metadata) -> u128 {
    meta.modified()
        .ok()
        .and_then(|t| t.duration_since(UNIX_EPOCH).ok())
        .map_or(0, |d| d.as_millis())
}

fn compute_file_sha256(path: &Path, max_bytes: u64) -> Result<Option<String>> {
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to inspect {}", path.display()));
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() > max_bytes {
        return Ok(None);
    }

    let mut file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(None),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to open {}", path.display()));
        }
    };

    let open_meta = file
        .metadata()
        .with_context(|| format!("failed to inspect open file {}", path.display()))?;
    if !open_meta.is_file() || open_meta.len() > max_bytes {
        return Ok(None);
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::MetadataExt;
        if open_meta.dev() != meta.dev() || open_meta.ino() != meta.ino() {
            return Ok(None);
        }
    }

    let mut hasher = Sha256::new();
    let mut buf = [0u8; HASH_BUF_BYTES];
    let mut total_read = 0u64;

    loop {
        match file.read(&mut buf) {
            Ok(0) => break,
            Ok(n) => {
                total_read = total_read.saturating_add(n as u64);
                if total_read > max_bytes {
                    return Ok(None);
                }
                hasher.update(&buf[..n]);
            }
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => {
                return Err(err).with_context(|| format!("failed to read {}", path.display()));
            }
        }
    }

    Ok(Some(hex::encode(hasher.finalize())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::exclude::add_excluded_folder;
    use crate::brain::ingest::load_documents;
    use std::time::{Duration, SystemTime};
    use tempfile::tempdir;

    fn bump_mtime(path: &Path, secs: u64) {
        let current = fs::metadata(path)
            .and_then(|m| m.modified())
            .unwrap_or_else(|_| SystemTime::now());
        let target = current + Duration::from_secs(secs);
        let file = File::options().write(true).open(path).unwrap();
        file.set_modified(target).unwrap();
    }

    #[test]
    fn test_watch_config_roundtrip_and_defaults() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));

        assert_eq!(
            watch_config_path(&paths),
            paths.brain.join("watch_config.json")
        );
        assert_eq!(
            watch_state_path(&paths),
            paths.brain.join("watch_state.json")
        );

        let initial = load_watch_config(&paths).unwrap();
        assert_eq!(initial, WatchConfig::default());
        assert!(initial.paths.is_empty());
        assert_eq!(initial.namespace, "default");
        assert_eq!(initial.interval_secs, DEFAULT_WATCH_INTERVAL_SECS);
        assert!(initial.redact_pii);
        assert!(initial.auto_patch_graph);
        assert!(initial.auto_patch_rag);

        let from_empty_json: WatchConfig = serde_json::from_str("{}").unwrap();
        assert_eq!(from_empty_json, WatchConfig::default());

        let custom = WatchConfig {
            paths: vec![
                dir.path().join("vault").to_string_lossy().into_owned(),
                dir.path().join("repo").to_string_lossy().into_owned(),
            ],
            namespace: "work".to_string(),
            interval_secs: 15,
            redact_pii: false,
            auto_patch_graph: true,
            auto_patch_rag: false,
        };
        save_watch_config(&paths, &custom).unwrap();
        let reloaded = load_watch_config(&paths).unwrap();
        assert_eq!(reloaded, custom);

        // Reject NUL/control characters and excessive root counts.
        let mut bad_nul = custom.clone();
        bad_nul.paths = vec!["/tmp/bad\0path".to_string()];
        assert!(save_watch_config(&paths, &bad_nul).is_err());

        let mut bad_ctrl = custom.clone();
        bad_ctrl.paths = vec!["/tmp/bad\npath".to_string()];
        assert!(save_watch_config(&paths, &bad_ctrl).is_err());

        let mut too_many = custom;
        too_many.paths = (0..=MAX_WATCH_ROOTS)
            .map(|idx| format!("/tmp/watch-root-{idx}"))
            .collect();
        assert!(save_watch_config(&paths, &too_many).is_err());
    }

    #[test]
    fn test_scan_watch_delta_detects_added_modified_removed_and_skips_unchanged() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let vault = dir.path().join("vault");
        fs::create_dir_all(&vault).unwrap();

        let note_a = vault.join("a.md");
        let code_b = vault.join("b.rs");
        let binary_img = vault.join("diagram.png");
        fs::write(&note_a, "# Alpha\nInitial body.\n").unwrap();
        fs::write(&code_b, "pub fn answer() -> u32 { 42 }\n").unwrap();
        fs::write(&binary_img, [0x89, b'P', b'N', b'G']).unwrap();

        let cfg = WatchConfig {
            paths: vec![vault.to_string_lossy().into_owned()],
            ..WatchConfig::default()
        };

        let (delta1, state1) = scan_watch_delta(&paths, &cfg).unwrap();
        assert_eq!(delta1.added.len(), 2);
        assert!(delta1.modified.is_empty());
        assert!(delta1.removed.is_empty());
        assert_eq!(delta1.unchanged, 0);
        assert_eq!(state1.files.len(), 2);
        assert!(!delta1.added.iter().any(|p| p.ends_with("diagram.png")));

        save_watch_state(&paths, &state1).unwrap();

        // Second scan with no edits reports all files unchanged.
        let (delta2, state2) = scan_watch_delta(&paths, &cfg).unwrap();
        assert!(delta2.added.is_empty());
        assert!(delta2.modified.is_empty());
        assert!(delta2.removed.is_empty());
        assert_eq!(delta2.unchanged, 2);
        assert_eq!(state2.files, state1.files);

        // Modify a.md, delete b.rs, and add c.json.
        fs::write(&note_a, "# Alpha\nUpdated content with new facts.\n").unwrap();
        bump_mtime(&note_a, 5);
        fs::remove_file(&code_b).unwrap();
        let data_c = vault.join("c.json");
        fs::write(&data_c, r#"{"service":"panyaforge","status":"ok"}"#).unwrap();

        let (delta3, state3) = scan_watch_delta(&paths, &cfg).unwrap();
        assert_eq!(delta3.added.len(), 1);
        assert!(delta3.added[0].ends_with("c.json"));
        assert_eq!(delta3.modified.len(), 1);
        assert!(delta3.modified[0].ends_with("a.md"));
        assert_eq!(delta3.removed.len(), 1);
        assert!(delta3.removed[0].ends_with("b.rs"));
        assert_eq!(delta3.unchanged, 0);
        assert_eq!(state3.files.len(), 2);
    }

    #[test]
    fn test_scan_watch_delta_respects_excluded_folders_and_skips_git_target() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let vault = dir.path().join("repo");
        let secret_dir = vault.join("secret");
        let git_dir = vault.join(".git");
        let target_dir = vault.join("target").join("debug");
        let node_modules_dir = vault.join("node_modules").join("pkg");
        let hidden_dir = vault.join(".cache_notes");

        for d in [
            &secret_dir,
            &git_dir,
            &target_dir,
            &node_modules_dir,
            &hidden_dir,
        ] {
            fs::create_dir_all(d).unwrap();
        }

        fs::write(vault.join("keep.md"), "# Public Note\nSafe to ingest.\n").unwrap();
        fs::write(
            secret_dir.join("private.md"),
            "# Secret\nMust never be ingested.\n",
        )
        .unwrap();
        fs::write(git_dir.join("notes.md"), "git internal").unwrap();
        fs::write(target_dir.join("generated.rs"), "fn build_artifact() {}").unwrap();
        fs::write(node_modules_dir.join("index.js"), "module.exports = {};").unwrap();
        fs::write(hidden_dir.join("draft.md"), "hidden dir content").unwrap();

        #[cfg(unix)]
        {
            let outside = dir.path().join("outside.md");
            fs::write(&outside, "# Outside\nMust not be followed via symlink.\n").unwrap();
            std::os::unix::fs::symlink(&outside, vault.join("escape_link.md")).unwrap();
        }

        add_excluded_folder(&paths, &secret_dir).unwrap();

        let cfg = WatchConfig {
            paths: vec![vault.to_string_lossy().into_owned()],
            ..WatchConfig::default()
        };

        let (delta, state) = scan_watch_delta(&paths, &cfg).unwrap();
        assert_eq!(delta.added.len(), 1);
        assert!(delta.added[0].ends_with("keep.md"));
        assert_eq!(delta.excluded_skipped, 1);
        assert_eq!(state.files.len(), 1);
        assert!(!state.files.keys().any(|p| p.contains("private.md")));
        assert!(!state.files.keys().any(|p| p.contains(".git")));
        assert!(!state.files.keys().any(|p| p.contains("target")));
        assert!(!state.files.keys().any(|p| p.contains("node_modules")));
        assert!(!state.files.keys().any(|p| p.contains("escape_link")));
    }

    #[test]
    fn test_sync_watched_paths_once_updates_rag_and_graph_incrementally() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let vault = dir.path().join("vault");
        fs::create_dir_all(&vault).unwrap();

        let alpha = vault.join("alpha.md");
        let beta = vault.join("beta.md");
        fs::write(
            &alpha,
            "# PanyaForge Architecture\nPanyaForge uses Rust and GraphRAG with WatchEngine.\n",
        )
        .unwrap();
        fs::write(
            &beta,
            "# WatchEngine Integration\nWatchEngine updates HybridRAG and Obsidian notes.\n",
        )
        .unwrap();

        let cfg = WatchConfig {
            paths: vec![vault.to_string_lossy().into_owned()],
            namespace: "vault".to_string(),
            interval_secs: 10,
            redact_pii: true,
            auto_patch_graph: true,
            auto_patch_rag: true,
        };

        let first = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert_eq!(first.delta.added.len(), 2);
        assert!(first.delta.modified.is_empty());
        assert!(first.delta.removed.is_empty());
        assert_eq!(first.docs_updated, 2);
        assert_eq!(first.docs_removed, 0);
        assert!(first.rag_chunks_synced >= 2);
        assert!(first.graph_entities_total > 0);
        assert!(!first.synced_at.is_empty());
        assert_eq!(load_documents(&paths).unwrap().len(), 2);
        assert_eq!(load_watch_state(&paths).unwrap().files.len(), 2);

        // Modify alpha.md and remove beta.md, then sync incrementally.
        fs::write(
            &alpha,
            "# PanyaForge Architecture v2\nPanyaForge uses Rust, GraphRAG, and DeltaSync.\n",
        )
        .unwrap();
        bump_mtime(&alpha, 5);
        fs::remove_file(&beta).unwrap();

        let second = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert!(second.delta.added.is_empty());
        assert_eq!(second.delta.modified.len(), 1);
        assert_eq!(second.delta.removed.len(), 1);
        assert_eq!(second.docs_updated, 1);
        assert_eq!(second.docs_removed, 1);
        assert!(second.rag_chunks_synced >= 1);
        assert!(second.graph_entities_total > 0);
        assert_eq!(load_documents(&paths).unwrap().len(), 1);
        assert_eq!(load_watch_state(&paths).unwrap().files.len(), 1);
    }

    #[test]
    fn test_sync_watched_paths_once_noop_on_second_pass_and_touch_same_content() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let vault = dir.path().join("vault");
        fs::create_dir_all(&vault).unwrap();

        let doc_path = vault.join("guide.md");
        fs::write(
            &doc_path,
            "# Watch Guide\nPanyaForge tracks files incrementally with SHA-256.\n",
        )
        .unwrap();

        let cfg = WatchConfig {
            paths: vec![vault.to_string_lossy().into_owned()],
            ..WatchConfig::default()
        };

        let first = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert_eq!(first.delta.added.len(), 1);
        assert_eq!(first.docs_updated, 1);
        let state_after_first = load_watch_state(&paths).unwrap();
        assert_eq!(state_after_first.files.len(), 1);
        let first_fp = state_after_first.files.values().next().unwrap().clone();

        // Immediate second pass is a zero-work no-op.
        let second = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert!(second.delta.added.is_empty());
        assert!(second.delta.modified.is_empty());
        assert!(second.delta.removed.is_empty());
        assert_eq!(second.delta.unchanged, 1);
        assert_eq!(second.docs_updated, 0);
        assert_eq!(second.docs_removed, 0);
        assert_eq!(second.rag_chunks_synced, 0);
        assert_eq!(second.graph_entities_total, 0);
        assert_eq!(second.graph_edges_total, 0);

        // Simulate `touch` (new mtime, identical content): still classified unchanged with 0 work,
        // and updated mtime is persisted to WatchState so subsequent polls skip hashing.
        bump_mtime(&doc_path, 15);
        let third = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert!(third.delta.added.is_empty());
        assert!(third.delta.modified.is_empty());
        assert!(third.delta.removed.is_empty());
        assert_eq!(third.delta.unchanged, 1);
        assert_eq!(third.docs_updated, 0);
        assert_eq!(third.docs_removed, 0);
        assert_eq!(third.rag_chunks_synced, 0);
        assert_eq!(third.graph_entities_total, 0);
        assert_eq!(third.graph_edges_total, 0);

        let state_after_touch = load_watch_state(&paths).unwrap();
        let touched_fp = state_after_touch.files.values().next().unwrap();
        assert_eq!(touched_fp.content_hash, first_fp.content_hash);
        assert_ne!(touched_fp.modified_epoch_ms, first_fp.modified_epoch_ms);
    }

    #[test]
    fn test_watcher_150_file_vault_steady_state_delta_and_deletes() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        let vault = dir.path().join("vault");
        let excluded_dir = vault.join("private_excluded");
        fs::create_dir_all(&excluded_dir).unwrap();

        for topic in 0..5usize {
            fs::create_dir_all(vault.join(format!("topic_{topic:02}"))).unwrap();
        }

        let mut note_paths = Vec::with_capacity(150);
        for idx in 0..150usize {
            let topic = idx % 5;
            let note_path = vault
                .join(format!("topic_{topic:02}"))
                .join(format!("note_{idx:03}.md"));
            fs::write(
                &note_path,
                format!(
                    "# Vault Note {idx:03}\nTopic {topic:02} documents PanyaForge module {idx:03} for WatchEngine.\n"
                ),
            )
            .unwrap();
            note_paths.push(note_path);
        }

        // Populate an excluded subdirectory that must never be ingested.
        for idx in 0..5usize {
            let secret_path = excluded_dir.join(format!("secret_{idx:02}.md"));
            fs::write(
                &secret_path,
                format!("# Excluded Secret {idx:02}\nDo not ingest private content.\n"),
            )
            .unwrap();
        }
        add_excluded_folder(&paths, &excluded_dir).unwrap();

        let cfg = WatchConfig {
            paths: vec![vault.to_string_lossy().into_owned()],
            namespace: "vault-scale".to_string(),
            interval_secs: 30,
            redact_pii: true,
            auto_patch_graph: true,
            auto_patch_rag: true,
        };

        // 1. Initial sync ingests all 150 markdown files and skips the excluded subdir.
        let initial = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert_eq!(initial.delta.added.len(), 150);
        assert!(initial.delta.modified.is_empty());
        assert!(initial.delta.removed.is_empty());
        assert_eq!(initial.delta.unchanged, 0);
        assert_eq!(initial.delta.excluded_skipped, 5);
        assert_eq!(initial.docs_updated, 150);
        assert_eq!(initial.docs_removed, 0);
        assert!(initial.rag_chunks_synced >= 150);
        assert_eq!(load_documents(&paths).unwrap().len(), 150);
        let state_after_initial = load_watch_state(&paths).unwrap();
        assert_eq!(state_after_initial.files.len(), 150);
        assert!(
            !state_after_initial
                .files
                .keys()
                .any(|p| p.contains("private_excluded")),
            "excluded subdir files must not be tracked in watch_state"
        );

        // 2. Second steady-state sync hits the fast (size, mtime) skip with zero work.
        let steady = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert!(steady.delta.added.is_empty());
        assert!(steady.delta.modified.is_empty());
        assert!(steady.delta.removed.is_empty());
        assert_eq!(steady.delta.unchanged, 150);
        assert_eq!(steady.delta.excluded_skipped, 5);
        assert_eq!(steady.docs_updated, 0);
        assert_eq!(steady.docs_removed, 0);
        assert_eq!(steady.rag_chunks_synced, 0);
        assert_eq!(steady.graph_entities_total, 0);
        assert_eq!(steady.graph_edges_total, 0);
        assert_eq!(
            load_watch_state(&paths).unwrap().files,
            state_after_initial.files
        );

        // 3. Modify 5 files, delete 5 files, and add 3 new files.
        for (idx, path) in note_paths.iter().enumerate().take(5) {
            fs::write(
                path,
                format!(
                    "# Vault Note {idx:03} Revised\nUpdated PanyaForge DeltaSync architecture notes for {idx:03}.\n"
                ),
            )
            .unwrap();
            bump_mtime(path, 5);
        }
        for path in &note_paths[5..10] {
            fs::remove_file(path).unwrap();
        }
        for idx in 0..3usize {
            let added_path = vault.join("topic_00").join(format!("added_{idx:02}.md"));
            fs::write(
                &added_path,
                format!(
                    "# Added Note {idx:02}\nBrand new PanyaForge incremental document {idx:02}.\n"
                ),
            )
            .unwrap();
        }

        let mutated = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert_eq!(mutated.delta.added.len(), 3);
        assert_eq!(mutated.delta.modified.len(), 5);
        assert_eq!(mutated.delta.removed.len(), 5);
        assert_eq!(mutated.delta.unchanged, 140);
        assert_eq!(mutated.delta.excluded_skipped, 5);
        assert_eq!(mutated.docs_updated, 8);
        assert_eq!(mutated.docs_removed, 5);
        assert!(mutated.rag_chunks_synced >= 148);
        assert_eq!(load_documents(&paths).unwrap().len(), 148);
        assert_eq!(load_watch_state(&paths).unwrap().files.len(), 148);

        // 4. Subsequent steady-state pass settles cleanly at 148 unchanged files.
        let settled = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert!(settled.delta.added.is_empty());
        assert!(settled.delta.modified.is_empty());
        assert!(settled.delta.removed.is_empty());
        assert_eq!(settled.delta.unchanged, 148);
        assert_eq!(settled.delta.excluded_skipped, 5);
        assert_eq!(settled.docs_updated, 0);
        assert_eq!(settled.docs_removed, 0);
        assert_eq!(settled.rag_chunks_synced, 0);
    }

    #[cfg(unix)]
    #[test]
    fn test_phase38_watcher_blocks_symlink_escaping_watched_root() {
        let store_dir = tempdir().unwrap();
        let vault_dir = tempdir().unwrap();
        let outside_dir = tempdir().unwrap();

        let paths = StorePaths::from_root(store_dir.path().join("store"));
        let vault = vault_dir.path().join("vault");
        let nested = vault.join("nested");
        fs::create_dir_all(&nested).unwrap();

        let external_secret = outside_dir.path().join("external_secret.md");
        fs::write(
            &external_secret,
            "# Top Secret\nEXTERNAL_VAULT_ESCAPE_SECRET_TOKEN_9911\n",
        )
        .unwrap();

        // File symlink inside watched vault pointing to an external secret in a sibling tempdir.
        std::os::unix::fs::symlink(&external_secret, vault.join("escape_secret.md")).unwrap();
        // Subdirectory symlink inside watched vault pointing to the sibling tempdir outside root.
        std::os::unix::fs::symlink(outside_dir.path(), vault.join("escape_dir")).unwrap();
        // Symlink cycles pointing back to the watched root must never loop infinitely.
        std::os::unix::fs::symlink(&vault, vault.join("cycle_self")).unwrap();
        std::os::unix::fs::symlink(&vault, nested.join("cycle_parent")).unwrap();

        let cfg = WatchConfig {
            paths: vec![vault.to_string_lossy().into_owned()],
            ..WatchConfig::default()
        };

        let (delta, state) = scan_watch_delta(&paths, &cfg).unwrap();
        assert!(delta.added.is_empty());
        assert!(delta.modified.is_empty());
        assert!(delta.removed.is_empty());
        assert_eq!(delta.unchanged, 0);
        assert!(state.files.is_empty());

        let report = sync_watched_paths_once(&paths, &cfg).unwrap();
        assert!(report.delta.added.is_empty());
        assert!(report.delta.modified.is_empty());
        assert!(report.delta.removed.is_empty());
        assert_eq!(report.docs_updated, 0);
        assert_eq!(report.docs_removed, 0);
        assert_eq!(report.rag_chunks_synced, 0);
        assert_eq!(report.graph_entities_total, 0);
        assert_eq!(report.graph_edges_total, 0);
        assert!(load_documents(&paths).unwrap().is_empty());
        assert!(load_watch_state(&paths).unwrap().files.is_empty());
    }

    #[test]
    fn test_phase40_watcher_guards_store_root_and_parent_against_self_watch_loop() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("panya_store"));
        let notes_dir = dir.path().join("notes");
        fs::create_dir_all(&notes_dir).unwrap();
        fs::write(
            notes_dir.join("hello.md"),
            "# Hello\nPanyaForge watcher note with WatchEngine.\n",
        )
        .unwrap();

        // Watch the parent directory containing both `notes/` and non-hidden `panya_store/`.
        let parent_cfg = WatchConfig {
            paths: vec![dir.path().to_string_lossy().into_owned()],
            ..WatchConfig::default()
        };

        let first = sync_watched_paths_once(&paths, &parent_cfg).unwrap();
        assert_eq!(first.delta.added.len(), 1);
        assert!(first.delta.added[0].ends_with("hello.md"));
        assert_eq!(first.docs_updated, 1);

        // Ensure rag/*.json and graph/graph.json artifacts exist inside the non-hidden store.
        fs::create_dir_all(&paths.rag).unwrap();
        fs::create_dir_all(&paths.graph).unwrap();
        let rag_probe = paths.rag.join("rag_probe.json");
        let graph_file = paths.graph.join("graph.json");
        fs::write(&rag_probe, r#"{"chunks":[]}"#).unwrap();
        if !graph_file.exists() {
            fs::write(&graph_file, r#"{"entities":[],"edges":[]}"#).unwrap();
        }

        // Second sync over parent directory must never ingest store artifacts.
        let second = sync_watched_paths_once(&paths, &parent_cfg).unwrap();
        assert!(second.delta.added.is_empty());
        assert!(second.delta.modified.is_empty());
        assert!(second.delta.removed.is_empty());
        assert_eq!(second.delta.unchanged, 1);
        assert_eq!(second.docs_updated, 0);
        assert_eq!(load_documents(&paths).unwrap().len(), 1);

        // Watching paths.root or direct store files must yield zero watched files.
        let self_cfg = WatchConfig {
            paths: vec![
                paths.root.to_string_lossy().into_owned(),
                rag_probe.to_string_lossy().into_owned(),
                graph_file.to_string_lossy().into_owned(),
            ],
            ..WatchConfig::default()
        };
        let (self_delta, self_state) = scan_watch_delta(&paths, &self_cfg).unwrap();
        assert!(self_delta.added.is_empty());
        assert!(self_delta.modified.is_empty());
        assert!(self_state.files.is_empty());
    }
}
