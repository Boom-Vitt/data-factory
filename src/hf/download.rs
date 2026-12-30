use crate::config::{atomic_write, clean_name, safe_join, StorePaths};
use crate::types::{HfDownloadRequest, HfDownloadStatus, HfDownloadTask, HfFileEntry};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use futures_util::StreamExt;
use glob::{MatchOptions, Pattern};
use reqwest::header::{CONTENT_RANGE, RANGE};
use reqwest::StatusCode;
use serde::Serialize;
use sha2::{Digest, Sha256};
use std::collections::HashMap;
use std::io::Read;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, RwLock};
use std::time::{Duration, Instant};
use tokio::fs::OpenOptions;
use tokio::io::AsyncWriteExt;
use tokio::sync::broadcast;
use uuid::Uuid;

use super::{resolve_hf_token, validate_repo_id, validate_revision, HfClient};

const ESSENTIAL_META_FILES: &[&str] = &[
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "generation_config.json",
    "special_tokens_map.json",
];

const BROADCAST_CAPACITY: usize = 256;
const PROGRESS_BROADCAST_INTERVAL: Duration = Duration::from_millis(150);

/// Decide whether a repository file path should be included given user patterns.
///
/// - When `patterns` is empty (or contains only blank entries), includes all
///   normal repository files while skipping hidden git metadata (`.git/`,
///   `.gitattributes`).
/// - Supports case-insensitive glob matching (`glob::Pattern`) against both the
///   full relative path and the basename, plus a case-insensitive substring
///   fallback for plain tokens or invalid glob strings.
/// - When the user specifies weight patterns (e.g. `*.gguf`, `*Q4_K_M*`,
///   `*.safetensors`), essential small metadata files (`config.json`,
///   `tokenizer.json`, `tokenizer_config.json`, `generation_config.json`,
///   `special_tokens_map.json`) are automatically included unless the user
///   explicitly requested a single concrete `.gguf` file.
pub fn matches_include_patterns(file_path: &str, patterns: &[String]) -> bool {
    let path_norm = file_path.trim().trim_start_matches("./");
    if path_norm.is_empty() {
        return false;
    }

    let file_name = Path::new(path_norm)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path_norm);
    let path_lower = path_norm.to_ascii_lowercase();
    let file_name_lower = file_name.to_ascii_lowercase();

    let active: Vec<&str> = patterns
        .iter()
        .map(|p| p.trim())
        .filter(|p| !p.is_empty())
        .collect();

    if active.is_empty() {
        return !is_git_metadata_path(&path_lower, &file_name_lower);
    }

    if matches_explicit_patterns(path_norm, &active) {
        return true;
    }

    if ESSENTIAL_META_FILES.contains(&file_name_lower.as_str())
        && !is_single_gguf_request(&active)
        && active.iter().any(|p| is_weight_pattern(p))
    {
        return true;
    }

    false
}

fn matches_explicit_patterns(file_path: &str, active: &[&str]) -> bool {
    if active.is_empty() {
        return false;
    }
    let path_norm = file_path.trim().trim_start_matches("./");
    if path_norm.is_empty() {
        return false;
    }

    let file_name = Path::new(path_norm)
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or(path_norm);
    let path_lower = path_norm.to_ascii_lowercase();
    let file_name_lower = file_name.to_ascii_lowercase();

    let opts = MatchOptions {
        case_sensitive: false,
        require_literal_separator: false,
        require_literal_leading_dot: false,
    };

    for &pat in active {
        let pat_lower = pat.to_ascii_lowercase();
        let has_glob_meta = pat.contains('*') || pat.contains('?') || pat.contains('[');

        match Pattern::new(pat) {
            Ok(glob_pat) => {
                if glob_pat.matches_with(path_norm, opts)
                    || glob_pat.matches_with(file_name, opts)
                {
                    return true;
                }
                if !has_glob_meta
                    && (path_lower.contains(&pat_lower) || file_name_lower.contains(&pat_lower))
                {
                    return true;
                }
            }
            Err(_) => {
                if path_lower.contains(&pat_lower) || file_name_lower.contains(&pat_lower) {
                    return true;
                }
            }
        }
    }

    false
}

fn is_git_metadata_path(path_lower: &str, file_name_lower: &str) -> bool {
    path_lower == ".git"
        || path_lower.starts_with(".git/")
        || file_name_lower == ".gitattributes"
}

fn is_single_gguf_request(active: &[&str]) -> bool {
    if active.len() != 1 {
        return false;
    }
    let pat = active[0];
    let has_glob_meta = pat.contains('*') || pat.contains('?') || pat.contains('[');
    !has_glob_meta && pat.to_ascii_lowercase().ends_with(".gguf")
}

fn is_weight_pattern(pat: &str) -> bool {
    let p = pat.to_ascii_lowercase();
    const WEIGHT_MARKERS: &[&str] = &[
        ".safetensors",
        ".gguf",
        ".bin",
        ".pt",
        ".pth",
        ".onnx",
        ".mlx",
        ".npz",
        "q2_k",
        "q3_k",
        "q4_k",
        "q5_k",
        "q6_k",
        "q8_0",
        "iq2_",
        "iq3_",
        "iq4_",
        "fp16",
        "bf16",
        "fp8",
        "awq",
        "gptq",
        "int4",
        "int8",
        "exl2",
        "weight",
        "model",
    ];
    WEIGHT_MARKERS.iter().any(|m| p.contains(m))
}

/// Percent-encode each slash-separated path segment according to RFC 3986
/// unreserved characters so HuggingFace `/resolve/` URLs handle spaces, `+`,
/// `#`, `?`, `%`, parentheses, and Unicode safely.
pub fn encode_url_path(path: &str) -> String {
    path.trim_start_matches('/')
        .split('/')
        .filter(|seg| !seg.is_empty() && *seg != ".")
        .map(encode_url_segment)
        .collect::<Vec<_>>()
        .join("/")
}

fn encode_url_segment(segment: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    let mut out = String::with_capacity(segment.len());
    for &byte in segment.as_bytes() {
        if byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'.' | b'_' | b'~') {
            out.push(byte as char);
        } else {
            out.push('%');
            out.push(HEX[(byte >> 4) as usize] as char);
            out.push(HEX[(byte & 0x0F) as usize] as char);
        }
    }
    out
}

/// Build the full HuggingFace file resolve URL with safely encoded repo,
/// revision, and file path segments.
pub fn build_resolve_url(base_url: &str, repo_id: &str, revision: &str, file_path: &str) -> String {
    let base = base_url.trim_end_matches('/');
    let encoded_repo = encode_url_path(repo_id);
    let encoded_rev = encode_url_path(revision);
    let encoded_path = encode_url_path(file_path);
    format!("{base}/{encoded_repo}/resolve/{encoded_rev}/{encoded_path}")
}

fn update_smoothed_speed(prev_bps: f64, window_bytes: u64, dt_secs: f64) -> f64 {
    let safe_prev = if prev_bps.is_finite() && prev_bps > 0.0 {
        prev_bps
    } else {
        0.0
    };
    if !dt_secs.is_finite() || dt_secs <= 0.0 {
        return safe_prev;
    }
    let instant_bps = (window_bytes as f64) / dt_secs;
    if !instant_bps.is_finite() {
        return safe_prev;
    }
    if safe_prev <= 0.0 {
        instant_bps
    } else {
        0.3 * instant_bps + 0.7 * safe_prev
    }
}

fn compute_eta_secs(bytes_downloaded: u64, total_bytes: u64, speed_bps: u64) -> Option<u64> {
    if speed_bps == 0 || total_bytes <= bytes_downloaded {
        return None;
    }
    Some((total_bytes - bytes_downloaded) / speed_bps)
}

fn part_path_for(dest_file: &Path) -> PathBuf {
    let mut os = dest_file.as_os_str().to_os_string();
    os.push(".part");
    PathBuf::from(os)
}

fn parse_content_range_total(headers: &reqwest::header::HeaderMap) -> Option<u64> {
    let val = headers.get(CONTENT_RANGE)?.to_str().ok()?;
    let (_, total_str) = val.rsplit_once('/')?;
    total_str.trim().parse::<u64>().ok()
}

fn valid_sha256_hex(raw: Option<&str>) -> Option<&str> {
    let trimmed = raw?.trim();
    let hex = trimmed.strip_prefix("sha256:").unwrap_or(trimmed);
    if hex.len() == 64 && hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        Some(hex)
    } else {
        None
    }
}

fn compute_file_sha256_blocking(path: &Path) -> Result<String> {
    let mut file = std::fs::File::open(path)
        .with_context(|| format!("failed to open {} for SHA-256 verification", path.display()))?;
    let mut hasher = Sha256::new();
    let mut buf = vec![0u8; 64 * 1024];
    loop {
        let n = file.read(&mut buf).with_context(|| {
            format!("failed to read {} for SHA-256 verification", path.display())
        })?;
        if n == 0 {
            break;
        }
        hasher.update(&buf[..n]);
    }
    Ok(hex::encode(hasher.finalize()))
}

/// Compute the SHA-256 digest of a file on disk using streaming I/O (in
/// `spawn_blocking` so the Tokio runtime is never blocked) and verify it
/// against `expected_hex` (case-insensitive 64-char hex digest).
pub async fn verify_file_sha256(path: &Path, expected_hex: &str) -> Result<()> {
    let Some(expected) = valid_sha256_hex(Some(expected_hex)) else {
        bail!(
            "invalid expected SHA-256 digest for {}: {:?}",
            path.display(),
            expected_hex
        );
    };

    let path_owned = path.to_path_buf();
    let actual = tokio::task::spawn_blocking(move || compute_file_sha256_blocking(&path_owned))
        .await
        .context("SHA-256 verification task failed")??;

    if !actual.eq_ignore_ascii_case(expected) {
        bail!(
            "SHA-256 mismatch for {}: expected {}, got {}",
            path.display(),
            expected.to_ascii_lowercase(),
            actual
        );
    }

    Ok(())
}

async fn verify_and_finalize_part(
    part_file: &Path,
    dest_file: &Path,
    entry: &HfFileEntry,
) -> Result<()> {
    if let Some(expected_hex) = valid_sha256_hex(entry.lfs_sha256.as_deref()) {
        if let Err(err) = verify_file_sha256(part_file, expected_hex).await {
            let _ = tokio::fs::remove_file(part_file).await;
            return Err(err.context(format!(
                "integrity verification failed for {} (removed corrupt partial file)",
                entry.path
            )));
        }
    }

    tokio::fs::rename(part_file, dest_file)
        .await
        .with_context(|| {
            format!(
                "failed to rename {} -> {}",
                part_file.display(),
                dest_file.display()
            )
        })?;
    Ok(())
}

#[derive(Serialize)]
struct PanyaforgeModelMeta<'a> {
    repo_id: &'a str,
    revision: &'a str,
    downloaded_at: String,
    total_files: usize,
    total_bytes: u64,
}

enum DownloadOutcome {
    Completed,
    Cancelled,
}

#[derive(Clone)]
pub struct DownloadManager {
    client: HfClient,
    tasks: Arc<RwLock<HashMap<String, HfDownloadTask>>>,
    cancels: Arc<RwLock<HashMap<String, Arc<AtomicBool>>>>,
    tx: broadcast::Sender<HfDownloadTask>,
}

impl Default for DownloadManager {
    fn default() -> Self {
        Self::new()
    }
}

impl DownloadManager {
    pub fn new() -> Self {
        Self::with_client(HfClient::new())
    }

    pub fn with_client(client: HfClient) -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            client,
            tasks: Arc::new(RwLock::new(HashMap::new())),
            cancels: Arc::new(RwLock::new(HashMap::new())),
            tx,
        }
    }

    pub fn client(&self) -> &HfClient {
        &self.client
    }

    pub fn subscribe(&self) -> broadcast::Receiver<HfDownloadTask> {
        self.tx.subscribe()
    }

    /// Return all tracked download tasks sorted newest first.
    pub fn list_tasks(&self) -> Vec<HfDownloadTask> {
        let guard = self.tasks.read().unwrap_or_else(|e| e.into_inner());
        let mut items: Vec<HfDownloadTask> = guard.values().cloned().collect();
        items.sort_by(|a, b| {
            b.started_at
                .cmp(&a.started_at)
                .then_with(|| b.id.cmp(&a.id))
        });
        items
    }

    pub fn get_task(&self, id: &str) -> Option<HfDownloadTask> {
        let guard = self.tasks.read().unwrap_or_else(|e| e.into_inner());
        guard.get(id).cloned()
    }

    /// Signal cancellation for a download task and immediately broadcast the update.
    pub fn cancel_task(&self, id: &str) -> bool {
        let cancel_flag = {
            let guard = self.cancels.read().unwrap_or_else(|e| e.into_inner());
            guard.get(id).cloned()
        };

        let Some(flag) = cancel_flag else {
            return false;
        };

        flag.store(true, Ordering::SeqCst);

        let snapshot = {
            let mut guard = self.tasks.write().unwrap_or_else(|e| e.into_inner());
            if let Some(task) = guard.get_mut(id) {
                if matches!(
                    task.status,
                    HfDownloadStatus::Queued | HfDownloadStatus::Downloading
                ) {
                    task.status = HfDownloadStatus::Cancelled;
                    task.speed_bps = 0;
                    task.eta_secs = None;
                    task.finished_at = Some(Utc::now().to_rfc3339());
                }
                Some(task.clone())
            } else {
                None
            }
        };

        if let Some(task) = snapshot {
            let _ = self.tx.send(task);
        }

        true
    }

    /// Validate the request, register a `Queued` task, broadcast its initial
    /// state, and spawn a background Tokio streaming download task.
    pub fn start_download(
        &self,
        paths: &StorePaths,
        req: HfDownloadRequest,
    ) -> Result<HfDownloadTask> {
        validate_repo_id(&req.repo_id)?;

        let revision = if req.revision.trim().is_empty() {
            "main".to_string()
        } else {
            req.revision.trim().to_string()
        };
        validate_revision(&revision)?;

        let raw_subdir = req
            .dest_subdir
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(|s| s.to_string())
            .unwrap_or_else(|| req.repo_id.replace('/', "--"));
        let subdir = clean_name(&raw_subdir);
        let dest_dir = paths.models.join(&subdir);

        let task_id = format!("dl-{}", Uuid::new_v4().simple());
        let initial_task = HfDownloadTask {
            id: task_id.clone(),
            repo_id: req.repo_id.clone(),
            revision: revision.clone(),
            status: HfDownloadStatus::Queued,
            total_files: 0,
            completed_files: 0,
            current_file: String::new(),
            bytes_downloaded: 0,
            total_bytes: 0,
            speed_bps: 0,
            eta_secs: None,
            dest_dir: dest_dir.display().to_string(),
            error: None,
            started_at: Utc::now().to_rfc3339(),
            finished_at: None,
        };

        let cancel_flag = Arc::new(AtomicBool::new(false));

        {
            let mut tasks = self.tasks.write().unwrap_or_else(|e| e.into_inner());
            tasks.insert(task_id.clone(), initial_task.clone());
        }
        {
            let mut cancels = self.cancels.write().unwrap_or_else(|e| e.into_inner());
            cancels.insert(task_id.clone(), cancel_flag.clone());
        }

        let _ = self.tx.send(initial_task.clone());

        let manager = self.clone();
        let repo_id = req.repo_id;
        let include_patterns = req.include_patterns;
        let raw_token = req.token;

        tokio::spawn(async move {
            manager
                .run_download_task(
                    task_id,
                    repo_id,
                    revision,
                    include_patterns,
                    raw_token,
                    dest_dir,
                    cancel_flag,
                )
                .await;
        });

        Ok(initial_task)
    }

    fn update_task<F>(&self, id: &str, broadcast_now: bool, f: F)
    where
        F: FnOnce(&mut HfDownloadTask),
    {
        let snapshot = {
            let mut guard = self.tasks.write().unwrap_or_else(|e| e.into_inner());
            if let Some(task) = guard.get_mut(id) {
                f(task);
                Some(task.clone())
            } else {
                None
            }
        };
        if broadcast_now {
            if let Some(task) = snapshot {
                let _ = self.tx.send(task);
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn run_download_task(
        self,
        task_id: String,
        repo_id: String,
        revision: String,
        include_patterns: Vec<String>,
        raw_token: Option<String>,
        dest_dir: PathBuf,
        cancel_flag: Arc<AtomicBool>,
    ) {
        let outcome = self
            .execute_download(
                &task_id,
                &repo_id,
                &revision,
                &include_patterns,
                raw_token.as_deref(),
                &dest_dir,
                &cancel_flag,
            )
            .await;

        match outcome {
            Ok(DownloadOutcome::Completed) => {
                if cancel_flag.load(Ordering::SeqCst) {
                    self.update_task(&task_id, true, |t| {
                        t.status = HfDownloadStatus::Cancelled;
                        t.speed_bps = 0;
                        t.eta_secs = None;
                        if t.finished_at.is_none() {
                            t.finished_at = Some(Utc::now().to_rfc3339());
                        }
                    });
                } else {
                    self.update_task(&task_id, true, |t| {
                        t.status = HfDownloadStatus::Completed;
                        t.current_file.clear();
                        t.speed_bps = 0;
                        t.eta_secs = Some(0);
                        t.finished_at = Some(Utc::now().to_rfc3339());
                    });
                }
            }
            Ok(DownloadOutcome::Cancelled) => {
                self.update_task(&task_id, true, |t| {
                    t.status = HfDownloadStatus::Cancelled;
                    t.speed_bps = 0;
                    t.eta_secs = None;
                    if t.finished_at.is_none() {
                        t.finished_at = Some(Utc::now().to_rfc3339());
                    }
                });
            }
            Err(err) => {
                if cancel_flag.load(Ordering::SeqCst) {
                    self.update_task(&task_id, true, |t| {
                        t.status = HfDownloadStatus::Cancelled;
                        t.speed_bps = 0;
                        t.eta_secs = None;
                        if t.finished_at.is_none() {
                            t.finished_at = Some(Utc::now().to_rfc3339());
                        }
                    });
                } else {
                    let msg = format!("{err:#}");
                    self.update_task(&task_id, true, |t| {
                        t.status = HfDownloadStatus::Failed;
                        t.speed_bps = 0;
                        t.eta_secs = None;
                        t.error = Some(msg);
                        t.finished_at = Some(Utc::now().to_rfc3339());
                    });
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    async fn execute_download(
        &self,
        task_id: &str,
        repo_id: &str,
        revision: &str,
        include_patterns: &[String],
        raw_token: Option<&str>,
        dest_dir: &Path,
        cancel_flag: &AtomicBool,
    ) -> Result<DownloadOutcome> {
        if cancel_flag.load(Ordering::SeqCst) {
            return Ok(DownloadOutcome::Cancelled);
        }

        // Resolve token strictly in-memory for auth headers; never persist or log it.
        let token = resolve_hf_token(raw_token);

        let entries = self
            .client
            .list_repo_files(repo_id, revision, token.as_deref())
            .await
            .with_context(|| format!("failed to list repository files for {repo_id}@{revision}"))?;

        if cancel_flag.load(Ordering::SeqCst) {
            return Ok(DownloadOutcome::Cancelled);
        }

        let active_patterns: Vec<&str> = include_patterns
            .iter()
            .map(|p| p.trim())
            .filter(|p| !p.is_empty())
            .collect();

        let total_repo_files = entries.len();
        if !active_patterns.is_empty()
            && !entries
                .iter()
                .any(|e| matches_explicit_patterns(&e.path, &active_patterns))
        {
            let joined = active_patterns.join(", ");
            bail!(
                "No files in '{repo_id}@{revision}' matched include_patterns [{joined}] (checked {total_repo_files} repo files) — adjust or clear include_patterns to download available files / ไม่พบไฟล์ที่ตรงกับรูปแบบ [{joined}] ใน '{repo_id}@{revision}' (ตรวจสอบแล้ว {total_repo_files} ไฟล์) — กรุณาแก้ไขหรือล้างตัวกรอง include_patterns"
            );
        }

        let selected: Vec<HfFileEntry> = entries
            .into_iter()
            .filter(|e| matches_include_patterns(&e.path, include_patterns))
            .collect();

        if selected.is_empty() {
            bail!(
                "No downloadable files found in '{repo_id}@{revision}' — verify the repository contains model files or check the revision / ไม่พบไฟล์ที่สามารถดาวน์โหลดได้ใน '{repo_id}@{revision}' — กรุณาตรวจสอบไฟล์ในรีโปหรือ revision"
            );
        }

        // Validate EVERY destination path before creating directories or writing to disk.
        let mut planned: Vec<(HfFileEntry, PathBuf)> = Vec::with_capacity(selected.len());
        for entry in selected {
            let dest_file = safe_join(dest_dir, &entry.path)
                .with_context(|| format!("unsafe file path rejected: {:?}", entry.path))?;
            planned.push((entry, dest_file));
        }

        tokio::fs::create_dir_all(dest_dir)
            .await
            .with_context(|| format!("failed to create destination directory {}", dest_dir.display()))?;

        let total_files = planned.len();
        let mut total_bytes: u64 = planned.iter().map(|(e, _)| e.size).sum();

        self.update_task(task_id, true, |t| {
            t.status = HfDownloadStatus::Downloading;
            t.total_files = total_files;
            t.total_bytes = total_bytes;
        });

        let mut bytes_downloaded: u64 = 0;
        let mut completed_files: usize = 0;
        let mut smoothed_speed_bps: f64 = 0.0;
        let mut last_broadcast = Instant::now();

        for (entry, dest_file) in &planned {
            if cancel_flag.load(Ordering::SeqCst) {
                return Ok(DownloadOutcome::Cancelled);
            }

            self.update_task(task_id, true, |t| {
                t.current_file = entry.path.clone();
            });

            // Skip already-complete destination files (verifying LFS SHA-256 when provided).
            if let Ok(meta) = tokio::fs::metadata(dest_file).await {
                if meta.is_file() {
                    let existing_len = meta.len();
                    if entry.size == 0 || existing_len == entry.size {
                        let existing_valid = match valid_sha256_hex(entry.lfs_sha256.as_deref()) {
                            Some(expected_hex) => {
                                verify_file_sha256(dest_file, expected_hex).await.is_ok()
                            }
                            None => true,
                        };
                        if cancel_flag.load(Ordering::SeqCst) {
                            return Ok(DownloadOutcome::Cancelled);
                        }
                        if existing_valid {
                            bytes_downloaded = bytes_downloaded.saturating_add(existing_len);
                            if entry.size == 0 {
                                total_bytes = total_bytes.saturating_add(existing_len);
                            }
                            completed_files += 1;
                            let tb = total_bytes.max(bytes_downloaded);
                            self.update_task(task_id, true, |t| {
                                t.completed_files = completed_files;
                                t.bytes_downloaded = bytes_downloaded;
                                t.total_bytes = tb;
                            });
                            continue;
                        }
                    }
                }
            }

            if let Some(parent) = dest_file.parent() {
                tokio::fs::create_dir_all(parent).await.with_context(|| {
                    format!("failed to create parent directory {}", parent.display())
                })?;
            }

            let part_file = part_path_for(dest_file);
            let mut part_len = match tokio::fs::metadata(&part_file).await {
                Ok(meta) if meta.is_file() => meta.len(),
                _ => 0,
            };

            if entry.size > 0 && part_len == entry.size {
                verify_and_finalize_part(&part_file, dest_file, entry).await?;
                bytes_downloaded = bytes_downloaded.saturating_add(part_len);
                completed_files += 1;
                let tb = total_bytes.max(bytes_downloaded);
                self.update_task(task_id, true, |t| {
                    t.completed_files = completed_files;
                    t.bytes_downloaded = bytes_downloaded;
                    t.total_bytes = tb;
                });
                continue;
            }
            if entry.size > 0 && part_len > entry.size {
                part_len = 0;
            }

            let url = build_resolve_url(self.client.base_url(), repo_id, revision, &entry.path);
            let use_range = part_len > 0 && (entry.size == 0 || part_len < entry.size);
            let mut attempt = 0usize;
            let resp = loop {
                if cancel_flag.load(Ordering::SeqCst) {
                    return Ok(DownloadOutcome::Cancelled);
                }
                let mut req_builder = self.client.http().get(&url);
                if let Some(ref tok) = token {
                    req_builder = req_builder.bearer_auth(tok);
                }
                if use_range {
                    req_builder = req_builder.header(RANGE, format!("bytes={part_len}-"));
                }
                let candidate = req_builder
                    .send()
                    .await
                    .with_context(|| format!("HTTP request failed for {}", entry.path))?;
                if attempt < super::MAX_TRANSIENT_RETRIES
                    && super::is_retryable_status(candidate.status())
                {
                    let delay = super::retry_delay(candidate.headers(), attempt);
                    drop(candidate);
                    if !delay.is_zero() {
                        tokio::time::sleep(delay).await;
                    }
                    attempt += 1;
                    continue;
                }
                break candidate;
            };
            let status = resp.status();

            if status == StatusCode::RANGE_NOT_SATISFIABLE {
                let remote_total = parse_content_range_total(resp.headers());
                let part_is_complete = (entry.size > 0 && part_len == entry.size)
                    || (part_len > 0 && remote_total == Some(part_len));
                if part_is_complete {
                    verify_and_finalize_part(&part_file, dest_file, entry).await?;
                    bytes_downloaded = bytes_downloaded.saturating_add(part_len);
                    if entry.size == 0 {
                        total_bytes = total_bytes.saturating_add(part_len);
                    }
                    completed_files += 1;
                    let tb = total_bytes.max(bytes_downloaded);
                    self.update_task(task_id, true, |t| {
                        t.completed_files = completed_files;
                        t.bytes_downloaded = bytes_downloaded;
                        t.total_bytes = tb;
                    });
                    continue;
                }
                bail!(
                    "HTTP 416 Range Not Satisfiable for {} (part_len={}, expected_size={})",
                    entry.path,
                    part_len,
                    entry.size
                );
            }

            let mut file = match status {
                StatusCode::PARTIAL_CONTENT => {
                    if !use_range {
                        bail!("unexpected HTTP 206 Partial Content for {}", entry.path);
                    }
                    bytes_downloaded = bytes_downloaded.saturating_add(part_len);
                    if entry.size == 0 {
                        if let Some(full_len) = parse_content_range_total(resp.headers())
                            .or_else(|| resp.content_length().map(|cl| part_len.saturating_add(cl)))
                        {
                            total_bytes = total_bytes.saturating_add(full_len);
                        }
                    }
                    OpenOptions::new()
                        .create(true)
                        .append(true)
                        .open(&part_file)
                        .await
                        .with_context(|| {
                            format!("failed to open {} for append", part_file.display())
                        })?
                }
                StatusCode::OK => {
                    if entry.size == 0 {
                        if let Some(cl) = resp.content_length() {
                            total_bytes = total_bytes.saturating_add(cl);
                        }
                    }
                    OpenOptions::new()
                        .create(true)
                        .write(true)
                        .truncate(true)
                        .open(&part_file)
                        .await
                        .with_context(|| {
                            format!("failed to create {}", part_file.display())
                        })?
                }
                StatusCode::UNAUTHORIZED | StatusCode::FORBIDDEN => {
                    bail!(
                        "HTTP {} accessing {} (model may be gated or private; configure HF_TOKEN)",
                        status.as_u16(),
                        entry.path
                    );
                }
                StatusCode::NOT_FOUND => {
                    bail!(
                        "HTTP 404 Not Found for {} in {repo_id}@{revision}",
                        entry.path
                    );
                }
                other => {
                    bail!("HTTP {} downloading {}", other.as_u16(), entry.path);
                }
            };

            let mut stream = resp.bytes_stream();
            let mut window_start = Instant::now();
            let mut window_bytes: u64 = 0;

            while let Some(chunk_res) = stream.next().await {
                if cancel_flag.load(Ordering::SeqCst) {
                    let _ = file.flush().await;
                    return Ok(DownloadOutcome::Cancelled);
                }

                let chunk = chunk_res.with_context(|| {
                    format!("network stream error while downloading {}", entry.path)
                })?;

                file.write_all(&chunk)
                    .await
                    .with_context(|| format!("failed writing to {}", part_file.display()))?;

                let n = chunk.len() as u64;
                bytes_downloaded = bytes_downloaded.saturating_add(n);
                window_bytes = window_bytes.saturating_add(n);

                let now = Instant::now();
                if now.duration_since(last_broadcast) >= PROGRESS_BROADCAST_INTERVAL {
                    let dt = now.duration_since(window_start).as_secs_f64();
                    smoothed_speed_bps =
                        update_smoothed_speed(smoothed_speed_bps, window_bytes, dt);
                    window_start = now;
                    window_bytes = 0;
                    last_broadcast = now;

                    let speed = if smoothed_speed_bps.is_finite() && smoothed_speed_bps > 0.0 {
                        smoothed_speed_bps.round() as u64
                    } else {
                        0
                    };
                    let eff_total = total_bytes.max(bytes_downloaded);
                    let eta_secs = compute_eta_secs(bytes_downloaded, eff_total, speed);

                    self.update_task(task_id, true, |t| {
                        t.bytes_downloaded = bytes_downloaded;
                        t.total_bytes = eff_total;
                        t.speed_bps = speed;
                        t.eta_secs = eta_secs;
                    });
                }
            }

            file.flush()
                .await
                .with_context(|| format!("failed to flush {}", part_file.display()))?;
            drop(file);

            if cancel_flag.load(Ordering::SeqCst) {
                return Ok(DownloadOutcome::Cancelled);
            }

            verify_and_finalize_part(&part_file, dest_file, entry).await?;

            completed_files += 1;
            let eff_total = total_bytes.max(bytes_downloaded);
            self.update_task(task_id, true, |t| {
                t.completed_files = completed_files;
                t.bytes_downloaded = bytes_downloaded;
                t.total_bytes = eff_total;
            });
        }

        let final_total_bytes = total_bytes.max(bytes_downloaded);
        let meta = PanyaforgeModelMeta {
            repo_id,
            revision,
            downloaded_at: Utc::now().to_rfc3339(),
            total_files,
            total_bytes: final_total_bytes,
        };
        let meta_bytes =
            serde_json::to_vec_pretty(&meta).context("failed to serialize panyaforge_meta.json")?;
        let meta_path = dest_dir.join("panyaforge_meta.json");
        tokio::task::spawn_blocking(move || atomic_write(&meta_path, &meta_bytes))
            .await
            .context("metadata write task failed")??;

        Ok(DownloadOutcome::Completed)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use axum::{
        http::{StatusCode as AxumStatus, Uri as AxumUri},
        routing::get,
        Router,
    };
    use reqwest::header::{HeaderMap, HeaderValue};
    use std::sync::Mutex;

    async fn wait_for_terminal_task(
        mgr: &DownloadManager,
        rx: &mut broadcast::Receiver<HfDownloadTask>,
        task_id: &str,
    ) -> HfDownloadTask {
        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            if let Some(task) = mgr.get_task(task_id) {
                if matches!(
                    task.status,
                    HfDownloadStatus::Completed
                        | HfDownloadStatus::Failed
                        | HfDownloadStatus::Cancelled
                ) {
                    return task;
                }
            }
            let remaining = deadline.saturating_duration_since(Instant::now());
            assert!(!remaining.is_zero(), "timed out waiting for task {task_id}");
            match tokio::time::timeout(remaining, rx.recv()).await {
                Ok(Ok(ev)) if ev.id == task_id => {
                    if matches!(
                        ev.status,
                        HfDownloadStatus::Completed
                            | HfDownloadStatus::Failed
                            | HfDownloadStatus::Cancelled
                    ) {
                        return ev;
                    }
                }
                Ok(Ok(_)) | Ok(Err(broadcast::error::RecvError::Lagged(_))) => continue,
                Ok(Err(broadcast::error::RecvError::Closed)) => {
                    panic!("broadcast channel closed while waiting for {task_id}");
                }
                Err(_) => panic!("timed out waiting for task {task_id}"),
            }
        }
    }

    #[test]
    fn test_matches_include_patterns_empty() {
        assert!(matches_include_patterns("config.json", &[]));
        assert!(matches_include_patterns("weights/model.safetensors", &[]));
        assert!(matches_include_patterns("README.md", &[]));
        assert!(!matches_include_patterns(".gitattributes", &[]));
        assert!(!matches_include_patterns(".git/HEAD", &[]));
        assert!(matches_include_patterns("config.json", &["   ".to_string()]));
    }

    #[test]
    fn test_matches_include_patterns_globs_and_substring() {
        let gguf = vec!["*.gguf".to_string()];
        assert!(matches_include_patterns("Qwen2.5-7B-Q4_K_M.gguf", &gguf));
        assert!(matches_include_patterns("sub/model.GGUF", &gguf));
        assert!(!matches_include_patterns("model.safetensors", &gguf));
        assert!(!matches_include_patterns("README.md", &gguf));

        let quant_glob = vec!["*Q4_K_M*".to_string()];
        assert!(matches_include_patterns(
            "Qwen2.5-7B-Instruct-q4_k_m.gguf",
            &quant_glob
        ));
        assert!(!matches_include_patterns(
            "Qwen2.5-7B-Instruct-Q8_0.gguf",
            &quant_glob
        ));

        let quant_sub = vec!["Q4_K_M".to_string()];
        assert!(matches_include_patterns(
            "Qwen2.5-7B-Instruct-q4_k_m.gguf",
            &quant_sub
        ));
        assert!(!matches_include_patterns(
            "Qwen2.5-7B-Instruct-Q8_0.gguf",
            &quant_sub
        ));

        // Invalid glob falls back cleanly to substring match
        let bad_glob = vec!["[unclosed".to_string()];
        assert!(matches_include_patterns("dir/file_[unclosed.bin", &bad_glob));
        assert!(!matches_include_patterns("dir/other.bin", &bad_glob));
    }

    #[test]
    fn test_matches_include_patterns_essential_metadata_rules() {
        // Weight patterns automatically include essential metadata files
        for weight_pat in ["*.safetensors", "*.gguf", "*Q4_K_M*"] {
            let pats = vec![weight_pat.to_string()];
            assert!(matches_include_patterns("config.json", &pats));
            assert!(matches_include_patterns("tokenizer.json", &pats));
            assert!(matches_include_patterns("tokenizer_config.json", &pats));
            assert!(matches_include_patterns("generation_config.json", &pats));
            assert!(matches_include_patterns("special_tokens_map.json", &pats));
            assert!(!matches_include_patterns("README.md", &pats));
        }

        // Single concrete .gguf file does NOT pull extra metadata JSON files
        let single_gguf = vec!["Qwen2.5-7B-Instruct-Q4_K_M.gguf".to_string()];
        assert!(matches_include_patterns(
            "Qwen2.5-7B-Instruct-Q4_K_M.gguf",
            &single_gguf
        ));
        assert!(!matches_include_patterns("config.json", &single_gguf));
        assert!(!matches_include_patterns("tokenizer.json", &single_gguf));

        // Non-weight pattern does NOT pull extra metadata JSON files
        let readme_only = vec!["README.md".to_string()];
        assert!(matches_include_patterns("README.md", &readme_only));
        assert!(!matches_include_patterns("config.json", &readme_only));
    }

    #[test]
    fn test_encode_url_path_and_resolve_url() {
        assert_eq!(encode_url_path("config.json"), "config.json");
        assert_eq!(
            encode_url_path("weights/model 01.safetensors"),
            "weights/model%2001.safetensors"
        );
        assert_eq!(
            encode_url_path("/sub/a#b?c%d+e.gguf"),
            "sub/a%23b%3Fc%25d%2Be.gguf"
        );
        assert_eq!(
            encode_url_path("ไทย/file.bin"),
            "%E0%B9%84%E0%B8%97%E0%B8%A2/file.bin"
        );
        assert_eq!(
            build_resolve_url(
                "https://huggingface.co/",
                "Qwen/Qwen2.5-7B-Instruct",
                "main",
                "sub/model v1.gguf"
            ),
            "https://huggingface.co/Qwen/Qwen2.5-7B-Instruct/resolve/main/sub/model%20v1.gguf"
        );
    }

    #[test]
    fn test_cancel_task_toggles_flag_and_broadcasts() {
        let mgr = DownloadManager::new();
        let mut rx = mgr.subscribe();

        let flag = Arc::new(AtomicBool::new(false));
        let task_old = HfDownloadTask {
            id: "dl-1".to_string(),
            repo_id: "org/old".to_string(),
            revision: "main".to_string(),
            status: HfDownloadStatus::Completed,
            total_files: 1,
            completed_files: 1,
            current_file: String::new(),
            bytes_downloaded: 100,
            total_bytes: 100,
            speed_bps: 0,
            eta_secs: Some(0),
            dest_dir: "/tmp/old".to_string(),
            error: None,
            started_at: "2026-01-01T00:00:00Z".to_string(),
            finished_at: Some("2026-01-01T00:01:00Z".to_string()),
        };
        let task_new = HfDownloadTask {
            id: "dl-2".to_string(),
            repo_id: "org/new".to_string(),
            revision: "main".to_string(),
            status: HfDownloadStatus::Downloading,
            total_files: 3,
            completed_files: 1,
            current_file: "model.gguf".to_string(),
            bytes_downloaded: 50,
            total_bytes: 200,
            speed_bps: 10,
            eta_secs: Some(15),
            dest_dir: "/tmp/new".to_string(),
            error: None,
            started_at: "2026-01-02T00:00:00Z".to_string(),
            finished_at: None,
        };

        {
            let mut tasks = mgr.tasks.write().unwrap();
            tasks.insert(task_old.id.clone(), task_old);
            tasks.insert(task_new.id.clone(), task_new);
        }
        {
            let mut cancels = mgr.cancels.write().unwrap();
            cancels.insert("dl-2".to_string(), flag.clone());
        }

        // Newest task appears first in list_tasks
        let listed = mgr.list_tasks();
        assert_eq!(listed.len(), 2);
        assert_eq!(listed[0].id, "dl-2");
        assert_eq!(listed[1].id, "dl-1");

        assert!(!flag.load(Ordering::SeqCst));
        assert!(!mgr.cancel_task("dl-missing"));
        assert!(mgr.cancel_task("dl-2"));
        assert!(flag.load(Ordering::SeqCst));

        let updated = mgr.get_task("dl-2").unwrap();
        assert_eq!(updated.status, HfDownloadStatus::Cancelled);
        assert_eq!(updated.speed_bps, 0);
        assert!(updated.eta_secs.is_none());
        assert!(updated.finished_at.is_some());

        let event = rx.try_recv().expect("expected immediate cancel broadcast");
        assert_eq!(event.id, "dl-2");
        assert_eq!(event.status, HfDownloadStatus::Cancelled);
    }

    #[test]
    fn test_part_path_and_content_range_parsing() {
        assert_eq!(
            part_path_for(Path::new("/models/repo/model.gguf")),
            PathBuf::from("/models/repo/model.gguf.part")
        );
        assert_eq!(
            part_path_for(Path::new("/models/repo/config.json")),
            PathBuf::from("/models/repo/config.json.part")
        );

        let mut headers = HeaderMap::new();
        headers.insert(CONTENT_RANGE, HeaderValue::from_static("bytes 100-199/200"));
        assert_eq!(parse_content_range_total(&headers), Some(200));

        headers.insert(CONTENT_RANGE, HeaderValue::from_static("bytes */4096"));
        assert_eq!(parse_content_range_total(&headers), Some(4096));

        headers.insert(CONTENT_RANGE, HeaderValue::from_static("bytes 0-10/*"));
        assert_eq!(parse_content_range_total(&headers), None);
    }

    #[test]
    fn test_valid_sha256_hex() {
        let lower = "a".repeat(64);
        let upper = "ABCDEF0123456789".repeat(4);
        let prefixed = format!("sha256:{lower}");

        assert_eq!(valid_sha256_hex(Some(&lower)), Some(lower.as_str()));
        assert_eq!(valid_sha256_hex(Some(&upper)), Some(upper.as_str()));
        assert_eq!(valid_sha256_hex(Some(&prefixed)), Some(lower.as_str()));
        assert_eq!(valid_sha256_hex(None), None);
        assert_eq!(valid_sha256_hex(Some("deadbeef")), None);
        assert_eq!(valid_sha256_hex(Some(&"g".repeat(64))), None);
    }

    #[tokio::test]
    async fn test_verify_file_sha256_exact_match_and_case_insensitive() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("weights.gguf.part");
        // >64 KiB payload to exercise multi-chunk streaming reads.
        let payload: Vec<u8> = (0..100_000usize)
            .map(|i| ((i * 31 + 17) % 251) as u8)
            .collect();
        std::fs::write(&file_path, &payload).unwrap();

        let expected = hex::encode(Sha256::digest(&payload));
        assert!(verify_file_sha256(&file_path, &expected).await.is_ok());
        assert!(verify_file_sha256(&file_path, &expected.to_ascii_uppercase())
            .await
            .is_ok());
        assert!(verify_file_sha256(&file_path, &format!("sha256:{expected}"))
            .await
            .is_ok());
    }

    #[tokio::test]
    async fn test_verify_file_sha256_rejects_corrupted_content() {
        let dir = tempfile::tempdir().unwrap();
        let file_path = dir.path().join("weights.gguf.part");
        let payload: Vec<u8> = (0..100_000usize)
            .map(|i| ((i * 19 + 5) % 251) as u8)
            .collect();
        let expected = hex::encode(Sha256::digest(&payload));

        let mut corrupted = payload;
        corrupted[70_000] ^= 0xFF;
        std::fs::write(&file_path, &corrupted).unwrap();

        let err = verify_file_sha256(&file_path, &expected)
            .await
            .expect_err("corrupted file must fail SHA-256 verification");
        let msg = format!("{err:#}");
        assert!(
            msg.contains("SHA-256 mismatch for"),
            "unexpected error message: {msg}"
        );
    }

    #[tokio::test]
    async fn test_verify_and_finalize_part_removes_corrupt_and_finalizes_valid() {
        let dir = tempfile::tempdir().unwrap();
        let dest_file = dir.path().join("model.gguf");
        let part_file = part_path_for(&dest_file);

        let valid_payload = b"panyaforge verified lfs payload".to_vec();
        let expected = hex::encode(Sha256::digest(&valid_payload));
        let entry = HfFileEntry {
            path: "model.gguf".to_string(),
            size: valid_payload.len() as u64,
            oid: Some("oid-lfs".to_string()),
            lfs_sha256: Some(expected),
        };

        // Corrupt partial file must be deleted and never renamed to destination.
        std::fs::write(&part_file, b"panyaforge CORRUPT lfs payload!").unwrap();
        let err = verify_and_finalize_part(&part_file, &dest_file, &entry)
            .await
            .expect_err("corrupt .part file must be rejected");
        assert!(format!("{err:#}").contains("SHA-256 mismatch for"));
        assert!(!part_file.exists(), "corrupt .part file must be removed");
        assert!(
            !dest_file.exists(),
            "corrupt bytes must never be renamed to destination"
        );

        // Valid partial file must pass verification and rename cleanly.
        std::fs::write(&part_file, &valid_payload).unwrap();
        verify_and_finalize_part(&part_file, &dest_file, &entry)
            .await
            .expect("valid .part file must finalize cleanly");
        assert!(!part_file.exists());
        assert_eq!(std::fs::read(&dest_file).unwrap(), valid_payload);
    }

    #[test]
    fn test_build_resolve_url_tricky_filenames() {
        assert_eq!(
            build_resolve_url(
                "https://huggingface.co",
                "org/repo",
                "main",
                "model+v2 #1 (4bit).gguf"
            ),
            "https://huggingface.co/org/repo/resolve/main/model%2Bv2%20%231%20%284bit%29.gguf"
        );
        assert_eq!(
            build_resolve_url(
                "https://huggingface.co/",
                "org/repo",
                "main",
                "file%20name.gguf"
            ),
            "https://huggingface.co/org/repo/resolve/main/file%2520name.gguf"
        );
        assert_eq!(
            build_resolve_url(
                "https://huggingface.co",
                "org/repo",
                "main",
                "my model file.gguf"
            ),
            "https://huggingface.co/org/repo/resolve/main/my%20model%20file.gguf"
        );
        assert_eq!(
            build_resolve_url(
                "https://huggingface.co",
                "org/repo",
                "refs/pr/7",
                "sub/dir/file.safetensors"
            ),
            "https://huggingface.co/org/repo/resolve/refs/pr/7/sub/dir/file.safetensors"
        );
        assert_eq!(
            build_resolve_url(
                "https://huggingface.co",
                "org/repo",
                "main",
                "./sub/dir/model+v2 #1 (4bit).gguf"
            ),
            "https://huggingface.co/org/repo/resolve/main/sub/dir/model%2Bv2%20%231%20%284bit%29.gguf"
        );
    }

    #[tokio::test]
    async fn test_download_tricky_filename_sends_encoded_resolve_url() {
        let captured_uris = Arc::new(Mutex::new(Vec::<String>::new()));
        let captured_clone = Arc::clone(&captured_uris);

        let app = Router::new()
            .route(
                "/api/models/org/tricky/tree/main",
                get(|| async {
                    (
                        AxumStatus::OK,
                        r#"[
                            {"type":"file","path":"sub/dir/model+v2 #1 (4bit).gguf","size":10,"oid":"o1"},
                            {"type":"file","path":"literal%20space.gguf","size":10,"oid":"o2"}
                        ]"#,
                    )
                }),
            )
            .route(
                "/org/tricky/resolve/main/{*path}",
                get(move |uri: AxumUri| {
                    let captured = Arc::clone(&captured_clone);
                    async move {
                        captured.lock().unwrap().push(uri.to_string());
                        (AxumStatus::OK, "0123456789")
                    }
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let temp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(temp.path().to_path_buf());
        let mgr = DownloadManager::with_client(HfClient::with_base_url(format!("http://{addr}")));
        let mut rx = mgr.subscribe();

        let started = mgr
            .start_download(
                &paths,
                HfDownloadRequest {
                    repo_id: "org/tricky".to_string(),
                    revision: "main".to_string(),
                    include_patterns: vec!["*.gguf".to_string()],
                    token: None,
                    dest_subdir: Some("tricky-model".to_string()),
                },
            )
            .unwrap();

        let done = wait_for_terminal_task(&mgr, &mut rx, &started.id).await;
        assert_eq!(done.status, HfDownloadStatus::Completed);
        assert_eq!(done.completed_files, 2);
        assert_eq!(done.bytes_downloaded, 20);
        assert!(done.error.is_none());

        let uris = captured_uris.lock().unwrap().clone();
        assert_eq!(
            uris,
            vec![
                "/org/tricky/resolve/main/sub/dir/model%2Bv2%20%231%20%284bit%29.gguf".to_string(),
                "/org/tricky/resolve/main/literal%2520space.gguf".to_string(),
            ]
        );

        let dest_root = paths.models.join("tricky-model");
        assert_eq!(
            std::fs::read(dest_root.join("sub/dir/model+v2 #1 (4bit).gguf")).unwrap(),
            b"0123456789"
        );
        assert_eq!(
            std::fs::read(dest_root.join("literal%20space.gguf")).unwrap(),
            b"0123456789"
        );

        server.abort();
    }

    #[tokio::test]
    async fn test_unmatched_include_patterns_fails_with_bilingual_error() {
        let app = Router::new()
            .route(
                "/api/models/org/safetensors-only/tree/main",
                get(|| async {
                    (
                        AxumStatus::OK,
                        r#"[
                            {"type":"file","path":"config.json","size":128,"oid":"o1"},
                            {"type":"file","path":"tokenizer.json","size":256,"oid":"o2"},
                            {"type":"file","path":"model.safetensors","size":4096,"oid":"o3"}
                        ]"#,
                    )
                }),
            )
            .route(
                "/api/models/org/readme-only/tree/main",
                get(|| async {
                    (
                        AxumStatus::OK,
                        r#"[{"type":"file","path":"README.md","size":64,"oid":"o4"}]"#,
                    )
                }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let temp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(temp.path().to_path_buf());
        let mgr = DownloadManager::with_client(HfClient::with_base_url(format!("http://{addr}")));

        // Even when config.json/tokenizer.json exist, requesting "*.gguf" with 0 matching
        // .gguf files must fail instead of silently downloading only metadata files.
        for (repo_id, subdir) in [
            ("org/safetensors-only", "unmatched-1"),
            ("org/readme-only", "unmatched-2"),
        ] {
            let mut rx = mgr.subscribe();
            let started = mgr
                .start_download(
                    &paths,
                    HfDownloadRequest {
                        repo_id: repo_id.to_string(),
                        revision: "main".to_string(),
                        include_patterns: vec!["*.gguf".to_string()],
                        token: None,
                        dest_subdir: Some(subdir.to_string()),
                    },
                )
                .unwrap();

            let done = wait_for_terminal_task(&mgr, &mut rx, &started.id).await;
            assert_eq!(done.status, HfDownloadStatus::Failed);
            assert_eq!(done.completed_files, 0);
            assert_eq!(done.speed_bps, 0);
            assert!(done.eta_secs.is_none());
            assert!(done.finished_at.is_some());

            let err = done
                .error
                .as_deref()
                .expect("failed download must carry error message");
            assert!(err.contains("*.gguf"), "error should cite pattern: {err}");
            assert!(
                err.contains("include_patterns"),
                "error should include actionable English hint: {err}"
            );
            assert!(
                err.contains("ไม่พบไฟล์ที่ตรงกับรูปแบบ"),
                "error should include Thai message: {err}"
            );
            assert!(
                !paths.models.join(subdir).exists(),
                "destination directory must not be created when zero files match"
            );
        }

        server.abort();
    }

    #[tokio::test]
    async fn test_zero_byte_file_download_and_eta_progress_safety() {
        // Pure ETA & smoothed-speed guards against division by zero and non-finite values.
        assert_eq!(compute_eta_secs(0, 0, 0), None);
        assert_eq!(compute_eta_secs(0, 0, 1024), None);
        assert_eq!(compute_eta_secs(0, 1024, 0), None);
        assert_eq!(compute_eta_secs(512, 512, 128), None);
        assert_eq!(compute_eta_secs(600, 512, 128), None);
        assert_eq!(compute_eta_secs(256, 1024, 256), Some(3));

        assert!(update_smoothed_speed(0.0, 0, 0.0).abs() < f64::EPSILON);
        assert!(update_smoothed_speed(0.0, 0, 0.5).abs() < f64::EPSILON);
        assert!(update_smoothed_speed(0.0, 100, f64::MIN_POSITIVE).abs() < f64::EPSILON);
        assert!((update_smoothed_speed(0.0, 500, 0.5) - 1000.0).abs() < f64::EPSILON);

        let empty_sha256 = hex::encode(Sha256::digest(b""));
        let tree_json = format!(
            r#"[
                {{"type":"file","path":"empty.txt","size":0,"oid":"z1","lfs":{{"oid":"{empty_sha256}","size":0}}}},
                {{"type":"file","path":"sub/.gitkeep","size":0,"oid":"z2"}}
            ]"#
        );

        let app = Router::new()
            .route(
                "/api/models/org/empty-files/tree/main",
                get(move || {
                    let body = tree_json.clone();
                    async move { (AxumStatus::OK, body) }
                }),
            )
            .route(
                "/org/empty-files/resolve/main/{*path}",
                get(|| async { (AxumStatus::OK, "") }),
            );

        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let addr = listener.local_addr().unwrap();
        let server = tokio::spawn(async move {
            let _ = axum::serve(listener, app).await;
        });

        let temp = tempfile::tempdir().unwrap();
        let paths = StorePaths::from_root(temp.path().to_path_buf());
        let mgr = DownloadManager::with_client(HfClient::with_base_url(format!("http://{addr}")));

        // First download creates both zero-byte files cleanly.
        let mut rx = mgr.subscribe();
        let started = mgr
            .start_download(
                &paths,
                HfDownloadRequest {
                    repo_id: "org/empty-files".to_string(),
                    revision: "main".to_string(),
                    include_patterns: vec![],
                    token: None,
                    dest_subdir: Some("empty-model".to_string()),
                },
            )
            .unwrap();

        let done = wait_for_terminal_task(&mgr, &mut rx, &started.id).await;
        assert_eq!(done.status, HfDownloadStatus::Completed);
        assert_eq!(done.total_files, 2);
        assert_eq!(done.completed_files, 2);
        assert_eq!(done.bytes_downloaded, 0);
        assert_eq!(done.total_bytes, 0);
        assert_eq!(done.speed_bps, 0);
        assert_eq!(done.eta_secs, Some(0));
        assert!(done.error.is_none());

        let dest_root = paths.models.join("empty-model");
        let empty_file = dest_root.join("empty.txt");
        let gitkeep = dest_root.join("sub/.gitkeep");
        assert_eq!(std::fs::metadata(&empty_file).unwrap().len(), 0);
        assert_eq!(std::fs::metadata(&gitkeep).unwrap().len(), 0);
        assert!(!part_path_for(&empty_file).exists());
        assert!(!part_path_for(&gitkeep).exists());
        assert!(dest_root.join("panyaforge_meta.json").is_file());

        // Re-downloading existing zero-byte files skips cleanly without error or divide-by-zero.
        let mut rx2 = mgr.subscribe();
        let started2 = mgr
            .start_download(
                &paths,
                HfDownloadRequest {
                    repo_id: "org/empty-files".to_string(),
                    revision: "main".to_string(),
                    include_patterns: vec![],
                    token: None,
                    dest_subdir: Some("empty-model".to_string()),
                },
            )
            .unwrap();

        let done2 = wait_for_terminal_task(&mgr, &mut rx2, &started2.id).await;
        assert_eq!(done2.status, HfDownloadStatus::Completed);
        assert_eq!(done2.completed_files, 2);
        assert_eq!(done2.bytes_downloaded, 0);
        assert_eq!(done2.total_bytes, 0);
        assert_eq!(done2.eta_secs, Some(0));

        server.abort();
    }
}
