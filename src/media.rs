use crate::config::{atomic_write, clean_name, StorePaths};
use crate::types::{AsrRecord, MediaIndexStats, OcrRecord};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;
use std::fs::{self, File};
use std::io::{BufRead, BufReader, ErrorKind, Read};
use std::path::{Component, Path, PathBuf};
use walkdir::WalkDir;

const AUDIO_EXTS: &[&str] = &["wav", "mp3", "m4a", "flac", "ogg", "opus", "aac", "webm"];

const ALLOWED_ATTACHMENT_EXTS: &[&str] = &[
    "png", "jpg", "jpeg", "webp", "gif", "pdf", "txt", "md", "csv", "json", "wav", "mp3", "m4a",
    "ogg", "flac",
];

const MAX_ATTACHMENT_BYTES: u64 = 32 * 1024 * 1024;

/// Split priority for holdout protection: `train` (0) < `val` (1) < `test` (2).
///
/// STRICT INVARIANT: `test` ALWAYS wins on overlap so evaluation data NEVER leaks into training.
pub fn split_priority(split: &str) -> u8 {
    match split.trim().to_ascii_lowercase().as_str() {
        "test" => 2,
        "val" | "valid" | "validation" => 1,
        _ => 0,
    }
}

/// Infer dataset split from a relative path (`test` > `val` > `train`).
pub fn infer_split(rel: &Path) -> &'static str {
    let where_str = rel.to_string_lossy().to_ascii_lowercase();
    if where_str.contains("test") {
        "test"
    } else if where_str.contains("val") {
        "val"
    } else {
        "train"
    }
}

fn resolve_split(rel: &Path, record_split: Option<&str>) -> String {
    let path_split = infer_split(rel);
    if let Some(raw) = record_split {
        let rec_norm = match raw.trim().to_ascii_lowercase().as_str() {
            "test" => Some("test"),
            "val" | "valid" | "validation" => Some("val"),
            "train" => Some("train"),
            _ => None,
        };
        if let Some(rec_split) = rec_norm {
            if split_priority(rec_split) > split_priority(path_split) {
                return rec_split.to_string();
            }
        }
    }
    path_split.to_string()
}

fn should_skip_rel(rel: &Path) -> bool {
    for comp in rel.components() {
        if let Component::Normal(part) = comp {
            let s = part.to_string_lossy();
            if s.starts_with('.') || s == "node_modules" || s == "raw" {
                return true;
            }
        }
    }
    false
}

fn is_jsonl_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| e.eq_ignore_ascii_case("jsonl"))
        .unwrap_or(false)
}

fn is_raw_manifest(path: &Path) -> bool {
    path.file_stem()
        .and_then(|s| s.to_str())
        .map(|s| s.to_ascii_lowercase().ends_with("_raw"))
        .unwrap_or(false)
}

fn is_audio_file(path: &Path) -> bool {
    path.extension()
        .and_then(|e| e.to_str())
        .map(|e| AUDIO_EXTS.contains(&e.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

fn resolve_root(folder: &Path) -> Result<PathBuf> {
    let expanded = if let Some(s) = folder.to_str() {
        if s == "~" {
            dirs::home_dir().unwrap_or_else(|| folder.to_path_buf())
        } else if let Some(rest) = s.strip_prefix("~/") {
            dirs::home_dir()
                .map(|h| h.join(rest))
                .unwrap_or_else(|| folder.to_path_buf())
        } else {
            folder.to_path_buf()
        }
    } else {
        folder.to_path_buf()
    };

    if !expanded.is_dir() {
        bail!("not a folder: {}", expanded.display());
    }
    expanded
        .canonicalize()
        .with_context(|| format!("failed to canonicalize folder {}", expanded.display()))
}

fn resolve_media_file(raw: &str, root: &Path, manifest: &Path) -> Option<PathBuf> {
    let trimmed = raw.trim();
    if trimmed.is_empty() {
        return None;
    }
    let raw_path = PathBuf::from(trimmed);
    let man_parent = manifest.parent().unwrap_or(root);
    let mut candidates = Vec::with_capacity(3);
    if raw_path.is_absolute() {
        candidates.push(raw_path);
    }
    candidates.push(root.join(trimmed));
    candidates.push(man_parent.join(trimmed));
    for cand in candidates {
        if cand.is_file() {
            return Some(cand.canonicalize().unwrap_or(cand));
        }
    }
    None
}

fn default_rel_source(rel: &Path) -> String {
    match rel.parent() {
        Some(p) if !p.as_os_str().is_empty() => p.to_string_lossy().to_string(),
        _ => ".".to_string(),
    }
}

fn record_source(val: &Value, rel: &Path) -> String {
    if let Some(s) = val.get("source").and_then(|v| v.as_str()) {
        let trimmed = s.trim();
        if !trimmed.is_empty() {
            return trimmed.to_string();
        }
    }
    default_rel_source(rel)
}

fn first_non_empty_str<'a>(val: &'a Value, keys: &[&str]) -> Option<&'a str> {
    for key in keys {
        if let Some(s) = val.get(*key).and_then(|v| v.as_str()) {
            if !s.trim().is_empty() {
                return Some(s);
            }
        }
    }
    None
}

fn trim_bom(s: &str) -> &str {
    s.trim().trim_start_matches('\u{feff}').trim()
}

fn sanitize_duration(d: f64) -> Option<f64> {
    if d.is_finite() && d >= 0.0 {
        Some(d.abs())
    } else {
        None
    }
}

fn normalize_lang(raw: &str) -> Option<String> {
    let trimmed = trim_bom(raw);
    if trimmed.is_empty() {
        None
    } else {
        Some(trimmed.to_string())
    }
}

fn parse_duration(val: &Value) -> Option<f64> {
    for key in ["duration_sec", "duration"] {
        let parsed = val.get(key).and_then(|v| {
            v.as_f64()
                .or_else(|| v.as_str().and_then(|s| trim_bom(s).parse::<f64>().ok()))
        });
        if let Some(d) = parsed.and_then(sanitize_duration) {
            return Some(d);
        }
    }
    None
}

fn parse_lang(val: &Value) -> Option<String> {
    for key in ["lang", "language"] {
        if let Some(lang) = val
            .get(key)
            .and_then(|v| v.as_str())
            .and_then(normalize_lang)
        {
            return Some(lang);
        }
    }
    None
}

fn read_jsonl_values(path: &Path) -> Vec<Value> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };
    let reader = BufReader::new(file);
    let mut out = Vec::new();
    for line in reader.lines() {
        let Ok(line) = line else {
            continue;
        };
        let trimmed = trim_bom(&line);
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(val @ Value::Object(_)) = serde_json::from_str::<Value>(trimmed) {
            out.push(val);
        }
    }
    out
}

fn walk_dataset_files(root: &Path) -> Vec<(PathBuf, PathBuf)> {
    let mut files = Vec::new();
    let walker = WalkDir::new(root)
        .sort_by_file_name()
        .into_iter()
        .filter_entry(|entry| {
            if entry.depth() == 0 {
                return true;
            }
            match entry.path().strip_prefix(root) {
                Ok(rel) => !should_skip_rel(rel),
                Err(_) => false,
            }
        });
    for entry in walker.flatten() {
        if !entry.path().is_file() {
            continue;
        }
        let path = entry.into_path();
        let rel = match path.strip_prefix(root) {
            Ok(r) => r.to_path_buf(),
            Err(_) => continue,
        };
        files.push((path, rel));
    }
    files
}

fn find_sidecar_txt(audio_path: &Path) -> Option<PathBuf> {
    for ext in ["txt", "TXT"] {
        let cand = audio_path.with_extension(ext);
        if cand.is_file() {
            return Some(cand);
        }
    }
    None
}

fn upsert_ocr(found: &mut BTreeMap<String, OcrRecord>, key: String, rec: OcrRecord) {
    if let Some(existing) = found.get(&key) {
        if split_priority(&rec.split) <= split_priority(&existing.split) {
            return;
        }
    }
    found.insert(key, rec);
}

fn upsert_asr(found: &mut BTreeMap<String, AsrRecord>, key: String, mut rec: AsrRecord) {
    if let Some(existing) = found.get_mut(&key) {
        if split_priority(&rec.split) <= split_priority(&existing.split) {
            if existing.duration_sec.is_none() {
                existing.duration_sec = rec.duration_sec;
            }
            if existing.lang.is_none() {
                existing.lang = rec.lang;
            }
            return;
        }
        if rec.duration_sec.is_none() {
            rec.duration_sec = existing.duration_sec;
        }
        if rec.lang.is_none() {
            rec.lang = existing.lang.take();
        }
        *existing = rec;
        return;
    }
    found.insert(key, rec);
}

/// Index every `{"image": ..., "text": ...}` record from JSONL manifests under `folder`.
///
/// Stores canonical paths (not image copies) to avoid duplicating multi-GB datasets.
/// Enforces `test > val > train` on path overlap so evaluation images never leak into training.
pub fn add_ocr(paths: &StorePaths, folder: &Path) -> Result<MediaIndexStats> {
    let root = resolve_root(folder)?;
    let mut found: BTreeMap<String, OcrRecord> = BTreeMap::new();
    let mut missing_skipped: usize = 0;

    for (manifest, rel) in walk_dataset_files(&root) {
        if !is_jsonl_file(&manifest) || is_raw_manifest(&manifest) {
            continue;
        }
        for val in read_jsonl_values(&manifest) {
            let Some(img) = first_non_empty_str(&val, &["image"]) else {
                continue;
            };
            let Some(text) = first_non_empty_str(&val, &["text"]) else {
                continue;
            };
            let Some(resolved) = resolve_media_file(img, &root, &manifest) else {
                missing_skipped += 1;
                continue;
            };
            let key = resolved.to_string_lossy().to_string();
            let split = resolve_split(&rel, val.get("split").and_then(|v| v.as_str()));
            let rec = OcrRecord {
                image: key.clone(),
                text: text.to_string(),
                source: record_source(&val, &rel),
                split,
            };
            upsert_ocr(&mut found, key, rec);
        }
    }

    if found.is_empty() {
        bail!(
            "no image + text pairs found under {} ({} records pointed at missing images)",
            root.display(),
            missing_skipped
        );
    }

    let folder_name = root.file_name().and_then(|s| s.to_str()).unwrap_or("ocr");
    let out = paths.ocr.join(format!("{}.jsonl", clean_name(folder_name)));

    let mut buf = String::new();
    let mut train_count = 0usize;
    let mut val_count = 0usize;
    let mut test_count = 0usize;
    for rec in found.values() {
        match rec.split.as_str() {
            "test" => test_count += 1,
            "val" => val_count += 1,
            _ => train_count += 1,
        }
        buf.push_str(&serde_json::to_string(rec)?);
        buf.push('\n');
    }
    atomic_write(&out, buf.as_bytes())?;

    Ok(MediaIndexStats {
        kind: "ocr".to_string(),
        total_indexed: found.len(),
        train_count,
        val_count,
        test_count,
        missing_skipped,
        output_path: out.to_string_lossy().to_string(),
    })
}

/// Index ASR speech datasets under `folder` from both JSONL manifests and sidecar audio+`.txt` pairs.
///
/// Enforces `test > val > train` on path overlap so evaluation audio never leaks into training.
pub fn add_asr(paths: &StorePaths, folder: &Path) -> Result<MediaIndexStats> {
    let root = resolve_root(folder)?;
    let files = walk_dataset_files(&root);
    let mut found: BTreeMap<String, AsrRecord> = BTreeMap::new();
    let mut missing_skipped: usize = 0;

    // Pass 1: JSONL manifests (richer metadata such as duration_sec, lang, source).
    for (manifest, rel) in &files {
        if !is_jsonl_file(manifest) || is_raw_manifest(manifest) {
            continue;
        }
        for val in read_jsonl_values(manifest) {
            let Some(audio_raw) = first_non_empty_str(&val, &["audio", "audio_path", "file"]) else {
                continue;
            };
            let Some(text) = first_non_empty_str(&val, &["text", "transcript"]) else {
                continue;
            };
            let Some(resolved) = resolve_media_file(audio_raw, &root, manifest) else {
                missing_skipped += 1;
                continue;
            };
            let key = resolved.to_string_lossy().to_string();
            let split = resolve_split(rel, val.get("split").and_then(|v| v.as_str()));
            let rec = AsrRecord {
                audio: key.clone(),
                text: text.trim().to_string(),
                duration_sec: parse_duration(&val),
                lang: parse_lang(&val),
                source: record_source(&val, rel),
                split,
            };
            upsert_asr(&mut found, key, rec);
        }
    }

    // Pass 2: Audio files paired with same-stem `.txt` transcript files.
    for (audio_path, rel) in &files {
        if !is_audio_file(audio_path) {
            continue;
        }
        let Some(txt_path) = find_sidecar_txt(audio_path) else {
            continue;
        };
        let Ok(raw_text) = fs::read_to_string(&txt_path) else {
            continue;
        };
        let trimmed = trim_bom(&raw_text);
        if trimmed.is_empty() {
            continue;
        }
        let resolved = audio_path
            .canonicalize()
            .unwrap_or_else(|_| audio_path.clone());
        let key = resolved.to_string_lossy().to_string();
        let rec = AsrRecord {
            audio: key.clone(),
            text: trimmed.to_string(),
            duration_sec: None,
            lang: None,
            source: default_rel_source(rel),
            split: infer_split(rel).to_string(),
        };
        upsert_asr(&mut found, key, rec);
    }

    if found.is_empty() {
        bail!(
            "no audio + text pairs found under {} ({} manifest records pointed at missing audio)",
            root.display(),
            missing_skipped
        );
    }

    let folder_name = root.file_name().and_then(|s| s.to_str()).unwrap_or("asr");
    let out = paths.asr.join(format!("{}.jsonl", clean_name(folder_name)));

    let mut buf = String::new();
    let mut train_count = 0usize;
    let mut val_count = 0usize;
    let mut test_count = 0usize;
    for rec in found.values() {
        match rec.split.as_str() {
            "test" => test_count += 1,
            "val" => val_count += 1,
            _ => train_count += 1,
        }
        buf.push_str(&serde_json::to_string(rec)?);
        buf.push('\n');
    }
    atomic_write(&out, buf.as_bytes())?;

    Ok(MediaIndexStats {
        kind: "asr".to_string(),
        total_indexed: found.len(),
        train_count,
        val_count,
        test_count,
        missing_skipped,
        output_path: out.to_string_lossy().to_string(),
    })
}

fn list_index_jsonl_files(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = fs::read_dir(dir) else {
        return Vec::new();
    };
    let mut files: Vec<PathBuf> = entries
        .flatten()
        .map(|e| e.path())
        .filter(|p| {
            p.is_file()
                && is_jsonl_file(p)
                && !p
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|n| n.starts_with('.'))
                    .unwrap_or(false)
        })
        .collect();
    files.sort();
    files
}

/// Load all indexed OCR records across `paths.ocr/*.jsonl`, preserving `test > val > train` on overlap.
pub fn load_all_ocr(paths: &StorePaths) -> Vec<OcrRecord> {
    let mut merged: BTreeMap<String, OcrRecord> = BTreeMap::new();
    for file_path in list_index_jsonl_files(&paths.ocr) {
        let Ok(file) = File::open(&file_path) else {
            continue;
        };
        for line in BufReader::new(file)
            .lines()
            .map_while(std::result::Result::ok)
        {
            let trimmed = trim_bom(&line);
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(rec) = serde_json::from_str::<OcrRecord>(trimmed) {
                if rec.image.trim().is_empty() || rec.text.trim().is_empty() {
                    continue;
                }
                let key = rec.image.clone();
                upsert_ocr(&mut merged, key, rec);
            }
        }
    }
    merged.into_values().collect()
}

/// Load all indexed ASR records across `paths.asr/*.jsonl`, preserving `test > val > train` on overlap.
pub fn load_all_asr(paths: &StorePaths) -> Vec<AsrRecord> {
    let mut merged: BTreeMap<String, AsrRecord> = BTreeMap::new();
    for file_path in list_index_jsonl_files(&paths.asr) {
        let Ok(file) = File::open(&file_path) else {
            continue;
        };
        for line in BufReader::new(file)
            .lines()
            .map_while(std::result::Result::ok)
        {
            let trimmed = trim_bom(&line);
            if trimmed.is_empty() {
                continue;
            }
            if let Ok(mut rec) = serde_json::from_str::<AsrRecord>(trimmed) {
                if rec.audio.trim().is_empty() || rec.text.trim().is_empty() {
                    continue;
                }
                rec.duration_sec = rec.duration_sec.and_then(sanitize_duration);
                rec.lang = rec.lang.as_deref().and_then(normalize_lang);
                let key = rec.audio.clone();
                upsert_asr(&mut merged, key, rec);
            }
        }
    }
    merged.into_values().collect()
}

// --- Safe Pasted Image & File Attachment Capture -----------------------------

/// Metadata record for a safely captured pasted image or file attachment.
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct AttachmentRecord {
    pub id: String,
    pub sha256: String,
    pub filename: String,
    pub extension: String,
    pub mime_type: String,
    pub size_bytes: u64,
    pub source_session: String,
    pub stored_path: String,
    pub captured_at: String,
}

/// Check whether a file extension (with or without a leading `.`, case-insensitive)
/// belongs to the safe attachment allowlist (images, documents, text, and audio).
pub fn is_allowed_attachment_ext(ext: &str) -> bool {
    let trimmed = ext.trim();
    let norm = trimmed
        .strip_prefix('.')
        .unwrap_or(trimmed)
        .to_ascii_lowercase();
    ALLOWED_ATTACHMENT_EXTS.contains(&norm.as_str())
}

fn mime_type_for_ext(ext: &str) -> &'static str {
    match ext {
        "png" => "image/png",
        "jpg" | "jpeg" => "image/jpeg",
        "webp" => "image/webp",
        "gif" => "image/gif",
        "pdf" => "application/pdf",
        "txt" => "text/plain",
        "md" => "text/markdown",
        "csv" => "text/csv",
        "json" => "application/json",
        "wav" => "audio/wav",
        "mp3" => "audio/mpeg",
        "m4a" => "audio/mp4",
        "ogg" => "audio/ogg",
        "flac" => "audio/flac",
        _ => "application/octet-stream",
    }
}

fn sanitize_attachment_field(raw: &str) -> String {
    let mut cleaned = clean_name(raw);
    while cleaned.contains("..") {
        cleaned = cleaned.replace("..", ".");
    }
    let trimmed = cleaned.trim_matches(['.', '-']);
    if trimmed.is_empty() {
        "unknown".to_string()
    } else {
        trimmed.to_string()
    }
}

/// Safely capture a pasted image or file attachment into `<paths.root>/attachments/`.
///
/// Enforces NUL-byte rejection, regular-file verification (refuses symlinks),
/// extension allowlisting, a 32 MiB size ceiling, SHA-256 content-addressed
/// deduplication (never overwriting an existing identical blob), and atomic
/// metadata recording in `<paths.root>/attachments/index.jsonl`.
pub fn capture_pasted_attachment(
    paths: &StorePaths,
    source_file: &Path,
    source_session: &str,
    max_bytes: u64,
) -> Result<AttachmentRecord> {
    if source_file.to_string_lossy().contains('\0') {
        bail!("attachment source path contains NUL byte");
    }
    if source_session.contains('\0') {
        bail!("attachment source session contains NUL byte");
    }
    if paths.root.to_string_lossy().contains('\0') {
        bail!("store root path contains NUL byte");
    }

    let meta = fs::symlink_metadata(source_file).with_context(|| {
        format!(
            "failed to inspect attachment source {}",
            source_file.display()
        )
    })?;
    if meta.file_type().is_symlink() {
        bail!(
            "refusing symlink attachment source: {}",
            source_file.display()
        );
    }
    if !meta.file_type().is_file() {
        bail!(
            "attachment source is not a regular file: {}",
            source_file.display()
        );
    }

    let extension = source_file
        .extension()
        .and_then(|e| e.to_str())
        .map(|e| e.trim().to_ascii_lowercase())
        .unwrap_or_default();
    if extension.is_empty() || !is_allowed_attachment_ext(&extension) {
        bail!(
            "disallowed attachment extension '{extension}' for {}",
            source_file.display()
        );
    }

    let effective_max = if max_bytes == 0 {
        MAX_ATTACHMENT_BYTES
    } else {
        max_bytes.min(MAX_ATTACHMENT_BYTES)
    };
    if meta.len() > effective_max {
        bail!(
            "attachment {} exceeds size limit ({} bytes > {effective_max} bytes)",
            source_file.display(),
            meta.len()
        );
    }

    let file = File::open(source_file)
        .with_context(|| format!("failed to open attachment source {}", source_file.display()))?;
    let open_meta = file
        .metadata()
        .with_context(|| format!("failed to stat attachment source {}", source_file.display()))?;
    if !open_meta.file_type().is_file() {
        bail!(
            "attachment source is not a regular file: {}",
            source_file.display()
        );
    }

    let initial_cap = usize::try_from(open_meta.len().min(effective_max)).unwrap_or(0);
    let mut bytes = Vec::with_capacity(initial_cap);
    file.take(effective_max.saturating_add(1))
        .read_to_end(&mut bytes)
        .with_context(|| format!("failed to read attachment source {}", source_file.display()))?;
    let size_bytes = bytes.len() as u64;
    if size_bytes > effective_max {
        bail!(
            "attachment {} exceeds size limit ({size_bytes} bytes > {effective_max} bytes)",
            source_file.display()
        );
    }

    let mut hasher = Sha256::new();
    hasher.update(&bytes);
    let sha256 = hex::encode(hasher.finalize());
    let sha256_prefix = &sha256[..16];

    let attachments_dir = paths.root.join("attachments");
    match fs::symlink_metadata(&attachments_dir) {
        Ok(dir_meta) => {
            if dir_meta.file_type().is_symlink() || !dir_meta.file_type().is_dir() {
                bail!(
                    "refusing non-directory attachments path: {}",
                    attachments_dir.display()
                );
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            fs::create_dir_all(&attachments_dir).with_context(|| {
                format!(
                    "failed to create attachments directory {}",
                    attachments_dir.display()
                )
            })?;
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect attachments directory {}",
                    attachments_dir.display()
                )
            });
        }
    }

    let mut existing_records = list_captured_attachments(paths)?;
    if let Some(existing) = existing_records.iter().find(|r| r.sha256 == sha256) {
        let existing_path = Path::new(&existing.stored_path);
        if let Ok(blob_meta) = fs::symlink_metadata(existing_path) {
            if !blob_meta.file_type().is_symlink() && blob_meta.file_type().is_file() {
                return Ok(existing.clone());
            }
        }
    }

    let stored_file = attachments_dir.join(format!("{sha256_prefix}.{extension}"));
    match fs::symlink_metadata(&stored_file) {
        Ok(blob_meta) => {
            if blob_meta.file_type().is_symlink() || !blob_meta.file_type().is_file() {
                bail!(
                    "refusing non-regular existing attachment blob: {}",
                    stored_file.display()
                );
            }
            // Existing identical content-addressed blob — never overwrite.
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            atomic_write(&stored_file, &bytes)?;
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect existing attachment blob {}",
                    stored_file.display()
                )
            });
        }
    }

    let raw_filename = source_file
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("attachment");
    let id = format!("att_{sha256_prefix}");
    let mime_type = mime_type_for_ext(&extension).to_string();
    let record = AttachmentRecord {
        id,
        sha256,
        filename: sanitize_attachment_field(raw_filename),
        extension,
        mime_type,
        size_bytes,
        source_session: sanitize_attachment_field(source_session),
        stored_path: stored_file.to_string_lossy().to_string(),
        captured_at: Utc::now().to_rfc3339(),
    };

    if let Some(slot) = existing_records
        .iter_mut()
        .find(|r| r.sha256 == record.sha256)
    {
        *slot = record.clone();
    } else {
        existing_records.push(record.clone());
    }

    let mut index_buf = String::new();
    for rec in &existing_records {
        index_buf.push_str(&serde_json::to_string(rec)?);
        index_buf.push('\n');
    }
    let index_path = attachments_dir.join("index.jsonl");
    atomic_write(&index_path, index_buf.as_bytes())?;

    Ok(record)
}

/// List all captured pasted attachments recorded in `<paths.root>/attachments/index.jsonl`.
pub fn list_captured_attachments(paths: &StorePaths) -> Result<Vec<AttachmentRecord>> {
    if paths.root.to_string_lossy().contains('\0') {
        bail!("store root path contains NUL byte");
    }
    let index_path = paths.root.join("attachments").join("index.jsonl");
    match fs::symlink_metadata(&index_path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.file_type().is_file() {
                bail!(
                    "refusing non-regular attachment index: {}",
                    index_path.display()
                );
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {
            return Ok(Vec::new());
        }
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to inspect attachment index {}",
                    index_path.display()
                )
            });
        }
    }

    let file = File::open(&index_path)
        .with_context(|| format!("failed to open attachment index {}", index_path.display()))?;
    let mut records = Vec::new();
    for line in BufReader::new(file)
        .lines()
        .map_while(std::result::Result::ok)
    {
        let trimmed = trim_bom(&line);
        if trimmed.is_empty() {
            continue;
        }
        if let Ok(rec) = serde_json::from_str::<AttachmentRecord>(trimmed) {
            records.push(rec);
        }
    }
    Ok(records)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;
    use tempfile::tempdir;

    fn write_jsonl_with_noise(path: &Path, rows: &[Value]) {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).unwrap();
        }
        let mut content = String::new();
        for row in rows {
            content.push_str(&serde_json::to_string(row).unwrap());
            content.push('\n');
        }
        content.push_str("not json\n");
        fs::write(path, content).unwrap();
    }

    #[test]
    fn test_split_priority_and_inference() {
        assert_eq!(split_priority("train"), 0);
        assert_eq!(split_priority("val"), 1);
        assert_eq!(split_priority("test"), 2);
        assert!(split_priority("train") < split_priority("val"));
        assert!(split_priority("val") < split_priority("test"));

        assert_eq!(infer_split(Path::new("train_manifest.jsonl")), "train");
        assert_eq!(infer_split(Path::new("sub/val.jsonl")), "val");
        assert_eq!(infer_split(Path::new("eval/test_set/manifest.jsonl")), "test");
        assert_eq!(infer_split(Path::new("val/test_holdout/a.jsonl")), "test");
    }

    #[test]
    fn test_add_ocr_fixture_test_wins_overlap() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));
        let ds = tmp.path().join("ocrset");

        for name in [
            "a.jpg",
            "b.jpg",
            "sub/c.jpg",
            "raw/z.jpg",
            ".hidden/h.jpg",
            "node_modules/n.jpg",
            "raw_only.jpg",
        ] {
            let p = ds.join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"img").unwrap();
        }

        // Exact test_factory.py OCR fixture plus hidden/node_modules/*_raw skip checks
        write_jsonl_with_noise(
            &ds.join("train_manifest.jsonl"),
            &[
                serde_json::json!({"image": "a.jpg", "text": "ก"}),
                serde_json::json!({"image": ds.join("b.jpg").to_string_lossy(), "text": "ข", "source": "s"}),
                serde_json::json!({"image": "gone.jpg", "text": "x"}),
                serde_json::json!({"image": "a.jpg", "text": ""}),
            ],
        );
        write_jsonl_with_noise(
            &ds.join("eval/test_set/manifest.jsonl"),
            &[serde_json::json!({"image": "../../b.jpg", "text": "ข"})],
        );
        write_jsonl_with_noise(
            &ds.join("sub/val.jsonl"),
            &[serde_json::json!({"image": "c.jpg", "text": "ค"})],
        );
        write_jsonl_with_noise(
            &ds.join("preds/model.jsonl"),
            &[serde_json::json!({"id": 1, "pred": "x"})],
        );
        write_jsonl_with_noise(
            &ds.join("raw/dump.jsonl"),
            &[serde_json::json!({"image": "z.jpg", "text": "z"})],
        );
        write_jsonl_with_noise(
            &ds.join(".hidden/m.jsonl"),
            &[serde_json::json!({"image": "h.jpg", "text": "h"})],
        );
        write_jsonl_with_noise(
            &ds.join("node_modules/m.jsonl"),
            &[serde_json::json!({"image": "n.jpg", "text": "n"})],
        );
        write_jsonl_with_noise(
            &ds.join("export_raw.jsonl"),
            &[serde_json::json!({"image": "raw_only.jpg", "text": "r"})],
        );

        let stats = add_ocr(&paths, &ds).unwrap();
        assert_eq!(stats.kind, "ocr");
        assert_eq!(stats.total_indexed, 3);
        assert_eq!(stats.train_count, 1);
        assert_eq!(stats.val_count, 1);
        assert_eq!(stats.test_count, 1);
        assert_eq!(stats.missing_skipped, 1);
        assert!(paths.ocr.join("ocrset.jsonl").is_file());

        let loaded = load_all_ocr(&paths);
        let got: HashMap<String, String> = loaded
            .into_iter()
            .map(|r| {
                let fname = Path::new(&r.image)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                (fname, r.split)
            })
            .collect();
        assert_eq!(got.get("a.jpg").map(String::as_str), Some("train"));
        assert_eq!(got.get("b.jpg").map(String::as_str), Some("test"));
        assert_eq!(got.get("c.jpg").map(String::as_str), Some("val"));
        assert_eq!(got.len(), 3);
    }

    #[test]
    fn test_add_ocr_errors_on_invalid_folder_or_zero_pairs() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));

        let missing_dir = tmp.path().join("does-not-exist");
        assert!(add_ocr(&paths, &missing_dir).is_err());

        let empty_ds = tmp.path().join("empty_ocr");
        write_jsonl_with_noise(
            &empty_ds.join("train.jsonl"),
            &[serde_json::json!({"image": "missing.png", "text": "abc"})],
        );
        let err = add_ocr(&paths, &empty_ds).unwrap_err().to_string();
        assert!(err.contains("no image + text pairs found"), "{err}");
        assert!(err.contains("1 records pointed at missing images"), "{err}");
    }

    #[test]
    fn test_add_asr_manifests_and_sidecar_pairs_with_holdout() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));
        let ds = tmp.path().join("thai_speech");

        for rel in [
            "clips/s1.wav",
            "val/s2.flac",
            "clips/s3.mp3",
            "clips/s4.m4a",
            "test_sidecar/s5.ogg",
            "raw/ignored.wav",
            ".hidden/ignored.wav",
            "node_modules/ignored.wav",
            "pre_only.wav",
        ] {
            let p = ds.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"audio-bytes").unwrap();
        }

        // Sidecar .txt files
        fs::write(ds.join("clips/s1.txt"), "  สวัสดีครับ \n").unwrap();
        fs::write(ds.join("val/s2.txt"), "ทดสอบเสียง validation\n").unwrap();
        fs::write(ds.join("test_sidecar/s5.txt"), "เสียงทดสอบ test").unwrap();
        fs::write(ds.join("raw/ignored.txt"), "should skip").unwrap();
        fs::write(ds.join(".hidden/ignored.txt"), "should skip").unwrap();
        fs::write(ds.join("node_modules/ignored.txt"), "should skip").unwrap();

        // Manifests using audio_path/transcript and file/text + overlap with test manifest
        write_jsonl_with_noise(
            &ds.join("train_manifest.jsonl"),
            &[
                serde_json::json!({
                    "audio_path": "clips/s3.mp3",
                    "transcript": "ภาษาไทยชัดเจน",
                    "duration": 4.2,
                    "lang": "th"
                }),
                serde_json::json!({
                    "file": "clips/s4.m4a",
                    "text": "ไฟล์ซ้ำต้องตกเป็น test",
                    "duration_sec": 2.5,
                    "lang": "th"
                }),
                serde_json::json!({
                    "audio": "clips/missing.wav",
                    "text": "missing file"
                }),
            ],
        );
        write_jsonl_with_noise(
            &ds.join("eval/test/manifest.jsonl"),
            &[serde_json::json!({
                "audio": "../../clips/s4.m4a",
                "text": "ไฟล์ซ้ำต้องตกเป็น test"
            })],
        );
        write_jsonl_with_noise(
            &ds.join("dump_raw.jsonl"),
            &[serde_json::json!({
                "audio": "pre_only.wav",
                "text": "must be skipped"
            })],
        );

        let stats = add_asr(&paths, &ds).unwrap();
        assert_eq!(stats.kind, "asr");
        assert_eq!(stats.total_indexed, 5);
        assert_eq!(stats.train_count, 2);
        assert_eq!(stats.val_count, 1);
        assert_eq!(stats.test_count, 2);
        assert_eq!(stats.missing_skipped, 1);
        assert!(paths.asr.join("thai_speech.jsonl").is_file());

        let loaded = load_all_asr(&paths);
        let by_name: HashMap<String, AsrRecord> = loaded
            .into_iter()
            .map(|r| {
                let fname = Path::new(&r.audio)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                (fname, r)
            })
            .collect();

        assert_eq!(by_name.len(), 5);
        assert_eq!(by_name["s1.wav"].split, "train");
        assert_eq!(by_name["s1.wav"].text, "สวัสดีครับ");
        assert_eq!(by_name["s2.flac"].split, "val");
        assert_eq!(by_name["s3.mp3"].split, "train");
        assert_eq!(by_name["s3.mp3"].duration_sec, Some(4.2));
        assert_eq!(by_name["s3.mp3"].lang.as_deref(), Some("th"));
        assert_eq!(by_name["s4.m4a"].split, "test");
        assert_eq!(by_name["s4.m4a"].duration_sec, Some(2.5));
        assert_eq!(by_name["s4.m4a"].lang.as_deref(), Some("th"));
        assert_eq!(by_name["s5.ogg"].split, "test");
        assert_eq!(by_name["s5.ogg"].text, "เสียงทดสอบ test");
    }

    #[test]
    fn test_load_all_preserves_cross_file_test_holdout() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));
        fs::create_dir_all(&paths.ocr).unwrap();

        let test_first = OcrRecord {
            image: "/tmp/shared.jpg".to_string(),
            text: "ทดสอบ".to_string(),
            source: "eval".to_string(),
            split: "test".to_string(),
        };
        let train_later = OcrRecord {
            image: "/tmp/shared.jpg".to_string(),
            text: "ทดสอบ".to_string(),
            source: "train".to_string(),
            split: "train".to_string(),
        };
        fs::write(
            paths.ocr.join("a_eval.jsonl"),
            format!("{}\n", serde_json::to_string(&test_first).unwrap()),
        )
        .unwrap();
        fs::write(
            paths.ocr.join("z_train.jsonl"),
            format!("{}\n", serde_json::to_string(&train_later).unwrap()),
        )
        .unwrap();

        let loaded = load_all_ocr(&paths);
        assert_eq!(loaded.len(), 1);
        assert_eq!(loaded[0].split, "test");
    }

    #[test]
    fn test_asr_bom_sidecars_and_extended_audio_formats() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));
        let ds = tmp.path().join("thai_extended");

        for rel in [
            "clips/bom_thai.opus",
            "val/voice.aac",
            "test/stream.webm",
            "clips/bom_empty.opus",
        ] {
            let p = ds.join(rel);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"audio-bytes").unwrap();
        }

        // UTF-8 BOM-prefixed Thai sidecar transcript (common from Windows editors)
        fs::write(
            ds.join("clips/bom_thai.txt"),
            "\u{feff}  สวัสดีประเทศไทย  \r\n",
        )
        .unwrap();
        fs::write(ds.join("val/voice.txt"), "\u{feff}ทดสอบไฟล์เอเอซี\n").unwrap();
        fs::write(ds.join("test/stream.txt"), "ทดสอบเว็บเอ็ม\n").unwrap();
        // BOM + whitespace only should be treated as empty and skipped
        fs::write(ds.join("clips/bom_empty.txt"), "\u{feff}   \r\n").unwrap();

        let stats = add_asr(&paths, &ds).unwrap();
        assert_eq!(stats.total_indexed, 3);
        assert_eq!(stats.train_count, 1);
        assert_eq!(stats.val_count, 1);
        assert_eq!(stats.test_count, 1);

        let loaded = load_all_asr(&paths);
        let by_name: HashMap<String, AsrRecord> = loaded
            .into_iter()
            .map(|r| {
                let fname = Path::new(&r.audio)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                (fname, r)
            })
            .collect();

        assert_eq!(by_name["bom_thai.opus"].text, "สวัสดีประเทศไทย");
        assert!(!by_name["bom_thai.opus"].text.starts_with('\u{feff}'));
        assert_eq!(by_name["bom_thai.opus"].split, "train");

        assert_eq!(by_name["voice.aac"].text, "ทดสอบไฟล์เอเอซี");
        assert_eq!(by_name["voice.aac"].split, "val");

        assert_eq!(by_name["stream.webm"].text, "ทดสอบเว็บเอ็ม");
        assert_eq!(by_name["stream.webm"].split, "test");
        assert!(!by_name.contains_key("bom_empty.opus"));
    }

    #[test]
    fn test_manifest_bom_and_asr_duration_lang_sanitization() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));
        let ocr_ds = tmp.path().join("bom_ocr");
        let asr_ds = tmp.path().join("sanitized_asr");

        fs::create_dir_all(&ocr_ds).unwrap();
        fs::write(ocr_ds.join("doc.png"), b"img").unwrap();
        fs::write(
            ocr_ds.join("train.jsonl"),
            "\u{feff}{\"image\":\"doc.png\",\"text\":\"ข้อความภาษาไทย\"}\n",
        )
        .unwrap();

        let ocr_stats = add_ocr(&paths, &ocr_ds).unwrap();
        assert_eq!(ocr_stats.total_indexed, 1);
        let ocr_loaded = load_all_ocr(&paths);
        assert_eq!(ocr_loaded.len(), 1);
        assert_eq!(ocr_loaded[0].text, "ข้อความภาษาไทย");

        for name in ["neg.opus", "nan.aac", "ok.webm"] {
            let p = asr_ds.join(name);
            fs::create_dir_all(p.parent().unwrap()).unwrap();
            fs::write(&p, b"audio").unwrap();
        }
        let manifest = concat!(
            "\u{feff}{\"audio\":\"neg.opus\",\"text\":\"เสียงหนึ่ง\",\"duration_sec\":-3.5,\"lang\":\"   \"}\n",
            "{\"audio\":\"nan.aac\",\"text\":\"เสียงสอง\",\"duration_sec\":\"NaN\",\"lang\":\"\\t\\n\"}\n",
            "{\"audio\":\"ok.webm\",\"text\":\"เสียงสาม\",\"duration_sec\":5.25,\"lang\":\" th \"}\n",
        );
        fs::write(asr_ds.join("train.jsonl"), manifest).unwrap();

        let asr_stats = add_asr(&paths, &asr_ds).unwrap();
        assert_eq!(asr_stats.total_indexed, 3);

        let loaded = load_all_asr(&paths);
        let by_name: HashMap<String, AsrRecord> = loaded
            .into_iter()
            .map(|r| {
                let fname = Path::new(&r.audio)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string();
                (fname, r)
            })
            .collect();

        assert!(by_name["neg.opus"].duration_sec.is_none());
        assert!(by_name["neg.opus"].lang.is_none());

        assert!(by_name["nan.aac"].duration_sec.is_none());
        assert!(by_name["nan.aac"].lang.is_none());

        assert_eq!(by_name["ok.webm"].duration_sec, Some(5.25));
        assert_eq!(by_name["ok.webm"].lang.as_deref(), Some("th"));

        // Direct sanitization checks for NaN, infinities, negative values, and -0.0
        assert!(sanitize_duration(-0.001).is_none());
        assert!(sanitize_duration(f64::NAN).is_none());
        assert!(sanitize_duration(f64::INFINITY).is_none());
        assert!(sanitize_duration(f64::NEG_INFINITY).is_none());
        let zero = sanitize_duration(-0.0).unwrap();
        assert!(zero.is_sign_positive());
        assert_eq!(zero, 0.0);

        // Index reload also strips BOM and sanitizes corrupted persisted values
        fs::write(
            paths.asr.join("corrupted.jsonl"),
            "\u{feff}{\"audio\":\"/tmp/reloaded.aac\",\"text\":\"ทดสอบ\",\"duration_sec\":-9.0,\"lang\":\"  \",\"source\":\"s\",\"split\":\"train\"}\n",
        )
        .unwrap();
        let reloaded = load_all_asr(&paths);
        let entry = reloaded
            .iter()
            .find(|r| r.audio == "/tmp/reloaded.aac")
            .unwrap();
        assert!(entry.duration_sec.is_none());
        assert!(entry.lang.is_none());
    }

    #[test]
    fn test_is_allowed_attachment_ext() {
        for ext in [
            "png", ".png", "PNG", "jpg", "jpeg", "webp", "gif", "pdf", "txt", "md", ".MD", "csv",
            "json", "wav", "mp3", "m4a", "ogg", "flac",
        ] {
            assert!(is_allowed_attachment_ext(ext), "expected allowed: {ext}");
        }
        for ext in [
            "exe", ".exe", "sh", ".sh", "bat", "js", "html", "svg", "zip", "..png", "", "   ",
        ] {
            assert!(
                !is_allowed_attachment_ext(ext),
                "expected disallowed: {ext}"
            );
        }
    }

    #[test]
    fn test_capture_pasted_attachment_png_and_md_and_list() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));
        assert!(list_captured_attachments(&paths).unwrap().is_empty());

        let png_src = tmp.path().join("screen shot (1).PNG");
        let png_bytes: &[u8] = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRfake-png-payload";
        fs::write(&png_src, png_bytes).unwrap();

        let md_src = tmp.path().join("meeting..notes.md");
        let md_bytes = "# สรุปประชุม\n- PanyaForge attachment test\n".as_bytes();
        fs::write(&md_src, md_bytes).unwrap();

        let png_rec =
            capture_pasted_attachment(&paths, &png_src, "chat/session 01", 0).unwrap();
        assert!(png_rec.id.starts_with("att_"));
        assert_eq!(png_rec.sha256.len(), 64);
        assert_eq!(png_rec.extension, "png");
        assert_eq!(png_rec.mime_type, "image/png");
        assert_eq!(png_rec.size_bytes, png_bytes.len() as u64);
        assert_eq!(png_rec.source_session, "chat-session-01");
        assert!(!png_rec.filename.contains(".."));
        assert!(!png_rec.captured_at.is_empty());
        assert_eq!(fs::read(&png_rec.stored_path).unwrap(), png_bytes);

        let md_rec = capture_pasted_attachment(&paths, &md_src, "sess_md", 0).unwrap();
        assert_eq!(md_rec.extension, "md");
        assert_eq!(md_rec.mime_type, "text/markdown");
        assert_eq!(md_rec.size_bytes, md_bytes.len() as u64);
        assert_eq!(md_rec.filename, "meeting.notes.md");
        assert_eq!(md_rec.source_session, "sess_md");
        assert_eq!(fs::read(&md_rec.stored_path).unwrap(), md_bytes);

        let listed = list_captured_attachments(&paths).unwrap();
        assert_eq!(listed, vec![png_rec, md_rec]);
    }

    #[test]
    fn test_capture_pasted_attachment_sha256_deduplication() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));

        let payload = b"\x89PNG\r\n\x1a\n\x00\x00\x00\rIHDRidentical-image-bytes";
        let first_src = tmp.path().join("first.png");
        let dup_src = tmp.path().join("duplicate.png");
        fs::write(&first_src, payload).unwrap();
        fs::write(&dup_src, payload).unwrap();

        let rec1 = capture_pasted_attachment(&paths, &first_src, "sess-1", 0).unwrap();
        let blob_meta_before = fs::symlink_metadata(&rec1.stored_path).unwrap();

        let rec2 = capture_pasted_attachment(&paths, &dup_src, "sess-2", 0).unwrap();
        let blob_meta_after = fs::symlink_metadata(&rec2.stored_path).unwrap();

        assert_eq!(rec1.sha256, rec2.sha256);
        assert_eq!(rec1.stored_path, rec2.stored_path);
        assert_eq!(rec1.id, rec2.id);

        #[cfg(unix)]
        {
            use std::os::unix::fs::MetadataExt;
            assert_eq!(blob_meta_before.ino(), blob_meta_after.ino());
        }
        #[cfg(not(unix))]
        {
            assert_eq!(blob_meta_before.len(), blob_meta_after.len());
        }

        let blob_count = fs::read_dir(paths.root.join("attachments"))
            .unwrap()
            .filter_map(std::result::Result::ok)
            .filter(|entry| entry.file_name() != "index.jsonl")
            .count();
        assert_eq!(blob_count, 1);

        let listed = list_captured_attachments(&paths).unwrap();
        assert_eq!(listed.len(), 1);
        assert_eq!(listed[0].sha256, rec1.sha256);
    }

    #[test]
    fn test_capture_pasted_attachment_rejects_disallowed_extensions() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));

        for name in ["payload.exe", "deploy.sh", "README"] {
            let p = tmp.path().join(name);
            fs::write(&p, b"not allowed").unwrap();
            let err = capture_pasted_attachment(&paths, &p, "sess-bad-ext", 0)
                .unwrap_err()
                .to_string();
            assert!(
                err.contains("disallowed attachment extension"),
                "unexpected error for {name}: {err}"
            );
        }
        assert!(list_captured_attachments(&paths).unwrap().is_empty());
    }

    #[test]
    fn test_capture_pasted_attachment_rejects_oversized_file() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));

        let big_file = tmp.path().join("large.txt");
        fs::write(&big_file, vec![b'a'; 2048]).unwrap();

        let err = capture_pasted_attachment(&paths, &big_file, "sess-big", 1024)
            .unwrap_err()
            .to_string();
        assert!(err.contains("exceeds size limit"), "{err}");

        let ok = capture_pasted_attachment(&paths, &big_file, "sess-big", 2048).unwrap();
        assert_eq!(ok.size_bytes, 2048);
    }

    #[test]
    fn test_capture_pasted_attachment_rejects_symlink_and_non_regular() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));

        let dir_as_file = tmp.path().join("folder.png");
        fs::create_dir_all(&dir_as_file).unwrap();
        let dir_err = capture_pasted_attachment(&paths, &dir_as_file, "sess-dir", 0)
            .unwrap_err()
            .to_string();
        assert!(dir_err.contains("not a regular file"), "{dir_err}");

        #[cfg(unix)]
        {
            let real_file = tmp.path().join("real.png");
            fs::write(&real_file, b"\x89PNG\r\n\x1a\n").unwrap();
            let sym_file = tmp.path().join("link.png");
            std::os::unix::fs::symlink(&real_file, &sym_file).unwrap();

            let sym_err = capture_pasted_attachment(&paths, &sym_file, "sess-sym", 0)
                .unwrap_err()
                .to_string();
            assert!(sym_err.contains("symlink"), "{sym_err}");
        }
    }

    #[test]
    fn test_capture_pasted_attachment_rejects_nul_bytes() {
        let tmp = tempdir().unwrap();
        let paths = StorePaths::from_root(tmp.path().join("store"));

        let bad_path = Path::new("bad\0name.png");
        let path_err = capture_pasted_attachment(&paths, bad_path, "sess-ok", 0)
            .unwrap_err()
            .to_string();
        assert!(path_err.contains("NUL byte"), "{path_err}");

        let good_file = tmp.path().join("good.txt");
        fs::write(&good_file, b"hello").unwrap();
        let sess_err = capture_pasted_attachment(&paths, &good_file, "sess\0evil", 0)
            .unwrap_err()
            .to_string();
        assert!(sess_err.contains("NUL byte"), "{sess_err}");
    }
}
