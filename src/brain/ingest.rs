//! Universal Second Brain Ingestion pipeline.
//!
//! Normalizes AI conversation sessions, explicit memories, OCR/ASR stores, and
//! arbitrary local files (Obsidian vaults, Markdown, source code, plain text,
//! JSON/JSONL, CSV/TSV, and HTML) into `BrainDocument` and `BrainChunk` JSONL stores
//! with content-hash incremental sync, PII/secret redaction, and path hygiene.

use crate::brain::chunker::{
    chunk_document, chunk_memory, DEFAULT_CHUNK_OVERLAP_TOKENS, DEFAULT_CHUNK_TOKENS,
};
use crate::brain::consolidate::{SkillLevel, SkillPlaybook, SkillStatus};
use crate::brain::memory::list_active_memories;
use crate::brain::types::{
    BrainChunk, BrainDocKind, BrainDocument, BrainIngestConfig, BrainIngestReport,
    DeltaIngestResult, MemoryItem,
};
use crate::collect::{
    read_bounded_line, read_jsonl_records, BoundedLineRead, MAX_JSONL_LINE_BYTES,
};
use crate::config::{atomic_write, truncate_chars, verify_within_base, StorePaths};
use crate::media::split_priority;
use crate::redact::{redact_secrets, scrub_pii};
use anyhow::{bail, Context, Result};
use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
use regex::Regex;
use serde::de::DeserializeOwned;
use serde::Deserialize;
use sha2::{Digest, Sha256};
use std::borrow::Cow;
use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::ffi::{OsStr, OsString};
use std::fmt::Write as _;
use std::fs::{self, File};
use std::io::{BufReader, ErrorKind, Read};
use std::path::{Path, PathBuf};
use std::sync::OnceLock;
use std::time::{Instant, SystemTime};
use walkdir::WalkDir;

const BINARY_SNIFF_BYTES: usize = 1024;
const MAX_GIT_PARENT_DEPTH: usize = 5;
const MAX_GIT_HEAD_BYTES: u64 = 4096;
const MAX_WALK_DEPTH: usize = 32;
const NOSEKNOWS_MAX_WALK_DEPTH: usize = 8;
const MAX_WALK_OPEN_FDS: usize = 64;
const MAX_EXCLUDE_FILE_BYTES: u64 = 4 * 1024 * 1024;
const MAX_HARD_TEXT_FILE_BYTES: u64 = 16 * 1024 * 1024;
const MAX_JSONL_STORE_BYTES: u64 = 128 * 1024 * 1024;
pub(crate) const MAX_JSONL_RECORDS: usize = 250_000;
const MAX_DOC_ID_BYTES: usize = 512;
pub(crate) const MAX_DOC_CONTENT_BYTES: usize = 2 * 1024 * 1024;
const MAX_CHUNK_TEXT_BYTES: usize = 256 * 1024;
const MAX_FRONTMATTER_LINES: usize = 256;
const MAX_FRONTMATTER_BYTES: usize = 32 * 1024;
const MAX_FRONTMATTER_LIST_ITEMS: usize = 128;
const MAX_FRONTMATTER_META_KEYS: usize = 64;
const MAX_FRONTMATTER_KEY_BYTES: usize = 128;
const MAX_FRONTMATTER_SCALAR_CHARS: usize = 512;
const MAX_INGEST_JSONL_LINE_BYTES: usize = 64 * 1024;
const MAX_INGEST_JSONL_LINES: usize = 10_000;
const MAX_CSV_ROWS: usize = 5_000;
const MAX_CSV_COLS: usize = 128;
const MAX_CSV_FIELD_BYTES: usize = 8 * 1024;
const MAX_CSV_HEADER_CHARS: usize = 128;
const MAX_CSV_OUTPUT_BYTES: usize = 512 * 1024;
const MAX_HTML_INPUT_BYTES: usize = 512 * 1024;
const MAX_HTML_TITLE_SCAN_BYTES: usize = 32 * 1024;
const MAX_HTML_TAG_CHARS: usize = 4096;
const MAX_HTML_OUTPUT_BYTES: usize = 256 * 1024;
const MAX_SYMBOLS_PER_FILE: usize = 128;
const MAX_TITLE_CHARS: usize = 80;
const MAX_TOOL_SNIPPET_CHARS: usize = 200;
const PREVIEW_SAMPLE_LIMIT: usize = 15;
const SKIPPED_DIRS: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    "dist",
    "build",
    "__pycache__",
    ".venv",
    ".obsidian",
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum CandidateOrigin {
    Session,
    Memory,
    OcrAsr,
    File,
}

#[derive(Debug)]
struct CandidateDoc {
    origin: CandidateOrigin,
    doc: BrainDocument,
    memory_item: Option<MemoryItem>,
}

#[derive(Debug, Default)]
struct ParsedFrontmatter {
    title: Option<String>,
    tags: Vec<String>,
    aliases: Vec<String>,
    projects: Vec<String>,
    related: Vec<String>,
    depends_on: Vec<String>,
    date: Option<String>,
    created_at: Option<String>,
    updated_at: Option<String>,
    metadata: BTreeMap<String, String>,
    has_frontmatter: bool,
    has_obsidian_keys: bool,
    body_offset: usize,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ActiveYamlList {
    Tags,
    Aliases,
    Project,
    Related,
    DependsOn,
    CssClasses,
}

#[derive(Debug)]
enum ReadFileOutcome {
    Text(String),
    SkippedBinary,
    SkippedTooLarge(u64),
    SkippedSymlink,
}

#[derive(Debug, Deserialize)]
struct OcrRow {
    image: String,
    text: String,
    #[serde(default)]
    source: String,
    #[serde(default)]
    split: String,
}

#[derive(Debug, Deserialize)]
struct AsrRow {
    audio: String,
    text: String,
    #[serde(default)]
    duration_sec: Option<f64>,
    #[serde(default)]
    lang: Option<String>,
    #[serde(default)]
    source: String,
    #[serde(default)]
    split: String,
}

struct IngestContext<'a> {
    namespace: &'a str,
    redact_pii: bool,
    now_iso: &'a str,
    excluded_dirs: &'a [PathBuf],
    pii_redactions: &'a mut usize,
    warnings: &'a mut Vec<String>,
}

/// Canonical JSONL path for normalized Second Brain documents.
pub fn documents_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join("documents.jsonl")
}

/// Canonical JSONL path for Second Brain chunks.
pub fn chunks_file(paths: &StorePaths) -> PathBuf {
    paths.brain.join("chunks.jsonl")
}

/// Load all persisted `BrainDocument` records from `<store>/brain/documents.jsonl`.
/// Returns an empty list if the store does not yet exist; malformed, oversized,
/// path-traversal, NUL-corrupted, or duplicate records are skipped/deduplicated.
pub fn load_documents(paths: &StorePaths) -> Result<Vec<BrainDocument>> {
    let raw_docs: Vec<BrainDocument> = load_jsonl_lossy(&documents_file(paths))?;
    let mut out: Vec<BrainDocument> = Vec::with_capacity(raw_docs.len());
    let mut seen_idx: HashMap<String, usize> = HashMap::with_capacity(raw_docs.len());

    for mut doc in raw_docs {
        doc.id = doc.id.trim().to_string();
        if !is_safe_record_id(&doc.id) {
            continue;
        }
        if doc
            .source_path
            .as_deref()
            .is_some_and(|sp| !is_safe_source_path(sp))
        {
            continue;
        }
        doc.title = strip_nul_bytes(doc.title);
        doc.content = strip_nul_bytes(doc.content);
        if doc.content.len() > MAX_DOC_CONTENT_BYTES {
            doc.content = truncate_utf8_bytes(&doc.content, MAX_DOC_CONTENT_BYTES).to_string();
        }
        doc.namespace = strip_nul_bytes(doc.namespace);
        doc.source = strip_nul_bytes(doc.source);

        if let Some(&idx) = seen_idx.get(&doc.id) {
            out[idx] = doc;
        } else {
            let idx = out.len();
            seen_idx.insert(doc.id.clone(), idx);
            out.push(doc);
        }
    }

    Ok(out)
}

/// Load all persisted `BrainChunk` records from `<store>/brain/chunks.jsonl`.
/// Returns an empty list if the store does not yet exist; malformed, oversized,
/// path-traversal, NUL-corrupted, or duplicate records are skipped/deduplicated.
pub fn load_chunks(paths: &StorePaths) -> Result<Vec<BrainChunk>> {
    let raw_chunks: Vec<BrainChunk> = load_jsonl_lossy(&chunks_file(paths))?;
    let mut out: Vec<BrainChunk> = Vec::with_capacity(raw_chunks.len());
    let mut seen_idx: HashMap<String, usize> = HashMap::with_capacity(raw_chunks.len());

    for mut chunk in raw_chunks {
        chunk.id = chunk.id.trim().to_string();
        chunk.doc_id = chunk.doc_id.trim().to_string();
        if !is_safe_record_id(&chunk.id) || !is_safe_record_id(&chunk.doc_id) {
            continue;
        }
        if chunk
            .source_path
            .as_deref()
            .is_some_and(|sp| !is_safe_source_path(sp))
        {
            continue;
        }
        chunk.text = strip_nul_bytes(chunk.text);
        if chunk.text.len() > MAX_CHUNK_TEXT_BYTES {
            chunk.text = truncate_utf8_bytes(&chunk.text, MAX_CHUNK_TEXT_BYTES).to_string();
        }
        chunk.doc_title = strip_nul_bytes(chunk.doc_title);
        chunk.section = strip_nul_bytes(chunk.section);
        chunk.namespace = strip_nul_bytes(chunk.namespace);
        chunk.source = strip_nul_bytes(chunk.source);

        if let Some(&idx) = seen_idx.get(&chunk.id) {
            out[idx] = chunk;
        } else {
            let idx = out.len();
            seen_idx.insert(chunk.id.clone(), idx);
            out.push(chunk);
        }
    }

    Ok(out)
}

/// Incrementally upsert a single [`MemoryItem`] into `documents.jsonl` and
/// `chunks.jsonl` atomically without touching any other corpus documents or chunks.
///
/// The document is stored under the canonical id `memdoc:<item.id>`, and any prior
/// document or chunk(s) for that memory are replaced before atomic persistence.
pub fn sync_memory_to_corpus(paths: &StorePaths, item: &MemoryItem) -> Result<BrainChunk> {
    let memory_id = item.id.trim();
    if !is_safe_record_id(memory_id) {
        bail!("memory id must be non-empty and free of NUL or path traversal");
    }

    paths.ensure_dirs()?;

    let now_iso = Utc::now().to_rfc3339();
    let content = item.content.trim().to_string();
    let title = if item.title.trim().is_empty() {
        first_non_empty_line(&content)
            .map(|l| truncate_chars(&l, MAX_TITLE_CHARS))
            .unwrap_or_else(|| "Memory".to_string())
    } else {
        item.title.trim().to_string()
    };
    let namespace = if item.namespace.trim().is_empty() {
        "default".to_string()
    } else {
        item.namespace.trim().to_string()
    };

    let doc = build_memory_document(item, memory_id, title, content, namespace, &now_iso);
    let doc_id = doc.id.clone();
    let safe_source_path = doc.source_path.clone();

    let mut docs = load_documents(paths)?;
    docs.retain(|existing| !is_same_memory_doc(existing, &doc_id, memory_id));
    docs.push(doc);

    let mut chunks = load_chunks(paths)?;
    chunks.retain(|existing| !is_same_memory_chunk(existing, &doc_id, memory_id));
    let mut chunk = chunk_memory(item);
    chunk.doc_id = doc_id;
    chunk.source_path = safe_source_path;
    chunks.push(chunk.clone());

    save_jsonl_atomic(&documents_file(paths), &docs)?;
    save_jsonl_atomic(&chunks_file(paths), &chunks)?;

    Ok(chunk)
}

/// Remove a forgotten memory (`memdoc:<memory_id>`) from `documents.jsonl` and its
/// chunk(s) from `chunks.jsonl` atomically without touching other corpus records.
///
/// Returns `true` if any document or chunk was removed, or `false` if the memory
/// was not present in the corpus.
pub fn remove_memory_from_corpus(paths: &StorePaths, memory_id: &str) -> Result<bool> {
    let raw_id = memory_id.trim();
    let bare_id = raw_id.strip_prefix("memdoc:").unwrap_or(raw_id);
    if bare_id.is_empty() {
        return Ok(false);
    }
    let doc_id = memory_doc_id(bare_id);

    let mut docs = load_documents(paths)?;
    let docs_before = docs.len();
    docs.retain(|doc| !is_same_memory_doc(doc, &doc_id, bare_id));
    let docs_removed = docs.len() < docs_before;

    let mut chunks = load_chunks(paths)?;
    let chunks_before = chunks.len();
    chunks.retain(|chunk| !is_same_memory_chunk(chunk, &doc_id, bare_id));
    let chunks_removed = chunks.len() < chunks_before;

    if !docs_removed && !chunks_removed {
        return Ok(false);
    }

    paths.ensure_dirs()?;
    if docs_removed {
        save_jsonl_atomic(&documents_file(paths), &docs)?;
    }
    if chunks_removed {
        save_jsonl_atomic(&chunks_file(paths), &chunks)?;
    }

    Ok(true)
}

fn memory_doc_id(memory_id: &str) -> String {
    format!("memdoc:{memory_id}")
}

fn is_same_memory_doc(doc: &BrainDocument, doc_id: &str, memory_id: &str) -> bool {
    doc.id == doc_id || (doc.kind == BrainDocKind::Memory && doc.id == memory_id)
}

fn is_same_memory_chunk(chunk: &BrainChunk, doc_id: &str, memory_id: &str) -> bool {
    chunk.doc_id == doc_id || (chunk.kind == BrainDocKind::Memory && chunk.doc_id == memory_id)
}

fn skill_doc_id(skill_id: &str) -> String {
    format!("skilldoc:{skill_id}")
}

fn skill_chunk_id(skill_id: &str) -> String {
    format!("skillchunk:{skill_id}")
}

fn skill_source_id(skill_id: &str) -> String {
    format!("skill:{skill_id}")
}

fn is_same_skill_doc(doc: &BrainDocument, doc_id: &str, source: &str) -> bool {
    doc.id == doc_id || doc.source == source
}

fn is_same_skill_chunk(chunk: &BrainChunk, chunk_id: &str, doc_id: &str, source: &str) -> bool {
    chunk.id == chunk_id || chunk.doc_id == doc_id || chunk.source == source
}

/// Incrementally upsert a [`SkillPlaybook`] into `documents.jsonl`, `chunks.jsonl`, and
/// the Hybrid RAG indexes (`skilldoc:<id>` / `skillchunk:<id>`), or remove it if
/// `Lv0Quarantined` / `Quarantined`.
pub fn sync_skill_to_corpus(
    paths: &StorePaths,
    skill: &SkillPlaybook,
) -> Result<Option<BrainChunk>> {
    let skill_id = skill.id.trim();
    if !is_safe_record_id(skill_id) {
        bail!("skill id must be non-empty and free of NUL or path traversal");
    }

    if skill.level == SkillLevel::Lv0Quarantined || skill.status == SkillStatus::Quarantined {
        let _ = remove_skill_from_corpus(paths, skill_id)?;
        return Ok(None);
    }

    paths.ensure_dirs()?;

    let now_iso = Utc::now().to_rfc3339();
    let doc_id = skill_doc_id(skill_id);
    let chunk_id = skill_chunk_id(skill_id);
    let source = skill_source_id(skill_id);
    let namespace = if skill.scope.trim().is_empty() {
        "default".to_string()
    } else {
        skill.scope.trim().to_string()
    };

    let raw_title = if skill.title.trim().is_empty() {
        format!("Skill {skill_id}")
    } else {
        redact_secrets(skill.title.trim()).0
    };
    let doc_title = if skill.level == SkillLevel::Lv1Draft
        && !raw_title.to_ascii_lowercase().starts_with("[unverified]")
    {
        truncate_chars(&format!("[unverified] {raw_title}"), MAX_TITLE_CHARS + 16)
    } else {
        truncate_chars(&raw_title, MAX_TITLE_CHARS + 16)
    };

    let mut body = String::new();
    if skill.level == SkillLevel::Lv1Draft {
        body.push_str("[unverified] ");
    }
    body.push_str(&raw_title);
    if !skill.preconditions.is_empty() {
        body.push_str("\nPreconditions: ");
        let pre: Vec<String> = skill
            .preconditions
            .iter()
            .map(|s| redact_secrets(s.trim()).0)
            .filter(|s| !s.is_empty())
            .collect();
        body.push_str(&pre.join("; "));
    }
    if !skill.steps.is_empty() {
        body.push_str("\nSteps:\n");
        for (idx, step) in skill.steps.iter().enumerate() {
            let clean = redact_secrets(step.trim()).0;
            if !clean.is_empty() {
                let _ = writeln!(body, "{}. {clean}", idx + 1);
            }
        }
    }
    if !skill.pitfalls.is_empty() {
        body.push_str("Pitfalls:\n");
        for pitfall in &skill.pitfalls {
            let clean = redact_secrets(pitfall.trim()).0;
            if !clean.is_empty() {
                let _ = writeln!(body, "- {clean}");
            }
        }
    }
    if !skill.verification_checks.is_empty() {
        body.push_str("Verification:\n");
        for chk in &skill.verification_checks {
            let clean = redact_secrets(chk.trim()).0;
            if !clean.is_empty() {
                let _ = writeln!(body, "- {clean}");
            }
        }
    }
    if !skill.proof_refs.is_empty() {
        body.push_str("Proofs:\n");
        for proof in &skill.proof_refs {
            let uri = redact_secrets(&proof.timestamped_uri()).0;
            let cap = redact_secrets(proof.caption.trim()).0;
            if cap.is_empty() {
                let _ = writeln!(body, "- {uri}");
            } else {
                let _ = writeln!(body, "- {uri} ({cap})");
            }
        }
    }

    let content = truncate_utf8_bytes(body.trim(), MAX_DOC_CONTENT_BYTES).to_string();
    let chunk_text = truncate_utf8_bytes(&content, MAX_CHUNK_TEXT_BYTES).to_string();

    let mut raw_tags = Vec::with_capacity(skill.trigger_keywords.len() + 4);
    raw_tags.push("skill".to_string());
    raw_tags.push(format!("skill_level:{}", skill.level.as_str()));
    raw_tags.push(format!("skill_provenance:{}", skill.provenance.as_str()));
    raw_tags.push(format!("skill_status:{}", skill.status.as_str()));
    for kw in &skill.trigger_keywords {
        let clean = redact_secrets(kw.trim()).0;
        if !clean.is_empty() {
            raw_tags.push(clean);
        }
    }
    let tags = dedup_sorted_strings(raw_tags);

    let updated_at = if skill.updated_at.trim().is_empty() {
        now_iso.clone()
    } else {
        skill.updated_at.trim().to_string()
    };

    let mut metadata = BTreeMap::new();
    metadata.insert("skill_id".to_string(), skill_id.to_string());
    metadata.insert("skill_level".to_string(), skill.level.as_str().to_string());
    metadata.insert(
        "skill_provenance".to_string(),
        skill.provenance.as_str().to_string(),
    );
    metadata.insert("skill_status".to_string(), skill.status.as_str().to_string());
    metadata.insert("domain_lobe".to_string(), skill.domain_lobe.min(4).to_string());

    let mut doc = BrainDocument {
        id: doc_id.clone(),
        title: doc_title.clone(),
        content,
        kind: BrainDocKind::Markdown,
        namespace: namespace.clone(),
        source: source.clone(),
        source_path: None,
        tags: tags.clone(),
        wikilinks: Vec::new(),
        symbols: Vec::new(),
        created_at: updated_at.clone(),
        updated_at,
        content_hash: String::new(),
        metadata,
    };
    doc.content_hash = compute_doc_content_hash(&doc);

    let char_end = chunk_text.chars().count();
    let token_estimate = (char_end / 4).max(1);
    let chunk = BrainChunk {
        id: chunk_id.clone(),
        doc_id: doc_id.clone(),
        doc_title,
        kind: BrainDocKind::Markdown,
        namespace,
        source: source.clone(),
        source_path: None,
        section: "skill".to_string(),
        chunk_index: 0,
        total_chunks: 1,
        content_hash: sha256_hex(&chunk_text),
        text: chunk_text,
        token_estimate,
        char_start: 0,
        char_end,
        tags,
        created_at: doc.created_at.clone(),
    };

    let mut docs = load_documents(paths)?;
    docs.retain(|existing| !is_same_skill_doc(existing, &doc_id, &source));
    docs.push(doc);

    let mut chunks = load_chunks(paths)?;
    chunks.retain(|existing| !is_same_skill_chunk(existing, &chunk_id, &doc_id, &source));
    chunks.push(chunk.clone());

    save_jsonl_atomic(&documents_file(paths), &docs)?;
    save_jsonl_atomic(&chunks_file(paths), &chunks)?;
    crate::rag::upsert_chunks_into_indexes(paths, std::slice::from_ref(&chunk))?;

    Ok(Some(chunk))
}

/// Remove a skill (`skilldoc:<id>` / `skillchunk:<id>`) from `documents.jsonl`,
/// `chunks.jsonl`, and persisted RAG indexes atomically.
pub fn remove_skill_from_corpus(paths: &StorePaths, skill_id: &str) -> Result<bool> {
    let raw_id = skill_id.trim();
    let bare_id = raw_id
        .strip_prefix("skilldoc:")
        .or_else(|| raw_id.strip_prefix("skill:"))
        .unwrap_or(raw_id);
    if bare_id.is_empty() {
        return Ok(false);
    }

    let doc_id = skill_doc_id(bare_id);
    let chunk_id = skill_chunk_id(bare_id);
    let source = skill_source_id(bare_id);

    let mut docs = load_documents(paths)?;
    let docs_before = docs.len();
    docs.retain(|doc| !is_same_skill_doc(doc, &doc_id, &source));
    let docs_removed = docs.len() < docs_before;

    let mut chunks = load_chunks(paths)?;
    let chunks_before = chunks.len();
    chunks.retain(|chunk| !is_same_skill_chunk(chunk, &chunk_id, &doc_id, &source));
    let chunks_removed = chunks.len() < chunks_before;

    if docs_removed || chunks_removed {
        paths.ensure_dirs()?;
        if docs_removed {
            save_jsonl_atomic(&documents_file(paths), &docs)?;
        }
        if chunks_removed {
            save_jsonl_atomic(&chunks_file(paths), &chunks)?;
        }
    }

    let index_removed = crate::rag::remove_chunk_from_indexes(paths, &chunk_id)?;

    Ok(docs_removed || chunks_removed || index_removed)
}

/// Remove previously-ingested local-file `BrainDocument`s (and their corresponding
/// `BrainChunk`s) whose `source_path` no longer exists on disk.
///
/// Non-file sources (sessions, explicit memories, OCR notes, ASR transcripts) are never pruned.
/// Returns the number of pruned documents.
pub fn prune_missing_file_docs(paths: &StorePaths) -> Result<usize> {
    let existing_docs = load_documents(paths)?;
    if existing_docs.is_empty() {
        return Ok(0);
    }

    let mut kept_docs = Vec::with_capacity(existing_docs.len());
    let mut removed_ids = BTreeSet::new();

    for doc in existing_docs {
        let missing = is_local_file_doc(&doc)
            && doc
                .source_path
                .as_deref()
                .map(str::trim)
                .filter(|s| !s.is_empty() && is_safe_source_path(s))
                .is_some_and(|p| !Path::new(p).exists());

        if missing {
            removed_ids.insert(doc.id);
        } else {
            kept_docs.push(doc);
        }
    }

    if removed_ids.is_empty() {
        return Ok(0);
    }

    paths.ensure_dirs()?;
    let existing_chunks = load_chunks(paths)?;
    let kept_chunks: Vec<BrainChunk> = existing_chunks
        .into_iter()
        .filter(|chunk| !removed_ids.contains(&chunk.doc_id))
        .collect();

    save_jsonl_atomic(&documents_file(paths), &kept_docs)?;
    save_jsonl_atomic(&chunks_file(paths), &kept_chunks)?;

    Ok(removed_ids.len())
}

fn is_local_file_doc(doc: &BrainDocument) -> bool {
    matches!(
        doc.kind,
        BrainDocKind::Markdown
            | BrainDocKind::ObsidianNote
            | BrainDocKind::CodeFile
            | BrainDocKind::PlainText
            | BrainDocKind::JsonData
            | BrainDocKind::HtmlPage
    ) && doc.source.starts_with("file:")
}

/// Ingest a single local file or directory path into the Second Brain while preserving
/// all previously ingested documents and chunks.
pub fn ingest_single_path(
    paths: &StorePaths,
    path: &Path,
    namespace: &str,
    redact_pii: bool,
) -> Result<BrainIngestReport> {
    if path_contains_nul(path) {
        bail!("refusing to ingest path containing NUL byte");
    }
    let meta = fs::symlink_metadata(path)
        .with_context(|| format!("path does not exist or cannot be read: {}", path.display()))?;
    if meta.file_type().is_symlink() {
        bail!("refusing to ingest symlink path: {}", path.display());
    }

    let cfg = BrainIngestConfig {
        namespace: normalize_namespace(namespace),
        include_sessions: false,
        include_memories: false,
        include_ocr_asr: false,
        paths: vec![path.to_string_lossy().to_string()],
        redact_pii,
        ..BrainIngestConfig::default()
    };
    ingest_brain(paths, &cfg)
}

/// Incrementally ingests `changed_paths` and removes `removed_paths` from
/// `brain/documents.jsonl` and `brain/chunks.jsonl`, returning the exact delta
/// (`changed_doc_ids`, `removed_doc_ids`, `removed_chunk_ids`, `added_chunks`)
/// required for incremental BM25/Vector RAG and Knowledge Graph patching.
pub fn ingest_delta_paths(
    paths: &StorePaths,
    changed_paths: &[PathBuf],
    removed_paths: &[PathBuf],
    namespace: &str,
    redact_pii: bool,
) -> Result<DeltaIngestResult> {
    paths.ensure_dirs()?;

    let target_namespace = normalize_namespace(namespace);
    let now_iso = Utc::now().to_rfc3339();
    let existing_docs = load_documents(paths)?;
    let existing_chunks = load_chunks(paths)?;

    let mut doc_map: BTreeMap<String, BrainDocument> = existing_docs
        .into_iter()
        .map(|doc| (doc.id.clone(), doc))
        .collect();
    let mut chunk_map: HashMap<String, Vec<BrainChunk>> = HashMap::new();
    for chunk in existing_chunks {
        chunk_map
            .entry(chunk.doc_id.clone())
            .or_default()
            .push(chunk);
    }

    let removed_targets = build_removed_path_targets(removed_paths);
    let excluded_folders = crate::brain::exclude::list_excluded_folders(paths).unwrap_or_default();
    let brain_guard = brain_store_guard_dirs(paths);

    let mut changed_doc_ids: Vec<String> = Vec::new();
    let mut changed_doc_id_set: BTreeSet<String> = BTreeSet::new();
    let mut removed_doc_ids: Vec<String> = Vec::new();
    let mut removed_chunk_ids: Vec<String> = Vec::new();
    let mut removed_chunk_id_set: BTreeSet<String> = BTreeSet::new();
    let mut added_chunks: Vec<BrainChunk> = Vec::new();
    let mut docs_updated = 0usize;
    let mut docs_removed = 0usize;

    if !removed_targets.is_empty() || !excluded_folders.is_empty() {
        let to_remove: Vec<String> = doc_map
            .values()
            .filter(|doc| doc_matches_delta_removal(doc, &removed_targets, &excluded_folders))
            .map(|doc| doc.id.clone())
            .collect();

        for doc_id in to_remove {
            if doc_map.remove(&doc_id).is_some() {
                removed_doc_ids.push(doc_id.clone());
                docs_removed += 1;
            }
            if let Some(old_chunks) = chunk_map.remove(&doc_id) {
                for old_chunk in old_chunks {
                    if removed_chunk_id_set.insert(old_chunk.id.clone()) {
                        removed_chunk_ids.push(old_chunk.id);
                    }
                }
            }
        }
    }

    let max_file_bytes = BrainIngestConfig::default().max_file_bytes;
    let mut pii_redactions = 0usize;
    let mut warnings: Vec<String> = Vec::new();
    let mut ctx = IngestContext {
        namespace: &target_namespace,
        redact_pii,
        now_iso: &now_iso,
        excluded_dirs: &[],
        pii_redactions: &mut pii_redactions,
        warnings: &mut warnings,
    };

    for path in changed_paths {
        if path.as_os_str().is_empty() || path_contains_nul(path) {
            continue;
        }
        if crate::brain::exclude::is_path_excluded_against(&excluded_folders, path) {
            continue;
        }
        let Ok(meta) = fs::symlink_metadata(path) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_file() {
            continue;
        }
        let Ok(canon_file) = fs::canonicalize(path) else {
            continue;
        };
        if crate::brain::exclude::is_path_excluded_against(&excluded_folders, &canon_file)
            || is_path_excluded_exact(&canon_file, &brain_guard)
        {
            continue;
        }

        let in_obsidian = canon_file
            .parent()
            .is_some_and(|p| p.join(".obsidian").is_dir());
        let git_context = canon_file.parent().and_then(detect_git_repo_context);
        let scope = LocalIngestScope {
            root_dir: None,
            is_obsidian_vault: in_obsidian,
            git_context: git_context.as_ref(),
            max_file_bytes,
            warn_unsupported: false,
        };

        let Some(mut doc) = ingest_local_file(&canon_file, &scope, &mut ctx) else {
            continue;
        };
        doc.content_hash = compute_doc_content_hash(&doc);
        let doc_id = doc.id.clone();

        let is_unchanged = doc_map
            .get(&doc_id)
            .is_some_and(|prev| prev.content_hash == doc.content_hash)
            && chunk_map.contains_key(&doc_id);
        if is_unchanged {
            continue;
        }

        if let Some(old_chunks) = chunk_map.remove(&doc_id) {
            for old_chunk in old_chunks {
                if removed_chunk_id_set.insert(old_chunk.id.clone()) {
                    removed_chunk_ids.push(old_chunk.id);
                }
            }
        }

        if let Some(pos) = removed_doc_ids.iter().position(|id| id == &doc_id) {
            removed_doc_ids.remove(pos);
            docs_removed = docs_removed.saturating_sub(1);
        }

        let new_chunks = chunk_document(&doc, DEFAULT_CHUNK_TOKENS, DEFAULT_CHUNK_OVERLAP_TOKENS);
        doc_map.insert(doc_id.clone(), doc);
        added_chunks.extend(new_chunks.iter().cloned());
        chunk_map.insert(doc_id.clone(), new_chunks);
        if changed_doc_id_set.insert(doc_id.clone()) {
            changed_doc_ids.push(doc_id);
        }
        docs_updated += 1;
    }

    if docs_updated > 0 || docs_removed > 0 {
        let final_docs: Vec<BrainDocument> = doc_map.values().cloned().collect();
        let mut final_chunks: Vec<BrainChunk> = Vec::new();
        for doc in &final_docs {
            if let Some(chunks) = chunk_map.get(&doc.id) {
                final_chunks.extend(chunks.iter().cloned());
            }
        }
        save_jsonl_atomic(&documents_file(paths), &final_docs)?;
        save_jsonl_atomic(&chunks_file(paths), &final_chunks)?;
    }

    Ok(DeltaIngestResult {
        changed_doc_ids,
        removed_doc_ids,
        removed_chunk_ids,
        added_chunks,
        docs_updated,
        docs_removed,
    })
}

fn canonicalize_best_effort(path: &Path) -> Option<PathBuf> {
    if path.as_os_str().is_empty() || path_contains_nul(path) {
        return None;
    }
    if let Ok(canon) = fs::canonicalize(path) {
        return Some(canon);
    }
    let mut tail: Vec<OsString> = Vec::new();
    let mut cur = path;
    while let Some(name) = cur.file_name() {
        tail.push(name.to_os_string());
        let parent = cur.parent()?;
        let ancestor = if parent.as_os_str().is_empty() {
            Path::new(".")
        } else {
            parent
        };
        if let Ok(mut canon_parent) = fs::canonicalize(ancestor) {
            for part in tail.into_iter().rev() {
                canon_parent.push(part);
            }
            return Some(canon_parent);
        }
        if parent.as_os_str().is_empty() {
            return None;
        }
        cur = parent;
    }
    None
}

fn build_removed_path_targets(removed_paths: &[PathBuf]) -> Vec<PathBuf> {
    let mut seen = BTreeSet::new();
    let mut targets = Vec::new();
    for path in removed_paths {
        if path.as_os_str().is_empty() || path_contains_nul(path) {
            continue;
        }
        if seen.insert(path.clone()) {
            targets.push(path.clone());
        }
        if let Some(canon) = canonicalize_best_effort(path) {
            if !canon.as_os_str().is_empty() && seen.insert(canon.clone()) {
                targets.push(canon);
            }
        }
    }
    targets
}

fn doc_matches_delta_removal(
    doc: &BrainDocument,
    removed_targets: &[PathBuf],
    excluded_folders: &[String],
) -> bool {
    if doc.kind == BrainDocKind::Memory && doc.id.starts_with("memdoc:") {
        return false;
    }
    let Some(raw_sp) = doc
        .source_path
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    else {
        return false;
    };
    let sp_path = Path::new(raw_sp);
    let sp_canon = canonicalize_best_effort(sp_path);

    let matches_removed = removed_targets.iter().any(|target| {
        sp_path == target.as_path()
            || sp_path.starts_with(target)
            || sp_canon
                .as_deref()
                .is_some_and(|c| c == target.as_path() || c.starts_with(target))
    });
    if matches_removed {
        return true;
    }

    !excluded_folders.is_empty()
        && (crate::brain::exclude::is_path_excluded_against(excluded_folders, sp_path)
            || sp_canon.as_deref().is_some_and(|c| {
                crate::brain::exclude::is_path_excluded_against(excluded_folders, c)
            }))
}

struct NoseKnowsNoteCtx<'a> {
    notes_root: &'a Path,
    is_obsidian_vault: bool,
    redact_pii: bool,
    max_file_bytes: u64,
    now_iso: &'a str,
}

/// Ingest a NoseKnows plain-Markdown notes directory (`<noseknows_home>/brain/notes`,
/// or `noseknows_home` directly when it already contains `.md` files and no
/// `brain/notes` subdirectory) into `documents.jsonl` and `chunks.jsonl`.
///
/// Maps each note's first-level subdirectory under `notes/` (or `scopes/<scope>/`)
/// to `doc.namespace` (root `notes/*.md` files map to `"default"`), parses NoseKnows
/// frontmatter (`kind`/`type`, `source`, `said`/`quote` preserved as `metadata["quote"]`,
/// `replaces`/`supersedes`, `scope`), optionally redacts secrets/PII, respects
/// `exclude.json`, and merges incrementally by content hash.
pub fn ingest_noseknows_notes_dir(
    paths: &StorePaths,
    noseknows_home: &Path,
    redact_pii: bool,
) -> Result<BrainIngestReport> {
    let started = Instant::now();
    let notes_root = resolve_noseknows_notes_root(noseknows_home)?;

    paths.ensure_dirs()?;

    let now_iso = Utc::now().to_rfc3339();
    let mut report = BrainIngestReport::default();
    let excluded_dirs = load_excluded_dirs(paths, &mut report.warnings);
    let brain_guard = brain_store_guard_dirs(paths);

    let existing_docs = load_documents(paths)?;
    let existing_chunks = load_chunks(paths)?;

    let mut doc_map: BTreeMap<String, BrainDocument> = existing_docs
        .into_iter()
        .map(|doc| (doc.id.clone(), doc))
        .collect();
    let mut chunk_map: HashMap<String, Vec<BrainChunk>> = HashMap::new();
    for chunk in existing_chunks {
        chunk_map
            .entry(chunk.doc_id.clone())
            .or_default()
            .push(chunk);
    }

    if !is_path_excluded(&notes_root, &excluded_dirs)
        && !is_path_excluded(&notes_root, &brain_guard)
    {
        let note_ctx = NoseKnowsNoteCtx {
            notes_root: &notes_root,
            is_obsidian_vault: notes_root.join(".obsidian").is_dir(),
            redact_pii,
            max_file_bytes: BrainIngestConfig::default().max_file_bytes,
            now_iso: &now_iso,
        };

        let excluded_ref = &excluded_dirs;
        let brain_guard_ref = &brain_guard;
        let walker = WalkDir::new(&notes_root)
            .follow_links(false)
            .max_depth(NOSEKNOWS_MAX_WALK_DEPTH)
            .max_open(MAX_WALK_OPEN_FDS)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(move |entry| {
                if entry.depth() == 0 {
                    return true;
                }
                if is_hidden_file(entry.path()) {
                    return false;
                }
                if entry.file_type().is_dir() && is_skipped_dir(entry.file_name()) {
                    return false;
                }
                !is_path_excluded_exact(entry.path(), excluded_ref)
                    && !is_path_excluded_exact(entry.path(), brain_guard_ref)
            });

        let mut depth_warned = false;
        for entry_res in walker {
            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    if let Some(err_path) = err.path() {
                        let detail = err
                            .io_error()
                            .map_or_else(|| err.to_string(), ToString::to_string);
                        report.warnings.push(format!(
                            "unreadable: {}: {detail} (walk error)",
                            err_path.display()
                        ));
                        report.record_unreadable_path(err_path.to_string_lossy());
                    } else {
                        report.warnings.push(format!("walk error: {err}"));
                    }
                    continue;
                }
            };

            if entry.depth() == 0 {
                continue;
            }

            if entry.path_is_symlink() {
                report.warnings.push(format!(
                    "skipped symlink in NoseKnows notes: {}",
                    entry.path().display()
                ));
                continue;
            }

            if entry.file_type().is_dir() {
                if entry.depth() >= NOSEKNOWS_MAX_WALK_DEPTH && !depth_warned {
                    report.warnings.push(format!(
                        "skipped directories exceeding max walk depth ({NOSEKNOWS_MAX_WALK_DEPTH}) under {}",
                        notes_root.display()
                    ));
                    depth_warned = true;
                }
                continue;
            }

            if !entry.file_type().is_file() || !is_markdown_ext(entry.path()) {
                continue;
            }

            let verified = match verify_within_base(&notes_root, entry.path()) {
                Ok(p) => p,
                Err(_) => {
                    report.warnings.push(format!(
                        "skipped path escaping NoseKnows notes root: {}",
                        entry.path().display()
                    ));
                    continue;
                }
            };

            if is_path_excluded_exact(&verified, &excluded_dirs)
                || is_path_excluded_exact(&verified, &brain_guard)
            {
                continue;
            }

            let Some((mut doc, redactions)) =
                ingest_noseknows_note_file(&verified, &note_ctx, &mut report)
            else {
                continue;
            };

            doc.content_hash = compute_doc_content_hash(&doc);
            let doc_id = doc.id.clone();

            let existing = doc_map.get(&doc_id);
            let is_unchanged = existing
                .is_some_and(|prev| prev.content_hash == doc.content_hash)
                && chunk_map.contains_key(&doc_id);

            if is_unchanged {
                report.documents_skipped_unchanged += 1;
                continue;
            }

            report.pii_redactions += redactions;
            if existing.is_some() {
                report.documents_updated += 1;
            } else {
                report.documents_added += 1;
            }
            report.files_ingested += 1;

            let chunks = chunk_document(&doc, DEFAULT_CHUNK_TOKENS, DEFAULT_CHUNK_OVERLAP_TOKENS);
            doc_map.insert(doc_id.clone(), doc);
            chunk_map.insert(doc_id, chunks);
        }
    }

    let final_docs: Vec<BrainDocument> = doc_map.values().cloned().collect();
    let mut final_chunks: Vec<BrainChunk> = Vec::new();
    for doc in &final_docs {
        if let Some(chunks) = chunk_map.get(&doc.id) {
            final_chunks.extend(chunks.iter().cloned());
        }
    }

    save_jsonl_atomic(&documents_file(paths), &final_docs)?;
    save_jsonl_atomic(&chunks_file(paths), &final_chunks)?;

    report.documents_total = final_docs.len();
    report.chunks_total = final_chunks.len();
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(report)
}

fn resolve_noseknows_notes_root(noseknows_home: &Path) -> Result<PathBuf> {
    if path_contains_nul(noseknows_home) {
        bail!("refusing to ingest NoseKnows path containing NUL byte");
    }
    let home_meta = fs::symlink_metadata(noseknows_home).with_context(|| {
        format!(
            "NoseKnows path does not exist or cannot be read: {}",
            noseknows_home.display()
        )
    })?;
    if home_meta.file_type().is_symlink() {
        bail!(
            "refusing to ingest symlink NoseKnows path: {}",
            noseknows_home.display()
        );
    }
    if !home_meta.is_dir() {
        bail!(
            "NoseKnows path is not a directory: {}",
            noseknows_home.display()
        );
    }

    let canon_home = fs::canonicalize(noseknows_home).with_context(|| {
        format!(
            "failed to canonicalize NoseKnows path: {}",
            noseknows_home.display()
        )
    })?;

    let brain_dir = canon_home.join("brain");
    let notes_subdir = brain_dir.join("notes");
    match fs::symlink_metadata(&brain_dir) {
        Ok(brain_meta) => {
            if brain_meta.file_type().is_symlink() {
                bail!(
                    "refusing to follow symlink brain directory: {}",
                    brain_dir.display()
                );
            }
            if brain_meta.is_dir() {
                match fs::symlink_metadata(&notes_subdir) {
                    Ok(notes_meta) => {
                        if notes_meta.file_type().is_symlink() {
                            bail!(
                                "refusing to follow symlink notes directory: {}",
                                notes_subdir.display()
                            );
                        }
                        if !notes_meta.is_dir() {
                            bail!(
                                "NoseKnows notes path is not a directory: {}",
                                notes_subdir.display()
                            );
                        }
                        return verify_within_base(&canon_home, &notes_subdir).with_context(|| {
                            format!(
                                "NoseKnows notes directory escapes base: {}",
                                notes_subdir.display()
                            )
                        });
                    }
                    Err(err) if err.kind() == ErrorKind::NotFound => {}
                    Err(err) => {
                        return Err(err).with_context(|| {
                            format!(
                                "failed to stat NoseKnows notes directory: {}",
                                notes_subdir.display()
                            )
                        });
                    }
                }
            }
        }
        Err(err) if err.kind() == ErrorKind::NotFound => {}
        Err(err) => {
            return Err(err).with_context(|| {
                format!(
                    "failed to stat NoseKnows brain directory: {}",
                    brain_dir.display()
                )
            });
        }
    }

    if dir_contains_markdown_files(&canon_home, NOSEKNOWS_MAX_WALK_DEPTH) {
        return Ok(canon_home);
    }

    bail!(
        "NoseKnows notes directory not found at {} and no .md files found in {}",
        notes_subdir.display(),
        canon_home.display()
    )
}

fn dir_contains_markdown_files(root: &Path, max_depth: usize) -> bool {
    let walker = WalkDir::new(root)
        .follow_links(false)
        .max_depth(max_depth)
        .max_open(MAX_WALK_OPEN_FDS)
        .into_iter()
        .filter_entry(|entry| {
            entry.depth() == 0
                || (!entry.path_is_symlink()
                    && !is_hidden_file(entry.path())
                    && !(entry.file_type().is_dir() && is_skipped_dir(entry.file_name())))
        });

    for entry in walker.flatten() {
        if entry.depth() > 0
            && !entry.path_is_symlink()
            && entry.file_type().is_file()
            && is_markdown_ext(entry.path())
            && verify_within_base(root, entry.path()).is_ok()
        {
            return true;
        }
    }
    false
}

fn is_markdown_ext(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|e| e.eq_ignore_ascii_case("md"))
}

fn noseknows_namespace_for_rel_path(rel_path: &Path) -> String {
    let components: Vec<&str> = rel_path
        .components()
        .filter_map(|c| match c {
            std::path::Component::Normal(s) => s.to_str().map(str::trim),
            _ => None,
        })
        .filter(|s| !s.is_empty())
        .collect();

    if components.len() <= 1 {
        return "default".to_string();
    }

    // Support both `<notes>/<scope>/<note>.md` and NoseKnows's `<notes>/scopes/<scope>/<note>.md`.
    let raw_scope = if components.len() >= 3 && components[0].eq_ignore_ascii_case("scopes") {
        components[1]
    } else {
        components[0]
    };
    normalize_namespace(&strip_nul_bytes(raw_scope.to_string()))
}

fn trimmed_meta<'a>(map: &'a BTreeMap<String, String>, key: &str) -> Option<&'a str> {
    map.get(key)
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
}

fn ingest_noseknows_note_file(
    file_path: &Path,
    ctx: &NoseKnowsNoteCtx<'_>,
    report: &mut BrainIngestReport,
) -> Option<(BrainDocument, usize)> {
    let meta = match fs::symlink_metadata(file_path) {
        Ok(m) => m,
        Err(err) => {
            report.warnings.push(format!(
                "unreadable: {}: failed to stat: {err}",
                file_path.display()
            ));
            report.record_unreadable_path(file_path.to_string_lossy());
            return None;
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }

    let raw_text = match read_text_file_safe(file_path, ctx.max_file_bytes) {
        Ok(ReadFileOutcome::Text(text)) => text,
        Ok(ReadFileOutcome::SkippedBinary) => {
            report
                .warnings
                .push(format!("skipped binary file: {}", file_path.display()));
            return None;
        }
        Ok(ReadFileOutcome::SkippedTooLarge(len)) => {
            report.warnings.push(format!(
                "skipped oversized file ({len} bytes > {}): {}",
                ctx.max_file_bytes,
                file_path.display()
            ));
            return None;
        }
        Ok(ReadFileOutcome::SkippedSymlink) => {
            report
                .warnings
                .push(format!("skipped symlink file: {}", file_path.display()));
            return None;
        }
        Err(err) => {
            report.warnings.push(format!(
                "unreadable: {}: failed to read: {err}",
                file_path.display()
            ));
            report.record_unreadable_path(file_path.to_string_lossy());
            return None;
        }
    };

    if raw_text.trim().is_empty() {
        return None;
    }

    let rel_path = file_path.strip_prefix(ctx.notes_root).ok()?;
    let namespace = noseknows_namespace_for_rel_path(rel_path);
    let rel_display = rel_path.to_string_lossy().replace('\\', "/");
    let file_stem = file_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "note".to_string());

    let fm = parse_markdown_frontmatter(&raw_text);
    let body = raw_text[fm.body_offset..].trim();
    if body.is_empty() {
        return None;
    }

    let mut redactions = 0usize;
    let (content, content_red) = maybe_redact(body, ctx.redact_pii);
    redactions += content_red;
    if content.trim().is_empty() {
        return None;
    }

    let raw_title = fm
        .title
        .or_else(|| extract_markdown_h1(body))
        .unwrap_or_else(|| file_stem.clone());
    let (title, title_red) = maybe_redact(raw_title.trim(), ctx.redact_pii);
    redactions += title_red;

    let wikilinks = extract_wikilinks(&content);
    let mut tags = fm.tags;
    tags.extend(extract_hashtags(&content));
    let has_md_tags = !tags.is_empty();
    tags.push("noseknows".to_string());

    let mut metadata = BTreeMap::new();
    metadata.insert("relative_path".to_string(), rel_display);
    metadata.insert("extension".to_string(), "md".to_string());
    metadata.insert("noseknows_scope".to_string(), namespace.clone());

    let mut redacted_fm: BTreeMap<String, String> = BTreeMap::new();
    for (k, v) in fm.metadata {
        let (red_v, n) = maybe_redact(&v, ctx.redact_pii);
        redactions += n;
        metadata.insert(format!("fm_{k}"), red_v.clone());
        redacted_fm.insert(k, red_v);
    }

    if let Some(quote) =
        trimmed_meta(&redacted_fm, "said").or_else(|| trimmed_meta(&redacted_fm, "quote"))
    {
        metadata.insert("quote".to_string(), quote.to_string());
    }

    if let Some(note_kind) =
        trimmed_meta(&redacted_fm, "kind").or_else(|| trimmed_meta(&redacted_fm, "type"))
    {
        let norm_kind = note_kind.to_lowercase();
        metadata.insert("kind".to_string(), norm_kind.clone());
        metadata.insert("noseknows_kind".to_string(), norm_kind.clone());
        tags.push(norm_kind);
    }

    if let Some(fm_source) = trimmed_meta(&redacted_fm, "source") {
        metadata.insert("source".to_string(), fm_source.to_string());
    }

    if let Some(raw_replaces) =
        trimmed_meta(&redacted_fm, "replaces").or_else(|| trimmed_meta(&redacted_fm, "supersedes"))
    {
        let parsed = dedup_preserve_order(parse_inline_yaml_values(raw_replaces));
        let joined = if parsed.is_empty() {
            raw_replaces.to_string()
        } else {
            parsed.join(", ")
        };
        metadata.insert("replaces".to_string(), joined);
    }

    if let Some(said_by) = trimmed_meta(&redacted_fm, "said_by") {
        metadata.insert("said_by".to_string(), said_by.to_string());
    }

    let aliases = dedup_preserve_order(fm.aliases);
    if !aliases.is_empty() {
        metadata.insert("aliases".to_string(), aliases.join(", "));
    }
    let projects = dedup_preserve_order(fm.projects);
    if !projects.is_empty() {
        metadata.insert("project".to_string(), projects.join(", "));
        for proj in &projects {
            let norm = normalize_project_tag_name(proj);
            if !norm.is_empty() {
                tags.push(format!("project:{norm}"));
            }
        }
    }
    let related = dedup_preserve_order(fm.related);
    if !related.is_empty() {
        metadata.insert("related".to_string(), related.join(", "));
    }
    let depends_on = dedup_preserve_order(fm.depends_on);
    if !depends_on.is_empty() {
        metadata.insert("depends_on".to_string(), depends_on.join(", "));
    }

    let is_obsidian = ctx.is_obsidian_vault
        || !wikilinks.is_empty()
        || (fm.has_frontmatter && (fm.has_obsidian_keys || has_md_tags));
    let kind = if is_obsidian {
        tags.push("obsidian".to_string());
        BrainDocKind::ObsidianNote
    } else {
        tags.push("markdown".to_string());
        BrainDocKind::Markdown
    };

    let (file_created, file_updated) = file_timestamps(&meta, ctx.now_iso);
    let created_at = fm
        .created_at
        .or_else(|| fm.date.clone())
        .unwrap_or(file_created);
    let updated_at = fm.updated_at.or(fm.date).unwrap_or(file_updated);
    let canon_str = file_path.to_string_lossy().to_string();

    Some((
        BrainDocument {
            id: stable_doc_id("noseknows", &canon_str),
            title: if title.is_empty() { file_stem } else { title },
            content,
            kind,
            namespace,
            source: "file:noseknows".to_string(),
            source_path: Some(canon_str),
            tags: dedup_sorted_strings(tags),
            wikilinks,
            symbols: Vec::new(),
            created_at,
            updated_at,
            content_hash: String::new(),
            metadata,
        },
        redactions,
    ))
}

/// Run universal Second Brain ingestion across configured sources with content-hash
/// incremental sync and atomic persistence to `documents.jsonl` and `chunks.jsonl`.
pub fn ingest_brain(paths: &StorePaths, cfg: &BrainIngestConfig) -> Result<BrainIngestReport> {
    let started = Instant::now();
    paths.ensure_dirs()?;

    let target_namespace = normalize_namespace(&cfg.namespace);
    let now_iso = Utc::now().to_rfc3339();

    let mut report = BrainIngestReport::default();
    let excluded_dirs = load_excluded_dirs(paths, &mut report.warnings);

    let existing_docs = load_documents(paths)?;
    let existing_chunks = load_chunks(paths)?;

    let mut doc_map: BTreeMap<String, BrainDocument> = existing_docs
        .into_iter()
        .map(|doc| (doc.id.clone(), doc))
        .collect();
    let mut chunk_map: HashMap<String, Vec<BrainChunk>> = HashMap::new();
    for chunk in existing_chunks {
        chunk_map
            .entry(chunk.doc_id.clone())
            .or_default()
            .push(chunk);
    }

    let mut candidates: Vec<CandidateDoc> = Vec::new();
    let mut ctx = IngestContext {
        namespace: &target_namespace,
        redact_pii: cfg.redact_pii,
        now_iso: &now_iso,
        excluded_dirs: &excluded_dirs,
        pii_redactions: &mut report.pii_redactions,
        warnings: &mut report.warnings,
    };

    if cfg.include_sessions {
        collect_session_docs(paths, &mut ctx, &mut candidates);
    }

    let mut active_memory_doc_ids: Option<BTreeSet<String>> = None;
    if cfg.include_memories {
        let before = candidates.len();
        collect_memory_docs(paths, &mut ctx, &mut candidates)?;
        let active_ids: BTreeSet<String> = candidates[before..]
            .iter()
            .map(|c| c.doc.id.clone())
            .collect();
        active_memory_doc_ids = Some(active_ids);
    }

    if cfg.include_ocr_asr {
        collect_ocr_asr_docs(paths, &mut ctx, &mut candidates);
    }

    if !cfg.paths.is_empty() {
        collect_local_path_docs(paths, cfg, &mut ctx, &mut candidates);
    }

    for mut candidate in candidates {
        candidate.doc.content_hash = compute_doc_content_hash(&candidate.doc);
        let doc_id = candidate.doc.id.clone();

        let existing = doc_map.get(&doc_id);
        let is_unchanged = !cfg.force_reindex
            && existing.is_some_and(|prev| prev.content_hash == candidate.doc.content_hash)
            && chunk_map.contains_key(&doc_id);

        if is_unchanged {
            report.documents_skipped_unchanged += 1;
            continue;
        }

        if existing.is_some() {
            report.documents_updated += 1;
        } else {
            report.documents_added += 1;
        }

        match candidate.origin {
            CandidateOrigin::Session => report.sessions_ingested += 1,
            CandidateOrigin::Memory => report.memories_ingested += 1,
            CandidateOrigin::OcrAsr => report.ocr_asr_ingested += 1,
            CandidateOrigin::File => report.files_ingested += 1,
        }

        let chunks = match candidate.memory_item.as_ref() {
            Some(mem) => {
                let mut chunk = chunk_memory(mem);
                chunk.doc_id = doc_id.clone();
                vec![chunk]
            }
            None => chunk_document(
                &candidate.doc,
                DEFAULT_CHUNK_TOKENS,
                DEFAULT_CHUNK_OVERLAP_TOKENS,
            ),
        };
        doc_map.insert(doc_id.clone(), candidate.doc);
        chunk_map.insert(doc_id, chunks);
    }

    if let Some(active_ids) = active_memory_doc_ids.as_ref() {
        let stale_mem_doc_ids: Vec<String> = doc_map
            .iter()
            .filter(|(id, doc)| doc.kind == BrainDocKind::Memory && !active_ids.contains(*id))
            .map(|(id, _)| id.clone())
            .collect();
        for stale_id in stale_mem_doc_ids {
            doc_map.remove(&stale_id);
            chunk_map.remove(&stale_id);
        }
    }

    let final_docs: Vec<BrainDocument> = doc_map.values().cloned().collect();
    let mut final_chunks: Vec<BrainChunk> = Vec::new();
    for doc in &final_docs {
        if let Some(chunks) = chunk_map.get(&doc.id) {
            final_chunks.extend(chunks.iter().cloned());
        }
    }

    save_jsonl_atomic(&documents_file(paths), &final_docs)?;
    save_jsonl_atomic(&chunks_file(paths), &final_chunks)?;

    report.documents_total = final_docs.len();
    report.chunks_total = final_chunks.len();
    report.elapsed_ms = u64::try_from(started.elapsed().as_millis()).unwrap_or(u64::MAX);

    Ok(report)
}

// ============================================================================
// JSONL Persistence Helpers
// ============================================================================

fn load_jsonl_lossy<T: DeserializeOwned>(path: &Path) -> Result<Vec<T>> {
    if path_contains_nul(path) {
        bail!("refusing to read JSONL path containing NUL byte");
    }

    let meta = match fs::symlink_metadata(path) {
        Ok(meta) => meta,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to stat {}", path.display()));
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        bail!("refusing to read non-regular JSONL file: {}", path.display());
    }
    if meta.len() > MAX_JSONL_STORE_BYTES {
        bail!(
            "JSONL store exceeds maximum size ({} bytes > {}): {}",
            meta.len(),
            MAX_JSONL_STORE_BYTES,
            path.display()
        );
    }

    let file = match File::open(path) {
        Ok(file) => file,
        Err(err) if err.kind() == ErrorKind::NotFound => return Ok(Vec::new()),
        Err(err) => {
            return Err(err).with_context(|| format!("failed to open {}", path.display()));
        }
    };

    let mut reader = BufReader::new(file.take(MAX_JSONL_STORE_BYTES));
    let mut out = Vec::new();
    let mut buf = Vec::new();

    loop {
        if out.len() >= MAX_JSONL_RECORDS {
            break;
        }
        match read_bounded_line(&mut reader, &mut buf, MAX_JSONL_LINE_BYTES)
            .with_context(|| format!("failed to read {}", path.display()))?
        {
            BoundedLineRead::Eof => break,
            BoundedLineRead::TooLong => continue,
            BoundedLineRead::Line => {
                if buf.contains(&0) {
                    continue;
                }
                let line = String::from_utf8_lossy(&buf);
                let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(item) = serde_json::from_str::<T>(trimmed) {
                    out.push(item);
                }
            }
        }
    }

    Ok(out)
}

fn save_jsonl_atomic<T: serde::Serialize>(path: &Path, items: &[T]) -> Result<()> {
    let mut buf = String::new();
    for item in items {
        let line = serde_json::to_string(item)
            .with_context(|| format!("failed to serialize record for {}", path.display()))?;
        buf.push_str(&line);
        buf.push('\n');
    }
    atomic_write(path, buf.as_bytes())
}

// ============================================================================
// Source 1: AI Sessions (`paths.sessions/<source>/*.jsonl`)
// ============================================================================

fn collect_session_docs(
    paths: &StorePaths,
    ctx: &mut IngestContext<'_>,
    out: &mut Vec<CandidateDoc>,
) {
    if !paths.sessions.is_dir() {
        return;
    }

    let Ok(source_dirs) = read_sorted_entries(&paths.sessions) else {
        return;
    };

    for source_dir in source_dirs {
        let Ok(meta) = fs::symlink_metadata(&source_dir) else {
            continue;
        };
        if meta.file_type().is_symlink() || !meta.is_dir() {
            continue;
        }
        let Some(source_name) = source_dir.file_name().and_then(OsStr::to_str) else {
            continue;
        };
        if source_name.starts_with('.') {
            continue;
        }

        let Ok(session_files) = read_sorted_entries(&source_dir) else {
            continue;
        };
        for file_path in session_files {
            if is_path_excluded(&file_path, ctx.excluded_dirs) {
                continue;
            }
            let Ok(fmeta) = fs::symlink_metadata(&file_path) else {
                continue;
            };
            if fmeta.file_type().is_symlink() || !fmeta.is_file() {
                continue;
            }
            if !is_jsonl_path(&file_path) || is_hidden_file(&file_path) {
                continue;
            }

            let records = read_jsonl_records(&file_path);
            if records.is_empty() {
                continue;
            }

            if !ctx.excluded_dirs.is_empty()
                && records.iter().any(|rec| {
                    rec.cwd
                        .as_deref()
                        .map(str::trim)
                        .filter(|s| !s.is_empty())
                        .is_some_and(|cwd| is_path_excluded(Path::new(cwd), ctx.excluded_dirs))
                })
            {
                continue;
            }

            let session_stem = file_path
                .file_stem()
                .and_then(OsStr::to_str)
                .unwrap_or("session");

            let mut turns = Vec::new();
            let mut first_user_line: Option<String> = None;
            let mut first_ts: Option<String> = None;
            let mut last_ts: Option<String> = None;
            let mut models = BTreeSet::new();
            let mut last_cwd: Option<String> = None;
            let mut msg_count = 0usize;

            for rec in &records {
                let trimmed = rec.text.trim();
                if trimmed.is_empty() && rec.tool_calls.is_empty() {
                    continue;
                }

                if let Some(ts) = rec.ts.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    if first_ts.is_none() {
                        first_ts = Some(ts.to_string());
                    }
                    last_ts = Some(ts.to_string());
                }
                if let Some(model) = rec
                    .model
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    models.insert(model.to_string());
                }
                if let Some(cwd) = rec.cwd.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    last_cwd = Some(cwd.to_string());
                }

                let role_label = match rec.role.trim().to_ascii_lowercase().as_str() {
                    "user" => "User",
                    "assistant" => "Assistant",
                    "system" => "System",
                    "tool" => "Tool",
                    _ => "Message",
                };

                if role_label == "User" && first_user_line.is_none() && !trimmed.is_empty() {
                    first_user_line = first_non_empty_line(trimmed);
                }

                let mut block = String::new();
                if let Some(ts) = rec.ts.as_deref().map(str::trim).filter(|s| !s.is_empty()) {
                    block.push_str(&format!("### {role_label} ({ts})\n"));
                } else {
                    block.push_str(&format!("### {role_label}\n"));
                }
                if !trimmed.is_empty() {
                    block.push_str(trimmed);
                }
                for tc in &rec.tool_calls {
                    if !block.ends_with('\n') {
                        block.push('\n');
                    }
                    let args_preview = collapse_inline_whitespace(&tc.arguments);
                    if args_preview.is_empty() {
                        block.push_str(&format!("[Tool: {}]", tc.name.trim()));
                    } else {
                        block.push_str(&format!(
                            "[Tool: {}] {}",
                            tc.name.trim(),
                            truncate_chars(&args_preview, MAX_TOOL_SNIPPET_CHARS)
                        ));
                    }
                    if let Some(res) = tc
                        .result
                        .as_deref()
                        .map(collapse_inline_whitespace)
                        .filter(|s| !s.is_empty())
                    {
                        block.push_str(&format!(
                            "\n[Tool Result] {}",
                            truncate_chars(&res, MAX_TOOL_SNIPPET_CHARS)
                        ));
                    }
                }
                turns.push(block);
                msg_count += 1;
            }

            if turns.is_empty() {
                continue;
            }

            let raw_transcript = turns.join("\n\n");
            let (content, red_n) = maybe_redact(&raw_transcript, ctx.redact_pii);
            *ctx.pii_redactions += red_n;
            if content.trim().is_empty() {
                continue;
            }

            let raw_title = first_user_line
                .map(|line| truncate_chars(&line, MAX_TITLE_CHARS))
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| format!("{source_name} / {session_stem}"));
            let (title, title_red_n) = maybe_redact(&raw_title, ctx.redact_pii);
            *ctx.pii_redactions += title_red_n;

            let (file_created, file_updated) = file_timestamps(&fmeta, ctx.now_iso);
            let created_at = first_ts.unwrap_or(file_created);
            let updated_at = last_ts.unwrap_or(file_updated);

            let mut tags = vec!["session".to_string(), source_name.to_string()];
            tags.extend(models.iter().cloned());

            let mut metadata = BTreeMap::new();
            metadata.insert("session_source".to_string(), source_name.to_string());
            metadata.insert("session_id".to_string(), session_stem.to_string());
            metadata.insert("message_count".to_string(), msg_count.to_string());
            if let Some(cwd) = last_cwd {
                metadata.insert("cwd".to_string(), cwd);
            }
            if !models.is_empty() {
                let joined: Vec<String> = models.into_iter().collect();
                metadata.insert("models".to_string(), joined.join(", "));
            }

            out.push(CandidateDoc {
                origin: CandidateOrigin::Session,
                doc: BrainDocument {
                    id: stable_doc_id("sess", &format!("{source_name}/{session_stem}")),
                    title,
                    content,
                    kind: BrainDocKind::Session,
                    namespace: ctx.namespace.to_string(),
                    source: format!("session:{source_name}"),
                    source_path: Some(file_path.to_string_lossy().to_string()),
                    tags: dedup_sorted_strings(tags),
                    wikilinks: Vec::new(),
                    symbols: Vec::new(),
                    created_at,
                    updated_at,
                    content_hash: String::new(),
                    metadata,
                },
                memory_item: None,
            });
        }
    }
}

// ============================================================================
// Source 2: Explicit Memories (`crate::brain::memory::list_memories`)
// ============================================================================

fn collect_memory_docs(
    paths: &StorePaths,
    ctx: &mut IngestContext<'_>,
    out: &mut Vec<CandidateDoc>,
) -> Result<()> {
    let mut memories = list_active_memories(paths, None)?;
    memories.sort_by(|a, b| a.id.cmp(&b.id));

    for mem in memories {
        if let Some((doc, redacted_mem)) = memory_item_to_doc(&mem, ctx) {
            out.push(CandidateDoc {
                origin: CandidateOrigin::Memory,
                doc,
                memory_item: Some(redacted_mem),
            });
        }
    }

    Ok(())
}

fn build_memory_document(
    mem: &MemoryItem,
    memory_id: &str,
    title: String,
    content: String,
    namespace: String,
    fallback_now: &str,
) -> BrainDocument {
    let source = if mem.source_agent.trim().is_empty() {
        "memory".to_string()
    } else {
        format!("memory:{}", mem.source_agent.trim())
    };

    let mut tags = mem.tags.clone();
    tags.push("memory".to_string());
    tags.push(mem.kind.as_str().to_string());
    let dedup_tags = dedup_sorted_strings(tags);

    let wikilinks = extract_wikilinks(&content);

    let created_at = if mem.created_at.trim().is_empty() {
        fallback_now.to_string()
    } else {
        mem.created_at.clone()
    };
    let updated_at = if mem.updated_at.trim().is_empty() {
        created_at.clone()
    } else {
        mem.updated_at.clone()
    };

    let mut metadata = mem.metadata.clone();
    metadata.insert("memory_id".to_string(), memory_id.to_string());
    metadata.insert("memory_kind".to_string(), mem.kind.as_str().to_string());
    metadata.insert("importance".to_string(), format!("{:.2}", mem.importance));
    metadata.insert("pinned".to_string(), mem.pinned.to_string());
    if !mem.source_agent.trim().is_empty() {
        metadata.insert(
            "source_agent".to_string(),
            mem.source_agent.trim().to_string(),
        );
    }
    if let Some(status) = mem.idea_status {
        metadata.insert("idea_status".to_string(), status.as_str().to_string());
    }
    if !mem.derived_from.is_empty() {
        metadata.insert("derived_from".to_string(), mem.derived_from.join(","));
    }
    if let Some(reason) = mem
        .falsified_reason
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        metadata.insert("falsified_reason".to_string(), reason.to_string());
    }
    if let Some(delta) = mem
        .benchmark_delta
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        metadata.insert("benchmark_delta".to_string(), delta.to_string());
    }
    if !mem.concept_edges.is_empty() {
        let encoded: Vec<String> = mem
            .concept_edges
            .iter()
            .filter(|e| !e.target_id.trim().is_empty())
            .map(|e| format!("{}:{}", e.kind.as_str(), e.target_id.trim()))
            .collect();
        if !encoded.is_empty() {
            metadata.insert("concept_edges".to_string(), encoded.join(","));
        }
    }

    let safe_source_path = mem
        .source_ref
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty() && is_safe_source_path(s))
        .map(str::to_string);

    let mut doc = BrainDocument {
        id: memory_doc_id(memory_id),
        title,
        content,
        kind: BrainDocKind::Memory,
        namespace,
        source,
        source_path: safe_source_path,
        tags: dedup_tags,
        wikilinks,
        symbols: Vec::new(),
        created_at,
        updated_at,
        content_hash: String::new(),
        metadata,
    };
    doc.content_hash = compute_doc_content_hash(&doc);
    doc
}

fn memory_item_to_doc(
    mem: &MemoryItem,
    ctx: &mut IngestContext<'_>,
) -> Option<(BrainDocument, MemoryItem)> {
    let (content, content_red) = maybe_redact(mem.content.trim(), ctx.redact_pii);
    *ctx.pii_redactions += content_red;
    if content.trim().is_empty() {
        return None;
    }

    let raw_title = if mem.title.trim().is_empty() {
        first_non_empty_line(&content)
            .map(|l| truncate_chars(&l, MAX_TITLE_CHARS))
            .unwrap_or_else(|| "Memory".to_string())
    } else {
        mem.title.trim().to_string()
    };
    let (title, title_red) = maybe_redact(&raw_title, ctx.redact_pii);
    *ctx.pii_redactions += title_red;

    let namespace = if mem.namespace.trim().is_empty() {
        ctx.namespace.to_string()
    } else {
        mem.namespace.trim().to_string()
    };

    let memory_id = if mem.id.trim().is_empty() {
        stable_doc_id("mem", &content)
    } else {
        mem.id.trim().to_string()
    };

    let doc = build_memory_document(mem, &memory_id, title, content, namespace, ctx.now_iso);

    let mut redacted_mem = mem.clone();
    redacted_mem.id = memory_id;
    redacted_mem.content = doc.content.clone();
    redacted_mem.title = doc.title.clone();
    redacted_mem.namespace = doc.namespace.clone();
    redacted_mem.source_ref = doc.source_path.clone();
    redacted_mem.tags = doc.tags.clone();
    redacted_mem.created_at = doc.created_at.clone();
    redacted_mem.updated_at = doc.updated_at.clone();

    Some((doc, redacted_mem))
}

// ============================================================================
// Source 3: OCR (`paths.ocr/*.jsonl`) & ASR (`paths.asr/*.jsonl`)
// ============================================================================

fn collect_ocr_asr_docs(
    paths: &StorePaths,
    ctx: &mut IngestContext<'_>,
    out: &mut Vec<CandidateDoc>,
) {
    collect_ocr_docs(&paths.ocr, ctx, out);
    collect_asr_docs(&paths.asr, ctx, out);
}

fn collect_ocr_docs(ocr_dir: &Path, ctx: &mut IngestContext<'_>, out: &mut Vec<CandidateDoc>) {
    if !ocr_dir.is_dir() {
        return;
    }

    let mut merged: BTreeMap<String, OcrRow> = BTreeMap::new();
    for file_path in list_jsonl_files_sorted(ocr_dir) {
        let Ok(rows) = load_jsonl_lossy::<OcrRow>(&file_path) else {
            continue;
        };
        for row in rows {
            let image_key = row.image.trim();
            if image_key.is_empty()
                || row.text.trim().is_empty()
                || !is_safe_source_path(image_key)
            {
                continue;
            }
            let key = image_key.to_string();
            let replace = merged
                .get(&key)
                .is_none_or(|prev| split_priority(&row.split) >= split_priority(&prev.split));
            if replace {
                merged.insert(key, row);
            }
        }
    }

    for row in merged.into_values() {
        let (content, red_n) = maybe_redact(row.text.trim(), ctx.redact_pii);
        *ctx.pii_redactions += red_n;
        if content.trim().is_empty() {
            continue;
        }

        let image = row.image.trim();
        let src_label = row.source.trim();
        let source = if src_label.is_empty() || src_label.eq_ignore_ascii_case("ocr") {
            "ocr".to_string()
        } else {
            format!("ocr:{src_label}")
        };
        let title = Path::new(image)
            .file_name()
            .and_then(OsStr::to_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("OCR Note")
            .to_string();

        let mut tags = vec!["ocr".to_string()];
        if !src_label.is_empty() {
            tags.push(src_label.to_string());
        }
        if !row.split.trim().is_empty() {
            tags.push(row.split.trim().to_string());
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("image".to_string(), image.to_string());
        if !src_label.is_empty() {
            metadata.insert("ocr_source".to_string(), src_label.to_string());
        }
        if !row.split.trim().is_empty() {
            metadata.insert("split".to_string(), row.split.trim().to_string());
        }

        out.push(CandidateDoc {
            origin: CandidateOrigin::OcrAsr,
            doc: BrainDocument {
                id: stable_doc_id("ocr", &format!("{source}:{image}")),
                title,
                content,
                kind: BrainDocKind::OcrNote,
                namespace: ctx.namespace.to_string(),
                source,
                source_path: Some(image.to_string()),
                tags: dedup_sorted_strings(tags),
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: ctx.now_iso.to_string(),
                updated_at: ctx.now_iso.to_string(),
                content_hash: String::new(),
                metadata,
            },
            memory_item: None,
        });
    }
}

fn collect_asr_docs(asr_dir: &Path, ctx: &mut IngestContext<'_>, out: &mut Vec<CandidateDoc>) {
    if !asr_dir.is_dir() {
        return;
    }

    let mut merged: BTreeMap<String, AsrRow> = BTreeMap::new();
    for file_path in list_jsonl_files_sorted(asr_dir) {
        let Ok(rows) = load_jsonl_lossy::<AsrRow>(&file_path) else {
            continue;
        };
        for row in rows {
            let audio_key = row.audio.trim();
            if audio_key.is_empty()
                || row.text.trim().is_empty()
                || !is_safe_source_path(audio_key)
            {
                continue;
            }
            let key = audio_key.to_string();
            let replace = merged
                .get(&key)
                .is_none_or(|prev| split_priority(&row.split) >= split_priority(&prev.split));
            if replace {
                merged.insert(key, row);
            }
        }
    }

    for row in merged.into_values() {
        let (content, red_n) = maybe_redact(row.text.trim(), ctx.redact_pii);
        *ctx.pii_redactions += red_n;
        if content.trim().is_empty() {
            continue;
        }

        let audio = row.audio.trim();
        let src_label = row.source.trim();
        let source = if src_label.is_empty() || src_label.eq_ignore_ascii_case("asr") {
            "asr".to_string()
        } else {
            format!("asr:{src_label}")
        };
        let title = Path::new(audio)
            .file_name()
            .and_then(OsStr::to_str)
            .filter(|s| !s.is_empty())
            .unwrap_or("ASR Transcript")
            .to_string();

        let mut tags = vec!["asr".to_string()];
        if !src_label.is_empty() {
            tags.push(src_label.to_string());
        }
        if !row.split.trim().is_empty() {
            tags.push(row.split.trim().to_string());
        }
        if let Some(lang) = row
            .lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            tags.push(lang.to_ascii_lowercase());
        }

        let mut metadata = BTreeMap::new();
        metadata.insert("audio".to_string(), audio.to_string());
        if !src_label.is_empty() {
            metadata.insert("asr_source".to_string(), src_label.to_string());
        }
        if !row.split.trim().is_empty() {
            metadata.insert("split".to_string(), row.split.trim().to_string());
        }
        if let Some(dur) = row.duration_sec.filter(|d| d.is_finite() && *d >= 0.0) {
            metadata.insert("duration_sec".to_string(), format!("{dur:.2}"));
        }
        if let Some(lang) = row
            .lang
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            metadata.insert("lang".to_string(), lang.to_string());
        }

        out.push(CandidateDoc {
            origin: CandidateOrigin::OcrAsr,
            doc: BrainDocument {
                id: stable_doc_id("asr", &format!("{source}:{audio}")),
                title,
                content,
                kind: BrainDocKind::AsrTranscript,
                namespace: ctx.namespace.to_string(),
                source,
                source_path: Some(audio.to_string()),
                tags: dedup_sorted_strings(tags),
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: ctx.now_iso.to_string(),
                updated_at: ctx.now_iso.to_string(),
                content_hash: String::new(),
                metadata,
            },
            memory_item: None,
        });
    }
}

// ============================================================================
// Source 4: Local Paths (Obsidian, Markdown, Code, Text, JSON/JSONL, CSV, HTML)
// ============================================================================

/// Detect Git repository context in pure Rust without invoking any external `git` binary.
///
/// Walks upward from `dir` across at most 5 parent directories looking for a regular
/// `.git/HEAD` file (bounded read <= 4 KiB) and returns `(repo_name, branch_or_short_sha)`.
pub fn detect_git_repo_context(dir: &Path) -> Option<(String, String)> {
    if path_contains_nul(dir) {
        return None;
    }
    let canonical_start = fs::canonicalize(dir).ok();
    let mut cursor = Some(canonical_start.as_deref().unwrap_or(dir));

    for _ in 0..=MAX_GIT_PARENT_DEPTH {
        let candidate = cursor?;
        let git_dir = candidate.join(".git");
        let is_git_dir = fs::symlink_metadata(&git_dir)
            .is_ok_and(|m| !m.file_type().is_symlink() && m.is_dir());
        if is_git_dir {
            let head_path = git_dir.join("HEAD");
            let head_meta = fs::symlink_metadata(&head_path).ok()?;
            if head_meta.file_type().is_symlink()
                || !head_meta.is_file()
                || head_meta.len() > MAX_GIT_HEAD_BYTES
            {
                return None;
            }

            let file = File::open(&head_path).ok()?;
            let cap = usize::try_from(head_meta.len()).unwrap_or(128).min(4096);
            let mut buf = Vec::with_capacity(cap);
            file.take(MAX_GIT_HEAD_BYTES.saturating_add(1))
                .read_to_end(&mut buf)
                .ok()?;
            if buf.len() as u64 > MAX_GIT_HEAD_BYTES {
                return None;
            }

            let raw = String::from_utf8_lossy(&buf);
            let branch_or_sha = parse_git_head(&raw)?;
            let repo_name = candidate
                .file_name()
                .and_then(OsStr::to_str)
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string)?;
            return Some((repo_name, branch_or_sha));
        }
        cursor = candidate.parent();
    }

    None
}

fn parse_git_head(raw: &str) -> Option<String> {
    if raw.contains('\0') {
        return None;
    }
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\n') || trimmed.contains('\r') {
        return None;
    }
    if let Some(rest) = trimmed.strip_prefix("ref:") {
        let target = rest.trim();
        let branch = target
            .strip_prefix("refs/heads/")
            .or_else(|| target.strip_prefix("refs/"))
            .unwrap_or(target)
            .trim();
        if branch.is_empty() || branch.chars().any(char::is_control) {
            return None;
        }
        return Some(branch.to_string());
    }
    if trimmed.len() >= 7 && trimmed.bytes().all(|b| b.is_ascii_hexdigit()) {
        return Some(trimmed[..7].to_ascii_lowercase());
    }
    None
}

#[derive(Default)]
struct PreviewIngestState {
    eligible_files: usize,
    total_bytes: u64,
    skipped_binary: usize,
    skipped_oversized: usize,
    skipped_unsupported: usize,
    by_kind: BTreeMap<&'static str, usize>,
    capped: bool,
    sample_files: Vec<String>,
}

fn should_descend_entry(entry: &walkdir::DirEntry) -> bool {
    entry.depth() == 0
        || (!entry.path_is_symlink()
            && !(entry.file_type().is_dir() && is_skipped_dir(entry.file_name())))
}

/// Read-only dry-run estimator for local path ingestion.
///
/// Walks `raw_paths` using the exact same hygiene rules as `ingest_brain` (skipping
/// `.git`, `node_modules`, `target`, other ignored directories, symlinks, NUL-byte
/// binaries, oversized files, and honoring `max_files`) without writing anything to disk.
pub fn preview_ingest_paths(
    raw_paths: &[String],
    max_files: usize,
    max_file_bytes: u64,
) -> serde_json::Value {
    let mut state = PreviewIngestState::default();

    for raw in raw_paths {
        let trimmed = raw.trim();
        if trimmed.is_empty() || trimmed.contains('\0') {
            continue;
        }
        if max_files > 0 && state.eligible_files >= max_files {
            state.capped = true;
            break;
        }

        let path = Path::new(trimmed);
        let Ok(meta) = fs::symlink_metadata(path) else {
            continue;
        };
        if meta.file_type().is_symlink() {
            continue;
        }

        if meta.is_file() {
            let Ok(canon_file) = fs::canonicalize(path) else {
                continue;
            };
            let in_obsidian = canon_file
                .parent()
                .is_some_and(|p| p.join(".obsidian").is_dir());
            inspect_preview_file(&canon_file, in_obsidian, max_file_bytes, &mut state);
            continue;
        }

        if !meta.is_dir() {
            continue;
        }

        let Ok(canon_root) = fs::canonicalize(path) else {
            continue;
        };
        let is_obsidian_vault = canon_root.join(".obsidian").is_dir();

        let walker = WalkDir::new(&canon_root)
            .follow_links(false)
            .max_depth(MAX_WALK_DEPTH)
            .max_open(MAX_WALK_OPEN_FDS)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(should_descend_entry);

        for entry_res in walker {
            if max_files > 0 && state.eligible_files >= max_files {
                state.capped = true;
                break;
            }

            let Ok(entry) = entry_res else {
                continue;
            };
            if entry.path_is_symlink() || !entry.file_type().is_file() {
                continue;
            }
            let Ok(verified) = verify_within_base(&canon_root, entry.path()) else {
                continue;
            };

            inspect_preview_file(&verified, is_obsidian_vault, max_file_bytes, &mut state);
        }
    }

    serde_json::json!({
        "eligible_files": state.eligible_files,
        "total_bytes": state.total_bytes,
        "skipped_binary": state.skipped_binary,
        "skipped_oversized": state.skipped_oversized,
        "skipped_unsupported": state.skipped_unsupported,
        "by_kind": state.by_kind,
        "capped": state.capped,
        "sample_files": state.sample_files,
    })
}

fn inspect_preview_file(
    file_path: &Path,
    is_obsidian_vault: bool,
    max_file_bytes: u64,
    state: &mut PreviewIngestState,
) {
    let Some((file_class, ext)) = classify_file(file_path) else {
        state.skipped_unsupported += 1;
        return;
    };

    let Ok(meta) = fs::symlink_metadata(file_path) else {
        return;
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return;
    }

    let file_bytes = meta.len();
    if max_file_bytes > 0 && file_bytes > max_file_bytes {
        state.skipped_oversized += 1;
        return;
    }

    let Ok(mut file) = File::open(file_path) else {
        return;
    };
    let mut probe = [0u8; BINARY_SNIFF_BYTES];
    let mut n = 0usize;
    while n < BINARY_SNIFF_BYTES {
        match file.read(&mut probe[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(_) => return,
        }
    }
    if probe[..n].contains(&0) {
        state.skipped_binary += 1;
        return;
    }
    if n == 0 {
        return;
    }

    let probe_text = String::from_utf8_lossy(&probe[..n]);
    if n as u64 == file_bytes && probe_text.trim_start_matches('\u{feff}').trim().is_empty() {
        return;
    }

    let doc_kind = match file_class {
        FileClass::Markdown => {
            let is_md_ext = matches!(ext.as_str(), "md" | "markdown");
            let is_obsidian = is_md_ext
                && (is_obsidian_vault || {
                    let fm = parse_markdown_frontmatter(&probe_text);
                    let body = &probe_text[fm.body_offset..];
                    !extract_wikilinks(body).is_empty()
                        || (fm.has_frontmatter
                            && (fm.has_obsidian_keys
                                || !fm.tags.is_empty()
                                || !extract_hashtags(body).is_empty()))
                });
            if is_obsidian {
                BrainDocKind::ObsidianNote
            } else {
                BrainDocKind::Markdown
            }
        }
        FileClass::Code(_) => BrainDocKind::CodeFile,
        FileClass::Tabular(_) | FileClass::PlainText => BrainDocKind::PlainText,
        FileClass::Json => BrainDocKind::JsonData,
        FileClass::Html => BrainDocKind::HtmlPage,
    };

    state.eligible_files += 1;
    state.total_bytes = state.total_bytes.saturating_add(file_bytes);
    *state.by_kind.entry(doc_kind.as_str()).or_insert(0) += 1;
    if state.sample_files.len() < PREVIEW_SAMPLE_LIMIT {
        state
            .sample_files
            .push(file_path.to_string_lossy().into_owned());
    }
}

struct LocalIngestScope<'a> {
    root_dir: Option<&'a Path>,
    is_obsidian_vault: bool,
    git_context: Option<&'a (String, String)>,
    max_file_bytes: u64,
    warn_unsupported: bool,
}

fn load_excluded_dirs(paths: &StorePaths, warnings: &mut Vec<String>) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut seen = BTreeSet::new();

    let json_path = paths.brain.join("exclude.json");
    if let Some(raw) = read_small_config_file(&json_path, warnings) {
        let trimmed = raw.trim().trim_start_matches('\u{feff}').trim();
        if !trimmed.is_empty() {
            match serde_json::from_str::<serde_json::Value>(trimmed) {
                Ok(val) => {
                    for entry in parse_exclude_json_entries(&val) {
                        push_excluded_dir(&entry, &mut seen, &mut out);
                    }
                }
                Err(err) => {
                    warnings.push(format!("failed to parse {}: {err}", json_path.display()));
                }
            }
        }
    }

    let legacy_txt_path = paths.root.join("exclude.txt");
    if let Some(raw) = read_small_config_file(&legacy_txt_path, warnings) {
        let cleaned = raw.strip_prefix('\u{feff}').unwrap_or(&raw);
        for line in cleaned.lines() {
            let trimmed = line.trim();
            if trimmed.is_empty() || trimmed.starts_with('#') {
                continue;
            }
            push_excluded_dir(trimmed, &mut seen, &mut out);
        }
    }

    out
}

fn read_small_config_file(path: &Path, warnings: &mut Vec<String>) -> Option<String> {
    if path_contains_nul(path) {
        return None;
    }
    let meta = match fs::symlink_metadata(path) {
        Ok(m) => m,
        Err(err) if err.kind() == ErrorKind::NotFound => return None,
        Err(err) => {
            warnings.push(format!("unreadable: {}: {err}", path.display()));
            return None;
        }
    };
    if meta.file_type().is_symlink() || !meta.is_file() {
        return None;
    }
    if meta.len() > MAX_EXCLUDE_FILE_BYTES {
        warnings.push(format!(
            "skipped oversized exclude file ({} bytes > {}): {}",
            meta.len(),
            MAX_EXCLUDE_FILE_BYTES,
            path.display()
        ));
        return None;
    }
    let file = match File::open(path) {
        Ok(f) => f,
        Err(err) if err.kind() == ErrorKind::NotFound => return None,
        Err(err) => {
            warnings.push(format!("unreadable: {}: {err}", path.display()));
            return None;
        }
    };
    let mut buf = Vec::new();
    if let Err(err) = file
        .take(MAX_EXCLUDE_FILE_BYTES.saturating_add(1))
        .read_to_end(&mut buf)
    {
        warnings.push(format!("unreadable: {}: {err}", path.display()));
        return None;
    }
    if buf.len() as u64 > MAX_EXCLUDE_FILE_BYTES || buf.contains(&0) {
        return None;
    }
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn push_json_array_paths(arr: &[serde_json::Value], out: &mut Vec<String>) {
    for item in arr {
        if let Some(s) = item.as_str() {
            out.push(s.to_string());
        } else if let Some(s) = item.get("path").and_then(serde_json::Value::as_str) {
            out.push(s.to_string());
        }
    }
}

fn parse_exclude_json_entries(val: &serde_json::Value) -> Vec<String> {
    let mut entries = Vec::new();
    if let Some(arr) = val.as_array() {
        push_json_array_paths(arr, &mut entries);
    } else if let Some(obj) = val.as_object() {
        for key in ["folders", "paths", "excluded", "exclude"] {
            if let Some(arr) = obj.get(key).and_then(serde_json::Value::as_array) {
                push_json_array_paths(arr, &mut entries);
            }
        }
    }
    entries
}

fn expand_tilde_path(raw: &str) -> PathBuf {
    let trimmed = raw.trim();
    if trimmed == "~" {
        return dirs::home_dir().unwrap_or_else(|| PathBuf::from(trimmed));
    }
    if let Some(rest) = trimmed
        .strip_prefix("~/")
        .or_else(|| trimmed.strip_prefix("~\\"))
    {
        return dirs::home_dir().map_or_else(|| PathBuf::from(trimmed), |h| h.join(rest));
    }
    PathBuf::from(trimmed)
}

fn push_excluded_dir(raw: &str, seen: &mut BTreeSet<PathBuf>, out: &mut Vec<PathBuf>) {
    let trimmed = raw.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return;
    }
    let path = expand_tilde_path(trimmed);
    if path.as_os_str().is_empty() {
        return;
    }
    if let Ok(canon) = fs::canonicalize(&path) {
        if !canon.as_os_str().is_empty() && seen.insert(canon.clone()) {
            out.push(canon);
        }
    }
    if seen.insert(path.clone()) {
        out.push(path);
    }
}

fn path_matches_dir_prefix(candidate: &Path, dir: &Path) -> bool {
    if dir.as_os_str().is_empty() || candidate.as_os_str().is_empty() {
        return false;
    }
    if candidate.starts_with(dir) {
        return true;
    }
    #[cfg(any(target_os = "macos", target_os = "windows"))]
    {
        let cand_lower = PathBuf::from(candidate.to_string_lossy().to_lowercase());
        let dir_lower = PathBuf::from(dir.to_string_lossy().to_lowercase());
        if cand_lower.starts_with(dir_lower) {
            return true;
        }
    }
    false
}

fn is_path_excluded_exact(candidate: &Path, excluded_dirs: &[PathBuf]) -> bool {
    if excluded_dirs.is_empty() || candidate.as_os_str().is_empty() {
        return false;
    }
    excluded_dirs
        .iter()
        .any(|dir| path_matches_dir_prefix(candidate, dir))
}

fn is_path_excluded(candidate: &Path, excluded_dirs: &[PathBuf]) -> bool {
    if is_path_excluded_exact(candidate, excluded_dirs) {
        return true;
    }
    if excluded_dirs.is_empty() || candidate.as_os_str().is_empty() {
        return false;
    }
    if let Ok(canon) = fs::canonicalize(candidate) {
        return is_path_excluded_exact(&canon, excluded_dirs);
    }
    false
}

fn brain_store_guard_dirs(paths: &StorePaths) -> Vec<PathBuf> {
    let mut dirs_vec = Vec::new();
    let mut seen = BTreeSet::new();
    if !paths.brain.as_os_str().is_empty() {
        if let Ok(canon) = fs::canonicalize(&paths.brain) {
            if seen.insert(canon.clone()) {
                dirs_vec.push(canon);
            }
        }
        if seen.insert(paths.brain.clone()) {
            dirs_vec.push(paths.brain.clone());
        }
    }
    dirs_vec
}

fn collect_local_path_docs(
    paths: &StorePaths,
    cfg: &BrainIngestConfig,
    ctx: &mut IngestContext<'_>,
    out: &mut Vec<CandidateDoc>,
) {
    let mut files_processed = 0usize;
    let mut cap_warned = false;
    let brain_guard = brain_store_guard_dirs(paths);
    let excluded_dirs = ctx.excluded_dirs;

    for raw in &cfg.paths {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.contains('\0') {
            ctx.warnings
                .push("skipped path containing NUL byte".to_string());
            continue;
        }
        if cfg.max_files > 0 && files_processed >= cfg.max_files {
            if !cap_warned {
                ctx.warnings.push(format!(
                    "reached max_files cap ({}); remaining paths skipped",
                    cfg.max_files
                ));
            }
            break;
        }

        let path = Path::new(trimmed);
        if is_path_excluded(path, excluded_dirs) || is_path_excluded(path, &brain_guard) {
            continue;
        }

        let meta = match fs::symlink_metadata(path) {
            Ok(m) => m,
            Err(err) if err.kind() == ErrorKind::NotFound => {
                ctx.warnings
                    .push(format!("cannot access path {}: {err}", path.display()));
                continue;
            }
            Err(err) => {
                ctx.warnings.push(format!(
                    "unreadable: {}: cannot access path: {err}",
                    path.display()
                ));
                continue;
            }
        };

        if meta.file_type().is_symlink() {
            ctx.warnings
                .push(format!("skipped symlink path: {}", path.display()));
            continue;
        }

        if meta.is_file() {
            let canon_file = match fs::canonicalize(path) {
                Ok(p) => p,
                Err(err) => {
                    ctx.warnings.push(format!(
                        "unreadable: {}: failed to canonicalize file: {err}",
                        path.display()
                    ));
                    continue;
                }
            };
            if is_path_excluded_exact(&canon_file, excluded_dirs)
                || is_path_excluded_exact(&canon_file, &brain_guard)
            {
                continue;
            }
            let in_obsidian = canon_file
                .parent()
                .is_some_and(|p| p.join(".obsidian").is_dir());
            let git_context = canon_file.parent().and_then(detect_git_repo_context);
            let scope = LocalIngestScope {
                root_dir: None,
                is_obsidian_vault: in_obsidian,
                git_context: git_context.as_ref(),
                max_file_bytes: cfg.max_file_bytes,
                warn_unsupported: true,
            };
            if let Some(doc) = ingest_local_file(&canon_file, &scope, ctx) {
                files_processed += 1;
                out.push(CandidateDoc {
                    origin: CandidateOrigin::File,
                    doc,
                    memory_item: None,
                });
            }
            continue;
        }

        if !meta.is_dir() {
            continue;
        }

        let canon_root = match fs::canonicalize(path) {
            Ok(p) => p,
            Err(err) => {
                ctx.warnings.push(format!(
                    "unreadable: {}: failed to canonicalize directory: {err}",
                    path.display()
                ));
                continue;
            }
        };
        if is_path_excluded_exact(&canon_root, excluded_dirs)
            || is_path_excluded_exact(&canon_root, &brain_guard)
        {
            continue;
        }
        let is_obsidian_vault = canon_root.join(".obsidian").is_dir();
        let git_context = detect_git_repo_context(&canon_root);
        let scope = LocalIngestScope {
            root_dir: Some(&canon_root),
            is_obsidian_vault,
            git_context: git_context.as_ref(),
            max_file_bytes: cfg.max_file_bytes,
            warn_unsupported: false,
        };

        let brain_guard_ref = &brain_guard;
        let walker = WalkDir::new(&canon_root)
            .follow_links(false)
            .max_depth(MAX_WALK_DEPTH)
            .max_open(MAX_WALK_OPEN_FDS)
            .sort_by_file_name()
            .into_iter()
            .filter_entry(move |entry| {
                should_descend_entry(entry)
                    && !is_path_excluded_exact(entry.path(), excluded_dirs)
                    && !is_path_excluded_exact(entry.path(), brain_guard_ref)
            });

        let mut depth_warned = false;
        for entry_res in walker {
            if cfg.max_files > 0 && files_processed >= cfg.max_files {
                if !cap_warned {
                    ctx.warnings.push(format!(
                        "reached max_files cap ({}); remaining files skipped",
                        cfg.max_files
                    ));
                    cap_warned = true;
                }
                break;
            }

            let entry = match entry_res {
                Ok(e) => e,
                Err(err) => {
                    if let Some(err_path) = err.path() {
                        let detail = err
                            .io_error()
                            .map_or_else(|| err.to_string(), ToString::to_string);
                        ctx.warnings.push(format!(
                            "unreadable: {}: {detail} (walk error)",
                            err_path.display()
                        ));
                    } else {
                        ctx.warnings.push(format!("walk error: {err}"));
                    }
                    continue;
                }
            };

            if !entry.path_is_symlink()
                && entry.file_type().is_dir()
                && entry.depth() >= MAX_WALK_DEPTH
                && !depth_warned
            {
                ctx.warnings.push(format!(
                    "skipped directories exceeding max walk depth ({MAX_WALK_DEPTH}) under {}",
                    canon_root.display()
                ));
                depth_warned = true;
            }

            if entry.path_is_symlink() || !entry.file_type().is_file() {
                continue;
            }

            let verified = match verify_within_base(&canon_root, entry.path()) {
                Ok(p) => p,
                Err(_) => {
                    ctx.warnings.push(format!(
                        "skipped path escaping root: {}",
                        entry.path().display()
                    ));
                    continue;
                }
            };

            if is_path_excluded_exact(&verified, excluded_dirs)
                || is_path_excluded_exact(&verified, &brain_guard)
            {
                continue;
            }

            if let Some(doc) = ingest_local_file(&verified, &scope, ctx) {
                files_processed += 1;
                out.push(CandidateDoc {
                    origin: CandidateOrigin::File,
                    doc,
                    memory_item: None,
                });
            }
        }
    }
}

fn ingest_local_file(
    file_path: &Path,
    scope: &LocalIngestScope<'_>,
    ctx: &mut IngestContext<'_>,
) -> Option<BrainDocument> {
    let Some((file_class, ext)) = classify_file(file_path) else {
        if scope.warn_unsupported {
            ctx.warnings.push(format!(
                "skipped unsupported file type: {}",
                file_path.display()
            ));
        }
        return None;
    };

    let meta = match fs::symlink_metadata(file_path) {
        Ok(m) => m,
        Err(err) => {
            ctx.warnings.push(format!(
                "unreadable: {}: failed to stat: {err}",
                file_path.display()
            ));
            return None;
        }
    };
    let raw_text = match read_text_file_safe(file_path, scope.max_file_bytes) {
        Ok(ReadFileOutcome::Text(text)) => text,
        Ok(ReadFileOutcome::SkippedBinary) => {
            if scope.warn_unsupported {
                ctx.warnings
                    .push(format!("skipped binary file: {}", file_path.display()));
            }
            return None;
        }
        Ok(ReadFileOutcome::SkippedTooLarge(len)) => {
            ctx.warnings.push(format!(
                "skipped oversized file ({len} bytes > {}): {}",
                scope.max_file_bytes,
                file_path.display()
            ));
            return None;
        }
        Ok(ReadFileOutcome::SkippedSymlink) => {
            ctx.warnings
                .push(format!("skipped symlink file: {}", file_path.display()));
            return None;
        }
        Err(err) => {
            ctx.warnings.push(format!(
                "unreadable: {}: failed to read: {err}",
                file_path.display()
            ));
            return None;
        }
    };

    if raw_text.trim().is_empty() {
        return None;
    }

    let rel_display = scope
        .root_dir
        .and_then(|r| file_path.strip_prefix(r).ok())
        .map(|p| p.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| {
            file_path
                .file_name()
                .map(|n| n.to_string_lossy().into_owned())
                .filter(|s| !s.is_empty())
                .unwrap_or_else(|| "document".to_string())
        });
    let file_stem = file_path
        .file_stem()
        .map(|s| s.to_string_lossy().into_owned())
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| "document".to_string());

    let mut metadata = BTreeMap::new();
    metadata.insert("relative_path".to_string(), rel_display.clone());
    metadata.insert("extension".to_string(), ext.clone());

    let mut fm_date: Option<String> = None;
    let mut fm_created_at: Option<String> = None;
    let mut fm_updated_at: Option<String> = None;
    let mut fm_projects: Vec<String> = Vec::new();

    let (kind, raw_title, raw_content, mut tags, wikilinks, symbols) = match file_class {
        FileClass::Markdown => {
            let fm = parse_markdown_frontmatter(&raw_text);
            let body = raw_text[fm.body_offset..].trim().to_string();
            let wikilinks = extract_wikilinks(&body);
            let mut md_tags = fm.tags;
            md_tags.extend(extract_hashtags(&body));
            for (k, v) in fm.metadata {
                let (red_v, n) = maybe_redact(&v, ctx.redact_pii);
                *ctx.pii_redactions += n;
                metadata.insert(format!("fm_{k}"), red_v);
            }

            let aliases = dedup_preserve_order(fm.aliases);
            if !aliases.is_empty() {
                metadata.insert("aliases".to_string(), aliases.join(", "));
            }
            let projects = dedup_preserve_order(fm.projects);
            if !projects.is_empty() {
                metadata.insert("project".to_string(), projects.join(", "));
            }
            let related = dedup_preserve_order(fm.related);
            if !related.is_empty() {
                metadata.insert("related".to_string(), related.join(", "));
            }
            let depends_on = dedup_preserve_order(fm.depends_on);
            if !depends_on.is_empty() {
                metadata.insert("depends_on".to_string(), depends_on.join(", "));
            }

            fm_date = fm.date;
            fm_created_at = fm.created_at;
            fm_updated_at = fm.updated_at;
            fm_projects = projects;

            let is_md_ext = matches!(ext.as_str(), "md" | "markdown");
            let is_obsidian = is_md_ext
                && (scope.is_obsidian_vault
                    || !wikilinks.is_empty()
                    || (fm.has_frontmatter && (fm.has_obsidian_keys || !md_tags.is_empty())));
            let doc_kind = if is_obsidian {
                md_tags.push("obsidian".to_string());
                BrainDocKind::ObsidianNote
            } else {
                md_tags.push("markdown".to_string());
                if !is_md_ext && !ext.is_empty() {
                    md_tags.push(ext.clone());
                }
                BrainDocKind::Markdown
            };

            let title = fm
                .title
                .or_else(|| extract_markdown_h1(&body))
                .unwrap_or_else(|| file_stem.clone());

            (doc_kind, title, body, md_tags, wikilinks, Vec::new())
        }
        FileClass::Code(lang) => {
            let symbols = extract_code_symbols(&raw_text, &ext);
            metadata.insert("language".to_string(), lang.to_string());
            let code_tags = vec!["code".to_string(), lang.to_string()];
            (
                BrainDocKind::CodeFile,
                rel_display.clone(),
                raw_text,
                code_tags,
                Vec::new(),
                symbols,
            )
        }
        FileClass::Tabular(delimiter) => {
            let (formatted, headers, row_count) = format_delimited_for_rag(&raw_text, delimiter);
            if !headers.is_empty() {
                metadata.insert("columns".to_string(), headers.join(", "));
                metadata.insert("row_count".to_string(), row_count.to_string());
            }
            let tab_tag = if ext == "tsv" { "tsv" } else { "csv" };
            (
                BrainDocKind::PlainText,
                rel_display.clone(),
                formatted,
                vec![tab_tag.to_string()],
                Vec::new(),
                Vec::new(),
            )
        }
        FileClass::PlainText => (
            BrainDocKind::PlainText,
            rel_display.clone(),
            raw_text,
            vec!["text".to_string()],
            Vec::new(),
            Vec::new(),
        ),
        FileClass::Json => {
            if ext == "jsonl" {
                let (sanitized, valid_count, skipped_count) = sanitize_jsonl_for_ingest(&raw_text);
                if valid_count > 0 {
                    metadata.insert("valid_records".to_string(), valid_count.to_string());
                }
                if skipped_count > 0 {
                    metadata.insert("skipped_records".to_string(), skipped_count.to_string());
                    ctx.warnings.push(format!(
                        "skipped {skipped_count} malformed or oversized JSONL line(s) in {}",
                        file_path.display()
                    ));
                }
                (
                    BrainDocKind::JsonData,
                    rel_display.clone(),
                    sanitized,
                    vec!["jsonl".to_string()],
                    Vec::new(),
                    Vec::new(),
                )
            } else {
                (
                    BrainDocKind::JsonData,
                    rel_display.clone(),
                    raw_text,
                    vec!["json".to_string()],
                    Vec::new(),
                    Vec::new(),
                )
            }
        }
        FileClass::Html => {
            let html_title = extract_html_title(&raw_text).unwrap_or_else(|| file_stem.clone());
            let text = strip_html_to_text(&raw_text);
            (
                BrainDocKind::HtmlPage,
                html_title,
                text,
                vec!["html".to_string()],
                Vec::new(),
                Vec::new(),
            )
        }
    };

    let (content, content_red) = maybe_redact(raw_content.trim(), ctx.redact_pii);
    *ctx.pii_redactions += content_red;
    if content.trim().is_empty() {
        return None;
    }

    let (title, title_red) = maybe_redact(raw_title.trim(), ctx.redact_pii);
    *ctx.pii_redactions += title_red;

    if scope.is_obsidian_vault && !tags.iter().any(|t| t == "obsidian") {
        tags.push("obsidian".to_string());
    }

    let project_tags: Vec<String> = fm_projects
        .iter()
        .map(|p| normalize_project_tag_name(p))
        .filter(|s| !s.is_empty())
        .collect();
    if !project_tags.is_empty() {
        for norm in project_tags {
            tags.push(format!("project:{norm}"));
        }
    } else if let Some(root_name) = scope
        .root_dir
        .and_then(|r| r.file_name())
        .map(OsStr::to_string_lossy)
    {
        let norm = normalize_project_tag_name(&root_name);
        if !norm.is_empty() {
            tags.push(format!("project:{norm}"));
        }
    }

    if let Some((repo, branch)) = scope.git_context {
        metadata.insert("git_repo".to_string(), repo.clone());
        metadata.insert("git_branch".to_string(), branch.clone());
        let norm_branch = normalize_project_tag_name(branch);
        if !norm_branch.is_empty() {
            tags.push(format!("branch:{norm_branch}"));
        }
    }

    let (file_created, file_updated) = file_timestamps(&meta, ctx.now_iso);
    let created_at = fm_created_at
        .or_else(|| fm_date.clone())
        .unwrap_or(file_created);
    let updated_at = fm_updated_at.or(fm_date).unwrap_or(file_updated);
    let canon_str = file_path.to_string_lossy().to_string();
    let source = match kind {
        BrainDocKind::ObsidianNote => "file:obsidian".to_string(),
        BrainDocKind::CodeFile => format!("file:code:{ext}"),
        _ => format!("file:{ext}"),
    };

    Some(BrainDocument {
        id: stable_doc_id("file", &canon_str),
        title: if title.is_empty() { file_stem } else { title },
        content,
        kind,
        namespace: ctx.namespace.to_string(),
        source,
        source_path: Some(canon_str),
        tags: dedup_sorted_strings(tags),
        wikilinks,
        symbols,
        created_at,
        updated_at,
        content_hash: String::new(),
        metadata,
    })
}

#[derive(Debug, Clone, Copy)]
enum FileClass {
    Markdown,
    Code(&'static str),
    Tabular(char),
    PlainText,
    Json,
    Html,
}

fn classify_file(file_path: &Path) -> Option<(FileClass, String)> {
    let file_name_lower = file_path
        .file_name()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    if file_name_lower.ends_with(".env.example") {
        return Some((FileClass::Code("env"), "env.example".to_string()));
    }
    if file_name_lower == "dockerfile"
        || file_name_lower == ".dockerfile"
        || file_name_lower.starts_with("dockerfile.")
    {
        return Some((FileClass::Code("dockerfile"), "dockerfile".to_string()));
    }
    if file_name_lower == "makefile" || file_name_lower == "gnumakefile" {
        return Some((FileClass::Code("makefile"), "makefile".to_string()));
    }

    let ext = file_path
        .extension()
        .and_then(OsStr::to_str)
        .map(str::to_ascii_lowercase)
        .unwrap_or_default();

    classify_extension(&ext).map(|class| (class, ext))
}

fn classify_extension(ext: &str) -> Option<FileClass> {
    match ext {
        "md" | "markdown" | "mdx" | "rst" | "org" | "adoc" => Some(FileClass::Markdown),
        "rs" => Some(FileClass::Code("rust")),
        "py" => Some(FileClass::Code("python")),
        "js" | "jsx" => Some(FileClass::Code("javascript")),
        "ts" | "tsx" => Some(FileClass::Code("typescript")),
        "go" => Some(FileClass::Code("go")),
        "java" => Some(FileClass::Code("java")),
        "c" | "h" => Some(FileClass::Code("c")),
        "cpp" => Some(FileClass::Code("cpp")),
        "sh" => Some(FileClass::Code("shell")),
        "toml" => Some(FileClass::Code("toml")),
        "yaml" | "yml" => Some(FileClass::Code("yaml")),
        "sql" => Some(FileClass::Code("sql")),
        "dockerfile" => Some(FileClass::Code("dockerfile")),
        "txt" => Some(FileClass::PlainText),
        "csv" => Some(FileClass::Tabular(',')),
        "tsv" => Some(FileClass::Tabular('\t')),
        "json" | "jsonl" => Some(FileClass::Json),
        "html" | "htm" => Some(FileClass::Html),
        _ => None,
    }
}

fn read_text_file_safe(path: &Path, max_bytes: u64) -> Result<ReadFileOutcome> {
    if path_contains_nul(path) {
        bail!("refusing to read path containing NUL byte");
    }
    let meta = fs::symlink_metadata(path)?;
    if meta.file_type().is_symlink() || !meta.is_file() {
        return Ok(ReadFileOutcome::SkippedSymlink);
    }
    let effective_max = if max_bytes > 0 {
        max_bytes.min(MAX_HARD_TEXT_FILE_BYTES)
    } else {
        MAX_HARD_TEXT_FILE_BYTES
    };
    if meta.len() > effective_max {
        return Ok(ReadFileOutcome::SkippedTooLarge(meta.len()));
    }

    let mut file = File::open(path)?;
    let mut probe = [0u8; BINARY_SNIFF_BYTES];
    let mut n = 0usize;
    while n < BINARY_SNIFF_BYTES {
        match file.read(&mut probe[n..]) {
            Ok(0) => break,
            Ok(k) => n += k,
            Err(err) if err.kind() == ErrorKind::Interrupted => continue,
            Err(err) => return Err(err.into()),
        }
    }
    if probe[..n].contains(&0) {
        return Ok(ReadFileOutcome::SkippedBinary);
    }

    let mut bytes = Vec::with_capacity(usize::try_from(meta.len()).unwrap_or(n).min(64 * 1024));
    bytes.extend_from_slice(&probe[..n]);

    let remaining = effective_max.saturating_sub(n as u64);
    let mut limited = file.take(remaining.saturating_add(1));
    limited.read_to_end(&mut bytes)?;
    if bytes.len() as u64 > effective_max {
        return Ok(ReadFileOutcome::SkippedTooLarge(bytes.len() as u64));
    }
    if bytes.contains(&0) {
        return Ok(ReadFileOutcome::SkippedBinary);
    }

    let text = match String::from_utf8(bytes) {
        Ok(s) => s,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    };
    let clean = text
        .strip_prefix('\u{feff}')
        .map(str::to_string)
        .unwrap_or(text);
    Ok(ReadFileOutcome::Text(clean))
}

// ============================================================================
// Markdown & Obsidian Parsing (Frontmatter, [[wikilinks]], #tags)
// ============================================================================

fn parse_markdown_frontmatter(raw: &str) -> ParsedFrontmatter {
    let mut out = ParsedFrontmatter::default();
    let Some(first_line_end) = raw.find('\n') else {
        return out;
    };
    if raw[..first_line_end].trim_end_matches('\r') != "---" {
        return out;
    }

    let mut pos = first_line_end + 1;
    let mut fm_lines: Vec<&str> = Vec::new();
    let mut fm_bytes = 0usize;
    let mut closed = false;

    while pos < raw.len() {
        let next_nl = raw[pos..].find('\n').map(|i| pos + i);
        let line_end = next_nl.unwrap_or(raw.len());
        let line = raw[pos..line_end].trim_end_matches('\r');
        pos = next_nl.map(|i| i + 1).unwrap_or(raw.len());

        if line == "---" || line == "..." {
            closed = true;
            break;
        }
        fm_bytes = fm_bytes.saturating_add(line.len().saturating_add(1));
        if fm_lines.len() >= MAX_FRONTMATTER_LINES || fm_bytes > MAX_FRONTMATTER_BYTES {
            return out;
        }
        fm_lines.push(line);
    }

    if !closed {
        return out;
    }

    out.has_frontmatter = true;
    out.body_offset = pos;

    let mut active_list: Option<ActiveYamlList> = None;

    for line in fm_lines {
        let trimmed = line.trim();
        if trimmed.is_empty() || trimmed.starts_with('#') {
            continue;
        }

        if let (Some(raw_item), Some(list_kind)) = (trimmed.strip_prefix("- "), active_list) {
            let item = strip_yaml_inline_comment(raw_item);
            if item.is_empty() {
                continue;
            }
            match list_kind {
                ActiveYamlList::Tags => {
                    if out.tags.len() < MAX_FRONTMATTER_LIST_ITEMS {
                        let tag = clean_yaml_tag(item);
                        if !tag.is_empty() {
                            out.tags.push(tag);
                        }
                    }
                }
                ActiveYamlList::Aliases => {
                    out.has_obsidian_keys = true;
                    if out.aliases.len() < MAX_FRONTMATTER_LIST_ITEMS {
                        let val = clean_yaml_value(item);
                        if !val.is_empty() {
                            out.aliases.push(val);
                        }
                    }
                }
                ActiveYamlList::Project => {
                    if out.projects.len() < MAX_FRONTMATTER_LIST_ITEMS {
                        let val = clean_yaml_value(item);
                        if !val.is_empty() {
                            out.projects.push(val);
                        }
                    }
                }
                ActiveYamlList::Related => {
                    if out.related.len() < MAX_FRONTMATTER_LIST_ITEMS {
                        let val = clean_yaml_value(item);
                        if !val.is_empty() {
                            out.related.push(val);
                        }
                    }
                }
                ActiveYamlList::DependsOn => {
                    if out.depends_on.len() < MAX_FRONTMATTER_LIST_ITEMS {
                        let val = clean_yaml_value(item);
                        if !val.is_empty() {
                            out.depends_on.push(val);
                        }
                    }
                }
                ActiveYamlList::CssClasses => {
                    out.has_obsidian_keys = true;
                }
            }
            continue;
        }

        active_list = None;

        let Some((raw_key, raw_val)) = trimmed.split_once(':') else {
            continue;
        };
        let key = raw_key.trim().to_ascii_lowercase();
        if key.is_empty() || key.len() > MAX_FRONTMATTER_KEY_BYTES {
            continue;
        }
        let val = strip_yaml_inline_comment(raw_val);

        match key.as_str() {
            "title" => {
                let cleaned = unquote_yaml_scalar(val);
                if !cleaned.is_empty() {
                    out.title = Some(truncate_chars(&cleaned, MAX_FRONTMATTER_SCALAR_CHARS));
                }
            }
            "date" => {
                if let Some(ts) = parse_iso8601_timestamp(val) {
                    out.date = Some(ts);
                }
                let cleaned = unquote_yaml_scalar(val);
                if !cleaned.is_empty()
                    && cleaned.len() <= 200
                    && out.metadata.len() < MAX_FRONTMATTER_META_KEYS
                {
                    out.metadata.insert(key, cleaned);
                }
            }
            "created" | "created_at" => {
                if let Some(ts) = parse_iso8601_timestamp(val) {
                    out.created_at = Some(ts);
                }
                let cleaned = unquote_yaml_scalar(val);
                if !cleaned.is_empty()
                    && cleaned.len() <= 200
                    && out.metadata.len() < MAX_FRONTMATTER_META_KEYS
                {
                    out.metadata.insert(key, cleaned);
                }
            }
            "updated" | "updated_at" | "modified" => {
                if let Some(ts) = parse_iso8601_timestamp(val) {
                    out.updated_at = Some(ts);
                }
                let cleaned = unquote_yaml_scalar(val);
                if !cleaned.is_empty()
                    && cleaned.len() <= 200
                    && out.metadata.len() < MAX_FRONTMATTER_META_KEYS
                {
                    out.metadata.insert(key, cleaned);
                }
            }
            "tags" | "tag" => {
                out.has_obsidian_keys = true;
                if val.is_empty() {
                    active_list = Some(ActiveYamlList::Tags);
                } else {
                    let rem = MAX_FRONTMATTER_LIST_ITEMS.saturating_sub(out.tags.len());
                    out.tags
                        .extend(parse_inline_yaml_list(val).into_iter().take(rem));
                }
            }
            "aliases" | "alias" => {
                out.has_obsidian_keys = true;
                if val.is_empty() {
                    active_list = Some(ActiveYamlList::Aliases);
                } else {
                    let rem = MAX_FRONTMATTER_LIST_ITEMS.saturating_sub(out.aliases.len());
                    out.aliases
                        .extend(parse_inline_yaml_values(val).into_iter().take(rem));
                }
            }
            "cssclasses" | "cssclass" => {
                out.has_obsidian_keys = true;
                if val.is_empty() {
                    active_list = Some(ActiveYamlList::CssClasses);
                }
            }
            "project" | "projects" => {
                if val.is_empty() {
                    active_list = Some(ActiveYamlList::Project);
                } else {
                    let rem = MAX_FRONTMATTER_LIST_ITEMS.saturating_sub(out.projects.len());
                    out.projects
                        .extend(parse_inline_yaml_values(val).into_iter().take(rem));
                }
            }
            "related" | "related_to" => {
                if val.is_empty() {
                    active_list = Some(ActiveYamlList::Related);
                } else {
                    let rem = MAX_FRONTMATTER_LIST_ITEMS.saturating_sub(out.related.len());
                    out.related
                        .extend(parse_inline_yaml_values(val).into_iter().take(rem));
                }
            }
            "depends_on" | "depends-on" => {
                if val.is_empty() {
                    active_list = Some(ActiveYamlList::DependsOn);
                } else {
                    let rem = MAX_FRONTMATTER_LIST_ITEMS.saturating_sub(out.depends_on.len());
                    out.depends_on
                        .extend(parse_inline_yaml_values(val).into_iter().take(rem));
                }
            }
            "said" | "quote" | "source" | "replaces" | "supersedes" => {
                let cleaned = unquote_yaml_scalar(val);
                if !cleaned.is_empty() && out.metadata.len() < MAX_FRONTMATTER_META_KEYS {
                    out.metadata
                        .insert(key, truncate_chars(&cleaned, MAX_FRONTMATTER_SCALAR_CHARS));
                }
            }
            _ => {
                if !val.is_empty()
                    && val.len() <= 200
                    && out.metadata.len() < MAX_FRONTMATTER_META_KEYS
                    && key
                        .chars()
                        .all(|c| c.is_ascii_alphanumeric() || matches!(c, '_' | '-'))
                {
                    let cleaned = unquote_yaml_scalar(val);
                    if !cleaned.is_empty() {
                        out.metadata.insert(key, cleaned);
                    }
                }
            }
        }
    }

    out
}

fn parse_iso8601_timestamp(raw: &str) -> Option<String> {
    let trimmed = unquote_yaml_scalar(raw);
    if trimmed.is_empty() {
        return None;
    }
    if let Ok(dt) = DateTime::parse_from_rfc3339(&trimmed) {
        return Some(dt.with_timezone(&Utc).to_rfc3339());
    }
    if let Ok(dt) = DateTime::parse_from_str(&trimmed, "%Y-%m-%dT%H:%M:%S%z") {
        return Some(dt.with_timezone(&Utc).to_rfc3339());
    }
    for fmt in [
        "%Y-%m-%dT%H:%M:%S%.f",
        "%Y-%m-%d %H:%M:%S%.f",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%d %H:%M:%S",
        "%Y-%m-%dT%H:%M",
        "%Y-%m-%d %H:%M",
    ] {
        if let Ok(ndt) = NaiveDateTime::parse_from_str(&trimmed, fmt) {
            return Some(ndt.and_utc().to_rfc3339());
        }
    }
    if let Ok(date) = NaiveDate::parse_from_str(&trimmed, "%Y-%m-%d") {
        return date
            .and_hms_opt(0, 0, 0)
            .map(|ndt| ndt.and_utc().to_rfc3339());
    }
    None
}

fn clean_yaml_value(s: &str) -> String {
    let unquoted = unquote_yaml_scalar(s);
    if let Some(inner) = unquoted
        .strip_prefix("[[")
        .and_then(|rest| rest.strip_suffix("]]"))
    {
        let without_alias = match inner.split_once('|') {
            Some((before, _)) => before.strip_suffix('\\').unwrap_or(before),
            None => inner,
        };
        without_alias
            .split('#')
            .next()
            .unwrap_or(without_alias)
            .trim()
            .to_string()
    } else {
        unquoted
    }
}

fn parse_inline_yaml_values(val: &str) -> Vec<String> {
    let trimmed = val.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(trimmed);

    let mut items = Vec::new();
    let mut current = String::new();
    let mut quote: Option<char> = None;

    for ch in inner.chars() {
        if items.len() >= MAX_FRONTMATTER_LIST_ITEMS {
            break;
        }
        if let Some(q) = quote {
            current.push(ch);
            if ch == q {
                quote = None;
            }
        } else if ch == '"' || ch == '\'' {
            quote = Some(ch);
            current.push(ch);
        } else if ch == ',' {
            let cleaned = clean_yaml_value(&current);
            if !cleaned.is_empty() {
                items.push(cleaned);
            }
            current.clear();
        } else {
            current.push(ch);
        }
    }

    if items.len() < MAX_FRONTMATTER_LIST_ITEMS {
        let cleaned = clean_yaml_value(&current);
        if !cleaned.is_empty() {
            items.push(cleaned);
        }
    }
    items
}

fn normalize_project_tag_name(raw: &str) -> String {
    let mut out = String::new();
    let mut prev_dash = false;
    for ch in raw.trim().chars() {
        if ch.is_whitespace() {
            if !prev_dash && !out.is_empty() {
                out.push('-');
                prev_dash = true;
            }
        } else {
            for lc in ch.to_lowercase() {
                out.push(lc);
            }
            prev_dash = false;
        }
    }
    out.trim_matches('-').to_string()
}

// ============================================================================
// Bounded JSONL Sanitization & Structured CSV / TSV Row Formatting for RAG
// ============================================================================

fn sanitize_jsonl_for_ingest(raw: &str) -> (String, usize, usize) {
    let mut kept = Vec::new();
    let mut skipped = 0usize;

    for line in raw.lines() {
        let trimmed = line.trim().trim_start_matches('\u{feff}').trim();
        if trimmed.is_empty() {
            continue;
        }
        if trimmed.len() > MAX_INGEST_JSONL_LINE_BYTES || trimmed.contains('\0') {
            skipped += 1;
            continue;
        }
        if kept.len() < MAX_INGEST_JSONL_LINES
            && serde_json::from_str::<serde_json::Value>(trimmed).is_ok()
        {
            kept.push(trimmed);
        } else {
            skipped += 1;
        }
    }

    let valid_count = kept.len();
    (kept.join("\n"), valid_count, skipped)
}

fn parse_delimited_rows(raw: &str, delimiter: char) -> Vec<Vec<String>> {
    let mut rows: Vec<Vec<String>> = Vec::new();
    let mut row: Vec<String> = Vec::new();
    let mut field = String::new();
    let mut field_truncated = false;
    let mut in_quotes = false;
    let mut at_field_start = true;
    let mut chars = raw.chars().peekable();

    while let Some(ch) = chars.next() {
        if rows.len() >= MAX_CSV_ROWS {
            break;
        }

        if in_quotes {
            if ch == '"' {
                if chars.peek() == Some(&'"') {
                    chars.next();
                    if row.len() < MAX_CSV_COLS && field.len() < MAX_CSV_FIELD_BYTES {
                        field.push('"');
                    } else {
                        field_truncated = true;
                    }
                } else {
                    in_quotes = false;
                }
                continue;
            }
            if field_truncated && (ch == '\r' || ch == '\n') {
                // Recover from an unterminated quote bomb at newline once the cell cap is reached.
                if ch == '\r' && chars.peek() == Some(&'\n') {
                    chars.next();
                }
                in_quotes = false;
                if row.len() < MAX_CSV_COLS {
                    row.push(std::mem::take(&mut field));
                } else {
                    field.clear();
                }
                field_truncated = false;
                if row.iter().any(|c| !c.trim().is_empty()) {
                    rows.push(std::mem::take(&mut row));
                } else {
                    row.clear();
                }
                at_field_start = true;
                continue;
            }
            if row.len() < MAX_CSV_COLS && field.len() + ch.len_utf8() <= MAX_CSV_FIELD_BYTES {
                field.push(ch);
            } else {
                field_truncated = true;
            }
            continue;
        }

        if at_field_start && ch == '"' {
            field.clear();
            field_truncated = false;
            in_quotes = true;
            at_field_start = false;
            continue;
        }

        if ch == delimiter {
            if row.len() < MAX_CSV_COLS {
                row.push(std::mem::take(&mut field));
            } else {
                field.clear();
            }
            field_truncated = false;
            at_field_start = true;
        } else if ch == '\r' || ch == '\n' {
            if ch == '\r' && chars.peek() == Some(&'\n') {
                chars.next();
            }
            if row.len() < MAX_CSV_COLS {
                row.push(std::mem::take(&mut field));
            } else {
                field.clear();
            }
            field_truncated = false;
            if row.iter().any(|c| !c.trim().is_empty()) {
                rows.push(std::mem::take(&mut row));
            } else {
                row.clear();
            }
            at_field_start = true;
        } else {
            if !ch.is_whitespace() {
                at_field_start = false;
            }
            if row.len() < MAX_CSV_COLS && field.len() + ch.len_utf8() <= MAX_CSV_FIELD_BYTES {
                field.push(ch);
            } else {
                field_truncated = true;
            }
        }
    }

    if rows.len() < MAX_CSV_ROWS && (!field.is_empty() || !row.is_empty()) {
        if row.len() < MAX_CSV_COLS {
            row.push(field);
        }
        if row.iter().any(|c| !c.trim().is_empty()) {
            rows.push(row);
        }
    }

    rows
}

fn format_delimited_for_rag(raw: &str, delimiter: char) -> (String, Vec<String>, usize) {
    let rows = parse_delimited_rows(raw, delimiter);
    if rows.is_empty() {
        return (
            truncate_utf8_bytes(raw.trim(), MAX_CSV_OUTPUT_BYTES).to_string(),
            Vec::new(),
            0,
        );
    }

    let headers: Vec<String> = rows[0]
        .iter()
        .enumerate()
        .map(|(idx, cell)| {
            let cleaned = truncate_chars(&collapse_inline_whitespace(cell), MAX_CSV_HEADER_CHARS);
            if cleaned.is_empty() {
                format!("col_{}", idx + 1)
            } else {
                cleaned
            }
        })
        .collect();

    let header_line = format!("Columns: {}", headers.join(" | "));
    if rows.len() == 1 {
        return (header_line, headers, 0);
    }

    let mut out = String::with_capacity(raw.len().min(MAX_CSV_OUTPUT_BYTES));
    out.push_str(&header_line);
    let mut row_count = 0usize;

    for row in &rows[1..] {
        let mut pairs = Vec::with_capacity(row.len());
        for (idx, cell) in row.iter().enumerate() {
            let val = collapse_inline_whitespace(cell);
            if val.is_empty() {
                continue;
            }
            if let Some(col) = headers.get(idx) {
                pairs.push(format!("{col}: {val}"));
            } else {
                pairs.push(format!("col_{}: {val}", idx + 1));
            }
        }
        if pairs.is_empty() {
            continue;
        }
        let line = pairs.join(" | ");
        let sep = if row_count == 0 { "\n\n" } else { "\n" };
        if out.len() + sep.len() + line.len() > MAX_CSV_OUTPUT_BYTES {
            break;
        }
        out.push_str(sep);
        out.push_str(&line);
        row_count += 1;
    }

    (out, headers, row_count)
}

fn strip_yaml_inline_comment(raw: &str) -> &str {
    let trimmed = raw.trim();
    let mut quote: Option<char> = None;
    let mut escaped = false;
    let mut prev: Option<char> = None;
    let mut chars = trimmed.char_indices().peekable();

    while let Some((idx, ch)) = chars.next() {
        if let Some(q) = quote {
            if q == '"' {
                if escaped {
                    escaped = false;
                } else if ch == '\\' {
                    escaped = true;
                } else if ch == '"' {
                    quote = None;
                }
            } else if ch == '\'' {
                if chars.peek().is_some_and(|&(_, next_ch)| next_ch == '\'') {
                    chars.next();
                } else {
                    quote = None;
                }
            }
            prev = Some(ch);
            continue;
        }

        match ch {
            '"' | '\'' if prev.is_none_or(|p| p.is_whitespace() || matches!(p, '[' | ',')) => {
                quote = Some(ch);
            }
            '#' if prev.is_none_or(char::is_whitespace) => {
                return trimmed[..idx].trim_end();
            }
            _ => {}
        }
        prev = Some(ch);
    }

    trimmed
}

fn unquote_yaml_scalar(s: &str) -> String {
    let trimmed = s.trim();
    if let Some(inner) = trimmed
        .strip_prefix('"')
        .and_then(|rest| rest.strip_suffix('"'))
        .or_else(|| {
            trimmed
                .strip_prefix('\'')
                .and_then(|rest| rest.strip_suffix('\''))
        })
    {
        inner.trim().to_string()
    } else {
        trimmed.to_string()
    }
}

fn clean_yaml_tag(s: &str) -> String {
    let unquoted = unquote_yaml_scalar(s);
    unquoted.trim_start_matches('#').trim().to_string()
}

fn parse_inline_yaml_list(val: &str) -> Vec<String> {
    let inner = val
        .trim()
        .strip_prefix('[')
        .and_then(|s| s.strip_suffix(']'))
        .unwrap_or(val);
    inner
        .split(',')
        .map(clean_yaml_tag)
        .filter(|s| !s.is_empty())
        .take(MAX_FRONTMATTER_LIST_ITEMS)
        .collect()
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FenceLineAction {
    Visible,
    Skip,
}

fn parse_fence_prefix(trimmed_line: &str) -> Option<(char, usize, &str)> {
    let fence_char = trimmed_line.chars().next()?;
    if fence_char != '`' && fence_char != '~' {
        return None;
    }
    let count = trimmed_line
        .bytes()
        .take_while(|&b| b == fence_char as u8)
        .count();
    if count < 3 {
        return None;
    }
    Some((fence_char, count, &trimmed_line[count..]))
}

fn classify_fence_line(
    trimmed_line: &str,
    active_fence: &mut Option<(char, usize)>,
) -> FenceLineAction {
    if let Some((open_char, open_len)) = *active_fence {
        if let Some((ch, count, rest)) = parse_fence_prefix(trimmed_line) {
            if ch == open_char && count >= open_len && rest.trim().is_empty() {
                *active_fence = None;
            }
        }
        return FenceLineAction::Skip;
    }

    let Some((ch, count, rest)) = parse_fence_prefix(trimmed_line) else {
        return FenceLineAction::Visible;
    };

    if ch == '`' {
        // CommonMark §4.5: backtick fence info strings cannot contain backticks, so
        // one-line forms like ```` ```[[fake]]``` ```` are inline code spans, not block openers.
        if rest.contains('`') {
            return FenceLineAction::Visible;
        }
        *active_fence = Some((ch, count));
        return FenceLineAction::Skip;
    }

    // Self-contained one-line tilde fence (e.g. `~~~[[fake]]~~~`) does not open a multi-line block.
    let rest_trimmed = rest.trim_end();
    if rest_trimmed.len() >= count && rest_trimmed.bytes().rev().take(count).all(|b| b == b'~') {
        return FenceLineAction::Skip;
    }

    *active_fence = Some((ch, count));
    FenceLineAction::Skip
}

fn strip_inline_code_spans(line: &str) -> Cow<'_, str> {
    if !line.contains('`') {
        return Cow::Borrowed(line);
    }

    let bytes = line.as_bytes();
    let mut out = String::with_capacity(line.len());
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'`' {
            let run_start = i;
            while i < bytes.len() && bytes[i] == b'`' {
                i += 1;
            }
            let tick_count = i - run_start;

            let mut j = i;
            let mut closed_at = None;
            while j < bytes.len() {
                if bytes[j] == b'`' {
                    let close_start = j;
                    while j < bytes.len() && bytes[j] == b'`' {
                        j += 1;
                    }
                    if j - close_start == tick_count {
                        closed_at = Some(j);
                        break;
                    }
                } else {
                    j += 1;
                }
            }

            if let Some(end) = closed_at {
                out.push(' ');
                i = end;
            } else {
                out.push_str(&line[run_start..i]);
            }
        } else {
            let Some(ch) = line[i..].chars().next() else {
                break;
            };
            out.push(ch);
            i += ch.len_utf8();
        }
    }

    Cow::Owned(out)
}

fn extract_markdown_h1(body: &str) -> Option<String> {
    let mut active_fence: Option<(char, usize)> = None;
    for line in body.lines() {
        let trimmed = line.trim_start();
        if classify_fence_line(trimmed, &mut active_fence) == FenceLineAction::Skip {
            continue;
        }
        if let Some(rest) = trimmed.strip_prefix("# ") {
            let title = rest.trim().trim_end_matches('#').trim();
            if !title.is_empty() {
                return Some(title.to_string());
            }
        }
    }
    None
}

fn strip_fenced_code_blocks(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut active_fence: Option<(char, usize)> = None;
    for line in text.lines() {
        if classify_fence_line(line.trim_start(), &mut active_fence) == FenceLineAction::Visible {
            out.push_str(line);
            out.push('\n');
        }
    }
    out
}

fn extract_wikilinks(text: &str) -> Vec<String> {
    let visible = strip_fenced_code_blocks(text);
    let mut links = BTreeSet::new();

    for line in visible.lines() {
        let clean_line = strip_inline_code_spans(line);
        let mut cursor: &str = clean_line.as_ref();

        while let Some(open) = cursor.find("[[") {
            let after_open = &cursor[open + 2..];
            let Some(close) = after_open.find("]]") else {
                break;
            };
            let inner = &after_open[..close];
            if !inner.contains('[') {
                let without_alias = match inner.split_once('|') {
                    Some((before, _)) => before.strip_suffix('\\').unwrap_or(before),
                    None => inner,
                };
                let target = without_alias
                    .split('#')
                    .next()
                    .unwrap_or(without_alias)
                    .trim();
                if !target.is_empty() {
                    links.insert(target.to_string());
                }
            }
            cursor = &after_open[close + 2..];
        }
    }

    links.into_iter().collect()
}

fn extract_hashtags(text: &str) -> Vec<String> {
    let visible = strip_fenced_code_blocks(text);
    let mut tags = BTreeSet::new();

    for raw_line in visible.lines() {
        let line = strip_inline_code_spans(raw_line);
        let line_str: &str = line.as_ref();
        let mut chars = line_str.char_indices().peekable();
        let mut prev: Option<char> = None;
        let mut prev_prev: Option<char> = None;

        while let Some((idx, ch)) = chars.next() {
            let preceded_by_link_paren = prev == Some('(') && prev_prev == Some(']');
            if ch == '#'
                && !preceded_by_link_paren
                && prev
                    .is_none_or(|p| p.is_whitespace() || matches!(p, '(' | '[' | ',' | ';' | '{'))
                && chars.peek().is_some_and(|&(_, next_ch)| next_ch.is_alphabetic())
            {
                let start = idx + ch.len_utf8();
                let mut end = start;
                prev_prev = prev;
                prev = Some(ch);
                while let Some(&(n_idx, n_ch)) = chars.peek() {
                    if n_ch.is_alphanumeric()
                        || is_hashtag_combining_mark(n_ch)
                        || matches!(n_ch, '_' | '-' | '/')
                    {
                        end = n_idx + n_ch.len_utf8();
                        prev_prev = prev;
                        prev = Some(n_ch);
                        chars.next();
                    } else {
                        break;
                    }
                }
                let tag = line_str[start..end].trim_end_matches(['/', '-', '_']);
                if !tag.is_empty() {
                    tags.insert(tag.to_lowercase());
                }
                continue;
            }
            prev_prev = prev;
            prev = Some(ch);
        }
    }

    tags.into_iter().collect()
}

fn is_hashtag_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0300}'..='\u{036f}'
            | '\u{0e31}'
            | '\u{0e34}'..='\u{0e3a}'
            | '\u{0e47}'..='\u{0e4e}'
            | '\u{0eb1}'
            | '\u{0eb4}'..='\u{0ebc}'
            | '\u{0ec8}'..='\u{0ecd}'
    )
}

// ============================================================================
// Lightweight Code Symbol Extraction
// ============================================================================

fn rust_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"^\s*(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?(?:const\s+)?(?:extern\s+(?:"[^"]*"\s+)?)?(?:fn|struct|enum|trait|type|mod|const|static|macro_rules!)\s+([A-Za-z_][A-Za-z0-9_]*)"#,
        )
        .expect("valid rust symbol regex")
    })
}

fn rust_impl_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:unsafe\s+)?impl(?:<[^>]*>)?\s+(?:[A-Za-z0-9_:]+\s+for\s+)?([A-Za-z_][A-Za-z0-9_]*)",
        )
        .expect("valid rust impl regex")
    })
}

fn python_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*(?:async\s+)?(?:def|class)\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("valid python symbol regex")
    })
}

fn jsts_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:export\s+)?(?:default\s+)?(?:declare\s+)?(?:async\s+)?(?:function\*?|class|interface|type|enum)\s+([A-Za-z_$][A-Za-z0-9_$]*)",
        )
        .expect("valid jsts symbol regex")
    })
}

fn jsts_arrow_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:export\s+)?(?:const|let|var)\s+([A-Za-z_$][A-Za-z0-9_$]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[A-Za-z_$][A-Za-z0-9_$]*)\s*=>",
        )
        .expect("valid jsts arrow regex")
    })
}

fn go_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:func\s+(?:\([^)]*\)\s*)?|type\s+)([A-Za-z_][A-Za-z0-9_]*)",
        )
        .expect("valid go symbol regex")
    })
}

fn java_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:(?:public|private|protected|static|final|abstract|sealed|non-sealed)\s+)*(?:class|interface|enum|record)\s+([A-Za-z_][A-Za-z0-9_]*)",
        )
        .expect("valid java symbol regex")
    })
}

fn c_cpp_type_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:typedef\s+)?(?:struct|enum|class|union|namespace)\s+([A-Za-z_][A-Za-z0-9_]*)",
        )
        .expect("valid c/cpp type regex")
    })
}

fn c_cpp_define_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^\s*#\s*define\s+([A-Za-z_][A-Za-z0-9_]*)")
            .expect("valid c/cpp define regex")
    })
}

fn c_cpp_func_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^(?:static\s+|inline\s+|extern\s+)*[A-Za-z_][A-Za-z0-9_:*\s&<>]*?\b([A-Za-z_][A-Za-z0-9_]*)\s*\([^;]*\)\s*\{?\s*$",
        )
        .expect("valid c/cpp func regex")
    })
}

fn shell_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"^\s*(?:function\s+([A-Za-z_][A-Za-z0-9_-]*)|([A-Za-z_][A-Za-z0-9_-]*)\s*\(\s*\))",
        )
        .expect("valid shell symbol regex")
    })
}

fn sql_symbol_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r#"(?i)^\s*create\s+(?:or\s+replace\s+)?(?:temp(?:orary)?\s+)?(?:unique\s+)?(?:table|view|materialized\s+view|function|procedure|index|trigger)\s+(?:if\s+not\s+exists\s+)?([A-Za-z_"`][A-Za-z0-9_."`-]*)"#,
        )
        .expect("valid sql symbol regex")
    })
}

fn toml_section_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r#"^\s*\[{1,2}\s*([A-Za-z0-9_."'-]+)\s*\]{1,2}\s*$"#)
            .expect("valid toml section regex")
    })
}

fn yaml_key_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"^([A-Za-z_][A-Za-z0-9_.-]*)\s*:").expect("valid yaml key regex")
    })
}

fn extract_code_symbols(text: &str, ext: &str) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut symbols = Vec::new();

    fn push_sym(seen: &mut BTreeSet<String>, symbols: &mut Vec<String>, sym: &str) {
        let cleaned = sym.trim_matches(['"', '`', '\'']).trim();
        if cleaned.is_empty() || symbols.len() >= MAX_SYMBOLS_PER_FILE {
            return;
        }
        if seen.insert(cleaned.to_string()) {
            symbols.push(cleaned.to_string());
        }
    }

    for line in text.lines() {
        if symbols.len() >= MAX_SYMBOLS_PER_FILE {
            break;
        }
        match ext {
            "rs" => {
                if let Some(m) = rust_symbol_regex()
                    .captures(line)
                    .and_then(|c| c.get(1))
                    .or_else(|| rust_impl_regex().captures(line).and_then(|c| c.get(1)))
                {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "py" => {
                if let Some(m) = python_symbol_regex().captures(line).and_then(|c| c.get(1)) {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "js" | "jsx" | "ts" | "tsx" => {
                if let Some(m) = jsts_symbol_regex()
                    .captures(line)
                    .and_then(|c| c.get(1))
                    .or_else(|| jsts_arrow_regex().captures(line).and_then(|c| c.get(1)))
                {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "go" => {
                if let Some(m) = go_symbol_regex().captures(line).and_then(|c| c.get(1)) {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "java" => {
                if let Some(m) = java_symbol_regex().captures(line).and_then(|c| c.get(1)) {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "c" | "cpp" | "h" => {
                if let Some(m) = c_cpp_type_regex()
                    .captures(line)
                    .and_then(|c| c.get(1))
                    .or_else(|| c_cpp_define_regex().captures(line).and_then(|c| c.get(1)))
                {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                } else if let Some(m) = c_cpp_func_regex().captures(line).and_then(|c| c.get(1)) {
                    let name = m.as_str();
                    if !matches!(name, "if" | "for" | "while" | "switch" | "return" | "sizeof") {
                        push_sym(&mut seen, &mut symbols, name);
                    }
                }
            }
            "sh" => {
                if let Some(m) = shell_symbol_regex()
                    .captures(line)
                    .and_then(|c| c.get(1).or_else(|| c.get(2)))
                {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "sql" => {
                if let Some(m) = sql_symbol_regex().captures(line).and_then(|c| c.get(1)) {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "toml" => {
                if let Some(m) = toml_section_regex().captures(line).and_then(|c| c.get(1)) {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            "yaml" | "yml" => {
                if let Some(m) = yaml_key_regex().captures(line).and_then(|c| c.get(1)) {
                    push_sym(&mut seen, &mut symbols, m.as_str());
                }
            }
            _ => {}
        }
    }

    symbols
}

// ============================================================================
// Safe UTF-8 HTML Stripping
// ============================================================================

fn html_title_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)<title[^>]*>(.*?)</title>").expect("valid html title regex")
    })
}

fn html_hidden_blocks_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?is)<!--.*?-->|<script\b[^>]*>.*?</script>|<style\b[^>]*>.*?</style>|<noscript\b[^>]*>.*?</noscript>",
        )
        .expect("valid html hidden blocks regex")
    })
}

fn html_unclosed_hidden_tail_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"(?is)(?:<!--|<script\b|<style\b|<noscript\b).*$")
            .expect("valid html unclosed hidden tail regex")
    })
}

fn extract_html_title(html: &str) -> Option<String> {
    let head = truncate_utf8_bytes(html, MAX_HTML_TITLE_SCAN_BYTES);
    let cap = html_title_regex().captures(head)?;
    let raw = cap.get(1)?.as_str();
    let decoded = decode_html_entities(raw);
    let collapsed = collapse_inline_whitespace(&decoded);
    if collapsed.is_empty() {
        None
    } else {
        Some(truncate_chars(&collapsed, MAX_TITLE_CHARS * 4))
    }
}

fn strip_html_to_text(html: &str) -> String {
    let bounded = truncate_utf8_bytes(html, MAX_HTML_INPUT_BYTES);
    let without_closed = html_hidden_blocks_regex().replace_all(bounded, "\n");
    let cleaned = html_unclosed_hidden_tail_regex().replace_all(&without_closed, "\n");
    let mut raw_text = String::with_capacity(cleaned.len().min(MAX_HTML_OUTPUT_BYTES));
    let mut chars = cleaned.chars().peekable();

    while let Some(ch) = chars.next() {
        if raw_text.len() >= MAX_HTML_OUTPUT_BYTES {
            break;
        }
        if ch != '<' {
            raw_text.push(ch);
            continue;
        }

        let mut tag_name = String::new();
        let mut reading_name = true;
        let mut quote: Option<char> = None;
        let mut tag_chars = 0usize;

        for t_ch in chars.by_ref() {
            tag_chars += 1;
            if tag_chars > MAX_HTML_TAG_CHARS {
                break;
            }
            if let Some(q) = quote {
                if t_ch == q || t_ch == '\n' {
                    quote = None;
                }
                continue;
            }
            if t_ch == '"' || t_ch == '\'' {
                quote = Some(t_ch);
                reading_name = false;
                continue;
            }
            if t_ch == '>' {
                break;
            }
            if reading_name {
                if t_ch == '/' && tag_name.is_empty() {
                    continue;
                }
                if t_ch.is_ascii_alphanumeric() {
                    tag_name.push(t_ch.to_ascii_lowercase());
                } else {
                    reading_name = false;
                }
            }
        }

        if is_block_html_tag(&tag_name) && !raw_text.ends_with('\n') {
            raw_text.push('\n');
        }
    }

    let decoded = decode_html_entities(&raw_text);
    let normalized = normalize_multiline_text(&decoded);
    truncate_utf8_bytes(&normalized, MAX_HTML_OUTPUT_BYTES).to_string()
}

fn is_block_html_tag(tag: &str) -> bool {
    matches!(
        tag,
        "p" | "div"
            | "br"
            | "hr"
            | "li"
            | "ul"
            | "ol"
            | "tr"
            | "td"
            | "th"
            | "table"
            | "h1"
            | "h2"
            | "h3"
            | "h4"
            | "h5"
            | "h6"
            | "section"
            | "article"
            | "header"
            | "footer"
            | "nav"
            | "main"
            | "aside"
            | "blockquote"
            | "pre"
            | "title"
    )
}

fn decode_html_entities(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    let mut cursor = input;

    while let Some(amp) = cursor.find('&') {
        out.push_str(&cursor[..amp]);
        let rest = &cursor[amp + 1..];
        if let Some(semi) = rest.find(';').filter(|&i| i <= 12) {
            let entity = &rest[..semi];
            if let Some(decoded) = decode_single_entity(entity) {
                out.push_str(&decoded);
                cursor = &rest[semi + 1..];
                continue;
            }
        }
        out.push('&');
        cursor = rest;
    }
    out.push_str(cursor);
    out
}

fn decode_single_entity(entity: &str) -> Option<String> {
    match entity {
        "amp" => Some("&".to_string()),
        "lt" => Some("<".to_string()),
        "gt" => Some(">".to_string()),
        "quot" => Some("\"".to_string()),
        "apos" | "#39" => Some("'".to_string()),
        "nbsp" => Some(" ".to_string()),
        _ => {
            let num = entity.strip_prefix('#')?;
            let code = if let Some(hex_str) =
                num.strip_prefix('x').or_else(|| num.strip_prefix('X'))
            {
                u32::from_str_radix(hex_str, 16).ok()?
            } else {
                num.parse::<u32>().ok()?
            };
            if code == 0 || (code < 0x20 && !matches!(code, 0x09 | 0x0A | 0x0D)) {
                return None;
            }
            char::from_u32(code).map(|c| c.to_string())
        }
    }
}

fn normalize_multiline_text(text: &str) -> String {
    let mut lines = Vec::new();
    let mut prev_blank = true;

    for raw_line in text.lines() {
        let collapsed = collapse_inline_whitespace(raw_line);
        if collapsed.is_empty() {
            if !prev_blank {
                lines.push(String::new());
                prev_blank = true;
            }
        } else {
            lines.push(collapsed);
            prev_blank = false;
        }
    }

    while lines.last().is_some_and(String::is_empty) {
        lines.pop();
    }
    lines.join("\n")
}

// ============================================================================
// General Utilities
// ============================================================================

pub(crate) fn path_contains_nul(path: &Path) -> bool {
    path.as_os_str().as_encoded_bytes().contains(&0)
}

fn has_path_traversal(raw: &str) -> bool {
    raw.split(['/', '\\']).any(|seg| seg == "..")
}

pub(crate) fn is_safe_record_id(id: &str) -> bool {
    let trimmed = id.trim();
    !trimmed.is_empty()
        && trimmed.len() <= MAX_DOC_ID_BYTES
        && !trimmed.contains('\0')
        && !trimmed.chars().any(char::is_control)
        && !trimmed.contains('/')
        && !trimmed.contains('\\')
        && !has_path_traversal(trimmed)
}

pub(crate) fn is_safe_source_path(path: &str) -> bool {
    !path.contains('\0') && !path.chars().any(char::is_control) && !has_path_traversal(path)
}

pub(crate) fn strip_nul_bytes(s: String) -> String {
    if s.contains('\0') {
        s.replace('\0', "")
    } else {
        s
    }
}

pub(crate) fn truncate_utf8_bytes(s: &str, max_bytes: usize) -> &str {
    if s.len() <= max_bytes {
        return s;
    }
    let mut end = max_bytes;
    while end > 0 && !s.is_char_boundary(end) {
        end -= 1;
    }
    while end > 0 {
        let Some(next_ch) = s[end..].chars().next() else {
            break;
        };
        if is_hashtag_combining_mark(next_ch) {
            let Some((prev_idx, _)) = s[..end].char_indices().next_back() else {
                break;
            };
            end = prev_idx;
        } else {
            break;
        }
    }
    &s[..end]
}

fn normalize_namespace(ns: &str) -> String {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        "default".to_string()
    } else {
        trimmed.to_string()
    }
}

fn maybe_redact(text: &str, redact_pii: bool) -> (String, usize) {
    if !redact_pii {
        return (text.to_string(), 0);
    }
    let (after_secrets, sec_n) = redact_secrets(text);
    let (after_pii, pii_n) = scrub_pii(&after_secrets);
    (after_pii, sec_n + pii_n)
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

fn stable_doc_id(prefix: &str, key: &str) -> String {
    let digest = sha256_hex(key);
    format!("{prefix}_{}", &digest[..20])
}

fn compute_doc_content_hash(doc: &BrainDocument) -> String {
    let mut hasher = Sha256::new();
    hasher.update(doc.kind.as_str().as_bytes());
    hasher.update(b"\0");
    hasher.update(doc.namespace.as_bytes());
    hasher.update(b"\0");
    hasher.update(doc.title.as_bytes());
    hasher.update(b"\0");
    hasher.update(doc.source.as_bytes());
    hasher.update(b"\0");
    if let Some(sp) = &doc.source_path {
        hasher.update(sp.as_bytes());
    }
    hasher.update(b"\0");
    for tag in &doc.tags {
        hasher.update(tag.as_bytes());
        hasher.update(b",");
    }
    hasher.update(b"\0");
    for link in &doc.wikilinks {
        hasher.update(link.as_bytes());
        hasher.update(b",");
    }
    hasher.update(b"\0");
    for sym in &doc.symbols {
        hasher.update(sym.as_bytes());
        hasher.update(b",");
    }
    hasher.update(b"\0");
    for (k, v) in &doc.metadata {
        hasher.update(k.as_bytes());
        hasher.update(b"=");
        hasher.update(v.as_bytes());
        hasher.update(b"\0");
    }
    hasher.update(b"\0");
    hasher.update(doc.content.as_bytes());
    hex::encode(hasher.finalize())
}

fn dedup_preserve_order(items: Vec<String>) -> Vec<String> {
    let mut seen = BTreeSet::new();
    let mut out = Vec::with_capacity(items.len());
    for item in items {
        let trimmed = item.trim();
        if trimmed.is_empty() {
            continue;
        }
        let owned = trimmed.to_string();
        if seen.insert(owned.clone()) {
            out.push(owned);
        }
    }
    out
}

fn dedup_sorted_strings(items: Vec<String>) -> Vec<String> {
    let set: BTreeSet<String> = items
        .into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect();
    set.into_iter().collect()
}

fn is_skipped_dir(name: &OsStr) -> bool {
    name.to_str()
        .is_some_and(|s| SKIPPED_DIRS.contains(&s))
}

fn is_hidden_file(path: &Path) -> bool {
    path.file_name()
        .and_then(OsStr::to_str)
        .is_some_and(|n| n.starts_with('.'))
}

fn is_jsonl_path(path: &Path) -> bool {
    path.extension()
        .and_then(OsStr::to_str)
        .is_some_and(|e| e.eq_ignore_ascii_case("jsonl"))
}

fn read_sorted_entries(dir: &Path) -> Result<Vec<PathBuf>> {
    let mut paths: Vec<PathBuf> = fs::read_dir(dir)?
        .flatten()
        .map(|e| e.path())
        .collect();
    paths.sort();
    Ok(paths)
}

fn list_jsonl_files_sorted(dir: &Path) -> Vec<PathBuf> {
    let Ok(entries) = read_sorted_entries(dir) else {
        return Vec::new();
    };
    entries
        .into_iter()
        .filter(|p| {
            fs::symlink_metadata(p)
                .is_ok_and(|m| !m.file_type().is_symlink() && m.is_file())
                && is_jsonl_path(p)
                && !is_hidden_file(p)
        })
        .collect()
}

fn file_timestamps(meta: &fs::Metadata, fallback_now: &str) -> (String, String) {
    let updated_at = meta
        .modified()
        .ok()
        .map(system_time_to_rfc3339)
        .unwrap_or_else(|| fallback_now.to_string());
    let created_at = meta
        .created()
        .ok()
        .map(system_time_to_rfc3339)
        .unwrap_or_else(|| updated_at.clone());
    (created_at, updated_at)
}

fn system_time_to_rfc3339(time: SystemTime) -> String {
    let dt: DateTime<Utc> = time.into();
    dt.to_rfc3339()
}

fn first_non_empty_line(text: &str) -> Option<String> {
    text.lines()
        .map(str::trim)
        .find(|l| !l.is_empty())
        .map(str::to_string)
}

fn collapse_inline_whitespace(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::MemoryKind;
    use crate::types::{AsrRecord, MessageRecord, OcrRecord, ToolCallRecord};
    use tempfile::tempdir;

    fn test_paths() -> (tempfile::TempDir, StorePaths) {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().join("store"));
        paths.ensure_dirs().unwrap();
        (dir, paths)
    }

    #[test]
    fn test_store_file_paths_and_empty_loads() {
        let (_dir, paths) = test_paths();
        assert_eq!(documents_file(&paths), paths.brain.join("documents.jsonl"));
        assert_eq!(chunks_file(&paths), paths.brain.join("chunks.jsonl"));
        assert!(load_documents(&paths).unwrap().is_empty());
        assert!(load_chunks(&paths).unwrap().is_empty());
    }

    #[test]
    fn test_load_documents_skips_malformed_lines() {
        let (_dir, paths) = test_paths();
        let valid = BrainDocument {
            id: "file_123".to_string(),
            title: "Valid".to_string(),
            content: "Hello สวัสดี".to_string(),
            kind: BrainDocKind::PlainText,
            namespace: "default".to_string(),
            source: "file:txt".to_string(),
            source_path: None,
            tags: vec!["text".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-01-01T00:00:00Z".to_string(),
            updated_at: "2026-01-01T00:00:00Z".to_string(),
            content_hash: "abc".to_string(),
            metadata: BTreeMap::new(),
        };
        let payload = format!(
            "\u{feff}{}\n{{corrupted json\n\n",
            serde_json::to_string(&valid).unwrap()
        );
        fs::write(documents_file(&paths), payload).unwrap();

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].id, "file_123");
        assert_eq!(docs[0].content, "Hello สวัสดี");
    }

    #[test]
    fn test_ingest_sessions_memories_ocr_asr_and_redaction() {
        let (_dir, paths) = test_paths();

        // 1. Session JSONL with secret + email + tool call
        let claude_dir = paths.sessions.join("claude");
        fs::create_dir_all(&claude_dir).unwrap();
        let m1 = MessageRecord {
            source: "claude".to_string(),
            session: "sess-01".to_string(),
            role: "user".to_string(),
            text: concat!("Debug auth with key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456 and alice@example.com").to_string(),
            ts: Some("2026-12-01T10:00:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some("/work/app".to_string()),
            tool_calls: Vec::new(),
        };
        let m2 = MessageRecord {
            source: "claude".to_string(),
            session: "sess-01".to_string(),
            role: "assistant".to_string(),
            text: "Rotated credentials and verified OAuth flow.".to_string(),
            ts: Some("2026-12-01T10:01:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: None,
            tool_calls: vec![ToolCallRecord {
                name: "run_tests".to_string(),
                arguments: "{\"suite\":\"auth\"}".to_string(),
                result: Some("all passed".to_string()),
            }],
        };
        let sess_jsonl = format!(
            "{}\n{}\n",
            serde_json::to_string(&m1).unwrap(),
            serde_json::to_string(&m2).unwrap()
        );
        fs::write(claude_dir.join("sess-01.jsonl"), sess_jsonl).unwrap();

        // 2. Explicit memory in memories.jsonl
        let mem = MemoryItem {
            id: "mem_arch_01".to_string(),
            content: "Always use atomic_write for JSONL stores. See [[Storage Design]].".to_string(),
            title: "Atomic Write Convention".to_string(),
            kind: MemoryKind::Decision,
            namespace: "architecture".to_string(),
            tags: vec!["rust".to_string()],
            source_agent: "codex".to_string(),
            source_ref: Some("src/config.rs".to_string()),
            importance: 0.9,
            pinned: true,
            created_at: "2026-12-02T00:00:00Z".to_string(),
            updated_at: "2026-12-02T00:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 1,
            expires_at: None,
            supersedes: None,
            content_hash: "hash1".to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        fs::write(
            paths.brain.join("memories.jsonl"),
            format!("{}\n", serde_json::to_string(&mem).unwrap()),
        )
        .unwrap();

        // 3. OCR and ASR stores
        let ocr = OcrRecord {
            image: "/scans/receipt_01.png".to_string(),
            text: "ใบเสร็จรับเงิน โรงงานปัญญา ยอดรวม 450 บาท".to_string(),
            source: "receipts".to_string(),
            split: "train".to_string(),
        };
        fs::write(
            paths.ocr.join("ocr.jsonl"),
            format!("{}\n", serde_json::to_string(&ocr).unwrap()),
        )
        .unwrap();

        let asr = AsrRecord {
            audio: "/audio/meeting_01.wav".to_string(),
            text: "สรุปการประชุมระบบ Second Brain และ Hybrid RAG".to_string(),
            duration_sec: Some(12.5),
            lang: Some("th".to_string()),
            source: "meetings".to_string(),
            split: "val".to_string(),
        };
        fs::write(
            paths.asr.join("asr.jsonl"),
            format!("{}\n", serde_json::to_string(&asr).unwrap()),
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "work".to_string(),
            include_sessions: true,
            include_memories: true,
            include_ocr_asr: true,
            redact_pii: true,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.sessions_ingested, 1);
        assert_eq!(report.memories_ingested, 1);
        assert_eq!(report.ocr_asr_ingested, 2);
        assert_eq!(report.documents_added, 4);
        assert_eq!(report.documents_total, 4);
        assert!(report.chunks_total >= 4);
        assert!(report.pii_redactions >= 2);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 4);

        let sess_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::Session)
            .unwrap();
        assert!(!sess_doc.content.contains("sk-proj-"));
        assert!(!sess_doc.content.contains("alice@example.com"));
        assert!(sess_doc.content.contains("[REDACTED]"));
        assert!(sess_doc.content.contains("[EMAIL]"));
        assert!(sess_doc.content.contains("### User"));
        assert!(sess_doc.content.contains("### Assistant"));
        assert!(sess_doc.content.contains("[Tool: run_tests]"));

        let mem_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::Memory)
            .unwrap();
        assert_eq!(mem_doc.namespace, "architecture");
        assert_eq!(mem_doc.wikilinks, vec!["Storage Design".to_string()]);

        let ocr_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::OcrNote)
            .unwrap();
        assert!(ocr_doc.content.contains("โรงงานปัญญา"));

        let asr_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::AsrTranscript)
            .unwrap();
        assert!(asr_doc.content.contains("Second Brain"));
        assert!(asr_doc.tags.contains(&"th".to_string()));
    }

    #[test]
    fn test_obsidian_code_html_json_csv_parsing() {
        let (dir, paths) = test_paths();
        let vault = dir.path().join("vault");
        fs::create_dir_all(vault.join(".obsidian")).unwrap();
        fs::write(vault.join(".obsidian/workspace.json"), "{\"open\":true}").unwrap();

        // Obsidian markdown with YAML frontmatter, wikilinks, hashtags, and fenced code
        let note = "\
---
title: \"Second Brain Architecture\"
tags:
  - knowledge-graph
  - '#PanyaForge'
author: boom
---
# Ignored Heading

We connect [[Hybrid RAG]] with [[GraphRAG#Communities|Community Summaries]] and #rust #ai/rag #ภาษาไทย.

```rust
// Should NOT extract [[FakeLink]] or #faketag from fenced code
let x = 1;
```
";
        fs::write(vault.join("arch.md"), note).unwrap();

        // Rust source file
        let rs_code = "\
pub struct BrainEngine {
    pub id: String,
}

pub async fn run_query(q: &str) -> usize {
    q.len()
}

trait Retriever {}
";
        fs::write(vault.join("engine.rs"), rs_code).unwrap();

        // Python source file
        let py_code = "\
class KnowledgeIndex:
    pass

async def build_embeddings(texts):
    return []
";
        fs::write(vault.join("embed.py"), py_code).unwrap();

        // HTML page with script/style/entities/Thai
        let html = "\
<!doctype html>
<html>
<head>
  <title>PanyaForge &amp; ปัญญา</title>
  <style>body { color: red; }</style>
  <script>alert('secret');</script>
</head>
<body>
  <h1>Welcome</h1>
  <p>Local AI &lt;100%&gt; private สวัสดีครับ</p>
</body>
</html>
";
        fs::write(vault.join("page.html"), html).unwrap();

        // JSON & CSV
        fs::write(vault.join("config.json"), "{\"mode\":\"hybrid\"}").unwrap();
        fs::write(vault.join("metrics.csv"), "metric,score\nmrr,0.92\n").unwrap();

        let cfg = BrainIngestConfig {
            namespace: "kb".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![vault.to_string_lossy().to_string()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 6);
        assert_eq!(report.documents_total, 6);

        let docs = load_documents(&paths).unwrap();

        // Verify .obsidian/workspace.json was skipped
        assert!(!docs
            .iter()
            .any(|d| d.source_path.as_deref().is_some_and(|p| p.contains(".obsidian"))));

        let md_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::ObsidianNote)
            .unwrap();
        assert_eq!(md_doc.title, "Second Brain Architecture");
        assert_eq!(
            md_doc.wikilinks,
            vec!["GraphRAG".to_string(), "Hybrid RAG".to_string()]
        );
        assert!(md_doc.tags.contains(&"knowledge-graph".to_string()));
        assert!(md_doc.tags.contains(&"rust".to_string()));
        assert!(md_doc.tags.contains(&"ai/rag".to_string()));
        assert!(md_doc.tags.contains(&"ภาษาไทย".to_string()));
        assert!(!md_doc.tags.contains(&"faketag".to_string()));
        assert_eq!(md_doc.metadata.get("fm_author").map(String::as_str), Some("boom"));

        let rs_doc = docs
            .iter()
            .find(|d| d.title.ends_with("engine.rs"))
            .unwrap();
        assert_eq!(rs_doc.kind, BrainDocKind::CodeFile);
        assert!(rs_doc.symbols.contains(&"BrainEngine".to_string()));
        assert!(rs_doc.symbols.contains(&"run_query".to_string()));
        assert!(rs_doc.symbols.contains(&"Retriever".to_string()));

        let py_doc = docs
            .iter()
            .find(|d| d.title.ends_with("embed.py"))
            .unwrap();
        assert!(py_doc.symbols.contains(&"KnowledgeIndex".to_string()));
        assert!(py_doc.symbols.contains(&"build_embeddings".to_string()));

        let html_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::HtmlPage)
            .unwrap();
        assert_eq!(html_doc.title, "PanyaForge & ปัญญา");
        assert!(html_doc.content.contains("Local AI <100%> private สวัสดีครับ"));
        assert!(!html_doc.content.contains("alert"));
        assert!(!html_doc.content.contains("color: red"));
    }

    #[test]
    fn test_hygiene_skips_dirs_binaries_oversized_and_caps() {
        let (dir, paths) = test_paths();
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();

        for skip in [
            ".git",
            "node_modules",
            "target",
            "dist",
            "build",
            "__pycache__",
            ".venv",
        ] {
            let sub = repo.join(skip);
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("ignored.txt"), "should never be indexed").unwrap();
        }

        // Binary file disguised with .txt extension (contains NUL byte)
        fs::write(repo.join("binary.txt"), b"ELF\x00\x01\x02binary payload").unwrap();

        // Oversized file
        fs::write(repo.join("huge.txt"), "x".repeat(512)).unwrap();

        // Valid files
        fs::write(repo.join("a_valid.txt"), "alpha content").unwrap();
        fs::write(repo.join("b_valid.txt"), "beta content").unwrap();
        fs::write(repo.join("c_valid.txt"), "gamma content").unwrap();

        let cfg = BrainIngestConfig {
            namespace: "hygiene".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![repo.to_string_lossy().to_string()],
            max_files: 2,
            max_file_bytes: 256,
            redact_pii: false,
            force_reindex: false,
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 2);
        assert_eq!(report.documents_total, 2);
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("max_files cap")));

        let docs = load_documents(&paths).unwrap();
        assert!(docs.iter().all(|d| !d.title.contains("binary.txt")));
        assert!(docs.iter().all(|d| !d.title.contains("ignored.txt")));
        assert!(docs.iter().all(|d| !d.title.contains("huge.txt")));
    }

    #[cfg(unix)]
    #[test]
    fn test_rejects_escaping_symlinks_and_loops() {
        use std::os::unix::fs::symlink;

        let (dir, paths) = test_paths();
        let outside = dir.path().join("outside");
        let inside = dir.path().join("inside");
        fs::create_dir_all(&outside).unwrap();
        fs::create_dir_all(&inside).unwrap();

        let secret = outside.join("secret.txt");
        fs::write(&secret, "top secret external file").unwrap();
        fs::write(inside.join("normal.txt"), "safe inside file").unwrap();

        // Escaping file symlink + directory loop symlink
        symlink(&secret, inside.join("escape.txt")).unwrap();
        symlink(&inside, inside.join("loop_dir")).unwrap();

        let cfg = BrainIngestConfig {
            namespace: "sec".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![inside.to_string_lossy().to_string()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 1);
        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(docs[0].content, "safe inside file");

        // Direct symlink path passed to ingest_single_path must be rejected
        assert!(ingest_single_path(&paths, &inside.join("escape.txt"), "sec", true).is_err());
    }

    #[test]
    fn test_incremental_sync_force_reindex_and_single_path() {
        let (dir, paths) = test_paths();
        let workspace = dir.path().join("notes");
        fs::create_dir_all(&workspace).unwrap();

        let file_a = workspace.join("a.md");
        let file_b = workspace.join("b.txt");
        let extra = dir.path().join("single.txt");
        fs::write(&file_a, "# Alpha\nInitial content").unwrap();
        fs::write(&file_b, "Beta content").unwrap();
        fs::write(&extra, concat!("Standalone note with token ghp", "_1234567890abcdefghijklmnopqrstuvwxyz"))
            .unwrap();

        let mut cfg = BrainIngestConfig {
            namespace: "default".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![workspace.to_string_lossy().to_string()],
            redact_pii: true,
            force_reindex: false,
            ..BrainIngestConfig::default()
        };

        // Run 1: initial add
        let r1 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r1.documents_added, 2);
        assert_eq!(r1.documents_updated, 0);
        assert_eq!(r1.documents_skipped_unchanged, 0);
        assert_eq!(r1.documents_total, 2);

        // Run 2: unchanged -> skipped
        let r2 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r2.documents_added, 0);
        assert_eq!(r2.documents_updated, 0);
        assert_eq!(r2.documents_skipped_unchanged, 2);
        assert_eq!(r2.documents_total, 2);

        // Run 3: edit file_a -> 1 updated, 1 skipped
        fs::write(&file_a, "# Alpha\nUpdated content").unwrap();
        let r3 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r3.documents_added, 0);
        assert_eq!(r3.documents_updated, 1);
        assert_eq!(r3.documents_skipped_unchanged, 1);
        assert_eq!(r3.documents_total, 2);

        // Run 4: force_reindex -> all reindexed
        cfg.force_reindex = true;
        let r4 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r4.documents_added, 0);
        assert_eq!(r4.documents_updated, 2);
        assert_eq!(r4.documents_skipped_unchanged, 0);

        // Run 5: ingest_single_path preserves previous 2 docs and adds 1 more
        let r5 = ingest_single_path(&paths, &extra, "solo", true).unwrap();
        assert_eq!(r5.documents_added, 1);
        assert_eq!(r5.documents_total, 3);
        assert!(r5.pii_redactions >= 1);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 3);
        let solo = docs.iter().find(|d| d.namespace == "solo").unwrap();
        assert!(solo.content.contains("[REDACTED]"));
        assert!(!solo.content.contains("ghp_"));
    }

    #[test]
    fn test_frontmatter_dates_graph_metadata_and_project_tags() {
        let (dir, paths) = test_paths();
        let proj_dir = dir.path().join("My Workspace");
        fs::create_dir_all(&proj_dir).unwrap();

        let rich_note = "\
---
title: \"GraphRAG Pipeline\"
date: 2025-06-15
created: 2025-06-10T08:30:00Z
updated: 2025-07-02T14:45:00+07:00
aliases:
  - Graph Retrieval
  - \"กราฟค้นหา\"
project: PanyaForge
related:
  - \"[[Hybrid RAG]]\"
  - \"[[Community Summary#Overview|Communities]]\"
depends_on: [Tokenizer, \"[[Storage Engine]]\"]
---
Pipeline overview body.
";
        fs::write(proj_dir.join("rich.md"), rich_note).unwrap();

        let dated_note = "\
---
title: \"Daily Log\"
date: 2025-09-20
---
Simple dated note without explicit project field.
";
        fs::write(proj_dir.join("daily.md"), dated_note).unwrap();

        let standalone = dir.path().join("standalone.md");
        fs::write(&standalone, "# Standalone\nNo project frontmatter.").unwrap();

        let cfg = BrainIngestConfig {
            namespace: "kb".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![proj_dir.to_string_lossy().to_string()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 2);

        ingest_single_path(&paths, &standalone, "kb", false).unwrap();

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 3);

        let rich = docs.iter().find(|d| d.title == "GraphRAG Pipeline").unwrap();
        assert_eq!(rich.created_at, "2025-06-10T08:30:00+00:00");
        assert_eq!(rich.updated_at, "2025-07-02T07:45:00+00:00");
        assert_eq!(
            rich.metadata.get("aliases").map(String::as_str),
            Some("Graph Retrieval, กราฟค้นหา")
        );
        assert_eq!(
            rich.metadata.get("project").map(String::as_str),
            Some("PanyaForge")
        );
        assert_eq!(
            rich.metadata.get("related").map(String::as_str),
            Some("Hybrid RAG, Community Summary")
        );
        assert_eq!(
            rich.metadata.get("depends_on").map(String::as_str),
            Some("Tokenizer, Storage Engine")
        );
        assert!(rich.tags.contains(&"project:panyaforge".to_string()));
        assert!(!rich.tags.contains(&"project:my-workspace".to_string()));

        let daily = docs.iter().find(|d| d.title == "Daily Log").unwrap();
        assert_eq!(daily.created_at, "2025-09-20T00:00:00+00:00");
        assert_eq!(daily.updated_at, "2025-09-20T00:00:00+00:00");
        assert!(daily.tags.contains(&"project:my-workspace".to_string()));

        let single = docs.iter().find(|d| d.title == "Standalone").unwrap();
        assert!(!single.tags.iter().any(|t| t.starts_with("project:")));
    }

    #[test]
    fn test_csv_and_tsv_structured_row_formatting() {
        let (dir, paths) = test_paths();
        let data_dir = dir.path().join("tables");
        fs::create_dir_all(&data_dir).unwrap();

        let csv_content = "\
name,role,city
Alice,\"Senior, \"\"Lead\"\" Engineer\",Bangkok
สมชาย,,เชียงใหม่
";
        fs::write(data_dir.join("team.csv"), csv_content).unwrap();

        let tsv_content = "service\tport\tstatus\napi\t8080\thealthy\nworker\t9090\tdegraded\n";
        fs::write(data_dir.join("services.tsv"), tsv_content).unwrap();

        let cfg = BrainIngestConfig {
            namespace: "ops".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![data_dir.to_string_lossy().to_string()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 2);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 2);

        let csv_doc = docs
            .iter()
            .find(|d| d.title.ends_with("team.csv"))
            .unwrap();
        assert_eq!(csv_doc.kind, BrainDocKind::PlainText);
        assert!(csv_doc.tags.contains(&"csv".to_string()));
        assert!(csv_doc.tags.contains(&"project:tables".to_string()));
        assert!(csv_doc
            .content
            .starts_with("Columns: name | role | city\n\n"));
        assert!(csv_doc
            .content
            .contains("name: Alice | role: Senior, \"Lead\" Engineer | city: Bangkok"));
        assert!(csv_doc.content.contains("name: สมชาย | city: เชียงใหม่"));
        assert_eq!(
            csv_doc.metadata.get("columns").map(String::as_str),
            Some("name, role, city")
        );
        assert_eq!(
            csv_doc.metadata.get("row_count").map(String::as_str),
            Some("2")
        );

        let tsv_doc = docs
            .iter()
            .find(|d| d.title.ends_with("services.tsv"))
            .unwrap();
        assert_eq!(tsv_doc.kind, BrainDocKind::PlainText);
        assert_eq!(tsv_doc.source, "file:tsv");
        assert!(tsv_doc.tags.contains(&"tsv".to_string()));
        assert!(tsv_doc
            .content
            .starts_with("Columns: service | port | status\n\n"));
        assert!(tsv_doc
            .content
            .contains("service: api | port: 8080 | status: healthy"));
        assert!(tsv_doc
            .content
            .contains("service: worker | port: 9090 | status: degraded"));
        assert_eq!(
            tsv_doc.metadata.get("row_count").map(String::as_str),
            Some("2")
        );
    }

    #[test]
    fn test_prune_missing_file_docs() {
        let (dir, paths) = test_paths();
        let notes = dir.path().join("notes");
        fs::create_dir_all(&notes).unwrap();

        let keep_file = notes.join("keep.md");
        let gone_file = notes.join("delete_me.md");
        fs::write(&keep_file, "# Keep\nPersistent local note.").unwrap();
        fs::write(&gone_file, "# Delete Me\nTemporary local note.").unwrap();

        let mem = MemoryItem {
            id: "mem_keep_01".to_string(),
            content: "Explicit memory with non-disk source_ref.".to_string(),
            title: "Keep Memory".to_string(),
            kind: MemoryKind::Semantic,
            namespace: "default".to_string(),
            tags: Vec::new(),
            source_agent: "claude".to_string(),
            source_ref: Some("/nonexistent/reference.rs".to_string()),
            importance: 0.8,
            pinned: false,
            created_at: "2026-01-01T00:00:00Z".to_string(),
            updated_at: "2026-01-01T00:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: "h1".to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        fs::write(
            paths.brain.join("memories.jsonl"),
            format!("{}\n", serde_json::to_string(&mem).unwrap()),
        )
        .unwrap();

        let ocr = OcrRecord {
            image: "/nonexistent/scan_01.png".to_string(),
            text: "OCR text from archived scan".to_string(),
            source: "scans".to_string(),
            split: "train".to_string(),
        };
        fs::write(
            paths.ocr.join("ocr.jsonl"),
            format!("{}\n", serde_json::to_string(&ocr).unwrap()),
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "default".to_string(),
            include_sessions: false,
            include_memories: true,
            include_ocr_asr: true,
            paths: vec![notes.to_string_lossy().to_string()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.documents_total, 4);

        let before_docs = load_documents(&paths).unwrap();
        let gone_doc_id = before_docs
            .iter()
            .find(|d| d.title == "Delete Me")
            .unwrap()
            .id
            .clone();
        let before_chunks = load_chunks(&paths).unwrap();
        assert!(before_chunks.iter().any(|c| c.doc_id == gone_doc_id));

        // Nothing deleted yet -> 0 pruned
        assert_eq!(prune_missing_file_docs(&paths).unwrap(), 0);

        // Delete one local file and prune
        fs::remove_file(&gone_file).unwrap();
        assert_eq!(prune_missing_file_docs(&paths).unwrap(), 1);

        let after_docs = load_documents(&paths).unwrap();
        assert_eq!(after_docs.len(), 3);
        assert!(after_docs.iter().all(|d| d.id != gone_doc_id));
        assert!(after_docs.iter().any(|d| d.title == "Keep"));
        assert!(after_docs.iter().any(|d| d.kind == BrainDocKind::Memory));
        assert!(after_docs.iter().any(|d| d.kind == BrainDocKind::OcrNote));

        let after_chunks = load_chunks(&paths).unwrap();
        assert!(after_chunks.iter().all(|c| c.doc_id != gone_doc_id));
        assert_eq!(after_chunks.len(), before_chunks.len() - 1);

        // Second prune is idempotent
        assert_eq!(prune_missing_file_docs(&paths).unwrap(), 0);
    }

    #[test]
    fn test_detect_git_repo_context_branch_detached_and_ingest_metadata() {
        let (dir, paths) = test_paths();

        // 1. Symbolic branch ref + upward parent traversal bound (<= 5 parents)
        let repo = dir.path().join("panya-forge");
        let deep_5 = repo.join("a/b/c/d/e");
        let deep_6 = deep_5.join("f");
        fs::create_dir_all(repo.join(".git")).unwrap();
        fs::create_dir_all(&deep_6).unwrap();
        fs::write(repo.join(".git/HEAD"), "ref: refs/heads/feat/phase-14\n").unwrap();

        assert_eq!(
            detect_git_repo_context(&repo),
            Some(("panya-forge".to_string(), "feat/phase-14".to_string()))
        );
        assert_eq!(
            detect_git_repo_context(&deep_5),
            Some(("panya-forge".to_string(), "feat/phase-14".to_string()))
        );
        assert_eq!(detect_git_repo_context(&deep_6), None);

        // 2. Detached HEAD commit SHA -> 7-char lowercase short SHA
        let detached = dir.path().join("detached-repo");
        fs::create_dir_all(detached.join(".git")).unwrap();
        fs::write(
            detached.join(".git/HEAD"),
            "A1B2C3D4E5F6789012345678901234567890ABCD\n",
        )
        .unwrap();
        assert_eq!(
            detect_git_repo_context(&detached),
            Some(("detached-repo".to_string(), "a1b2c3d".to_string()))
        );

        // 3. Oversized .git/HEAD (> 4 KiB) is rejected
        let oversized = dir.path().join("oversized-repo");
        fs::create_dir_all(oversized.join(".git")).unwrap();
        fs::write(
            oversized.join(".git/HEAD"),
            format!("ref: refs/heads/{}", "x".repeat(5000)),
        )
        .unwrap();
        assert_eq!(detect_git_repo_context(&oversized), None);

        // 4. Directory outside any git repo returns None
        let plain = dir.path().join("no-git");
        fs::create_dir_all(&plain).unwrap();
        assert_eq!(detect_git_repo_context(&plain), None);

        // 5. Ingesting a directory inside the Git repo attaches git_repo, git_branch, and branch:<name>
        fs::write(deep_5.join("notes.md"), "# Release Notes\nPure Rust git detection.").unwrap();
        let cfg = BrainIngestConfig {
            namespace: "git".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![deep_5.to_string_lossy().to_string()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };
        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 1);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 1);
        assert_eq!(
            docs[0].metadata.get("git_repo").map(String::as_str),
            Some("panya-forge")
        );
        assert_eq!(
            docs[0].metadata.get("git_branch").map(String::as_str),
            Some("feat/phase-14")
        );
        assert!(docs[0].tags.contains(&"branch:feat/phase-14".to_string()));
    }

    #[test]
    fn test_extended_doc_formats_and_redaction() {
        let (dir, paths) = test_paths();
        let proj = dir.path().join("formats-proj");
        fs::create_dir_all(&proj).unwrap();

        fs::write(
            proj.join("guide.mdx"),
            "---\ntitle: \"MDX Guide\"\ntags: [docs]\n---\n# MDX Guide\n<Callout>Hybrid RAG</Callout>\n",
        )
        .unwrap();
        fs::write(
            proj.join("spec.rst"),
            "Architecture\n============\n\nLocal-first Second Brain.\n",
        )
        .unwrap();
        fs::write(
            proj.join("tasks.org"),
            "* Roadmap\nSee [[https://example.com][Docs]] for details.\n",
        )
        .unwrap();
        fs::write(
            proj.join("manual.adoc"),
            "= User Manual\n\nAsciiDoc documentation body.\n",
        )
        .unwrap();
        fs::write(
            proj.join("Dockerfile"),
            "FROM rust:1.85-slim\nWORKDIR /app\nCOPY . .\n",
        )
        .unwrap();
        fs::write(
            proj.join("app.dockerfile"),
            "FROM alpine:3.20\nCMD [\"echo\", \"ok\"]\n",
        )
        .unwrap();
        fs::write(
            proj.join(".dockerfile"),
            "FROM scratch\nCOPY bin /bin\n",
        )
        .unwrap();
        fs::write(
            proj.join("Makefile"),
            "build:\n\tcargo build --release\n",
        )
        .unwrap();
        fs::write(
            proj.join(".env.example"),
            concat!("OPENAI_API_KEY=sk-", "proj-abcdefghijklmnopqrstuvwxyz123456\nADMIN_EMAIL=ops@example.com\n"),
        )
        .unwrap();
        // Raw .env must NOT be ingested
        fs::write(proj.join(".env"), "SECRET=do-not-ingest\n").unwrap();

        let cfg = BrainIngestConfig {
            namespace: "ext".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![proj.to_string_lossy().to_string()],
            redact_pii: true,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 9);
        assert!(report.pii_redactions >= 2);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 9);
        assert!(!docs.iter().any(|d| d.title == ".env"));

        let mdx = docs.iter().find(|d| d.source == "file:mdx").unwrap();
        assert_eq!(mdx.kind, BrainDocKind::Markdown);
        assert_eq!(mdx.title, "MDX Guide");
        assert!(mdx.tags.contains(&"markdown".to_string()));
        assert!(mdx.tags.contains(&"mdx".to_string()));

        let rst = docs.iter().find(|d| d.source == "file:rst").unwrap();
        assert_eq!(rst.kind, BrainDocKind::Markdown);
        assert!(rst.tags.contains(&"rst".to_string()));

        let org = docs.iter().find(|d| d.source == "file:org").unwrap();
        assert_eq!(org.kind, BrainDocKind::Markdown);
        assert!(org.tags.contains(&"org".to_string()));

        let adoc = docs.iter().find(|d| d.source == "file:adoc").unwrap();
        assert_eq!(adoc.kind, BrainDocKind::Markdown);
        assert!(adoc.tags.contains(&"adoc".to_string()));

        let dockerfile = docs.iter().find(|d| d.title == "Dockerfile").unwrap();
        assert_eq!(dockerfile.kind, BrainDocKind::CodeFile);
        assert_eq!(dockerfile.source, "file:code:dockerfile");
        assert_eq!(
            dockerfile.metadata.get("language").map(String::as_str),
            Some("dockerfile")
        );
        assert!(dockerfile.tags.contains(&"code".to_string()));
        assert!(dockerfile.tags.contains(&"dockerfile".to_string()));

        let app_df = docs.iter().find(|d| d.title == "app.dockerfile").unwrap();
        assert_eq!(app_df.kind, BrainDocKind::CodeFile);

        let dot_df = docs.iter().find(|d| d.title == ".dockerfile").unwrap();
        assert_eq!(dot_df.kind, BrainDocKind::CodeFile);

        let makefile = docs.iter().find(|d| d.title == "Makefile").unwrap();
        assert_eq!(makefile.kind, BrainDocKind::CodeFile);
        assert_eq!(makefile.source, "file:code:makefile");
        assert_eq!(
            makefile.metadata.get("language").map(String::as_str),
            Some("makefile")
        );

        let env_example = docs.iter().find(|d| d.title == ".env.example").unwrap();
        assert_eq!(env_example.kind, BrainDocKind::CodeFile);
        assert_eq!(env_example.source, "file:code:env.example");
        assert_eq!(
            env_example.metadata.get("language").map(String::as_str),
            Some("env")
        );
        assert!(!env_example.content.contains("sk-proj-"));
        assert!(!env_example.content.contains("ops@example.com"));
        assert!(env_example.content.contains("[REDACTED]"));
        assert!(env_example.content.contains("[EMAIL]"));
    }

    #[test]
    fn test_sync_memory_to_corpus_insert_and_update_preserves_sibling_file_docs() {
        let (dir, paths) = test_paths();
        let notes = dir.path().join("notes");
        fs::create_dir_all(&notes).unwrap();
        let sibling_file = notes.join("guide.md");
        fs::write(&sibling_file, "# Guide\nSibling markdown file content.").unwrap();

        ingest_single_path(&paths, &sibling_file, "docs", false).unwrap();
        let sibling_docs_before = load_documents(&paths).unwrap();
        let sibling_chunks_before = load_chunks(&paths).unwrap();
        assert_eq!(sibling_docs_before.len(), 1);
        assert!(!sibling_chunks_before.is_empty());
        let sibling_doc_id = sibling_docs_before[0].id.clone();
        let sibling_doc_hash = sibling_docs_before[0].content_hash.clone();
        let sibling_chunk_ids: Vec<String> = sibling_chunks_before
            .iter()
            .map(|c| c.id.clone())
            .collect();

        // Insert a memory into the corpus
        let mut mem = MemoryItem {
            id: "mem_sync_01".to_string(),
            content: "Use atomic_write for all JSONL stores. See [[Storage]].".to_string(),
            title: "Atomic Write Rule".to_string(),
            kind: MemoryKind::Decision,
            namespace: "arch".to_string(),
            tags: vec!["rust".to_string()],
            source_agent: "codex".to_string(),
            source_ref: Some("src/config.rs".to_string()),
            importance: 0.9,
            pinned: true,
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: "hash_v1".to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };

        let chunk_v1 = sync_memory_to_corpus(&paths, &mem).unwrap();
        assert_eq!(chunk_v1.doc_id, "memdoc:mem_sync_01");
        assert_eq!(chunk_v1.kind, BrainDocKind::Memory);
        assert_eq!(chunk_v1.text, mem.content);

        let docs_v1 = load_documents(&paths).unwrap();
        assert_eq!(docs_v1.len(), 2);
        let kept_sibling = docs_v1.iter().find(|d| d.id == sibling_doc_id).unwrap();
        assert_eq!(kept_sibling.content_hash, sibling_doc_hash);
        let mem_doc_v1 = docs_v1.iter().find(|d| d.id == "memdoc:mem_sync_01").unwrap();
        assert_eq!(mem_doc_v1.kind, BrainDocKind::Memory);
        assert_eq!(mem_doc_v1.namespace, "arch");
        assert_eq!(mem_doc_v1.wikilinks, vec!["Storage".to_string()]);
        assert_eq!(
            mem_doc_v1.metadata.get("memory_id").map(String::as_str),
            Some("mem_sync_01")
        );
        assert!(!mem_doc_v1.content_hash.is_empty());

        let chunks_v1 = load_chunks(&paths).unwrap();
        assert_eq!(chunks_v1.len(), sibling_chunk_ids.len() + 1);
        assert!(chunks_v1.iter().any(|c| c.id == chunk_v1.id && c.doc_id == "memdoc:mem_sync_01"));

        // Update the same memory -> replaces existing doc & chunk without duplicates or touching sibling
        mem.title = "Atomic Write Rule v2".to_string();
        mem.content = "Always use atomic_write + fsync for JSONL stores.".to_string();
        mem.updated_at = "2026-12-26T01:00:00Z".to_string();
        mem.content_hash = "hash_v2".to_string();

        let chunk_v2 = sync_memory_to_corpus(&paths, &mem).unwrap();
        assert_eq!(chunk_v2.doc_id, "memdoc:mem_sync_01");
        assert_ne!(chunk_v2.id, chunk_v1.id);
        assert_eq!(chunk_v2.text, mem.content);

        let docs_v2 = load_documents(&paths).unwrap();
        assert_eq!(docs_v2.len(), 2);
        let mem_doc_v2 = docs_v2.iter().find(|d| d.id == "memdoc:mem_sync_01").unwrap();
        assert_eq!(mem_doc_v2.title, "Atomic Write Rule v2");
        assert_eq!(mem_doc_v2.content, mem.content);
        assert_ne!(mem_doc_v2.content_hash, mem_doc_v1.content_hash);
        assert_eq!(
            docs_v2.iter().find(|d| d.id == sibling_doc_id).unwrap().content_hash,
            sibling_doc_hash
        );

        let chunks_v2 = load_chunks(&paths).unwrap();
        assert_eq!(chunks_v2.len(), sibling_chunk_ids.len() + 1);
        assert!(chunks_v2.iter().any(|c| c.id == chunk_v2.id && c.doc_id == "memdoc:mem_sync_01"));
        assert!(chunks_v2.iter().all(|c| c.id != chunk_v1.id));
        for sid in &sibling_chunk_ids {
            assert!(chunks_v2.iter().any(|c| &c.id == sid));
        }
    }

    #[test]
    fn test_remove_memory_from_corpus_removes_only_target_memory() {
        let (dir, paths) = test_paths();
        let notes = dir.path().join("notes");
        fs::create_dir_all(&notes).unwrap();
        let keep_file = notes.join("keep.md");
        fs::write(&keep_file, "# Keep\nPersistent local markdown.").unwrap();
        ingest_single_path(&paths, &keep_file, "docs", false).unwrap();

        let make_mem = |id: &str, content: &str, hash: &str| MemoryItem {
            id: id.to_string(),
            content: content.to_string(),
            title: format!("Title {id}"),
            kind: MemoryKind::Semantic,
            namespace: "default".to_string(),
            tags: vec!["tag".to_string()],
            source_agent: "claude".to_string(),
            source_ref: None,
            importance: 0.7,
            pinned: false,
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: hash.to_string(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };

        let mem_a = make_mem("mem_rm_01", "First memory to forget", "h_a");
        let mem_b = make_mem("mem_rm_02", "Second memory to keep", "h_b");
        let chunk_a = sync_memory_to_corpus(&paths, &mem_a).unwrap();
        let chunk_b = sync_memory_to_corpus(&paths, &mem_b).unwrap();

        assert!(!remove_memory_from_corpus(&paths, "does_not_exist").unwrap());
        assert!(!remove_memory_from_corpus(&paths, "   ").unwrap());

        assert!(remove_memory_from_corpus(&paths, "mem_rm_01").unwrap());

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 2);
        assert!(docs.iter().all(|d| d.id != "memdoc:mem_rm_01"));
        assert!(docs.iter().any(|d| d.id == "memdoc:mem_rm_02"));
        assert!(docs.iter().any(|d| d.title == "Keep"));

        let chunks = load_chunks(&paths).unwrap();
        assert!(chunks.iter().all(|c| c.doc_id != "memdoc:mem_rm_01" && c.id != chunk_a.id));
        assert!(chunks.iter().any(|c| c.doc_id == "memdoc:mem_rm_02" && c.id == chunk_b.id));
        assert!(chunks.iter().any(|c| c.kind == BrainDocKind::Markdown));

        // Second removal is a no-op returning false
        assert!(!remove_memory_from_corpus(&paths, "mem_rm_01").unwrap());
    }

    #[test]
    fn test_preview_ingest_paths_counts_hygiene_and_zero_disk_writes() {
        let dir = tempdir().unwrap();
        let store_paths = StorePaths::from_root(dir.path().join("untouched_store"));
        let repo = dir.path().join("repo");
        fs::create_dir_all(&repo).unwrap();

        // Ignored directories must never be traversed
        for skip in [
            ".git",
            "node_modules",
            "target",
            "dist",
            "build",
            "__pycache__",
            ".venv",
        ] {
            let sub = repo.join(skip);
            fs::create_dir_all(&sub).unwrap();
            fs::write(sub.join("ignored.txt"), "must never be counted").unwrap();
        }

        // Skipped files: binary (NUL byte), oversized, unsupported extension
        fs::write(repo.join("01_binary.txt"), b"ELF\x00\x01\x02binary").unwrap();
        fs::write(repo.join("02_huge.txt"), "x".repeat(512)).unwrap();
        fs::write(repo.join("03_image.png"), b"not-a-supported-ext").unwrap();

        // Eligible files across all local document kinds
        let md_bytes = "# Readme\nPlain markdown guide.\n";
        let obs_bytes = "Connects to [[Hybrid RAG]] architecture.\n";
        let rs_bytes = "pub fn preview_ok() -> bool { true }\n";
        let txt_bytes = "plain text memo\n";
        let json_bytes = "{\"mode\":\"dry_run\"}\n";
        let html_bytes = "<html><body><p>Hello</p></body></html>\n";

        fs::write(repo.join("04_readme.md"), md_bytes).unwrap();
        fs::write(repo.join("05_note.md"), obs_bytes).unwrap();
        fs::write(repo.join("06_lib.rs"), rs_bytes).unwrap();
        fs::write(repo.join("07_memo.txt"), txt_bytes).unwrap();
        fs::write(repo.join("08_cfg.json"), json_bytes).unwrap();
        fs::write(repo.join("09_page.html"), html_bytes).unwrap();

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let outside = dir.path().join("outside");
            fs::create_dir_all(&outside).unwrap();
            let secret = outside.join("secret.txt");
            fs::write(&secret, "external secret").unwrap();
            symlink(&secret, repo.join("escape.txt")).unwrap();
            symlink(&repo, repo.join("loop_dir")).unwrap();
        }

        let expected_bytes = (md_bytes.len()
            + obs_bytes.len()
            + rs_bytes.len()
            + txt_bytes.len()
            + json_bytes.len()
            + html_bytes.len()) as u64;

        let raw_paths = vec![repo.to_string_lossy().into_owned()];
        let preview = preview_ingest_paths(&raw_paths, 100, 256);

        assert_eq!(preview["eligible_files"], 6);
        assert_eq!(preview["total_bytes"].as_u64(), Some(expected_bytes));
        assert_eq!(preview["skipped_binary"], 1);
        assert_eq!(preview["skipped_oversized"], 1);
        assert_eq!(preview["skipped_unsupported"], 1);
        assert_eq!(preview["capped"].as_bool(), Some(false));

        assert_eq!(preview["by_kind"]["markdown"], 1);
        assert_eq!(preview["by_kind"]["obsidian_note"], 1);
        assert_eq!(preview["by_kind"]["code_file"], 1);
        assert_eq!(preview["by_kind"]["plain_text"], 1);
        assert_eq!(preview["by_kind"]["json_data"], 1);
        assert_eq!(preview["by_kind"]["html_page"], 1);

        let samples = preview["sample_files"].as_array().unwrap();
        assert_eq!(samples.len(), 6);
        for sample in samples {
            let s = sample.as_str().unwrap();
            assert!(!s.contains("ignored.txt"));
            assert!(!s.contains("01_binary.txt"));
            assert!(!s.contains("02_huge.txt"));
            assert!(!s.contains("03_image.png"));
            assert!(!s.contains("escape.txt"));
        }

        // Verify zero disk writes to the store
        assert!(!store_paths.root.exists());
        assert!(!documents_file(&store_paths).exists());
        assert!(!chunks_file(&store_paths).exists());
    }

    #[test]
    fn test_preview_ingest_paths_max_files_cap_and_sample_limit() {
        let dir = tempdir().unwrap();
        let batch = dir.path().join("batch");
        fs::create_dir_all(&batch).unwrap();

        for i in 0..20 {
            fs::write(
                batch.join(format!("note_{i:02}.txt")),
                format!("content {i}"),
            )
            .unwrap();
        }
        let extra = dir.path().join("standalone.rs");
        fs::write(&extra, "pub const VERSION: u32 = 1;\n").unwrap();

        let raw_paths = vec![
            batch.to_string_lossy().into_owned(),
            extra.to_string_lossy().into_owned(),
        ];

        // Uncapped: all 21 eligible files counted, sample_files capped at 15
        let uncapped = preview_ingest_paths(&raw_paths, 0, 1024 * 1024);
        assert_eq!(uncapped["eligible_files"], 21);
        assert_eq!(uncapped["capped"].as_bool(), Some(false));
        assert_eq!(uncapped["sample_files"].as_array().unwrap().len(), 15);
        assert_eq!(uncapped["by_kind"]["plain_text"], 20);
        assert_eq!(uncapped["by_kind"]["code_file"], 1);

        // Capped at 5: stops early and reports capped = true
        let capped = preview_ingest_paths(&raw_paths, 5, 1024 * 1024);
        assert_eq!(capped["eligible_files"], 5);
        assert_eq!(capped["capped"].as_bool(), Some(true));
        assert_eq!(capped["sample_files"].as_array().unwrap().len(), 5);

        // Exact cap equal to total eligible files: not capped
        let exact = preview_ingest_paths(&raw_paths, 21, 1024 * 1024);
        assert_eq!(exact["eligible_files"], 21);
        assert_eq!(exact["capped"].as_bool(), Some(false));
        assert_eq!(exact["sample_files"].as_array().unwrap().len(), 15);
    }

    #[test]
    fn test_thai_utf8_filename_ingest_and_incremental_skip() {
        let (dir, paths) = test_paths();
        let thai_dir = dir.path().join("คลังความรู้");
        fs::create_dir_all(&thai_dir).unwrap();

        let thai_plain = thai_dir.join("บันทึกความรู้-ภาษาไทย.md");
        fs::write(
            &thai_plain,
            "สรุประบบค้นหาและคลังข้อมูลส่วนตัว #บันทึกความรู้ #ภาษาไทย #ความรู้-ไทย\n",
        )
        .unwrap();

        let thai_obsidian = thai_dir.join("สรุปโปรเจกต์-2026.md");
        fs::write(
            &thai_obsidian,
            "\
---
title: \"สรุปสถาปัตยกรรมภาษาไทย\"
tags:
  - ความรู้
  - โปรเจกต์
---
เชื่อมโยงกับ [[บันทึกความรู้-ภาษาไทย]] และ #โปรเจกต์
",
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "thai-kb".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![thai_dir.to_string_lossy().into_owned()],
            redact_pii: false,
            force_reindex: false,
            ..BrainIngestConfig::default()
        };

        // Initial ingest
        let r1 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r1.files_ingested, 2);
        assert_eq!(r1.documents_added, 2);
        assert_eq!(r1.documents_updated, 0);
        assert_eq!(r1.documents_skipped_unchanged, 0);
        assert_eq!(r1.documents_total, 2);
        assert!(r1.chunks_total >= 2);
        assert!(r1.warnings.is_empty());

        let docs_v1 = load_documents(&paths).unwrap();
        assert_eq!(docs_v1.len(), 2);

        let plain_doc = docs_v1
            .iter()
            .find(|d| d.title == "บันทึกความรู้-ภาษาไทย")
            .unwrap();
        assert_eq!(plain_doc.kind, BrainDocKind::Markdown);
        assert_eq!(plain_doc.namespace, "thai-kb");
        assert!(plain_doc
            .source_path
            .as_deref()
            .is_some_and(|p| p.ends_with("บันทึกความรู้-ภาษาไทย.md")));
        assert_eq!(
            plain_doc.metadata.get("relative_path").map(String::as_str),
            Some("บันทึกความรู้-ภาษาไทย.md")
        );
        assert!(plain_doc.tags.contains(&"markdown".to_string()));
        assert!(plain_doc.tags.contains(&"บันทึกความรู้".to_string()));
        assert!(plain_doc.tags.contains(&"ภาษาไทย".to_string()));
        assert!(plain_doc.tags.contains(&"ความรู้-ไทย".to_string()));
        assert!(plain_doc.tags.contains(&"project:คลังความรู้".to_string()));
        assert_eq!(plain_doc.content_hash.len(), 64);
        assert!(plain_doc
            .content_hash
            .bytes()
            .all(|b| b.is_ascii_hexdigit()));

        let obs_doc = docs_v1
            .iter()
            .find(|d| d.title == "สรุปสถาปัตยกรรมภาษาไทย")
            .unwrap();
        assert_eq!(obs_doc.kind, BrainDocKind::ObsidianNote);
        assert_eq!(
            obs_doc.wikilinks,
            vec!["บันทึกความรู้-ภาษาไทย".to_string()]
        );
        assert!(obs_doc.tags.contains(&"obsidian".to_string()));
        assert!(obs_doc.tags.contains(&"ความรู้".to_string()));
        assert!(obs_doc.tags.contains(&"โปรเจกต์".to_string()));
        assert!(obs_doc.tags.contains(&"project:คลังความรู้".to_string()));
        assert_eq!(obs_doc.content_hash.len(), 64);

        // Incremental re-ingest without edits -> both skipped unchanged
        let r2 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r2.files_ingested, 0);
        assert_eq!(r2.documents_added, 0);
        assert_eq!(r2.documents_updated, 0);
        assert_eq!(r2.documents_skipped_unchanged, 2);
        assert_eq!(r2.documents_total, 2);

        // Edit one Thai file -> 1 updated, 1 skipped unchanged, hash updates
        fs::write(
            &thai_plain,
            "สรุประบบค้นหาและคลังข้อมูลส่วนตัว ฉบับปรับปรุง #บันทึกความรู้ #ภาษาไทย\n",
        )
        .unwrap();
        let r3 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r3.files_ingested, 1);
        assert_eq!(r3.documents_added, 0);
        assert_eq!(r3.documents_updated, 1);
        assert_eq!(r3.documents_skipped_unchanged, 1);

        let docs_v3 = load_documents(&paths).unwrap();
        let plain_doc_v3 = docs_v3
            .iter()
            .find(|d| d.title == "บันทึกความรู้-ภาษาไทย")
            .unwrap();
        assert_ne!(plain_doc_v3.content_hash, plain_doc.content_hash);
    }

    #[test]
    fn test_non_utf8_latin1_and_broken_bytes_degrade_gracefully() {
        let (dir, paths) = test_paths();
        let workspace = dir.path().join("encoding_mix");
        fs::create_dir_all(&workspace).unwrap();

        // Latin-1 text without NUL bytes
        fs::write(
            workspace.join("latin1.txt"),
            b"Caf\xe9 note: r\xe9sum\xe9 for \xe9l\xe8ve na\xefve\n",
        )
        .unwrap();

        // Markdown with broken/invalid UTF-8 byte sequences (no NUL bytes)
        fs::write(
            workspace.join("broken.md"),
            b"# Broken Bytes\nValid prefix \xff\xfe\x80\xc3( trailing text.\n",
        )
        .unwrap();

        // Healthy UTF-8 sibling file must still ingest cleanly
        fs::write(
            workspace.join("sibling_ok.txt"),
            "Healthy UTF-8 sibling สวัสดีครับ\n",
        )
        .unwrap();

        // Binary file with NUL byte must still be skipped
        fs::write(
            workspace.join("nul_binary.txt"),
            b"BIN\x00\xff\xfe payload",
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "encoding".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![workspace.to_string_lossy().into_owned()],
            redact_pii: false,
            force_reindex: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 3);
        assert_eq!(report.documents_added, 3);
        assert_eq!(report.documents_total, 3);
        assert!(report.chunks_total >= 3);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 3);
        assert!(!docs.iter().any(|d| d.title.contains("nul_binary.txt")));

        let latin1_doc = docs
            .iter()
            .find(|d| d.title.ends_with("latin1.txt"))
            .unwrap();
        assert_eq!(latin1_doc.kind, BrainDocKind::PlainText);
        assert!(latin1_doc.content.contains('\u{fffd}'));
        assert!(latin1_doc.content.contains("Caf"));
        assert!(latin1_doc.content.contains("note:"));
        assert!(!latin1_doc.content_hash.is_empty());

        let broken_doc = docs.iter().find(|d| d.title == "Broken Bytes").unwrap();
        assert_eq!(broken_doc.kind, BrainDocKind::Markdown);
        assert!(broken_doc.content.contains('\u{fffd}'));
        assert!(broken_doc.content.contains("Valid prefix"));
        assert!(broken_doc.content.contains("trailing text."));
        assert!(!broken_doc.content_hash.is_empty());

        let sibling_doc = docs
            .iter()
            .find(|d| d.title.ends_with("sibling_ok.txt"))
            .unwrap();
        assert_eq!(sibling_doc.content, "Healthy UTF-8 sibling สวัสดีครับ");

        let chunks = load_chunks(&paths).unwrap();
        assert!(chunks.len() >= 3);

        // Re-ingest skips all three unchanged
        let r2 = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(r2.documents_skipped_unchanged, 3);
        assert_eq!(r2.documents_added, 0);
        assert_eq!(r2.documents_updated, 0);
    }

    #[test]
    fn test_ingest_brain_mixed_missing_and_unreadable_paths() {
        let (dir, paths) = test_paths();
        let good_dir = dir.path().join("good_dir");
        fs::create_dir_all(&good_dir).unwrap();

        fs::write(good_dir.join("valid_a.md"), "# Valid A\nFirst readable note.").unwrap();
        fs::write(good_dir.join("valid_b.txt"), "Second readable note.").unwrap();

        let standalone_ok = dir.path().join("standalone_ok.md");
        fs::write(&standalone_ok, "# Standalone OK\nListed after missing paths.").unwrap();

        let missing_file = dir.path().join("does_not_exist.md");
        let missing_dir = dir.path().join("missing_folder");

        #[cfg(unix)]
        let (unreadable_file, unreadable_dir, enforce_unreadable) = {
            use std::os::unix::fs::PermissionsExt;

            let uf = good_dir.join("unreadable.txt");
            fs::write(&uf, "cannot read this file").unwrap();
            fs::set_permissions(&uf, fs::Permissions::from_mode(0o000)).unwrap();

            let ud = good_dir.join("unreadable_sub");
            fs::create_dir_all(&ud).unwrap();
            fs::write(ud.join("hidden.txt"), "inside unreadable dir").unwrap();
            fs::set_permissions(&ud, fs::Permissions::from_mode(0o000)).unwrap();

            let denied = File::open(&uf).is_err();
            (uf, ud, denied)
        };

        let cfg = BrainIngestConfig {
            namespace: "mixed".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![
                missing_file.to_string_lossy().into_owned(),
                missing_dir.to_string_lossy().into_owned(),
                good_dir.to_string_lossy().into_owned(),
                standalone_ok.to_string_lossy().into_owned(),
            ],
            redact_pii: false,
            force_reindex: false,
            ..BrainIngestConfig::default()
        };

        let result = ingest_brain(&paths, &cfg);

        // Restore permissions before assertions so TempDir cleanup always succeeds.
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            let _ = fs::set_permissions(&unreadable_file, fs::Permissions::from_mode(0o644));
            let _ = fs::set_permissions(&unreadable_dir, fs::Permissions::from_mode(0o755));
        }

        let report = result.unwrap();
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("cannot access path") && w.contains("does_not_exist.md")));
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("cannot access path") && w.contains("missing_folder")));

        let docs = load_documents(&paths).unwrap();
        assert!(docs.iter().any(|d| d.title == "Valid A"));
        assert!(docs.iter().any(|d| d.title.ends_with("valid_b.txt")));
        assert!(docs.iter().any(|d| d.title == "Standalone OK"));

        #[cfg(unix)]
        if enforce_unreadable {
            assert_eq!(report.files_ingested, 3);
            assert_eq!(report.documents_total, 3);
            assert!(report
                .warnings
                .iter()
                .any(|w| w.contains("failed to read") && w.contains("unreadable.txt")));
            assert!(report.warnings.iter().any(|w| w.contains("walk error")));
            assert!(!docs.iter().any(|d| d.title.contains("unreadable.txt")));
            assert!(!docs.iter().any(|d| d.title.contains("hidden.txt")));
        }
    }

    #[test]
    fn test_rejects_nul_byte_paths_cleanly_without_panicking() {
        let (dir, paths) = test_paths();
        let ok_file = dir.path().join("valid.txt");
        fs::write(&ok_file, "Healthy sibling file สวัสดี").unwrap();

        let nul_str = format!("{}\0evil.txt", dir.path().display());
        let nul_path = PathBuf::from(&nul_str);

        assert!(ingest_single_path(&paths, &nul_path, "sec", true).is_err());
        assert!(detect_git_repo_context(&nul_path).is_none());
        assert!(read_text_file_safe(&nul_path, 4096).is_err());
        assert!(load_jsonl_lossy::<BrainDocument>(&nul_path).is_err());

        let preview = preview_ingest_paths(
            &[nul_str.clone(), ok_file.to_string_lossy().into_owned()],
            10,
            4096,
        );
        assert_eq!(preview["eligible_files"], 1);

        let cfg = BrainIngestConfig {
            namespace: "sec".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![nul_str, ok_file.to_string_lossy().into_owned()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };
        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 1);
        assert!(report.warnings.iter().any(|w| w.contains("NUL")));

        let bad_mem = MemoryItem {
            id: "../../etc/passwd".to_string(),
            content: "traversal id".to_string(),
            title: "Bad".to_string(),
            kind: MemoryKind::ProjectFact,
            namespace: "sec".to_string(),
            tags: Vec::new(),
            source_agent: String::new(),
            source_ref: None,
            importance: 0.5,
            pinned: false,
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 0,
            expires_at: None,
            supersedes: None,
            content_hash: String::new(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };
        assert!(sync_memory_to_corpus(&paths, &bad_mem).is_err());

        let mut nul_mem = bad_mem;
        nul_mem.id = "mem\0bad".to_string();
        assert!(sync_memory_to_corpus(&paths, &nul_mem).is_err());
    }

    #[test]
    fn test_load_documents_and_chunks_harden_traversal_nul_duplicates_and_oversized() {
        let (_dir, paths) = test_paths();

        let make_doc = |id: &str, content: &str, source_path: Option<&str>| BrainDocument {
            id: id.to_string(),
            title: format!("Title {id}"),
            content: content.to_string(),
            kind: BrainDocKind::PlainText,
            namespace: "sec".to_string(),
            source: "file:txt".to_string(),
            source_path: source_path.map(str::to_string),
            tags: vec!["text".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: "h1".to_string(),
            metadata: BTreeMap::new(),
        };

        let doc_ok_v1 = make_doc("doc_ok", "first version", Some("/safe/ok.txt"));
        let doc_ok_v2 = make_doc("doc_ok", "latest version สวัสดี", Some("/safe/ok.txt"));
        let doc_trav_id = make_doc("../../etc/passwd", "evil id", None);
        let doc_trav_sp = make_doc("doc_trav_sp", "evil sp", Some("../../etc/passwd"));
        let doc_win_trav = make_doc("doc_win_trav", "evil win", Some("..\\windows\\system32"));
        let doc_nul_id = make_doc("bad\0id", "evil nul id", None);
        let doc_nul_content = make_doc("doc_nul_content", "hello\0world", Some("/safe/clean.txt"));

        let mut raw_docs = Vec::new();
        for d in [
            &doc_ok_v1,
            &doc_trav_id,
            &doc_trav_sp,
            &doc_win_trav,
            &doc_nul_id,
            &doc_nul_content,
            &doc_ok_v2,
        ] {
            raw_docs.extend_from_slice(serde_json::to_string(d).unwrap().as_bytes());
            raw_docs.push(b'\n');
        }
        // Append truncated JSON, invalid UTF-8, and raw NUL-corrupted line
        raw_docs.extend_from_slice(b"{\"id\":\"trunc\",\"content\":\"unclosed\n");
        raw_docs.extend_from_slice(b"\xff\xfe{\"id\":\"bad_utf8\"}\n");
        raw_docs.extend_from_slice(b"{\"id\":\"raw_nul\",\"content\":\"a\x00b\"}\n");
        fs::write(documents_file(&paths), &raw_docs).unwrap();

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 2);
        let ok_doc = docs.iter().find(|d| d.id == "doc_ok").unwrap();
        assert_eq!(ok_doc.content, "latest version สวัสดี");
        let cleaned_doc = docs.iter().find(|d| d.id == "doc_nul_content").unwrap();
        assert_eq!(cleaned_doc.content, "helloworld");
        assert!(!cleaned_doc.content.contains('\0'));

        let make_chunk = |id: &str, doc_id: &str, text: &str, sp: Option<&str>| BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: "Doc".to_string(),
            kind: BrainDocKind::PlainText,
            namespace: "sec".to_string(),
            source: "file:txt".to_string(),
            source_path: sp.map(str::to_string),
            section: String::new(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: 5,
            char_start: 0,
            char_end: text.len(),
            tags: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: "c1".to_string(),
        };

        let chunks_payload = [
            make_chunk("chk_1", "doc_ok", "old chunk", Some("/safe/ok.txt")),
            make_chunk("chk_1", "doc_ok", "new\0chunk", Some("/safe/ok.txt")),
            make_chunk("chk_bad_doc", "../../etc/passwd", "evil", None),
            make_chunk("chk_bad_sp", "doc_ok", "evil", Some("../secret.txt")),
            make_chunk("chk\0bad", "doc_ok", "evil", None),
        ]
        .iter()
        .map(|c| serde_json::to_string(c).unwrap())
        .collect::<Vec<_>>()
        .join("\n");
        fs::write(chunks_file(&paths), format!("{chunks_payload}\n")).unwrap();

        let chunks = load_chunks(&paths).unwrap();
        assert_eq!(chunks.len(), 1);
        assert_eq!(chunks[0].id, "chk_1");
        assert_eq!(chunks[0].text, "newchunk");

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let sym_paths = StorePaths::from_root(_dir.path().join("sym_store"));
            sym_paths.ensure_dirs().unwrap();
            let target = _dir.path().join("external.jsonl");
            fs::write(&target, "{}\n").unwrap();
            symlink(&target, documents_file(&sym_paths)).unwrap();
            assert!(load_documents(&sym_paths).is_err());
        }
    }

    #[test]
    fn test_obsidian_frontmatter_bomb_is_bounded() {
        let (dir, paths) = test_paths();

        // 1. Unclosed 12,000-line frontmatter bomb must bail out at MAX_FRONTMATTER_LINES
        let mut unclosed = String::from("---\n");
        for i in 0..12_000 {
            unclosed.push_str(&format!("key_{i}: value_{i}\n"));
        }
        let fm_unclosed = parse_markdown_frontmatter(&unclosed);
        assert!(!fm_unclosed.has_frontmatter);
        assert_eq!(fm_unclosed.body_offset, 0);

        // 2. Closed 500-line frontmatter bomb must bail out at MAX_FRONTMATTER_LINES
        let mut huge_closed = String::from("---\n");
        for i in 0..500 {
            huge_closed.push_str(&format!("k{i}: v{i}\n"));
        }
        huge_closed.push_str("---\n# Body\n");
        let fm_huge = parse_markdown_frontmatter(&huge_closed);
        assert!(!fm_huge.has_frontmatter);
        assert_eq!(fm_huge.body_offset, 0);

        // 3. Valid frontmatter within line limit but with excessive tags/keys is capped
        let mut noisy = String::from("---\ntitle: \"Bounded Note\"\ntags: [");
        for i in 0..200 {
            if i > 0 {
                noisy.push(',');
            }
            noisy.push_str(&format!("tag{i}"));
        }
        noisy.push_str("]\n");
        for i in 0..100 {
            noisy.push_str(&format!("meta_{i}: val_{i}\n"));
        }
        noisy.push_str("---\n# Body\nContent here.\n");
        let fm_capped = parse_markdown_frontmatter(&noisy);
        assert!(fm_capped.has_frontmatter);
        assert_eq!(fm_capped.tags.len(), MAX_FRONTMATTER_LIST_ITEMS);
        assert_eq!(fm_capped.metadata.len(), MAX_FRONTMATTER_META_KEYS);

        // 4. Ingesting a file with an unclosed frontmatter bomb succeeds cleanly
        let vault = dir.path().join("bomb_vault");
        fs::create_dir_all(&vault).unwrap();
        let mut disk_bomb = String::from("---\n");
        for i in 0..3_000 {
            disk_bomb.push_str(&format!("repeat_{i}: spam\n"));
        }
        fs::write(vault.join("bomb.md"), &disk_bomb).unwrap();

        let cfg = BrainIngestConfig {
            namespace: "bomb".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![vault.to_string_lossy().into_owned()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };
        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 1);
    }

    #[test]
    fn test_deep_directory_nesting_respects_max_walk_depth() {
        let (dir, paths) = test_paths();
        let root = dir.path().join("deep_root");
        let mut cursor = root.clone();
        fs::create_dir_all(&cursor).unwrap();

        for level in 1..=40 {
            cursor = cursor.join(format!("d{level:02}"));
            fs::create_dir_all(&cursor).unwrap();
            if level == 1 {
                fs::write(cursor.join("shallow.txt"), "Shallow reachable note").unwrap();
            }
        }
        fs::write(cursor.join("too_deep.txt"), "Beyond max walk depth").unwrap();

        let preview = preview_ingest_paths(
            &[root.to_string_lossy().into_owned()],
            100,
            1024 * 1024,
        );
        assert_eq!(preview["eligible_files"], 1);

        let cfg = BrainIngestConfig {
            namespace: "depth".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![root.to_string_lossy().into_owned()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };
        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 1);
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("max walk depth")));

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 1);
        assert!(docs[0].title.ends_with("shallow.txt"));
        assert!(!docs.iter().any(|d| d.title.contains("too_deep.txt")));
    }

    #[test]
    fn test_corrupted_jsonl_csv_and_html_bombs_degrade_gracefully() {
        let (dir, paths) = test_paths();
        let ws = dir.path().join("bombs");
        fs::create_dir_all(&ws).unwrap();

        // 1. JSONL with valid Thai record, truncated record, >64 KiB single-line bomb, malformed UTF-8
        let huge_line = format!("{{\"blob\":\"{}\"}}", "A".repeat(MAX_INGEST_JSONL_LINE_BYTES + 1024));
        let mut jsonl_bytes = Vec::new();
        jsonl_bytes.extend_from_slice("{\"id\":1,\"msg\":\"สวัสดีโลก\"}\n".as_bytes());
        jsonl_bytes.extend_from_slice(b"{\"id\":2,\"msg\":\"truncated\n");
        jsonl_bytes.extend_from_slice(huge_line.as_bytes());
        jsonl_bytes.push(b'\n');
        jsonl_bytes.extend_from_slice(b"\xff\xfe{not_json\n");
        jsonl_bytes.extend_from_slice(b"{\"id\":3,\"msg\":\"second_valid\"}\n");
        fs::write(ws.join("events.jsonl"), &jsonl_bytes).unwrap();

        // 2. CSV with 200 columns, 12 KiB unterminated quote bomb, and Thai rows
        let wide_header: String = (0..200)
            .map(|i| format!("c{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let wide_row: String = (0..200)
            .map(|i| format!("v{i}"))
            .collect::<Vec<_>>()
            .join(",");
        let quote_bomb = format!("\"{}", "ข".repeat(5_000));
        let csv_payload = format!(
            "{wide_header}\n{wide_row}\nสมชาย,กรุงเทพ\n{quote_bomb}\nสมหญิง,เชียงใหม่\n"
        );
        fs::write(ws.join("bomb.csv"), &csv_payload).unwrap();

        // 3. HTML with Thai title, NUL numeric entity &#0;, broken attribute quote, unclosed <script>
        let html_payload = "\
<!doctype html>
<html>
<head><title>ข่าว &amp; ความรู้</title></head>
<body>
  <p>ตัวอักษร&#0;ปลอดภัย สวัสดี</p>
  <div title=\"unterminated
  <p>Recovered line</p>
  <script>const leaked = \"unclosed_secret_payload
";
        fs::write(ws.join("malformed.html"), html_payload).unwrap();

        let cfg = BrainIngestConfig {
            namespace: "adversarial".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![ws.to_string_lossy().into_owned()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };
        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 3);
        assert!(report
            .warnings
            .iter()
            .any(|w| w.contains("malformed or oversized JSONL")));

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 3);

        let jsonl_doc = docs
            .iter()
            .find(|d| d.title.ends_with("events.jsonl"))
            .unwrap();
        assert!(jsonl_doc.content.contains("สวัสดีโลก"));
        assert!(jsonl_doc.content.contains("second_valid"));
        assert!(!jsonl_doc.content.contains("AAAA"));
        assert_eq!(
            jsonl_doc.metadata.get("valid_records").map(String::as_str),
            Some("2")
        );
        assert_eq!(
            jsonl_doc.metadata.get("skipped_records").map(String::as_str),
            Some("3")
        );

        let csv_doc = docs.iter().find(|d| d.title.ends_with("bomb.csv")).unwrap();
        assert!(csv_doc.content.contains("สมชาย"));
        assert!(csv_doc.content.contains("สมหญิง"));
        let col_count = csv_doc
            .metadata
            .get("columns")
            .map_or(0, |c| c.split(", ").count());
        assert_eq!(col_count, MAX_CSV_COLS);

        let html_doc = docs
            .iter()
            .find(|d| d.kind == BrainDocKind::HtmlPage)
            .unwrap();
        assert_eq!(html_doc.title, "ข่าว & ความรู้");
        assert!(html_doc.content.contains("ปลอดภัย สวัสดี"));
        assert!(html_doc.content.contains("Recovered line"));
        assert!(!html_doc.content.contains('\0'));
        assert!(!html_doc.content.contains("unclosed_secret_payload"));
    }

    #[test]
    fn test_thai_unicode_resilience_under_truncation_and_adversarial_inputs() {
        let (_dir, paths) = test_paths();

        // Exhaustive byte-boundary truncation across Thai combining vowels & tone marks
        let thai_text = "ก้ขิคุ้มครองข้อมูลภาษาไทยและสระอำ";
        for max_bytes in 0..=thai_text.len() {
            let cut = truncate_utf8_bytes(thai_text, max_bytes);
            assert!(cut.len() <= max_bytes);
            assert!(thai_text.is_char_boundary(cut.len()));
            if cut.len() < thai_text.len() {
                let next_ch = thai_text[cut.len()..].chars().next().unwrap();
                assert!(
                    !is_hashtag_combining_mark(next_ch),
                    "split Thai combining mark at limit {max_bytes}: {cut:?}"
                );
            }
        }

        // OCR & ASR stores reject path-traversal image/audio paths while preserving Thai records
        let bad_ocr = OcrRecord {
            image: "../../etc/passwd".to_string(),
            text: "should be skipped".to_string(),
            source: "evil".to_string(),
            split: "train".to_string(),
        };
        let good_ocr = OcrRecord {
            image: "/scans/ใบเสร็จ_01.png".to_string(),
            text: "ใบเสร็จภาษาไทย คุ้มครองข้อมูล".to_string(),
            source: "receipts".to_string(),
            split: "train".to_string(),
        };
        fs::write(
            paths.ocr.join("ocr.jsonl"),
            format!(
                "{}\n{}\n",
                serde_json::to_string(&bad_ocr).unwrap(),
                serde_json::to_string(&good_ocr).unwrap()
            ),
        )
        .unwrap();

        let bad_asr = AsrRecord {
            audio: "..\\windows\\win.ini".to_string(),
            text: "should be skipped".to_string(),
            duration_sec: Some(1.0),
            lang: Some("th".to_string()),
            source: "evil".to_string(),
            split: "train".to_string(),
        };
        let good_asr = AsrRecord {
            audio: "/audio/ประชุม_01.wav".to_string(),
            text: "ถอดเสียงภาษาไทยสำหรับคลังความรู้".to_string(),
            duration_sec: Some(5.5),
            lang: Some("th".to_string()),
            source: "meetings".to_string(),
            split: "train".to_string(),
        };
        fs::write(
            paths.asr.join("asr.jsonl"),
            format!(
                "{}\n{}\n",
                serde_json::to_string(&bad_asr).unwrap(),
                serde_json::to_string(&good_asr).unwrap()
            ),
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "thai-sec".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: true,
            paths: Vec::new(),
            redact_pii: false,
            ..BrainIngestConfig::default()
        };
        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.ocr_asr_ingested, 2);
        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 2);
        assert!(docs.iter().any(|d| d.content.contains("ใบเสร็จภาษาไทย")));
        assert!(docs.iter().any(|d| d.content.contains("ถอดเสียงภาษาไทย")));
        assert!(!docs.iter().any(|d| d.content.contains("should be skipped")));
    }

    #[test]
    fn test_extract_wikilinks_tables_one_line_fences_and_inline_backticks() {
        let md = "\
| Topic | Reference |
| --- | --- |
| Architecture | [[Note\\|Alias]] |
| Section | [[Guide#Overview\\|Display]] |
| Spaced | [[Spaced Note \\| Label]] |
| Thai | [[บันทึกภาษาไทย\\|ชื่อแสดง]] |

Inline code `[[FakeInline]]` and ``[[FakeDoubleInline]]`` should be skipped, while [[AfterInline]] stays.

```[[FakeOneLine]]```
[[AfterOneLineFence]]

```[[FakeSameLine]]``` followed by [[SameLineReal]]

~~~[[FakeTildeOneLine]]~~~
[[AfterTildeOneLine]]

```rust
let fake = \"[[FakeMultiLine]]\";
```

````markdown
```
[[FakeNestedFence]]
```
````

~~~
[[FakeTildeMultiLine]]
~~~

See [Jump](#anchor-heading) and #real-tag plus `[[StillFake]]`.
";

        let links = extract_wikilinks(md);
        assert_eq!(
            links,
            vec![
                "AfterInline".to_string(),
                "AfterOneLineFence".to_string(),
                "AfterTildeOneLine".to_string(),
                "Guide".to_string(),
                "Note".to_string(),
                "SameLineReal".to_string(),
                "Spaced Note".to_string(),
                "บันทึกภาษาไทย".to_string(),
            ]
        );

        let tags = extract_hashtags(md);
        assert_eq!(tags, vec!["real-tag".to_string()]);
    }

    #[test]
    fn test_parse_markdown_frontmatter_inline_comments_quoted_and_unquoted() {
        let md = "\
---
title: My Note # draft note
tags: [rust, thai] # core
date: 2025-06-15 # published date
type: rule # why this rule exists
quoted_double: \"C# Guide\" # double-quoted hash
quoted_single: '#hashtag' # single-quoted hash
apostrophe: Bob's C# Guide # unquoted apostrophe and C#
aliases: # block list comment
  - First Alias # trailing list comment
  - \"Alias #2\" # keep hash inside quotes
related:
  - \"[[Design Doc\\|Design]]\" # table-escaped pipe
---
Body text here.
";
        let fm = parse_markdown_frontmatter(md);
        assert!(fm.has_frontmatter);
        assert_eq!(fm.title.as_deref(), Some("My Note"));
        assert_eq!(fm.tags, vec!["rust".to_string(), "thai".to_string()]);
        assert_eq!(fm.date.as_deref(), Some("2025-06-15T00:00:00+00:00"));
        assert_eq!(fm.metadata.get("type").map(String::as_str), Some("rule"));
        assert_eq!(
            fm.metadata.get("quoted_double").map(String::as_str),
            Some("C# Guide")
        );
        assert_eq!(
            fm.metadata.get("quoted_single").map(String::as_str),
            Some("#hashtag")
        );
        assert_eq!(
            fm.metadata.get("apostrophe").map(String::as_str),
            Some("Bob's C# Guide")
        );
        assert_eq!(
            fm.aliases,
            vec!["First Alias".to_string(), "Alias #2".to_string()]
        );
        assert_eq!(fm.related, vec!["Design Doc".to_string()]);

        let quoted_title_double = "---\ntitle: \"C# Guide\" # comment\n---\nBody\n";
        assert_eq!(
            parse_markdown_frontmatter(quoted_title_double)
                .title
                .as_deref(),
            Some("C# Guide")
        );

        let quoted_title_single = "---\ntitle: '#hashtag' # comment\n---\nBody\n";
        assert_eq!(
            parse_markdown_frontmatter(quoted_title_single)
                .title
                .as_deref(),
            Some("#hashtag")
        );
    }

    #[test]
    fn test_ingest_brain_enforces_exclude_json_and_legacy_exclude_txt() {
        let (dir, paths) = test_paths();
        let workspace = dir.path().join("workspace");
        let excluded_dir = workspace.join("secret");
        let sibling_dir = workspace.join("secret2");
        let public_dir = workspace.join("public");
        let legacy_excluded = dir.path().join("legacy_excluded");

        fs::create_dir_all(&excluded_dir).unwrap();
        fs::create_dir_all(&sibling_dir).unwrap();
        fs::create_dir_all(&public_dir).unwrap();
        fs::create_dir_all(&legacy_excluded).unwrap();

        fs::write(excluded_dir.join("hidden.md"), "# Hidden\nShould be excluded.").unwrap();
        fs::write(sibling_dir.join("sibling.md"), "# Sibling\nPrefix name must not be excluded.")
            .unwrap();
        fs::write(public_dir.join("ok.md"), "# Public\nReadable public note.").unwrap();
        fs::write(
            legacy_excluded.join("legacy.md"),
            "# Legacy\nExcluded via legacy exclude.txt.",
        )
        .unwrap();

        // Configure <paths.brain>/exclude.json and legacy <paths.root>/exclude.txt
        fs::write(
            paths.brain.join("exclude.json"),
            serde_json::to_string(&[excluded_dir.to_string_lossy().into_owned()]).unwrap(),
        )
        .unwrap();
        fs::write(
            paths.root.join("exclude.txt"),
            format!("# comment line\n{}\n", legacy_excluded.display()),
        )
        .unwrap();

        // Add sessions: one inside excluded_dir (must be skipped) and one in sibling_dir (must be kept)
        let claude_dir = paths.sessions.join("claude");
        fs::create_dir_all(&claude_dir).unwrap();
        let excluded_msg = MessageRecord {
            source: "claude".to_string(),
            session: "sess-excluded".to_string(),
            role: "user".to_string(),
            text: "Confidential discussion in excluded folder".to_string(),
            ts: Some("2026-12-26T10:00:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some(excluded_dir.join("sub").to_string_lossy().into_owned()),
            tool_calls: Vec::new(),
        };
        let sibling_msg = MessageRecord {
            source: "claude".to_string(),
            session: "sess-sibling".to_string(),
            role: "user".to_string(),
            text: "Allowed discussion in sibling folder".to_string(),
            ts: Some("2026-12-26T10:05:00Z".to_string()),
            model: Some("claude-sonnet".to_string()),
            cwd: Some(sibling_dir.join("sub").to_string_lossy().into_owned()),
            tool_calls: Vec::new(),
        };
        fs::write(
            claude_dir.join("sess-excluded.jsonl"),
            format!("{}\n", serde_json::to_string(&excluded_msg).unwrap()),
        )
        .unwrap();
        fs::write(
            claude_dir.join("sess-sibling.jsonl"),
            format!("{}\n", serde_json::to_string(&sibling_msg).unwrap()),
        )
        .unwrap();

        let cfg = BrainIngestConfig {
            namespace: "excl".to_string(),
            include_sessions: true,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![
                workspace.to_string_lossy().into_owned(),
                legacy_excluded.to_string_lossy().into_owned(),
            ],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let report = ingest_brain(&paths, &cfg).unwrap();
        assert_eq!(report.files_ingested, 2);
        assert_eq!(report.sessions_ingested, 1);
        assert_eq!(report.documents_total, 3);

        let docs = load_documents(&paths).unwrap();
        assert!(docs.iter().any(|d| d.title == "Sibling"));
        assert!(docs.iter().any(|d| d.title == "Public"));
        assert!(!docs.iter().any(|d| d.title == "Hidden"));
        assert!(!docs.iter().any(|d| d.title == "Legacy"));
        assert!(docs
            .iter()
            .any(|d| d.kind == BrainDocKind::Session && d.content.contains("Allowed discussion")));
        assert!(!docs
            .iter()
            .any(|d| d.content.contains("Confidential discussion")));

        // Verify object-form exclude.json (`{"folders": [...]}`) is also recognized
        let (_dir2, paths2) = test_paths();
        fs::write(
            paths2.brain.join("exclude.json"),
            serde_json::json!({
                "folders": [excluded_dir.to_string_lossy().into_owned()]
            })
            .to_string(),
        )
        .unwrap();
        let mut warnings = Vec::new();
        let loaded = load_excluded_dirs(&paths2, &mut warnings);
        assert!(warnings.is_empty());
        assert!(is_path_excluded(&excluded_dir.join("nested.md"), &loaded));
        assert!(!is_path_excluded(&sibling_dir.join("sibling.md"), &loaded));
    }

    #[cfg(unix)]
    #[test]
    fn test_ingest_brain_emits_structured_unreadable_warnings() {
        use std::os::unix::fs::PermissionsExt;

        let (dir, paths) = test_paths();
        let root = dir.path().join("perm_test");
        fs::create_dir_all(&root).unwrap();

        let ok_file = root.join("readable.md");
        fs::write(&ok_file, "# Readable\nThis file can be read.").unwrap();

        let blocked_file = root.join("blocked.md");
        fs::write(&blocked_file, "# Blocked\nNo permission.").unwrap();
        fs::set_permissions(&blocked_file, fs::Permissions::from_mode(0o000)).unwrap();

        let blocked_dir = root.join("blocked_dir");
        fs::create_dir_all(&blocked_dir).unwrap();
        fs::write(blocked_dir.join("nested.md"), "# Nested\nInside blocked dir.").unwrap();
        fs::set_permissions(&blocked_dir, fs::Permissions::from_mode(0o000)).unwrap();

        let enforce_unreadable = File::open(&blocked_file).is_err();

        let cfg = BrainIngestConfig {
            namespace: "perm".to_string(),
            include_sessions: false,
            include_memories: false,
            include_ocr_asr: false,
            paths: vec![root.to_string_lossy().into_owned()],
            redact_pii: false,
            ..BrainIngestConfig::default()
        };

        let result = ingest_brain(&paths, &cfg);

        let _ = fs::set_permissions(&blocked_file, fs::Permissions::from_mode(0o644));
        let _ = fs::set_permissions(&blocked_dir, fs::Permissions::from_mode(0o755));

        let report = result.unwrap();
        let docs = load_documents(&paths).unwrap();
        assert!(docs.iter().any(|d| d.title == "Readable"));

        if enforce_unreadable {
            assert_eq!(report.files_ingested, 1);
            assert!(report
                .warnings
                .iter()
                .any(|w| w.starts_with("unreadable: ") && w.contains("blocked.md")));
            assert!(report
                .warnings
                .iter()
                .any(|w| w.starts_with("unreadable: ") && w.contains("blocked_dir")));
            assert!(!docs.iter().any(|d| d.title == "Blocked"));
            assert!(!docs.iter().any(|d| d.title == "Nested"));
        }
    }

    #[test]
    fn test_ingest_noseknows_notes_dir_scopes_frontmatter_redaction_and_incremental() {
        let (dir, paths) = test_paths();
        let nk_home = dir.path().join(".noseknows");
        let notes_dir = nk_home.join("brain").join("notes");
        let client_a_dir = notes_dir.join("client_a");
        let client_a_sub = client_a_dir.join("runbooks");
        let thai_dir = notes_dir.join("thai_project");
        let excluded_dir = notes_dir.join("excluded_client");
        let hidden_dir = notes_dir.join(".trash");

        fs::create_dir_all(&client_a_sub).unwrap();
        fs::create_dir_all(&thai_dir).unwrap();
        fs::create_dir_all(&excluded_dir).unwrap();
        fs::create_dir_all(&hidden_dir).unwrap();

        // Root global note -> namespace "default"
        fs::write(
            notes_dir.join("global_conventions.md"),
            "\
---
title: Global Engineering Conventions
kind: fact
source: claude/sess-global.jsonl
said: \"Always run atomic writes for JSONL stores\"
---
Keep local JSONL stores crash-safe and deterministic.
",
        )
        .unwrap();

        // Scoped note under client_a/ with kind: rule, said containing a secret, and body secret/email
        let client_a_rule_path = client_a_dir.join("deploy_rule.md");
        fs::write(
            &client_a_rule_path,
            concat!("\
---
title: Client A Deploy Policy
kind: rule
source: claude/sess-client-a.jsonl
said: \"Never deploy on Fridays using key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456\"
replaces: client_a/old_deploy.md
scope: client_a
---
Do not ship Client A releases on Fridays.
Token ghp", "_1234567890abcdefghijklmnopqrstuvwxyz12 and ops@client-a.example.com must never leak.
"),
        )
        .unwrap();

        // Nested note under client_a/runbooks/ -> still maps to first-level scope "client_a"
        fs::write(
            client_a_sub.join("rollback.md"),
            "# Rollback Checklist\nRun automated snapshot restore before redeploy.\n",
        )
        .unwrap();

        // Scoped Thai note under thai_project/ with Thai frontmatter said quote & wikilink
        fs::write(
            thai_dir.join("thai_backup_rule.md"),
            "\
---
title: กฎการสำรองข้อมูล
kind: rule
source: codex/sess-thai-01.jsonl
said: \"ห้ามลบข้อมูลลูกค้าก่อนสำรองข้อมูลทุกครั้ง\"
---
ต้องสำรองฐานข้อมูลและตรวจสอบความถูกต้องของภาษาไทยเสมอ ดู [[Deployment Checklist]]
",
        )
        .unwrap();

        // Hidden file, hidden dir, non-.md file, and excluded directory (all must be skipped)
        fs::write(notes_dir.join(".hidden_note.md"), "# Hidden\nDo not ingest.").unwrap();
        fs::write(hidden_dir.join("deleted.md"), "# Deleted\nDo not ingest.").unwrap();
        fs::write(client_a_dir.join("ignored.txt"), "Plain text ignored by NoseKnows ingest.")
            .unwrap();
        fs::write(
            excluded_dir.join("private_secret.md"),
            "# Excluded\nShould never enter corpus.",
        )
        .unwrap();

        fs::write(
            paths.brain.join("exclude.json"),
            serde_json::to_string(&[excluded_dir.to_string_lossy().into_owned()]).unwrap(),
        )
        .unwrap();

        // First call: ingests 4 valid .md notes with secret/PII redaction enabled
        let first = ingest_noseknows_notes_dir(&paths, &nk_home, true).unwrap();
        assert_eq!(first.documents_added, 4);
        assert_eq!(first.documents_updated, 0);
        assert_eq!(first.documents_skipped_unchanged, 0);
        assert_eq!(first.files_ingested, 4);
        assert_eq!(first.documents_total, 4);
        assert!(first.chunks_total >= 4);
        assert!(first.pii_redactions >= 3);

        let docs = load_documents(&paths).unwrap();
        assert_eq!(docs.len(), 4);

        let global_doc = docs
            .iter()
            .find(|d| d.title == "Global Engineering Conventions")
            .unwrap();
        assert_eq!(global_doc.namespace, "default");
        assert_eq!(
            global_doc.metadata.get("quote").map(String::as_str),
            Some("Always run atomic writes for JSONL stores")
        );
        assert_eq!(
            global_doc.metadata.get("kind").map(String::as_str),
            Some("fact")
        );
        assert_eq!(
            global_doc.metadata.get("source").map(String::as_str),
            Some("claude/sess-global.jsonl")
        );

        let client_doc = docs
            .iter()
            .find(|d| d.title == "Client A Deploy Policy")
            .unwrap();
        assert_eq!(client_doc.namespace, "client_a");
        assert_eq!(
            client_doc.metadata.get("kind").map(String::as_str),
            Some("rule")
        );
        assert_eq!(
            client_doc.metadata.get("replaces").map(String::as_str),
            Some("client_a/old_deploy.md")
        );
        let client_quote = client_doc.metadata.get("quote").unwrap();
        assert!(client_quote.contains("Never deploy on Fridays"));
        assert!(client_quote.contains("[REDACTED]"));
        assert!(!client_quote.contains("sk-proj-"));
        assert!(!client_doc.content.contains("ghp_1234567890"));
        assert!(!client_doc.content.contains("ops@client-a.example.com"));
        assert!(client_doc.content.contains("[REDACTED]"));
        assert!(client_doc.tags.iter().any(|t| t == "rule"));
        assert!(client_doc.tags.iter().any(|t| t == "noseknows"));

        let nested_doc = docs
            .iter()
            .find(|d| d.title == "Rollback Checklist")
            .unwrap();
        assert_eq!(nested_doc.namespace, "client_a");

        let thai_doc = docs
            .iter()
            .find(|d| d.title == "กฎการสำรองข้อมูล")
            .unwrap();
        assert_eq!(thai_doc.namespace, "thai_project");
        assert_eq!(
            thai_doc.metadata.get("kind").map(String::as_str),
            Some("rule")
        );
        assert_eq!(
            thai_doc.metadata.get("quote").map(String::as_str),
            Some("ห้ามลบข้อมูลลูกค้าก่อนสำรองข้อมูลทุกครั้ง")
        );
        assert_eq!(thai_doc.wikilinks, vec!["Deployment Checklist".to_string()]);

        // Hidden, excluded, and non-md files must not appear
        assert!(!docs.iter().any(|d| d.title == "Hidden"));
        assert!(!docs.iter().any(|d| d.title == "Deleted"));
        assert!(!docs.iter().any(|d| d.title == "Excluded"));
        assert!(!docs.iter().any(|d| d.content.contains("Plain text ignored")));

        // Chunks carry matching per-scope namespaces
        let chunks = load_chunks(&paths).unwrap();
        assert_eq!(chunks.len(), first.chunks_total);
        assert!(chunks.iter().any(|c| c.namespace == "default"));
        assert!(chunks.iter().any(|c| c.namespace == "client_a"));
        assert!(chunks.iter().any(|c| c.namespace == "thai_project"));

        // Second call with unchanged files: incremental skip for all 4 notes
        let second = ingest_noseknows_notes_dir(&paths, &nk_home, true).unwrap();
        assert_eq!(second.documents_added, 0);
        assert_eq!(second.documents_updated, 0);
        assert_eq!(second.files_ingested, 0);
        assert_eq!(second.documents_skipped_unchanged, 4);
        assert_eq!(second.documents_total, 4);
        assert_eq!(second.chunks_total, first.chunks_total);

        // Edit one note and re-ingest: only that note updates
        fs::write(
            &client_a_rule_path,
            "\
---
title: Client A Deploy Policy
kind: rule
source: claude/sess-client-a.jsonl
said: \"Never deploy on Fridays or holidays\"
---
Updated policy: no Friday or holiday deployments for Client A.
",
        )
        .unwrap();
        let third = ingest_noseknows_notes_dir(&paths, &nk_home, true).unwrap();
        assert_eq!(third.documents_added, 0);
        assert_eq!(third.documents_updated, 1);
        assert_eq!(third.files_ingested, 1);
        assert_eq!(third.documents_skipped_unchanged, 3);
        assert_eq!(third.documents_total, 4);
    }

    #[test]
    fn test_ingest_noseknows_notes_dir_direct_notes_dir_and_scopes_subdir() {
        let (dir, paths) = test_paths();
        let direct_notes = dir.path().join("direct_notes");
        let scopes_beta = direct_notes.join("scopes").join("beta_team");
        let direct_alpha = direct_notes.join("alpha_team");
        fs::create_dir_all(&scopes_beta).unwrap();
        fs::create_dir_all(&direct_alpha).unwrap();

        fs::write(
            direct_notes.join("root.md"),
            "# Shared Root\nShared across scopes.\n",
        )
        .unwrap();
        fs::write(
            direct_alpha.join("alpha.md"),
            "---\nkind: lesson\nsaid: \"Keep raw contact a@b.co when redaction is off\"\n---\nAlpha body for a@b.co\n",
        )
        .unwrap();
        fs::write(
            scopes_beta.join("beta.md"),
            "---\ntype: rule\nquote: \"Always pin dependency versions\"\n---\nBeta scope rule.\n",
        )
        .unwrap();

        // Direct notes directory (no brain/notes subdir) is accepted when it contains .md files
        let report = ingest_noseknows_notes_dir(&paths, &direct_notes, false).unwrap();
        assert_eq!(report.documents_added, 3);
        assert_eq!(report.pii_redactions, 0);

        let docs = load_documents(&paths).unwrap();
        let root_doc = docs.iter().find(|d| d.title == "Shared Root").unwrap();
        assert_eq!(root_doc.namespace, "default");

        let alpha_doc = docs.iter().find(|d| d.namespace == "alpha_team").unwrap();
        assert_eq!(
            alpha_doc.metadata.get("quote").map(String::as_str),
            Some("Keep raw contact a@b.co when redaction is off")
        );
        assert!(alpha_doc.content.contains("a@b.co"));

        let beta_doc = docs.iter().find(|d| d.namespace == "beta_team").unwrap();
        assert_eq!(
            beta_doc.metadata.get("kind").map(String::as_str),
            Some("rule")
        );
        assert_eq!(
            beta_doc.metadata.get("quote").map(String::as_str),
            Some("Always pin dependency versions")
        );

        // Empty directory with neither brain/notes nor .md files returns an error
        let empty_dir = dir.path().join("empty_home");
        fs::create_dir_all(&empty_dir).unwrap();
        assert!(ingest_noseknows_notes_dir(&paths, &empty_dir, true).is_err());
    }

    #[test]
    fn test_ingest_noseknows_notes_dir_rejects_nul_and_escaping_symlinks() {
        let (dir, paths) = test_paths();

        // Reject NUL byte in path
        let nul_path = PathBuf::from(format!("{}\0evil", dir.path().display()));
        assert!(ingest_noseknows_notes_dir(&paths, &nul_path, true).is_err());

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;

            let outside_secret = dir.path().join("outside_secret.md");
            fs::write(&outside_secret, "# Secret\nTop secret outside vault.").unwrap();

            let nk_home = dir.path().join("nk_home");
            let notes_dir = nk_home.join("brain").join("notes");
            fs::create_dir_all(&notes_dir).unwrap();
            fs::write(notes_dir.join("safe.md"), "# Safe Note\nAllowed content.").unwrap();
            symlink(&outside_secret, notes_dir.join("escape.md")).unwrap();

            // Symlink passed as noseknows_home is rejected
            let home_link = dir.path().join("home_link");
            symlink(&nk_home, &home_link).unwrap();
            assert!(ingest_noseknows_notes_dir(&paths, &home_link, true).is_err());

            // Escaping symlink for brain/notes is rejected
            let evil_home = dir.path().join("evil_home");
            fs::create_dir_all(evil_home.join("brain")).unwrap();
            let external_dir = dir.path().join("external_notes");
            fs::create_dir_all(&external_dir).unwrap();
            fs::write(external_dir.join("leak.md"), "# Leak\nOutside notes.").unwrap();
            symlink(&external_dir, evil_home.join("brain").join("notes")).unwrap();
            assert!(ingest_noseknows_notes_dir(&paths, &evil_home, true).is_err());

            // Escaping file symlink inside valid notes dir is skipped with warning
            let report = ingest_noseknows_notes_dir(&paths, &nk_home, true).unwrap();
            assert_eq!(report.documents_added, 1);
            assert!(report.warnings.iter().any(|w| w.contains("skipped symlink")));
            let docs = load_documents(&paths).unwrap();
            assert_eq!(docs.len(), 1);
            assert_eq!(docs[0].title, "Safe Note");
            assert!(!docs.iter().any(|d| d.content.contains("Top secret")));
        }
    }

    #[test]
    fn test_ingest_delta_paths_add_unchanged_skip_and_modify() {
        let (dir, paths) = test_paths();
        let notes = dir.path().join("delta_notes");
        fs::create_dir_all(&notes).unwrap();

        // Empty no-op delta must not create documents.jsonl or chunks.jsonl
        let noop = ingest_delta_paths(&paths, &[], &[], "   ", true).unwrap();
        assert_eq!(noop.docs_updated, 0);
        assert_eq!(noop.docs_removed, 0);
        assert!(noop.changed_doc_ids.is_empty());
        assert!(noop.removed_doc_ids.is_empty());
        assert!(noop.removed_chunk_ids.is_empty());
        assert!(noop.added_chunks.is_empty());
        assert!(!documents_file(&paths).exists());
        assert!(!chunks_file(&paths).exists());

        let alpha = notes.join("alpha.md");
        let beta = notes.join("beta.md");
        fs::write(
            &alpha,
            concat!("# Alpha\nInitial architecture notes with contact ops@example.com and key sk-", "proj-abcdefghijklmnopqrstuvwxyz123456.\n"),
        )
        .unwrap();
        fs::write(&beta, "# Beta\nUnchanged companion note.\n").unwrap();

        // Add two new files with blank namespace (defaults to "default") and PII redaction enabled
        let added = ingest_delta_paths(&paths, &[alpha.clone(), beta.clone()], &[], "   ", true)
            .unwrap();
        assert_eq!(added.docs_updated, 2);
        assert_eq!(added.docs_removed, 0);
        assert_eq!(added.changed_doc_ids.len(), 2);
        assert!(added.removed_doc_ids.is_empty());
        assert!(added.removed_chunk_ids.is_empty());
        assert!(added.added_chunks.len() >= 2);

        let docs_after_add = load_documents(&paths).unwrap();
        let chunks_after_add = load_chunks(&paths).unwrap();
        assert_eq!(docs_after_add.len(), 2);
        assert_eq!(chunks_after_add.len(), added.added_chunks.len());
        let alpha_doc = docs_after_add.iter().find(|d| d.title == "Alpha").unwrap();
        assert_eq!(alpha_doc.namespace, "default");
        assert!(!alpha_doc.content.contains("ops@example.com"));
        assert!(!alpha_doc.content.contains("sk-proj-"));
        assert!(alpha_doc.content.contains("[REDACTED]"));

        let alpha_id = alpha_doc.id.clone();
        let old_alpha_chunk_ids: Vec<String> = chunks_after_add
            .iter()
            .filter(|c| c.doc_id == alpha_id)
            .map(|c| c.id.clone())
            .collect();
        assert!(!old_alpha_chunk_ids.is_empty());

        // Re-running on unchanged files must skip completely
        let unchanged =
            ingest_delta_paths(&paths, &[alpha.clone(), beta.clone()], &[], "", true).unwrap();
        assert_eq!(unchanged.docs_updated, 0);
        assert_eq!(unchanged.docs_removed, 0);
        assert!(unchanged.changed_doc_ids.is_empty());
        assert!(unchanged.removed_doc_ids.is_empty());
        assert!(unchanged.removed_chunk_ids.is_empty());
        assert!(unchanged.added_chunks.is_empty());

        // Modify alpha only: beta skipped, alpha old chunks recorded in removed_chunk_ids
        fs::write(
            &alpha,
            "# Alpha\nUpdated delta architecture notes with fresh details.\n",
        )
        .unwrap();
        let modified =
            ingest_delta_paths(&paths, &[alpha, beta], &[], "default", true).unwrap();
        assert_eq!(modified.docs_updated, 1);
        assert_eq!(modified.docs_removed, 0);
        assert_eq!(modified.changed_doc_ids, vec![alpha_id.clone()]);
        assert!(modified.removed_doc_ids.is_empty());
        for old_cid in &old_alpha_chunk_ids {
            assert!(modified.removed_chunk_ids.contains(old_cid));
        }
        assert!(!modified.added_chunks.is_empty());
        assert!(modified
            .added_chunks
            .iter()
            .all(|c| c.doc_id == alpha_id && c.text.contains("Updated delta architecture")));

        let docs_after_mod = load_documents(&paths).unwrap();
        assert_eq!(docs_after_mod.len(), 2);
        let updated_alpha = docs_after_mod.iter().find(|d| d.id == alpha_id).unwrap();
        assert!(updated_alpha.content.contains("Updated delta architecture"));
    }

    #[test]
    fn test_ingest_delta_paths_remove_deleted_and_missing_paths() {
        let (dir, paths) = test_paths();
        let notes = dir.path().join("remove_notes");
        fs::create_dir_all(&notes).unwrap();

        let keep = notes.join("keep.md");
        let doomed = notes.join("doomed.md");
        fs::write(&keep, "# Keep\nPersistent project guide.\n").unwrap();
        fs::write(&doomed, "# Doomed\nTemporary scratch file.\n").unwrap();

        let initial =
            ingest_delta_paths(&paths, &[keep, doomed.clone()], &[], "work", false).unwrap();
        assert_eq!(initial.docs_updated, 2);

        let docs_before = load_documents(&paths).unwrap();
        let chunks_before = load_chunks(&paths).unwrap();
        let doomed_id = docs_before
            .iter()
            .find(|d| d.title == "Doomed")
            .unwrap()
            .id
            .clone();
        let doomed_chunk_ids: Vec<String> = chunks_before
            .iter()
            .filter(|c| c.doc_id == doomed_id)
            .map(|c| c.id.clone())
            .collect();
        assert!(!doomed_chunk_ids.is_empty());

        // Delete doomed.md from disk, then pass non-canonical deleted path + missing changed path
        fs::remove_file(&doomed).unwrap();
        let missing_changed = notes.join("does_not_exist.md");
        let removed = ingest_delta_paths(
            &paths,
            &[missing_changed],
            std::slice::from_ref(&doomed),
            "work",
            false,
        )
        .unwrap();

        assert_eq!(removed.docs_updated, 0);
        assert_eq!(removed.docs_removed, 1);
        assert!(removed.changed_doc_ids.is_empty());
        assert!(removed.added_chunks.is_empty());
        assert_eq!(removed.removed_doc_ids, vec![doomed_id.clone()]);
        for cid in &doomed_chunk_ids {
            assert!(removed.removed_chunk_ids.contains(cid));
        }

        let docs_after = load_documents(&paths).unwrap();
        let chunks_after = load_chunks(&paths).unwrap();
        assert_eq!(docs_after.len(), 1);
        assert_eq!(docs_after[0].title, "Keep");
        assert_eq!(docs_after[0].namespace, "work");
        assert!(chunks_after.iter().all(|c| c.doc_id != doomed_id));

        // Removing the same path a second time is a no-op
        let repeat = ingest_delta_paths(&paths, &[], &[doomed], "work", false).unwrap();
        assert_eq!(repeat.docs_updated, 0);
        assert_eq!(repeat.docs_removed, 0);
        assert!(repeat.removed_doc_ids.is_empty());
        assert!(repeat.removed_chunk_ids.is_empty());
    }

    #[test]
    fn test_ingest_delta_paths_enforces_excluded_folders() {
        let (dir, paths) = test_paths();
        let public_dir = dir.path().join("public");
        let secret_dir = dir.path().join("secret");
        fs::create_dir_all(&public_dir).unwrap();
        fs::create_dir_all(&secret_dir).unwrap();

        let public_md = public_dir.join("public.md");
        let old_secret_md = secret_dir.join("already_ingested.md");
        let new_secret_md = secret_dir.join("new_secret.md");
        fs::write(&public_md, "# Public\nVisible knowledge base entry.\n").unwrap();
        fs::write(&old_secret_md, "# Old Secret\nIngested before exclusion.\n").unwrap();
        fs::write(&new_secret_md, "# New Secret\nMust never be ingested.\n").unwrap();

        // Ingest public + old_secret before excluding secret_dir
        let seeded = ingest_delta_paths(
            &paths,
            &[public_md.clone(), old_secret_md],
            &[],
            "default",
            false,
        )
        .unwrap();
        assert_eq!(seeded.docs_updated, 2);

        let docs_before = load_documents(&paths).unwrap();
        let chunks_before = load_chunks(&paths).unwrap();
        let old_secret_id = docs_before
            .iter()
            .find(|d| d.title == "Old Secret")
            .unwrap()
            .id
            .clone();
        let old_secret_chunks: Vec<String> = chunks_before
            .iter()
            .filter(|c| c.doc_id == old_secret_id)
            .map(|c| c.id.clone())
            .collect();
        assert!(!old_secret_chunks.is_empty());

        // Exclude secret_dir and run delta ingest with unchanged public + new excluded file
        crate::brain::exclude::add_excluded_folder(&paths, &secret_dir).unwrap();
        let delta = ingest_delta_paths(
            &paths,
            &[public_md, new_secret_md],
            &[],
            "default",
            false,
        )
        .unwrap();

        assert_eq!(delta.docs_updated, 0);
        assert_eq!(delta.docs_removed, 1);
        assert!(delta.changed_doc_ids.is_empty());
        assert!(delta.added_chunks.is_empty());
        assert_eq!(delta.removed_doc_ids, vec![old_secret_id.clone()]);
        for cid in &old_secret_chunks {
            assert!(delta.removed_chunk_ids.contains(cid));
        }

        let docs_after = load_documents(&paths).unwrap();
        let chunks_after = load_chunks(&paths).unwrap();
        assert_eq!(docs_after.len(), 1);
        assert_eq!(docs_after[0].title, "Public");
        assert!(!docs_after.iter().any(|d| d.title.contains("Secret")));
        assert!(chunks_after.iter().all(|c| c.doc_id != old_secret_id));
    }
}
