//! Pure-Rust bidirectional exporter from PanyaForge Second Brain stores
//! (`memories.jsonl` and optionally `documents.jsonl`) to NoseKnows-compatible
//! plain-Markdown notes (`<notes_dir>/<slug>.md` and
//! `<notes_dir>/scopes/<scope>/<slug>.md`).
//!
//! Output files are 100% compatible with both upstream NoseKnows (`brain.py`)
//! and PanyaForge's NoseKnows importer (`ingest_noseknows_notes_dir`).

use crate::brain::ingest::load_documents;
use crate::brain::memory::list_active_memories;
use crate::brain::types::{BrainDocKind, BrainDocument, MemoryItem, MemoryKind};
use crate::config::{atomic_write, StorePaths};
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

const MAX_SLUG_CHARS: usize = 80;
const MAX_SLUG_BYTES: usize = 220;
const MAX_SCOPE_CHARS: usize = 60;
const MAX_SCOPE_BYTES: usize = 160;

fn default_true_export() -> bool {
    true
}

/// Configuration for exporting PanyaForge Second Brain items to NoseKnows
/// Markdown notes.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NoseKnowsExportConfig {
    pub out_dir: String,
    #[serde(default)]
    pub scope: Option<String>,
    #[serde(default)]
    pub include_docs: bool,
    #[serde(default = "default_true_export")]
    pub redact_secrets: bool,
}

impl Default for NoseKnowsExportConfig {
    fn default() -> Self {
        Self {
            out_dir: String::new(),
            scope: None,
            include_docs: false,
            redact_secrets: default_true_export(),
        }
    }
}

/// Summary report returned after exporting PanyaForge Second Brain entries to
/// NoseKnows Markdown files.
#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct NoseKnowsExportReport {
    pub out_dir: String,
    pub notes_dir: String,
    pub memories_exported: usize,
    pub docs_exported: usize,
    pub files_written: Vec<String>,
    pub skipped: usize,
}

struct NoteRenderInput<'a> {
    note_type: &'a str,
    title: &'a str,
    content: &'a str,
    tags: &'a [String],
    source: &'a str,
    said: Option<&'a str>,
    created: &'a str,
}

/// Export active PanyaForge memories (and optionally non-memory documents) into
/// a NoseKnows-compatible Markdown notes tree with valid YAML frontmatter,
/// scope directory conventions, collision-free filenames, optional secret
/// redaction, and atomic writes.
pub fn export_panyaforge_to_noseknows_md(
    paths: &StorePaths,
    cfg: &NoseKnowsExportConfig,
) -> Result<NoseKnowsExportReport> {
    let (out_path, notes_dir) = resolve_export_dirs(&cfg.out_dir)?;
    fs::create_dir_all(&notes_dir).with_context(|| {
        format!(
            "failed to create NoseKnows notes directory {}",
            notes_dir.display()
        )
    })?;

    let scope_filter = cfg
        .scope
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty());

    let mut report = NoseKnowsExportReport {
        out_dir: out_path.to_string_lossy().into_owned(),
        notes_dir: notes_dir.to_string_lossy().into_owned(),
        ..NoseKnowsExportReport::default()
    };
    let mut reserved_lower: HashSet<String> = HashSet::new();

    let memories = list_active_memories(paths, scope_filter)?;
    for item in &memories {
        if let Some(written) =
            export_memory_item(&notes_dir, item, cfg.redact_secrets, &mut reserved_lower)?
        {
            report.memories_exported += 1;
            report.files_written.push(written);
        } else {
            report.skipped += 1;
        }
    }

    if cfg.include_docs {
        let docs = load_documents(paths)?;
        for doc in &docs {
            if let Some(ns) = scope_filter {
                let doc_ns = normalized_namespace(&doc.namespace);
                if !doc_ns.eq_ignore_ascii_case(ns) {
                    continue;
                }
            }
            if doc.kind == BrainDocKind::Memory {
                report.skipped += 1;
                continue;
            }
            if let Some(written) =
                export_brain_document(&notes_dir, doc, cfg.redact_secrets, &mut reserved_lower)?
            {
                report.docs_exported += 1;
                report.files_written.push(written);
            } else {
                report.skipped += 1;
            }
        }
    }

    Ok(report)
}

fn resolve_export_dirs(raw_out_dir: &str) -> Result<(PathBuf, PathBuf)> {
    if raw_out_dir.chars().any(is_disallowed_path_char) {
        bail!("out_dir must not contain NUL or control characters");
    }
    let trimmed = raw_out_dir.trim();
    if trimmed.is_empty() {
        bail!("out_dir must be non-empty");
    }

    let out_path = PathBuf::from(trimmed);
    for comp in out_path.components() {
        if matches!(comp, Component::ParentDir) {
            bail!("out_dir must not contain path traversal ('..')");
        }
    }

    ensure_not_symlink_dir(&out_path)?;

    let ends_with_notes = out_path
        .file_name()
        .and_then(|name| name.to_str())
        .is_some_and(|name| name.eq_ignore_ascii_case("notes"));

    let notes_dir = if ends_with_notes {
        out_path.clone()
    } else {
        out_path.join("notes")
    };

    if notes_dir != out_path {
        ensure_not_symlink_dir(&notes_dir)?;
    }

    Ok((out_path, notes_dir))
}

fn ensure_not_symlink_dir(path: &Path) -> Result<()> {
    match fs::symlink_metadata(path) {
        Ok(meta) => {
            if meta.file_type().is_symlink() {
                bail!("refusing to export through symlink path {}", path.display());
            }
            if !meta.is_dir() {
                bail!("export path is not a directory: {}", path.display());
            }
            Ok(())
        }
        Err(err) if err.kind() == ErrorKind::NotFound => Ok(()),
        Err(err) => {
            Err(err).with_context(|| format!("failed to inspect export path {}", path.display()))
        }
    }
}

fn is_disallowed_path_char(ch: char) -> bool {
    ch == '\0' || ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}')
}

fn normalized_namespace(ns: &str) -> &str {
    let trimmed = ns.trim();
    if trimmed.is_empty() {
        "default"
    } else {
        trimmed
    }
}

fn export_memory_item(
    notes_dir: &Path,
    item: &MemoryItem,
    redact_secrets: bool,
    reserved_lower: &mut HashSet<String>,
) -> Result<Option<String>> {
    let raw_content = item.content.trim();
    if raw_content.is_empty() {
        return Ok(None);
    }

    let content = maybe_redact(raw_content, redact_secrets);
    if content.trim().is_empty() {
        return Ok(None);
    }

    let raw_title = if item.title.trim().is_empty() {
        derive_fallback_title(raw_content, "Memory")
    } else {
        item.title.trim().to_string()
    };
    let title_redacted = maybe_redact(&raw_title, redact_secrets);
    let title = single_line_text(&title_redacted);
    let final_title = if title.is_empty() {
        derive_fallback_title(&content, "Memory")
    } else {
        title
    };

    let quote = item
        .metadata
        .get("quote")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| maybe_redact(s, redact_secrets))
        .filter(|s| !s.trim().is_empty());

    let tags = clean_tags(&item.tags, redact_secrets);
    let raw_id = item.id.trim();
    let raw_source = if raw_id.is_empty() {
        "panyaforge:memory".to_string()
    } else {
        format!("panyaforge:{raw_id}")
    };
    let source = single_line_text(&maybe_redact(&raw_source, redact_secrets));

    let created = resolve_timestamp(&item.created_at, &item.updated_at);
    let note_type = memory_note_type(item);

    let target_dir = resolve_target_dir(notes_dir, &item.namespace)?;
    let fallback_slug = if raw_id.is_empty() { "memory" } else { raw_id };
    let slug = sanitize_slug(&final_title, fallback_slug);
    let target_path = allocate_non_colliding_path(&target_dir, &slug, reserved_lower);

    let markdown = render_noseknows_markdown(&NoteRenderInput {
        note_type,
        title: &final_title,
        content: content.trim(),
        tags: &tags,
        source: &source,
        said: quote.as_deref(),
        created: &created,
    })?;

    atomic_write(&target_path, markdown.as_bytes()).with_context(|| {
        format!(
            "failed to write NoseKnows memory note {}",
            target_path.display()
        )
    })?;

    Ok(Some(target_path.to_string_lossy().into_owned()))
}

fn export_brain_document(
    notes_dir: &Path,
    doc: &BrainDocument,
    redact_secrets: bool,
    reserved_lower: &mut HashSet<String>,
) -> Result<Option<String>> {
    let raw_content = doc.content.trim();
    if raw_content.is_empty() {
        return Ok(None);
    }

    let content = maybe_redact(raw_content, redact_secrets);
    if content.trim().is_empty() {
        return Ok(None);
    }

    let raw_title = if doc.title.trim().is_empty() {
        derive_fallback_title(raw_content, "Document")
    } else {
        doc.title.trim().to_string()
    };
    let title_redacted = maybe_redact(&raw_title, redact_secrets);
    let title = single_line_text(&title_redacted);
    let final_title = if title.is_empty() {
        derive_fallback_title(&content, "Document")
    } else {
        title
    };

    let quote = doc
        .metadata
        .get("quote")
        .map(String::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(|s| maybe_redact(s, redact_secrets))
        .filter(|s| !s.trim().is_empty());

    let tags = clean_tags(&doc.tags, redact_secrets);
    let raw_id = doc.id.trim();
    let raw_source = if !doc.source.trim().is_empty() {
        doc.source.trim().to_string()
    } else if !raw_id.is_empty() {
        format!("panyaforge:doc:{raw_id}")
    } else {
        "panyaforge:doc".to_string()
    };
    let source = single_line_text(&maybe_redact(&raw_source, redact_secrets));

    let created = resolve_timestamp(&doc.created_at, &doc.updated_at);
    let target_dir = resolve_target_dir(notes_dir, &doc.namespace)?;
    let fallback_slug = if raw_id.is_empty() { "doc" } else { raw_id };
    let slug = sanitize_slug(&final_title, fallback_slug);
    let target_path = allocate_non_colliding_path(&target_dir, &slug, reserved_lower);

    let markdown = render_noseknows_markdown(&NoteRenderInput {
        note_type: "fact",
        title: &final_title,
        content: content.trim(),
        tags: &tags,
        source: &source,
        said: quote.as_deref(),
        created: &created,
    })?;

    atomic_write(&target_path, markdown.as_bytes()).with_context(|| {
        format!(
            "failed to write NoseKnows document note {}",
            target_path.display()
        )
    })?;

    Ok(Some(target_path.to_string_lossy().into_owned()))
}

fn memory_note_type(item: &MemoryItem) -> &'static str {
    let has_standing_rule = item.tags.iter().any(|tag| {
        tag.trim()
            .trim_start_matches('#')
            .eq_ignore_ascii_case("standing_rule")
    });
    if has_standing_rule || matches!(item.kind, MemoryKind::Preference | MemoryKind::Decision) {
        "rule"
    } else if matches!(item.kind, MemoryKind::BugFix | MemoryKind::Procedural) {
        "lesson"
    } else {
        "fact"
    }
}

fn maybe_redact(text: &str, redact_secrets: bool) -> String {
    if redact_secrets {
        crate::redact::redact(text)
    } else {
        text.to_string()
    }
}

fn resolve_timestamp(created_at: &str, updated_at: &str) -> String {
    let created = single_line_text(created_at);
    if !created.is_empty() {
        return created;
    }
    let updated = single_line_text(updated_at);
    if !updated.is_empty() {
        return updated;
    }
    Utc::now().to_rfc3339()
}

fn resolve_target_dir(notes_dir: &Path, namespace: &str) -> Result<PathBuf> {
    let Some(safe_scope) = sanitize_scope(namespace) else {
        return Ok(notes_dir.to_path_buf());
    };

    let scopes_dir = notes_dir.join("scopes");
    ensure_not_symlink_dir(&scopes_dir)?;
    let scope_dir = scopes_dir.join(&safe_scope);
    ensure_not_symlink_dir(&scope_dir)?;
    fs::create_dir_all(&scope_dir)
        .with_context(|| format!("failed to create scope directory {}", scope_dir.display()))?;
    Ok(scope_dir)
}

fn sanitize_scope(namespace: &str) -> Option<String> {
    let trimmed = namespace.trim();
    if trimmed.is_empty()
        || trimmed.eq_ignore_ascii_case("default")
        || trimmed.eq_ignore_ascii_case("shared")
    {
        return None;
    }

    let mut out = String::with_capacity(trimmed.len().min(MAX_SCOPE_BYTES));
    let mut prev_dash = false;
    for ch in trimmed.chars() {
        let allowed = ch.is_alphanumeric()
            || matches!(ch, '_' | '-')
            || ('\u{0E00}'..='\u{0E7F}').contains(&ch);
        if allowed && !is_disallowed_path_char(ch) {
            out.push(ch);
            prev_dash = ch == '-';
        } else if !prev_dash && !out.is_empty() {
            out.push('-');
            prev_dash = true;
        }
    }

    let cleaned = out.trim_matches(|c: char| c == '-' || c == '.' || c.is_whitespace());
    let truncated = truncate_safe_segment(cleaned, MAX_SCOPE_CHARS, MAX_SCOPE_BYTES);
    let final_scope = truncated
        .trim_matches(|c: char| c == '-' || c == '.' || c.is_whitespace())
        .to_string();

    if final_scope.is_empty() || final_scope == "." || final_scope == ".." {
        Some("scoped".to_string())
    } else {
        Some(final_scope)
    }
}

fn sanitize_slug(raw: &str, fallback: &str) -> String {
    let primary = sanitize_slug_inner(raw);
    if !primary.is_empty() {
        return primary;
    }
    let secondary = sanitize_slug_inner(fallback);
    if !secondary.is_empty() {
        return secondary;
    }
    "note".to_string()
}

fn sanitize_slug_inner(raw: &str) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(MAX_SLUG_BYTES));
    for ch in raw.chars() {
        if is_disallowed_path_char(ch)
            || matches!(
                ch,
                '/' | '\\' | ':' | '*' | '?' | '"' | '<' | '>' | '|' | '#' | '^' | '[' | ']'
            )
        {
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }

    while cleaned.contains("..") {
        cleaned = cleaned.replace("..", " ");
    }

    let collapsed = cleaned.split_whitespace().collect::<Vec<_>>().join(" ");
    let trimmed = collapsed.trim_matches(|c: char| c == ' ' || c == '.');
    let truncated = truncate_safe_segment(trimmed, MAX_SLUG_CHARS, MAX_SLUG_BYTES);
    let mut slug = truncated
        .trim_matches(|c: char| c == ' ' || c == '.')
        .to_string();

    if slug.is_empty() {
        return String::new();
    }

    if is_windows_reserved_name(&slug) {
        slug.push_str(" note");
    }

    slug
}

fn is_thai_combining_mark(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

/// Truncate `s` to at most `max_chars` Unicode scalar values AND at most `max_bytes`
/// UTF-8 bytes without splitting a Thai combining mark from its preceding base consonant.
fn truncate_safe_segment(s: &str, max_chars: usize, max_bytes: usize) -> String {
    if max_chars == 0 || max_bytes == 0 || s.is_empty() {
        return String::new();
    }

    let mut cut_idx = s.len();
    let mut next_is_combining = false;
    for (count, (byte_idx, ch)) in s.char_indices().enumerate() {
        let end = byte_idx + ch.len_utf8();
        if count >= max_chars || end > max_bytes {
            cut_idx = byte_idx;
            next_is_combining = is_thai_combining_mark(ch);
            break;
        }
    }

    if cut_idx == s.len() {
        return s.to_string();
    }

    let mut prefix = &s[..cut_idx];
    if next_is_combining {
        // Step back past any trailing combining marks and their base consonant so
        // we never leave a half-formed Thai cluster at the boundary.
        let mut trimmed = prefix;
        while let Some((idx, ch)) = trimmed.char_indices().next_back() {
            trimmed = &trimmed[..idx];
            if !is_thai_combining_mark(ch) {
                break;
            }
        }
        if !trimmed.is_empty() {
            prefix = trimmed;
        }
    }

    prefix.to_string()
}

fn is_windows_reserved_name(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name);
    let lower = stem.to_ascii_lowercase();
    matches!(
        lower.as_str(),
        "con"
            | "prn"
            | "aux"
            | "nul"
            | "com0"
            | "com1"
            | "com2"
            | "com3"
            | "com4"
            | "com5"
            | "com6"
            | "com7"
            | "com8"
            | "com9"
            | "lpt0"
            | "lpt1"
            | "lpt2"
            | "lpt3"
            | "lpt4"
            | "lpt5"
            | "lpt6"
            | "lpt7"
            | "lpt8"
            | "lpt9"
    )
}

fn allocate_non_colliding_path(
    dir: &Path,
    slug: &str,
    reserved_lower: &mut HashSet<String>,
) -> PathBuf {
    let mut n: usize = 1;
    loop {
        let file_name = if n == 1 {
            format!("{slug}.md")
        } else {
            format!("{slug} {n}.md")
        };
        let candidate = dir.join(&file_name);
        let key = candidate.to_string_lossy().to_lowercase();
        if !reserved_lower.contains(&key) && fs::symlink_metadata(&candidate).is_err() {
            reserved_lower.insert(key);
            return candidate;
        }
        n = n.saturating_add(1);
    }
}

fn single_line_text(s: &str) -> String {
    let cleaned: String = s
        .chars()
        .map(|ch| if is_disallowed_path_char(ch) { ' ' } else { ch })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn derive_fallback_title(content: &str, default_label: &str) -> String {
    content
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty())
        .map(|line| {
            let stripped = line.trim_start_matches('#').trim();
            let base = if stripped.is_empty() { line } else { stripped };
            truncate_safe_segment(&single_line_text(base), MAX_SLUG_CHARS, MAX_SLUG_BYTES)
        })
        .filter(|s| !s.is_empty())
        .unwrap_or_else(|| default_label.to_string())
}

fn clean_tags(raw_tags: &[String], redact_secrets: bool) -> Vec<String> {
    let mut out = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    for raw in raw_tags {
        let redacted = maybe_redact(raw, redact_secrets);
        let cleaned = single_line_text(redacted.trim().trim_start_matches('#'));
        if cleaned.is_empty() {
            continue;
        }
        let key = cleaned.to_lowercase();
        if seen.insert(key) {
            out.push(cleaned);
        }
    }
    out
}

fn needs_yaml_quoting(s: &str) -> bool {
    if s.is_empty() {
        return true;
    }
    if s.chars().any(|ch| {
        ch.is_whitespace()
            || ch.is_control()
            || matches!(
                ch,
                ':' | '#' | '"' | '\'' | ',' | '[' | ']' | '{' | '}' | '\\'
            )
    }) {
        return true;
    }
    matches!(
        s.chars().next(),
        Some('-' | '?' | '!' | '&' | '*' | '@' | '`' | '|' | '>' | '%')
    )
}

fn yaml_quote(s: &str) -> Result<String> {
    serde_json::to_string(s).context("failed to YAML-quote string")
}

fn format_yaml_tags(tags: &[String]) -> Result<String> {
    let quote_all = tags.iter().map(String::as_str).any(needs_yaml_quoting);
    let mut formatted = Vec::with_capacity(tags.len());
    for tag in tags {
        if quote_all {
            formatted.push(yaml_quote(tag)?);
        } else {
            formatted.push(tag.clone());
        }
    }
    Ok(format!("[{}]", formatted.join(", ")))
}

fn render_noseknows_markdown(input: &NoteRenderInput<'_>) -> Result<String> {
    let mut out = String::new();
    out.push_str("---\n");
    out.push_str("type: ");
    out.push_str(input.note_type);
    out.push('\n');

    if !input.tags.is_empty() {
        out.push_str("tags: ");
        out.push_str(&format_yaml_tags(input.tags)?);
        out.push('\n');
    }

    out.push_str("source: ");
    out.push_str(&yaml_quote(input.source)?);
    out.push('\n');

    if let Some(said) = input.said {
        let trimmed = said.trim();
        if !trimmed.is_empty() {
            out.push_str("said: ");
            out.push_str(&yaml_quote(trimmed)?);
            out.push('\n');
        }
    }

    out.push_str("created: ");
    out.push_str(&yaml_quote(input.created)?);
    out.push('\n');
    out.push_str("---\n");
    out.push_str("# ");
    out.push_str(input.title);
    out.push_str("\n\n");
    out.push_str(input.content);
    out.push('\n');

    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::ingest::{documents_file, ingest_noseknows_notes_dir, sync_memory_to_corpus};
    use crate::brain::memory::{memories_file, remember};
    use crate::brain::types::RememberRequest;
    use std::collections::BTreeMap;
    use tempfile::tempdir;

    fn test_paths(dir: &Path) -> StorePaths {
        let paths = StorePaths::from_root(dir.to_path_buf());
        paths.ensure_dirs().unwrap();
        paths
    }

    #[test]
    fn test_shared_and_scoped_note_placement() {
        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        remember(
            &paths,
            RememberRequest {
                title: Some("Default Shared Rule".to_string()),
                content: "Keep responses concise.".to_string(),
                kind: Some(MemoryKind::Preference),
                namespace: Some("default".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Explicit Shared Fact".to_string()),
                content: "Team timezone is Asia/Bangkok.".to_string(),
                kind: Some(MemoryKind::ProjectFact),
                namespace: Some("shared".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Client Deploy Checklist".to_string()),
                content: "Run smoke tests on staging before release.".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("client-acme".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let cfg = NoseKnowsExportConfig {
            out_dir: export_dir.path().to_string_lossy().into_owned(),
            ..NoseKnowsExportConfig::default()
        };
        let report = export_panyaforge_to_noseknows_md(&paths, &cfg).unwrap();

        assert_eq!(report.memories_exported, 3);
        assert_eq!(report.docs_exported, 0);
        assert_eq!(report.files_written.len(), 3);
        assert_eq!(report.skipped, 0);

        let notes_dir = export_dir.path().join("notes");
        assert_eq!(PathBuf::from(&report.notes_dir), notes_dir);
        assert!(notes_dir.join("Default Shared Rule.md").is_file());
        assert!(notes_dir.join("Explicit Shared Fact.md").is_file());
        assert!(notes_dir
            .join("scopes")
            .join("client-acme")
            .join("Client Deploy Checklist.md")
            .is_file());

        // When out_dir already ends with `notes`, export directly without `notes/notes`.
        let direct_root = tempdir().unwrap();
        let direct_notes_dir = direct_root.path().join("notes");
        let direct_cfg = NoseKnowsExportConfig {
            out_dir: direct_notes_dir.to_string_lossy().into_owned(),
            scope: Some("client-acme".to_string()),
            ..NoseKnowsExportConfig::default()
        };
        let direct_report = export_panyaforge_to_noseknows_md(&paths, &direct_cfg).unwrap();
        assert_eq!(PathBuf::from(&direct_report.notes_dir), direct_notes_dir);
        assert_eq!(direct_report.memories_exported, 1);
        assert!(direct_notes_dir
            .join("scopes")
            .join("client-acme")
            .join("Client Deploy Checklist.md")
            .is_file());
    }

    #[test]
    fn test_memory_kind_frontmatter_quote_and_secret_redaction() {
        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        let secret = "sk-1234567890abcdefghij12345";
        let now = "2026-04-01T10:00:00Z".to_string();

        let make_item = |id: &str,
                         title: &str,
                         content: &str,
                         kind: MemoryKind,
                         tags: Vec<&str>,
                         quote: Option<&str>| {
            let mut metadata = BTreeMap::new();
            if let Some(q) = quote {
                metadata.insert("quote".to_string(), q.to_string());
            }
            MemoryItem {
                id: id.to_string(),
                content: content.to_string(),
                title: title.to_string(),
                kind,
                namespace: "default".to_string(),
                tags: tags.into_iter().map(String::from).collect(),
                source_agent: "user".to_string(),
                source_ref: None,
                importance: 0.8,
                pinned: false,
                created_at: now.clone(),
                updated_at: now.clone(),
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes: None,
                content_hash: format!("hash-{id}"),
                metadata,
            }
        };

        let items = vec![
            make_item(
                "mem-pref",
                &format!("API Key Rule {secret}"),
                &format!("Never commit {secret} into git."),
                MemoryKind::Preference,
                vec!["security", "git"],
                Some(&format!("Do not leak: {secret} #urgent\nline two")),
            ),
            make_item(
                "mem-decision",
                "Architecture Decision",
                "Use SQLite WAL mode.",
                MemoryKind::Decision,
                vec!["db"],
                None,
            ),
            make_item(
                "mem-standing",
                "Standing Rule Note",
                "Always reply in Thai when asked in Thai.",
                MemoryKind::Semantic,
                vec!["standing_rule"],
                None,
            ),
            make_item(
                "mem-bugfix",
                "Fix UTF-8 Truncation",
                "Respect Thai combining marks during slicing.",
                MemoryKind::BugFix,
                vec!["thai", "utf8"],
                None,
            ),
            make_item(
                "mem-proc",
                "Release Procedure",
                "Tag release only after tests pass.",
                MemoryKind::Procedural,
                vec!["release"],
                None,
            ),
            make_item(
                "mem-fact",
                "Office Location",
                "Headquarters is in Bangkok.",
                MemoryKind::ProjectFact,
                vec!["ops"],
                None,
            ),
        ];

        let mut jsonl = String::new();
        for item in &items {
            jsonl.push_str(&serde_json::to_string(item).unwrap());
            jsonl.push('\n');
        }
        atomic_write(&memories_file(&paths), jsonl.as_bytes()).unwrap();

        let cfg = NoseKnowsExportConfig {
            out_dir: export_dir.path().to_string_lossy().into_owned(),
            redact_secrets: true,
            ..NoseKnowsExportConfig::default()
        };
        let report = export_panyaforge_to_noseknows_md(&paths, &cfg).unwrap();
        assert_eq!(report.memories_exported, 6);

        let notes_dir = PathBuf::from(&report.notes_dir);

        // Preference note: type rule + secret redacted in filename, title, body, and said quote.
        let pref_path = report
            .files_written
            .iter()
            .find(|p| p.contains("API Key Rule"))
            .expect("preference note written");
        assert!(!pref_path.contains(secret));
        let pref_text = fs::read_to_string(pref_path).unwrap();
        assert!(!pref_text.contains(secret));
        assert!(pref_text.contains("type: rule\n"));
        assert!(pref_text.contains("tags: [security, git]\n"));
        assert!(pref_text.contains("source: \"panyaforge:mem-pref\"\n"));
        assert!(pref_text.contains("created: \"2026-04-01T10:00:00Z\"\n"));
        assert!(pref_text.contains("# API Key Rule [REDACTED]\n"));
        assert!(pref_text.contains("Never commit [REDACTED] into git."));

        let said_line = pref_text
            .lines()
            .find(|line| line.starts_with("said: "))
            .expect("said frontmatter line present");
        let parsed_said: String =
            serde_json::from_str(said_line.trim_start_matches("said: ")).unwrap();
        assert_eq!(parsed_said, "Do not leak: [REDACTED] #urgent\nline two");

        // Verify other MemoryKind -> type mappings and absence of `said:` when no quote exists.
        let decision_text =
            fs::read_to_string(notes_dir.join("Architecture Decision.md")).unwrap();
        assert!(decision_text.contains("type: rule\n"));
        assert!(!decision_text.contains("said:"));

        let standing_text = fs::read_to_string(notes_dir.join("Standing Rule Note.md")).unwrap();
        assert!(standing_text.contains("type: rule\n"));

        let bugfix_text = fs::read_to_string(notes_dir.join("Fix UTF-8 Truncation.md")).unwrap();
        assert!(bugfix_text.contains("type: lesson\n"));

        let proc_text = fs::read_to_string(notes_dir.join("Release Procedure.md")).unwrap();
        assert!(proc_text.contains("type: lesson\n"));

        let fact_text = fs::read_to_string(notes_dir.join("Office Location.md")).unwrap();
        assert!(fact_text.contains("type: fact\n"));
    }

    #[test]
    fn test_collision_thai_titles_and_path_traversal_rejection() {
        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        // Two distinct memories sharing the exact same Thai title with forbidden path chars.
        let thai_title = "กฎการตั้งชื่อ/บันทึก: ห้ามลบ*ไฟล์?\"สำคัญ\"<จริง>|1";
        remember(
            &paths,
            RememberRequest {
                title: Some(thai_title.to_string()),
                content: "รายละเอียดฉบับที่ 1".to_string(),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some(thai_title.to_string()),
                content: "รายละเอียดฉบับที่ 2".to_string(),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Hidden-dot / traversal-like title and overly long Thai title (> 80 chars).
        remember(
            &paths,
            RememberRequest {
                title: Some("../../.hidden..secret".to_string()),
                content: "Must never create hidden or parent path files.".to_string(),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        let long_thai = "ภาษาไทยก๊".repeat(20);
        remember(
            &paths,
            RememberRequest {
                title: Some(long_thai),
                content: "Long Thai filename must be capped safely.".to_string(),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let cfg = NoseKnowsExportConfig {
            out_dir: export_dir.path().to_string_lossy().into_owned(),
            ..NoseKnowsExportConfig::default()
        };
        let report = export_panyaforge_to_noseknows_md(&paths, &cfg).unwrap();
        assert_eq!(report.memories_exported, 4);
        assert_eq!(report.files_written.len(), 4);

        let file_names: Vec<String> = report
            .files_written
            .iter()
            .map(|p| {
                Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .into_owned()
            })
            .collect();

        // Collision produces both `<slug>.md` and `<slug> 2.md` without overwriting.
        assert!(file_names.iter().any(|n| n.contains("กฎการตั้งชื่อ") && !n.ends_with(" 2.md")));
        assert!(file_names.iter().any(|n| n.contains("กฎการตั้งชื่อ") && n.ends_with(" 2.md")));

        for name in &file_names {
            assert!(!name.starts_with('.'), "hidden file created: {name}");
            assert!(!name.contains(".."), "traversal dots in filename: {name}");
            let stem = name.strip_suffix(".md").unwrap_or(name);
            let base_stem = stem.strip_suffix(" 2").unwrap_or(stem);
            assert!(
                base_stem.chars().count() <= MAX_SLUG_CHARS,
                "slug exceeded 80 chars: {base_stem}"
            );
        }

        // Running export a second time must never overwrite existing notes (appends ` 2` / ` 3`).
        let second_report = export_panyaforge_to_noseknows_md(&paths, &cfg).unwrap();
        assert_eq!(second_report.memories_exported, 4);
        assert!(second_report
            .files_written
            .iter()
            .any(|p| p.ends_with(" 3.md")));

        // Validate out_dir rejection cases.
        for bad_out_dir in [
            "",
            "   ",
            "/tmp/bad\0dir",
            "/tmp/bad\ndir",
            "/tmp/bad\rdir",
            "../escape",
            "/tmp/safe/../escape",
        ] {
            let bad_cfg = NoseKnowsExportConfig {
                out_dir: bad_out_dir.to_string(),
                ..NoseKnowsExportConfig::default()
            };
            assert!(
                export_panyaforge_to_noseknows_md(&paths, &bad_cfg).is_err(),
                "expected error for invalid out_dir: {bad_out_dir:?}"
            );
        }
    }

    #[test]
    fn test_include_docs_skips_memory_duplicates() {
        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        let mem = remember(
            &paths,
            RememberRequest {
                title: Some("Primary Memory".to_string()),
                content: "Exported once from memories vault.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        // Mirror memory into documents.jsonl as BrainDocKind::Memory.
        sync_memory_to_corpus(&paths, &mem).unwrap();

        let mut docs = load_documents(&paths).unwrap();
        docs.push(BrainDocument {
            id: "doc-guide".to_string(),
            title: "Onboarding Guide".to_string(),
            content: "Clone the repo and run tests.".to_string(),
            kind: BrainDocKind::Markdown,
            namespace: "default".to_string(),
            source: "file:docs/onboarding.md".to_string(),
            source_path: None,
            tags: vec!["guide".to_string(), "setup".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-04-02T08:00:00Z".to_string(),
            updated_at: "2026-04-02T08:00:00Z".to_string(),
            content_hash: "h-guide".to_string(),
            metadata: BTreeMap::new(),
        });
        docs.push(BrainDocument {
            id: "doc-research".to_string(),
            title: "Benchmark Notes".to_string(),
            content: "BM25 latency stays under 5ms.".to_string(),
            kind: BrainDocKind::PlainText,
            namespace: "research".to_string(),
            source: "file:notes/bench.txt".to_string(),
            source_path: None,
            tags: vec!["perf".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-04-02T09:00:00Z".to_string(),
            updated_at: "2026-04-02T09:00:00Z".to_string(),
            content_hash: "h-bench".to_string(),
            metadata: BTreeMap::new(),
        });

        let mut docs_jsonl = String::new();
        for doc in &docs {
            docs_jsonl.push_str(&serde_json::to_string(doc).unwrap());
            docs_jsonl.push('\n');
        }
        atomic_write(&documents_file(&paths), docs_jsonl.as_bytes()).unwrap();

        let cfg = NoseKnowsExportConfig {
            out_dir: export_dir.path().to_string_lossy().into_owned(),
            include_docs: true,
            ..NoseKnowsExportConfig::default()
        };
        let report = export_panyaforge_to_noseknows_md(&paths, &cfg).unwrap();

        assert_eq!(report.memories_exported, 1);
        assert_eq!(report.docs_exported, 2);
        assert_eq!(report.skipped, 1);
        assert_eq!(report.files_written.len(), 3);

        let notes_dir = PathBuf::from(&report.notes_dir);
        assert!(notes_dir.join("Primary Memory.md").is_file());
        assert!(!notes_dir.join("Primary Memory 2.md").exists());

        let guide_text = fs::read_to_string(notes_dir.join("Onboarding Guide.md")).unwrap();
        assert!(guide_text.contains("type: fact\n"));
        assert!(guide_text.contains("tags: [guide, setup]\n"));
        assert!(guide_text.contains("source: \"file:docs/onboarding.md\"\n"));
        assert!(guide_text.contains("created: \"2026-04-02T08:00:00Z\"\n"));

        let bench_path = notes_dir
            .join("scopes")
            .join("research")
            .join("Benchmark Notes.md");
        assert!(bench_path.is_file());
    }

    #[test]
    fn test_roundtrip_into_ingest_noseknows_notes_dir() {
        let src_dir = tempdir().unwrap();
        let dst_dir = tempdir().unwrap();
        let nk_home_dir = tempdir().unwrap();

        let src_paths = test_paths(src_dir.path());
        let dst_paths = test_paths(dst_dir.path());

        let mut shared_meta = BTreeMap::new();
        shared_meta.insert(
            "quote".to_string(),
            "Always keep SQLite single-writer".to_string(),
        );
        remember(
            &src_paths,
            RememberRequest {
                title: Some("SQLite Concurrency Rule".to_string()),
                content: "Serialize write transactions with WAL enabled.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["sqlite".to_string(), "architecture".to_string()],
                metadata: shared_meta,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let mut scoped_meta = BTreeMap::new();
        scoped_meta.insert(
            "quote".to_string(),
            "Fix rounding: use integer satang #42".to_string(),
        );
        remember(
            &src_paths,
            RememberRequest {
                title: Some("Satang Rounding Fix".to_string()),
                content: "Store THB money in integer satang to prevent float drift.".to_string(),
                kind: Some(MemoryKind::BugFix),
                namespace: Some("client-acme".to_string()),
                tags: vec!["billing".to_string(), "money".to_string()],
                metadata: scoped_meta,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        // Export into `<nk_home>/brain` so notes live at `<nk_home>/brain/notes`.
        let brain_out = nk_home_dir.path().join("brain");
        let export_report = export_panyaforge_to_noseknows_md(
            &src_paths,
            &NoseKnowsExportConfig {
                out_dir: brain_out.to_string_lossy().into_owned(),
                ..NoseKnowsExportConfig::default()
            },
        )
        .unwrap();
        assert_eq!(export_report.memories_exported, 2);

        // Re-import into a clean PanyaForge store via `ingest_noseknows_notes_dir`.
        let ingest_report =
            ingest_noseknows_notes_dir(&dst_paths, nk_home_dir.path(), true).unwrap();
        assert_eq!(ingest_report.files_ingested, 2);
        assert_eq!(ingest_report.documents_total, 2);

        let docs = load_documents(&dst_paths).unwrap();
        assert_eq!(docs.len(), 2);

        let shared_doc = docs
            .iter()
            .find(|d| d.title == "SQLite Concurrency Rule")
            .expect("shared rule roundtripped");
        assert_eq!(shared_doc.namespace, "default");
        assert_eq!(
            shared_doc.metadata.get("kind").map(String::as_str),
            Some("rule")
        );
        assert_eq!(
            shared_doc.metadata.get("quote").map(String::as_str),
            Some("Always keep SQLite single-writer")
        );
        assert!(shared_doc.tags.iter().any(|t| t == "sqlite"));
        assert!(shared_doc.tags.iter().any(|t| t == "architecture"));
        assert!(shared_doc.tags.iter().any(|t| t == "rule"));
        assert!(shared_doc.content.contains("Serialize write transactions"));

        let scoped_doc = docs
            .iter()
            .find(|d| d.title == "Satang Rounding Fix")
            .expect("scoped lesson roundtripped");
        assert_eq!(scoped_doc.namespace, "client-acme");
        assert_eq!(
            scoped_doc.metadata.get("kind").map(String::as_str),
            Some("lesson")
        );
        assert_eq!(
            scoped_doc.metadata.get("quote").map(String::as_str),
            Some("Fix rounding: use integer satang #42")
        );
        assert!(scoped_doc.tags.iter().any(|t| t == "billing"));
        assert!(scoped_doc.tags.iter().any(|t| t == "money"));
        assert!(scoped_doc.tags.iter().any(|t| t == "lesson"));
        assert!(scoped_doc.content.contains("Store THB money in integer satang"));
    }

    #[test]
    fn test_yaml_quoting_special_chars_for_noseknows_compat() {
        let tags = vec![
            "plain".to_string(),
            "key:value".to_string(),
            "with #hash".to_string(),
            "say \"hi\" 'now'".to_string(),
        ];
        let rendered_tags = format_yaml_tags(&tags).unwrap();
        // NoseKnows brain.py parses inline bracket arrays with json.loads first.
        let parsed_tags: Vec<String> = serde_json::from_str(&rendered_tags).unwrap();
        assert_eq!(parsed_tags, tags);

        let rendered_md = render_noseknows_markdown(&NoteRenderInput {
            note_type: "rule",
            title: "Special: #Title \"Quoted\"",
            content: "Body text.",
            tags: &tags,
            source: "panyaforge:mem-special",
            said: Some("Quote: #1 \"double\" 'single'\nsecond line"),
            created: "2026-04-03T12:00:00Z",
        })
        .unwrap();

        let said_line = rendered_md
            .lines()
            .find(|l| l.starts_with("said: "))
            .expect("said line present");
        let parsed_said: String =
            serde_json::from_str(said_line.trim_start_matches("said: ")).unwrap();
        assert_eq!(parsed_said, "Quote: #1 \"double\" 'single'\nsecond line");
    }
}
