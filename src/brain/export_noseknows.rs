//! Pure-Rust bidirectional exporter from PanyaForge Second Brain stores
//! (`memories.jsonl` and optionally `documents.jsonl`) to NoseKnows-compatible
//! plain-Markdown notes (`<notes_dir>/<slug>.md` and
//! `<notes_dir>/scopes/<scope>/<slug>.md`).
//!
//! Output files are 100% compatible with both upstream NoseKnows (`brain.py`)
//! and PanyaForge's NoseKnows importer (`ingest_noseknows_notes_dir`).

use crate::brain::consolidate::{load_mined_skills, SkillLevel, SkillPlaybook, SkillStatus};
use crate::brain::ingest::load_documents;
use crate::brain::memory::list_active_memories;
use crate::brain::tokens::narrow_scopes;
use crate::brain::types::{BrainDocKind, BrainDocument, MemoryItem, MemoryKind};
use crate::brain::workflows::{mine_recurring_workflows_scoped, MinedWorkflow};
use crate::config::{atomic_write, StorePaths};
use crate::redact::redact_secrets;
use anyhow::{bail, Context, Result};
use chrono::Utc;
use serde::{Deserialize, Serialize};
use std::collections::HashSet;
use std::fmt::Write as _;
use std::fs;
use std::io::ErrorKind;
use std::path::{Component, Path, PathBuf};

const MAX_SLUG_CHARS: usize = 80;
// Keep stems <= 180 UTF-8 bytes so collision suffixes + ".md" stay well under Linux's 255-byte NAME_MAX.
const MAX_SLUG_BYTES: usize = 180;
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

/// Export scoped mined procedural skills and recurring workflows into
/// NoseKnows-compatible YAML-frontmatter Markdown files under
/// `<dest_dir>/workflows/` with path traversal protection, fail-closed scope
/// isolation, secret redaction, collision-free filenames, and atomic writes.
pub fn export_skills_and_workflows_to_noseknows_md(
    paths: &StorePaths,
    dest_dir: &Path,
    allowed_scopes: Option<&[String]>,
) -> Result<usize> {
    let workflows_dir = resolve_workflows_dir(dest_dir)?;
    let effective_scopes = narrow_scopes(None, allowed_scopes)?;
    let effective_slice = effective_scopes.as_deref();

    let skills = load_mined_skills(paths, effective_slice)?;
    let workflow_report = mine_recurring_workflows_scoped(paths, None, 2, 50, effective_slice)?;

    fs::create_dir_all(&workflows_dir).with_context(|| {
        format!(
            "failed to create NoseKnows workflows directory {}",
            workflows_dir.display()
        )
    })?;

    let mut reserved_lower: HashSet<String> = HashSet::new();
    let mut written = 0usize;
    let now_iso = Utc::now().to_rfc3339();

    for skill in &skills {
        if skill.level == SkillLevel::Lv0Quarantined || skill.status == SkillStatus::Quarantined {
            continue;
        }
        export_mined_skill(&workflows_dir, skill, &now_iso, &mut reserved_lower)?;
        written += 1;
    }

    for workflow in &workflow_report.workflows {
        export_mined_workflow(&workflows_dir, workflow, &now_iso, &mut reserved_lower)?;
        written += 1;
    }

    Ok(written)
}

fn resolve_workflows_dir(dest_dir: &Path) -> Result<PathBuf> {
    let raw = dest_dir.to_string_lossy();
    if raw.chars().any(is_disallowed_path_char) {
        bail!("dest_dir must not contain NUL or control characters");
    }
    if raw.trim().is_empty() {
        bail!("dest_dir must be non-empty");
    }

    for comp in dest_dir.components() {
        if matches!(comp, Component::ParentDir) {
            bail!("dest_dir must not contain path traversal ('..')");
        }
    }

    ensure_not_symlink_dir(dest_dir)?;
    let workflows_dir = dest_dir.join("workflows");
    ensure_not_symlink_dir(&workflows_dir)?;
    Ok(workflows_dir)
}

fn redact_secret_text(text: &str) -> String {
    redact_secrets(text).0
}

fn sanitize_confidence(confidence: f64) -> f64 {
    if confidence.is_finite() {
        confidence.clamp(0.0, 1.0)
    } else {
        0.0
    }
}

fn export_mined_skill(
    workflows_dir: &Path,
    skill: &SkillPlaybook,
    fallback_timestamp: &str,
    reserved_lower: &mut HashSet<String>,
) -> Result<()> {
    if skill.level == SkillLevel::Lv0Quarantined || skill.status == SkillStatus::Quarantined {
        return Ok(());
    }
    let clean_id = single_line_text(&redact_secret_text(skill.id.trim()));
    let trimmed_title = skill.title.trim();
    let title = if trimmed_title.is_empty() {
        String::new()
    } else {
        single_line_text(&redact_secret_text(trimmed_title))
    };
    let base_title = if !title.is_empty() {
        title
    } else if !clean_id.is_empty() {
        format!("Skill {clean_id}")
    } else {
        "Mined Skill".to_string()
    };
    let final_title = if skill.level == SkillLevel::Lv1Draft
        && !base_title.to_ascii_lowercase().starts_with("[unverified]")
    {
        format!("[unverified] {base_title}")
    } else {
        base_title
    };

    let scope = single_line_text(&redact_secret_text(normalized_namespace(&skill.scope)));
    let clean_scope = if scope.is_empty() {
        "default".to_string()
    } else {
        scope
    };

    let mut raw_tags = Vec::with_capacity(skill.trigger_keywords.len() + 3);
    raw_tags.push("skill".to_string());
    raw_tags.push(format!("scope:{clean_scope}"));
    if skill.level == SkillLevel::Lv1Draft {
        raw_tags.push("unverified".to_string());
    }
    raw_tags.extend(skill.trigger_keywords.iter().cloned());
    let tags = clean_tags(&raw_tags, true);

    let source = if clean_id.is_empty() {
        "panyaforge:skill".to_string()
    } else {
        format!("panyaforge:skill:{clean_id}")
    };

    let created = resolve_timestamp(&redact_secret_text(&skill.updated_at), fallback_timestamp);
    let confidence = sanitize_confidence(skill.confidence);

    let mut body = String::new();
    let _ = writeln!(body, "Scope: {clean_scope} | Confidence: {confidence:.2}");

    let steps: Vec<String> = skill
        .steps
        .iter()
        .map(|s| redact_secret_text(s.trim()))
        .filter(|s| !s.trim().is_empty())
        .collect();
    if !steps.is_empty() {
        body.push_str("\n## Steps\n");
        for (idx, step) in steps.iter().enumerate() {
            let _ = writeln!(body, "{}. {step}", idx + 1);
        }
    }

    let pitfalls: Vec<String> = skill
        .pitfalls
        .iter()
        .map(|p| redact_secret_text(p.trim()))
        .filter(|p| !p.trim().is_empty())
        .collect();
    if !pitfalls.is_empty() {
        body.push_str("\n## Pitfalls\n");
        for pitfall in &pitfalls {
            let _ = writeln!(body, "- {pitfall}");
        }
    }

    let evidence: Vec<String> = skill
        .evidence_memory_ids
        .iter()
        .map(|id| single_line_text(&redact_secret_text(id.trim())))
        .filter(|id| !id.is_empty())
        .collect();
    if !evidence.is_empty() {
        body.push_str("\n## Evidence\n");
        for mem_id in &evidence {
            let _ = writeln!(body, "- {mem_id}");
        }
    }

    let redacted_body = redact_secret_text(body.trim());
    let fallback_slug = if clean_id.is_empty() {
        "skill"
    } else {
        clean_id.as_str()
    };
    let slug = sanitize_slug(&final_title, fallback_slug);
    let target_path = allocate_non_colliding_path(workflows_dir, &slug, reserved_lower);

    let markdown = render_noseknows_markdown(&NoteRenderInput {
        note_type: "skill",
        title: &final_title,
        content: redacted_body.trim(),
        tags: &tags,
        source: &source,
        said: None,
        created: &created,
    })?;

    atomic_write(&target_path, markdown.as_bytes()).with_context(|| {
        format!(
            "failed to write NoseKnows skill note {}",
            target_path.display()
        )
    })
}

fn export_mined_workflow(
    workflows_dir: &Path,
    workflow: &MinedWorkflow,
    created: &str,
    reserved_lower: &mut HashSet<String>,
) -> Result<()> {
    let clean_id = single_line_text(&redact_secret_text(workflow.id.trim()));
    let trimmed_name = workflow.name.trim();
    let title = if trimmed_name.is_empty() {
        String::new()
    } else {
        single_line_text(&redact_secret_text(trimmed_name))
    };
    let final_title = if !title.is_empty() {
        title
    } else if !clean_id.is_empty() {
        format!("Workflow {clean_id}")
    } else {
        "Recurring Workflow".to_string()
    };

    let scope = single_line_text(&redact_secret_text(normalized_namespace(
        &workflow.namespace,
    )));
    let clean_scope = if scope.is_empty() {
        "default".to_string()
    } else {
        scope
    };

    let raw_tags = ["workflow".to_string(), format!("scope:{clean_scope}")];
    let tags = clean_tags(&raw_tags, true);

    let source = if clean_id.is_empty() {
        "panyaforge:workflow".to_string()
    } else {
        format!("panyaforge:workflow:{clean_id}")
    };

    let confidence = sanitize_confidence(workflow.confidence);
    let mut body = String::new();
    let _ = writeln!(
        body,
        "Scope: {clean_scope} | Occurrences: {} | Confidence: {confidence:.2}",
        workflow.occurrences
    );

    let steps: Vec<String> = workflow
        .steps
        .iter()
        .map(|s| redact_secret_text(s.trim()))
        .filter(|s| !s.trim().is_empty())
        .collect();
    if !steps.is_empty() {
        body.push_str("\n## Steps\n");
        for (idx, step) in steps.iter().enumerate() {
            let _ = writeln!(body, "{}. `{step}`", idx + 1);
        }
    }

    let sources: Vec<String> = workflow
        .sample_sources
        .iter()
        .map(|s| single_line_text(&redact_secret_text(s.trim())))
        .filter(|s| !s.is_empty())
        .collect();
    if !sources.is_empty() {
        body.push_str("\n## Sample Sources\n");
        for src in &sources {
            let _ = writeln!(body, "- {src}");
        }
    }

    let redacted_body = redact_secret_text(body.trim());
    let fallback_slug = if clean_id.is_empty() {
        "workflow"
    } else {
        clean_id.as_str()
    };
    let slug = sanitize_slug(&final_title, fallback_slug);
    let target_path = allocate_non_colliding_path(workflows_dir, &slug, reserved_lower);

    let markdown = render_noseknows_markdown(&NoteRenderInput {
        note_type: "workflow",
        title: &final_title,
        content: redacted_body.trim(),
        tags: &tags,
        source: &source,
        said: None,
        created,
    })?;

    atomic_write(&target_path, markdown.as_bytes()).with_context(|| {
        format!(
            "failed to write NoseKnows workflow note {}",
            target_path.display()
        )
    })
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

fn is_bidi_control(ch: char) -> bool {
    matches!(
        ch,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

fn is_disallowed_path_char(ch: char) -> bool {
    ch == '\0' || ch.is_control() || matches!(ch, '\u{2028}' | '\u{2029}') || is_bidi_control(ch)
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
        derive_fallback_title(&content, "Memory")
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
        derive_fallback_title(&content, "Document")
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
        if ch == '\0' || is_bidi_control(ch) {
            continue;
        }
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
    let mut final_scope = truncated
        .trim_matches(|c: char| c == '-' || c == '.' || c.is_whitespace())
        .to_string();

    if final_scope.is_empty() || final_scope == "." || final_scope == ".." {
        return Some("scoped".to_string());
    }
    if is_windows_reserved_name(&final_scope) {
        let prefixed = format!("scope-{final_scope}");
        final_scope = truncate_safe_segment(&prefixed, MAX_SCOPE_CHARS, MAX_SCOPE_BYTES)
            .trim_matches(|c: char| c == '-' || c == '.' || c.is_whitespace())
            .to_string();
    }
    Some(final_scope)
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
        if ch == '\0' || is_bidi_control(ch) {
            continue;
        }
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

    let had_leading_dot = cleaned.trim_start().starts_with('.');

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

    if had_leading_dot || is_windows_reserved_name(&slug) {
        let prefixed = format!("note-{slug}");
        slug = truncate_safe_segment(&prefixed, MAX_SLUG_CHARS, MAX_SLUG_BYTES)
            .trim_matches(|c: char| c == ' ' || c == '.')
            .to_string();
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
    let stem = name.split('.').next().unwrap_or(name).trim_end();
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
    let mut cleaned = String::with_capacity(s.len());
    for ch in s.chars() {
        if ch == '\0' || is_bidi_control(ch) {
            continue;
        }
        if is_disallowed_path_char(ch) {
            cleaned.push(' ');
        } else {
            cleaned.push(ch);
        }
    }
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn sanitize_yaml_quoted_scalar(s: &str) -> String {
    let normalized = s.replace("\r\n", "\n");
    let mut out = String::with_capacity(normalized.len());
    for ch in normalized.chars() {
        if matches!(ch, '\r' | '\u{2028}' | '\u{2029}') {
            out.push(' ');
        } else if ch != '\0'
            && !is_bidi_control(ch)
            && (!ch.is_control() || matches!(ch, '\n' | '\t'))
        {
            out.push(ch);
        }
    }
    out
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
    if s.is_empty() || matches!(s, "..." | "---") {
        return true;
    }
    if s.chars().any(|ch| {
        ch.is_whitespace()
            || ch.is_control()
            || is_bidi_control(ch)
            || matches!(
                ch,
                '\u{2028}'
                    | '\u{2029}'
                    | ':'
                    | '#'
                    | '"'
                    | '\''
                    | ','
                    | '['
                    | ']'
                    | '{'
                    | '}'
                    | '\\'
            )
    }) {
        return true;
    }
    matches!(
        s.chars().next(),
        Some('-' | '?' | '!' | '&' | '*' | '@' | '`' | '|' | '>' | '%' | '~')
    )
}

fn yaml_quote(s: &str) -> Result<String> {
    let sanitized = sanitize_yaml_quoted_scalar(s);
    serde_json::to_string(&sanitized).context("failed to YAML-quote string")
}

fn format_yaml_tags(tags: &[String]) -> Result<String> {
    let sanitized: Vec<String> = tags
        .iter()
        .map(String::as_str)
        .map(single_line_text)
        .filter(|tag| !tag.is_empty())
        .collect();
    let quote_all = sanitized
        .iter()
        .map(String::as_str)
        .any(needs_yaml_quoting);
    let mut formatted = Vec::with_capacity(sanitized.len());
    for tag in &sanitized {
        if quote_all {
            formatted.push(yaml_quote(tag)?);
        } else {
            formatted.push(tag.clone());
        }
    }
    Ok(format!("[{}]", formatted.join(", ")))
}

fn render_noseknows_markdown(input: &NoteRenderInput<'_>) -> Result<String> {
    let clean_type = single_line_text(input.note_type);
    let safe_type = if clean_type.is_empty() {
        "fact".to_string()
    } else if needs_yaml_quoting(&clean_type) {
        yaml_quote(&clean_type)?
    } else {
        clean_type
    };
    let clean_source = single_line_text(input.source);
    let clean_created = single_line_text(input.created);
    let clean_title = single_line_text(input.title);

    let mut out = String::new();
    out.push_str("---\n");
    out.push_str("type: ");
    out.push_str(&safe_type);
    out.push('\n');

    if !input.tags.is_empty() {
        let rendered_tags = format_yaml_tags(input.tags)?;
        if rendered_tags != "[]" {
            out.push_str("tags: ");
            out.push_str(&rendered_tags);
            out.push('\n');
        }
    }

    out.push_str("source: ");
    out.push_str(&yaml_quote(&clean_source)?);
    out.push('\n');

    if let Some(said) = input.said {
        let sanitized_said = sanitize_yaml_quoted_scalar(said);
        let trimmed = sanitized_said.trim();
        if !trimmed.is_empty() {
            out.push_str("said: ");
            out.push_str(&yaml_quote(trimmed)?);
            out.push('\n');
        }
    }

    out.push_str("created: ");
    out.push_str(&yaml_quote(&clean_created)?);
    out.push('\n');
    out.push_str("---\n");
    out.push_str("# ");
    out.push_str(&clean_title);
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

        let secret = concat!("sk-", "1234567890abcdefghij12345");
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
                ..Default::default()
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
            assert!(
                base_stem.len() <= MAX_SLUG_BYTES && name.len() <= 200,
                "filename exceeded Linux-safe byte cap: {} ({} bytes)",
                name,
                name.len()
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

    #[test]
    fn test_export_skills_and_workflows_to_noseknows_md_redacts_and_scopes() {
        use crate::brain::consolidate::save_mined_skills;

        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        let api_secret = concat!("sk-", "1234567890abcdefghij12345");
        let gh_secret = concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz1234");

        let skills = [
            SkillPlaybook {
                id: "skill_alpha_01".to_string(),
                title: format!("Deploy Checklist {api_secret}"),
                scope: "team-alpha".to_string(),
                trigger_keywords: vec!["deploy".to_string(), format!("key-{api_secret}")],
                steps: vec![
                    format!("Export token {api_secret} before running migrations"),
                    "Run cargo test --lib".to_string(),
                ],
                pitfalls: vec![format!("Never log {api_secret} to stdout")],
                evidence_memory_ids: vec!["mem-alpha-1".to_string()],
                confidence: 0.85,
                updated_at: "2026-04-10T10:00:00Z".to_string(),
                ..Default::default()
            },
            SkillPlaybook {
                id: "skill_beta_01".to_string(),
                title: "Beta Secret Runbook".to_string(),
                scope: "team-beta".to_string(),
                trigger_keywords: vec!["beta".to_string()],
                steps: vec!["Only for beta team".to_string()],
                pitfalls: Vec::new(),
                evidence_memory_ids: vec!["mem-beta-1".to_string()],
                confidence: 0.9,
                updated_at: "2026-04-10T10:00:00Z".to_string(),
                ..Default::default()
            },
        ];
        save_mined_skills(&paths, &skills).unwrap();

        remember(
            &paths,
            RememberRequest {
                title: Some("Alpha CI Run 1".to_string()),
                content: format!(
                    "$ cargo clippy --all-targets\n$ cargo test --lib\n# token {gh_secret}"
                ),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("team-alpha".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some("Alpha CI Run 2".to_string()),
                content: "$ cargo clippy && cargo test\n# clean alpha run".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("team-alpha".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some("Beta CI Run 1".to_string()),
                content: "$ npm ci\n$ npm test\n# beta run 1".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("team-beta".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();
        remember(
            &paths,
            RememberRequest {
                title: Some("Beta CI Run 2".to_string()),
                content: "$ npm ci && npm test\n# beta run 2".to_string(),
                kind: Some(MemoryKind::Procedural),
                namespace: Some("team-beta".to_string()),
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let allowed = ["team-alpha".to_string()];
        let written = export_skills_and_workflows_to_noseknows_md(
            &paths,
            export_dir.path(),
            Some(&allowed),
        )
        .unwrap();
        assert_eq!(written, 2);

        let workflows_dir = export_dir.path().join("workflows");
        assert!(workflows_dir.is_dir());

        let md_files: Vec<PathBuf> = fs::read_dir(&workflows_dir)
            .unwrap()
            .filter_map(Result::ok)
            .map(|entry| entry.path())
            .filter(|p| p.extension().and_then(|ext| ext.to_str()) == Some("md"))
            .collect();
        assert_eq!(md_files.len(), written);

        let mut saw_skill = false;
        let mut saw_workflow = false;
        for path in &md_files {
            let name = path.file_name().unwrap().to_string_lossy();
            assert!(!name.contains(api_secret));
            assert!(!name.contains(gh_secret));

            let body = fs::read_to_string(path).unwrap();
            assert!(body.starts_with("---\n"));
            assert!(!body.contains(api_secret));
            assert!(!body.contains(gh_secret));
            assert!(!body.contains("team-beta"));
            assert!(!body.contains("Beta Secret Runbook"));
            assert!(!body.contains("npm ci"));

            if body.contains("type: skill\n") {
                saw_skill = true;
                assert!(body.contains("source: \"panyaforge:skill:skill_alpha_01\"\n"));
                assert!(body.contains("[REDACTED]"));
                assert!(body.contains("## Steps\n"));
                assert!(body.contains("## Pitfalls\n"));
            } else if body.contains("type: workflow\n") {
                saw_workflow = true;
                assert!(body.contains("source: \"panyaforge:workflow:"));
                assert!(body.contains("cargo clippy"));
                assert!(body.contains("cargo test"));
            }
        }
        assert!(saw_skill, "expected scoped skill markdown file");
        assert!(saw_workflow, "expected scoped workflow markdown file");

        // Second export into the same directory must be collision-safe (never overwrite).
        let second_written = export_skills_and_workflows_to_noseknows_md(
            &paths,
            export_dir.path(),
            Some(&allowed),
        )
        .unwrap();
        assert_eq!(second_written, 2);
        let total_md = fs::read_dir(&workflows_dir)
            .unwrap()
            .filter_map(Result::ok)
            .filter(|e| e.path().extension().and_then(|ext| ext.to_str()) == Some("md"))
            .count();
        assert_eq!(total_md, 4);

        // Fail-closed: empty allowed_scopes, path traversal, and NUL/control paths must fail.
        assert!(
            export_skills_and_workflows_to_noseknows_md(&paths, export_dir.path(), Some(&[]))
                .is_err()
        );
        for bad_dest in [
            Path::new(""),
            Path::new("   "),
            Path::new("../escape"),
            Path::new("/tmp/safe/../escape"),
            Path::new("/tmp/bad\0dir"),
            Path::new("/tmp/bad\ndir"),
        ] {
            assert!(
                export_skills_and_workflows_to_noseknows_md(&paths, bad_dest, Some(&allowed))
                    .is_err(),
                "expected error for invalid dest_dir: {bad_dest:?}"
            );
        }
    }

    #[test]
    fn test_phase38_noseknows_export_neutralizes_yaml_injection_bidi_and_reserved_names() {
        // 1. Direct YAML frontmatter breakout, CR/LF/NUL, Unicode line separators, and BiDi controls.
        let injected_tags = [
            "clean".to_string(),
            "evil\n---\nmalicious: true\r\n\0\u{202E}gpj".to_string(),
            "line\u{2028}injected: 1\u{2029}end".to_string(),
            "\u{202E}\0\r\n".to_string(),
        ];
        let rendered = render_noseknows_markdown(&NoteRenderInput {
            note_type: "rule\n---\nmalicious: true\u{202E}",
            title: "Legit Title\n---\nmalicious: true\r\n\0\u{202E}exe",
            content: "Normal markdown body.",
            tags: &injected_tags,
            source: "panyaforge:mem-1\n---\nmalicious: true\r\0\u{202E}",
            said: Some("quote\r\n---\nmalicious: true\0\u{202E}\u{2066}rtl\u{2069}"),
            created: "2026-04-01T10:00:00Z\n---\nmalicious: true\r\0\u{202E}",
        })
        .unwrap();

        assert_eq!(
            rendered.lines().filter(|line| *line == "---").count(),
            2,
            "frontmatter must have exactly opening and closing delimiters:\n{rendered}"
        );

        let after_open = rendered
            .strip_prefix("---\n")
            .expect("frontmatter must start with ---");
        let (frontmatter, body) = after_open
            .split_once("\n---\n")
            .expect("frontmatter must have closing delimiter");

        assert!(!frontmatter.contains('\r'));
        assert!(!frontmatter.contains('\0'));
        assert!(!frontmatter.contains('\u{2028}'));
        assert!(!frontmatter.contains('\u{2029}'));
        assert!(!frontmatter.chars().any(is_bidi_control));

        for line in frontmatter.lines() {
            assert!(
                !line.trim_start().starts_with("malicious:")
                    && !line.trim_start().starts_with("injected:"),
                "unexpected injected YAML key in frontmatter line: {line}"
            );
            assert!(
                line.starts_with("type: ")
                    || line.starts_with("tags: ")
                    || line.starts_with("source: ")
                    || line.starts_with("said: ")
                    || line.starts_with("created: "),
                "unexpected frontmatter line: {line}"
            );
        }

        let tags_line = frontmatter
            .lines()
            .find(|line| line.starts_with("tags: "))
            .expect("tags line present");
        let parsed_tags: Vec<String> =
            serde_json::from_str(tags_line.trim_start_matches("tags: ")).unwrap();
        assert_eq!(
            parsed_tags,
            [
                "clean",
                "evil --- malicious: true gpj",
                "line injected: 1 end",
            ]
        );

        let said_line = frontmatter
            .lines()
            .find(|line| line.starts_with("said: "))
            .expect("said line present");
        let parsed_said: String =
            serde_json::from_str(said_line.trim_start_matches("said: ")).unwrap();
        assert!(!parsed_said.contains('\r'));
        assert!(!parsed_said.contains('\0'));
        assert!(!parsed_said.chars().any(is_bidi_control));
        assert_eq!(parsed_said, "quote\n---\nmalicious: truertl");

        let heading_line = body.lines().next().expect("heading line present");
        assert!(heading_line.starts_with("# Legit Title"));
        assert!(!heading_line.contains('\r'));
        assert!(!heading_line.contains('\0'));
        assert!(!heading_line.chars().any(is_bidi_control));

        // 2. Windows reserved device stems (exact, mixed-case, dotted, spaced, BiDi-obfuscated)
        //    and leading dots must be prefixed safely.
        let reserved_cases = [
            "CON",
            "con",
            "PRN",
            "AUX",
            "NUL",
            "COM1",
            "COM2",
            "COM3",
            "COM4",
            "COM5",
            "COM6",
            "COM7",
            "COM8",
            "COM9",
            "LPT1",
            "LPT2",
            "LPT3",
            "LPT4",
            "LPT5",
            "LPT6",
            "LPT7",
            "LPT8",
            "LPT9",
            "CON.txt",
            "nul.md",
            "COM1 .backup",
            "LPT9.tar.gz",
            "C\u{202E}ON",
            ".CON",
        ];
        for raw in reserved_cases {
            let slug = sanitize_slug(raw, "fallback");
            assert!(
                !is_windows_reserved_name(&slug),
                "slug remained a Windows reserved name for {raw:?}: {slug:?}"
            );
            assert!(
                slug.starts_with("note-"),
                "expected safe prefix for reserved stem {raw:?}, got {slug:?}"
            );
            assert!(!slug.starts_with('.'));
            assert!(!slug.chars().any(is_bidi_control));
            assert!(slug.chars().count() <= MAX_SLUG_CHARS);
        }

        assert_eq!(sanitize_slug(".htaccess", "fallback"), "note-htaccess");
        assert_eq!(sanitize_slug("/.env", "fallback"), "note-env");
        assert_eq!(sanitize_slug("\u{202E}.gitignore", "fallback"), "note-gitignore");
        assert_eq!(sanitize_slug("..", "fallback"), "fallback");
        assert_eq!(sanitize_slug("...", "fallback"), "fallback");
        assert_eq!(sanitize_slug("..", ".."), "note");
        assert_eq!(sanitize_slug("..", "CON"), "note-CON");
        assert_eq!(sanitize_scope("CON").as_deref(), Some("scope-CON"));
        assert_eq!(sanitize_scope("NUL").as_deref(), Some("scope-NUL"));

        // 3. End-to-end export with hostile title, tags, quote, and reserved device stem.
        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        let mut meta = BTreeMap::new();
        meta.insert(
            "quote".to_string(),
            "said\n---\nmalicious: true\u{202E}\0".to_string(),
        );
        remember(
            &paths,
            RememberRequest {
                title: Some("CON.txt\n---\nmalicious: true\u{202E}".to_string()),
                content: "Exported memory body.".to_string(),
                kind: Some(MemoryKind::Decision),
                namespace: Some("default".to_string()),
                tags: vec!["ok".to_string(), "bad\n---\nmalicious: true\u{202E}".to_string()],
                metadata: meta,
                ..RememberRequest::default()
            },
        )
        .unwrap();

        let report = export_panyaforge_to_noseknows_md(
            &paths,
            &NoseKnowsExportConfig {
                out_dir: export_dir.path().to_string_lossy().into_owned(),
                ..NoseKnowsExportConfig::default()
            },
        )
        .unwrap();
        assert_eq!(report.memories_exported, 1);
        let written_path = PathBuf::from(&report.files_written[0]);
        let file_name = written_path.file_name().unwrap().to_string_lossy();
        assert!(file_name.starts_with("note-CON.txt"));
        assert!(!is_windows_reserved_name(
            file_name.strip_suffix(".md").unwrap_or(&file_name)
        ));
        assert!(!file_name.chars().any(is_bidi_control));

        let exported_md = fs::read_to_string(&written_path).unwrap();
        assert_eq!(exported_md.lines().filter(|line| *line == "---").count(), 2);
        assert!(!exported_md.chars().any(is_bidi_control));
        assert!(!exported_md.contains('\0'));
        assert!(!exported_md.contains('\r'));
    }

    #[test]
    fn test_fallback_title_redacts_before_truncation_and_multiline_pem() {
        let store_dir = tempdir().unwrap();
        let export_dir = tempdir().unwrap();
        let paths = test_paths(store_dir.path());

        let split_secret = concat!("sk-", "cutoffsecret1234567890abcdef123456");
        let cutoff_content = format!(
            "{} {}",
            "a".repeat(68),
            split_secret
        );
        let pem_content = concat!("-----BE", "GIN RSA PRIVATE KEY-----\nMIIEpAIBAAKCAQEAsecretkeymaterial\n-----END RSA PRIVATE KEY-----");

        // Untitled memories with cutoff-crossing secret and multi-line PEM key written
        // directly to memories.jsonl so export_memory_item performs the redaction itself.
        let memories = vec![
            MemoryItem {
                id: "mem-cutoff".to_string(),
                content: cutoff_content.clone(),
                title: String::new(),
                kind: MemoryKind::ProjectFact,
                namespace: "default".to_string(),
                tags: Vec::new(),
                source_agent: "user".to_string(),
                source_ref: None,
                importance: 0.8,
                pinned: false,
                created_at: "2026-04-02T08:00:00Z".to_string(),
                updated_at: "2026-04-02T08:00:00Z".to_string(),
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes: None,
                content_hash: "h-mem-cutoff".to_string(),
                metadata: BTreeMap::new(),
                ..Default::default()
            },
            MemoryItem {
                id: "mem-pem".to_string(),
                content: pem_content.to_string(),
                title: "   ".to_string(),
                kind: MemoryKind::ProjectFact,
                namespace: "default".to_string(),
                tags: Vec::new(),
                source_agent: "user".to_string(),
                source_ref: None,
                importance: 0.8,
                pinned: false,
                created_at: "2026-04-02T08:01:00Z".to_string(),
                updated_at: "2026-04-02T08:01:00Z".to_string(),
                last_accessed_at: None,
                access_count: 0,
                expires_at: None,
                supersedes: None,
                content_hash: "h-mem-pem".to_string(),
                metadata: BTreeMap::new(),
                ..Default::default()
            },
        ];
        let mut mem_jsonl = String::new();
        for item in &memories {
            mem_jsonl.push_str(&serde_json::to_string(item).unwrap());
            mem_jsonl.push('\n');
        }
        atomic_write(&memories_file(&paths), mem_jsonl.as_bytes()).unwrap();

        // Untitled documents with cutoff-crossing secret and multi-line PEM key.
        let docs = vec![
            BrainDocument {
                id: "doc-cutoff".to_string(),
                title: String::new(),
                content: cutoff_content,
                kind: BrainDocKind::Markdown,
                namespace: "default".to_string(),
                source: "file:cutoff.md".to_string(),
                source_path: None,
                tags: Vec::new(),
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-04-02T08:00:00Z".to_string(),
                updated_at: "2026-04-02T08:00:00Z".to_string(),
                content_hash: "h-cutoff".to_string(),
                metadata: BTreeMap::new(),
            },
            BrainDocument {
                id: "doc-pem".to_string(),
                title: String::new(),
                content: pem_content.to_string(),
                kind: BrainDocKind::Markdown,
                namespace: "default".to_string(),
                source: "file:pem.md".to_string(),
                source_path: None,
                tags: Vec::new(),
                wikilinks: Vec::new(),
                symbols: Vec::new(),
                created_at: "2026-04-02T08:01:00Z".to_string(),
                updated_at: "2026-04-02T08:01:00Z".to_string(),
                content_hash: "h-pem".to_string(),
                metadata: BTreeMap::new(),
            },
        ];
        let mut docs_jsonl = String::new();
        for doc in &docs {
            docs_jsonl.push_str(&serde_json::to_string(doc).unwrap());
            docs_jsonl.push('\n');
        }
        atomic_write(&documents_file(&paths), docs_jsonl.as_bytes()).unwrap();

        let report = export_panyaforge_to_noseknows_md(
            &paths,
            &NoseKnowsExportConfig {
                out_dir: export_dir.path().to_string_lossy().into_owned(),
                include_docs: true,
                redact_secrets: true,
                ..NoseKnowsExportConfig::default()
            },
        )
        .unwrap();
        assert_eq!(report.memories_exported, 2);
        assert_eq!(report.docs_exported, 2);

        for file in &report.files_written {
            let path = PathBuf::from(file);
            let name = path.file_name().unwrap().to_string_lossy();
            assert!(!name.contains("sk-cutoff"), "secret leaked in filename: {name}");
            assert!(!name.contains("BEGIN RSA"), "PEM leaked in filename: {name}");
            let md = fs::read_to_string(&path).unwrap();
            assert!(!md.contains("sk-cutoff"), "secret leaked in markdown: {md}");
            assert!(!md.contains("BEGIN RSA"), "PEM header leaked in markdown: {md}");
            assert!(!md.contains("secretkeymaterial"), "PEM body leaked in markdown: {md}");
        }
    }
}
