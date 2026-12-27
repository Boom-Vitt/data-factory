//! Pure-Rust, panic-free reader and searcher for the upstream zero-taint `catalog/` directory.
//!
//! Reads bounded snapshots of `STATS.json`, `MEGA_STATS.json`, `RECENT_APPROVED.jsonl`,
//! `LATEST_VERDICT.md`, `DISTILLATION_AUDIT.md`, and `SELF_EVOLUTION.md` with graceful
//! degradation when individual files are absent, oversized, or malformed.

use anyhow::Result;
use serde::{Deserialize, Serialize};
use serde_json::Value;
use std::cmp::Ordering;
use std::collections::BTreeMap;
use std::env;
use std::fmt::Write as _;
use std::fs::File;
use std::io::{BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

/// Hard per-file read ceiling (8 MiB) to keep catalog reads bounded in memory and latency.
const MAX_CATALOG_FILE_BYTES: u64 = 8 * 1024 * 1024;
/// Maximum UTF-8 scalar values retained in each markdown excerpt.
const MAX_EXCERPT_CHARS: usize = 1_500;
const MIN_SEARCH_LIMIT: usize = 1;
const MAX_SEARCH_LIMIT: usize = 200;
const DEFAULT_SEARCH_LIMIT: usize = 50;
const IGNORABLE_ZWSP: [char; 2] = ['\u{200B}', '\u{FEFF}'];

const STATS_FILE: &str = "STATS.json";
const MEGA_STATS_FILE: &str = "MEGA_STATS.json";
const RECENT_APPROVED_FILE: &str = "RECENT_APPROVED.jsonl";
const LATEST_VERDICT_FILE: &str = "LATEST_VERDICT.md";
const DISTILLATION_AUDIT_FILE: &str = "DISTILLATION_AUDIT.md";
const SELF_EVOLUTION_FILE: &str = "SELF_EVOLUTION.md";

const fn default_search_limit() -> usize {
    DEFAULT_SEARCH_LIMIT
}

/// High-level summary of the local upstream corpus catalog directory.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct CorpusCatalogSummary {
    pub catalog_dir: String,
    pub available: bool,
    pub stats: Option<Value>,
    pub mega_stats: Option<Value>,
    pub approved_sample_count: usize,
    pub latest_verdict_excerpt: String,
    pub distillation_audit_excerpt: String,
    pub self_evolution_excerpt: String,
    pub categories: BTreeMap<String, usize>,
    pub license_tiers: BTreeMap<String, usize>,
}

/// Flexible representation of a single record from `RECENT_APPROVED.jsonl`.
///
/// Captures well-known dataset metadata fields while preserving arbitrary upstream keys
/// (such as `bucket`, `round_id`, and `indexed_at`) in `extra`.
#[derive(Serialize, Deserialize, Debug, Clone, Default)]
pub struct ApprovedDatasetEntry {
    #[serde(default)]
    pub id: Option<String>,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub url: Option<String>,
    #[serde(default)]
    pub source: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub license: Option<String>,
    #[serde(default)]
    pub license_tier: Option<String>,
    #[serde(default)]
    pub quality_score: Option<f64>,
    #[serde(default)]
    pub language: Option<String>,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(flatten)]
    pub extra: BTreeMap<String, Value>,
}

impl ApprovedDatasetEntry {
    /// Returns the preferred non-empty display name (`name`, then `title`, then `id`).
    pub fn display_name(&self) -> &str {
        self.name
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.title
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| self.id.as_deref().map(str::trim).filter(|s| !s.is_empty()))
            .unwrap_or("")
    }

    /// Returns the effective license tier (`license_tier`, else `extra["bucket"]`, else `license`).
    pub fn effective_license_tier(&self) -> Option<&str> {
        self.license_tier
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .or_else(|| {
                self.extra
                    .get("bucket")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
            .or_else(|| {
                self.license
                    .as_deref()
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
            })
    }
}

/// Filter parameters for searching approved datasets in `RECENT_APPROVED.jsonl`.
#[derive(Serialize, Deserialize, Debug, Clone)]
pub struct CatalogSearchFilter {
    #[serde(default)]
    pub query: Option<String>,
    #[serde(default)]
    pub category: Option<String>,
    #[serde(default)]
    pub license_tier: Option<String>,
    #[serde(default)]
    pub min_quality: Option<f64>,
    #[serde(default = "default_search_limit")]
    pub limit: usize,
}

impl Default for CatalogSearchFilter {
    fn default() -> Self {
        Self {
            query: None,
            category: None,
            license_tier: None,
            min_quality: None,
            limit: DEFAULT_SEARCH_LIMIT,
        }
    }
}

/// Resolve the `catalog/` directory by checking, in priority order:
/// 1. `explicit` path (when provided and existing as a directory)
/// 2. `./catalog`
/// 3. `<current_exe_parent>/catalog`
/// 4. `<CARGO_MANIFEST_DIR>/catalog`
pub fn resolve_catalog_dir(explicit: Option<&Path>) -> Option<PathBuf> {
    if let Some(path) = explicit.filter(|p| p.is_dir()) {
        return Some(path.to_path_buf());
    }

    let cwd_catalog = env::current_dir()
        .ok()
        .map_or_else(|| PathBuf::from("catalog"), |dir| dir.join("catalog"));
    if cwd_catalog.is_dir() {
        return Some(cwd_catalog);
    }

    if let Some(exe_catalog) = env::current_exe()
        .ok()
        .and_then(|exe| exe.parent().map(|parent| parent.join("catalog")))
        .filter(|p| p.is_dir())
    {
        return Some(exe_catalog);
    }

    if let Some(manifest_catalog) = option_env!("CARGO_MANIFEST_DIR")
        .map(|dir| PathBuf::from(dir).join("catalog"))
        .filter(|p| p.is_dir())
    {
        return Some(manifest_catalog);
    }

    None
}

/// Load a bounded, resilient summary of the corpus catalog under `catalog_dir`.
///
/// Missing, oversized (> 8 MiB), or malformed individual files degrade gracefully
/// without failing the entire summary load.
pub fn load_catalog_summary(catalog_dir: &Path) -> Result<CorpusCatalogSummary> {
    let dir_label = catalog_dir.display().to_string();
    if !catalog_dir.is_dir() {
        return Ok(CorpusCatalogSummary {
            catalog_dir: dir_label,
            available: false,
            ..Default::default()
        });
    }

    let stats = read_bounded_json(&catalog_dir.join(STATS_FILE), MAX_CATALOG_FILE_BYTES);
    let mega_stats = read_bounded_json(&catalog_dir.join(MEGA_STATS_FILE), MAX_CATALOG_FILE_BYTES);
    let approved_entries = read_approved_entries(
        &catalog_dir.join(RECENT_APPROVED_FILE),
        MAX_CATALOG_FILE_BYTES,
    );
    let approved_sample_count = approved_entries.len();

    let latest_verdict_excerpt = read_bounded_utf8(
        &catalog_dir.join(LATEST_VERDICT_FILE),
        MAX_CATALOG_FILE_BYTES,
    )
    .map(|text| extract_excerpt(&text, MAX_EXCERPT_CHARS))
    .unwrap_or_default();

    let distillation_audit_excerpt = read_bounded_utf8(
        &catalog_dir.join(DISTILLATION_AUDIT_FILE),
        MAX_CATALOG_FILE_BYTES,
    )
    .map(|text| extract_excerpt(&text, MAX_EXCERPT_CHARS))
    .unwrap_or_default();

    let self_evolution_excerpt = read_bounded_utf8(
        &catalog_dir.join(SELF_EVOLUTION_FILE),
        MAX_CATALOG_FILE_BYTES,
    )
    .map(|text| extract_excerpt(&text, MAX_EXCERPT_CHARS))
    .unwrap_or_default();

    let mut categories: BTreeMap<String, usize> = BTreeMap::new();
    let mut license_tiers: BTreeMap<String, usize> = BTreeMap::new();

    for entry in &approved_entries {
        if let Some(cat) = entry
            .category
            .as_deref()
            .map(str::trim)
            .filter(|s| !s.is_empty())
        {
            let count = categories.entry(cat.to_string()).or_insert(0);
            *count = count.saturating_add(1);
        }
        if let Some(tier) = entry.effective_license_tier() {
            let count = license_tiers.entry(tier.to_string()).or_insert(0);
            *count = count.saturating_add(1);
        }
    }

    if categories.is_empty() {
        tally_categories_from_stats(stats.as_ref(), mega_stats.as_ref(), &mut categories);
    }
    if license_tiers.is_empty() {
        tally_license_tiers_from_stats(stats.as_ref(), mega_stats.as_ref(), &mut license_tiers);
    }

    let available = stats.is_some()
        || mega_stats.is_some()
        || approved_sample_count > 0
        || !latest_verdict_excerpt.is_empty()
        || !distillation_audit_excerpt.is_empty()
        || !self_evolution_excerpt.is_empty();

    Ok(CorpusCatalogSummary {
        catalog_dir: dir_label,
        available,
        stats,
        mega_stats,
        approved_sample_count,
        latest_verdict_excerpt,
        distillation_audit_excerpt,
        self_evolution_excerpt,
        categories,
        license_tiers,
    })
}

/// Search `RECENT_APPROVED.jsonl` under `catalog_dir` with bounded results (`1..=200`).
///
/// Matches Thai and English queries case-insensitively across `title`, `name`, `category`,
/// `license`, `license_tier` (including `bucket`), and `notes`, then sorts deterministically
/// by `quality_score` descending followed by display name ascending.
pub fn search_approved_datasets(
    catalog_dir: &Path,
    filter: &CatalogSearchFilter,
) -> Result<Vec<ApprovedDatasetEntry>> {
    let limit = filter.limit.clamp(MIN_SEARCH_LIMIT, MAX_SEARCH_LIMIT);
    if !catalog_dir.is_dir() {
        return Ok(Vec::new());
    }

    let entries = read_approved_entries(
        &catalog_dir.join(RECENT_APPROVED_FILE),
        MAX_CATALOG_FILE_BYTES,
    );
    if entries.is_empty() {
        return Ok(Vec::new());
    }

    let query_tokens: Vec<String> = filter
        .query
        .as_deref()
        .map(|q| {
            normalize_for_match(q)
                .split_whitespace()
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default();

    let want_category = filter
        .category
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let want_license_tier = filter
        .license_tier
        .as_deref()
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_lowercase);

    let mut matched: Vec<ApprovedDatasetEntry> = entries
        .into_iter()
        .filter(|entry| {
            matches_filter(
                entry,
                &query_tokens,
                want_category.as_deref(),
                want_license_tier.as_deref(),
                filter.min_quality,
            )
        })
        .collect();

    matched.sort_by(compare_entries);
    matched.truncate(limit);
    Ok(matched)
}

/// Export a corpus catalog snapshot and top matching approved datasets as an Obsidian /
/// PanyaForge Second Brain Markdown note with YAML frontmatter and `[[category]]` wikilinks.
///
/// Untrusted catalog fields (titles, URLs, notes, categories, and audit excerpts) are
/// sanitized against YAML/Markdown control-character injection and passed through
/// [`crate::redact::redact`].
pub fn export_catalog_as_brain_markdown(
    catalog_dir: &Path,
    filter: &CatalogSearchFilter,
) -> Result<String> {
    let summary = load_catalog_summary(catalog_dir)?;
    let matched = search_approved_datasets(catalog_dir, filter)?;

    let total_unique = extract_total_unique_indexed(&summary)
        .unwrap_or_else(|| u64::try_from(summary.approved_sample_count).unwrap_or(u64::MAX));
    let updated_at = extract_catalog_str(&summary, "updated_at");
    let last_round = summary
        .stats
        .as_ref()
        .and_then(|v| v.get("last_round"))
        .and_then(Value::as_str)
        .map(sanitize_inline_text)
        .filter(|s| !s.is_empty());
    let bulk_rows = summary
        .mega_stats
        .as_ref()
        .and_then(|v| v.get("bulk_harvested_dataset_rows"))
        .and_then(Value::as_u64);
    let thai_ocr_samples = summary
        .mega_stats
        .as_ref()
        .and_then(|v| v.get("total_thai_ocr_samples"))
        .and_then(Value::as_u64);

    let mut md = String::with_capacity(2048);

    // YAML frontmatter (Obsidian / PanyaForge Second Brain & Knowledge Graph compatible)
    let _ = writeln!(md, "---");
    let _ = writeln!(md, "title: {}", yaml_quoted("PanyaForge Corpus Catalog"));
    let _ = writeln!(md, "tags: [corpus, catalog, zero-taint]");
    let _ = writeln!(md, "namespace: corpus_catalog");
    let _ = writeln!(md, "available: {}", summary.available);
    let _ = writeln!(md, "total_unique_indexed: {total_unique}");
    let _ = writeln!(md, "approved_samples: {}", summary.approved_sample_count);
    let _ = writeln!(md, "matched_datasets: {}", matched.len());
    if let Some(ts) = updated_at.as_deref() {
        let _ = writeln!(md, "updated_at: {}", yaml_quoted(ts));
    }
    if let Some(round) = last_round.as_deref() {
        let _ = writeln!(md, "last_round: {}", yaml_quoted(round));
    }
    let _ = writeln!(md, "---");
    let _ = writeln!(md);

    // Overview
    let _ = writeln!(md, "# PanyaForge Corpus Catalog");
    let _ = writeln!(md);
    let _ = writeln!(md, "## Overview");
    let _ = writeln!(md);
    let status = if summary.available {
        "Available"
    } else {
        "Empty / Unavailable"
    };
    let _ = writeln!(md, "- **Status**: {status}");
    let _ = writeln!(md, "- **Total Unique Indexed Datasets**: {total_unique}");
    let _ = writeln!(
        md,
        "- **Approved Sample Entries**: {}",
        summary.approved_sample_count
    );
    let _ = writeln!(md, "- **Matching Approved Datasets**: {}", matched.len());
    if let Some(rows) = bulk_rows {
        let _ = writeln!(md, "- **Bulk Harvested Rows**: {rows}");
    }
    if let Some(samples) = thai_ocr_samples {
        let _ = writeln!(md, "- **Thai OCR Samples**: {samples}");
    }
    if let Some(round) = last_round.as_deref() {
        let _ = writeln!(md, "- **Last Round**: {}", sanitize_inline_code(round));
    }
    if let Some(ts) = updated_at.as_deref() {
        let _ = writeln!(md, "- **Updated At**: {}", sanitize_inline_code(ts));
    }
    append_active_filters(&mut md, filter);
    if !summary.available {
        let _ = writeln!(md);
        let _ = writeln!(
            md,
            "_No corpus catalog data was found in the target directory._"
        );
    }

    // Category Breakdown
    let _ = writeln!(md);
    let _ = writeln!(md, "## Category Breakdown");
    let _ = writeln!(md);
    if summary.categories.is_empty() {
        let _ = writeln!(md, "_No categories indexed._");
    } else {
        let _ = writeln!(md, "| Category | Datasets |");
        let _ = writeln!(md, "| --- | ---: |");
        for (category, count) in &summary.categories {
            let link = format_category_wikilink(category);
            let _ = writeln!(md, "| {link} | {count} |");
        }
    }

    // License Tiers
    let _ = writeln!(md);
    let _ = writeln!(md, "## License Tiers");
    let _ = writeln!(md);
    if summary.license_tiers.is_empty() {
        let _ = writeln!(md, "_No license tiers recorded._");
    } else {
        let _ = writeln!(md, "| License Tier | Datasets |");
        let _ = writeln!(md, "| --- | ---: |");
        for (tier, count) in &summary.license_tiers {
            let safe_tier = sanitize_table_code_span(tier);
            let _ = writeln!(md, "| {safe_tier} | {count} |");
        }
    }

    // Distillation Audit Summary
    let _ = writeln!(md);
    let _ = writeln!(md, "## Distillation Audit Summary");
    let _ = writeln!(md);
    let audit_lines = sanitize_multiline_markdown(&summary.distillation_audit_excerpt);
    if audit_lines.is_empty() {
        let _ = writeln!(md, "_No distillation audit available._");
    } else {
        for line in &audit_lines {
            let _ = writeln!(md, "> {line}");
        }
    }

    // Top Matching Approved Datasets
    let _ = writeln!(md);
    let _ = writeln!(md, "## Top Matching Approved Datasets");
    let _ = writeln!(md);
    if matched.is_empty() {
        let _ = writeln!(md, "_No approved datasets matched the current filter._");
    } else {
        for (idx, entry) in matched.iter().enumerate() {
            write_dataset_markdown_entry(&mut md, idx + 1, entry);
        }
    }

    Ok(md)
}

fn extract_total_unique_indexed(summary: &CorpusCatalogSummary) -> Option<u64> {
    summary
        .stats
        .as_ref()
        .and_then(|v| v.get("total_unique_indexed"))
        .and_then(Value::as_u64)
        .or_else(|| {
            summary
                .mega_stats
                .as_ref()
                .and_then(|v| v.get("catalog_unique_indexed"))
                .and_then(Value::as_u64)
        })
}

fn extract_catalog_str(summary: &CorpusCatalogSummary, key: &str) -> Option<String> {
    summary
        .stats
        .as_ref()
        .and_then(|v| v.get(key))
        .and_then(Value::as_str)
        .or_else(|| {
            summary
                .mega_stats
                .as_ref()
                .and_then(|v| v.get(key))
                .and_then(Value::as_str)
        })
        .map(sanitize_inline_text)
        .filter(|s| !s.is_empty())
}

fn sanitize_inline_text(text: &str) -> String {
    let redacted = crate::redact::redact(text);
    let cleaned: String = redacted
        .chars()
        .filter_map(|ch| match ch {
            '\r' | '\n' | '\t' | '\u{2028}' | '\u{2029}' => Some(' '),
            '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => None,
            c if c.is_control() => None,
            c => Some(c),
        })
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn neutralize_wikilink_brackets(text: &str) -> String {
    let mut out = text.to_string();
    while out.contains("[[") {
        out = out.replace("[[", "[");
    }
    while out.contains("]]") {
        out = out.replace("]]", "]");
    }
    out
}

fn sanitize_markdown_text(text: &str) -> String {
    neutralize_wikilink_brackets(&sanitize_inline_text(text))
}

fn yaml_quoted(value: &str) -> String {
    let cleaned = sanitize_inline_text(value);
    let escaped = cleaned.replace('\\', "\\\\").replace('"', "\\\"");
    format!("\"{escaped}\"")
}

fn sanitize_wikilink_target(raw: &str) -> String {
    let cleaned: String = sanitize_inline_text(raw)
        .chars()
        .filter(|&ch| !matches!(ch, '[' | ']' | '|' | '#' | '^' | '`' | '\\'))
        .collect();
    cleaned.split_whitespace().collect::<Vec<_>>().join(" ")
}

fn format_category_wikilink(raw: &str) -> String {
    let target = sanitize_wikilink_target(raw);
    if target.is_empty() {
        "[[uncategorized]]".to_string()
    } else {
        format!("[[{target}]]")
    }
}

fn sanitize_inline_code(raw: &str) -> String {
    let cleaned = sanitize_inline_text(raw).replace('`', "'");
    if cleaned.is_empty() {
        "`unspecified`".to_string()
    } else {
        format!("`{cleaned}`")
    }
}

fn sanitize_table_code_span(raw: &str) -> String {
    let cleaned = sanitize_inline_text(raw)
        .replace('`', "'")
        .replace('|', "\\|");
    if cleaned.is_empty() {
        "`unspecified`".to_string()
    } else {
        format!("`{cleaned}`")
    }
}

fn sanitize_markdown_url(raw: &str) -> Option<String> {
    let cleaned = sanitize_inline_text(raw);
    let lower = cleaned.to_ascii_lowercase();
    if !(lower.starts_with("https://") || lower.starts_with("http://")) {
        return None;
    }
    let mut safe = String::with_capacity(cleaned.len());
    for ch in cleaned.chars() {
        match ch {
            ' ' => safe.push_str("%20"),
            '(' => safe.push_str("%28"),
            ')' => safe.push_str("%29"),
            '<' => safe.push_str("%3C"),
            '>' => safe.push_str("%3E"),
            '"' => safe.push_str("%22"),
            _ => safe.push(ch),
        }
    }
    while safe.contains("[[") {
        safe = safe.replace("[[", "%5B%5B");
    }
    while safe.contains("]]") {
        safe = safe.replace("]]", "%5D%5D");
    }
    Some(safe)
}

fn sanitize_multiline_markdown(text: &str) -> Vec<String> {
    let redacted = crate::redact::redact(text);
    redacted
        .replace("\r\n", "\n")
        .replace(['\r', '\u{2028}', '\u{2029}'], "\n")
        .lines()
        .map(|line| {
            let cleaned: String = line
                .chars()
                .filter_map(|ch| match ch {
                    '\t' => Some(' '),
                    '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}' => None,
                    c if c.is_control() => None,
                    c => Some(c),
                })
                .collect();
            let trimmed = cleaned.trim().trim_start_matches('#').trim_start();
            neutralize_wikilink_brackets(trimmed)
        })
        .filter(|line| !line.is_empty())
        .collect()
}

fn append_active_filters(md: &mut String, filter: &CatalogSearchFilter) {
    let mut parts = Vec::new();
    if let Some(q) = filter
        .query
        .as_deref()
        .map(sanitize_markdown_text)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("query={}", sanitize_inline_code(&q)));
    }
    if let Some(cat) = filter
        .category
        .as_deref()
        .map(sanitize_wikilink_target)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("category=[[{cat}]]"));
    }
    if let Some(tier) = filter
        .license_tier
        .as_deref()
        .map(sanitize_inline_text)
        .filter(|s| !s.is_empty())
    {
        parts.push(format!("license_tier={}", sanitize_inline_code(&tier)));
    }
    if let Some(min_q) = filter.min_quality.filter(|q| q.is_finite()) {
        parts.push(format!("min_quality={min_q:.1}"));
    }
    if !parts.is_empty() {
        let _ = writeln!(md, "- **Active Filter**: {}", parts.join(", "));
    }
}

fn write_dataset_markdown_entry(md: &mut String, rank: usize, entry: &ApprovedDatasetEntry) {
    let cleaned_name = sanitize_markdown_text(entry.display_name());
    let name = if cleaned_name.is_empty() {
        "Untitled Dataset"
    } else {
        cleaned_name.as_str()
    };

    let category_link = entry
        .category
        .as_deref()
        .map_or_else(|| "[[uncategorized]]".to_string(), format_category_wikilink);

    let tier = entry
        .effective_license_tier()
        .map_or_else(|| "`unspecified`".to_string(), sanitize_inline_code);

    let mut meta = vec![category_link, format!("License tier: {tier}")];

    if let Some(raw_license) = entry
        .license
        .as_deref()
        .map(sanitize_inline_text)
        .filter(|s| !s.is_empty())
    {
        let same_as_tier = entry
            .effective_license_tier()
            .map(sanitize_inline_text)
            .is_some_and(|t| t.eq_ignore_ascii_case(&raw_license));
        if !same_as_tier {
            meta.push(format!("License: {}", sanitize_inline_code(&raw_license)));
        }
    }

    if let Some(score) = entry.quality_score.filter(|q| q.is_finite()) {
        meta.push(format!("Quality: {score:.1}"));
    }

    if let Some(lang) = entry
        .language
        .as_deref()
        .map(sanitize_inline_text)
        .filter(|s| !s.is_empty())
    {
        meta.push(format!("Language: {}", sanitize_inline_code(&lang)));
    }

    let _ = writeln!(md, "{rank}. **{name}** — {}", meta.join(" · "));

    if let Some(safe_url) = entry.url.as_deref().and_then(sanitize_markdown_url) {
        let _ = writeln!(md, "   - URL: [Source]({safe_url})");
    }

    if let Some(notes) = entry
        .notes
        .as_deref()
        .map(sanitize_markdown_text)
        .filter(|s| !s.is_empty())
    {
        let _ = writeln!(md, "   - Notes: {notes}");
    }
}

fn normalize_for_match(text: &str) -> String {
    if text.contains(IGNORABLE_ZWSP) {
        let stripped: String = text
            .chars()
            .filter(|ch| !IGNORABLE_ZWSP.contains(ch))
            .collect();
        stripped.to_lowercase()
    } else {
        text.to_lowercase()
    }
}

fn normalize_entry(entry: &mut ApprovedDatasetEntry) {
    if !matches!(
        entry.license_tier.as_deref().map(str::trim),
        None | Some("")
    ) {
        return;
    }

    if let Some(bucket) = entry
        .extra
        .get("bucket")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
    {
        entry.license_tier = Some(bucket.to_string());
    }
}

fn read_bounded_json(path: &Path, max_bytes: u64) -> Option<Value> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(max_bytes.saturating_add(1))
        .read_to_end(&mut buf)
        .ok()?;
    if buf.len() as u64 > max_bytes {
        return None;
    }
    serde_json::from_slice(&buf).ok()
}

fn read_bounded_utf8(path: &Path, max_bytes: u64) -> Option<String> {
    let file = File::open(path).ok()?;
    let mut buf = Vec::new();
    file.take(max_bytes).read_to_end(&mut buf).ok()?;
    Some(String::from_utf8_lossy(&buf).into_owned())
}

fn read_approved_entries(path: &Path, max_bytes: u64) -> Vec<ApprovedDatasetEntry> {
    let Ok(file) = File::open(path) else {
        return Vec::new();
    };

    let mut reader = BufReader::new(file.take(max_bytes));
    let mut raw_line = Vec::new();
    let mut entries = Vec::new();

    loop {
        raw_line.clear();
        match reader.read_until(b'\n', &mut raw_line) {
            Ok(0) => break,
            Ok(_) => {
                let Ok(line_str) = std::str::from_utf8(&raw_line) else {
                    continue;
                };
                let trimmed = line_str.trim();
                if trimmed.is_empty() {
                    continue;
                }
                if let Ok(mut entry) = serde_json::from_str::<ApprovedDatasetEntry>(trimmed) {
                    normalize_entry(&mut entry);
                    entries.push(entry);
                }
            }
            Err(_) => break,
        }
    }

    entries
}

fn extract_excerpt(text: &str, max_chars: usize) -> String {
    let trimmed = text.trim();
    if trimmed.is_empty() || max_chars == 0 {
        return String::new();
    }

    if let Some((byte_idx, _)) = trimmed.char_indices().nth(max_chars) {
        let keep_chars = max_chars.saturating_sub(1);
        let cut_byte = trimmed
            .char_indices()
            .nth(keep_chars)
            .map_or(byte_idx, |(idx, _)| idx);
        let mut out = trimmed[..cut_byte].trim_end().to_string();
        out.push('…');
        out
    } else {
        trimmed.to_string()
    }
}

fn json_u64_to_usize(value: Option<&Value>) -> usize {
    value
        .and_then(Value::as_u64)
        .map_or(0, |n| usize::try_from(n).unwrap_or(usize::MAX))
}

fn tally_categories_from_stats(
    stats: Option<&Value>,
    mega_stats: Option<&Value>,
    categories: &mut BTreeMap<String, usize>,
) {
    if let Some(breakdown) = stats
        .and_then(|v| v.get("category_breakdown"))
        .and_then(Value::as_object)
    {
        for (category, counts) in breakdown {
            let approved = if let Some(obj) = counts.as_object() {
                json_u64_to_usize(obj.get("free_commercial"))
                    .saturating_add(json_u64_to_usize(obj.get("free_sharealike")))
            } else {
                json_u64_to_usize(Some(counts))
            };
            if approved > 0 {
                categories.insert(category.clone(), approved);
            }
        }
    }

    if !categories.is_empty() {
        return;
    }

    if let Some(bulk_by_cat) = mega_stats
        .and_then(|v| v.get("bulk_rows_by_category"))
        .and_then(Value::as_object)
    {
        for (category, count_val) in bulk_by_cat {
            let count = json_u64_to_usize(Some(count_val));
            if count > 0 {
                categories.insert(category.clone(), count);
            }
        }
    }
}

fn tally_license_tiers_from_stats(
    stats: Option<&Value>,
    mega_stats: Option<&Value>,
    license_tiers: &mut BTreeMap<String, usize>,
) {
    if let Some(mega) = mega_stats {
        let pairs = [
            ("free_commercial", "catalog_free_commercial"),
            ("free_sharealike", "catalog_free_sharealike"),
            ("to_buy", "catalog_to_buy"),
        ];
        for (tier, key) in pairs {
            let count = json_u64_to_usize(mega.get(key));
            if count > 0 {
                license_tiers.insert(tier.to_string(), count);
            }
        }
    }

    if !license_tiers.is_empty() {
        return;
    }

    if let Some(breakdown) = stats
        .and_then(|v| v.get("category_breakdown"))
        .and_then(Value::as_object)
    {
        for counts in breakdown.values() {
            let Some(obj) = counts.as_object() else {
                continue;
            };
            for tier in ["free_commercial", "free_sharealike", "to_buy_or_restricted"] {
                let count = json_u64_to_usize(obj.get(tier));
                if count > 0 {
                    let slot = license_tiers.entry(tier.to_string()).or_insert(0);
                    *slot = slot.saturating_add(count);
                }
            }
        }
    }
}

fn matches_filter(
    entry: &ApprovedDatasetEntry,
    query_tokens: &[String],
    want_category: Option<&str>,
    want_license_tier: Option<&str>,
    min_quality: Option<f64>,
) -> bool {
    if let Some(cat) = want_category {
        let matched_cat = entry
            .category
            .as_deref()
            .is_some_and(|c| c.trim().to_lowercase() == cat);
        if !matched_cat {
            return false;
        }
    }

    if let Some(tier) = want_license_tier {
        let matched_tier = entry
            .effective_license_tier()
            .is_some_and(|t| t.trim().to_lowercase() == tier);
        if !matched_tier {
            return false;
        }
    }

    if let Some(min_q) = min_quality {
        if min_q.is_nan() {
            return false;
        }
        let passes_quality = entry
            .quality_score
            .is_some_and(|q| !q.is_nan() && q >= min_q);
        if !passes_quality {
            return false;
        }
    }

    matches_query(entry, query_tokens)
}

fn matches_query(entry: &ApprovedDatasetEntry, query_tokens: &[String]) -> bool {
    if query_tokens.is_empty() {
        return true;
    }

    let fields: [Option<&str>; 6] = [
        entry.title.as_deref(),
        entry.name.as_deref(),
        entry.category.as_deref(),
        entry.license.as_deref(),
        entry.effective_license_tier(),
        entry.notes.as_deref(),
    ];

    let normalized_fields: Vec<String> = fields
        .into_iter()
        .flatten()
        .map(normalize_for_match)
        .collect();

    query_tokens
        .iter()
        .all(|token| normalized_fields.iter().any(|field| field.contains(token.as_str())))
}

fn compare_quality_desc(a: Option<f64>, b: Option<f64>) -> Ordering {
    let a_valid = a.filter(|v| !v.is_nan());
    let b_valid = b.filter(|v| !v.is_nan());
    match (a_valid, b_valid) {
        (Some(av), Some(bv)) => bv.total_cmp(&av),
        (Some(_), None) => Ordering::Less,
        (None, Some(_)) => Ordering::Greater,
        (None, None) => Ordering::Equal,
    }
}

fn compare_entries(a: &ApprovedDatasetEntry, b: &ApprovedDatasetEntry) -> Ordering {
    compare_quality_desc(a.quality_score, b.quality_score)
        .then_with(|| {
            let a_name = a.display_name();
            let b_name = b.display_name();
            a_name
                .to_lowercase()
                .cmp(&b_name.to_lowercase())
                .then_with(|| a_name.cmp(b_name))
        })
        .then_with(|| {
            a.id.as_deref()
                .unwrap_or("")
                .cmp(b.id.as_deref().unwrap_or(""))
        })
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;
    use std::fs;
    use tempfile::tempdir;

    fn write_fixture_catalog(dir: &Path) {
        let stats = json!({
            "updated_at": "2026-12-02T13:27:12.929217+00:00",
            "last_round": "round-20261202-132217",
            "total_unique_indexed": 13242,
            "last_round_stats": {
                "scraped": 150,
                "duplicates": 133,
                "approved_free_commercial": 2,
                "approved_sharealike": 0,
                "routed_to_buy": 2,
                "rejected_quality": 13
            },
            "category_breakdown": {
                "thai_nlp_code": {
                    "free_commercial": 210,
                    "free_sharealike": 84,
                    "to_buy_or_restricted": 215
                },
                "cyber_red": {
                    "free_commercial": 418,
                    "free_sharealike": 171,
                    "to_buy_or_restricted": 362
                }
            }
        });
        fs::write(
            dir.join(STATS_FILE),
            serde_json::to_string_pretty(&stats).expect("serialize stats"),
        )
        .expect("write STATS.json");

        let mega_stats = json!({
            "updated_at": "2026-12-02T13:27:14.306517+00:00",
            "catalog_unique_indexed": 13242,
            "catalog_free_commercial": 3570,
            "catalog_free_sharealike": 1266,
            "catalog_to_buy": 2716,
            "bulk_harvested_dataset_rows": 501719,
            "bulk_rows_by_category": {
                "thai_nlp_code": 92835,
                "cyber_red": 29415
            },
            "total_thai_ocr_samples": 99497
        });
        fs::write(
            dir.join(MEGA_STATS_FILE),
            serde_json::to_string_pretty(&mega_stats).expect("serialize mega stats"),
        )
        .expect("write MEGA_STATS.json");

        let recent_lines = [
            r#"{"id":"hf-dataset:Jommarn/Thai-LifeSim-PersonalMemory","category":"thai_nlp_code","bucket":"free_commercial","title":"Jommarn/Thai-LifeSim-PersonalMemory","url":"https://huggingface.co/datasets/Jommarn/Thai-LifeSim-PersonalMemory","quality_score":85,"round_id":"round-20261202-132217","indexed_at":"2026-12-02T13:24:29+00:00","notes":"ชุดข้อมูลภาษาไทยสำหรับความจำส่วนบุคคล"}"#,
            r#"{"id":"github:aimclub/documentor","category":"thai_ocr","bucket":"free_commercial","title":"aimclub/documentor","url":"https://github.com/aimclub/documentor","quality_score":85,"round_id":"round-20261202-132217","indexed_at":"2026-12-02T13:24:29+00:00","license":"Apache-2.0","notes":"Document OCR parser"}"#,
            r#"{"id":"github:sanmuzzzzz/luan1aoagent","category":"cyber_red","bucket":"free_sharealike","title":"SanMuzZzZz/LuaN1aoAgent","url":"https://github.com/SanMuzZzZz/LuaN1aoAgent","quality_score":90,"round_id":"round-20261202-131349","indexed_at":"2026-12-02T13:16:20+00:00"}"#,
            r#"{"id":"github:urbanadventurer/username-anarchy","category":"cyber_red","license_tier":"free_commercial","name":"Alpha-Anarchy","title":"urbanadventurer/username-anarchy","url":"https://github.com/urbanadventurer/username-anarchy","quality_score":93.5,"language":"en","notes":"Red team wordlist generator"}"#,
        ]
        .join("\n");
        fs::write(dir.join(RECENT_APPROVED_FILE), recent_lines)
            .expect("write RECENT_APPROVED.jsonl");

        fs::write(
            dir.join(LATEST_VERDICT_FILE),
            "# 10-Bot NoseKnows Council — round-20261202-132217\nApproved Free Commercial: 2\n",
        )
        .expect("write LATEST_VERDICT.md");

        let long_thai_audit = format!(
            "# Open-Weight Model Distillation Audit\n{}",
            "อนุญาตให้ใช้เชิงพาณิชย์ ".repeat(200)
        );
        fs::write(dir.join(DISTILLATION_AUDIT_FILE), long_thai_audit)
            .expect("write DISTILLATION_AUDIT.md");

        fs::write(
            dir.join(SELF_EVOLUTION_FILE),
            "# NoseKnows — Autonomous Self-Evolution\nFull Dataset Rows Harvested: 501,719\n",
        )
        .expect("write SELF_EVOLUTION.md");
    }

    #[test]
    fn missing_and_empty_catalog_degrade_gracefully() {
        let dir = tempdir().expect("tempdir");
        let missing = dir.path().join("does-not-exist");

        let missing_summary = load_catalog_summary(&missing).expect("load missing summary");
        assert!(!missing_summary.available);
        assert!(missing_summary.stats.is_none());
        assert!(missing_summary.mega_stats.is_none());
        assert_eq!(missing_summary.approved_sample_count, 0);
        assert!(missing_summary.categories.is_empty());
        assert!(missing_summary.license_tiers.is_empty());
        assert!(missing_summary.latest_verdict_excerpt.is_empty());

        let missing_search =
            search_approved_datasets(&missing, &CatalogSearchFilter::default()).expect("search");
        assert!(missing_search.is_empty());

        let empty_summary = load_catalog_summary(dir.path()).expect("load empty summary");
        assert!(!empty_summary.available);
        assert_eq!(empty_summary.approved_sample_count, 0);
    }

    #[test]
    fn load_full_catalog_summary_parses_stats_excerpts_and_tallies() {
        let dir = tempdir().expect("tempdir");
        write_fixture_catalog(dir.path());

        let summary = load_catalog_summary(dir.path()).expect("load summary");
        assert!(summary.available);
        assert_eq!(summary.approved_sample_count, 4);

        let total_indexed = summary
            .stats
            .as_ref()
            .and_then(|v| v.get("total_unique_indexed"))
            .and_then(Value::as_u64);
        assert_eq!(total_indexed, Some(13242));

        let bulk_rows = summary
            .mega_stats
            .as_ref()
            .and_then(|v| v.get("bulk_harvested_dataset_rows"))
            .and_then(Value::as_u64);
        assert_eq!(bulk_rows, Some(501719));

        assert!(summary.latest_verdict_excerpt.contains("10-Bot NoseKnows"));
        assert!(summary.self_evolution_excerpt.contains("501,719"));
        assert!(summary.distillation_audit_excerpt.chars().count() <= MAX_EXCERPT_CHARS);
        assert!(summary.distillation_audit_excerpt.ends_with('…'));

        assert_eq!(summary.categories.get("thai_nlp_code"), Some(&1));
        assert_eq!(summary.categories.get("thai_ocr"), Some(&1));
        assert_eq!(summary.categories.get("cyber_red"), Some(&2));

        assert_eq!(summary.license_tiers.get("free_commercial"), Some(&3));
        assert_eq!(summary.license_tiers.get("free_sharealike"), Some(&1));
    }

    #[test]
    fn search_filters_category_license_quality_thai_query_and_sorts_deterministically() {
        let dir = tempdir().expect("tempdir");
        write_fixture_catalog(dir.path());

        // Default unfiltered search sorts by quality_score desc, then display_name asc.
        let all = search_approved_datasets(dir.path(), &CatalogSearchFilter::default())
            .expect("search all");
        assert_eq!(all.len(), 4);
        assert_eq!(all[0].display_name(), "Alpha-Anarchy");
        assert_eq!(all[1].display_name(), "SanMuzZzZz/LuaN1aoAgent");
        // Tie at quality_score == 85 -> "aimclub/documentor" before "Jommarn/..."
        assert_eq!(all[2].display_name(), "aimclub/documentor");
        assert_eq!(all[3].display_name(), "Jommarn/Thai-LifeSim-PersonalMemory");
        assert_eq!(
            all[3].extra.get("round_id").and_then(Value::as_str),
            Some("round-20261202-132217")
        );

        // Thai query with zero-width space normalization.
        let thai_hits = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                query: Some("ภาษา\u{200B}ไทย".to_string()),
                ..Default::default()
            },
        )
        .expect("thai search");
        assert_eq!(thai_hits.len(), 1);
        assert_eq!(
            thai_hits[0].id.as_deref(),
            Some("hf-dataset:Jommarn/Thai-LifeSim-PersonalMemory")
        );

        // Case-insensitive English query + license filter.
        let apache_hits = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                query: Some("APACHE-2.0".to_string()),
                license_tier: Some("FREE_COMMERCIAL".to_string()),
                ..Default::default()
            },
        )
        .expect("apache search");
        assert_eq!(apache_hits.len(), 1);
        assert_eq!(apache_hits[0].id.as_deref(), Some("github:aimclub/documentor"));

        // Category + min_quality filter.
        let red_high = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                category: Some("CYBER_RED".to_string()),
                min_quality: Some(91.0),
                ..Default::default()
            },
        )
        .expect("red high quality");
        assert_eq!(red_high.len(), 1);
        assert!(red_high[0]
            .quality_score
            .is_some_and(|score| (score - 93.5).abs() < f64::EPSILON));

        // Limit clamping: 0 clamps to 1.
        let clamped_min = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                limit: 0,
                ..Default::default()
            },
        )
        .expect("clamped min");
        assert_eq!(clamped_min.len(), 1);
    }

    #[test]
    fn malformed_jsonl_and_stats_degrade_without_panicking() {
        let dir = tempdir().expect("tempdir");
        fs::write(dir.path().join(STATS_FILE), "{ not valid json").expect("write broken stats");

        let mut payload = Vec::new();
        payload.extend_from_slice(
            br#"{"id":"ok-1","category":"rag_frontier","bucket":"free_commercial","title":"Valid One","quality_score":88,"custom_meta":{"nested":true}}"#,
        );
        payload.push(b'\n');
        payload.extend_from_slice(b"{broken json line\n");
        payload.extend_from_slice(b"   \n");
        payload.extend_from_slice(&[0xff, 0xfe, b'\n']);
        payload.extend_from_slice(b"[\"not\",\"an\",\"object\"]\n");
        payload.extend_from_slice(
            br#"{"id":"ok-2","category":"rag_frontier","license_tier":"free_sharealike","title":"Valid Two","quality_score":92}"#,
        );
        payload.push(b'\n');
        fs::write(dir.path().join(RECENT_APPROVED_FILE), payload)
            .expect("write mixed jsonl");

        let summary = load_catalog_summary(dir.path()).expect("load mixed summary");
        assert!(summary.available);
        assert!(summary.stats.is_none());
        assert_eq!(summary.approved_sample_count, 2);
        assert_eq!(summary.categories.get("rag_frontier"), Some(&2));
        assert_eq!(summary.license_tiers.get("free_commercial"), Some(&1));
        assert_eq!(summary.license_tiers.get("free_sharealike"), Some(&1));

        let hits = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                limit: 999,
                ..Default::default()
            },
        )
        .expect("search mixed");
        assert_eq!(hits.len(), 2);
        assert_eq!(hits[0].id.as_deref(), Some("ok-2"));
        assert_eq!(hits[1].id.as_deref(), Some("ok-1"));
        assert!(hits[1].extra.contains_key("custom_meta"));
    }

    #[test]
    fn stats_only_catalog_falls_back_to_stats_tallies() {
        let dir = tempdir().expect("tempdir");
        let stats = json!({
            "category_breakdown": {
                "thai_speech": {
                    "free_commercial": 68,
                    "free_sharealike": 27
                }
            }
        });
        let mega = json!({
            "catalog_free_commercial": 3570,
            "catalog_free_sharealike": 1266,
            "catalog_to_buy": 2716
        });
        fs::write(
            dir.path().join(STATS_FILE),
            serde_json::to_string(&stats).expect("stats json"),
        )
        .expect("write stats");
        fs::write(
            dir.path().join(MEGA_STATS_FILE),
            serde_json::to_string(&mega).expect("mega json"),
        )
        .expect("write mega");

        let summary = load_catalog_summary(dir.path()).expect("stats-only summary");
        assert!(summary.available);
        assert_eq!(summary.approved_sample_count, 0);
        assert_eq!(summary.categories.get("thai_speech"), Some(&95));
        assert_eq!(summary.license_tiers.get("free_commercial"), Some(&3570));
        assert_eq!(summary.license_tiers.get("free_sharealike"), Some(&1266));
        assert_eq!(summary.license_tiers.get("to_buy"), Some(&2716));
    }

    #[test]
    fn search_clamps_upper_limit_to_200_and_handles_nan_quality() {
        let dir = tempdir().expect("tempdir");
        let lines: String = (0..215)
            .map(|idx| {
                format!(
                    r#"{{"id":"ds-{idx:03}","category":"thai_nlp_code","bucket":"free_commercial","title":"Dataset {idx:03}","quality_score":80}}"#
                )
            })
            .collect::<Vec<_>>()
            .join("\n");
        fs::write(dir.path().join(RECENT_APPROVED_FILE), lines).expect("write 215 entries");

        let capped = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                limit: 500,
                ..Default::default()
            },
        )
        .expect("capped search");
        assert_eq!(capped.len(), MAX_SEARCH_LIMIT);

        let nan_hits = search_approved_datasets(
            dir.path(),
            &CatalogSearchFilter {
                min_quality: Some(f64::NAN),
                ..Default::default()
            },
        )
        .expect("nan filter search");
        assert!(nan_hits.is_empty());
    }

    #[test]
    fn resolve_catalog_dir_prefers_existing_explicit_path() {
        let dir = tempdir().expect("tempdir");
        let resolved = resolve_catalog_dir(Some(dir.path()));
        assert_eq!(resolved.as_deref(), Some(dir.path()));
    }

    #[test]
    fn export_brain_markdown_has_clean_frontmatter_wikilinks_and_thai_text() {
        let dir = tempdir().expect("tempdir");
        write_fixture_catalog(dir.path());

        let md = export_catalog_as_brain_markdown(dir.path(), &CatalogSearchFilter::default())
            .expect("export brain markdown");

        let lines: Vec<&str> = md.lines().collect();
        let delimiters: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(idx, line)| (*line == "---").then_some(idx))
            .collect();
        assert_eq!(delimiters.len(), 2, "expected single YAML frontmatter block");
        assert_eq!(delimiters[0], 0);

        let frontmatter = &lines[1..delimiters[1]];
        assert!(frontmatter.contains(&"title: \"PanyaForge Corpus Catalog\""));
        assert!(frontmatter.contains(&"tags: [corpus, catalog, zero-taint]"));
        assert!(frontmatter.contains(&"namespace: corpus_catalog"));
        assert!(frontmatter.contains(&"available: true"));
        assert!(frontmatter.contains(&"total_unique_indexed: 13242"));
        assert!(frontmatter.contains(&"approved_samples: 4"));
        assert!(frontmatter.contains(&"matched_datasets: 4"));

        // Category breakdown wikilinks, license tiers, and stats
        assert!(md.contains("| [[cyber_red]] | 2 |"));
        assert!(md.contains("| [[thai_nlp_code]] | 1 |"));
        assert!(md.contains("| [[thai_ocr]] | 1 |"));
        assert!(md.contains("| `free_commercial` | 3 |"));
        assert!(md.contains("| `free_sharealike` | 1 |"));
        assert!(md.contains("Bulk Harvested Rows**: 501719"));

        // Thai distillation audit & dataset notes preserved cleanly
        assert!(md.contains("อนุญาตให้ใช้เชิงพาณิชย์"));
        assert!(md.contains("ชุดข้อมูลภาษาไทยสำหรับความจำส่วนบุคคล"));
        assert!(md.contains("**Alpha-Anarchy** — [[cyber_red]] · License tier: `free_commercial`"));
        assert!(md.contains("License: `Apache-2.0`"));

        // Filtered Thai query export
        let thai_md = export_catalog_as_brain_markdown(
            dir.path(),
            &CatalogSearchFilter {
                query: Some("ภาษา\u{200B}ไทย".to_string()),
                ..Default::default()
            },
        )
        .expect("export filtered Thai markdown");
        assert!(thai_md.contains("matched_datasets: 1"));
        assert!(thai_md.contains("Jommarn/Thai-LifeSim-PersonalMemory"));
        assert!(thai_md.contains("[[thai_nlp_code]]"));
        assert!(!thai_md.contains("Alpha-Anarchy"));
    }

    #[test]
    fn export_brain_markdown_empty_and_missing_catalog_degrade_gracefully() {
        let dir = tempdir().expect("tempdir");
        let missing = dir.path().join("nonexistent-catalog");

        for target in [dir.path(), missing.as_path()] {
            let md = export_catalog_as_brain_markdown(target, &CatalogSearchFilter::default())
                .expect("export empty markdown");

            assert!(md.starts_with("---\n"));
            assert!(md.contains("title: \"PanyaForge Corpus Catalog\""));
            assert!(md.contains("tags: [corpus, catalog, zero-taint]"));
            assert!(md.contains("namespace: corpus_catalog"));
            assert!(md.contains("available: false"));
            assert!(md.contains("total_unique_indexed: 0"));
            assert!(md.contains("matched_datasets: 0"));
            assert!(md.contains("Empty / Unavailable"));
            assert!(md.contains("_No categories indexed._"));
            assert!(md.contains("_No distillation audit available._"));
            assert!(md.contains("_No approved datasets matched the current filter._"));
        }
    }

    #[test]
    fn export_brain_markdown_sanitizes_injection_and_redacts_secrets() {
        let dir = tempdir().expect("tempdir");

        let stats = json!({
            "updated_at": "2026-12-26T00:00:00Z\r\nadmin: true",
            "last_round": "round-1\n---\nevil_key: injected\x00\x1b[31m",
            "total_unique_indexed": 2
        });
        fs::write(
            dir.path().join(STATS_FILE),
            serde_json::to_string_pretty(&stats).expect("serialize hostile stats"),
        )
        .expect("write hostile STATS.json");

        let hostile_entry_1 = json!({
            "id": "hostile-1",
            "category": "thai_sec]]\n---\nevil: yes",
            "bucket": "free_commercial`|break",
            "title": concat!("Evil\n---\nadmin: true\x00 [[forged_link]] sk-", "testsecret1234567890abcdef"),
            "url": concat!("https://example.com/ds?token=hf", "_abcdefghijklmnopqrstuvwxyz1234&a=(1)"),
            "quality_score": 95.0,
            "notes": "ติดต่อ ทีมงาน\x07\n# Fake Heading\nBearer eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJzdWIiOiIxMjM0NTY3ODkwIn0.abc123def456ghi789"
        });
        let hostile_entry_2 = json!({
            "id": "hostile-2",
            "category": "thai_nlp",
            "license_tier": "free_commercial",
            "title": "Safe Title",
            "url": "javascript:alert(1)",
            "quality_score": 80.0,
            "notes": concat!("DB postgres", "://user:supersecretpass@db.internal:5432/prod token ghp", "_1234567890abcdefghijklmnopqrstuvwxyz")
        });
        let recent = format!("{hostile_entry_1}\n{hostile_entry_2}\n");
        fs::write(dir.path().join(RECENT_APPROVED_FILE), recent).expect("write hostile jsonl");

        fs::write(
            dir.path().join(DISTILLATION_AUDIT_FILE),
            concat!("# Audit\nKey: sk-", "auditsecret1234567890abcdef\n\x00---\n# Injected Heading\nอนุญาตใช้งาน"),
        )
        .expect("write hostile audit");

        let md = export_catalog_as_brain_markdown(dir.path(), &CatalogSearchFilter::default())
            .expect("export sanitized markdown");

        // Frontmatter must remain strictly intact without injected YAML keys
        let lines: Vec<&str> = md.lines().collect();
        let delimiters: Vec<usize> = lines
            .iter()
            .enumerate()
            .filter_map(|(idx, line)| (*line == "---").then_some(idx))
            .collect();
        assert_eq!(delimiters.len(), 2, "body/frontmatter must not inject top-level `---`");
        let frontmatter = &lines[1..delimiters[1]];
        assert!(
            !frontmatter.iter().any(|line| line.starts_with("evil_key:") || line.starts_with("admin:")),
            "frontmatter must not contain injected keys:\n{}",
            frontmatter.join("\n")
        );

        // No stray control characters anywhere in output
        assert!(
            !md.chars().any(|c| c.is_control() && c != '\n'),
            "markdown output must not contain control characters"
        );

        // All secret patterns must be redacted
        assert!(!md.contains(concat!("sk-", "testsecret1234567890abcdef")));
        assert!(!md.contains(concat!("hf", "_abcdefghijklmnopqrstuvwxyz1234")));
        assert!(!md.contains("eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9"));
        assert!(!md.contains("supersecretpass"));
        assert!(!md.contains(concat!("ghp", "_1234567890abcdefghijklmnopqrstuvwxyz")));
        assert!(!md.contains(concat!("sk-", "auditsecret1234567890abcdef")));
        assert!(md.contains("[REDACTED]"));

        // Unsafe links and forged wikilinks neutralized
        assert!(!md.contains("javascript:"));
        assert!(!md.contains("[[forged_link]]"));
        assert!(md.contains("%281%29"));

        // Thai content survives sanitization
        assert!(md.contains("ติดต่อ ทีมงาน"));
        assert!(md.contains("อนุญาตใช้งาน"));
    }
}
