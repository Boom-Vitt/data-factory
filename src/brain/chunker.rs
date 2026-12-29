//! Structure-aware multilingual (EN + Thai + Code) chunker for the Second Brain.
//!
//! Produces deterministic, UTF-8 & grapheme-safe [`BrainChunk`]s with exact Unicode
//! character offsets (`char_start..char_end`), SHA-256 content hashes, section
//! breadcrumbs, and script-aware token estimates via
//! [`crate::preprocess::quality::estimate_tokens`].

use super::types::{BrainChunk, BrainDocKind, BrainDocument, MemoryItem};
use crate::preprocess::quality::estimate_tokens;
use sha2::{Digest, Sha256};
use std::collections::{HashMap, HashSet};

/// Default maximum tokens per chunk.
pub const DEFAULT_CHUNK_TOKENS: usize = 384;
/// Default overlap tokens carried between consecutive chunks within a section.
pub const DEFAULT_CHUNK_OVERLAP_TOKENS: usize = 48;

#[derive(Debug, Clone)]
struct RawSpan {
    byte_start: usize,
    byte_end: usize,
    section: String,
    prefix: Option<String>,
}

impl RawSpan {
    fn plain(byte_start: usize, byte_end: usize, section: String) -> Self {
        Self {
            byte_start,
            byte_end,
            section,
            prefix: None,
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct LineSpan<'a> {
    start: usize,
    content_end: usize,
    text: &'a str,
}

struct OffsetIndex<'a> {
    text: &'a str,
    checkpoints: Vec<(usize, usize)>,
}

impl<'a> OffsetIndex<'a> {
    fn new(text: &'a str) -> Self {
        let mut checkpoints = Vec::with_capacity(text.len() / 256 + 2);
        checkpoints.push((0, 0));
        let mut next_sample = 256usize;
        let mut char_idx = 0usize;
        for (byte_idx, _) in text.char_indices() {
            if byte_idx >= next_sample {
                checkpoints.push((byte_idx, char_idx));
                next_sample = byte_idx + 256;
            }
            char_idx += 1;
        }
        checkpoints.push((text.len(), char_idx));
        Self { text, checkpoints }
    }

    fn byte_to_char(&self, byte_pos: usize) -> usize {
        let clamped = floor_char_boundary(self.text, byte_pos);
        let idx = self
            .checkpoints
            .partition_point(|&(b, _)| b <= clamped)
            .saturating_sub(1);
        let (base_byte, base_char) = self.checkpoints[idx];
        if base_byte == clamped {
            return base_char;
        }
        base_char + self.text[base_byte..clamped].chars().count()
    }
}

/// Chunks a single [`BrainDocument`] using a structure-aware strategy selected by `doc.kind`.
pub fn chunk_document(
    doc: &BrainDocument,
    max_tokens: usize,
    overlap_tokens: usize,
) -> Vec<BrainChunk> {
    if doc.content.trim().is_empty() {
        return Vec::new();
    }

    let max_tok = if max_tokens == 0 {
        DEFAULT_CHUNK_TOKENS
    } else {
        max_tokens
    };
    let overlap_tok = overlap_tokens.min(max_tok.saturating_sub(1));

    let spans = match doc.kind {
        BrainDocKind::Markdown | BrainDocKind::ObsidianNote => {
            chunk_markdown(&doc.content, max_tok, overlap_tok)
        }
        BrainDocKind::CodeFile => chunk_code(&doc.content, max_tok, overlap_tok),
        BrainDocKind::Session => chunk_session(&doc.content, max_tok, overlap_tok),
        BrainDocKind::JsonData => chunk_json(&doc.content, max_tok, overlap_tok),
        BrainDocKind::Memory
        | BrainDocKind::OcrNote
        | BrainDocKind::AsrTranscript
        | BrainDocKind::PlainText
        | BrainDocKind::HtmlPage => chunk_general(&doc.content, max_tok, overlap_tok),
    };

    let mut chunks = finalize_chunks(doc, spans);

    if doc.kind == BrainDocKind::CodeFile && chunks.len() > 1 {
        let imports = extract_code_import_summary(&doc.content, MAX_CODE_CHUNK_IMPORT_TAGS);
        if !imports.is_empty() {
            let import_tags: Vec<String> =
                imports.into_iter().map(|m| format!("import:{m}")).collect();
            for chunk in &mut chunks {
                for tag in &import_tags {
                    if !chunk.tags.iter().any(|t| t.eq_ignore_ascii_case(tag)) {
                        chunk.tags.push(tag.clone());
                    }
                }
            }
        }
    }

    chunks
}

/// Chunks a slice of [`BrainDocument`]s in order and concatenates all resulting chunks.
pub fn chunk_documents(
    docs: &[BrainDocument],
    max_tokens: usize,
    overlap_tokens: usize,
) -> Vec<BrainChunk> {
    docs.iter()
        .flat_map(|doc| chunk_document(doc, max_tokens, overlap_tokens))
        .collect()
}

/// Converts an explicit [`MemoryItem`] into a single indexable [`BrainChunk`].
pub fn chunk_memory(item: &MemoryItem) -> BrainChunk {
    let (text, char_start, char_end) = match trim_byte_span(&item.content, 0, item.content.len()) {
        Some((bs, be)) => {
            let cs = item.content[..bs].chars().count();
            let ce = cs + item.content[bs..be].chars().count();
            (item.content[bs..be].to_string(), cs, ce)
        }
        None => (String::new(), 0, 0),
    };

    let hash_seed = if item.content_hash.trim().is_empty() {
        sha256_hex(&format!("{}\n{}", item.id, text))
    } else {
        sha256_hex(&format!("{}\n{}", item.id, item.content_hash.trim()))
    };
    let prefix = hash_prefix(&hash_seed, &item.id);
    let content_hash = sha256_hex(&text);
    let token_estimate = estimate_tokens(&text);

    let doc_title = if item.title.trim().is_empty() {
        format!("memory:{}", item.kind.as_str())
    } else {
        item.title.clone()
    };
    let namespace = if item.namespace.trim().is_empty() {
        "default".to_string()
    } else {
        item.namespace.clone()
    };
    let source = if item.source_agent.trim().is_empty() {
        "memory".to_string()
    } else {
        item.source_agent.clone()
    };
    let created_at = if item.created_at.is_empty() {
        item.updated_at.clone()
    } else {
        item.created_at.clone()
    };

    BrainChunk {
        id: format!("chk-{prefix}-0"),
        doc_id: item.id.clone(),
        doc_title,
        kind: BrainDocKind::Memory,
        namespace,
        source,
        source_path: item.source_ref.clone(),
        section: item.kind.as_str().to_string(),
        chunk_index: 0,
        total_chunks: 1,
        text,
        token_estimate,
        char_start,
        char_end,
        tags: item.tags.clone(),
        created_at,
        content_hash,
    }
}

/// Prepends an Anthropic-style contextual retrieval metadata header to `chunk.text`:
/// `[Doc: <doc_title> | Section: <section> | Source: <source> | Tags: <up to 5 tags>]\n`.
///
/// Empty fields are omitted, tags are deduplicated (case-insensitively, up to 5), and the
/// header is not added again when `chunk.text` already begins with that header.
pub fn contextualize_chunk_text(chunk: &BrainChunk) -> String {
    let mut parts: Vec<String> = Vec::with_capacity(4);

    let title = clean_header_value(&chunk.doc_title);
    if !title.is_empty() {
        parts.push(format!("Doc: {title}"));
    }

    let section = clean_header_value(&chunk.section);
    if !section.is_empty() && section.to_lowercase() != title.to_lowercase() {
        parts.push(format!("Section: {section}"));
    }

    let source = clean_header_value(&chunk.source);
    if !source.is_empty() {
        parts.push(format!("Source: {source}"));
    }

    let mut seen_tags: Vec<String> = Vec::with_capacity(5);
    let mut unique_tags: Vec<String> = Vec::with_capacity(5);
    for raw_tag in &chunk.tags {
        let tag = clean_header_value(raw_tag);
        if tag.is_empty() {
            continue;
        }
        let key = tag.to_lowercase();
        if !seen_tags.contains(&key) {
            seen_tags.push(key);
            unique_tags.push(tag);
            if unique_tags.len() == 5 {
                break;
            }
        }
    }
    if !unique_tags.is_empty() {
        parts.push(format!("Tags: {}", unique_tags.join(", ")));
    }

    let date_anchors = annotate_relative_date_anchors(&chunk.text, &chunk.created_at);
    if !date_anchors.is_empty() {
        let formatted: Vec<String> = date_anchors
            .iter()
            .take(6)
            .map(|(cue, iso)| format!("{cue}={iso}"))
            .collect();
        parts.push(format!("Dates: {}", formatted.join(", ")));
    }

    if parts.is_empty() {
        return chunk.text.clone();
    }

    let header = format!("[{}]", parts.join(" | "));
    let trimmed = chunk.text.trim_start();
    if trimmed
        .strip_prefix(header.as_str())
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('\n') || rest.starts_with("\r\n"))
    {
        return chunk.text.clone();
    }

    format!("{header}\n{}", chunk.text)
}

fn parse_reference_naive_date(reference_timestamp: &str) -> Option<chrono::NaiveDate> {
    let trimmed = reference_timestamp.trim();
    if trimmed.len() < 10 {
        return None;
    }
    chrono::NaiveDate::parse_from_str(&trimmed[..10], "%Y-%m-%d").ok()
}

fn contains_ascii_phrase(haystack_lower: &str, phrase: &str) -> bool {
    let mut start = 0usize;
    while let Some(rel) = haystack_lower[start..].find(phrase) {
        let idx = start + rel;
        let end = idx + phrase.len();
        let left_ok = idx == 0
            || !haystack_lower[..idx]
                .chars()
                .next_back()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        let right_ok = end == haystack_lower.len()
            || !haystack_lower[end..]
                .chars()
                .next()
                .is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
        if left_ok && right_ok {
            return true;
        }
        start = idx + 1;
    }
    false
}

/// Non-destructive bilingual (EN + Thai) relative-time calendar anchor extractor
/// (LongMemEval ICLR 2025 / SAG-Mem 2026).
///
/// Resolves relative temporal expressions against `reference_timestamp` (`YYYY-MM-DD...`)
/// without altering the original wording. Returns deterministic `(cue, iso_date)` pairs.
pub fn annotate_relative_date_anchors(
    text: &str,
    reference_timestamp: &str,
) -> Vec<(String, String)> {
    let Some(base_date) = parse_reference_naive_date(reference_timestamp) else {
        return Vec::new();
    };
    let lower = text.to_ascii_lowercase();
    let mut anchors: Vec<(String, String)> = Vec::new();
    let mut seen: std::collections::HashSet<String> = std::collections::HashSet::new();

    let mut push_anchor = |cue: &str, delta_days: i64| {
        if let Some(d) = base_date.checked_add_signed(chrono::Duration::days(delta_days)) {
            let iso = d.format("%Y-%m-%d").to_string();
            let dedup_key = format!("{cue}={iso}");
            if seen.insert(dedup_key) {
                anchors.push((cue.to_string(), iso));
            }
        }
    };

    // English relative cues
    for (phrase, delta) in [
        ("day before yesterday", -2i64),
        ("day after tomorrow", 2),
        ("today", 0),
        ("yesterday", -1),
        ("tomorrow", 1),
        ("last week", -7),
        ("next week", 7),
        ("last month", -30),
        ("next month", 30),
        ("last year", -365),
        ("next year", 365),
    ] {
        if contains_ascii_phrase(&lower, phrase) {
            push_anchor(phrase, delta);
        }
    }

    // English "N days ago" / "N weeks ago" / "in N days"
    let words: Vec<&str> = lower.split_whitespace().collect();
    for win in words.windows(3) {
        let num_str = win[0].trim_matches(|c: char| !c.is_ascii_digit());
        if let Ok(n) = num_str.parse::<i64>() {
            if (1..=3650).contains(&n) {
                let unit = win[1].trim_matches(|c: char| !c.is_ascii_alphabetic());
                let suffix = win[2].trim_matches(|c: char| !c.is_ascii_alphabetic());
                if suffix == "ago" {
                    if unit == "day" || unit == "days" {
                        push_anchor(&format!("{n}_days_ago"), -n);
                    } else if unit == "week" || unit == "weeks" {
                        push_anchor(&format!("{n}_weeks_ago"), -(n * 7));
                    }
                }
            }
        }
        let lead = win[0].trim_matches(|c: char| !c.is_ascii_alphabetic());
        if lead == "in" {
            let mid = win[1].trim_matches(|c: char| !c.is_ascii_digit());
            let unit = win[2].trim_matches(|c: char| !c.is_ascii_alphabetic());
            if let Ok(n) = mid.parse::<i64>() {
                if (1..=3650).contains(&n) {
                    if unit == "day" || unit == "days" {
                        push_anchor(&format!("in_{n}_days"), n);
                    } else if unit == "week" || unit == "weeks" {
                        push_anchor(&format!("in_{n}_weeks"), n * 7);
                    }
                }
            }
        }
    }

    // Thai relative cues
    for (phrase, delta) in [
        ("เมื่อวานซืน", -2i64),
        ("มะรืนนี้", 2),
        ("มะรืน", 2),
        ("วันนี้", 0),
        ("เมื่อวานนี้", -1),
        ("เมื่อวาน", -1),
        ("พรุ่งนี้", 1),
        ("สัปดาห์ที่แล้ว", -7),
        ("อาทิตย์ที่แล้ว", -7),
        ("สัปดาห์หน้า", 7),
        ("เดือนที่แล้ว", -30),
        ("เดือนหน้า", 30),
        ("ปีที่แล้ว", -365),
        ("ปีหน้า", 365),
    ] {
        if text.contains(phrase) {
            push_anchor(phrase, delta);
        }
    }

    // Thai "<N> วันที่แล้ว" / "<N> วันก่อน" / "<N> สัปดาห์ที่แล้ว"
    for (marker, mult) in [
        ("วันที่แล้ว", 1i64),
        ("วันก่อน", 1),
        ("สัปดาห์ที่แล้ว", 7),
        ("อาทิตย์ที่แล้ว", 7),
    ] {
        let mut search_from = 0usize;
        while let Some(rel) = text[search_from..].find(marker) {
            let pos = search_from + rel;
            let prefix = text[..pos].trim_end();
            let digits: String = prefix
                .chars()
                .rev()
                .take_while(|c| c.is_ascii_digit())
                .collect::<String>()
                .chars()
                .rev()
                .collect();
            if let Ok(n) = digits.parse::<i64>() {
                if (1..=3650).contains(&n) {
                    push_anchor(&format!("{n}_{marker}"), -(n * mult));
                }
            }
            search_from = pos + marker.len();
        }
    }

    // Thai Buddhist Era ("พ.ศ. 2569" / "พ.ศ.2569") -> Gregorian year anchor ("2026")
    let mut be_search = 0usize;
    while let Some(rel) = text[be_search..].find("พ.ศ.") {
        let after = be_search + rel + "พ.ศ.".len();
        let rest = text[after..].trim_start();
        let digits: String = rest.chars().take_while(|c| c.is_ascii_digit()).collect();
        if digits.len() == 4 {
            if let Ok(be_year) = digits.parse::<i32>() {
                if (2400..=2700).contains(&be_year) {
                    let ce_year = be_year - 543;
                    let cue = format!("พ.ศ.{be_year}");
                    let iso = ce_year.to_string();
                    let dedup_key = format!("{cue}={iso}");
                    if seen.insert(dedup_key) {
                        anchors.push((cue, iso));
                    }
                }
            }
        }
        be_search = after;
    }

    anchors
}

/// Returns `text` verbatim, appending a compact `[date_anchors: ...]` footer ONLY when
/// relative temporal cues resolve against `reference_timestamp`.
pub fn append_calendar_anchors_non_destructive(text: &str, reference_timestamp: &str) -> String {
    let anchors = annotate_relative_date_anchors(text, reference_timestamp);
    if anchors.is_empty() {
        return text.to_string();
    }
    let joined: Vec<String> = anchors
        .into_iter()
        .take(6)
        .map(|(cue, iso)| format!("{cue}={iso}"))
        .collect();
    format!("{text}\n[date_anchors: {}]", joined.join(", "))
}

fn clean_header_value(raw: &str) -> String {
    raw.split_whitespace().collect::<Vec<_>>().join(" ")
}

/// Coalesces tiny consecutive chunks (`token_estimate < min_tokens`) from the same `doc_id`
/// and `section` whenever the combined `token_estimate <= max_tokens`.
///
/// Recomputes `chunk_index`, `total_chunks`, `char_end`, `token_estimate`, and `content_hash`
/// cleanly per document so retrieval does not waste top-k slots on orphan fragments.
pub fn merge_small_adjacent_chunks(
    chunks: Vec<BrainChunk>,
    min_tokens: usize,
    max_tokens: usize,
) -> Vec<BrainChunk> {
    if chunks.len() <= 1 || min_tokens == 0 || max_tokens == 0 {
        return chunks;
    }

    let mut merged: Vec<BrainChunk> = Vec::with_capacity(chunks.len());
    for chunk in chunks {
        if let Some(prev) = merged.last_mut() {
            let same_group = prev.doc_id == chunk.doc_id && prev.section == chunk.section;
            let has_small = prev.token_estimate < min_tokens || chunk.token_estimate < min_tokens;
            if same_group && has_small {
                let candidate_text = merge_chunk_texts(prev, &chunk);
                let candidate_tokens = estimate_tokens(&candidate_text);
                if candidate_tokens <= max_tokens {
                    prev.text = candidate_text;
                    prev.token_estimate = candidate_tokens;
                    prev.char_start = prev.char_start.min(chunk.char_start);
                    prev.char_end = prev.char_end.max(chunk.char_end);
                    prev.content_hash = sha256_hex(&prev.text);
                    for tag in chunk.tags {
                        if !prev.tags.contains(&tag) {
                            prev.tags.push(tag);
                        }
                    }
                    continue;
                }
            }
        }

        merged.push(chunk);
    }

    let mut totals_by_doc: HashMap<String, usize> = HashMap::new();
    for chunk in &merged {
        *totals_by_doc.entry(chunk.doc_id.clone()).or_insert(0) += 1;
    }

    let mut index_by_doc: HashMap<String, usize> = HashMap::with_capacity(totals_by_doc.len());
    for chunk in &mut merged {
        let idx = index_by_doc.entry(chunk.doc_id.clone()).or_insert(0);
        chunk.chunk_index = *idx;
        *idx += 1;
        chunk.total_chunks = totals_by_doc.get(&chunk.doc_id).copied().unwrap_or(1);
    }

    merged
}

fn merge_chunk_texts(prev: &BrainChunk, next: &BrainChunk) -> String {
    if prev.text.is_empty() {
        return next.text.clone();
    }
    if next.text.is_empty() {
        return prev.text.clone();
    }

    if next.char_start >= prev.char_start && next.char_start < prev.char_end {
        let overlap_chars = prev.char_end - next.char_start;
        if let Some(byte_end) = nth_char_byte_end(&next.text, overlap_chars) {
            let overlap_prefix = &next.text[..byte_end];
            if prev.text.ends_with(overlap_prefix) {
                let remainder = &next.text[byte_end..];
                return if remainder.is_empty() {
                    prev.text.clone()
                } else {
                    format!("{}{remainder}", prev.text)
                };
            }
        }
    }

    format!("{}\n\n{}", prev.text, next.text)
}

fn nth_char_byte_end(s: &str, n: usize) -> Option<usize> {
    if n == 0 {
        return Some(0);
    }
    s.char_indices()
        .nth(n - 1)
        .map(|(idx, ch)| idx + ch.len_utf8())
}

// ============================================================================
// Finalization, Hashing & UTF-8 / Grapheme Primitives
// ============================================================================

fn finalize_chunks(doc: &BrainDocument, raw_spans: Vec<RawSpan>) -> Vec<BrainChunk> {
    let mut cleaned: Vec<RawSpan> = Vec::with_capacity(raw_spans.len());
    for span in raw_spans {
        if let Some((bs, be)) = trim_byte_span(&doc.content, span.byte_start, span.byte_end) {
            if cleaned.last().is_some_and(|last| {
                last.byte_start == bs && last.byte_end == be && last.prefix == span.prefix
            }) {
                continue;
            }
            cleaned.push(RawSpan {
                byte_start: bs,
                byte_end: be,
                section: span.section,
                prefix: span.prefix,
            });
        }
    }

    if cleaned.is_empty() {
        return Vec::new();
    }

    let offset_index = OffsetIndex::new(&doc.content);
    let doc_prefix = doc_hash_prefix(doc);
    let total_chunks = cleaned.len();
    let namespace = if doc.namespace.trim().is_empty() {
        "default".to_string()
    } else {
        doc.namespace.clone()
    };
    let created_at = if doc.created_at.is_empty() {
        doc.updated_at.clone()
    } else {
        doc.created_at.clone()
    };

    cleaned
        .into_iter()
        .enumerate()
        .map(|(chunk_index, span)| {
            let body = &doc.content[span.byte_start..span.byte_end];
            let text = match span.prefix {
                Some(prefix) => format!("{prefix}{body}"),
                None => body.to_string(),
            };
            let char_start = offset_index.byte_to_char(span.byte_start);
            let char_end = offset_index.byte_to_char(span.byte_end);
            let token_estimate = estimate_tokens(&text);
            let content_hash = sha256_hex(&text);

            BrainChunk {
                id: format!("chk-{doc_prefix}-{chunk_index}"),
                doc_id: doc.id.clone(),
                doc_title: doc.title.clone(),
                kind: doc.kind,
                namespace: namespace.clone(),
                source: doc.source.clone(),
                source_path: doc.source_path.clone(),
                section: span.section,
                chunk_index,
                total_chunks,
                text,
                token_estimate,
                char_start,
                char_end,
                tags: doc.tags.clone(),
                created_at: created_at.clone(),
                content_hash,
            }
        })
        .collect()
}

fn sha256_hex(input: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(input.as_bytes());
    hex::encode(hasher.finalize())
}

fn doc_hash_prefix(doc: &BrainDocument) -> String {
    let seed = if doc.content_hash.trim().is_empty() {
        sha256_hex(&format!("{}\n{}", doc.id, doc.content))
    } else {
        doc.content_hash.trim().to_string()
    };
    hash_prefix(&seed, &doc.id)
}

fn hash_prefix(seed: &str, fallback_id: &str) -> String {
    let prefix: String = seed
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .take(12)
        .map(|c| c.to_ascii_lowercase())
        .collect();
    if prefix.is_empty() {
        sha256_hex(fallback_id).chars().take(12).collect()
    } else {
        prefix
    }
}

#[inline]
fn is_thai_combining_mark(c: char) -> bool {
    // Thai combining vowels (MAI HAN-AKAT, SARA I..PHINTHU), SARA AM (SpacingMark that
    // follows tone marks in words like "น้ำ"), and Thai tone/diacritic marks (U+0E47..=U+0E4E).
    c == '\u{0E31}'
        || ('\u{0E33}'..='\u{0E3A}').contains(&c)
        || ('\u{0E47}'..='\u{0E4E}').contains(&c)
}

#[inline]
fn is_regional_indicator(c: char) -> bool {
    ('\u{1F1E6}'..='\u{1F1FF}').contains(&c)
}

#[inline]
fn is_grapheme_extender(c: char) -> bool {
    is_thai_combining_mark(c)
        || matches!(
            c,
            '\u{0300}'..='\u{036F}'
                | '\u{1AB0}'..='\u{1AFF}'
                | '\u{1DC0}'..='\u{1DFF}'
                | '\u{200D}'
                | '\u{20D0}'..='\u{20FF}'
                | '\u{FE0E}'
                | '\u{FE0F}'
                | '\u{FE20}'..='\u{FE2F}'
                | '\u{1F3FB}'..='\u{1F3FF}'
                | '\u{E0020}'..='\u{E007F}'
        )
}

const MAX_GRAPHEME_SCALARS: usize = 32;

#[inline]
fn floor_char_boundary(s: &str, mut byte_pos: usize) -> usize {
    byte_pos = byte_pos.min(s.len());
    while byte_pos > 0 && !s.is_char_boundary(byte_pos) {
        byte_pos -= 1;
    }
    byte_pos
}

#[inline]
fn ceil_char_boundary(s: &str, mut byte_pos: usize) -> usize {
    byte_pos = byte_pos.min(s.len());
    while byte_pos < s.len() && !s.is_char_boundary(byte_pos) {
        byte_pos += 1;
    }
    byte_pos
}

/// Returns all grapheme-safe split byte offsets in `s`, ending with `s.len()`.
/// Never separates CRLF pairs, Thai combining marks/tone marks/SARA AM, combining
/// diacritics, ZWJ emoji sequences, or Regional Indicator flag pairs from their base
/// character, while capping pathological combining/ZWJ chains at `MAX_GRAPHEME_SCALARS`.
fn grapheme_boundaries(s: &str) -> Vec<usize> {
    let mut bounds = Vec::new();
    let mut prev_ch: Option<char> = None;
    let mut odd_ri = false;
    let mut cluster_scalars = 0usize;

    for (byte_idx, ch) in s.char_indices() {
        let attached = match prev_ch {
            None => false,
            Some('\r') => ch == '\n',
            Some(p) if p.is_control() || p.is_whitespace() || p == '\u{200B}' => false,
            Some(p) => {
                cluster_scalars < MAX_GRAPHEME_SCALARS
                    && ((p == '\u{200D}'
                        && !ch.is_ascii()
                        && !ch.is_whitespace()
                        && !ch.is_control())
                        || is_grapheme_extender(ch)
                        || (odd_ri && is_regional_indicator(ch)))
            }
        };
        if attached {
            cluster_scalars += 1;
        } else {
            bounds.push(byte_idx);
            cluster_scalars = 1;
        }
        odd_ri = is_regional_indicator(ch) && !odd_ri;
        prev_ch = Some(ch);
    }
    bounds.push(s.len());
    bounds
}

fn trim_byte_span(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    if start >= end || end > text.len() {
        return None;
    }
    let start = ceil_char_boundary(text, start);
    let end = floor_char_boundary(text, end);
    if start >= end {
        return None;
    }
    let slice = &text[start..end];
    let lead = slice.find(|c: char| !c.is_whitespace())?;
    let trimmed = &slice[lead..];
    let last_non_ws = trimmed.rfind(|c: char| !c.is_whitespace())?;
    let last_ch = trimmed[last_non_ws..].chars().next()?;
    let new_start = start + lead;
    let new_end = new_start + last_non_ws + last_ch.len_utf8();
    Some((new_start, new_end))
}

fn iter_line_spans(s: &str) -> Vec<LineSpan<'_>> {
    let mut lines = Vec::new();
    let bytes = s.as_bytes();
    let mut start = 0usize;
    let mut i = 0usize;

    while i < bytes.len() {
        if bytes[i] == b'\n' {
            let content_end = if i > start && bytes[i - 1] == b'\r' {
                i - 1
            } else {
                i
            };
            lines.push(LineSpan {
                start,
                content_end,
                text: &s[start..content_end],
            });
            start = i + 1;
        }
        i += 1;
    }

    if start < bytes.len() {
        let content_end = if bytes[bytes.len() - 1] == b'\r' {
            bytes.len() - 1
        } else {
            bytes.len()
        };
        lines.push(LineSpan {
            start,
            content_end,
            text: &s[start..content_end],
        });
    }

    lines
}

/// Finds a grapheme-safe byte offset `ov_start` in `[chunk_start..=chunk_end]` (when
/// `allow_full` is `true`) or `(chunk_start..=chunk_end]` (when `allow_full` is `false`)
/// such that `estimate_tokens(&text[ov_start..chunk_end]) <= overlap_tokens`.
fn find_overlap_start(
    text: &str,
    chunk_start: usize,
    chunk_end: usize,
    overlap_tokens: usize,
    allow_full: bool,
) -> usize {
    if overlap_tokens == 0 || chunk_end <= chunk_start {
        return chunk_end;
    }

    let slice = &text[chunk_start..chunk_end];
    if allow_full && estimate_tokens(slice) <= overlap_tokens {
        return match slice.find(|c: char| !c.is_whitespace()) {
            Some(non_ws) => chunk_start + non_ws,
            None => chunk_end,
        };
    }

    let bounds = grapheme_boundaries(slice);
    if bounds.len() <= 2 {
        return chunk_end;
    }

    // Binary search for the smallest index >= 1 whose suffix fits in overlap_tokens.
    let mut lo = 1usize;
    let mut hi = bounds.len() - 1;
    while lo < hi {
        let mid = lo + (hi - lo) / 2;
        if estimate_tokens(&slice[bounds[mid]..]) <= overlap_tokens {
            hi = mid;
        } else {
            lo = mid + 1;
        }
    }

    let mut rel_start = bounds[lo];
    if rel_start >= slice.len() {
        return chunk_end;
    }

    // Avoid starting an overlap mid-ASCII-word when a whitespace boundary follows.
    let prev_char = slice[..rel_start].chars().next_back();
    let curr_char = slice[rel_start..].chars().next();
    let mid_ascii_word = prev_char.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_')
        && curr_char.is_some_and(|c| c.is_ascii_alphanumeric() || c == '_');
    if mid_ascii_word {
        if let Some(ws_rel) = slice[rel_start..].find(char::is_whitespace) {
            let after_ws = rel_start + ws_rel;
            if let Some(non_ws) = slice[after_ws..].find(|c: char| !c.is_whitespace()) {
                let candidate = after_ws + non_ws;
                if candidate < slice.len() {
                    rel_start = candidate;
                }
            }
        }
    } else if let Some(non_ws) = slice[rel_start..].find(|c: char| !c.is_whitespace()) {
        rel_start += non_ws;
    } else {
        return chunk_end;
    }

    if rel_start == 0 || rel_start >= slice.len() {
        chunk_end
    } else {
        chunk_start + rel_start
    }
}

fn choose_natural_cut(slice: &str, cur_byte: usize, max_byte: usize) -> usize {
    let window = &slice[cur_byte..max_byte];
    let min_rel = window.len() / 2;

    if let Some(pos) = window.rfind("\r\n\r\n").filter(|&p| p >= min_rel) {
        return cur_byte + pos;
    }
    if let Some(pos) = window.rfind("\n\n").filter(|&p| p >= min_rel) {
        return cur_byte + pos;
    }
    if let Some(pos) = window.rfind('\n').filter(|&p| p >= min_rel) {
        let cut = if pos > 0 && window.as_bytes()[pos - 1] == b'\r' {
            pos - 1
        } else {
            pos
        };
        return cur_byte + cut;
    }
    for (idx, ch) in window.char_indices().rev() {
        if idx < min_rel {
            break;
        }
        if matches!(ch, '.' | '!' | '?' | '。') {
            let after = idx + ch.len_utf8();
            if after == window.len() || window[after..].starts_with(char::is_whitespace) {
                return cur_byte + after;
            }
        }
    }
    for (idx, ch) in window.char_indices().rev() {
        if idx < min_rel {
            break;
        }
        if ch.is_whitespace() {
            return cur_byte + idx;
        }
        if ch == '\u{200B}' {
            return cur_byte + idx + ch.len_utf8();
        }
    }

    max_byte
}

/// Splits `content[start..end]` into UTF-8 & grapheme-safe spans within `max_tokens`,
/// carrying up to `overlap_tokens` between consecutive spans.
fn split_oversized_span(
    content: &str,
    start: usize,
    end: usize,
    max_tokens: usize,
    overlap_tokens: usize,
) -> Vec<(usize, usize)> {
    let Some((start, end)) = trim_byte_span(content, start, end) else {
        return Vec::new();
    };
    let slice = &content[start..end];
    if estimate_tokens(slice) <= max_tokens {
        return vec![(start, end)];
    }

    let bounds = grapheme_boundaries(slice);
    let mut out = Vec::new();
    let mut cur_idx = 0usize;

    while cur_idx + 1 < bounds.len() {
        let mut trimmed_idx = cur_idx;
        while trimmed_idx + 1 < bounds.len()
            && slice[bounds[trimmed_idx]..bounds[trimmed_idx + 1]]
                .chars()
                .all(char::is_whitespace)
        {
            trimmed_idx += 1;
        }
        if trimmed_idx + 1 >= bounds.len() {
            break;
        }
        cur_idx = trimmed_idx;
        let cur_byte = bounds[cur_idx];

        // Exponential + binary search for the farthest grapheme boundary fitting `max_tokens`.
        // Avoids scanning the entire remaining tail on every iteration (no O(N^2) on huge spans).
        let mut step = 1usize;
        while cur_idx.saturating_add(step) < bounds.len()
            && estimate_tokens(&slice[cur_byte..bounds[cur_idx + step]]) <= max_tokens
        {
            step = step.saturating_mul(2);
        }
        let max_idx = if cur_idx.saturating_add(step) >= bounds.len()
            && estimate_tokens(&slice[cur_byte..]) <= max_tokens
        {
            bounds.len() - 1
        } else {
            let mut lo = cur_idx.saturating_add(step / 2).min(bounds.len() - 1);
            let mut hi = cur_idx.saturating_add(step).min(bounds.len() - 1);
            while lo < hi {
                let mid = lo + (hi - lo).div_ceil(2);
                if estimate_tokens(&slice[cur_byte..bounds[mid]]) <= max_tokens {
                    lo = mid;
                } else {
                    hi = mid - 1;
                }
            }
            lo.max(cur_idx + 1)
        };
        let max_byte = bounds[max_idx];

        let cut_byte = if max_idx + 1 == bounds.len() {
            max_byte
        } else {
            choose_natural_cut(slice, cur_byte, max_byte)
        };
        let cut_idx = bounds
            .partition_point(|&b| b <= cut_byte)
            .saturating_sub(1)
            .max(cur_idx + 1);
        let final_cut_byte = bounds[cut_idx];

        let emitted = trim_byte_span(content, start + cur_byte, start + final_cut_byte);
        if let Some(span) = emitted {
            out.push(span);
        }

        if cut_idx + 1 >= bounds.len() {
            break;
        }

        if let Some((es, ee)) = emitted.filter(|_| overlap_tokens > 0) {
            let ov_abs = find_overlap_start(content, es, ee, overlap_tokens, false);
            if ov_abs > start + cur_byte && ov_abs < start + final_cut_byte {
                let ov_rel = ov_abs - start;
                let ov_idx = bounds.partition_point(|&b| b < ov_rel);
                if ov_idx > cur_idx && ov_idx < cut_idx {
                    cur_idx = ov_idx;
                    continue;
                }
            }
        }

        cur_idx = cut_idx;
    }

    out
}

fn truncate_chars(s: &str, max_chars: usize) -> String {
    let mut chars = s.chars();
    let taken: String = chars.by_ref().take(max_chars).collect();
    if chars.next().is_some() {
        format!("{taken}...")
    } else {
        taken
    }
}

// ============================================================================
// Strategy 1: Markdown / Obsidian Notes
// ============================================================================

enum MdBlockKind {
    Prose,
    Fenced,
    Table {
        header_start: usize,
        header_end: usize,
        row_spans: Vec<(usize, usize)>,
    },
}

struct MdTableRef<'a> {
    header_start: usize,
    header_end: usize,
    row_spans: &'a [(usize, usize)],
}

struct MdBlock {
    byte_start: usize,
    byte_end: usize,
    kind: MdBlockKind,
}

impl MdBlock {
    fn is_atomic(&self) -> bool {
        !matches!(self.kind, MdBlockKind::Prose)
    }

    fn as_nonempty_table(&self) -> Option<MdTableRef<'_>> {
        match &self.kind {
            MdBlockKind::Table {
                header_start,
                header_end,
                row_spans,
            } if !row_spans.is_empty() => Some(MdTableRef {
                header_start: *header_start,
                header_end: *header_end,
                row_spans,
            }),
            _ => None,
        }
    }
}

struct MdSection {
    section: String,
    heading_level: usize,
    has_body: bool,
    blocks: Vec<MdBlock>,
}

fn split_gfm_cells(line: &str) -> Option<Vec<&str>> {
    let trimmed = line.trim();
    if !trimmed.contains('|') {
        return None;
    }
    let mut s = trimmed.strip_prefix('|').unwrap_or(trimmed);
    if let Some(before) = s.strip_suffix('|') {
        let trailing_bs = before.bytes().rev().take_while(|&b| b == b'\\').count();
        if (trailing_bs & 1) == 0 {
            s = before;
        }
    }

    let mut cells = Vec::new();
    let mut start = 0usize;
    let bytes = s.as_bytes();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i] == b'\\'
            && i + 1 < bytes.len()
            && matches!(bytes[i + 1], b'|' | b'\\')
        {
            i += 2;
            continue;
        }
        if bytes[i] == b'|' {
            cells.push(&s[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    cells.push(&s[start..]);
    Some(cells)
}

fn is_gfm_separator_cell(cell: &str) -> bool {
    let t = cell.trim();
    if t.is_empty() {
        return false;
    }
    let inner = t.strip_prefix(':').unwrap_or(t);
    let inner = inner.strip_suffix(':').unwrap_or(inner);
    !inner.is_empty() && inner.bytes().all(|b| b == b'-')
}

fn is_gfm_table_start(header: &str, separator: &str) -> bool {
    if header.trim().is_empty()
        || separator.trim().is_empty()
        || !separator.contains('-')
        || !separator
            .chars()
            .all(|c| matches!(c, '|' | '-' | ':') || c.is_whitespace())
    {
        return false;
    }
    let Some(sep_cells) = split_gfm_cells(separator) else {
        return false;
    };
    if sep_cells.is_empty() || !sep_cells.iter().copied().all(is_gfm_separator_cell) {
        return false;
    }
    let Some(hdr_cells) = split_gfm_cells(header) else {
        return false;
    };
    hdr_cells.len() == sep_cells.len() && hdr_cells.iter().any(|c| !c.trim().is_empty())
}

fn is_gfm_table_body_row(line: &str) -> bool {
    let trimmed = line.trim();
    !trimmed.is_empty()
        && trimmed.contains('|')
        && detect_fence_open(line).is_none()
        && parse_md_heading(line).is_none()
}

fn detect_fence_open(line: &str) -> Option<(char, usize)> {
    let trimmed = line.trim_start();
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&c| c == first).count();
    if count >= 3 {
        let rest = &trimmed[count..];
        if first == '`' && rest.contains('`') {
            return None;
        }
        Some((first, count))
    } else {
        None
    }
}

fn is_fence_close(line: &str, fence_char: char, fence_len: usize) -> bool {
    let trimmed = line.trim_start();
    let count = trimmed.chars().take_while(|&c| c == fence_char).count();
    count >= fence_len && trimmed[count..].trim().is_empty()
}

fn parse_md_heading(line: &str) -> Option<(usize, String)> {
    let trimmed = line.trim_start();
    let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
    if !(1..=3).contains(&hashes) {
        return None;
    }
    let rest = &trimmed[hashes..];
    // Require whitespace after hashes so Obsidian inline `#tag` is not treated as a heading.
    if !rest.is_empty() && !rest.starts_with(char::is_whitespace) {
        return None;
    }
    let title = rest.trim().trim_end_matches('#').trim();
    if title.is_empty() {
        return None;
    }
    Some((hashes, title.to_string()))
}

fn breadcrumb_from_stack(stack: &[(usize, String)]) -> String {
    stack
        .iter()
        .map(|(_, title)| title.as_str())
        .collect::<Vec<_>>()
        .join(" > ")
}

fn flush_md_prose(prose: &mut Option<(usize, usize)>, sec: &mut MdSection) {
    if let Some((bs, be)) = prose.take() {
        sec.blocks.push(MdBlock {
            byte_start: bs,
            byte_end: be,
            kind: MdBlockKind::Prose,
        });
    }
}

fn chunk_markdown(content: &str, max_tokens: usize, overlap_tokens: usize) -> Vec<RawSpan> {
    let lines = iter_line_spans(content);
    let mut heading_stack: Vec<(usize, String)> = Vec::new();
    let mut sections: Vec<MdSection> = Vec::new();
    let mut current = MdSection {
        section: String::new(),
        heading_level: 0,
        has_body: false,
        blocks: Vec::new(),
    };

    let mut open_prose: Option<(usize, usize)> = None;
    let mut open_fence: Option<(char, usize, usize, usize)> = None; // (char, len, start, end)

    let mut i = 0usize;
    while i < lines.len() {
        let line = lines[i];

        if let Some((fc, fl, f_start, ref mut f_end)) = open_fence {
            *f_end = line.content_end;
            if is_fence_close(line.text, fc, fl) {
                current.has_body = true;
                current.blocks.push(MdBlock {
                    byte_start: f_start,
                    byte_end: *f_end,
                    kind: MdBlockKind::Fenced,
                });
                open_fence = None;
            }
            i += 1;
            continue;
        }

        if let Some((fc, fl)) = detect_fence_open(line.text) {
            flush_md_prose(&mut open_prose, &mut current);
            open_fence = Some((fc, fl, line.start, line.content_end));
            i += 1;
            continue;
        }

        if let Some((level, title)) = parse_md_heading(line.text) {
            flush_md_prose(&mut open_prose, &mut current);
            while heading_stack
                .last()
                .is_some_and(|&(existing_level, _)| existing_level >= level)
            {
                heading_stack.pop();
            }
            heading_stack.push((level, title));
            let breadcrumb = breadcrumb_from_stack(&heading_stack);

            // Merge an empty parent heading (e.g. `# Title` immediately followed by `## Sub`)
            // into its first child section so we avoid orphan heading-only chunks.
            let merge_into_child =
                !current.has_body && current.heading_level > 0 && level > current.heading_level;

            if merge_into_child {
                current.section = breadcrumb;
                current.heading_level = level;
                current.blocks.push(MdBlock {
                    byte_start: line.start,
                    byte_end: line.content_end,
                    kind: MdBlockKind::Prose,
                });
            } else {
                if !current.blocks.is_empty() {
                    sections.push(current);
                }
                current = MdSection {
                    section: breadcrumb,
                    heading_level: level,
                    has_body: false,
                    blocks: vec![MdBlock {
                        byte_start: line.start,
                        byte_end: line.content_end,
                        kind: MdBlockKind::Prose,
                    }],
                };
            }
            i += 1;
            continue;
        }

        if line.text.trim().is_empty() {
            flush_md_prose(&mut open_prose, &mut current);
            i += 1;
            continue;
        }

        if i + 1 < lines.len() && is_gfm_table_start(line.text, lines[i + 1].text) {
            flush_md_prose(&mut open_prose, &mut current);
            let header_start = line.start;
            let header_end = lines[i + 1].content_end;
            let mut table_end = header_end;
            let mut row_spans = Vec::new();
            let mut j = i + 2;
            while j < lines.len() && is_gfm_table_body_row(lines[j].text) {
                row_spans.push((lines[j].start, lines[j].content_end));
                table_end = lines[j].content_end;
                j += 1;
            }
            current.has_body = true;
            current.blocks.push(MdBlock {
                byte_start: header_start,
                byte_end: table_end,
                kind: MdBlockKind::Table {
                    header_start,
                    header_end,
                    row_spans,
                },
            });
            i = j;
            continue;
        }

        current.has_body = true;
        match open_prose {
            Some((_, ref mut end)) => *end = line.content_end,
            None => open_prose = Some((line.start, line.content_end)),
        }
        i += 1;
    }

    if let Some((_, _, f_start, f_end)) = open_fence {
        current.has_body = true;
        current.blocks.push(MdBlock {
            byte_start: f_start,
            byte_end: f_end,
            kind: MdBlockKind::Fenced,
        });
    }
    flush_md_prose(&mut open_prose, &mut current);
    if !current.blocks.is_empty() {
        sections.push(current);
    }

    let mut out = Vec::new();
    for sec in &sections {
        pack_md_section(content, sec, max_tokens, overlap_tokens, &mut out);
    }
    out
}

/// Splits an oversized GFM pipe table strictly between rows, repeating the 2-line
/// `header + separator` at the top of every continuation chunk when the header fits
/// within `max_tokens`. Falls back to grapheme-safe splitting when the header itself
/// or an individual row exceeds `max_tokens`, guaranteeing bounded chunks and termination.
fn emit_oversized_md_table(
    content: &str,
    section: &str,
    pending_before: Option<(usize, usize)>,
    table: MdTableRef<'_>,
    max_tokens: usize,
    out: &mut Vec<RawSpan>,
) -> Option<(usize, usize, bool)> {
    let table_end = table
        .row_spans
        .last()
        .map_or(table.header_end, |&(_, e)| e);
    let header_slice = content[table.header_start..table.header_end].trim();
    let nl = if header_slice.contains("\r\n") {
        "\r\n"
    } else {
        "\n"
    };
    let header_prefix = format!("{header_slice}{nl}");
    let header_tokens = estimate_tokens(&header_prefix);

    // Pathological table whose header + separator alone meets or exceeds `max_tokens`:
    // never repeat an oversized header across continuation chunks.
    if header_tokens >= max_tokens {
        let mut last_emitted = pending_before.map(|(ps, pe)| {
            out.push(RawSpan::plain(ps, pe, section.to_string()));
            (ps, pe, false)
        });
        for (s, e) in split_oversized_span(content, table.header_start, table_end, max_tokens, 0) {
            out.push(RawSpan::plain(s, e, section.to_string()));
            last_emitted = Some((s, e, true));
        }
        return last_emitted;
    }

    let first_row_end = table.row_spans[0].1;
    let (mut row_idx, mut last_emitted) = if let Some((ps, _)) = pending_before
        .filter(|&(ps, _)| estimate_tokens(&content[ps..first_row_end]) <= max_tokens)
    {
        let mut first_end = first_row_end;
        let mut next_idx = 1usize;
        while next_idx < table.row_spans.len() {
            let cand_end = table.row_spans[next_idx].1;
            if estimate_tokens(&content[ps..cand_end]) <= max_tokens {
                first_end = cand_end;
                next_idx += 1;
            } else {
                break;
            }
        }
        out.push(RawSpan::plain(ps, first_end, section.to_string()));
        (next_idx, Some((ps, first_end, true)))
    } else if estimate_tokens(&content[table.header_start..first_row_end]) <= max_tokens {
        if let Some((ps, pe)) = pending_before {
            out.push(RawSpan::plain(ps, pe, section.to_string()));
        }
        let mut first_end = first_row_end;
        let mut next_idx = 1usize;
        while next_idx < table.row_spans.len() {
            let cand_end = table.row_spans[next_idx].1;
            if estimate_tokens(&content[table.header_start..cand_end]) <= max_tokens {
                first_end = cand_end;
                next_idx += 1;
            } else {
                break;
            }
        }
        out.push(RawSpan::plain(
            table.header_start,
            first_end,
            section.to_string(),
        ));
        (next_idx, Some((table.header_start, first_end, true)))
    } else {
        // Header fits in `max_tokens`, but `header + row 0` exceeds `max_tokens`.
        // Emit header (merged with `pending_before` if it fits) and handle row 0 below.
        let header_chunk_start = match pending_before {
            Some((ps, _)) if estimate_tokens(&content[ps..table.header_end]) <= max_tokens => ps,
            Some((ps, pe)) => {
                out.push(RawSpan::plain(ps, pe, section.to_string()));
                table.header_start
            }
            None => table.header_start,
        };
        out.push(RawSpan::plain(
            header_chunk_start,
            table.header_end,
            section.to_string(),
        ));
        (0usize, Some((header_chunk_start, table.header_end, true)))
    };

    if row_idx >= table.row_spans.len() {
        return last_emitted;
    }

    let mut scratch = String::with_capacity(header_prefix.len() + 256);
    scratch.push_str(&header_prefix);

    while row_idx < table.row_spans.len() {
        let (batch_start, first_end) = table.row_spans[row_idx];
        let row_tokens = estimate_tokens(&content[batch_start..first_end]);

        // Single body row exceeds `max_tokens`: split cleanly without header amplification.
        if row_tokens > max_tokens {
            for (s, e) in split_oversized_span(content, batch_start, first_end, max_tokens, 0) {
                out.push(RawSpan::plain(s, e, section.to_string()));
                last_emitted = Some((s, e, true));
            }
            row_idx += 1;
            continue;
        }

        scratch.truncate(header_prefix.len());
        scratch.push_str(&content[batch_start..first_end]);

        if estimate_tokens(&scratch) <= max_tokens {
            let mut batch_end = first_end;
            row_idx += 1;
            while row_idx < table.row_spans.len() {
                let cand_end = table.row_spans[row_idx].1;
                scratch.truncate(header_prefix.len());
                scratch.push_str(&content[batch_start..cand_end]);
                if estimate_tokens(&scratch) <= max_tokens {
                    batch_end = cand_end;
                    row_idx += 1;
                } else {
                    break;
                }
            }
            out.push(RawSpan {
                byte_start: batch_start,
                byte_end: batch_end,
                section: section.to_string(),
                prefix: Some(header_prefix.clone()),
            });
            last_emitted = Some((batch_start, batch_end, true));
        } else {
            // Row fits on its own, but `header_prefix + row` exceeds `max_tokens`.
            // Pack rows without repeating the header so every chunk stays within `max_tokens`.
            let mut batch_end = first_end;
            row_idx += 1;
            while row_idx < table.row_spans.len() {
                let cand_end = table.row_spans[row_idx].1;
                if estimate_tokens(&content[batch_start..cand_end]) <= max_tokens {
                    batch_end = cand_end;
                    row_idx += 1;
                } else {
                    break;
                }
            }
            out.push(RawSpan::plain(batch_start, batch_end, section.to_string()));
            last_emitted = Some((batch_start, batch_end, true));
        }
    }

    last_emitted
}

fn pack_md_section(
    content: &str,
    sec: &MdSection,
    max_tokens: usize,
    overlap_tokens: usize,
    out: &mut Vec<RawSpan>,
) {
    let mut cur_start: Option<usize> = None;
    let mut cur_end = 0usize;
    let mut cur_ends_with_atomic = false;
    let mut prev_emitted: Option<(usize, usize, bool)> = None;

    for block in &sec.blocks {
        let Some((b_start, b_end)) = trim_byte_span(content, block.byte_start, block.byte_end)
        else {
            continue;
        };
        let block_is_atomic = block.is_atomic();

        if let Some(cs) = cur_start {
            if estimate_tokens(&content[cs..b_end]) <= max_tokens {
                cur_end = b_end;
                cur_ends_with_atomic = block_is_atomic;
                continue;
            }
            if let Some(table) = block
                .as_nonempty_table()
                .filter(|_| estimate_tokens(&content[b_start..b_end]) > max_tokens)
            {
                prev_emitted = emit_oversized_md_table(
                    content,
                    &sec.section,
                    Some((cs, cur_end)),
                    table,
                    max_tokens,
                    out,
                );
                cur_start = None;
                cur_ends_with_atomic = false;
                continue;
            }
            out.push(RawSpan::plain(cs, cur_end, sec.section.clone()));
            prev_emitted = Some((cs, cur_end, cur_ends_with_atomic));
            cur_start = None;
            cur_ends_with_atomic = false;
        }

        let block_tokens = estimate_tokens(&content[b_start..b_end]);
        if block_tokens <= max_tokens {
            let mut next_start = b_start;
            if let Some((ps, pe, _)) = prev_emitted
                .filter(|&(_, _, pa)| overlap_tokens > 0 && !block_is_atomic && !pa)
            {
                let room = max_tokens.saturating_sub(block_tokens);
                let eff_ov = overlap_tokens.min(room);
                if eff_ov > 0 {
                    let ov = find_overlap_start(content, ps, pe, eff_ov, true);
                    if ov < pe && estimate_tokens(&content[ov..b_end]) <= max_tokens {
                        next_start = ov;
                    }
                }
            }
            cur_start = Some(next_start);
            cur_end = b_end;
            cur_ends_with_atomic = block_is_atomic;
        } else if let Some(table) = block.as_nonempty_table() {
            prev_emitted = emit_oversized_md_table(
                content,
                &sec.section,
                None,
                table,
                max_tokens,
                out,
            );
        } else {
            let mut split_start = b_start;
            if let Some((ps, pe, _)) = prev_emitted
                .filter(|&(_, _, pa)| overlap_tokens > 0 && !block_is_atomic && !pa)
            {
                let ov = find_overlap_start(content, ps, pe, overlap_tokens, true);
                if ov < pe {
                    split_start = ov;
                }
            }
            let pieces =
                split_oversized_span(content, split_start, b_end, max_tokens, overlap_tokens);
            let mut emitted_any = false;
            for (s, e) in pieces {
                if e <= b_start {
                    continue;
                }
                out.push(RawSpan::plain(s, e, sec.section.clone()));
                prev_emitted = Some((s, e, block_is_atomic));
                emitted_any = true;
            }
            if !emitted_any {
                for (s, e) in
                    split_oversized_span(content, b_start, b_end, max_tokens, overlap_tokens)
                {
                    out.push(RawSpan::plain(s, e, sec.section.clone()));
                    prev_emitted = Some((s, e, block_is_atomic));
                }
            }
        }
    }

    if let Some(cs) = cur_start {
        out.push(RawSpan::plain(cs, cur_end, sec.section.clone()));
    }
}

// ============================================================================
// Strategy 2: Code Files (Rust / Python / JS / TS / Go)
// ============================================================================

struct CodeBlock {
    byte_start: usize,
    byte_end: usize,
    header: String,
}

fn is_top_level_code_boundary(line: &str) -> bool {
    if line.is_empty() || line.starts_with(char::is_whitespace) {
        return false;
    }

    const PREFIXES: &[&str] = &[
        // Rust
        "fn ",
        "pub fn ",
        "pub(crate) fn ",
        "pub(super) fn ",
        "pub(self) fn ",
        "async fn ",
        "pub async fn ",
        "pub(crate) async fn ",
        "unsafe fn ",
        "pub unsafe fn ",
        "const fn ",
        "pub const fn ",
        "extern ",
        "pub extern ",
        "struct ",
        "pub struct ",
        "pub(crate) struct ",
        "pub(super) struct ",
        "enum ",
        "pub enum ",
        "pub(crate) enum ",
        "trait ",
        "pub trait ",
        "pub(crate) trait ",
        "unsafe trait ",
        "pub unsafe trait ",
        "impl ",
        "impl<",
        "unsafe impl ",
        "unsafe impl<",
        "mod ",
        "pub mod ",
        "pub(crate) mod ",
        "macro_rules!",
        // Python / JS / TS / Go
        "def ",
        "async def ",
        "class ",
        "abstract class ",
        "export class ",
        "export default class ",
        "export abstract class ",
        "function ",
        "async function ",
        "export function ",
        "export async function ",
        "export default function ",
        "export default async function ",
        "interface ",
        "export interface ",
        "func ",
        "type ",
        "pub type ",
        "export type ",
    ];

    if PREFIXES.iter().any(|p| line.starts_with(p)) {
        return true;
    }

    (line.starts_with("const ") || line.starts_with("export const ")) && line.contains("=>")
}

fn is_doc_or_attr_line(line: &str) -> bool {
    let trimmed = line.trim();
    if trimmed.is_empty() {
        return false;
    }
    (!line.starts_with(char::is_whitespace)
        && (line.starts_with("///")
            || line.starts_with("//")
            || line.starts_with("#[")
            || line.starts_with('@')
            || line.starts_with("/**")))
        || trimmed.starts_with('*')
        || trimmed.starts_with("*/")
}

fn extract_code_header(line: &str) -> String {
    let cleaned = line
        .trim()
        .trim_end_matches('{')
        .trim_end_matches(':')
        .trim();
    truncate_chars(cleaned, 120)
}

fn parse_code_blocks(content: &str) -> Vec<CodeBlock> {
    let lines = iter_line_spans(content);
    if lines.is_empty() {
        return Vec::new();
    }

    // Identify `(start_line_idx, header)` for each top-level item.
    let mut boundaries: Vec<(usize, String)> = Vec::new();
    let mut in_block_comment = false;
    let mut in_triple_double = false;
    let mut in_triple_single = false;

    for (idx, line) in lines.iter().enumerate() {
        let text = line.text;
        let in_multiline = in_block_comment || in_triple_double || in_triple_single;

        if !in_multiline && is_top_level_code_boundary(text) {
            // Pull contiguous preceding doc comments, attributes, or decorators into this item.
            let min_idx = boundaries.last().map_or(0, |&(prev, _)| prev + 1);
            let mut attach = idx;
            while attach > min_idx && is_doc_or_attr_line(lines[attach - 1].text) {
                attach -= 1;
            }
            boundaries.push((attach, extract_code_header(text)));
        }

        // Update block-comment and Python triple-quote state.
        if in_block_comment {
            if text.contains("*/") {
                in_block_comment = false;
            }
        } else if text
            .find("/*")
            .is_some_and(|open_pos| !text[open_pos + 2..].contains("*/"))
        {
            in_block_comment = true;
        }
        if !in_block_comment {
            if text.matches("\"\"\"").count() % 2 == 1 {
                in_triple_double = !in_triple_double;
            }
            if text.matches("'''").count() % 2 == 1 {
                in_triple_single = !in_triple_single;
            }
        }
    }

    if boundaries.is_empty() {
        return vec![CodeBlock {
            byte_start: 0,
            byte_end: content.len(),
            header: String::new(),
        }];
    }

    let mut blocks = Vec::with_capacity(boundaries.len() + 1);
    if boundaries[0].0 > 0 {
        let end_line = boundaries[0].0 - 1;
        blocks.push(CodeBlock {
            byte_start: lines[0].start,
            byte_end: lines[end_line].content_end,
            header: String::new(),
        });
    }

    for (i, (start_line, header)) in boundaries.iter().enumerate() {
        let start_line = *start_line;
        let end_line = if i + 1 < boundaries.len() {
            boundaries[i + 1].0 - 1
        } else {
            lines.len() - 1
        };
        if start_line <= end_line {
            blocks.push(CodeBlock {
                byte_start: lines[start_line].start,
                byte_end: lines[end_line].content_end,
                header: header.clone(),
            });
        }
    }

    blocks
}

fn format_code_headers(headers: &[&str]) -> String {
    let non_empty: Vec<&str> = headers.iter().copied().filter(|h| !h.is_empty()).collect();
    if non_empty.is_empty() {
        return String::new();
    }
    if non_empty.len() == 1 {
        return non_empty[0].to_string();
    }
    truncate_chars(&non_empty.join(" | "), 140)
}

const MAX_IMPORT_SCAN_LINES: usize = 120;
const MAX_CODE_CHUNK_IMPORT_TAGS: usize = 4;

/// Scans the top lines of a Rust, Python, JS/TS, or Go source file and extracts
/// up to `max_imports` compact, deduplicated module/crate names in encounter order.
pub fn extract_code_import_summary(code: &str, max_imports: usize) -> Vec<String> {
    if max_imports == 0 || code.trim().is_empty() {
        return Vec::new();
    }

    let mut out: Vec<String> = Vec::with_capacity(max_imports.min(16));
    let mut seen: Vec<String> = Vec::with_capacity(max_imports.min(16));
    let mut in_block_comment = false;
    let mut in_triple_double = false;
    let mut in_triple_single = false;
    let mut in_go_import_block = false;
    let mut in_js_import = false;

    for line in code.lines().take(MAX_IMPORT_SCAN_LINES) {
        let trimmed = line.trim();

        if in_block_comment {
            if trimmed.contains("*/") {
                in_block_comment = false;
            }
            continue;
        }
        if in_triple_double {
            if trimmed.matches("\"\"\"").count() % 2 == 1 {
                in_triple_double = false;
            }
            continue;
        }
        if in_triple_single {
            if trimmed.matches("'''").count() % 2 == 1 {
                in_triple_single = false;
            }
            continue;
        }

        if trimmed.is_empty() || trimmed.starts_with("//") || trimmed.starts_with('#') {
            continue;
        }

        if let Some(after_open) = trimmed.strip_prefix("/*") {
            if !after_open.contains("*/") {
                in_block_comment = true;
            }
            continue;
        }
        if trimmed.starts_with("\"\"\"") {
            if trimmed.matches("\"\"\"").count() % 2 == 1 {
                in_triple_double = true;
            }
            continue;
        }
        if trimmed.starts_with("'''") {
            if trimmed.matches("'''").count() % 2 == 1 {
                in_triple_single = true;
            }
            continue;
        }

        if in_go_import_block {
            let without_comment = strip_line_comment(trimmed, "//");
            let before_close = match without_comment.find(')') {
                Some(idx) => {
                    in_go_import_block = false;
                    &without_comment[..idx]
                }
                None => without_comment,
            };
            if extract_quoted_literal(before_close)
                .and_then(normalize_go_import_path)
                .is_some_and(|m| push_unique_import(&mut out, &mut seen, &m, max_imports))
            {
                return out;
            }
            continue;
        }

        if in_js_import {
            let without_comment = strip_line_comment(trimmed, "//");
            if let Some(spec) = extract_js_from_specifier(without_comment) {
                in_js_import = false;
                if normalize_js_import_specifier(spec)
                    .is_some_and(|m| push_unique_import(&mut out, &mut seen, &m, max_imports))
                {
                    return out;
                }
            } else if without_comment.contains(';') {
                in_js_import = false;
            }
            continue;
        }

        // Rust: `[pub[(...)]] use ...;` or `[pub[(...)]] extern crate ...;`
        let rust_body = strip_rust_visibility(trimmed);
        if let Some(use_rest) = rust_body.strip_prefix("use ") {
            let stmt = strip_line_comment(use_rest, "//").trim();
            if stmt.ends_with(';')
                || stmt.ends_with('{')
                || stmt.contains("::")
                || stmt.contains(" as ")
            {
                for module in parse_rust_use_modules(stmt) {
                    if push_unique_import(&mut out, &mut seen, &module, max_imports) {
                        return out;
                    }
                }
                continue;
            }
        } else if let Some(crate_rest) = rust_body.strip_prefix("extern crate ") {
            let stmt = strip_line_comment(crate_rest, "//").trim();
            if extract_rust_ident(stmt)
                .is_some_and(|name| push_unique_import(&mut out, &mut seen, name, max_imports))
            {
                return out;
            }
            continue;
        }

        // Python: `from <module> import ...`
        if let Some(from_rest) = trimmed.strip_prefix("from ") {
            let stmt = strip_line_comment(from_rest, "#").trim();
            if let Some((mod_part, imp_part)) = split_python_from_import(stmt) {
                for module in parse_python_from_modules(mod_part, imp_part) {
                    if push_unique_import(&mut out, &mut seen, &module, max_imports) {
                        return out;
                    }
                }
                continue;
            }
        }

        // Go / JS/TS / Python: `import ...`
        if let Some(after_import) = strip_import_keyword(trimmed) {
            let no_slash_comment = strip_line_comment(after_import, "//").trim();

            // Go grouped import: `import (` or `import ("fmt")`
            if let Some(after_paren) = no_slash_comment.strip_prefix('(') {
                let slice = match after_paren.find(')') {
                    Some(close_idx) => &after_paren[..close_idx],
                    None => {
                        in_go_import_block = true;
                        after_paren
                    }
                };
                if extract_quoted_literal(slice)
                    .and_then(normalize_go_import_path)
                    .is_some_and(|m| push_unique_import(&mut out, &mut seen, &m, max_imports))
                {
                    return out;
                }
                continue;
            }

            // JS/TS single-line: `import ... from '...'`
            if let Some(spec) = extract_js_from_specifier(no_slash_comment) {
                if normalize_js_import_specifier(spec)
                    .is_some_and(|m| push_unique_import(&mut out, &mut seen, &m, max_imports))
                {
                    return out;
                }
                continue;
            }

            // JS/TS side-effect import or Go single-line import
            if let Some((quote_char, quoted)) = extract_direct_quoted_import(no_slash_comment) {
                let is_js = quote_char == '\''
                    || no_slash_comment.ends_with(';')
                    || quoted.starts_with("./")
                    || quoted.starts_with("../")
                    || quoted.starts_with('@')
                    || quoted.starts_with("node:");
                let module = if is_js {
                    normalize_js_import_specifier(quoted)
                } else {
                    normalize_go_import_path(quoted)
                };
                if module.is_some_and(|m| push_unique_import(&mut out, &mut seen, &m, max_imports))
                {
                    return out;
                }
                continue;
            }

            // JS/TS multiline import start: `import {` or `import type {` or `import React, {`
            if !no_slash_comment.contains('#')
                && no_slash_comment.contains('{')
                && !no_slash_comment.contains(';')
            {
                in_js_import = true;
                continue;
            }

            // Python: `import mod[, mod2 as alias]`
            let py_stmt = strip_line_comment(after_import, "#").trim();
            for module in parse_python_import_modules(py_stmt) {
                if push_unique_import(&mut out, &mut seen, &module, max_imports) {
                    return out;
                }
            }
        }
    }

    out
}

fn push_unique_import(
    out: &mut Vec<String>,
    seen: &mut Vec<String>,
    raw: &str,
    max_imports: usize,
) -> bool {
    let cleaned = raw.trim();
    if cleaned.is_empty() {
        return out.len() >= max_imports;
    }
    let key = cleaned.to_ascii_lowercase();
    if !seen.contains(&key) {
        seen.push(key);
        out.push(cleaned.to_string());
    }
    out.len() >= max_imports
}

fn strip_line_comment<'a>(line: &'a str, marker: &str) -> &'a str {
    let bytes = line.as_bytes();
    let mbytes = marker.as_bytes();
    let mut quote: Option<u8> = None;
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if let Some(q) = quote {
            if b == b'\\' && q != b'`' {
                i += 2;
                continue;
            }
            if b == q {
                quote = None;
            }
            i += 1;
            continue;
        }
        if b == b'"' || b == b'\'' || b == b'`' {
            quote = Some(b);
            i += 1;
            continue;
        }
        if bytes[i..].starts_with(mbytes) {
            return &line[..i];
        }
        i += 1;
    }
    line
}

fn strip_rust_visibility(line: &str) -> &str {
    if let Some(rest) = line
        .strip_prefix("pub(")
        .and_then(|r| r.find(')').map(|close| r[close + 1..].trim_start()))
    {
        return rest;
    }
    if let Some(rest) = line.strip_prefix("pub ") {
        return rest.trim_start();
    }
    line
}

fn is_valid_ident(s: &str) -> bool {
    let mut chars = s.chars();
    let Some(first) = chars.next() else {
        return false;
    };
    (first.is_ascii_alphabetic() || first == '_')
        && chars.all(|c| c.is_ascii_alphanumeric() || c == '_')
}

fn extract_rust_ident(s: &str) -> Option<&str> {
    let trimmed = s.trim().trim_start_matches("::");
    let end = trimmed
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(trimmed.len());
    let ident = &trimmed[..end];
    if is_valid_ident(ident) {
        Some(ident)
    } else {
        None
    }
}

fn parse_rust_use_modules(stmt: &str) -> Vec<String> {
    let mut s = stmt.trim().trim_end_matches(';').trim();
    if let Some(rest) = s.strip_prefix("::") {
        s = rest.trim_start();
    }
    loop {
        if let Some(rest) = s.strip_prefix("crate::") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("super::") {
            s = rest.trim_start();
        } else if let Some(rest) = s.strip_prefix("self::") {
            s = rest.trim_start();
        } else {
            break;
        }
    }

    if let Some(after_brace) = s.strip_prefix('{') {
        let inner = after_brace.split('}').next().unwrap_or(after_brace);
        return inner
            .split(',')
            .filter_map(|part| extract_rust_ident(part.trim()))
            .filter(|name| !matches!(*name, "self" | "super" | "crate"))
            .map(str::to_string)
            .collect();
    }

    extract_rust_ident(s)
        .filter(|name| !matches!(*name, "self" | "super" | "crate"))
        .map(|name| vec![name.to_string()])
        .unwrap_or_default()
}

fn split_python_from_import(stmt: &str) -> Option<(&str, &str)> {
    let idx = stmt.find(" import ")?;
    let mod_part = stmt[..idx].trim();
    let imp_part = stmt[idx + " import ".len()..].trim();
    if mod_part.is_empty() || imp_part.is_empty() {
        return None;
    }
    Some((mod_part, imp_part))
}

fn parse_python_from_modules(mod_part: &str, imp_part: &str) -> Vec<String> {
    let stripped = mod_part.trim_start_matches('.');
    if !stripped.is_empty() {
        let root = stripped.split('.').next().unwrap_or("").trim();
        if is_valid_ident(root) && root != "__future__" {
            return vec![root.to_string()];
        }
        return Vec::new();
    }

    let clean = imp_part.trim_start_matches('(').trim_end_matches(')');
    clean
        .split(',')
        .filter_map(|item| {
            let first = item.split_whitespace().next()?;
            if is_valid_ident(first) {
                Some(first.to_string())
            } else {
                None
            }
        })
        .collect()
}

fn parse_python_import_modules(stmt: &str) -> Vec<String> {
    let clean = stmt.trim().trim_end_matches(';').trim();
    if clean.is_empty() || clean.contains('=') || clean.contains('(') {
        return Vec::new();
    }
    clean
        .split(',')
        .filter_map(|item| {
            let token = item.split_whitespace().next()?.trim();
            let root = token.trim_start_matches('.').split('.').next()?.trim();
            if is_valid_ident(root) {
                Some(root.to_string())
            } else {
                None
            }
        })
        .collect()
}

fn strip_import_keyword(line: &str) -> Option<&str> {
    let rest = line.strip_prefix("import")?;
    let next = rest.chars().next()?;
    if next.is_whitespace() || matches!(next, '(' | '"' | '\'' | '`') {
        Some(rest.trim_start())
    } else {
        None
    }
}

fn extract_quoted_literal(s: &str) -> Option<&str> {
    extract_quoted_literal_with_delim(s).map(|(_, inner)| inner)
}

fn extract_quoted_literal_with_delim(s: &str) -> Option<(char, &str)> {
    for (start_idx, ch) in s.char_indices() {
        if ch == '"' || ch == '\'' || ch == '`' {
            let content_start = start_idx + ch.len_utf8();
            let rest = &s[content_start..];
            let end_offset = rest.find(ch)?;
            return Some((ch, &rest[..end_offset]));
        }
    }
    None
}

fn extract_direct_quoted_import(s: &str) -> Option<(char, &str)> {
    let quote_pos = s.find(['"', '\'', '`'])?;
    let prefix = s[..quote_pos].trim();
    if !prefix.is_empty() && prefix != "." && !is_valid_ident(prefix) {
        return None;
    }
    extract_quoted_literal_with_delim(&s[quote_pos..])
}

fn extract_js_from_specifier(line: &str) -> Option<&str> {
    let hash_pos = line.find('#');
    for (idx, _) in line.match_indices("from") {
        if hash_pos.is_some_and(|h| h < idx) {
            break;
        }
        if line[..idx]
            .chars()
            .next_back()
            .is_some_and(|c| !c.is_whitespace() && c != '}')
        {
            continue;
        }
        let after = &line[idx + 4..];
        let Some(first_after) = after.chars().next() else {
            continue;
        };
        if !(first_after.is_whitespace() || first_after == '\'' || first_after == '"') {
            continue;
        }
        let after_ws = after.trim_start();
        if after_ws.starts_with('\'') || after_ws.starts_with('"') {
            return extract_quoted_literal(after_ws);
        }
    }
    None
}

fn normalize_js_import_specifier(raw: &str) -> Option<String> {
    let mut s = raw.trim();
    if s.is_empty() {
        return None;
    }
    if let Some(rest) = s.strip_prefix("node:") {
        s = rest;
    }
    if let Some(idx) = s.find(['?', '#']) {
        s = &s[..idx];
    }

    if s.starts_with('@') {
        let mut parts = s.split('/').filter(|p| !p.is_empty());
        let scope = parts.next()?;
        let pkg = parts.next()?;
        return Some(format!("{scope}/{pkg}"));
    }

    if s.starts_with("./") || s.starts_with("../") {
        let mut rel = s;
        loop {
            if let Some(rest) = rel.strip_prefix("./") {
                rel = rest;
            } else if let Some(rest) = rel.strip_prefix("../") {
                rel = rest;
            } else {
                break;
            }
        }
        let seg = rel.split('/').find(|p| !p.is_empty())?;
        let cleaned = strip_js_extension(seg);
        if cleaned.is_empty() || cleaned == "." || cleaned == ".." {
            return None;
        }
        return Some(cleaned.to_string());
    }

    let first = s.split('/').find(|p| !p.is_empty())?;
    if first == "." || first == ".." {
        return None;
    }
    Some(first.to_string())
}

fn strip_js_extension(seg: &str) -> &str {
    for ext in [".tsx", ".jsx", ".mjs", ".cjs", ".ts", ".js", ".json"] {
        if let Some(stem) = seg.strip_suffix(ext).filter(|s| !s.is_empty()) {
            return stem;
        }
    }
    seg
}

fn normalize_go_import_path(raw: &str) -> Option<String> {
    let trimmed = raw.trim().trim_matches('/');
    if trimmed.is_empty() {
        return None;
    }
    let segments: Vec<&str> = trimmed.split('/').filter(|s| !s.is_empty()).collect();
    if segments.is_empty() {
        return None;
    }
    if segments.len() == 1 {
        return Some(segments[0].to_string());
    }
    if segments[0].contains('.') {
        let last = *segments.last()?;
        let chosen = if is_go_major_version_segment(last) && segments.len() >= 3 {
            segments[segments.len() - 2]
        } else {
            last
        };
        return Some(chosen.to_string());
    }
    Some(segments.join("/"))
}

fn is_go_major_version_segment(seg: &str) -> bool {
    seg.strip_prefix('v')
        .is_some_and(|rest| !rest.is_empty() && rest.bytes().all(|b| b.is_ascii_digit()))
}

const MAX_SYMBOL_SCAN_LINES: usize = 5_000;
const MAX_DEFINED_SYMBOLS: usize = 64;

#[derive(Clone, Copy)]
enum SymbolLang {
    Rust,
    Python,
    JsTs,
    Go,
}

/// Extracts up to 64 unique top-level symbol names (`fn`, `struct`, `enum`,
/// `trait`, `def`, `class`, `function`, `interface`, `func`, `type`) defined
/// in a source file, supporting Rust, Python, TypeScript/JavaScript, and Go.
pub fn extract_code_defined_symbols(content: &str, ext: &str) -> Vec<String> {
    if content.trim().is_empty() {
        return Vec::new();
    }

    let norm_ext = ext.trim().trim_start_matches('.').to_ascii_lowercase();
    let lang = match norm_ext.as_str() {
        "rs" => SymbolLang::Rust,
        "py" => SymbolLang::Python,
        "ts" | "tsx" | "js" | "jsx" | "mjs" => SymbolLang::JsTs,
        "go" => SymbolLang::Go,
        _ => return Vec::new(),
    };

    let content = content.strip_prefix('\u{feff}').unwrap_or(content);
    let mut out: Vec<String> = Vec::new();
    let mut seen: HashSet<&str> = HashSet::new();
    let mut in_block_comment = false;
    let mut in_triple_double = false;
    let mut in_triple_single = false;

    for line in content.lines().take(MAX_SYMBOL_SCAN_LINES) {
        let trimmed = line.trim();

        match lang {
            SymbolLang::Python => {
                if in_triple_double {
                    if trimmed.matches("\"\"\"").count() % 2 == 1 {
                        in_triple_double = false;
                    }
                    continue;
                }
                if in_triple_single {
                    if trimmed.matches("'''").count() % 2 == 1 {
                        in_triple_single = false;
                    }
                    continue;
                }
                if trimmed.is_empty() || trimmed.starts_with('#') {
                    continue;
                }
                if trimmed.starts_with("\"\"\"") {
                    if trimmed.matches("\"\"\"").count() % 2 == 1 {
                        in_triple_double = true;
                    }
                    continue;
                }
                if trimmed.starts_with("'''") {
                    if trimmed.matches("'''").count() % 2 == 1 {
                        in_triple_single = true;
                    }
                    continue;
                }
            }
            SymbolLang::Rust | SymbolLang::JsTs | SymbolLang::Go => {
                if in_block_comment {
                    if trimmed.contains("*/") {
                        in_block_comment = false;
                    }
                    continue;
                }
                if trimmed.is_empty() || trimmed.starts_with("//") {
                    continue;
                }
                if let Some(after_open) = trimmed.strip_prefix("/*") {
                    if !after_open.contains("*/") {
                        in_block_comment = true;
                    }
                    continue;
                }
            }
        }

        if line.starts_with(char::is_whitespace) {
            continue;
        }

        let symbol = match lang {
            SymbolLang::Rust => extract_rust_symbol(line),
            SymbolLang::Python => extract_python_symbol(line),
            SymbolLang::JsTs => extract_jsts_symbol(line),
            SymbolLang::Go => extract_go_symbol(line),
        };

        let Some(name) = symbol else {
            continue;
        };
        if seen.insert(name) {
            out.push(name.to_string());
            if out.len() >= MAX_DEFINED_SYMBOLS {
                break;
            }
        }
    }

    out
}

fn strip_keyword<'a>(s: &'a str, kw: &str) -> Option<&'a str> {
    let rest = s.strip_prefix(kw)?;
    let first = rest.chars().next()?;
    if first.is_whitespace() {
        Some(rest.trim_start())
    } else {
        None
    }
}

fn extract_ident(s: &str) -> Option<&str> {
    let trimmed = s.trim_start();
    let end = trimmed
        .find(|c: char| !(c.is_ascii_alphanumeric() || c == '_'))
        .unwrap_or(trimmed.len());
    let ident = &trimmed[..end];
    is_valid_ident(ident).then_some(ident)
}

fn extract_rust_symbol(line: &str) -> Option<&str> {
    let mut s = strip_rust_visibility(line);

    loop {
        if let Some(rest) = ["const", "async", "unsafe"]
            .into_iter()
            .find_map(|kw| strip_keyword(s, kw))
        {
            s = rest;
        } else if let Some(rest) = strip_keyword(s, "extern") {
            if let Some(after_quote) = rest.strip_prefix('"') {
                let end = after_quote.find('"')?;
                s = after_quote[end + 1..].trim_start();
            } else {
                s = rest;
            }
        } else {
            break;
        }
    }

    for kw in ["fn", "struct", "enum", "trait", "type"] {
        if let Some(rest) = strip_keyword(s, kw) {
            let ident_start = rest.strip_prefix("r#").unwrap_or(rest);
            return extract_ident(ident_start);
        }
    }
    None
}

fn extract_python_symbol(line: &str) -> Option<&str> {
    let s = strip_keyword(line, "async").unwrap_or(line);
    if let Some(rest) = strip_keyword(s, "def") {
        return extract_ident(rest);
    }
    if let Some(rest) = strip_keyword(line, "class") {
        return extract_ident(rest);
    }
    None
}

fn extract_jsts_symbol(line: &str) -> Option<&str> {
    let mut s = line;
    while let Some(rest) = ["export", "default", "declare", "abstract", "async"]
        .into_iter()
        .find_map(|kw| strip_keyword(s, kw))
    {
        s = rest;
    }

    if let Some(after_fn) = s.strip_prefix("function") {
        let is_fn_decl = after_fn
            .chars()
            .next()
            .is_some_and(|c| c.is_whitespace() || c == '*');
        if !is_fn_decl {
            return None;
        }
        let rest = after_fn.trim_start().trim_start_matches('*').trim_start();
        return extract_ident(rest);
    }

    for kw in ["class", "interface", "type", "enum"] {
        if let Some(rest) = strip_keyword(s, kw) {
            return extract_ident(rest);
        }
    }

    if let Some(rest) = strip_keyword(s, "const").and_then(|r| strip_keyword(r, "enum")) {
        return extract_ident(rest);
    }

    None
}

fn extract_go_symbol(line: &str) -> Option<&str> {
    if let Some(rest) = strip_keyword(line, "func") {
        let after_receiver = if rest.starts_with('(') {
            let mut depth = 0usize;
            let mut close_idx = None;
            for (idx, ch) in rest.char_indices() {
                match ch {
                    '(' => depth += 1,
                    ')' => {
                        depth = depth.saturating_sub(1);
                        if depth == 0 {
                            close_idx = Some(idx);
                            break;
                        }
                    }
                    _ => {}
                }
            }
            let idx = close_idx?;
            rest[idx + 1..].trim_start()
        } else {
            rest
        };
        return extract_ident(after_receiver);
    }
    if let Some(rest) = strip_keyword(line, "type") {
        return extract_ident(rest);
    }
    None
}

fn chunk_code(content: &str, max_tokens: usize, overlap_tokens: usize) -> Vec<RawSpan> {
    let Some((full_start, full_end)) = trim_byte_span(content, 0, content.len()) else {
        return Vec::new();
    };

    let blocks = parse_code_blocks(content);
    if estimate_tokens(&content[full_start..full_end]) <= max_tokens {
        let first_header = blocks
            .iter()
            .find(|b| !b.header.is_empty())
            .map(|b| b.header.clone())
            .unwrap_or_default();
        return vec![RawSpan::plain(full_start, full_end, first_header)];
    }

    let mut out = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end = 0usize;
    let mut cur_headers: Vec<&str> = Vec::new();

    for block in &blocks {
        let Some((b_start, b_end)) = trim_byte_span(content, block.byte_start, block.byte_end)
        else {
            continue;
        };

        if let Some(cs) = cur_start {
            if estimate_tokens(&content[cs..b_end]) <= max_tokens {
                cur_end = b_end;
                cur_headers.push(block.header.as_str());
                continue;
            }
            out.push(RawSpan::plain(cs, cur_end, format_code_headers(&cur_headers)));
            cur_start = None;
            cur_headers.clear();
        }

        if estimate_tokens(&content[b_start..b_end]) <= max_tokens {
            cur_start = Some(b_start);
            cur_end = b_end;
            cur_headers.push(block.header.as_str());
        } else {
            for (s, e) in
                split_oversized_span(content, b_start, b_end, max_tokens, overlap_tokens)
            {
                out.push(RawSpan::plain(s, e, block.header.clone()));
            }
        }
    }

    if let Some(cs) = cur_start {
        out.push(RawSpan::plain(cs, cur_end, format_code_headers(&cur_headers)));
    }

    out
}

// ============================================================================
// Strategy 3: Conversational Sessions
// ============================================================================

struct SessionTurn {
    byte_start: usize,
    byte_end: usize,
    role: &'static str,
    turn_number: usize,
}

fn match_role_word(word: &str) -> Option<&'static str> {
    let clean = word.trim().trim_matches('*').trim_end_matches(':').trim();
    match clean {
        "ผู้ใช้" => return Some("user"),
        "ผู้ช่วย" => return Some("assistant"),
        _ => {}
    }
    match clean.to_ascii_lowercase().as_str() {
        "user" | "human" => Some("user"),
        "assistant" | "ai" => Some("assistant"),
        "system" => Some("system"),
        "tool" => Some("tool"),
        _ => None,
    }
}

fn detect_session_role(line: &str) -> Option<&'static str> {
    let mut trimmed = line.trim();
    if trimmed.is_empty() {
        return None;
    }

    if let Some(rest) = trimmed.strip_prefix('[') {
        if let Some(close) = rest.find(']') {
            let inside = rest[..close].trim();
            if let Some(role) = match_role_word(inside) {
                return Some(role);
            }
            if inside.starts_with(|c: char| c.is_ascii_digit()) {
                trimmed = rest[close + 1..].trim_start();
            }
        }
    }

    if trimmed.starts_with('#') {
        let hashes = trimmed.bytes().take_while(|&b| b == b'#').count();
        if (1..=4).contains(&hashes) {
            let after = trimmed[hashes..].trim();
            if let Some(role) = after
                .split(|c: char| c.is_whitespace() || c == ':' || c == '(')
                .next()
                .and_then(match_role_word)
            {
                return Some(role);
            }
        }
    }

    if let Some(role) = trimmed
        .strip_prefix("**")
        .and_then(|rest| rest.find("**").map(|end| &rest[..end]))
        .and_then(|label| match_role_word(label.trim().trim_end_matches(':')))
    {
        return Some(role);
    }

    if let Some(colon) = trimmed.find(':') {
        let prefix = trimmed[..colon].trim();
        if let Some(role) = (prefix.len() <= 24)
            .then(|| match_role_word(prefix))
            .flatten()
        {
            return Some(role);
        }
    }

    None
}

fn parse_session_turns(content: &str) -> Vec<SessionTurn> {
    let lines = iter_line_spans(content);
    let mut turns: Vec<SessionTurn> = Vec::new();
    let mut open_fence: Option<(char, usize)> = None;
    let mut turn_counter = 0usize;

    for line in lines {
        if let Some((fc, fl)) = open_fence {
            if is_fence_close(line.text, fc, fl) {
                open_fence = None;
            }
            if let Some(last) = turns.last_mut() {
                last.byte_end = line.content_end;
            } else {
                turns.push(SessionTurn {
                    byte_start: line.start,
                    byte_end: line.content_end,
                    role: "preamble",
                    turn_number: 0,
                });
            }
            continue;
        }

        if let Some((fc, fl)) = detect_fence_open(line.text) {
            open_fence = Some((fc, fl));
            if let Some(last) = turns.last_mut() {
                last.byte_end = line.content_end;
            } else {
                turns.push(SessionTurn {
                    byte_start: line.start,
                    byte_end: line.content_end,
                    role: "preamble",
                    turn_number: 0,
                });
            }
            continue;
        }

        if let Some(role) = detect_session_role(line.text) {
            turn_counter += 1;
            turns.push(SessionTurn {
                byte_start: line.start,
                byte_end: line.content_end,
                role,
                turn_number: turn_counter,
            });
            continue;
        }

        if let Some(last) = turns.last_mut() {
            if !line.text.trim().is_empty() {
                last.byte_end = line.content_end;
            }
        } else if !line.text.trim().is_empty() {
            turns.push(SessionTurn {
                byte_start: line.start,
                byte_end: line.content_end,
                role: "preamble",
                turn_number: 0,
            });
        }
    }

    turns
}

fn format_turn_section(turns: &[SessionTurn]) -> String {
    let first = turns
        .iter()
        .find(|t| t.turn_number > 0)
        .map(|t| t.turn_number);
    let last = turns
        .iter()
        .rev()
        .find(|t| t.turn_number > 0)
        .map(|t| t.turn_number);
    match (first, last) {
        (Some(a), Some(b)) if a == b => format!("turn {a}"),
        (Some(a), Some(b)) => format!("turns {a}-{b}"),
        _ => "session".to_string(),
    }
}

/// Topic-coherent conversation segment produced by SeCom-inspired Bilingual TextTiling.
#[derive(Debug, Clone, PartialEq)]
pub struct TopicSegment {
    pub segment_index: usize,
    pub turn_start: usize,
    pub turn_end: usize,
    pub section: String,
    pub text: String,
    pub token_estimate: usize,
    pub intra_coherence: f64,
}

fn extract_turn_topic_bag(text: &str) -> std::collections::HashMap<String, f64> {
    let mut bag: std::collections::HashMap<String, f64> = std::collections::HashMap::new();
    for raw in text.split(|c: char| !c.is_alphanumeric() && c != '_') {
        let tok = raw.trim().to_ascii_lowercase();
        let len = tok.chars().count();
        if len < 3 {
            continue;
        }
        if tok.is_ascii() {
            if matches!(
                tok.as_str(),
                "user"
                    | "assistant"
                    | "system"
                    | "tool"
                    | "turn"
                    | "the"
                    | "and"
                    | "for"
                    | "with"
                    | "that"
                    | "this"
                    | "from"
                    | "what"
                    | "how"
                    | "why"
                    | "are"
                    | "was"
                    | "please"
                    | "thanks"
                    | "sure"
                    | "here"
                    | "about"
            ) {
                continue;
            }
            *bag.entry(tok).or_insert(0.0) += 1.0;
        } else {
            let chars: Vec<char> = tok.chars().collect();
            if chars.iter().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(c)) && chars.len() >= 3 {
                for w in chars.windows(3) {
                    let tri: String = w.iter().collect();
                    *bag.entry(tri).or_insert(0.0) += 1.0;
                }
            }
            *bag.entry(tok).or_insert(0.0) += 1.0;
        }
    }
    bag
}

fn cosine_sim_bags(
    a: &std::collections::HashMap<String, f64>,
    b: &std::collections::HashMap<String, f64>,
) -> f64 {
    if a.is_empty() || b.is_empty() {
        return 0.0;
    }
    let mut dot = 0.0;
    let mut norm_a = 0.0;
    let mut norm_b = 0.0;
    for (k, va) in a {
        norm_a += va * va;
        if let Some(vb) = b.get(k) {
            dot += va * vb;
        }
    }
    for vb in b.values() {
        norm_b += vb * vb;
    }
    if norm_a == 0.0 || norm_b == 0.0 {
        0.0
    } else {
        (dot / (norm_a.sqrt() * norm_b.sqrt())).clamp(0.0, 1.0)
    }
}

fn merge_turn_bags(
    bags: &[std::collections::HashMap<String, f64>],
) -> std::collections::HashMap<String, f64> {
    let mut merged = std::collections::HashMap::new();
    for bag in bags {
        for (k, v) in bag {
            *merged.entry(k.clone()).or_insert(0.0) += *v;
        }
    }
    merged
}

/// Detects sharp topic-shift turn indices (`boundary_before_turn`) using Bilingual TextTiling
/// (sliding-window cosine valleys + depth scores, inspired by SeCom ICLR 2025).
fn detect_topic_shift_boundaries(
    content: &str,
    turns: &[SessionTurn],
) -> std::collections::HashSet<usize> {
    let mut boundaries = std::collections::HashSet::new();
    if turns.len() < 4 {
        return boundaries;
    }

    let bags: Vec<std::collections::HashMap<String, f64>> = turns
        .iter()
        .map(|t| extract_turn_topic_bag(&content[t.byte_start..t.byte_end]))
        .collect();

    // Compute boundary similarity s[i] between left window [i-w..i] and right window [i..i+w]
    // for candidate split points i in 2..=turns.len()-2 (keeping >=2 turns per topic segment).
    let win = 2usize;
    let mut sims: Vec<(usize, f64)> = Vec::new();
    for split_i in 2..=(turns.len() - 2) {
        let left_start = split_i.saturating_sub(win);
        let right_end = (split_i + win).min(turns.len());
        let left_bag = merge_turn_bags(&bags[left_start..split_i]);
        let right_bag = merge_turn_bags(&bags[split_i..right_end]);
        let sim = cosine_sim_bags(&left_bag, &right_bag);
        sims.push((split_i, sim));
    }

    if sims.is_empty() {
        return boundaries;
    }

    // Compute TextTiling depth scores at local valleys, plus absolute near-disjoint cutoff.
    let mut last_split = 0usize;
    for idx in 0..sims.len() {
        let (split_i, s_cur) = sims[idx];
        if split_i.saturating_sub(last_split) < 2 {
            continue;
        }
        let left_peak = sims[..=idx]
            .iter()
            .rev()
            .take_while(|(_, s)| *s >= s_cur - 1e-9)
            .map(|(_, s)| *s)
            .fold(s_cur, f64::max);
        let right_peak = sims[idx..]
            .iter()
            .take_while(|(_, s)| *s >= s_cur - 1e-9)
            .map(|(_, s)| *s)
            .fold(s_cur, f64::max);
        let depth = 0.5 * ((left_peak - s_cur) + (right_peak - s_cur));

        let direct_pair_sim = cosine_sim_bags(&bags[split_i - 1], &bags[split_i]);
        let seg_tokens = estimate_tokens(&content[turns[last_split].byte_start..turns[split_i - 1].byte_end]);

        // Split only on genuine topic shifts: low cross-window similarity + valley depth (or disjoint direct turns).
        if seg_tokens >= 24 && ((s_cur <= 0.14 && direct_pair_sim <= 0.10) || (depth >= 0.22 && s_cur <= 0.22)) {
            boundaries.insert(split_i);
            last_split = split_i;
        }
    }

    boundaries
}

/// Public SeCom-inspired Bilingual TextTiling conversation segmenter.
///
/// Splits a multi-turn session transcript at detected topic-shift boundaries while respecting
/// `max_tokens`, returning segments with intra-segment lexical coherence metrics.
pub fn segment_session_by_topic(
    content: &str,
    max_tokens: usize,
    overlap_tokens: usize,
) -> Vec<TopicSegment> {
    let max_tok = if max_tokens == 0 {
        DEFAULT_CHUNK_TOKENS
    } else {
        max_tokens
    };
    let turns = parse_session_turns(content);
    let spans = chunk_session(content, max_tok, overlap_tokens);
    let mut segments = Vec::with_capacity(spans.len());

    for (seg_idx, span) in spans.into_iter().enumerate() {
        let Some((s, e)) = trim_byte_span(content, span.byte_start, span.byte_end) else {
            continue;
        };
        let seg_text = content[s..e].to_string();
        let seg_turns: Vec<&SessionTurn> = turns
            .iter()
            .filter(|t| t.byte_start >= span.byte_start && t.byte_end <= span.byte_end)
            .collect();
        let turn_start = seg_turns.first().map(|t| t.turn_number).unwrap_or(seg_idx + 1);
        let turn_end = seg_turns.last().map(|t| t.turn_number).unwrap_or(turn_start);

        let intra_coherence = if seg_turns.len() >= 2 {
            let mut sum = 0.0;
            let mut cnt = 0usize;
            for pair in seg_turns.windows(2) {
                let ba = extract_turn_topic_bag(&content[pair[0].byte_start..pair[0].byte_end]);
                let bb = extract_turn_topic_bag(&content[pair[1].byte_start..pair[1].byte_end]);
                sum += cosine_sim_bags(&ba, &bb);
                cnt += 1;
            }
            if cnt > 0 {
                (sum / cnt as f64 * 1000.0).round() / 1000.0
            } else {
                1.0
            }
        } else {
            1.0
        };

        segments.push(TopicSegment {
            segment_index: seg_idx,
            turn_start,
            turn_end,
            section: span.section,
            token_estimate: estimate_tokens(&seg_text),
            text: seg_text,
            intra_coherence,
        });
    }
    segments
}

fn chunk_session(content: &str, max_tokens: usize, overlap_tokens: usize) -> Vec<RawSpan> {
    let turns = parse_session_turns(content);
    let has_roles = turns.iter().any(|t| t.turn_number > 0);
    if !has_roles {
        return chunk_general(content, max_tokens, overlap_tokens);
    }

    let topic_boundaries = detect_topic_shift_boundaries(content, &turns);

    let mut out = Vec::new();
    let mut group_start: Option<usize> = None;
    let mut group_end = 0usize;
    let mut prev_group_start: Option<usize> = None;

    for (i, turn) in turns.iter().enumerate() {
        let Some((t_start, t_end)) = trim_byte_span(content, turn.byte_start, turn.byte_end) else {
            continue;
        };

        if let Some(gs) = group_start {
            let gs_byte = turns[gs].byte_start;
            let hit_topic_boundary = topic_boundaries.contains(&i);
            if !hit_topic_boundary && estimate_tokens(&content[gs_byte..t_end]) <= max_tokens {
                group_end = i;
                continue;
            }
            out.push(RawSpan::plain(
                gs_byte,
                turns[group_end].byte_end,
                format_turn_section(&turns[gs..=group_end]),
            ));
            prev_group_start = Some(gs);
            group_start = None;
        }

        if estimate_tokens(&content[t_start..t_end]) <= max_tokens {
            // Optional whole-turn overlap when previous turn fits within overlap_tokens
            // without ever cutting mid-message (skipped across detected topic boundaries).
            let mut next_start = i;
            let crossed_topic = topic_boundaries.contains(&i);
            if !crossed_topic
                && overlap_tokens > 0
                && i > 0
                && prev_group_start.is_some_and(|pgs| pgs < i - 1)
            {
                let prev = &turns[i - 1];
                let prev_tok = estimate_tokens(&content[prev.byte_start..prev.byte_end]);
                if prev_tok <= overlap_tokens
                    && estimate_tokens(&content[prev.byte_start..t_end]) <= max_tokens
                {
                    next_start = i - 1;
                }
            }
            group_start = Some(next_start);
            group_end = i;
        } else {
            let label = if turn.turn_number > 0 {
                format!("turn {} ({})", turn.turn_number, turn.role)
            } else {
                "session".to_string()
            };
            for (s, e) in
                split_oversized_span(content, t_start, t_end, max_tokens, overlap_tokens)
            {
                out.push(RawSpan::plain(s, e, label.clone()));
            }
            prev_group_start = Some(i);
        }
    }

    if let Some(gs) = group_start {
        out.push(RawSpan::plain(
            turns[gs].byte_start,
            turns[group_end].byte_end,
            format_turn_section(&turns[gs..=group_end]),
        ));
    }

    out
}

// ============================================================================
// Strategy 4: JSON / JSONL Record-Aware Chunking
// ============================================================================

const MAX_JSON_RECURSION_DEPTH: usize = 8;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum JsonValKind {
    Object,
    Array,
    Scalar,
}

#[derive(Debug, Clone, Copy)]
struct JsonSpan {
    start: usize,
    end: usize,
    kind: JsonValKind,
}

#[derive(Debug, Clone)]
struct JsonEntry {
    key: String,
    entry_start: usize,
    entry_end: usize,
    val: JsonSpan,
}

fn skip_json_ws(bytes: &[u8], mut pos: usize) -> usize {
    while pos < bytes.len() && matches!(bytes[pos], b' ' | b'\t' | b'\n' | b'\r') {
        pos += 1;
    }
    pos
}

fn scan_json_string(bytes: &[u8], start: usize) -> Option<usize> {
    if bytes.get(start) != Some(&b'"') {
        return None;
    }
    let mut i = start + 1;
    while i < bytes.len() {
        match bytes[i] {
            b'\\' => {
                if i + 1 >= bytes.len() {
                    return None;
                }
                i += 2;
            }
            b'"' => return Some(i + 1),
            _ => i += 1,
        }
    }
    None
}

fn scan_json_value(bytes: &[u8], pos: usize) -> Option<JsonSpan> {
    let start = skip_json_ws(bytes, pos);
    let first = *bytes.get(start)?;
    match first {
        b'{' | b'[' => {
            let kind = if first == b'{' {
                JsonValKind::Object
            } else {
                JsonValKind::Array
            };
            let mut stack = vec![if first == b'{' { b'}' } else { b']' }];
            let mut i = start + 1;
            while i < bytes.len() {
                match bytes[i] {
                    b'"' => {
                        i = scan_json_string(bytes, i)?;
                    }
                    b'{' => {
                        stack.push(b'}');
                        i += 1;
                    }
                    b'[' => {
                        stack.push(b']');
                        i += 1;
                    }
                    b'}' | b']' => {
                        if stack.pop() != Some(bytes[i]) {
                            return None;
                        }
                        i += 1;
                        if stack.is_empty() {
                            return Some(JsonSpan { start, end: i, kind });
                        }
                    }
                    _ => i += 1,
                }
            }
            None
        }
        b'"' => {
            let end = scan_json_string(bytes, start)?;
            Some(JsonSpan {
                start,
                end,
                kind: JsonValKind::Scalar,
            })
        }
        _ => {
            let mut i = start;
            while i < bytes.len()
                && !matches!(
                    bytes[i],
                    b' ' | b'\t' | b'\n' | b'\r' | b',' | b'}' | b']' | b':'
                )
            {
                i += 1;
            }
            if i == start {
                return None;
            }
            let token = &bytes[start..i];
            let valid = token == b"true"
                || token == b"false"
                || token == b"null"
                || (matches!(token[0], b'-' | b'0'..=b'9')
                    && token.iter().all(|&b| {
                        b.is_ascii_digit() || matches!(b, b'-' | b'+' | b'.' | b'e' | b'E')
                    }));
            if valid {
                Some(JsonSpan {
                    start,
                    end: i,
                    kind: JsonValKind::Scalar,
                })
            } else {
                None
            }
        }
    }
}

fn parse_json_stream(content: &str) -> Option<Vec<JsonSpan>> {
    let bytes = content.as_bytes();
    let mut pos = skip_json_ws(bytes, 0);
    let mut values = Vec::new();
    while pos < bytes.len() {
        let span = scan_json_value(bytes, pos)?;
        pos = skip_json_ws(bytes, span.end);
        values.push(span);
    }
    if values.is_empty() {
        None
    } else {
        Some(values)
    }
}

fn parse_json_array_elements(content: &str, arr: JsonSpan) -> Option<Vec<JsonSpan>> {
    let bytes = content.as_bytes();
    if arr.kind != JsonValKind::Array
        || bytes.get(arr.start) != Some(&b'[')
        || arr.end < arr.start + 2
    {
        return None;
    }
    let limit = arr.end - 1;
    let mut pos = skip_json_ws(bytes, arr.start + 1);
    let mut elems = Vec::new();
    while pos < limit {
        let val = scan_json_value(bytes, pos)?;
        if val.end > limit {
            return None;
        }
        elems.push(val);
        pos = skip_json_ws(bytes, val.end);
        if pos < limit {
            if bytes[pos] != b',' {
                return None;
            }
            pos = skip_json_ws(bytes, pos + 1);
        }
    }
    Some(elems)
}

fn parse_json_object_entries(content: &str, obj: JsonSpan) -> Option<Vec<JsonEntry>> {
    let bytes = content.as_bytes();
    if obj.kind != JsonValKind::Object
        || bytes.get(obj.start) != Some(&b'{')
        || obj.end < obj.start + 2
    {
        return None;
    }
    let limit = obj.end - 1;
    let mut pos = skip_json_ws(bytes, obj.start + 1);
    let mut entries = Vec::new();
    while pos < limit {
        if bytes[pos] != b'"' {
            return None;
        }
        let key_start = pos;
        let key_end = scan_json_string(bytes, key_start)?;
        if key_end > limit {
            return None;
        }
        let raw_key = &content[key_start + 1..key_end - 1];
        let colon_pos = skip_json_ws(bytes, key_end);
        if colon_pos >= limit || bytes[colon_pos] != b':' {
            return None;
        }
        let val = scan_json_value(bytes, colon_pos + 1)?;
        if val.end > limit {
            return None;
        }
        entries.push(JsonEntry {
            key: truncate_chars(raw_key, 80),
            entry_start: key_start,
            entry_end: val.end,
            val,
        });
        pos = skip_json_ws(bytes, val.end);
        if pos < limit {
            if bytes[pos] != b',' {
                return None;
            }
            pos = skip_json_ws(bytes, pos + 1);
        }
    }
    Some(entries)
}

fn join_json_section(prefix: &str, part: &str) -> String {
    if prefix.is_empty() {
        part.to_string()
    } else if part.is_empty() {
        prefix.to_string()
    } else {
        truncate_chars(&format!("{prefix} > {part}"), 140)
    }
}

fn format_json_record_section(
    prefix: &str,
    first_one_based: usize,
    last_one_based: usize,
) -> String {
    let range = if first_one_based == last_one_based {
        format!("record {first_one_based}")
    } else {
        format!("records {first_one_based}-{last_one_based}")
    };
    join_json_section(prefix, &range)
}

fn format_json_keys_section(prefix: &str, keys: &[&str]) -> String {
    let joined = format_code_headers(keys);
    join_json_section(prefix, &joined)
}

fn pack_json_records(
    content: &str,
    records: &[JsonSpan],
    section_prefix: &str,
    max_tokens: usize,
    overlap_tokens: usize,
    depth: usize,
    out: &mut Vec<RawSpan>,
) {
    let mut group_start: Option<usize> = None;
    let mut group_end = 0usize;

    for (i, rec) in records.iter().enumerate() {
        let Some((r_start, r_end)) = trim_byte_span(content, rec.start, rec.end) else {
            continue;
        };

        if let Some(gs) = group_start {
            let gs_byte = records[gs].start;
            if estimate_tokens(&content[gs_byte..r_end]) <= max_tokens {
                group_end = i;
                continue;
            }
            out.push(RawSpan::plain(
                gs_byte,
                records[group_end].end,
                format_json_record_section(section_prefix, gs + 1, group_end + 1),
            ));
            group_start = None;
        }

        if estimate_tokens(&content[r_start..r_end]) <= max_tokens {
            group_start = Some(i);
            group_end = i;
        } else {
            let label = format_json_record_section(section_prefix, i + 1, i + 1);
            split_oversized_json_value(
                content,
                *rec,
                &label,
                max_tokens,
                overlap_tokens,
                depth + 1,
                out,
            );
        }
    }

    if let Some(gs) = group_start {
        out.push(RawSpan::plain(
            records[gs].start,
            records[group_end].end,
            format_json_record_section(section_prefix, gs + 1, group_end + 1),
        ));
    }
}

fn pack_json_object_entries(
    content: &str,
    entries: &[JsonEntry],
    section_prefix: &str,
    max_tokens: usize,
    overlap_tokens: usize,
    depth: usize,
    out: &mut Vec<RawSpan>,
) {
    let mut cur_start: Option<usize> = None;
    let mut cur_end = 0usize;
    let mut cur_keys: Vec<&str> = Vec::new();

    for entry in entries {
        let Some((e_start, e_end)) = trim_byte_span(content, entry.entry_start, entry.entry_end)
        else {
            continue;
        };

        if let Some(cs) = cur_start {
            if estimate_tokens(&content[cs..e_end]) <= max_tokens {
                cur_end = e_end;
                cur_keys.push(entry.key.as_str());
                continue;
            }
            out.push(RawSpan::plain(
                cs,
                cur_end,
                format_json_keys_section(section_prefix, &cur_keys),
            ));
            cur_start = None;
            cur_keys.clear();
        }

        if estimate_tokens(&content[e_start..e_end]) <= max_tokens {
            cur_start = Some(e_start);
            cur_end = e_end;
            cur_keys.push(entry.key.as_str());
        } else {
            let child_section = join_json_section(section_prefix, &entry.key);
            if matches!(entry.val.kind, JsonValKind::Array | JsonValKind::Object)
                && depth < MAX_JSON_RECURSION_DEPTH
            {
                split_oversized_json_value(
                    content,
                    entry.val,
                    &child_section,
                    max_tokens,
                    overlap_tokens,
                    depth + 1,
                    out,
                );
            } else {
                for (s, e) in
                    split_oversized_span(content, e_start, e_end, max_tokens, overlap_tokens)
                {
                    out.push(RawSpan::plain(s, e, child_section.clone()));
                }
            }
        }
    }

    if let Some(cs) = cur_start {
        out.push(RawSpan::plain(
            cs,
            cur_end,
            format_json_keys_section(section_prefix, &cur_keys),
        ));
    }
}

fn split_oversized_json_value(
    content: &str,
    val: JsonSpan,
    section_prefix: &str,
    max_tokens: usize,
    overlap_tokens: usize,
    depth: usize,
    out: &mut Vec<RawSpan>,
) {
    if depth < MAX_JSON_RECURSION_DEPTH {
        match val.kind {
            JsonValKind::Array => {
                if let Some(elems) = parse_json_array_elements(content, val) {
                    if elems.len() >= 2 {
                        pack_json_records(
                            content,
                            &elems,
                            section_prefix,
                            max_tokens,
                            overlap_tokens,
                            depth + 1,
                            out,
                        );
                        return;
                    }
                    if elems.len() == 1
                        && matches!(elems[0].kind, JsonValKind::Array | JsonValKind::Object)
                    {
                        split_oversized_json_value(
                            content,
                            elems[0],
                            section_prefix,
                            max_tokens,
                            overlap_tokens,
                            depth + 1,
                            out,
                        );
                        return;
                    }
                }
            }
            JsonValKind::Object => {
                if let Some(entries) =
                    parse_json_object_entries(content, val).filter(|e| !e.is_empty())
                {
                    pack_json_object_entries(
                        content,
                        &entries,
                        section_prefix,
                        max_tokens,
                        overlap_tokens,
                        depth + 1,
                        out,
                    );
                    return;
                }
            }
            JsonValKind::Scalar => {}
        }
    }

    for (s, e) in split_oversized_span(content, val.start, val.end, max_tokens, overlap_tokens) {
        out.push(RawSpan::plain(s, e, section_prefix.to_string()));
    }
}

fn looks_like_json_record_line(line: &str) -> bool {
    let t = line.trim();
    (t.starts_with('{') && t.ends_with('}')) || (t.starts_with('[') && t.ends_with(']'))
}

fn chunk_jsonl_lines_fallback(
    content: &str,
    max_tokens: usize,
    overlap_tokens: usize,
) -> Option<Vec<RawSpan>> {
    let non_empty: Vec<LineSpan<'_>> = iter_line_spans(content)
        .into_iter()
        .filter(|l| !l.text.trim().is_empty())
        .collect();
    if non_empty.len() < 2 {
        return None;
    }
    let json_like = non_empty
        .iter()
        .filter(|l| looks_like_json_record_line(l.text))
        .count();
    if json_like * 2 < non_empty.len() {
        return None;
    }

    let mut out = Vec::new();
    let mut group_start: Option<usize> = None;
    let mut group_end = 0usize;

    for (i, line) in non_empty.iter().enumerate() {
        let Some((l_start, l_end)) = trim_byte_span(content, line.start, line.content_end) else {
            continue;
        };

        if let Some(gs) = group_start {
            let gs_byte = non_empty[gs].start;
            if estimate_tokens(&content[gs_byte..l_end]) <= max_tokens {
                group_end = i;
                continue;
            }
            out.push(RawSpan::plain(
                gs_byte,
                non_empty[group_end].content_end,
                format_json_record_section("", gs + 1, group_end + 1),
            ));
            group_start = None;
        }

        if estimate_tokens(&content[l_start..l_end]) <= max_tokens {
            group_start = Some(i);
            group_end = i;
        } else {
            let label = format_json_record_section("", i + 1, i + 1);
            for (s, e) in
                split_oversized_span(content, l_start, l_end, max_tokens, overlap_tokens)
            {
                out.push(RawSpan::plain(s, e, label.clone()));
            }
        }
    }

    if let Some(gs) = group_start {
        out.push(RawSpan::plain(
            non_empty[gs].start,
            non_empty[group_end].content_end,
            format_json_record_section("", gs + 1, group_end + 1),
        ));
    }

    Some(out)
}

fn chunk_json(content: &str, max_tokens: usize, overlap_tokens: usize) -> Vec<RawSpan> {
    let Some((full_start, full_end)) = trim_byte_span(content, 0, content.len()) else {
        return Vec::new();
    };
    if estimate_tokens(&content[full_start..full_end]) <= max_tokens {
        return vec![RawSpan::plain(full_start, full_end, String::new())];
    }

    if let Some(values) = parse_json_stream(content) {
        let mut out = Vec::new();
        if values.len() >= 2 {
            pack_json_records(content, &values, "", max_tokens, overlap_tokens, 0, &mut out);
        } else {
            split_oversized_json_value(
                content,
                values[0],
                "",
                max_tokens,
                overlap_tokens,
                0,
                &mut out,
            );
        }
        if !out.is_empty() {
            return out;
        }
    }

    if let Some(spans) = chunk_jsonl_lines_fallback(content, max_tokens, overlap_tokens)
        .filter(|s| !s.is_empty())
    {
        return spans;
    }

    chunk_general(content, max_tokens, overlap_tokens)
}

// ============================================================================
// Strategy 5: General / Thai / Plain / OCR / ASR / HTML Text
// ============================================================================

fn parse_paragraphs(content: &str) -> Vec<(usize, usize)> {
    let lines = iter_line_spans(content);
    let mut paragraphs = Vec::new();
    let mut cur: Option<(usize, usize)> = None;

    for line in lines {
        if line.text.trim().is_empty() {
            if let Some(span) = cur.take() {
                paragraphs.push(span);
            }
        } else {
            match cur {
                Some((_, ref mut end)) => *end = line.content_end,
                None => cur = Some((line.start, line.content_end)),
            }
        }
    }
    if let Some(span) = cur {
        paragraphs.push(span);
    }

    paragraphs
}

fn chunk_general(content: &str, max_tokens: usize, overlap_tokens: usize) -> Vec<RawSpan> {
    let paragraphs = parse_paragraphs(content);
    let mut out = Vec::new();
    let mut cur_start: Option<usize> = None;
    let mut cur_end = 0usize;
    let mut prev_emitted: Option<(usize, usize)> = None;

    for (raw_start, raw_end) in paragraphs {
        let Some((p_start, p_end)) = trim_byte_span(content, raw_start, raw_end) else {
            continue;
        };

        if let Some(cs) = cur_start {
            if estimate_tokens(&content[cs..p_end]) <= max_tokens {
                cur_end = p_end;
                continue;
            }
            out.push(RawSpan::plain(cs, cur_end, String::new()));
            prev_emitted = Some((cs, cur_end));
            cur_start = None;
        }

        let para_tokens = estimate_tokens(&content[p_start..p_end]);
        if para_tokens <= max_tokens {
            let mut next_start = p_start;
            if let Some((ps, pe)) = prev_emitted.filter(|_| overlap_tokens > 0) {
                let room = max_tokens.saturating_sub(para_tokens);
                let eff_ov = overlap_tokens.min(room);
                if eff_ov > 0 {
                    let ov = find_overlap_start(content, ps, pe, eff_ov, true);
                    if ov < pe && estimate_tokens(&content[ov..p_end]) <= max_tokens {
                        next_start = ov;
                    }
                }
            }
            cur_start = Some(next_start);
            cur_end = p_end;
        } else {
            let mut split_start = p_start;
            if let Some((ps, pe)) = prev_emitted.filter(|_| overlap_tokens > 0) {
                let ov = find_overlap_start(content, ps, pe, overlap_tokens, true);
                if ov < pe {
                    split_start = ov;
                }
            }
            let pieces =
                split_oversized_span(content, split_start, p_end, max_tokens, overlap_tokens);
            let mut emitted_any = false;
            for (s, e) in pieces {
                if e <= p_start {
                    continue;
                }
                out.push(RawSpan::plain(s, e, String::new()));
                prev_emitted = Some((s, e));
                emitted_any = true;
            }
            if !emitted_any {
                for (s, e) in
                    split_oversized_span(content, p_start, p_end, max_tokens, overlap_tokens)
                {
                    out.push(RawSpan::plain(s, e, String::new()));
                    prev_emitted = Some((s, e));
                }
            }
        }
    }

    if let Some(cs) = cur_start {
        out.push(RawSpan::plain(cs, cur_end, String::new()));
    }

    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::MemoryKind;
    use std::collections::BTreeMap;

    fn make_doc(id: &str, kind: BrainDocKind, content: &str) -> BrainDocument {
        BrainDocument {
            id: id.to_string(),
            title: format!("Doc {id}"),
            content: content.to_string(),
            kind,
            namespace: "work".to_string(),
            source: "unit-test".to_string(),
            source_path: Some(format!("/tmp/{id}.txt")),
            tags: vec!["rag".to_string(), "thai".to_string()],
            wikilinks: Vec::new(),
            symbols: Vec::new(),
            created_at: "2026-12-26T00:00:00Z".to_string(),
            updated_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: sha256_hex(content),
            metadata: BTreeMap::new(),
        }
    }

    fn slice_by_chars(s: &str, start: usize, end: usize) -> String {
        s.chars().skip(start).take(end - start).collect()
    }

    #[test]
    fn constants_empty_docs_and_batch_chunking() {
        assert_eq!(DEFAULT_CHUNK_TOKENS, 384);
        assert_eq!(DEFAULT_CHUNK_OVERLAP_TOKENS, 48);

        let empty = make_doc("empty", BrainDocKind::PlainText, "   \n\t  ");
        assert!(chunk_document(&empty, DEFAULT_CHUNK_TOKENS, DEFAULT_CHUNK_OVERLAP_TOKENS).is_empty());

        let d1 = make_doc("d1", BrainDocKind::PlainText, "First short document.");
        let d2 = make_doc("d2", BrainDocKind::PlainText, "Second short document.");
        let batch = chunk_documents(&[d1, d2], DEFAULT_CHUNK_TOKENS, DEFAULT_CHUNK_OVERLAP_TOKENS);
        assert_eq!(batch.len(), 2);
        assert_eq!(batch[0].doc_id, "d1");
        assert_eq!(batch[1].doc_id, "d2");
    }

    #[test]
    fn markdown_tracks_breadcrumbs_and_preserves_fenced_code_blocks() {
        let md = "\
# Second Brain

## Retrieval
Hybrid search combines BM25 lexical scoring with dense vectors for multilingual recall.

### Indexing
Before running the indexer, check the snippet below.

```rust
# not a markdown heading inside code
fn build_index(docs: &[&str]) -> usize {
    let mut count = 0;
    for doc in docs {
        count += doc.len();
    }
    count
}
```

#tag-not-a-heading

## Knowledge Graph
Entities and relations connect notes across namespaces.
";

        let doc = make_doc("md1", BrainDocKind::Markdown, md);
        let chunks = chunk_document(&doc, 60, 10);
        assert!(chunks.len() >= 3, "expected multiple section chunks, got {}", chunks.len());

        // Breadcrumbs track `#` -> `##` -> `###` and pop back for the next `##`.
        assert!(chunks.iter().any(|c| c.section == "Second Brain > Retrieval"));
        assert!(chunks
            .iter()
            .any(|c| c.section == "Second Brain > Retrieval > Indexing"));
        assert!(chunks
            .iter()
            .any(|c| c.section == "Second Brain > Knowledge Graph"));

        // The fenced code block fits within 60 tokens and must not be split in half.
        let code_chunks: Vec<&BrainChunk> =
            chunks.iter().filter(|c| c.text.contains("```rust")).collect();
        assert_eq!(code_chunks.len(), 1);
        assert!(
            code_chunks[0].text.contains("fn build_index")
                && code_chunks[0].text.matches("```").count() == 2,
            "fenced code block should remain intact: {}",
            code_chunks[0].text
        );

        // Exact char_start..char_end offsets & token estimates hold for every chunk.
        for (i, ch) in chunks.iter().enumerate() {
            assert_eq!(ch.chunk_index, i);
            assert_eq!(ch.total_chunks, chunks.len());
            assert_eq!(slice_by_chars(md, ch.char_start, ch.char_end), ch.text);
            assert_eq!(ch.token_estimate, estimate_tokens(&ch.text));
            assert_eq!(ch.content_hash.len(), 64);
        }
    }

    #[test]
    fn obsidian_note_uses_markdown_structure() {
        let note = "# Daily Note\n\n## Tasks\nFinish [[Second Brain]] chunker.\n\n## Ideas\nAdd GraphRAG.\n";
        let doc = make_doc("obs1", BrainDocKind::ObsidianNote, note);
        let chunks = chunk_document(&doc, 128, 16);
        assert_eq!(chunks.len(), 2);
        assert_eq!(chunks[0].section, "Daily Note > Tasks");
        assert_eq!(chunks[1].section, "Daily Note > Ideas");
    }

    #[test]
    fn code_file_splits_at_top_level_boundaries_with_headers() {
        let rust_src = "\
use std::collections::HashMap;

/// Holds indexed postings.
#[derive(Debug, Clone)]
pub struct InvertedIndex {
    pub terms: HashMap<String, Vec<usize>>,
    pub doc_count: usize,
    pub avg_len: f64,
}

impl InvertedIndex {
    pub fn new() -> Self {
        Self {
            terms: HashMap::new(),
            doc_count: 0,
            avg_len: 0.0,
        }
    }
}

pub fn score_bm25(tf: f64, df: f64, doc_len: f64, avg_len: f64, total_docs: f64) -> f64 {
    let idf = ((total_docs - df + 0.5) / (df + 0.5) + 1.0).ln();
    let k1 = 1.5;
    let b = 0.75;
    idf * ((tf * (k1 + 1.0)) / (tf + k1 * (1.0 - b + b * (doc_len / avg_len.max(1.0)))))
}
";

        let doc = make_doc("code-rs", BrainDocKind::CodeFile, rust_src);
        let chunks = chunk_document(&doc, 75, 8);
        assert_eq!(chunks.len(), 3, "expected 1 chunk per top-level item, got {}", chunks.len());
        assert!(chunks
            .iter()
            .any(|c| c.section.contains("pub struct InvertedIndex")
                && c.text.contains("#[derive(Debug, Clone)]")));
        assert!(chunks
            .iter()
            .any(|c| c.section.contains("impl InvertedIndex")));
        assert!(chunks.iter().any(|c| c.section.contains("pub fn score_bm25")));

        for ch in &chunks {
            assert_eq!(slice_by_chars(rust_src, ch.char_start, ch.char_end), ch.text);
        }

        // Small code file fitting within max_tokens stays a single chunk.
        let small = make_doc(
            "code-small",
            BrainDocKind::CodeFile,
            "def greet(name: str) -> str:\n    return f'hello {name}'\n",
        );
        let small_chunks = chunk_document(&small, 128, 16);
        assert_eq!(small_chunks.len(), 1);
        assert_eq!(small_chunks[0].section, "def greet(name: str) -> str");
    }

    #[test]
    fn session_groups_contiguous_turns_without_cutting_mid_message() {
        let session = "\
User: How do I configure Thai tokenization for BM25?

Assistant: Split Thai runs with character n-grams alongside whitespace tokens so compound words still match reliably.

User: Should I also keep exact ASCII identifiers?

Assistant: Yes, preserve snake_case and camelCase identifiers so code symbol queries hit exact matches.

User: Thanks, what about vector search?

Assistant: Combine BM25 with cosine similarity using Reciprocal Rank Fusion for balanced recall.
";

        let doc = make_doc("sess1", BrainDocKind::Session, session);
        // Budget fits ~2 messages per chunk; no individual message exceeds 55 tokens.
        let chunks = chunk_document(&doc, 55, 0);
        assert!(chunks.len() >= 2, "expected multiple session chunks");

        // Every message must appear intact in at least one chunk (never cut mid-message).
        let messages = [
            "How do I configure Thai tokenization for BM25?",
            "Split Thai runs with character n-grams alongside whitespace tokens so compound words still match reliably.",
            "Should I also keep exact ASCII identifiers?",
            "Yes, preserve snake_case and camelCase identifiers so code symbol queries hit exact matches.",
            "Thanks, what about vector search?",
            "Combine BM25 with cosine similarity using Reciprocal Rank Fusion for balanced recall.",
        ];
        for msg in messages {
            assert!(
                chunks.iter().any(|c| c.text.contains(msg)),
                "message was split across chunks: {msg}"
            );
        }
        assert!(chunks[0].section.starts_with("turn"));
    }

    #[test]
    fn session_splits_single_oversized_message_safely() {
        let long_msg = "This is a very detailed explanation of distributed consensus protocols and Raft log replication. ".repeat(12);
        let session = format!("User: Explain Raft.\n\nAssistant: {long_msg}");
        let doc = make_doc("sess-big", BrainDocKind::Session, &session);
        let chunks = chunk_document(&doc, 40, 8);
        assert!(chunks.len() >= 3);
        for ch in &chunks {
            assert_eq!(slice_by_chars(&session, ch.char_start, ch.char_end), ch.text);
        }
    }

    #[test]
    fn thai_grapheme_safe_splitting_preserves_combining_marks_and_offsets() {
        // Continuous Thai without spaces containing tone marks, SARA AM, and combining vowels.
        let thai = "น้ำดื่มที่ตั้งอยู่ในพื้นที่สำหรับผู้ที่กำลังเริ่มต้นฝึกฝนการพัฒนาโมเดลภาษาไทยที่มีประสิทธิภาพสูงมากยิ่งขึ้นอย่างต่อเนื่อง".repeat(4);
        let doc = make_doc("th1", BrainDocKind::PlainText, &thai);
        let chunks = chunk_document(&doc, 24, 6);
        assert!(chunks.len() >= 4, "expected multiple Thai chunks, got {}", chunks.len());

        let all_chars: Vec<char> = thai.chars().collect();
        for (i, ch) in chunks.iter().enumerate() {
            assert!(!ch.text.is_empty());
            assert_eq!(slice_by_chars(&thai, ch.char_start, ch.char_end), ch.text);
            assert_eq!(ch.token_estimate, estimate_tokens(&ch.text));

            // Never start a chunk on a Thai combining mark or tone mark.
            let first = ch.text.chars().next().unwrap();
            assert!(
                !is_thai_combining_mark(first),
                "chunk {i} started with Thai combining mark U+{:04X}: {}",
                first as u32,
                ch.text
            );

            // Never cut right before a Thai combining mark in the source text.
            if ch.char_end < all_chars.len() {
                let next_char = all_chars[ch.char_end];
                assert!(
                    !is_thai_combining_mark(next_char),
                    "chunk {i} detached following Thai combining mark U+{:04X}",
                    next_char as u32
                );
            }

            // Consecutive chunks must overlap when overlap_tokens > 0.
            if i > 0 {
                assert!(
                    ch.char_start < chunks[i - 1].char_end,
                    "expected overlap between chunk {} ({}..{}) and chunk {} ({}..{})",
                    i - 1,
                    chunks[i - 1].char_start,
                    chunks[i - 1].char_end,
                    i,
                    ch.char_start,
                    ch.char_end
                );
            }
        }
    }

    #[test]
    fn deterministic_ids_overlap_and_boundary_parameters() {
        let prose = (1..=60)
            .map(|i| format!("Sentence number {i} explains how local hybrid retrieval works cleanly."))
            .collect::<Vec<_>>()
            .join(" ");
        let doc = make_doc("det1", BrainDocKind::PlainText, &prose);

        let run1 = chunk_document(&doc, 40, 10);
        let run2 = chunk_document(&doc, 40, 10);
        assert!(run1.len() >= 4);
        assert_eq!(run1.len(), run2.len());

        let expected_prefix = &doc.content_hash[..12];
        for (i, (a, b)) in run1.iter().zip(run2.iter()).enumerate() {
            assert_eq!(a.id, format!("chk-{expected_prefix}-{i}"));
            assert_eq!(a.id, b.id);
            assert_eq!(a.content_hash, b.content_hash);
            assert_eq!(a.content_hash, sha256_hex(&a.text));
            if i > 0 {
                assert!(a.char_start < run1[i - 1].char_end);
            }
        }

        // Edge parameters: max_tokens=0 falls back to default; overlap >= max_tokens clamps safely.
        let fallback = chunk_document(&doc, 0, 48);
        assert!(!fallback.is_empty());
        let clamped = chunk_document(&doc, 25, 999);
        assert!(clamped.len() >= 2);
    }

    #[test]
    fn chunk_memory_builds_valid_single_chunk() {
        let item = MemoryItem {
            id: "mem-42".to_string(),
            content: "  Always use atomic writes for JSONL store files.  ".to_string(),
            title: "Atomic Store Rule".to_string(),
            kind: MemoryKind::Decision,
            namespace: "architecture".to_string(),
            tags: vec!["storage".to_string(), "safety".to_string()],
            source_agent: "claude-code".to_string(),
            source_ref: Some("src/config.rs".to_string()),
            importance: 0.9,
            pinned: true,
            created_at: "2026-12-26T10:00:00Z".to_string(),
            updated_at: "2026-12-26T10:00:00Z".to_string(),
            last_accessed_at: None,
            access_count: 3,
            expires_at: None,
            supersedes: None,
            content_hash: String::new(),
            metadata: BTreeMap::new(),
            ..Default::default()
        };

        let chunk = chunk_memory(&item);
        assert!(chunk.id.starts_with("chk-"));
        assert!(chunk.id.ends_with("-0"));
        assert_eq!(chunk.doc_id, "mem-42");
        assert_eq!(chunk.doc_title, "Atomic Store Rule");
        assert_eq!(chunk.kind, BrainDocKind::Memory);
        assert_eq!(chunk.namespace, "architecture");
        assert_eq!(chunk.source, "claude-code");
        assert_eq!(chunk.source_path.as_deref(), Some("src/config.rs"));
        assert_eq!(chunk.section, "decision");
        assert_eq!(chunk.chunk_index, 0);
        assert_eq!(chunk.total_chunks, 1);
        assert_eq!(chunk.text, "Always use atomic writes for JSONL store files.");
        assert_eq!(chunk.char_start, 2);
        assert_eq!(chunk.char_end, 2 + chunk.text.chars().count());
        assert_eq!(chunk.token_estimate, estimate_tokens(&chunk.text));
        assert_eq!(chunk.content_hash, sha256_hex(&chunk.text));
    }

    #[test]
    fn markdown_table_splits_between_rows_and_repeats_header_with_thai_cells() {
        let header = "| รหัส | ชื่อสินค้า | รายละเอียดสินค้า | ราคา |";
        let separator = "| --- | --- | --- | ---: |";
        let rows = [
            "| P001 | กาแฟดอยช้าง | เมล็ดกาแฟคั่วกลางจากดอยช้างจังหวัดเชียงราย | 250 |",
            "| P002 | ชาเขียวมัทฉะ | ผงชาเขียวเกรดพรีเมียมสำหรับชงเครื่องดื่มร้อนเย็น | 320 |",
            "| P003 | น้ำผึ้งป่าเดือนห้า | น้ำผึ้งแท้จากธรรมชาติไม่มีสารปรุงแต่งใดๆ | 180 |",
            "| P004 | โกโก้เข้มข้น | ผงโกโก้แท้ร้อยเปอร์เซ็นต์หอมกลิ่นช็อกโกแลต | 290 |",
            "| P005 | นมอัลมอนด์ | นมจากพืชสูตรไม่เติมน้ำตาลทรายสำหรับคนรักสุขภาพ | 140 |",
            "| P006 | ขนมปังซาวโดวจ์ | ขนมปังหมักยีสต์ธรรมชาติอบสดใหม่ทุกเช้าวัน | 160 |",
        ];
        let md = format!(
            "# แค็ตตาล็อกสินค้า\n\n## ตารางราคา\n\n{header}\n{separator}\n{}\n",
            rows.join("\n")
        );

        let doc = make_doc("md-table-th", BrainDocKind::ObsidianNote, &md);
        let chunks = chunk_document(&doc, 130, 16);
        assert!(
            chunks.len() >= 3,
            "expected large Thai table to split into >= 3 chunks, got {}",
            chunks.len()
        );

        let expected_header_prefix = format!("{header}\n{separator}\n");
        for (i, ch) in chunks.iter().enumerate() {
            assert_eq!(ch.section, "แค็ตตาล็อกสินค้า > ตารางราคา");
            assert_eq!(ch.chunk_index, i);
            assert_eq!(ch.total_chunks, chunks.len());
            assert_eq!(ch.token_estimate, estimate_tokens(&ch.text));
            assert_eq!(ch.content_hash, sha256_hex(&ch.text));
            assert!(
                ch.token_estimate <= 130,
                "chunk {i} exceeded max_tokens: {} > 130\n{}",
                ch.token_estimate,
                ch.text
            );
            assert!(
                ch.text.contains(&expected_header_prefix),
                "chunk {i} missing repeated 2-line table header:\n{}",
                ch.text
            );
            if i == 0 {
                assert_eq!(slice_by_chars(&md, ch.char_start, ch.char_end), ch.text);
            } else {
                assert!(
                    ch.text.starts_with(&expected_header_prefix),
                    "continuation chunk {i} must start with repeated table header:\n{}",
                    ch.text
                );
                let body = slice_by_chars(&md, ch.char_start, ch.char_end);
                assert_eq!(ch.text, format!("{expected_header_prefix}{body}"));
            }
            for line in ch.text.lines() {
                if line.starts_with('|') {
                    assert!(
                        line.ends_with('|'),
                        "table row was sliced mid-row in chunk {i}: {line}"
                    );
                }
            }
        }

        for row in rows {
            assert!(
                chunks.iter().any(|c| c.text.lines().any(|l| l == row)),
                "missing intact table row: {row}"
            );
        }
    }

    #[test]
    fn json_data_jsonl_splits_on_record_boundaries() {
        let records = [
            r#"{"id":1,"name":"สมชาย","role":"data_engineer","summary":"Builds local retrieval indexes for Thai and English notes."}"#,
            r#"{"id":2,"name":"สมหญิง","role":"ml_researcher","summary":"Evaluates hybrid BM25 and dense vector recall quality."}"#,
            r#"{"id":3,"name":"อนันต์","role":"systems_architect","summary":"Designs atomic storage and crash-safe metadata pipelines."}"#,
            r#"{"id":4,"name":"พิมพ์ใจ","role":"product_lead","summary":"Coordinates multilingual knowledge graph workflows."}"#,
            r#"{"id":5,"name":"กิตติ","role":"backend_dev","summary":"Maintains chunker boundaries for tables and JSON records."}"#,
            r#"{"id":6,"name":"นลินี","role":"qa_engineer","summary":"Verifies UTF-8 grapheme safety across all document kinds."}"#,
        ];
        let jsonl = format!("{}\n", records.join("\n"));
        let doc = make_doc("jsonl-1", BrainDocKind::JsonData, &jsonl);

        let chunks = chunk_document(&doc, 90, 10);
        assert!(
            chunks.len() >= 3,
            "expected JSONL to split into >= 3 chunks, got {}",
            chunks.len()
        );

        let mut seen_ids = Vec::new();
        for (i, ch) in chunks.iter().enumerate() {
            assert_eq!(slice_by_chars(&jsonl, ch.char_start, ch.char_end), ch.text);
            assert_eq!(ch.token_estimate, estimate_tokens(&ch.text));
            assert!(
                ch.token_estimate <= 90,
                "chunk {i} exceeded max_tokens: {}",
                ch.token_estimate
            );
            assert!(ch.section.starts_with("record"));
            for line in ch.text.lines() {
                let parsed: serde_json::Value = serde_json::from_str(line)
                    .unwrap_or_else(|e| panic!("chunk {i} sliced mid-JSON line ({e}): {line}"));
                seen_ids.push(parsed["id"].as_i64().unwrap());
            }
        }
        assert_eq!(seen_ids, [1, 2, 3, 4, 5, 6]);
    }

    #[test]
    fn json_data_pretty_array_and_object_split_on_object_boundaries() {
        let pretty_array = r#"[
  {
    "id": "rec-1",
    "title": "Hybrid Search",
    "description": "Combines lexical BM25 scores with dense semantic embeddings via RRF."
  },
  {
    "id": "rec-2",
    "title": "Markdown Tables",
    "description": "Preserves GFM pipe table headers across split continuation chunks."
  },
  {
    "id": "rec-3",
    "title": "JSON Chunking",
    "description": "Splits arrays and JSONL streams cleanly on object boundaries."
  },
  {
    "id": "rec-4",
    "title": "Thai Graphemes",
    "description": "Never detaches Thai tone marks or combining vowels at chunk borders."
  }
]"#;
        let arr_doc = make_doc("json-arr", BrainDocKind::JsonData, pretty_array);
        let arr_chunks = chunk_document(&arr_doc, 55, 8);
        assert_eq!(
            arr_chunks.len(),
            4,
            "expected 1 complete object per chunk, got {}",
            arr_chunks.len()
        );

        let mut arr_ids = Vec::new();
        for ch in &arr_chunks {
            assert_eq!(
                slice_by_chars(pretty_array, ch.char_start, ch.char_end),
                ch.text
            );
            assert_eq!(ch.token_estimate, estimate_tokens(&ch.text));
            let parsed: serde_json::Value = serde_json::from_str(&ch.text)
                .unwrap_or_else(|e| panic!("array chunk is not a complete JSON object ({e}): {}", ch.text));
            arr_ids.push(parsed["id"].as_str().unwrap().to_string());
        }
        assert_eq!(arr_ids, ["rec-1", "rec-2", "rec-3", "rec-4"]);

        let pretty_obj = r#"{
  "retrieval": {
    "algorithm": "hybrid_rrf",
    "k1": 1.5,
    "notes": "Balances exact keyword matching with semantic recall across documents."
  },
  "storage": {
    "format": "atomic_jsonl",
    "fsync": true,
    "notes": "Writes to a temporary file before atomically renaming into place."
  },
  "chunking": {
    "default_tokens": 384,
    "overlap": 48,
    "notes": "Preserves markdown tables, code items, session turns, and JSON records."
  }
}"#;
        let obj_doc = make_doc("json-obj", BrainDocKind::JsonData, pretty_obj);
        let obj_chunks = chunk_document(&obj_doc, 60, 8);
        assert_eq!(
            obj_chunks.len(),
            3,
            "expected 1 complete top-level entry per chunk, got {}",
            obj_chunks.len()
        );
        let sections: Vec<&str> = obj_chunks.iter().map(|c| c.section.as_str()).collect();
        assert_eq!(sections, ["retrieval", "storage", "chunking"]);
        for ch in &obj_chunks {
            assert_eq!(
                slice_by_chars(pretty_obj, ch.char_start, ch.char_end),
                ch.text
            );
            let wrapped = format!("{{{}}}", ch.text);
            assert!(
                serde_json::from_str::<serde_json::Value>(&wrapped).is_ok(),
                "object chunk is not a complete key-value entry:\n{}",
                ch.text
            );
        }
    }

    fn make_test_chunk(
        id: &str,
        doc_id: &str,
        section: &str,
        text: &str,
        char_start: usize,
        char_end: usize,
    ) -> BrainChunk {
        BrainChunk {
            id: id.to_string(),
            doc_id: doc_id.to_string(),
            doc_title: format!("Doc {doc_id}"),
            kind: BrainDocKind::Markdown,
            namespace: "work".to_string(),
            source: "obsidian".to_string(),
            source_path: Some(format!("/vault/{doc_id}.md")),
            section: section.to_string(),
            chunk_index: 0,
            total_chunks: 1,
            text: text.to_string(),
            token_estimate: estimate_tokens(text),
            char_start,
            char_end,
            tags: vec!["rag".to_string()],
            created_at: "2026-12-26T00:00:00Z".to_string(),
            content_hash: sha256_hex(text),
        }
    }

    #[test]
    fn contextualize_chunk_text_formats_thai_metadata_dedups_tags_and_is_idempotent() {
        let mut chunk = make_test_chunk(
            "chk-th-1",
            "doc-th",
            "การแบ่งส่วน > ภาษาไทย",
            "เนื้อหาส่วนต่อเนื่องของเอกสารภาษาไทย",
            0,
            37,
        );
        chunk.doc_title = "คู่มือการค้นหาข้อมูล".to_string();
        chunk.source = "obsidian".to_string();
        chunk.tags = vec![
            "rag".to_string(),
            "ไทย".to_string(),
            "RAG".to_string(),
            "   ".to_string(),
            "bm25".to_string(),
            "vector".to_string(),
            "graph".to_string(),
            "extra-ignored".to_string(),
        ];

        let enriched = contextualize_chunk_text(&chunk);
        assert_eq!(
            enriched,
            "[Doc: คู่มือการค้นหาข้อมูล | Section: การแบ่งส่วน > ภาษาไทย | Source: obsidian | Tags: rag, ไทย, bm25, vector, graph]\nเนื้อหาส่วนต่อเนื่องของเอกสารภาษาไทย"
        );

        // Calling contextualize_chunk_text on already-enriched text must be idempotent.
        chunk.text = enriched.clone();
        assert_eq!(contextualize_chunk_text(&chunk), enriched);

        // Duplicate section matching doc_title is omitted cleanly.
        let mut dup_sec = make_test_chunk("chk-dup", "doc-dup", "Architecture", "Body", 0, 4);
        dup_sec.doc_title = "Architecture".to_string();
        dup_sec.tags.clear();
        assert_eq!(
            contextualize_chunk_text(&dup_sec),
            "[Doc: Architecture | Source: obsidian]\nBody"
        );

        // Empty metadata returns text unchanged without prepending an empty bracket header.
        let mut bare = make_test_chunk("chk-bare", "doc-bare", "", "Plain body.", 0, 11);
        bare.doc_title.clear();
        bare.source.clear();
        bare.tags.clear();
        assert_eq!(contextualize_chunk_text(&bare), "Plain body.");
    }

    #[test]
    fn merge_small_adjacent_chunks_coalesces_orphans_and_respects_boundaries() {
        let c0 = make_test_chunk("c0", "doc-a", "Intro", "Alpha short note.", 0, 17);
        let c1 = make_test_chunk("c1", "doc-a", "Intro", "Beta short note.", 19, 35);
        let c2 = make_test_chunk("c2", "doc-a", "Details", "Gamma section note.", 40, 59);
        let c3 = make_test_chunk("c3", "doc-a", "Details", "Delta detail line.", 61, 79);
        let c4 = make_test_chunk("c4", "doc-b", "Details", "Other doc short.", 0, 16);

        let merged = merge_small_adjacent_chunks(vec![c0, c1, c2, c3, c4], 12, 30);
        assert_eq!(merged.len(), 3);

        assert_eq!(merged[0].doc_id, "doc-a");
        assert_eq!(merged[0].section, "Intro");
        assert_eq!(merged[0].text, "Alpha short note.\n\nBeta short note.");
        assert_eq!(merged[0].char_start, 0);
        assert_eq!(merged[0].char_end, 35);
        assert_eq!(merged[0].chunk_index, 0);
        assert_eq!(merged[0].total_chunks, 2);
        assert_eq!(merged[0].token_estimate, estimate_tokens(&merged[0].text));
        assert_eq!(merged[0].content_hash, sha256_hex(&merged[0].text));

        assert_eq!(merged[1].doc_id, "doc-a");
        assert_eq!(merged[1].section, "Details");
        assert_eq!(merged[1].text, "Gamma section note.\n\nDelta detail line.");
        assert_eq!(merged[1].char_start, 40);
        assert_eq!(merged[1].char_end, 79);
        assert_eq!(merged[1].chunk_index, 1);
        assert_eq!(merged[1].total_chunks, 2);
        assert_eq!(merged[1].token_estimate, estimate_tokens(&merged[1].text));
        assert_eq!(merged[1].content_hash, sha256_hex(&merged[1].text));

        // Different doc_id with identical section must never merge and tracks its own totals.
        assert_eq!(merged[2].doc_id, "doc-b");
        assert_eq!(merged[2].section, "Details");
        assert_eq!(merged[2].text, "Other doc short.");
        assert_eq!(merged[2].chunk_index, 0);
        assert_eq!(merged[2].total_chunks, 1);
    }

    #[test]
    fn merge_small_adjacent_chunks_respects_max_tokens_and_overlap() {
        let big = make_test_chunk(
            "cap-0",
            "doc-cap",
            "Body",
            "This chunk carries enough detailed context to exceed min tokens.",
            0,
            64,
        );
        let tiny_fit = make_test_chunk("cap-1", "doc-cap", "Body", "Tail.", 66, 71);
        let tiny_over = make_test_chunk(
            "cap-2",
            "doc-cap",
            "Body",
            "Trailing fragment over budget.",
            73,
            103,
        );

        let capped = merge_small_adjacent_chunks(vec![big, tiny_fit, tiny_over], 12, 20);
        assert_eq!(capped.len(), 2);
        assert_eq!(
            capped[0].text,
            "This chunk carries enough detailed context to exceed min tokens.\n\nTail."
        );
        assert_eq!(capped[0].char_end, 71);
        assert!(capped[0].token_estimate <= 20);
        assert_eq!(capped[0].chunk_index, 0);
        assert_eq!(capped[0].total_chunks, 2);
        assert_eq!(capped[0].content_hash, sha256_hex(&capped[0].text));

        assert_eq!(capped[1].text, "Trailing fragment over budget.");
        assert_eq!(capped[1].chunk_index, 1);
        assert_eq!(capped[1].total_chunks, 2);

        // Overlapping adjacent Thai fragments coalesce cleanly without duplicating overlap text.
        let ov0_text = "น้ำใสไหลเย็น";
        let ov1_text = "ไหลเย็นมาก";
        let ov0_len = ov0_text.chars().count();
        let ov1_start = "น้ำใส".chars().count();
        let ov1_end = ov1_start + ov1_text.chars().count();
        let ov0 = make_test_chunk("ov-0", "doc-ov", "Thai", ov0_text, 0, ov0_len);
        let ov1 = make_test_chunk("ov-1", "doc-ov", "Thai", ov1_text, ov1_start, ov1_end);

        let merged_ov = merge_small_adjacent_chunks(vec![ov0, ov1], 20, 50);
        assert_eq!(merged_ov.len(), 1);
        assert_eq!(merged_ov[0].text, "น้ำใสไหลเย็นมาก");
        assert_eq!(merged_ov[0].char_start, 0);
        assert_eq!(merged_ov[0].char_end, ov1_end);
        assert_eq!(merged_ov[0].chunk_index, 0);
        assert_eq!(merged_ov[0].total_chunks, 1);
        assert_eq!(
            merged_ov[0].token_estimate,
            estimate_tokens("น้ำใสไหลเย็นมาก")
        );
        assert_eq!(merged_ov[0].content_hash, sha256_hex("น้ำใสไหลเย็นมาก"));
    }

    #[test]
    fn extract_code_import_summary_handles_rust_python_js_ts_and_go() {
        assert!(extract_code_import_summary("", 4).is_empty());
        assert!(extract_code_import_summary("use serde::Serialize;", 0).is_empty());

        // Rust: crates, deduplication, visibility prefixes, relative paths, and comments.
        let rust_code = r#"
//! Module header
/*
 * use ignored_block::Foo;
 */
// use ignored_line::Bar;
use std::collections::HashMap;
use std::path::PathBuf;
use serde::{Deserialize, Serialize};
pub use tokio::sync::RwLock;
pub(crate) use crate::brain::types::BrainChunk;
use super::config::Settings;
use anyhow::Result;

pub fn run() {}
"#;
        assert_eq!(
            extract_code_import_summary(rust_code, 10),
            ["std", "serde", "tokio", "brain", "config", "anyhow"]
        );
        assert_eq!(
            extract_code_import_summary(rust_code, 3),
            ["std", "serde", "tokio"]
        );

        // Python: docstrings, multi-imports, aliases, relative imports, inline comments.
        let py_code = r#"
"""
Example docstring:
    import ignored_in_docstring
"""
from __future__ import annotations
import os, sys
import numpy as np  # note from "docs"
from fastapi.responses import JSONResponse
from .utils import clean_text
from . import models as m

def main():
    pass
"#;
        assert_eq!(
            extract_code_import_summary(py_code, 10),
            ["os", "sys", "numpy", "fastapi", "utils", "models"]
        );

        // JS/TS: default/named, scoped packages, node: prefix, multiline imports, side-effect.
        let ts_code = r#"
import React, { useState } from 'react';
import type { Client } from '@anthropic-ai/sdk/client';
import * as fs from "node:fs/promises";
import {
  formatDate,
  parseQuery,
} from './helpers.ts';
import 'dotenv/config';
import { fromDate } from 'date-fns';

export function app() {}
"#;
        assert_eq!(
            extract_code_import_summary(ts_code, 10),
            [
                "react",
                "@anthropic-ai/sdk",
                "fs",
                "helpers",
                "dotenv",
                "date-fns",
            ]
        );

        // Go: single-line and grouped import blocks, aliases, blank/dot imports, /vN paths.
        let go_code = r#"
package server

import "fmt"

import (
    "net/http"
    gin "github.com/gin-gonic/gin"
    _ "github.com/lib/pq"
    "github.com/go-chi/chi/v5"
)

func main() {}
"#;
        assert_eq!(
            extract_code_import_summary(go_code, 10),
            ["fmt", "net/http", "gin", "pq", "chi"]
        );
    }

    #[test]
    fn code_file_multi_chunk_appends_deduped_import_tags_preserving_offsets() {
        let rust_src = "\
use serde::{Deserialize, Serialize};
use tokio::sync::RwLock;
use axum::Router;
use sqlx::PgPool;
use anyhow::Result;

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SearchConfig {
    pub limit: usize,
    pub namespace: String,
    pub enable_graph: bool,
}

pub async fn build_router(pool: PgPool, state: RwLock<SearchConfig>) -> Router {
    let _ = (pool, state);
    Router::new()
}

pub fn validate_config(cfg: &SearchConfig) -> Result<()> {
    if cfg.limit == 0 {
        anyhow::bail!(\"limit must be positive\");
    }
    Ok(())
}
";
        let mut doc = make_doc("code-multi-imports", BrainDocKind::CodeFile, rust_src);
        doc.tags = vec!["rust".to_string(), "import:serde".to_string()];

        let chunks = chunk_document(&doc, 65, 8);
        assert!(
            chunks.len() > 1,
            "expected multi-chunk split, got {}",
            chunks.len()
        );

        for ch in &chunks {
            // Character offsets and exact slice integrity must remain intact.
            assert_eq!(slice_by_chars(rust_src, ch.char_start, ch.char_end), ch.text);
            // Existing tags are preserved and pre-existing import:serde is deduplicated.
            assert_eq!(ch.tags[0], "rust");
            assert_eq!(
                ch.tags
                    .iter()
                    .filter(|t| t.eq_ignore_ascii_case("import:serde"))
                    .count(),
                1
            );
            // Up to 4 extracted imports appended; 5th import (anyhow) is excluded.
            assert!(ch.tags.iter().any(|t| t == "import:tokio"));
            assert!(ch.tags.iter().any(|t| t == "import:axum"));
            assert!(ch.tags.iter().any(|t| t == "import:sqlx"));
            assert!(!ch.tags.iter().any(|t| t == "import:anyhow"));
        }

        // Single-chunk CodeFile must NOT receive import: tags.
        let single_chunks = chunk_document(&doc, 512, 16);
        assert_eq!(single_chunks.len(), 1);
        assert_eq!(single_chunks[0].tags, doc.tags);

        // Non-CodeFile documents (e.g. Markdown) must NOT receive import: tags.
        let md = "# Guide\n\n```rust\nuse serde::Serialize;\nuse tokio::sync::Mutex;\n```\n\n## Next\n\nMore details here for second section.\n";
        let md_doc = make_doc("md-with-code", BrainDocKind::Markdown, md);
        let md_chunks = chunk_document(&md_doc, 40, 0);
        assert!(md_chunks.len() > 1);
        for ch in &md_chunks {
            assert!(!ch.tags.iter().any(|t| t.starts_with("import:")));
        }
    }

    fn char_to_byte_map(s: &str) -> Vec<usize> {
        s.char_indices()
            .map(|(b, _)| b)
            .chain(std::iter::once(s.len()))
            .collect()
    }

    #[test]
    fn unclosed_huge_code_fence_splits_cleanly_without_panic_or_backtracking() {
        let mut md = String::with_capacity(110_000);
        md.push_str("# Unclosed Fence\n\n```rust\n");
        for i in 0..1_500usize {
            md.push_str(&format!(
                "pub fn compute_{i:04}(x: usize) -> usize {{ x.wrapping_mul(31).wrapping_add({i}) }}\n"
            ));
        }
        assert!(md.len() > 100 * 1024);

        let doc = make_doc("md-unclosed-fence", BrainDocKind::Markdown, &md);
        let chunks = chunk_document(&doc, 256, 32);
        assert!(chunks.len() > 20, "expected many chunks, got {}", chunks.len());

        let c2b = char_to_byte_map(&md);
        let total_chars = c2b.len() - 1;
        for (i, ch) in chunks.iter().enumerate() {
            assert!(!ch.text.is_empty());
            assert_eq!(ch.chunk_index, i);
            assert_eq!(ch.total_chunks, chunks.len());
            assert!(
                ch.token_estimate <= 256,
                "chunk {i} exceeded max_tokens: {}",
                ch.token_estimate
            );
            assert!(ch.char_start < ch.char_end && ch.char_end <= total_chars);
            let bs = c2b[ch.char_start];
            let be = c2b[ch.char_end];
            assert!(bs < be && be <= md.len());
            assert!(md.is_char_boundary(bs) && md.is_char_boundary(be));
            assert_eq!(&md[bs..be], ch.text);
            assert_eq!(ch.content_hash, sha256_hex(&ch.text));
        }

        // Also verify a single 100 KiB unbroken line inside an unclosed fence in a Session.
        let sess_content = format!("User: inspect\n\nAssistant:\n```rust\n{}", "x".repeat(102_400));
        let sess_doc = make_doc("sess-unclosed-fence", BrainDocKind::Session, &sess_content);
        let sess_chunks = chunk_document(&sess_doc, 256, 16);
        assert!(sess_chunks.len() > 50);
        let sess_c2b = char_to_byte_map(&sess_content);
        let sess_chars = sess_c2b.len() - 1;
        for ch in &sess_chunks {
            assert!(ch.token_estimate <= 256);
            assert!(ch.char_start < ch.char_end && ch.char_end <= sess_chars);
            let bs = sess_c2b[ch.char_start];
            let be = sess_c2b[ch.char_end];
            assert!(sess_content.is_char_boundary(bs) && sess_content.is_char_boundary(be));
            assert_eq!(&sess_content[bs..be], ch.text);
        }
    }

    #[test]
    fn unbroken_100kib_thai_and_emoji_zwj_token_splits_on_valid_grapheme_boundaries() {
        let unit = "น้ำดื่มภาษาไทย👨‍👩‍👧‍👦";
        let content = unit.repeat(1_600);
        assert!(content.len() > 100 * 1024);

        let doc = make_doc("huge-thai-emoji", BrainDocKind::PlainText, &content);
        let chunks = chunk_document(&doc, 128, 16);
        assert!(chunks.len() > 50, "expected >50 chunks, got {}", chunks.len());

        let c2b = char_to_byte_map(&content);
        let all_chars: Vec<char> = content.chars().collect();
        for (i, ch) in chunks.iter().enumerate() {
            assert!(!ch.text.is_empty());
            assert!(
                ch.token_estimate <= 128,
                "chunk {i} exceeded budget: {}",
                ch.token_estimate
            );
            assert!(ch.char_start < ch.char_end && ch.char_end <= all_chars.len());
            let bs = c2b[ch.char_start];
            let be = c2b[ch.char_end];
            assert!(bs < be && be <= content.len());
            assert!(content.is_char_boundary(bs) && content.is_char_boundary(be));
            assert_eq!(&content[bs..be], ch.text);

            let first = ch.text.chars().next().unwrap();
            let last = ch.text.chars().next_back().unwrap();
            assert!(
                !is_thai_combining_mark(first) && first != '\u{200D}',
                "chunk {i} started on combining mark or ZWJ: U+{:04X}",
                first as u32
            );
            assert_ne!(last, '\u{200D}', "chunk {i} ended on dangling ZWJ");
            if ch.char_end < all_chars.len() {
                let next_ch = all_chars[ch.char_end];
                assert!(
                    !is_thai_combining_mark(next_ch) && next_ch != '\u{200D}',
                    "chunk {i} split before combining mark or ZWJ: U+{:04X}",
                    next_ch as u32
                );
            }
            // Every ZWJ family emoji stays 100% intact across chunk boundaries.
            let family_count = ch.text.matches("👨‍👩‍👧‍👦").count();
            assert_eq!(ch.text.matches('👨').count(), family_count);
            assert_eq!(ch.text.matches('👦').count(), family_count);
        }

        // Also verify a 100 KiB unbroken ASCII token splits cleanly within budget.
        let ascii = "A".repeat(102_400);
        let ascii_doc = make_doc("huge-ascii", BrainDocKind::PlainText, &ascii);
        let ascii_chunks = chunk_document(&ascii_doc, 256, 32);
        assert!(ascii_chunks.len() > 50);
        for ch in &ascii_chunks {
            assert!(ch.token_estimate <= 256);
            assert!(ch.char_start < ch.char_end && ch.char_end <= ascii.len());
            assert!(ascii.is_char_boundary(ch.char_start) && ascii.is_char_boundary(ch.char_end));
            assert_eq!(&ascii[ch.char_start..ch.char_end], ch.text);
        }
    }

    #[test]
    fn oversized_markdown_table_header_terminates_and_respects_budget() {
        let cols = 220usize;
        let mut header = String::from("|");
        let mut separator = String::from("|");
        for c in 0..cols {
            header.push_str(&format!(" column_header_{c:03} |"));
            separator.push_str(" --- |");
        }
        let mut md = format!("# Wide Table\n\n{header}\n{separator}\n");
        for r in 0..15usize {
            md.push('|');
            for c in 0..cols {
                md.push_str(&format!(" r{r}c{c} |"));
            }
            md.push('\n');
        }
        assert!(estimate_tokens(&header) > 96);

        let doc = make_doc("md-wide-table", BrainDocKind::Markdown, &md);
        let chunks = chunk_document(&doc, 96, 16);
        assert!(chunks.len() >= 10, "expected wide table to split, got {}", chunks.len());

        let c2b = char_to_byte_map(&md);
        let total_chars = c2b.len() - 1;
        let mut total_emitted_chars = 0usize;
        for (i, ch) in chunks.iter().enumerate() {
            assert!(!ch.text.is_empty());
            assert!(
                ch.token_estimate <= 96,
                "wide table chunk {i} exceeded budget: {}",
                ch.token_estimate
            );
            assert!(ch.char_start < ch.char_end && ch.char_end <= total_chars);
            let bs = c2b[ch.char_start];
            let be = c2b[ch.char_end];
            assert!(md.is_char_boundary(bs) && md.is_char_boundary(be));
            assert_eq!(&md[bs..be], ch.text);
            total_emitted_chars += ch.text.chars().count();
        }
        // Oversized header must not be duplicated onto every row chunk.
        assert!(
            total_emitted_chars <= total_chars * 2,
            "unexpected header amplification: {total_emitted_chars} > {}",
            total_chars * 2
        );

        // Normal header with one huge 20 KiB body row also terminates cleanly within budget.
        let huge_row = format!("| R2 | {} |", "v".repeat(20_000));
        let md_big_row = format!(
            "# Mixed Table\n\n| ID | Payload |\n| --- | --- |\n| R1 | short |\n{huge_row}\n| R3 | tail |\n"
        );
        let big_row_doc = make_doc("md-big-row", BrainDocKind::Markdown, &md_big_row);
        let big_row_chunks = chunk_document(&big_row_doc, 64, 8);
        assert!(big_row_chunks.len() > 40);
        for (i, ch) in big_row_chunks.iter().enumerate() {
            assert!(
                ch.token_estimate <= 64,
                "big-row table chunk {i} exceeded budget: {}",
                ch.token_estimate
            );
            assert!(ch.char_start < ch.char_end);
        }
    }

    #[test]
    fn crlf_combining_marks_zwsp_and_nul_bytes_preserve_offset_invariants() {
        let mixed = "# หัวข้อหลัก\r\n\r\nน้ำดื่ม\u{200B}สำหรับ\0ผู้ใช้ทุกท่าน\r\nบรรทัดที่สองพร้อมสระและวรรณยุกต์\nบรรทัดที่สามต่อเนื่อง\r\n"
            .repeat(25);
        let mixed_c2b = char_to_byte_map(&mixed);
        let mixed_chars: Vec<char> = mixed.chars().collect();

        for kind in [
            BrainDocKind::PlainText,
            BrainDocKind::Markdown,
            BrainDocKind::CodeFile,
            BrainDocKind::Session,
            BrainDocKind::JsonData,
        ] {
            let doc = make_doc("mixed-ctrl", kind, &mixed);
            let chunks = chunk_document(&doc, 48, 8);
            assert!(!chunks.is_empty(), "kind {kind:?} produced zero chunks");
            for (i, ch) in chunks.iter().enumerate() {
                assert!(!ch.text.is_empty());
                assert!(ch.char_start < ch.char_end && ch.char_end <= mixed_chars.len());
                let bs = mixed_c2b[ch.char_start];
                let be = mixed_c2b[ch.char_end];
                assert!(bs < be && be <= mixed.len());
                assert!(mixed.is_char_boundary(bs) && mixed.is_char_boundary(be));
                assert_eq!(&mixed[bs..be], ch.text);
                assert_eq!(ch.token_estimate, estimate_tokens(&ch.text));
                assert_eq!(ch.content_hash, sha256_hex(&ch.text));

                let first = ch.text.chars().next().unwrap();
                assert!(
                    !is_thai_combining_mark(first),
                    "kind {kind:?} chunk {i} started with Thai combining mark U+{:04X}",
                    first as u32
                );
                if ch.char_end < mixed_chars.len() {
                    assert!(
                        !is_thai_combining_mark(mixed_chars[ch.char_end]),
                        "kind {kind:?} chunk {i} detached following Thai combining mark"
                    );
                }
                assert!(
                    !(ch.text.ends_with('\r')
                        && ch.char_end < mixed_chars.len()
                        && mixed_chars[ch.char_end] == '\n'),
                    "kind {kind:?} chunk {i} split a CRLF pair"
                );
            }
        }

        // Deeply stacked Thai combining marks (adversarial Zalgo-like chain) + ZWSP + NUL + CRLF.
        let stacked = format!(
            "ก{}\r\nข้\u{0E33}\0\u{200B}ค{}\n",
            "\u{0E48}\u{0E31}".repeat(500),
            "\u{0E49}\u{0E34}".repeat(500)
        )
        .repeat(4);
        let stacked_doc = make_doc("thai-stacked", BrainDocKind::PlainText, &stacked);
        let stacked_chunks = chunk_document(&stacked_doc, 48, 8);
        assert!(stacked_chunks.len() > 20);

        let stacked_c2b = char_to_byte_map(&stacked);
        let stacked_total_chars = stacked_c2b.len() - 1;
        for (i, ch) in stacked_chunks.iter().enumerate() {
            assert!(!ch.text.is_empty());
            assert!(
                ch.token_estimate <= 48,
                "stacked combining-mark chunk {i} exceeded budget: {}",
                ch.token_estimate
            );
            assert!(ch.char_start < ch.char_end && ch.char_end <= stacked_total_chars);
            let bs = stacked_c2b[ch.char_start];
            let be = stacked_c2b[ch.char_end];
            assert!(bs < be && be <= stacked.len());
            assert!(stacked.is_char_boundary(bs) && stacked.is_char_boundary(be));
            assert_eq!(&stacked[bs..be], ch.text);
            assert_eq!(ch.content_hash, sha256_hex(&ch.text));
        }
    }

    #[test]
    fn test_extract_code_defined_symbols_rust_python_ts_go() {
        let rust_code = r#"
use std::collections::HashMap;

pub const MAX_ITEMS: usize = 10;

pub struct SearchConfig {
    pub limit: usize,
}

impl SearchConfig {
    pub fn nested_method(&self) {}
}

pub(crate) enum IndexMode {
    Fast,
}

pub unsafe trait Ranker {
    fn trait_method(&self);
}

pub type DocId = String;

pub async fn index_docs() {}
pub const fn default_limit() -> usize { 10 }
extern "C" fn ffi_callback() {}
fn private_helper() {}
"#;
        assert_eq!(
            extract_code_defined_symbols(rust_code, ".rs"),
            [
                "SearchConfig",
                "IndexMode",
                "Ranker",
                "DocId",
                "index_docs",
                "default_limit",
                "ffi_callback",
                "private_helper",
            ]
        );

        let py_code = r"
class Pipeline:
    def run_step(self):
        pass

async def fetch_batch(urls):
    return urls

def summarize(items):
    def inner():
        pass
    return items
";
        assert_eq!(
            extract_code_defined_symbols(py_code, "PY"),
            ["Pipeline", "fetch_batch", "summarize"]
        );

        let ts_code = r"
export interface QueryOptions {
    limit: number;
}
export type ChunkId = string;
export enum Role { Admin }
export const enum Flags { Fast = 1 }
export abstract class BaseRepo {}
export default async function handleRequest() {}
export function* streamItems() {}
declare function nativeInit(): void;
export default function () {}
const type = 42;
function localHelper() {}
";
        for ext in [".ts", "tsx", ".JS", "jsx", ".mjs"] {
            assert_eq!(
                extract_code_defined_symbols(ts_code, ext),
                [
                    "QueryOptions",
                    "ChunkId",
                    "Role",
                    "Flags",
                    "BaseRepo",
                    "handleRequest",
                    "streamItems",
                    "nativeInit",
                    "localHelper",
                ]
            );
        }

        let go_code = r"
package server

type Server struct {
    addr string
}

type Store interface {
    Get(id string) string
}

type UserID = string

func NewServer() *Server { return nil }
func (s *Server) Handle() error { return nil }
func Map[T any](items []T) []T { return items }
";
        assert_eq!(
            extract_code_defined_symbols(go_code, ".GO"),
            ["Server", "Store", "UserID", "NewServer", "Handle", "Map"]
        );
    }

    #[test]
    fn test_extract_code_defined_symbols_skips_comments_and_deduplicates() {
        let rust_code = r"
// fn line_commented() {}
/// pub struct DocCommented;
/* fn inline_block_commented() {} */
/*
pub fn multiline_block_commented() {}
enum AlsoCommented {}
*/
pub fn alpha() {}
struct Beta;
pub fn alpha() {}
enum Gamma {}
struct Beta;
";
        assert_eq!(
            extract_code_defined_symbols(rust_code, "rs"),
            ["alpha", "Beta", "Gamma"]
        );

        let py_code = r#"
# def hash_commented():
"""
def triple_double_commented():
    pass
"""
'''
class TripleSingleCommented:
    pass
'''
def first():
    pass
class Second:
    pass
def first():
    pass
"#;
        assert_eq!(
            extract_code_defined_symbols(py_code, ".py"),
            ["first", "Second"]
        );

        let many: String = (0..80)
            .map(|i| format!("pub fn sym_{i}() {{}}\n"))
            .collect();
        let capped = extract_code_defined_symbols(&many, "rs");
        assert_eq!(capped.len(), 64);
        assert_eq!(capped.first().map(String::as_str), Some("sym_0"));
        assert_eq!(capped.last().map(String::as_str), Some("sym_63"));

        let at_line_cap = format!("{}pub fn at_limit() {{}}\n", "\n".repeat(4_999));
        assert_eq!(extract_code_defined_symbols(&at_line_cap, ".rs"), ["at_limit"]);

        let beyond_line_cap = format!("{}pub fn after_limit() {{}}\n", "\n".repeat(5_000));
        assert!(extract_code_defined_symbols(&beyond_line_cap, ".rs").is_empty());
    }

    #[test]
    fn test_extract_code_defined_symbols_unknown_ext_and_empty_safe() {
        for ext in ["", ".", ".rs", "py", ".ts", ".go"] {
            assert!(extract_code_defined_symbols("", ext).is_empty());
            assert!(extract_code_defined_symbols("   \n\t\r\n", ext).is_empty());
            assert!(extract_code_defined_symbols("\u{feff}", ext).is_empty());
        }

        let sample = "pub fn valid_rust() {}\ndef valid_py():\nfunction validJs() {}\nfunc validGo() {}\n";
        for ext in ["", ".", "md", ".txt", "json", ".cpp", "TOML"] {
            assert!(extract_code_defined_symbols(sample, ext).is_empty());
        }

        assert_eq!(
            extract_code_defined_symbols("\u{feff}pub fn bom_fn() {}\n", "  ..Rs  "),
            ["bom_fn"]
        );

        // Malformed / adversarial UTF-8 inputs remain panic-free.
        let malformed_rust = "pub(unclosed fn a() {}\nextern \"C fn b() {}\nfn ทดสอบ() {}\n/* unclosed\n";
        assert!(extract_code_defined_symbols(malformed_rust, "rs").is_empty());

        let malformed_go = "func (unclosed\nfunc (🔥) ValidAfterEmoji() {}\nfunc () {}\n";
        assert_eq!(
            extract_code_defined_symbols(malformed_go, "go"),
            ["ValidAfterEmoji"]
        );
    }

    #[test]
    fn short_previous_block_overlap_never_truncates_mid_word() {
        // Direct overlap helper check: full short block allowed for inter-block callers,
        // while intra-span splitting (`allow_full = false`) strictly advances.
        assert_eq!(find_overlap_start("Hello", 0, 5, 10, true), 0);
        assert_eq!(
            find_overlap_start("สวัสดี", 0, "สวัสดี".len(), 10, true),
            0
        );
        assert!(find_overlap_start("Hello", 0, 5, 10, false) > 0);

        let long_tail = "alpha beta gamma delta epsilon zeta ".repeat(10);
        for kind in [BrainDocKind::PlainText, BrainDocKind::Markdown] {
            let en_content = format!("Hello\n\n{long_tail}");
            let en_doc = make_doc("short-en", kind, &en_content);
            let en_chunks = chunk_document(&en_doc, 25, 10);
            assert!(en_chunks.len() >= 2);
            assert_eq!(en_chunks[0].text, "Hello");
            assert!(
                en_chunks[1].text.starts_with("Hello\n\n"),
                "expected intact overlap for {kind:?}, got {:?}",
                en_chunks[1].text
            );

            let th_content = format!("สวัสดี\n\n{long_tail}");
            let th_doc = make_doc("short-th", kind, &th_content);
            let th_chunks = chunk_document(&th_doc, 25, 10);
            assert!(th_chunks.len() >= 2);
            assert_eq!(th_chunks[0].text, "สวัสดี");
            assert!(
                th_chunks[1].text.starts_with("สวัสดี\n\n"),
                "expected intact Thai overlap for {kind:?}, got {:?}",
                th_chunks[1].text
            );
        }
    }
}
