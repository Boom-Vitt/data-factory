//! Canonical phrase indexing for PanyaForge's Neuro-Hippocampal Bipartite Dual-Graph.
//!
//! Seeds deterministic canonical [`HippoPhraseNode`] entries from the existing
//! [`KnowledgeGraphSnapshot`] and extracts additional salient code/config/ADR
//! identifiers, capitalized phrases, and Thai noun phrases from [`HippoPassageNode`]s.

use std::cmp::Reverse;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use std::sync::OnceLock;

use regex::Regex;
use unicode_normalization::UnicodeNormalization;

use super::types::{HippoPassageNode, HippoPhraseNode, MAX_HIPPO_PHRASES};
use crate::brain::types::{EntityType, KnowledgeGraphSnapshot};
use crate::rag::tokenizer::is_stopword;

/// Maximum Unicode scalar values retained in a canonicalized phrase.
const MAX_PHRASE_CHARS: usize = 96;

/// Maximum aliases retained per phrase node.
const MAX_ALIASES_PER_PHRASE: usize = 32;

/// Minimum Unicode scalar values required for a valid canonicalized phrase.
const MIN_PHRASE_CHARS: usize = 2;

/// Maximum combining marks retained per Thai base consonant during normalization.
const MAX_THAI_COMBINING_PER_CLUSTER: usize = 4;

/// Maximum consecutive non-Thai combining marks retained before Unicode NFC.
const MAX_CONSECUTIVE_COMBINING_MARKS: usize = 8;

/// Maximum characters scanned per passage preview to guard against pathological inputs.
const MAX_PASSAGE_SCAN_CHARS: usize = 4_096;

/// Maximum length (in Unicode scalar values) of a standalone Thai noun phrase span.
const MAX_THAI_PHRASE_CHARS: usize = 24;

/// Symbol-bearing technical identifiers preserved verbatim (lowercased).
const SPECIAL_TECH_PHRASES: &[&str] = &["c++", "g++", "c#", "f#", ".net"];

/// Curated Thai technical / second-brain noun phrases extracted even from unbroken Thai runs.
/// Sorted longest-first so compound concepts match before shorter sub-phrases.
const THAI_NOUN_LEXICON: &[&str] = &[
    "ปัญญาประดิษฐ์",
    "สถาปัตยกรรม",
    "หน่วยความจำ",
    "ความสัมพันธ์",
    "ความปลอดภัย",
    "ประสิทธิภาพ",
    "กราฟความรู้",
    "สมองที่สอง",
    "อัลกอริทึม",
    "พารามิเตอร์",
    "อินเทอร์เฟซ",
    "ความแม่นยำ",
    "การตัดสินใจ",
    "การวิเคราะห์",
    "การประมวลผล",
    "การเชื่อมต่อ",
    "เซิร์ฟเวอร์",
    "ซอฟต์แวร์",
    "ฮาร์ดแวร์",
    "เวิร์กโฟลว์",
    "ระบบค้นหา",
    "ฐานข้อมูล",
    "โครงสร้าง",
    "เครือข่าย",
    "ดาวน์โหลด",
    "ภาษาไทย",
    "แก้ไขบั๊ก",
    "ชุดข้อมูล",
    "ประเมินผล",
    "เครื่องมือ",
    "อัตโนมัติ",
    "การจัดเก็บ",
    "การออกแบบ",
    "โปรเจกต์",
    "การ์ดจอ",
    "ฟังก์ชัน",
    "ความเร็ว",
    "การเทรน",
    "เวกเตอร์",
    "เอเจนต์",
    "ความรู้",
    "ความจำ",
    "เอกสาร",
    "ตัดสินใจ",
    "สรุปผล",
    "ประมวลผล",
    "วิเคราะห์",
    "โมเดล",
    "คำสั่ง",
    "ข้อมูล",
    "บริบท",
    "บันทึก",
    "สืบค้น",
    "ดัชนี",
    "ค้นหา",
];

#[inline]
fn is_invisible_or_bidi(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'
            | '\u{2066}'..='\u{2069}'
            | '\u{FEFF}'
    )
}

#[inline]
fn is_thai_char(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

#[inline]
fn is_thai_punct(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E2F}' | '\u{0E3F}' | '\u{0E46}' | '\u{0E4F}' | '\u{0E5A}' | '\u{0E5B}'
    )
}

#[inline]
fn is_thai_word_char(ch: char) -> bool {
    is_thai_char(ch) && !is_thai_punct(ch)
}

#[inline]
fn is_thai_combining(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

#[inline]
fn is_thai_tone_mark(ch: char) -> bool {
    matches!(ch, '\u{0E48}'..='\u{0E4B}')
}

/// Strip BiDi/zero-width/non-whitespace control chars, cap stacked combining marks,
/// apply Unicode NFC, and compose Thai decomposed Sara Am (`\u{0E4D}\u{0E32}` -> `\u{0E33}`).
fn sanitize_and_nfc(raw: &str) -> String {
    sanitize_and_nfc_bounded(raw, MAX_PHRASE_CHARS * 4)
}

fn sanitize_and_nfc_bounded(raw: &str, max_input_chars: usize) -> String {
    let mut cleaned = String::with_capacity(raw.len().min(max_input_chars.saturating_mul(3)).min(512));
    let mut consecutive_combining: usize = 0;

    for ch in raw.chars().take(max_input_chars) {
        if is_invisible_or_bidi(ch) {
            continue;
        }
        if ch.is_control() {
            if matches!(ch, '\t' | '\n' | '\r' | '\x0B' | '\x0C') {
                cleaned.push(' ');
                consecutive_combining = 0;
            }
            continue;
        }
        if is_thai_combining(ch) {
            consecutive_combining += 1;
            if consecutive_combining > MAX_THAI_COMBINING_PER_CLUSTER {
                continue;
            }
        } else if unicode_normalization::char::is_combining_mark(ch) {
            consecutive_combining += 1;
            if consecutive_combining > MAX_CONSECUTIVE_COMBINING_MARKS {
                continue;
            }
        } else {
            consecutive_combining = 0;
        }
        cleaned.push(ch);
    }

    let nfc: String = if cleaned.is_ascii() {
        cleaned
    } else {
        cleaned.nfc().collect()
    };

    if !nfc.contains('\u{0E4D}') {
        return nfc;
    }

    let mut out = String::with_capacity(nfc.len());
    let mut chars = nfc.chars();
    while let Some(ch) = chars.next() {
        if ch == '\u{0E4D}' {
            let rest = chars.as_str();
            if let Some(after_aa) = rest.strip_prefix('\u{0E32}') {
                out.push('\u{0E33}');
                chars = after_aa.chars();
                continue;
            }
            let mut look = rest.chars();
            if let (Some(tone), Some('\u{0E32}')) = (look.next(), look.next()) {
                if is_thai_tone_mark(tone) {
                    out.push(tone);
                    out.push('\u{0E33}');
                    chars = look;
                    continue;
                }
            }
        }
        out.push(ch);
    }
    out
}

/// Sanitize a human-readable surface form (preserve casing while stripping BiDi/controls).
fn sanitize_surface(raw: &str) -> String {
    let cleaned = sanitize_and_nfc(raw);
    let mut collapsed = String::with_capacity(cleaned.len().min(MAX_PHRASE_CHARS * 3));
    let mut prev_ws = false;
    for ch in cleaned.trim().chars() {
        if ch.is_whitespace() {
            if !collapsed.is_empty() && !prev_ws {
                collapsed.push(' ');
                prev_ws = true;
            }
        } else {
            collapsed.push(ch);
            prev_ws = false;
        }
    }
    let trimmed = collapsed.trim().trim_matches('`').trim();
    truncate_char_safe(trimmed, MAX_PHRASE_CHARS)
}

/// Truncate `s` on a UTF-8 char boundary to at most `max_chars` Unicode scalar values,
/// avoiding splitting a trailing Thai base consonant from a dropped combining mark.
fn truncate_char_safe(s: &str, max_chars: usize) -> String {
    if max_chars == 0 {
        return String::new();
    }
    let mut iter = s.char_indices();
    let Some((mut byte_end, next_ch)) = iter.nth(max_chars) else {
        return s.to_string();
    };
    if is_thai_combining(next_ch) {
        while byte_end > 0 {
            let prev = s[..byte_end].chars().next_back();
            match prev {
                Some(c) => {
                    byte_end -= c.len_utf8();
                    if !is_thai_combining(c) {
                        break;
                    }
                }
                None => break,
            }
        }
    }
    s[..byte_end].trim_end().to_string()
}

fn is_single_char_file_ext(ext: &str) -> bool {
    matches!(ext, "c" | "h" | "r" | "m" | "s" | "v")
}

/// Returns `true` when `s` (already lowercased & trimmed) represents a file name,
/// relative path, dotfile, or repo/model slug that should preserve `/`, `.`, `_`, `-`.
fn is_file_like(s: &str) -> bool {
    if s.is_empty() || s.contains("://") || s.chars().any(char::is_whitespace) {
        return false;
    }

    if let Some((left, right)) = s.split_once('/') {
        let left_ok = left.chars().any(|c| c.is_alphanumeric() || is_thai_char(c));
        let right_ok = right
            .chars()
            .any(|c| c.is_alphanumeric() || is_thai_char(c));
        if left_ok && right_ok {
            return true;
        }
    }

    if let Some((stem, ext)) = s.rsplit_once('.') {
        let ext_valid = !ext.is_empty()
            && ext.len() <= 7
            && ext.bytes().all(|b| b.is_ascii_alphanumeric())
            && ext.as_bytes()[0].is_ascii_alphabetic()
            && (ext.len() >= 2 || is_single_char_file_ext(ext));
        if ext_valid {
            // Standard filename (e.g. `phrase_index.rs`, `cargo.toml`, `llama.cpp`, `next.js`)
            if stem.chars().any(|c| c.is_alphanumeric() || is_thai_char(c)) {
                return true;
            }
            // Dotfile (e.g. `.env`, `.gitignore`)
            if stem.is_empty() && ext.len() >= 2 && s.starts_with('.') && !s.starts_with("..") {
                return true;
            }
        }
    }

    false
}

fn trim_outer_punctuation(s: &str) -> &str {
    let keep_leading_dot = s.starts_with('.')
        && !s.starts_with("..")
        && s.as_bytes().get(1).is_some_and(u8::is_ascii_alphabetic);

    let start_trimmed = if keep_leading_dot {
        s
    } else {
        s.trim_start_matches(|c: char| !(c.is_alphanumeric() || is_thai_word_char(c)))
    };

    let tech_trimmed = start_trimmed
        .trim_end_matches(|c: char| !(c.is_alphanumeric() || is_thai_word_char(c) || matches!(c, '+' | '#')));
    if SPECIAL_TECH_PHRASES.contains(&tech_trimmed) {
        return tech_trimmed;
    }

    start_trimmed.trim_end_matches(|c: char| !(c.is_alphanumeric() || is_thai_word_char(c)))
}

/// Normalize a raw phrase or entity surface form into a deterministic UTF-8 / Thai-safe
/// canonical key.
///
/// - Trims whitespace and strips BiDi/zero-width/non-whitespace control characters.
/// - Normalizes via Unicode NFC and composes Thai decomposed Sara Am.
/// - Lowercases and collapses whitespace/underscores/hyphens cleanly while preserving
///   meaningful identifiers (`duckdb`, `postgresql`, `hipporag`), Thai phrases, special
///   tech tokens (`c++`, `c#`, `.net`), and file names/paths (`phrase_index.rs`,
///   `src/graphrag/hippo/phrase_index.rs`, `hippo_dual_graph.json`).
/// - Truncates safely on a UTF-8 char boundary to at most 96 characters.
/// - Returns an empty string if the result is only punctuation or shorter than 2 characters.
pub fn canonicalize_phrase(raw: &str) -> String {
    if raw.is_empty() {
        return String::new();
    }

    let cleaned = sanitize_and_nfc(raw).to_lowercase();
    let trimmed = cleaned.trim();
    if trimmed.is_empty() {
        return String::new();
    }

    let core = trim_outer_punctuation(trimmed);
    if core.is_empty() {
        return String::new();
    }

    if SPECIAL_TECH_PHRASES.contains(&core) {
        return core.to_string();
    }

    let mut out = String::with_capacity(core.len().min(MAX_PHRASE_CHARS * 3));

    if is_file_like(core) {
        let mut prev_slash = false;
        for ch in core.chars() {
            if ch == '/' {
                if !out.is_empty() && !prev_slash {
                    out.push('/');
                    prev_slash = true;
                }
            } else if ch.is_alphanumeric() || is_thai_word_char(ch) || matches!(ch, '.' | '_' | '-')
            {
                out.push(ch);
                prev_slash = false;
            }
        }
        while out.ends_with('/') {
            out.pop();
        }
    } else {
        let chars: Vec<char> = core.chars().collect();
        let len = chars.len();
        let mut prev_space = false;

        for (i, &ch) in chars.iter().enumerate() {
            if ch.is_alphanumeric() || is_thai_word_char(ch) {
                out.push(ch);
                prev_space = false;
            } else if ch == '.'
                && i > 0
                && i + 1 < len
                && chars[i - 1].is_ascii_alphanumeric()
                && chars[i + 1].is_ascii_alphanumeric()
            {
                // Preserve version dots and dotted identifiers (`v2.1`, `qwen2.5`, `node.js`).
                out.push('.');
                prev_space = false;
            } else if (ch == '+' || ch == '#')
                && i > 0
                && matches!(chars[i - 1], 'c' | 'g' | 'f' | '+')
                && !prev_space
            {
                out.push(ch);
            } else if (ch.is_whitespace() || matches!(ch, '_' | '-') || !ch.is_alphanumeric())
                && !out.is_empty()
                && !prev_space
            {
                out.push(' ');
                prev_space = true;
            }
        }
    }

    let truncated = truncate_char_safe(out.trim(), MAX_PHRASE_CHARS);
    let final_str = truncated
        .trim_end_matches(|c: char| c.is_whitespace() || matches!(c, '-' | '_' | '/'))
        .to_string();

    if final_str.chars().count() < MIN_PHRASE_CHARS {
        return String::new();
    }
    if !final_str
        .chars()
        .any(|c| c.is_alphanumeric() || is_thai_word_char(c))
    {
        return String::new();
    }

    final_str
}

/// Format a deterministic phrase node identifier from its canonical form.
pub fn phrase_node_id(canonical: &str) -> String {
    format!("phrase:{canonical}")
}

/// Compute smooth inverse document frequency weight for a phrase node:
/// `ln((total_passages + 1) / (doc_freq + 1)) + 1.0`.
pub fn compute_idf(total_passages: usize, doc_freq: usize) -> f64 {
    let df = if doc_freq > total_passages {
        total_passages
    } else {
        doc_freq
    };
    (((total_passages as f64) + 1.0) / ((df as f64) + 1.0)).ln() + 1.0
}

fn entity_type_specificity(entity_type: &str) -> u8 {
    match entity_type {
        "model" => 10,
        "tool" => 9,
        "file" => 8,
        "symbol" | "decision" | "bug" => 7,
        "project" | "organization" | "person" => 6,
        "url" | "tag" => 4,
        "concept" => 2,
        "phrase" => 1,
        _ => 0,
    }
}

fn kg_entity_type_label(et: EntityType) -> &'static str {
    et.as_str()
}

fn prefers_surface(candidate: &str, current: &str) -> bool {
    if current.is_empty() {
        return !candidate.is_empty();
    }
    if candidate.is_empty() {
        return false;
    }
    let cand_has_upper = candidate.chars().any(char::is_uppercase);
    let curr_has_upper = current.chars().any(char::is_uppercase);
    cand_has_upper && !curr_has_upper
}

#[derive(Debug, Clone)]
struct PhraseAccum {
    surface: String,
    canonical: String,
    aliases: BTreeSet<String>,
    extra_alias_keys: BTreeSet<String>,
    entity_type: String,
    namespaces: BTreeSet<String>,
    passage_ids: BTreeSet<String>,
    salience_tier: u8,
    kg_mentions: usize,
}

fn insert_capped_set(set: &mut BTreeSet<String>, value: String, cap: usize) {
    set.insert(value);
    while set.len() > cap {
        set.pop_last();
    }
}

impl PhraseAccum {
    fn new(surface: String, canonical: String, entity_type: String, salience_tier: u8) -> Self {
        Self {
            surface,
            canonical,
            aliases: BTreeSet::new(),
            extra_alias_keys: BTreeSet::new(),
            entity_type,
            namespaces: BTreeSet::new(),
            passage_ids: BTreeSet::new(),
            salience_tier,
            kg_mentions: 0,
        }
    }

    fn add_alias(&mut self, raw: &str) {
        let cleaned = sanitize_surface(raw);
        if cleaned.is_empty() {
            return;
        }
        let canon = canonicalize_phrase(&cleaned);
        if canon.is_empty() {
            return;
        }
        insert_capped_set(&mut self.extra_alias_keys, canon, MAX_ALIASES_PER_PHRASE);
        if cleaned != self.surface {
            insert_capped_set(&mut self.aliases, cleaned, MAX_ALIASES_PER_PHRASE);
        }
    }

    fn add_namespace(&mut self, ns: &str) {
        let trimmed = ns.trim().to_ascii_lowercase();
        if !trimmed.is_empty() {
            self.namespaces.insert(trimmed);
        }
    }
}

fn adr_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| Regex::new(r"(?i)\b(?:ADR|RFC)[-_ ]?\d{1,5}\b").expect("valid ADR regex"))
}

fn file_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?:[A-Za-z0-9_.-]+/)+[A-Za-z0-9_.-]+\.[A-Za-z0-9]{1,7}\b|\b[A-Za-z0-9_-]+\.(?:rs|ts|tsx|js|jsx|py|go|toml|json|jsonl|yaml|yml|md|sql|sh|cpp|hpp|c|h|java|kt|swift|env|cfg|ini|lock|csv)\b",
        )
        .expect("valid file regex")
    })
}

fn capitalized_phrase_regex() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"\b[A-Z][A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*(?:[ \t]+[A-Z][A-Za-z0-9]+(?:[._-][A-Za-z0-9]+)*){0,3}\b",
        )
        .expect("valid capitalized phrase regex")
    })
}

fn is_noise_allcaps(word: &str) -> bool {
    matches!(
        word,
        "IS" | "IN"
            | "ON"
            | "TO"
            | "OF"
            | "OR"
            | "AN"
            | "AS"
            | "AT"
            | "BY"
            | "IF"
            | "IT"
            | "NO"
            | "SO"
            | "UP"
            | "US"
            | "WE"
            | "THE"
            | "AND"
            | "FOR"
            | "NOT"
            | "BUT"
            | "ALL"
            | "ARE"
            | "WAS"
            | "YES"
            | "TODO"
            | "NOTE"
            | "WARN"
            | "INFO"
            | "HTTP"
            | "HTTPS"
    )
}

fn is_noise_cap_phrase(canonical: &str) -> bool {
    matches!(
        canonical,
        "the"
            | "this"
            | "that"
            | "these"
            | "those"
            | "when"
            | "where"
            | "what"
            | "which"
            | "while"
            | "with"
            | "from"
            | "into"
            | "after"
            | "before"
            | "however"
            | "therefore"
            | "also"
            | "because"
            | "although"
            | "note"
            | "summary"
            | "overview"
            | "example"
            | "section"
            | "chapter"
            | "table"
            | "figure"
            | "true"
            | "false"
            | "none"
            | "null"
    )
}

fn is_sentence_start(text: &str, byte_start: usize) -> bool {
    let prefix = text[..byte_start].trim_end();
    if prefix.is_empty() {
        return true;
    }
    matches!(
        prefix.chars().next_back(),
        Some('.' | '!' | '?' | '\n' | '\r' | ':' | '-' | '*' | '#' | '(' | '[' | '"')
    )
}

fn bound_scan_text(text: &str) -> &str {
    if text.len() <= MAX_PASSAGE_SCAN_CHARS {
        return text;
    }
    match text.char_indices().nth(MAX_PASSAGE_SCAN_CHARS) {
        Some((idx, _)) => &text[..idx],
        None => text,
    }
}

/// Extract salient candidate phrases `(surface, entity_type, salience_tier)` from a passage text.
fn extract_passage_candidates(text: &str, in_title: bool, out: &mut Vec<(String, &'static str, u8)>) {
    let bounded = bound_scan_text(text);
    if bounded.trim().is_empty() {
        return;
    }

    // 1. Backticked code / config / file / ADR identifiers (skip fenced ``` blocks).
    let bytes = bounded.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'`' {
            let mut ticks = 0;
            while i + ticks < bytes.len() && bytes[i + ticks] == b'`' {
                ticks += 1;
            }
            if ticks >= 2 {
                i += ticks;
                continue;
            }
            let start = i + 1;
            let limit = (start + 128).min(bytes.len());
            let mut end = None;
            let mut j = start;
            while j < limit {
                if bytes[j] == b'\n' || bytes[j] == b'\r' {
                    break;
                }
                if bytes[j] == b'`' {
                    end = Some(j);
                    break;
                }
                j += 1;
            }
            if let Some(close) = end {
                let inner = bounded[start..close].trim();
                let word_count = inner.split_whitespace().count();
                if !inner.is_empty() && word_count <= 4 && !inner.contains("://") {
                    let lower = inner.to_ascii_lowercase();
                    let etype = if adr_regex().is_match(inner) {
                        "decision"
                    } else if is_file_like(&lower) {
                        "file"
                    } else {
                        "symbol"
                    };
                    out.push((inner.to_string(), etype, 4));
                }
                i = close + 1;
                continue;
            }
        }
        i += 1;
    }

    // 2. ADR / RFC identifiers.
    for m in adr_regex().find_iter(bounded) {
        out.push((m.as_str().to_string(), "decision", 4));
    }

    // 3. File paths and config filenames.
    for m in file_regex().find_iter(bounded) {
        let s = m.as_str();
        if !s.contains("://") {
            out.push((s.to_string(), "file", 3));
        }
    }

    // 4. Salient capitalized English phrases, acronyms, and CamelCase tech identifiers.
    for m in capitalized_phrase_regex().find_iter(bounded) {
        let raw_match = m.as_str();
        let canon = canonicalize_phrase(raw_match);
        if canon.is_empty() || is_stopword(&canon) || is_noise_cap_phrase(&canon) {
            continue;
        }
        let is_multi_word = canon.contains(' ');
        if is_multi_word {
            // Skip multi-word match if every token is a stopword.
            if canon.split_whitespace().all(|w| is_stopword(w) || is_noise_cap_phrase(w)) {
                continue;
            }
            out.push((raw_match.to_string(), "phrase", if in_title { 3 } else { 2 }));
        } else {
            let has_internal_upper = raw_match.chars().skip(1).any(char::is_uppercase);
            let has_digit = raw_match.chars().any(|c| c.is_ascii_digit());
            let is_acronym = raw_match.len() >= 2
                && raw_match.len() <= 12
                && raw_match
                    .chars()
                    .all(|c| c.is_ascii_uppercase() || c.is_ascii_digit());
            if is_acronym && is_noise_allcaps(raw_match) {
                continue;
            }
            let mid_sentence = !is_sentence_start(bounded, m.start());
            if in_title || has_internal_upper || has_digit || is_acronym || mid_sentence {
                let tier = if has_internal_upper || is_acronym || in_title {
                    3
                } else {
                    1
                };
                out.push((raw_match.to_string(), "phrase", tier));
            }
        }
    }

    // 5. Salient Thai noun phrases (lexicon terms inside any Thai run + bounded standalone runs).
    let normalized = sanitize_and_nfc_bounded(bounded, MAX_PASSAGE_SCAN_CHARS);
    let mut run_start: Option<usize> = None;
    for (idx, ch) in normalized.char_indices() {
        if is_thai_word_char(ch) {
            if run_start.is_none() {
                run_start = Some(idx);
            }
        } else if let Some(start) = run_start.take() {
            extract_thai_run_phrases(&normalized[start..idx], in_title, out);
        }
    }
    if let Some(start) = run_start {
        extract_thai_run_phrases(&normalized[start..], in_title, out);
    }
}

fn contains_thai_term_at_cluster_boundary(run: &str, term: &str) -> bool {
    let mut search_from = 0;
    while let Some(rel) = run[search_from..].find(term) {
        let start = search_from + rel;
        let end = start + term.len();
        let next_is_combining = run[end..]
            .chars()
            .next()
            .is_some_and(is_thai_combining);
        if !next_is_combining {
            return true;
        }
        match run[start..].chars().next() {
            Some(ch) => search_from = start + ch.len_utf8(),
            None => break,
        }
    }
    false
}

fn extract_thai_run_phrases(
    run: &str,
    in_title: bool,
    out: &mut Vec<(String, &'static str, u8)>,
) {
    let char_len = run.chars().count();
    if char_len < MIN_PHRASE_CHARS {
        return;
    }

    let mut matched_lexicon = false;
    for &term in THAI_NOUN_LEXICON {
        if run.len() >= term.len() && contains_thai_term_at_cluster_boundary(run, term) {
            out.push((term.to_string(), "concept", if in_title { 3 } else { 2 }));
            matched_lexicon = true;
        }
    }

    if char_len <= MAX_THAI_PHRASE_CHARS && !is_stopword(run) {
        let tier = if in_title {
            3
        } else if matched_lexicon {
            1
        } else {
            2
        };
        out.push((run.to_string(), "phrase", tier));
    }
}

/// Check if `needle` (space-delimited canonical phrase) appears in `haystack` (canonicalized text)
/// aligned on space boundaries.
fn contains_phrase_word_aligned(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() || haystack.len() < needle.len() {
        return false;
    }
    let bytes = haystack.as_bytes();
    let mut offset = 0;
    while let Some(rel) = haystack[offset..].find(needle) {
        let start = offset + rel;
        let end = start + needle.len();
        let left_ok = start == 0 || bytes[start - 1] == b' ';
        let right_ok = end == bytes.len() || bytes[end] == b' ';
        if left_ok && right_ok {
            return true;
        }
        offset = start + 1;
        while offset < bytes.len() && !haystack.is_char_boundary(offset) {
            offset += 1;
        }
    }
    false
}

/// Normalize passage text into a space-delimited lowercase searchable buffer for
/// fast O(tokens) KG phrase matching.
fn normalize_passage_search_text(doc_title: &str, preview: &str) -> String {
    let mut combined = String::with_capacity(
        (doc_title.len() + preview.len() + 1).min(MAX_PASSAGE_SCAN_CHARS * 2),
    );
    combined.push_str(bound_scan_text(doc_title));
    combined.push(' ');
    combined.push_str(bound_scan_text(preview));

    let cleaned = sanitize_and_nfc_bounded(&combined, MAX_PASSAGE_SCAN_CHARS * 2).to_lowercase();
    let mut out = String::with_capacity(cleaned.len());
    let mut prev_space = false;

    for ch in cleaned.chars() {
        if ch.is_alphanumeric() || is_thai_word_char(ch) || matches!(ch, '.' | '/' | '+' | '#') {
            out.push(ch);
            prev_space = false;
        } else if !out.is_empty() && !prev_space {
            out.push(' ');
            prev_space = true;
        }
    }
    out.trim_end().to_string()
}

/// Build the canonical phrase index and alias lookup map for the HippoRAG bipartite dual-graph.
///
/// - Seeds canonical [`HippoPhraseNode`]s from `kg.entities`, merging canonical duplicates,
///   collecting sorted unique `aliases` and `namespaces`, and preserving the most specific
///   `entity_type`.
/// - Extracts salient backticked code/config/ADR identifiers, file paths, capitalized phrases,
///   and Thai noun phrases from `passages` up to [`MAX_HIPPO_PHRASES`].
/// - Populates `alias_to_phrase_id` mapping every canonicalized surface form and alias to its
///   deterministic `phrase_id`.
/// - Returns `(phrases, alias_to_phrase_id)` where `phrases` is deterministically sorted by
///   `id` ascending with `idf_weight = compute_idf(passages.len(), node.doc_freq)`.
pub fn build_phrase_index(
    kg: &KnowledgeGraphSnapshot,
    passages: &[HippoPassageNode],
) -> (Vec<HippoPhraseNode>, BTreeMap<String, String>) {
    if kg.entities.is_empty() && passages.is_empty() {
        return (Vec::new(), BTreeMap::new());
    }

    let chunk_to_passage: HashMap<&str, usize> = passages
        .iter()
        .enumerate()
        .map(|(idx, p)| (p.chunk_id.as_str(), idx))
        .collect();

    // Sort KG entity indices deterministically by salience before merging/capping.
    let mut kg_order: Vec<usize> = (0..kg.entities.len()).collect();
    kg_order.sort_by(|&a, &b| {
        let ea = &kg.entities[a];
        let eb = &kg.entities[b];
        Reverse(ea.mention_count)
            .cmp(&Reverse(eb.mention_count))
            .then_with(|| Reverse(ea.degree).cmp(&Reverse(eb.degree)))
            .then_with(|| ea.canonical_key.cmp(&eb.canonical_key))
            .then_with(|| ea.id.cmp(&eb.id))
    });

    let mut phrases_map: BTreeMap<String, PhraseAccum> = BTreeMap::new();

    // Phase 1: Seed and merge canonical phrases from KG entities.
    for idx in kg_order {
        let entity = &kg.entities[idx];
        let mut canonical = canonicalize_phrase(&entity.name);
        if canonical.is_empty() {
            canonical = canonicalize_phrase(&entity.canonical_key);
        }
        if canonical.is_empty() {
            continue;
        }

        let is_existing = phrases_map.contains_key(&canonical);
        if !is_existing && phrases_map.len() >= MAX_HIPPO_PHRASES {
            continue;
        }

        let surface_clean = {
            let s = sanitize_surface(&entity.name);
            if s.is_empty() {
                canonical.clone()
            } else {
                s
            }
        };
        let etype = kg_entity_type_label(entity.entity_type).to_string();

        let entry = phrases_map.entry(canonical.clone()).or_insert_with(|| {
            PhraseAccum::new(surface_clean.clone(), canonical.clone(), etype.clone(), 5)
        });

        // Merge duplicate entity metadata deterministically.
        if entity.mention_count > entry.kg_mentions
            || (entity.mention_count == entry.kg_mentions
                && prefers_surface(&surface_clean, &entry.surface))
        {
            if !entry.surface.is_empty() && entry.surface != surface_clean {
                let prev = entry.surface.clone();
                insert_capped_set(&mut entry.aliases, prev, MAX_ALIASES_PER_PHRASE);
            }
            entry.surface = surface_clean.clone();
            entry.aliases.remove(&entry.surface);
        } else if surface_clean != entry.surface {
            insert_capped_set(&mut entry.aliases, surface_clean, MAX_ALIASES_PER_PHRASE);
        }

        entry.kg_mentions = entry.kg_mentions.saturating_add(entity.mention_count);

        if entity_type_specificity(&etype) > entity_type_specificity(&entry.entity_type) {
            entry.entity_type = etype;
        }

        let ck_canon = canonicalize_phrase(&entity.canonical_key);
        if !ck_canon.is_empty() {
            entry.extra_alias_keys.insert(ck_canon);
        }
        for alias in &entity.aliases {
            entry.add_alias(alias);
        }
        for ns in &entity.namespaces {
            entry.add_namespace(ns);
        }
        for chunk_id in &entity.source_chunk_ids {
            if let Some(&p_idx) = chunk_to_passage.get(chunk_id.as_str()) {
                let p = &passages[p_idx];
                entry.passage_ids.insert(p.id.clone());
                entry.add_namespace(&p.namespace);
            }
        }
    }

    // Build fast lookup tables for KG-seeded phrases & aliases so passage mentions link
    // directly into existing KG phrases in O(tokens_per_passage).
    let mut kg_alias_to_canon: HashMap<String, String> = HashMap::new();
    for canon in phrases_map.keys() {
        kg_alias_to_canon.insert(canon.clone(), canon.clone());
    }
    for (canon, acc) in &phrases_map {
        for alias_key in &acc.extra_alias_keys {
            kg_alias_to_canon
                .entry(alias_key.clone())
                .or_insert_with(|| canon.clone());
        }
    }

    let mut single_word_lookup: HashMap<String, Vec<String>> = HashMap::new();
    let mut multi_word_by_first: HashMap<String, Vec<(String, String)>> = HashMap::new();
    let mut thai_by_prefix: HashMap<(char, char), Vec<(String, String)>> = HashMap::new();

    for (surface_key, target_canon) in &kg_alias_to_canon {
        if surface_key.chars().any(is_thai_word_char) {
            let mut chars = surface_key.chars();
            if let (Some(c0), Some(c1)) = (chars.next(), chars.next()) {
                thai_by_prefix
                    .entry((c0, c1))
                    .or_default()
                    .push((surface_key.clone(), target_canon.clone()));
            }
        }
        if let Some((first_word, _)) = surface_key.split_once(' ') {
            multi_word_by_first
                .entry(first_word.to_string())
                .or_default()
                .push((surface_key.clone(), target_canon.clone()));
        } else {
            single_word_lookup
                .entry(surface_key.clone())
                .or_default()
                .push(target_canon.clone());
        }
    }

    // Phase 2: Scan passages to match KG phrases and extract new salient passage phrases.
    let mut passage_candidates: BTreeMap<String, PhraseAccum> = BTreeMap::new();
    let mut raw_extracted: Vec<(String, &'static str, u8)> = Vec::new();
    let mut seen_words: HashSet<String> = HashSet::new();

    for passage in passages {
        let search_buf = normalize_passage_search_text(&passage.doc_title, &passage.preview);
        seen_words.clear();

        for tok in &passage.tokens {
            let c = canonicalize_phrase(tok);
            if !c.is_empty() {
                seen_words.insert(c);
            }
        }
        for w in search_buf.split_whitespace() {
            seen_words.insert(w.to_string());
        }

        // Match single-word and multi-word KG phrases/aliases against this passage.
        for word in &seen_words {
            if let Some(targets) = single_word_lookup.get(word) {
                for target_canon in targets {
                    if let Some(acc) = phrases_map.get_mut(target_canon) {
                        acc.passage_ids.insert(passage.id.clone());
                        acc.add_namespace(&passage.namespace);
                    }
                }
            }
            if let Some(multi_list) = multi_word_by_first.get(word) {
                for (phrase_key, target_canon) in multi_list {
                    if contains_phrase_word_aligned(&search_buf, phrase_key) {
                        if let Some(acc) = phrases_map.get_mut(target_canon) {
                            acc.passage_ids.insert(passage.id.clone());
                            acc.add_namespace(&passage.namespace);
                        }
                    }
                }
            }
        }

        // Match Thai KG phrases inside unbroken Thai runs using 2-char prefix buckets.
        if !thai_by_prefix.is_empty() && search_buf.chars().any(is_thai_word_char) {
            let mut prev_pair: Option<(usize, char)> = None;
            for (byte_idx, ch) in search_buf.char_indices() {
                if let Some((prev_idx, prev_ch)) = prev_pair {
                    if is_thai_word_char(prev_ch) && is_thai_word_char(ch) {
                        if let Some(entries) = thai_by_prefix.get(&(prev_ch, ch)) {
                            let tail = &search_buf[prev_idx..];
                            for (thai_key, target_canon) in entries {
                                if let Some(after) = tail.strip_prefix(thai_key.as_str()) {
                                    let next_comb =
                                        after.chars().next().is_some_and(is_thai_combining);
                                    if !next_comb {
                                        if let Some(acc) = phrases_map.get_mut(target_canon) {
                                            acc.passage_ids.insert(passage.id.clone());
                                            acc.add_namespace(&passage.namespace);
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
                prev_pair = Some((byte_idx, ch));
            }
        }

        // Extract salient phrases from title, preview, and optional source_path.
        raw_extracted.clear();
        if let Some(path) = &passage.source_path {
            let trimmed = path.trim();
            if !trimmed.is_empty() && !trimmed.contains("://") {
                raw_extracted.push((trimmed.to_string(), "file", 3));
            }
        }
        extract_passage_candidates(&passage.doc_title, true, &mut raw_extracted);
        extract_passage_candidates(&passage.preview, false, &mut raw_extracted);

        for (raw_surface, etype, tier) in &raw_extracted {
            let canon = canonicalize_phrase(raw_surface);
            if canon.is_empty() || is_stopword(&canon) {
                continue;
            }
            let clean_surface = {
                let s = sanitize_surface(raw_surface);
                if s.is_empty() {
                    canon.clone()
                } else {
                    s
                }
            };

            // Link directly to an existing KG-seeded phrase when matched by canonical or alias.
            if let Some(target_canon) = kg_alias_to_canon.get(&canon) {
                if let Some(acc) = phrases_map.get_mut(target_canon) {
                    acc.passage_ids.insert(passage.id.clone());
                    acc.add_namespace(&passage.namespace);
                    if clean_surface != acc.surface {
                        acc.add_alias(&clean_surface);
                    }
                    continue;
                }
            }

            let entry = passage_candidates
                .entry(canon.clone())
                .or_insert_with(|| {
                    PhraseAccum::new(clean_surface.clone(), canon.clone(), (*etype).to_string(), *tier)
                });
            if *tier > entry.salience_tier {
                entry.salience_tier = *tier;
            }
            if entity_type_specificity(etype) > entity_type_specificity(&entry.entity_type) {
                entry.entity_type = (*etype).to_string();
            }
            if prefers_surface(&clean_surface, &entry.surface) {
                let prev = entry.surface.clone();
                entry.surface = clean_surface.clone();
                if prev != entry.surface {
                    insert_capped_set(&mut entry.aliases, prev, MAX_ALIASES_PER_PHRASE);
                }
                entry.aliases.remove(&entry.surface);
            } else if clean_surface != entry.surface {
                insert_capped_set(&mut entry.aliases, clean_surface, MAX_ALIASES_PER_PHRASE);
            }
            entry.passage_ids.insert(passage.id.clone());
            entry.add_namespace(&passage.namespace);
        }
    }

    // Phase 3: Admit top salient passage-extracted phrases up to MAX_HIPPO_PHRASES.
    let remaining_slots = MAX_HIPPO_PHRASES.saturating_sub(phrases_map.len());
    if remaining_slots > 0 && !passage_candidates.is_empty() {
        let mut ranked: Vec<PhraseAccum> = passage_candidates.into_values().collect();
        ranked.sort_by(|a, b| {
            Reverse(a.salience_tier)
                .cmp(&Reverse(b.salience_tier))
                .then_with(|| Reverse(a.passage_ids.len()).cmp(&Reverse(b.passage_ids.len())))
                .then_with(|| a.canonical.cmp(&b.canonical))
        });
        for acc in ranked.into_iter().take(remaining_slots) {
            phrases_map.entry(acc.canonical.clone()).or_insert(acc);
        }
    }

    // Phase 4: Materialize deterministic sorted Vec<HippoPhraseNode> and alias_to_phrase_id.
    let total_passages = passages.len();
    let mut nodes: Vec<HippoPhraseNode> = Vec::with_capacity(phrases_map.len());
    let mut pending_aliases: Vec<(String, Vec<String>)> = Vec::with_capacity(phrases_map.len());

    for (canonical, mut acc) in phrases_map {
        let id = phrase_node_id(&canonical);
        let doc_freq = acc.passage_ids.len();
        let idf_weight = compute_idf(total_passages, doc_freq);

        acc.aliases.remove(&acc.surface);
        let aliases: Vec<String> = acc.aliases.into_iter().take(MAX_ALIASES_PER_PHRASE).collect();
        let namespaces: Vec<String> = acc.namespaces.into_iter().collect();
        let passage_ids: Vec<String> = acc.passage_ids.into_iter().collect();

        let mut alias_keys: Vec<String> = Vec::new();
        let surf_canon = canonicalize_phrase(&acc.surface);
        if !surf_canon.is_empty() {
            alias_keys.push(surf_canon);
        }
        for alias in &aliases {
            let ac = canonicalize_phrase(alias);
            if !ac.is_empty() {
                alias_keys.push(ac);
            }
        }
        for extra in acc.extra_alias_keys {
            if !extra.is_empty() {
                alias_keys.push(extra);
            }
        }
        pending_aliases.push((id.clone(), alias_keys));

        nodes.push(HippoPhraseNode {
            id,
            surface: acc.surface,
            canonical,
            aliases,
            entity_type: acc.entity_type,
            doc_freq,
            idf_weight,
            namespaces,
            passage_ids,
            degree: 0,
        });
    }

    nodes.sort_by(|a, b| a.id.cmp(&b.id));

    let mut alias_to_phrase_id: BTreeMap<String, String> = BTreeMap::new();
    // Primary canonical keys always own their exact canonical mapping.
    for node in &nodes {
        alias_to_phrase_id.insert(node.canonical.clone(), node.id.clone());
    }
    // Secondary surface forms & aliases fill in without clobbering primary canonical keys.
    pending_aliases.sort_by(|a, b| a.0.cmp(&b.0));
    for (phrase_id, alias_keys) in pending_aliases {
        for key in alias_keys {
            alias_to_phrase_id
                .entry(key)
                .or_insert_with(|| phrase_id.clone());
        }
    }

    (nodes, alias_to_phrase_id)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::types::GraphEntity;

    #[allow(clippy::too_many_arguments)]
    fn sample_entity(
        id: &str,
        name: &str,
        canonical_key: &str,
        entity_type: EntityType,
        aliases: &[&str],
        namespaces: &[&str],
        source_chunk_ids: &[&str],
        mention_count: usize,
    ) -> GraphEntity {
        GraphEntity {
            id: id.to_string(),
            name: name.to_string(),
            canonical_key: canonical_key.to_string(),
            entity_type,
            aliases: aliases.iter().map(|s| (*s).to_string()).collect(),
            description: String::new(),
            namespaces: namespaces.iter().map(|s| (*s).to_string()).collect(),
            source_doc_ids: Vec::new(),
            source_chunk_ids: source_chunk_ids.iter().map(|s| (*s).to_string()).collect(),
            mention_count,
            degree: 0,
            pagerank: 0.0,
            community_id: None,
            first_seen: String::new(),
            last_seen: String::new(),
        }
    }

    fn sample_passage(
        chunk_id: &str,
        doc_title: &str,
        source_path: Option<&str>,
        namespace: &str,
        preview: &str,
        tokens: &[&str],
    ) -> HippoPassageNode {
        HippoPassageNode {
            id: format!("passage:{chunk_id}"),
            chunk_id: chunk_id.to_string(),
            doc_id: format!("doc:{chunk_id}"),
            doc_title: doc_title.to_string(),
            source_path: source_path.map(str::to_string),
            namespace: namespace.to_string(),
            preview: preview.to_string(),
            tokens: tokens.iter().map(|s| (*s).to_string()).collect(),
            token_count: tokens.len(),
            timestamp: None,
            phrase_ids: Vec::new(),
            is_superseded: false,
        }
    }

    #[test]
    fn canonicalize_english_identifiers_files_and_truncation() {
        assert_eq!(canonicalize_phrase("  DuckDB  "), "duckdb");
        assert_eq!(canonicalize_phrase("PostgreSQL"), "postgresql");
        assert_eq!(canonicalize_phrase("HippoRAG"), "hipporag");
        assert_eq!(
            canonicalize_phrase("  Knowledge___Graph---Engine  "),
            "knowledge graph engine"
        );
        assert_eq!(
            canonicalize_phrase("src/graphrag/hippo/phrase_index.rs"),
            "src/graphrag/hippo/phrase_index.rs"
        );
        assert_eq!(
            canonicalize_phrase("`hippo_dual_graph.json`"),
            "hippo_dual_graph.json"
        );
        assert_eq!(canonicalize_phrase("Cargo.toml"), "cargo.toml");
        assert_eq!(canonicalize_phrase("C++"), "c++");
        assert_eq!(canonicalize_phrase(".NET"), ".net");

        // Punctuation-only and <2 chars yield empty string.
        assert_eq!(canonicalize_phrase(""), "");
        assert_eq!(canonicalize_phrase("   "), "");
        assert_eq!(canonicalize_phrase("!!!---___..."), "");
        assert_eq!(canonicalize_phrase("a"), "");
        assert_eq!(canonicalize_phrase("ก"), "");

        // Safe UTF-8 truncation at max 96 chars.
        let long_ascii = "a".repeat(140);
        assert_eq!(canonicalize_phrase(&long_ascii).chars().count(), 96);
        let long_thai = "กข".repeat(80);
        let trunc_thai = canonicalize_phrase(&long_thai);
        assert!(trunc_thai.chars().count() <= 96);
        assert!(trunc_thai.chars().count() >= 94);
    }

    #[test]
    fn canonicalize_thai_nfc_and_bidi_stripping() {
        // Strip BiDi overrides, isolates, ZWSP, and BOM without corrupting words.
        assert_eq!(
            canonicalize_phrase("\u{202E}Duck\u{200B}DB\u{FEFF}"),
            "duckdb"
        );
        assert_eq!(
            canonicalize_phrase("\u{2066}กราฟ\u{200B}ความรู้\u{2069}   ภาษาไทย\u{202E}"),
            "กราฟความรู้ ภาษาไทย"
        );
        assert_eq!(canonicalize_phrase("\u{200B}\u{202E}\u{FEFF}"), "");

        // Thai NFD Sara Am composition matches NFC form.
        let nfc = "คำสั่งภาษาไทย";
        let nfd = "ค\u{0E4D}\u{0E32}สั่งภาษาไทย";
        assert_eq!(canonicalize_phrase(nfc), canonicalize_phrase(nfd));
        assert_eq!(canonicalize_phrase("น\u{0E4D}\u{0E49}\u{0E32}"), "น้ำ");
    }

    #[test]
    fn phrase_id_and_compute_idf_formula() {
        assert_eq!(phrase_node_id("duckdb"), "phrase:duckdb");
        assert!((compute_idf(0, 0) - 1.0).abs() < 1e-12);
        assert!((compute_idf(10, 10) - 1.0).abs() < 1e-12);
        let expected = (11.0_f64 / 2.0_f64).ln() + 1.0;
        assert!((compute_idf(10, 1) - expected).abs() < 1e-12);
        assert!(compute_idf(10, 1) > compute_idf(10, 5));
    }

    #[test]
    fn build_phrase_index_empty_inputs() {
        let (phrases, alias_map) = build_phrase_index(&KnowledgeGraphSnapshot::default(), &[]);
        assert!(phrases.is_empty());
        assert!(alias_map.is_empty());
    }

    #[test]
    fn build_phrase_index_merges_duplicates_aliases_and_extracts_thai_and_english() {
        let kg = KnowledgeGraphSnapshot {
            version: 1,
            built_at: "2026-01-01T00:00:00Z".to_string(),
            entities: vec![
                sample_entity(
                    "ent:1",
                    "PostgreSQL",
                    "postgresql",
                    EntityType::Tool,
                    &["Postgres", "PG"],
                    &["work"],
                    &["c1"],
                    5,
                ),
                sample_entity(
                    "ent:2",
                    "postgresql",
                    "postgresql",
                    EntityType::Concept,
                    &["Postgres", "PostgreSQL DB"],
                    &["research", "work"],
                    &[],
                    2,
                ),
                sample_entity(
                    "ent:3",
                    "กราฟความรู้",
                    "กราฟความรู้",
                    EntityType::Concept,
                    &["Knowledge Graph"],
                    &["default"],
                    &[],
                    3,
                ),
            ],
            ..KnowledgeGraphSnapshot::default()
        };

        let passages = vec![
            sample_passage(
                "c1",
                "Migration to DuckDB and Postgres",
                Some("src/graphrag/hippo/phrase_index.rs"),
                "work",
                "Per ADR-041 we store `hippo_dual_graph.json` using Personalized PageRank and DuckDB alongside Postgres.",
                &["migration", "duckdb", "postgres", "hippo_dual_graph.json"],
            ),
            sample_passage(
                "c2",
                "ระบบกราฟความรู้ภาษาไทย",
                None,
                "research",
                "ระบบนี้ใช้กราฟความรู้และฐานข้อมูลเวกเตอร์เพื่อค้นหาข้อมูลด้วย HippoRAG",
                &["กราฟความรู้", "ฐานข้อมูล", "เวกเตอร์", "hipporag"],
            ),
        ];

        let (phrases, alias_map) = build_phrase_index(&kg, &passages);

        // Deterministic ascending sort by phrase ID.
        for pair in phrases.windows(2) {
            assert!(pair[0].id < pair[1].id, "phrases must be sorted by id");
        }

        // Duplicate KG entities merged into one PostgreSQL node preserving `tool` and sorted unique aliases/namespaces.
        let pg = phrases
            .iter()
            .find(|p| p.id == "phrase:postgresql")
            .expect("postgresql phrase should exist");
        assert_eq!(pg.surface, "PostgreSQL");
        assert_eq!(pg.entity_type, "tool");
        assert_eq!(pg.namespaces, vec!["research".to_string(), "work".to_string()]);
        assert!(pg.aliases.contains(&"Postgres".to_string()));
        assert!(pg.aliases.contains(&"PG".to_string()));
        assert!(pg.aliases.contains(&"PostgreSQL DB".to_string()));
        assert_eq!(pg.doc_freq, 1);
        assert!((pg.idf_weight - compute_idf(2, 1)).abs() < 1e-12);

        // Alias lookup resolves canonicals and aliases.
        assert_eq!(alias_map.get("postgresql").map(String::as_str), Some("phrase:postgresql"));
        assert_eq!(alias_map.get("postgres").map(String::as_str), Some("phrase:postgresql"));
        assert_eq!(alias_map.get("pg").map(String::as_str), Some("phrase:postgresql"));
        assert_eq!(
            alias_map.get("knowledge graph").map(String::as_str),
            Some("phrase:กราฟความรู้")
        );

        // Passage-extracted code/file/ADR/capitalized/Thai phrases exist with accurate IDF.
        assert!(phrases.iter().any(|p| p.id == "phrase:hippo_dual_graph.json"));
        assert!(phrases
            .iter()
            .any(|p| p.id == "phrase:src/graphrag/hippo/phrase_index.rs"));
        assert!(phrases.iter().any(|p| p.id == "phrase:adr 041"));
        assert!(phrases.iter().any(|p| p.id == "phrase:duckdb"));
        assert!(phrases.iter().any(|p| p.id == "phrase:hipporag"));
        assert!(phrases.iter().any(|p| p.id == "phrase:ฐานข้อมูล"));
        assert!(phrases.iter().any(|p| p.id == "phrase:กราฟความรู้"));
    }
}
