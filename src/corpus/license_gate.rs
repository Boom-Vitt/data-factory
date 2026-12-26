//! Pure-Rust License & Distillation Safety Gate for PanyaForge.
//!
//! Enforces PanyaForge's zero-taint corpus policy before fine-tuning or dataset
//! export, aligning with `catalog/DISTILLATION_AUDIT.md` and `corpus_factory.py`:
//! - Permissive commercial-safe licenses (`MIT`, `Apache-2.0`, `BSD-*`, `CC0-1.0`,
//!   `CC-BY-4.0/3.0`, `Unlicense`, `ISC`, `Public Domain`, `ODC-BY`, etc.) are
//!   approved for commercial weight fine-tuning and RAG.
//! - Copyleft / ShareAlike licenses (`CC-BY-SA-*`, `GPL-*`, `AGPL-*`, `LGPL-*`,
//!   `MPL-2.0`, `ODbL`) are held for RAG-only by default and require explicit
//!   `allow_share_alike = true` for fine-tuning.
//! - Non-Commercial / research-only licenses (`CC-BY-NC*`, `Llama-*`,
//!   `non-commercial`, `research-only`, `academic-only`) are blocked unless
//!   `allow_non_commercial = true`.
//! - Distillation taint / weight-trap markers (`gpt-4 generated`, `openai terms`,
//!   `claude output`, `no-distillation`, `do not train`, `no-derivative`,
//!   `cc-by-nd`, `weight-trap`, `proprietary`) ALWAYS flag
//!   `distillation_taint_risk = true`, downgrade to `RagOnly` or `Quarantined`,
//!   and NEVER allow commercial weight fine-tuning.

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use unicode_normalization::UnicodeNormalization;

/// Classification tier assigned to a dataset by the license safety gate.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LicenseTier {
    FreeCommercial,
    ShareAlike,
    NonCommercial,
    RagOnly,
    Quarantined,
    Unknown,
}

fn default_target_use() -> String {
    "finetune_weights".to_string()
}

/// Input request for evaluating a single dataset against the license gate.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseCheckRequest {
    pub dataset_name: String,
    pub license: String,
    #[serde(default)]
    pub notes: Option<String>,
    #[serde(default)]
    pub allow_share_alike: bool,
    #[serde(default)]
    pub allow_non_commercial: bool,
    /// Intended usage: `"finetune_weights"` or `"rag_only"`.
    #[serde(default = "default_target_use")]
    pub target_use: String,
}

/// Bilingual decision returned by [`evaluate_license_gate`].
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct LicenseDecision {
    pub dataset_name: String,
    pub normalized_license: String,
    pub tier: LicenseTier,
    pub allowed_for_training: bool,
    pub allowed_for_rag: bool,
    pub distillation_taint_risk: bool,
    pub reason_en: String,
    pub reason_th: String,
}

const FREE_COMMERCIAL_EXACT: &[&str] = &[
    "mit",
    "mit-0",
    "mit-license",
    "apache-2.0",
    "apache-2",
    "apache2",
    "apache-license-2.0",
    "bsd",
    "bsd-2",
    "bsd-3",
    "bsd-2-clause",
    "bsd-3-clause",
    "0bsd",
    "cc0",
    "cc0-1.0",
    "cc0-1.0-universal",
    "unlicense",
    "the-unlicense",
    "isc",
    "cc-by",
    "cc-by-2.0",
    "cc-by-2.5",
    "cc-by-3.0",
    "cc-by-4.0",
    "public-domain",
    "public-domain-dedication",
    "odc-by",
    "odc-by-1.0",
    "pddl",
    "odc-pddl",
    "odc-pddl-1.0",
    "wtfpl",
    "zlib",
    "upl-1.0",
    "bsl-1.0",
    "cdla-permissive-1.0",
    "cdla-permissive-2.0",
    "nvidia-open-model-license",
    "arxiv-cc-by-4.0",
    "drl-1.0",
    "drl-1.1",
    "drul-1.0",
];

const SHARE_ALIKE_EXACT: &[&str] = &[
    "cc-by-sa",
    "cc-by-sa-2.0",
    "cc-by-sa-2.5",
    "cc-by-sa-3.0",
    "cc-by-sa-4.0",
    "odbl",
    "odc-odbl",
    "odc-odbl-1.0",
    "mpl-2.0",
    "mpl-1.1",
    "gpl",
    "agpl",
    "lgpl",
    "eupl-1.2",
    "epl-2.0",
    "epl-1.0",
    "cdla-sharing-1.0",
    "artistic-2.0",
    "arxiv-nonexclusive-1.0",
];

const SHARE_ALIKE_PREFIXES: &[&str] = &[
    "cc-by-sa-",
    "gpl-",
    "agpl-",
    "lgpl-",
    "mpl-",
    "odbl-",
    "eupl-",
];

const SHARE_ALIKE_LICENSE_PHRASES: &[&str] = &[
    "cc by sa",
    "gpl",
    "agpl",
    "lgpl",
    "mpl 2.0",
    "odbl",
    "odc odbl",
];

const SHARE_ALIKE_NOTES_PHRASES: &[&str] = &[
    "cc by sa",
    "gpl 2",
    "gpl 3",
    "agpl",
    "lgpl",
    "odbl",
    "odc odbl",
];

const HARD_QUARANTINE_PHRASES: &[&str] = &[
    "weight trap",
    "proprietary",
    "all rights reserved",
    "gpt 4",
    "gpt4",
    "gpt 4o",
    "gpt4o",
    "gpt 5",
    "gpt5",
    "gpt 3.5",
    "chatgpt",
    "sharegpt",
    "distilled from gpt",
    "distilled from claude",
    "synthetic gpt",
    "wildchat gpt4",
    "ultrachat gpt",
    "lmsys chat 1m",
    "openai terms",
    "openai tos",
    "openai api",
    "azure openai",
    "openai codex",
    "openai o1",
    "openai chatgpt",
    "claude output",
    "claude outputs",
    "claude generated",
    "claude sonnet",
    "claude opus",
    "claude haiku",
    "claude code",
    "claude 3",
    "claude 4",
    "anthropic aup",
    "anthropic batch",
    "anthropic claude",
    "anthropic output",
    "anthropic outputs",
    "google gemini",
    "gemini 1.5",
    "gemini 2.0",
    "gemini 2.5",
    "gemini 3",
    "gemini flash",
    "gemini pro",
    "gemini generated",
    "grok build",
    "grok 4",
    "grok generated",
    "forbids distillation",
    "prohibits distillation",
    "forbid distillation",
    "quarantine",
    "quarantined",
    "private dataset",
    "repository is private",
];

const NO_TRAIN_OR_ND_PHRASES: &[&str] = &[
    "no distillation",
    "do not train",
    "not training data",
    "never appear in training",
    "exclude from training",
    "no derivative",
    "no derivatives",
    "cc by nd",
    "cc by nc nd",
];

const NON_COMMERCIAL_PHRASES: &[&str] = &[
    "cc by nc",
    "cc by sa nc",
    "non commercial",
    "noncommercial",
    "research only",
    "academic only",
    "educational only",
    "llama 2",
    "llama 3",
    "llama 4",
    "llama community",
    "llama license",
    "rail m",
    "openrail",
    "research nc",
    "gemma terms",
    "gemma tou",
    "busl",
    "sspl",
    "commons clause",
    "for educational and research purposes only",
    "for non commercial",
    "commercial license required",
];

const NON_COMMERCIAL_THAI_MARKERS: &[&str] = &[
    "ห้ามใช้ในเชิงพาณิชย์",
    "ไม่อนุญาตให้ใช้เชิงพาณิชย์",
    "ไม่ใช้ในเชิงพาณิชย์",
    "เพื่อการศึกษาเท่านั้น",
];

const EXPLICIT_RAG_ONLY_PHRASES: &[&str] = &[
    "rag only",
    "retrieval only",
    "eval only",
    "evaluation only",
];

const OPEN_WEIGHT_CARVEOUT_PHRASES: &[&str] = &[
    "distilled from openai gpt oss",
    "distilled from gpt oss",
    "openai gpt oss",
    "gpt oss",
    "openai whisper",
];

/// Return `true` if `ch` is an invisible zero-width, soft-hyphen, or BiDi
/// control character that could be used to split tokens and evade taint-marker
/// or license-keyword detection.
fn is_stealth_control_char(ch: char) -> bool {
    matches!(
        ch,
        '\u{00AD}'
            | '\u{061C}'
            | '\u{200B}'..='\u{200F}'
            | '\u{202A}'..='\u{202E}'
            | '\u{2060}'..='\u{206F}'
            | '\u{FEFF}'
    )
}

/// Strip zero-width, soft-hyphen, and BiDi control characters and normalize to
/// Unicode NFC.
fn sanitize_unicode(input: &str) -> String {
    let stripped: String = input
        .chars()
        .filter(|&ch| !is_stealth_control_char(ch))
        .collect();
    stripped.nfc().collect()
}

/// Strip an ASCII case-insensitive `"license:"` prefix if present.
fn strip_license_prefix(raw: &str) -> Option<&str> {
    let trimmed = raw.trim();
    if trimmed
        .get(..8)
        .is_some_and(|prefix| prefix.eq_ignore_ascii_case("license:"))
    {
        Some(trimmed[8..].trim())
    } else {
        None
    }
}

/// Normalize a raw license identifier into a canonical lowercase string.
fn normalize_license(raw: &str) -> String {
    let sanitized = sanitize_unicode(raw);
    let mut trimmed = sanitized.trim();
    while let Some(rest) = strip_license_prefix(trimmed) {
        trimmed = rest;
    }
    if trimmed.is_empty() {
        return "unknown".to_string();
    }

    let lower: String = trimmed.chars().flat_map(char::to_lowercase).collect();
    let is_composite = lower.contains('/')
        || lower.contains('(')
        || lower.contains(')')
        || lower.contains(',')
        || lower.contains(';')
        || lower.contains('+');

    let mut out = String::with_capacity(lower.len());
    let mut prev_sep = true;
    for ch in lower.chars() {
        if ch.is_whitespace() || (!is_composite && ch == '-') {
            if !prev_sep {
                out.push(if is_composite { ' ' } else { '-' });
                prev_sep = true;
            }
        } else {
            out.push(ch);
            prev_sep = false;
        }
    }

    while out.ends_with(['-', ' ']) {
        out.pop();
    }
    if out.is_empty() {
        "unknown".to_string()
    } else {
        out
    }
}

/// Convert text to lowercase with zero-width characters stripped, Unicode NFC
/// normalized, and hyphens, underscores, slashes, and whitespace collapsed into
/// single spaces for boundary-aware phrase matching.
fn to_spaced(input: &str) -> String {
    let sanitized = sanitize_unicode(input);
    let mut out = String::with_capacity(sanitized.len());
    let mut prev_space = true;
    for ch in sanitized.chars().flat_map(char::to_lowercase) {
        if ch.is_whitespace() || ch == '-' || ch == '_' || ch == '/' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            out.push(ch);
            prev_space = false;
        }
    }
    if out.ends_with(' ') {
        out.pop();
    }
    out
}

/// Match `phrase` inside `haystack` on ASCII alphanumeric word boundaries.
fn contains_phrase(haystack: &str, phrase: &str) -> bool {
    if phrase.is_empty() || haystack.len() < phrase.len() {
        return false;
    }
    let mut offset = 0;
    while let Some(rel) = haystack[offset..].find(phrase) {
        let start = offset + rel;
        let end = start + phrase.len();
        let left_ok = !matches!(
            haystack[..start].chars().next_back(),
            Some(c) if c.is_ascii_alphanumeric()
        );
        let right_ok = !matches!(
            haystack[end..].chars().next(),
            Some(c) if c.is_ascii_alphanumeric()
        );
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        offset = start + step;
    }
    false
}

fn contains_any_phrase(haystack: &str, phrases: &[&str]) -> bool {
    phrases.iter().any(|&p| contains_phrase(haystack, p))
}

/// Remove all ASCII word-boundary occurrences of `phrase` from `haystack`,
/// preserving spacing between surrounding tokens.
fn remove_phrase(haystack: &str, phrase: &str) -> String {
    if phrase.is_empty() || haystack.len() < phrase.len() {
        return haystack.to_string();
    }
    let mut out = String::with_capacity(haystack.len());
    let mut cursor = 0;
    while cursor < haystack.len() {
        if let Some(rel) = haystack[cursor..].find(phrase) {
            let start = cursor + rel;
            let end = start + phrase.len();
            let left_ok = !matches!(
                haystack[..start].chars().next_back(),
                Some(c) if c.is_ascii_alphanumeric()
            );
            let right_ok = !matches!(
                haystack[end..].chars().next(),
                Some(c) if c.is_ascii_alphanumeric()
            );
            if left_ok && right_ok {
                out.push_str(&haystack[cursor..start]);
                if !out.ends_with(' ') && !out.is_empty() {
                    out.push(' ');
                }
                cursor = end;
                continue;
            }
            let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
            let next_pos = start + step;
            out.push_str(&haystack[cursor..next_pos]);
            cursor = next_pos;
        } else {
            out.push_str(&haystack[cursor..]);
            break;
        }
    }
    out
}

/// Remove known open-weight teacher model carve-outs (e.g. `openai/gpt-oss-*`,
/// `openai/whisper-*`) from spaced lowercase text before distillation taint matching.
fn strip_open_weight_carveouts(spaced: &str) -> String {
    let mut cleaned = spaced.to_string();
    for &carveout in OPEN_WEIGHT_CARVEOUT_PHRASES {
        if contains_phrase(&cleaned, carveout) {
            cleaned = remove_phrase(&cleaned, carveout);
        }
    }
    cleaned
}

fn is_versioned_prefix(value: &str, prefix: &str) -> bool {
    value == prefix
        || value.strip_prefix(prefix).is_some_and(|rest| {
            rest.starts_with('-') || rest.as_bytes().first().is_some_and(u8::is_ascii_digit)
        })
}

fn is_free_commercial_license(norm_lic: &str) -> bool {
    let base = norm_lic.strip_suffix('+').unwrap_or(norm_lic);
    if FREE_COMMERCIAL_EXACT.contains(&base) {
        return true;
    }
    if base.contains("-or-") {
        return base
            .split("-or-")
            .all(|part| FREE_COMMERCIAL_EXACT.contains(&part.strip_suffix('+').unwrap_or(part)));
    }
    false
}

const MAX_SPDX_DEPTH: usize = 32;

#[derive(Debug, Clone, PartialEq, Eq)]
enum SpdxToken {
    LParen,
    RParen,
    And,
    Or,
    With,
    Atom(String),
}

fn flush_spdx_atom(words: &mut Vec<String>, out: &mut Vec<SpdxToken>) {
    if !words.is_empty() {
        out.push(SpdxToken::Atom(words.join(" ")));
        words.clear();
    }
}

fn tokenize_spdx(input: &str) -> Vec<SpdxToken> {
    let mut raw_pieces: Vec<String> = Vec::new();
    let mut buf = String::new();

    for ch in input.chars() {
        if ch == '(' || ch == ')' {
            if !buf.is_empty() {
                raw_pieces.push(std::mem::take(&mut buf));
            }
            raw_pieces.push(ch.to_string());
        } else if ch.is_whitespace() {
            if !buf.is_empty() {
                raw_pieces.push(std::mem::take(&mut buf));
            }
        } else {
            buf.push(ch);
        }
    }
    if !buf.is_empty() {
        raw_pieces.push(buf);
    }

    let mut tokens: Vec<SpdxToken> = Vec::new();
    let mut atom_words: Vec<String> = Vec::new();

    for piece in raw_pieces {
        if piece == "(" {
            flush_spdx_atom(&mut atom_words, &mut tokens);
            tokens.push(SpdxToken::LParen);
        } else if piece == ")" {
            flush_spdx_atom(&mut atom_words, &mut tokens);
            tokens.push(SpdxToken::RParen);
        } else if piece.eq_ignore_ascii_case("AND") {
            flush_spdx_atom(&mut atom_words, &mut tokens);
            tokens.push(SpdxToken::And);
        } else if piece.eq_ignore_ascii_case("OR") {
            flush_spdx_atom(&mut atom_words, &mut tokens);
            tokens.push(SpdxToken::Or);
        } else if piece.eq_ignore_ascii_case("WITH") {
            flush_spdx_atom(&mut atom_words, &mut tokens);
            tokens.push(SpdxToken::With);
        } else {
            atom_words.push(piece);
        }
    }
    flush_spdx_atom(&mut atom_words, &mut tokens);

    tokens
}

fn expr_restrictiveness_rank(tier: LicenseTier, taint: bool) -> u8 {
    match (tier, taint) {
        (LicenseTier::Quarantined, _) => 6,
        (LicenseTier::RagOnly, true) => 5,
        (LicenseTier::Unknown, _) => 4,
        (LicenseTier::NonCommercial, _) => 3,
        (LicenseTier::RagOnly, false) => 2,
        (LicenseTier::ShareAlike, _) => 1,
        (LicenseTier::FreeCommercial, _) => 0,
    }
}

fn combine_and(lhs: (LicenseTier, bool), rhs: (LicenseTier, bool)) -> (LicenseTier, bool) {
    let (lt, ltaint) = lhs;
    let (rt, rtaint) = rhs;
    let any_taint = ltaint || rtaint;

    if lt == LicenseTier::Quarantined || rt == LicenseTier::Quarantined {
        return (LicenseTier::Quarantined, true);
    }

    if any_taint
        && (matches!(lt, LicenseTier::NonCommercial | LicenseTier::Unknown)
            || matches!(rt, LicenseTier::NonCommercial | LicenseTier::Unknown))
    {
        return (LicenseTier::Quarantined, true);
    }

    if expr_restrictiveness_rank(rt, rtaint) > expr_restrictiveness_rank(lt, ltaint) {
        (rt, any_taint)
    } else {
        (lt, any_taint)
    }
}

fn combine_or(lhs: (LicenseTier, bool), rhs: (LicenseTier, bool)) -> (LicenseTier, bool) {
    let (lt, ltaint) = lhs;
    let (rt, rtaint) = rhs;
    if ltaint || rtaint || lt == LicenseTier::Quarantined || rt == LicenseTier::Quarantined {
        return (LicenseTier::Quarantined, true);
    }
    if expr_restrictiveness_rank(rt, rtaint) < expr_restrictiveness_rank(lt, ltaint) {
        (rt, rtaint)
    } else {
        (lt, ltaint)
    }
}

fn classify_single_license(raw_single: &str) -> (LicenseTier, bool) {
    let norm_lic = normalize_license(raw_single);
    let lic_spaced = to_spaced(raw_single);
    let lic_lower: String = sanitize_unicode(raw_single)
        .chars()
        .flat_map(char::to_lowercase)
        .collect();

    let free_base = is_free_commercial_license(&norm_lic);
    let share_alike_base = is_share_alike_license(&norm_lic, &lic_spaced);
    let has_non_commercial = is_versioned_prefix(&norm_lic, "llama")
        || is_versioned_prefix(&norm_lic, "gemma")
        || contains_any_phrase(&lic_spaced, NON_COMMERCIAL_PHRASES)
        || NON_COMMERCIAL_THAI_MARKERS
            .iter()
            .any(|&marker| lic_lower.contains(marker));

    // 1. Hard quarantine: frontier proprietary teacher taint, weight-traps, proprietary works.
    let quarantine_spaced = strip_open_weight_carveouts(&lic_spaced);
    if contains_any_phrase(&quarantine_spaced, HARD_QUARANTINE_PHRASES)
        || quarantine_spaced.contains("sharegpt")
    {
        return (LicenseTier::Quarantined, true);
    }

    // 2. No-derivative / no-distillation / do-not-train taint.
    if contains_any_phrase(&lic_spaced, NO_TRAIN_OR_ND_PHRASES) {
        if has_non_commercial {
            return (LicenseTier::Quarantined, true);
        }
        let cc_by_nd_only =
            contains_phrase(&lic_spaced, "cc by nd") && !contains_phrase(&lic_spaced, "cc by nc");
        if free_base || share_alike_base || cc_by_nd_only {
            return (LicenseTier::RagOnly, true);
        }
        return (LicenseTier::Quarantined, true);
    }

    // 3. Non-commercial / research-only / Llama restrictions.
    if has_non_commercial {
        return (LicenseTier::NonCommercial, false);
    }

    // 4. Explicit RAG-only / retrieval-only / eval-only restriction without taint.
    if contains_any_phrase(&lic_spaced, EXPLICIT_RAG_ONLY_PHRASES) {
        return (LicenseTier::RagOnly, false);
    }

    // 5. Copyleft / ShareAlike.
    if share_alike_base {
        return (LicenseTier::ShareAlike, false);
    }

    // 6. Permissive commercial-safe licenses.
    if free_base {
        return (LicenseTier::FreeCommercial, false);
    }

    // 7. Fail-closed on unknown or unverified licenses.
    (LicenseTier::Unknown, false)
}

const SAFE_SPDX_EXCEPTIONS: &[&str] = &[
    "classpath-exception-2.0",
    "gcc-exception-3.1",
    "llvm-exception",
    "bison-exception-2.2",
    "autoconf-exception-2.0",
    "autoconf-exception-3.0",
    "font-exception-2.0",
    "libtool-exception",
    "openjdk-assembly-exception-1.0",
    "swift-exception",
    "universal-foss-exception-1.0",
    "wxwindows-exception-3.1",
    "linux-syscall-note",
    "389-exception",
    "clisp-exception-2.0",
    "fltk-exception",
    "freertos-exception-2.0",
    "gnu-javamail-exception",
    "mif-exception",
    "occt-exception-1.0",
    "ps-or-pdf-font-exception-20170817",
    "qt-gpl-exception-1.0",
    "qt-lgpl-exception-1.1",
    "qwt-exception-1.0",
    "shl-2.0",
    "u-boot-exception-2.0",
    "x11vnc-openssl-exception",
];

fn classify_with_exception(base: &str, exception: &str) -> (LicenseTier, bool) {
    let (base_tier, base_taint) = classify_single_license(base);
    let exc_sanitized = sanitize_unicode(exception);
    let exc_norm = normalize_license(&exc_sanitized);
    let exc_spaced = to_spaced(&exc_sanitized);
    let exc_lower: String = exc_sanitized
        .chars()
        .flat_map(char::to_lowercase)
        .collect();

    let exc_quarantine = strip_open_weight_carveouts(&exc_spaced);
    if base_tier == LicenseTier::Quarantined
        || contains_any_phrase(&exc_quarantine, HARD_QUARANTINE_PHRASES)
        || exc_quarantine.contains("sharegpt")
    {
        return (LicenseTier::Quarantined, true);
    }

    let exc_non_commercial = contains_any_phrase(&exc_spaced, NON_COMMERCIAL_PHRASES)
        || NON_COMMERCIAL_THAI_MARKERS
            .iter()
            .any(|&marker| exc_lower.contains(marker));

    if contains_any_phrase(&exc_spaced, NO_TRAIN_OR_ND_PHRASES) || base_taint {
        if exc_non_commercial
            || matches!(base_tier, LicenseTier::NonCommercial | LicenseTier::Unknown)
        {
            return (LicenseTier::Quarantined, true);
        }
        return (LicenseTier::RagOnly, true);
    }

    if exc_non_commercial || base_tier == LicenseTier::NonCommercial {
        return (LicenseTier::NonCommercial, false);
    }

    if base_tier == LicenseTier::RagOnly
        || contains_any_phrase(&exc_spaced, EXPLICIT_RAG_ONLY_PHRASES)
    {
        return (LicenseTier::RagOnly, false);
    }

    if base_tier == LicenseTier::Unknown {
        return (LicenseTier::Unknown, false);
    }

    if SAFE_SPDX_EXCEPTIONS.contains(&exc_norm.as_str()) {
        return (base_tier, false);
    }

    if is_share_alike_license(&exc_norm, &exc_spaced) {
        return (LicenseTier::ShareAlike, false);
    }

    (LicenseTier::Unknown, false)
}

struct SpdxParser<'a> {
    tokens: &'a [SpdxToken],
    pos: usize,
}

impl<'a> SpdxParser<'a> {
    fn new(tokens: &'a [SpdxToken]) -> Self {
        Self { tokens, pos: 0 }
    }

    fn peek(&self) -> Option<&'a SpdxToken> {
        self.tokens.get(self.pos)
    }

    fn bump(&mut self) -> Option<&'a SpdxToken> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn parse_full(&mut self) -> Option<(LicenseTier, bool)> {
        let result = self.parse_or(0)?;
        if self.peek().is_none() {
            Some(result)
        } else {
            None
        }
    }

    fn parse_or(&mut self, depth: usize) -> Option<(LicenseTier, bool)> {
        let mut acc = self.parse_and(depth)?;
        while matches!(self.peek(), Some(SpdxToken::Or)) {
            self.bump();
            let rhs = self.parse_and(depth)?;
            acc = combine_or(acc, rhs);
        }
        Some(acc)
    }

    fn parse_and(&mut self, depth: usize) -> Option<(LicenseTier, bool)> {
        let mut acc = self.parse_primary(depth)?;
        while matches!(self.peek(), Some(SpdxToken::And)) {
            self.bump();
            let rhs = self.parse_primary(depth)?;
            acc = combine_and(acc, rhs);
        }
        Some(acc)
    }

    fn parse_primary(&mut self, depth: usize) -> Option<(LicenseTier, bool)> {
        if depth > MAX_SPDX_DEPTH {
            return None;
        }
        match self.bump()? {
            SpdxToken::LParen => {
                if depth >= MAX_SPDX_DEPTH {
                    return None;
                }
                let inner = self.parse_or(depth + 1)?;
                if !matches!(self.bump(), Some(SpdxToken::RParen)) {
                    return None;
                }
                Some(inner)
            }
            SpdxToken::Atom(base) => {
                if matches!(self.peek(), Some(SpdxToken::With)) {
                    self.bump();
                    let SpdxToken::Atom(exception) = self.bump()? else {
                        return None;
                    };
                    Some(classify_with_exception(base, exception))
                } else {
                    Some(classify_single_license(base))
                }
            }
            SpdxToken::RParen | SpdxToken::And | SpdxToken::Or | SpdxToken::With => None,
        }
    }
}

fn classify_license_expression(raw_license: &str) -> (LicenseTier, bool) {
    let sanitized = sanitize_unicode(raw_license);
    let mut trimmed = sanitized.trim();
    while let Some(rest) = strip_license_prefix(trimmed) {
        trimmed = rest;
    }
    if trimmed.is_empty() {
        return (LicenseTier::Unknown, false);
    }

    let tokens = tokenize_spdx(trimmed);
    let has_compound_syntax = tokens.iter().any(|tok| {
        matches!(
            tok,
            SpdxToken::And
                | SpdxToken::Or
                | SpdxToken::With
                | SpdxToken::LParen
                | SpdxToken::RParen
        )
    });

    if has_compound_syntax {
        let mut parser = SpdxParser::new(&tokens);
        if let Some(parsed) = parser.parse_full() {
            if parsed == (LicenseTier::Unknown, false) {
                let all_atoms_unknown = tokens
                    .iter()
                    .filter_map(|tok| match tok {
                        SpdxToken::Atom(atom) => Some(atom.as_str()),
                        _ => None,
                    })
                    .all(|atom| classify_single_license(atom) == (LicenseTier::Unknown, false));
                if all_atoms_unknown {
                    return classify_single_license(trimmed);
                }
            }
            return parsed;
        }
        // Fail closed on any malformed compound SPDX expression (or excessive nesting
        // depth), preserving Quarantine when distillation taint markers are present.
        let (fallback_tier, fallback_taint) = classify_single_license(trimmed);
        if fallback_tier == LicenseTier::Quarantined || fallback_taint {
            return (LicenseTier::Quarantined, true);
        }
        return (LicenseTier::Unknown, false);
    }

    classify_single_license(trimmed)
}

fn is_share_alike_license(norm_lic: &str, lic_spaced: &str) -> bool {
    SHARE_ALIKE_EXACT.contains(&norm_lic)
        || SHARE_ALIKE_PREFIXES.iter().any(|&p| norm_lic.starts_with(p))
        || contains_any_phrase(lic_spaced, SHARE_ALIKE_LICENSE_PHRASES)
}

fn is_unknown_placeholder(norm_lic: &str) -> bool {
    matches!(
        norm_lic,
        "unknown" | "none" | "noassertion" | "other" | "custom"
    )
}

fn is_rag_only_target(target_use: &str) -> bool {
    target_use.trim().eq_ignore_ascii_case("rag_only")
}

/// Classify a raw license string and optional audit notes into `(tier, distillation_taint_risk)`.
///
/// Strictest-wins precedence is enforced:
/// 1. Hard quarantine / proprietary-teacher / weight-trap markers -> `(Quarantined, true)`
/// 2. No-derivative / no-distillation / do-not-train markers -> `(RagOnly, true)` on
///    commercial-verbatim bases (permissive, ShareAlike, or `CC-BY-ND`), else `(Quarantined, true)`
/// 3. Non-commercial / research-only / `Llama-*` restrictions -> `(NonCommercial, false)`
/// 4. Explicit RAG-only / eval-only markers -> `(RagOnly, false)`
/// 5. ShareAlike / copyleft licenses -> `(ShareAlike, false)`
/// 6. Permissive commercial licenses -> `(FreeCommercial, false)`
/// 7. Everything else fails closed to `(Unknown, false)`
pub fn classify_license(raw_license: &str, notes: Option<&str>) -> (LicenseTier, bool) {
    let norm_lic = normalize_license(raw_license);
    let (base_tier, base_taint) = classify_license_expression(raw_license);

    let Some(raw_notes) = notes.filter(|n| !n.trim().is_empty()) else {
        return (base_tier, base_taint);
    };

    let notes_sanitized = sanitize_unicode(raw_notes);
    let notes_spaced = to_spaced(&notes_sanitized);
    let notes_lower: String = notes_sanitized
        .chars()
        .flat_map(char::to_lowercase)
        .collect();

    let notes_non_commercial = contains_any_phrase(&notes_spaced, NON_COMMERCIAL_PHRASES)
        || NON_COMMERCIAL_THAI_MARKERS
            .iter()
            .any(|&marker| notes_lower.contains(marker));

    // 1. Hard quarantine: frontier proprietary teacher taint, weight-traps, proprietary works.
    let notes_quarantine = strip_open_weight_carveouts(&notes_spaced);
    if base_tier == LicenseTier::Quarantined
        || contains_any_phrase(&notes_quarantine, HARD_QUARANTINE_PHRASES)
        || notes_quarantine.contains("sharegpt")
    {
        return (LicenseTier::Quarantined, true);
    }

    // 2. No-derivative / no-distillation / do-not-train taint: NEVER allowed for weight training.
    let notes_no_train_or_nd = contains_any_phrase(&notes_spaced, NO_TRAIN_OR_ND_PHRASES);
    if notes_no_train_or_nd || base_taint {
        if notes_non_commercial
            || matches!(base_tier, LicenseTier::NonCommercial | LicenseTier::Unknown)
        {
            return (LicenseTier::Quarantined, true);
        }
        return (LicenseTier::RagOnly, true);
    }

    // 3. Non-commercial / research-only restrictions.
    if notes_non_commercial || base_tier == LicenseTier::NonCommercial {
        return (LicenseTier::NonCommercial, false);
    }

    // 4. Explicit RAG-only / retrieval-only / eval-only restriction without taint.
    if base_tier == LicenseTier::RagOnly
        || contains_any_phrase(&notes_spaced, EXPLICIT_RAG_ONLY_PHRASES)
    {
        return (LicenseTier::RagOnly, false);
    }

    // 5. Copyleft / ShareAlike (strictest-wins over permissive wrappers).
    if base_tier == LicenseTier::ShareAlike
        || contains_any_phrase(&notes_spaced, SHARE_ALIKE_NOTES_PHRASES)
    {
        return (LicenseTier::ShareAlike, false);
    }

    // 6. Permissive commercial-safe licenses (including NVIDIA Open Model License via notes).
    if base_tier == LicenseTier::FreeCommercial
        || (is_unknown_placeholder(&norm_lic)
            && contains_phrase(&notes_spaced, "nvidia open model license"))
    {
        return (LicenseTier::FreeCommercial, false);
    }

    // 7. Fail-closed on unknown or unverified licenses.
    (LicenseTier::Unknown, false)
}

/// Evaluate a single dataset against PanyaForge's License & Distillation Safety Gate.
pub fn evaluate_license_gate(req: &LicenseCheckRequest) -> LicenseDecision {
    let normalized_license = normalize_license(&req.license);
    let mut dataset_markers: Vec<&'static str> = Vec::new();
    scan_text_for_distillation_markers(&req.dataset_name, &mut dataset_markers);

    let effective_notes = if dataset_markers.is_empty() {
        req.notes.clone()
    } else {
        let marker_note = format!(
            "dataset_distillation_markers: {}",
            dataset_markers.join(", ")
        );
        match req.notes.as_deref() {
            Some(existing) if !existing.trim().is_empty() => {
                Some(format!("{existing}; {marker_note}"))
            }
            _ => Some(marker_note),
        }
    };

    let (tier, distillation_taint_risk) =
        classify_license(&req.license, effective_notes.as_deref());
    let rag_target = is_rag_only_target(&req.target_use);

    let (allowed_for_training, allowed_for_rag) = match tier {
        LicenseTier::FreeCommercial => (!distillation_taint_risk, true),
        LicenseTier::ShareAlike => (req.allow_share_alike && !distillation_taint_risk, true),
        LicenseTier::NonCommercial => (
            req.allow_non_commercial && !distillation_taint_risk,
            req.allow_non_commercial,
        ),
        LicenseTier::RagOnly => (false, true),
        LicenseTier::Quarantined | LicenseTier::Unknown => (false, false),
    };

    let (reason_en, reason_th) = build_bilingual_reasons(
        tier,
        &normalized_license,
        distillation_taint_risk,
        allowed_for_training,
        rag_target,
    );

    LicenseDecision {
        dataset_name: req.dataset_name.clone(),
        normalized_license,
        tier,
        allowed_for_training,
        allowed_for_rag,
        distillation_taint_risk,
        reason_en,
        reason_th,
    }
}

fn build_bilingual_reasons(
    tier: LicenseTier,
    normalized_license: &str,
    distillation_taint_risk: bool,
    allowed_for_training: bool,
    rag_target: bool,
) -> (String, String) {
    match tier {
        LicenseTier::FreeCommercial => {
            if rag_target {
                (
                    format!(
                        "Approved for RAG-only retrieval (and commercial-safe for fine-tuning) under permissive license '{normalized_license}' with zero distillation taint detected."
                    ),
                    format!(
                        "อนุญาตสำหรับการใช้งานแบบ RAG (และปลอดภัยสำหรับการฝึกโมเดลเชิงพาณิชย์) ภายใต้สัญญาอนุญาตเสรี '{normalized_license}' โดยไม่พบความเสี่ยงการปนเปื้อนจากการกลั่นโมเดล"
                    ),
                )
            } else {
                (
                    format!(
                        "Approved for commercial weight fine-tuning and RAG under permissive license '{normalized_license}' with zero distillation taint detected."
                    ),
                    format!(
                        "อนุญาตสำหรับการฝึกน้ำหนักโมเดลเชิงพาณิชย์และ RAG ภายใต้สัญญาอนุญาตเสรี '{normalized_license}' โดยไม่พบความเสี่ยงการปนเปื้อนจากการกลั่นโมเดล"
                    ),
                )
            }
        }
        LicenseTier::ShareAlike => {
            if allowed_for_training {
                (
                    format!(
                        "Approved for training and RAG because allow_share_alike=true for ShareAlike/copyleft license '{normalized_license}'; ensure derivative weights comply with ShareAlike terms."
                    ),
                    format!(
                        "อนุญาตสำหรับการฝึกโมเดลและ RAG เนื่องจากเปิดใช้ allow_share_alike=true สำหรับสัญญาอนุญาตแบบ ShareAlike/copyleft '{normalized_license}' โปรดตรวจสอบให้แน่ใจว่าน้ำหนักโมเดลที่ดัดแปลงเป็นไปตามเงื่อนไข ShareAlike"
                    ),
                )
            } else if rag_target {
                (
                    format!(
                        "Approved for RAG-only retrieval: ShareAlike/copyleft license '{normalized_license}' is permitted for retrieval without merging into weights; fine-tuning remains blocked unless allow_share_alike=true."
                    ),
                    format!(
                        "อนุญาตสำหรับการใช้งานแบบ RAG เท่านั้น: สัญญาอนุญาตแบบ ShareAlike/copyleft '{normalized_license}' สามารถใช้ค้นคืนข้อมูลได้โดยไม่รวมเข้ากับน้ำหนักโมเดล แต่ยังบล็อกการฝึกน้ำหนักโมเดลเว้นแต่จะเปิด allow_share_alike=true"
                    ),
                )
            } else {
                (
                    format!(
                        "Blocked for commercial weight fine-tuning: ShareAlike/copyleft license '{normalized_license}' requires derivative disclosure; hold for RAG-only or set allow_share_alike=true."
                    ),
                    format!(
                        "บล็อกการฝึกน้ำหนักโมเดลเชิงพาณิชย์: สัญญาอนุญาตแบบ ShareAlike/copyleft '{normalized_license}' มีเงื่อนไขต้องเปิดเผยงานดัดแปลงในสัญญาเดียวกัน แนะนำให้เก็บไว้ใช้เฉพาะ RAG หรือตั้งค่า allow_share_alike=true"
                    ),
                )
            }
        }
        LicenseTier::NonCommercial => {
            if allowed_for_training {
                (
                    format!(
                        "Approved for non-commercial use because allow_non_commercial=true for restricted license '{normalized_license}'; do NOT deploy trained weights commercially."
                    ),
                    format!(
                        "อนุญาตสำหรับการใช้งานที่ไม่ใช่เชิงพาณิชย์เนื่องจากเปิดใช้ allow_non_commercial=true สำหรับสัญญาอนุญาต '{normalized_license}' ห้ามนำน้ำหนักโมเดลไปใช้เชิงพาณิชย์"
                    ),
                )
            } else {
                (
                    format!(
                        "Blocked: non-commercial or research-only license '{normalized_license}' forbids commercial training and RAG unless allow_non_commercial=true."
                    ),
                    format!(
                        "บล็อกการใช้งาน: สัญญาอนุญาตแบบห้ามใช้เชิงพาณิชย์หรือเพื่อการวิจัยเท่านั้น '{normalized_license}' ไม่อนุญาตให้ฝึกโมเดลหรือใช้ใน RAG เชิงพาณิชย์ เว้นแต่จะเปิด allow_non_commercial=true"
                    ),
                )
            }
        }
        LicenseTier::RagOnly => {
            if distillation_taint_risk {
                if rag_target {
                    (
                        format!(
                            "Approved for RAG-only retrieval: distillation or no-derivative restriction detected on '{normalized_license}'; strictly blocked from model weight fine-tuning."
                        ),
                        format!(
                            "อนุญาตสำหรับการใช้งานแบบ RAG เท่านั้น: พบข้อจำกัดห้ามกลั่นโมเดลหรือห้ามดัดแปลงใน '{normalized_license}' ห้ามนำไปใช้ฝึกน้ำหนักโมเดลโดยเด็ดขาด"
                        ),
                    )
                } else {
                    (
                        format!(
                            "Blocked for weight fine-tuning (downgraded to RAG-only): distillation or no-derivative taint detected on '{normalized_license}'; verbatim RAG retrieval remains allowed."
                        ),
                        format!(
                            "บล็อกการฝึกน้ำหนักโมเดล (ลดระดับเป็น RAG เท่านั้น): พบข้อจำกัดห้ามกลั่นโมเดลหรือห้ามดัดแปลงใน '{normalized_license}' แต่ยังสามารถใช้ค้นคืนข้อมูลแบบ RAG ได้"
                        ),
                    )
                }
            } else {
                (
                    format!(
                        "Held as RAG-only: '{normalized_license}' is restricted to retrieval/evaluation and blocked from model weight fine-tuning."
                    ),
                    format!(
                        "จำกัดไว้ใช้เฉพาะ RAG เท่านั้น: '{normalized_license}' อนุญาตเฉพาะการค้นคืนหรือประเมินผล และไม่อนุญาตให้ใช้ฝึกน้ำหนักโมเดล"
                    ),
                )
            }
        }
        LicenseTier::Quarantined => (
            format!(
                "Quarantined: distillation taint, weight-trap, or proprietary restriction detected for '{normalized_license}'; strictly blocked for both commercial weight fine-tuning and RAG."
            ),
            format!(
                "กักกันข้อมูล (Quarantined): พบความเสี่ยงการปนเปื้อนจากการกลั่นโมเดล (distillation taint), กับดักน้ำหนักโมเดล (weight-trap) หรือข้อจำกัดทรัพย์สินเฉพาะใน '{normalized_license}' ห้ามใช้ทั้งการฝึกน้ำหนักโมเดลและ RAG"
            ),
        ),
        LicenseTier::Unknown => (
            format!(
                "Blocked (fail-closed): license '{normalized_license}' is unknown or unverified; audit upstream license terms before training or RAG ingestion."
            ),
            format!(
                "บล็อกการใช้งาน (fail-closed): ไม่ทราบหรือไม่สามารถยืนยันสัญญาอนุญาต '{normalized_license}' โปรดตรวจสอบเงื่อนไขต้นทางก่อนนำไปฝึกโมเดลหรือนำเข้า RAG"
            ),
        ),
    }
}

/// Run a batch license audit across multiple datasets and summarize outcomes.
///
/// Returns a JSON object containing mutually exclusive counts (`passed`, `blocked`,
/// `rag_only`, `quarantined`), dataset name lists per bucket, `total`,
/// `distillation_taint_flagged`, and full per-item `decisions`.
pub fn audit_dataset_licenses(requests: &[LicenseCheckRequest]) -> Value {
    let mut decisions = Vec::with_capacity(requests.len());
    let mut passed: usize = 0;
    let mut blocked: usize = 0;
    let mut rag_only: usize = 0;
    let mut quarantined: usize = 0;
    let mut taint_flagged: usize = 0;

    let mut passed_datasets = Vec::new();
    let mut blocked_datasets = Vec::new();
    let mut rag_only_datasets = Vec::new();
    let mut quarantined_datasets = Vec::new();

    for req in requests {
        let decision = evaluate_license_gate(req);
        if decision.distillation_taint_risk {
            taint_flagged += 1;
        }

        if decision.tier == LicenseTier::Quarantined {
            quarantined += 1;
            quarantined_datasets.push(decision.dataset_name.clone());
        } else if decision.allowed_for_training {
            passed += 1;
            passed_datasets.push(decision.dataset_name.clone());
        } else if decision.allowed_for_rag {
            rag_only += 1;
            rag_only_datasets.push(decision.dataset_name.clone());
        } else {
            blocked += 1;
            blocked_datasets.push(decision.dataset_name.clone());
        }

        decisions.push(decision);
    }

    json!({
        "total": requests.len(),
        "passed": passed,
        "blocked": blocked,
        "rag_only": rag_only,
        "quarantined": quarantined,
        "distillation_taint_flagged": taint_flagged,
        "passed_datasets": passed_datasets,
        "blocked_datasets": blocked_datasets,
        "rag_only_datasets": rag_only_datasets,
        "quarantined_datasets": quarantined_datasets,
        "decisions": decisions,
    })
}

fn tier_strictness_rank(tier: LicenseTier, taint: bool) -> u8 {
    match (tier, taint) {
        (LicenseTier::Quarantined, _) => 6,
        (LicenseTier::RagOnly, true) => 5,
        (LicenseTier::NonCommercial, _) => 4,
        (LicenseTier::RagOnly, false) => 3,
        (LicenseTier::ShareAlike, _) => 2,
        (LicenseTier::Unknown, _) => 1,
        (LicenseTier::FreeCommercial, _) => 0,
    }
}

fn resolve_hf_license(card_license: Option<&str>, card_tags: &[String]) -> String {
    let mut concrete: Vec<String> = Vec::new();
    let mut placeholders: Vec<String> = Vec::new();

    let mut push_candidate = |raw: &str| {
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            return;
        }
        let norm = normalize_license(trimmed);
        if is_unknown_placeholder(&norm) {
            if !placeholders.contains(&norm) {
                placeholders.push(norm);
            }
        } else if !concrete
            .iter()
            .any(|existing| normalize_license(existing) == norm)
        {
            concrete.push(trimmed.to_string());
        }
    };

    if let Some(lic) = card_license {
        push_candidate(lic);
    }
    for tag in card_tags {
        if let Some(lic) = strip_license_prefix(tag) {
            push_candidate(lic);
        }
    }

    let mut iter = concrete.into_iter();
    let Some(mut best_license) = iter.next() else {
        return placeholders
            .into_iter()
            .next()
            .unwrap_or_else(|| "unknown".to_string());
    };
    let (best_tier, best_taint) = classify_license(&best_license, None);
    let mut best_rank = tier_strictness_rank(best_tier, best_taint);

    for candidate in iter {
        let (tier, taint) = classify_license(&candidate, None);
        let rank = tier_strictness_rank(tier, taint);
        if rank > best_rank {
            best_rank = rank;
            best_license = candidate;
        }
    }

    best_license
}

fn scan_text_for_distillation_markers(text: &str, found: &mut Vec<&'static str>) {
    let spaced = to_spaced(text);
    if spaced.is_empty() {
        return;
    }
    let cleaned = strip_open_weight_carveouts(&spaced);

    if cleaned.contains("sharegpt") && !found.contains(&"sharegpt") {
        found.push("sharegpt");
    }
    for &phrase in HARD_QUARANTINE_PHRASES {
        if contains_phrase(&cleaned, phrase) && !found.contains(&phrase) {
            found.push(phrase);
        }
    }
    for &phrase in NO_TRAIN_OR_ND_PHRASES {
        if contains_phrase(&cleaned, phrase) && !found.contains(&phrase) {
            found.push(phrase);
        }
    }
}

/// Evaluate a Hugging Face repository's license and distillation safety before
/// fine-tuning or dataset download.
///
/// Extracts license hints from `card_license` and `license:*` tags in `card_tags`
/// (`license:mit`, `license:apache-2.0`, `license:cc-by-4.0`, `license:cc-by-sa-4.0`,
/// `license:cc-by-nc-4.0`, `license:llama3`, `license:gemma`, `license:other`, etc.),
/// scans `repo_id` and non-license `card_tags` for distillation markers (`gpt-4`,
/// `gpt4`, `sharegpt`, `distilled-from-gpt`, `claude-3`, `no-distillation`, etc.)
/// while preserving open-weight teacher carve-outs (`openai/gpt-oss-*`,
/// `openai/whisper-*`), and delegates through [`evaluate_license_gate`] to return
/// a consistent bilingual EN/TH [`LicenseDecision`].
pub fn check_hf_repo_license_safety(
    repo_id: &str,
    card_license: Option<&str>,
    card_tags: &[String],
    allow_share_alike: bool,
    allow_non_commercial: bool,
) -> LicenseDecision {
    let license = resolve_hf_license(card_license, card_tags);

    let mut markers: Vec<&'static str> = Vec::new();
    scan_text_for_distillation_markers(repo_id, &mut markers);
    for tag in card_tags {
        if strip_license_prefix(tag).is_none() {
            scan_text_for_distillation_markers(tag, &mut markers);
        }
    }

    let notes = if markers.is_empty() {
        None
    } else {
        Some(format!("hf_distillation_markers: {}", markers.join(", ")))
    };

    let req = LicenseCheckRequest {
        dataset_name: repo_id.to_string(),
        license,
        notes,
        allow_share_alike,
        allow_non_commercial,
        target_use: default_target_use(),
    };

    evaluate_license_gate(&req)
}

/// Evaluate a batch of `(dataset_name, spdx_expression)` manifest entries against
/// the zero-taint SPDX license gate and return a deterministic summary JSON.
///
/// Each entry is checked strictly for commercial weight fine-tuning
/// (`allow_share_alike = false`, `allow_non_commercial = false`) via
/// [`evaluate_license_gate`], applying the recursive-descent SPDX parser,
/// distillation taint checks, and non-commercial/copyleft blocking.
pub fn evaluate_spdx_batch(entries: &[(&str, &str)]) -> serde_json::Value {
    let mut decisions = Vec::with_capacity(entries.len());
    let mut allowed_count: usize = 0;
    let mut blocked_count: usize = 0;

    for &(dataset_name, spdx_expression) in entries {
        let req = LicenseCheckRequest {
            dataset_name: dataset_name.to_string(),
            license: spdx_expression.to_string(),
            notes: None,
            allow_share_alike: false,
            allow_non_commercial: false,
            target_use: default_target_use(),
        };
        let decision = evaluate_license_gate(&req);
        if decision.allowed_for_training && !decision.distillation_taint_risk {
            allowed_count += 1;
        } else {
            blocked_count += 1;
        }
        decisions.push(decision);
    }

    json!({
        "total": entries.len(),
        "allowed_count": allowed_count,
        "blocked_count": blocked_count,
        "zero_taint_passed": blocked_count == 0,
        "decisions": decisions,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_req(dataset_name: &str, license: &str) -> LicenseCheckRequest {
        LicenseCheckRequest {
            dataset_name: dataset_name.to_string(),
            license: license.to_string(),
            notes: None,
            allow_share_alike: false,
            allow_non_commercial: false,
            target_use: "finetune_weights".to_string(),
        }
    }

    fn contains_thai(text: &str) -> bool {
        text.chars().any(|c| ('\u{0E00}'..='\u{0E7F}').contains(&c))
    }

    #[test]
    fn test_free_commercial_licenses_approved() {
        let licenses = [
            "MIT",
            "Apache-2.0",
            "BSD-2-Clause",
            "BSD-3-Clause",
            "CC0-1.0",
            "Unlicense",
            "ISC",
            "CC-BY-4.0",
            "CC-BY-3.0",
            "Public Domain",
            "ODC-BY",
            "NVIDIA Open Model License",
        ];

        for lic in licenses {
            let (tier, taint) = classify_license(lic, None);
            assert_eq!(tier, LicenseTier::FreeCommercial, "expected FreeCommercial for {lic}");
            assert!(!taint, "unexpected taint for {lic}");

            let decision = evaluate_license_gate(&make_req("clean-ds", lic));
            assert_eq!(decision.tier, LicenseTier::FreeCommercial);
            assert!(decision.allowed_for_training);
            assert!(decision.allowed_for_rag);
            assert!(!decision.distillation_taint_risk);
        }
    }

    #[test]
    fn test_share_alike_gating_default_and_opt_in() {
        let licenses = [
            "CC-BY-SA-4.0",
            "CC-BY-SA-3.0",
            "GPL-3.0",
            "GPL-2.0-only",
            "AGPL-3.0-or-later",
            "LGPL-2.1",
            "MPL-2.0",
            "ODbL",
        ];

        for lic in licenses {
            let mut req = make_req("copyleft-ds", lic);
            let default_dec = evaluate_license_gate(&req);
            assert_eq!(default_dec.tier, LicenseTier::ShareAlike, "expected ShareAlike for {lic}");
            assert!(!default_dec.allowed_for_training, "ShareAlike should block training by default for {lic}");
            assert!(default_dec.allowed_for_rag, "ShareAlike should allow RAG for {lic}");
            assert!(!default_dec.distillation_taint_risk);

            req.allow_share_alike = true;
            let opt_in_dec = evaluate_license_gate(&req);
            assert_eq!(opt_in_dec.tier, LicenseTier::ShareAlike);
            assert!(opt_in_dec.allowed_for_training);
            assert!(opt_in_dec.allowed_for_rag);
        }
    }

    #[test]
    fn test_non_commercial_blocking_unless_allowed() {
        let licenses = [
            "CC-BY-NC-4.0",
            "CC-BY-NC-SA-4.0",
            "Llama-3.1-Community-License",
            "non-commercial",
            "research-only",
            "academic-only",
        ];

        for lic in licenses {
            let mut req = make_req("nc-ds", lic);
            let blocked_dec = evaluate_license_gate(&req);
            assert_eq!(blocked_dec.tier, LicenseTier::NonCommercial, "expected NonCommercial for {lic}");
            assert!(!blocked_dec.allowed_for_training);
            assert!(!blocked_dec.allowed_for_rag);
            assert!(!blocked_dec.distillation_taint_risk);

            req.allow_non_commercial = true;
            let allowed_dec = evaluate_license_gate(&req);
            assert_eq!(allowed_dec.tier, LicenseTier::NonCommercial);
            assert!(allowed_dec.allowed_for_training);
            assert!(allowed_dec.allowed_for_rag);
        }
    }

    #[test]
    fn test_distillation_weight_trap_quarantine() {
        let cases = [
            ("MIT", Some("Synthetic QA pairs are gpt-4 generated")),
            ("Apache-2.0", Some("Subject to OpenAI terms for outputs")),
            ("CC-BY-4.0", Some("Contains claude output trajectories")),
            ("MIT", Some("Known weight-trap dataset from upstream audit")),
            ("Proprietary", None),
            ("Apache-2.0", Some("Internal proprietary corpus")),
        ];

        for (lic, notes) in cases {
            let req = LicenseCheckRequest {
                dataset_name: "tainted-ds".to_string(),
                license: lic.to_string(),
                notes: notes.map(str::to_string),
                // Even if caller opts into ShareAlike and NonCommercial, tainted data MUST stay blocked.
                allow_share_alike: true,
                allow_non_commercial: true,
                target_use: "finetune_weights".to_string(),
            };
            let decision = evaluate_license_gate(&req);
            assert_eq!(decision.tier, LicenseTier::Quarantined, "expected Quarantined for ({lic}, {notes:?})");
            assert!(decision.distillation_taint_risk);
            assert!(!decision.allowed_for_training);
            assert!(!decision.allowed_for_rag);
        }
    }

    #[test]
    fn test_no_derivative_and_no_distillation_downgrade_to_rag_only() {
        let rag_downgrades = [
            ("CC-BY-ND-4.0", None),
            ("CC-BY-4.0", Some("Upstream card adds no-derivative restriction")),
            ("MIT", Some("Dataset carries no-distillation clause")),
            ("Apache-2.0", Some("Card states: do not train on model weights")),
        ];

        for (lic, notes) in rag_downgrades {
            let mut req = make_req("nd-or-notrain", lic);
            req.notes = notes.map(str::to_string);
            let decision = evaluate_license_gate(&req);
            assert_eq!(decision.tier, LicenseTier::RagOnly, "expected RagOnly for ({lic}, {notes:?})");
            assert!(decision.distillation_taint_risk);
            assert!(!decision.allowed_for_training);
            assert!(decision.allowed_for_rag);
        }

        // Combined NC + ND or Unknown + do-not-train escalates to Quarantined.
        let (nc_nd_tier, nc_nd_taint) = classify_license("CC-BY-NC-ND-4.0", None);
        assert_eq!(nc_nd_tier, LicenseTier::Quarantined);
        assert!(nc_nd_taint);

        let (unk_taint_tier, unk_taint) = classify_license("Unknown", Some("do not train"));
        assert_eq!(unk_taint_tier, LicenseTier::Quarantined);
        assert!(unk_taint);
    }

    #[test]
    fn test_rag_only_target_allowance() {
        let mut sa_rag = make_req("thai-wiki-qa", "CC-BY-SA-4.0");
        sa_rag.target_use = "rag_only".to_string();
        let sa_dec = evaluate_license_gate(&sa_rag);
        assert_eq!(sa_dec.tier, LicenseTier::ShareAlike);
        assert!(!sa_dec.allowed_for_training);
        assert!(sa_dec.allowed_for_rag);
        assert!(sa_dec.reason_en.contains("RAG-only"));

        let mut nd_rag = make_req("nd-kb", "CC-BY-ND-4.0");
        nd_rag.target_use = "rag_only".to_string();
        let nd_dec = evaluate_license_gate(&nd_rag);
        assert_eq!(nd_dec.tier, LicenseTier::RagOnly);
        assert!(!nd_dec.allowed_for_training);
        assert!(nd_dec.allowed_for_rag);
        assert!(nd_dec.distillation_taint_risk);

        // Non-commercial remains blocked for commercial RAG unless explicitly opted in.
        let mut nc_rag = make_req("nc-kb", "CC-BY-NC-4.0");
        nc_rag.target_use = "rag_only".to_string();
        let nc_dec = evaluate_license_gate(&nc_rag);
        assert!(!nc_dec.allowed_for_rag);
        assert!(!nc_dec.allowed_for_training);

        // Hard-quarantined frontier distillation taint stays blocked even for rag_only.
        let mut q_rag = make_req("gpt4-kb", "MIT");
        q_rag.notes = Some("gpt-4 generated answers".to_string());
        q_rag.target_use = "rag_only".to_string();
        let q_dec = evaluate_license_gate(&q_rag);
        assert_eq!(q_dec.tier, LicenseTier::Quarantined);
        assert!(!q_dec.allowed_for_rag);
        assert!(!q_dec.allowed_for_training);
    }

    #[test]
    fn test_unknown_license_fails_closed() {
        for raw in ["", "   ", "unknown", "NOASSERTION", "custom-mystery-v1"] {
            let decision = evaluate_license_gate(&make_req("mystery-ds", raw));
            assert_eq!(decision.tier, LicenseTier::Unknown, "expected Unknown for {raw:?}");
            assert!(!decision.allowed_for_training);
            assert!(!decision.allowed_for_rag);
            assert!(!decision.distillation_taint_risk);
        }
    }

    #[test]
    fn test_bilingual_en_th_reasons_and_serde_snake_case() {
        let samples = [
            make_req("ds-free", "MIT"),
            make_req("ds-sa", "CC-BY-SA-4.0"),
            make_req("ds-nc", "CC-BY-NC-4.0"),
            make_req("ds-rag", "CC-BY-ND-4.0"),
            LicenseCheckRequest {
                dataset_name: "ds-q".to_string(),
                license: "Apache-2.0".to_string(),
                notes: Some("weight-trap".to_string()),
                allow_share_alike: false,
                allow_non_commercial: false,
                target_use: "finetune_weights".to_string(),
            },
            make_req("ds-unk", ""),
        ];

        let expected_serde = [
            "\"free_commercial\"",
            "\"share_alike\"",
            "\"non_commercial\"",
            "\"rag_only\"",
            "\"quarantined\"",
            "\"unknown\"",
        ];

        for (req, expected_json) in samples.iter().zip(expected_serde) {
            let dec = evaluate_license_gate(req);
            assert!(!dec.reason_en.is_empty());
            assert!(!dec.reason_th.is_empty());
            assert!(contains_thai(&dec.reason_th), "missing Thai text in {}", dec.reason_th);
            let serialized = serde_json::to_string(&dec.tier).expect("serialize LicenseTier");
            assert_eq!(serialized, expected_json);
        }
    }

    #[test]
    fn test_batch_audit_dataset_licenses() {
        let mut req_tainted = make_req("tainted-sft", "MIT");
        req_tainted.notes = Some("claude output traces".to_string());

        let requests = [
            make_req("clean-mit", "MIT"),
            make_req("clean-apache", "Apache-2.0"),
            make_req("wiki-sa", "CC-BY-SA-4.0"),
            make_req("nd-docs", "CC-BY-ND-4.0"),
            make_req("nc-research", "CC-BY-NC-4.0"),
            make_req("unverified-ds", ""),
            req_tainted,
        ];

        let report = audit_dataset_licenses(&requests);
        assert_eq!(report["total"].as_u64(), Some(7));
        assert_eq!(report["passed"].as_u64(), Some(2));
        assert_eq!(report["rag_only"].as_u64(), Some(2));
        assert_eq!(report["blocked"].as_u64(), Some(2));
        assert_eq!(report["quarantined"].as_u64(), Some(1));
        assert_eq!(report["distillation_taint_flagged"].as_u64(), Some(2));
        assert_eq!(
            report["decisions"].as_array().map(Vec::len),
            Some(7)
        );
    }

    #[test]
    fn test_no_false_positives_on_open_teachers() {
        let mut req = make_req("open-synth", "Apache-2.0");
        req.notes = Some(
            "Generated with openai/gpt-oss-20b (Apache-2.0) and openai/whisper-large-v3-turbo (MIT)"
                .to_string(),
        );
        let dec = evaluate_license_gate(&req);
        assert_eq!(dec.tier, LicenseTier::FreeCommercial);
        assert!(!dec.distillation_taint_risk);
        assert!(dec.allowed_for_training);
        assert!(dec.allowed_for_rag);
    }

    #[test]
    fn test_hf_repo_clean_mit_and_apache_approved() {
        let mit_tags = ["license:mit".to_string(), "language:th".to_string()];
        let mit_dec = check_hf_repo_license_safety(
            "pythainlp/thai-clean-mit",
            Some("mit"),
            &mit_tags,
            false,
            false,
        );
        assert_eq!(mit_dec.dataset_name, "pythainlp/thai-clean-mit");
        assert_eq!(mit_dec.normalized_license, "mit");
        assert_eq!(mit_dec.tier, LicenseTier::FreeCommercial);
        assert!(mit_dec.allowed_for_training);
        assert!(mit_dec.allowed_for_rag);
        assert!(!mit_dec.distillation_taint_risk);
        assert!(!mit_dec.reason_en.is_empty());
        assert!(contains_thai(&mit_dec.reason_th));

        let apache_tags = [
            "license:apache-2.0".to_string(),
            "task_categories:text-generation".to_string(),
        ];
        let apache_dec = check_hf_repo_license_safety(
            "scb10x/thai-open-corpus",
            None,
            &apache_tags,
            false,
            false,
        );
        assert_eq!(apache_dec.normalized_license, "apache-2.0");
        assert_eq!(apache_dec.tier, LicenseTier::FreeCommercial);
        assert!(apache_dec.allowed_for_training);
        assert!(apache_dec.allowed_for_rag);
        assert!(!apache_dec.distillation_taint_risk);

        let cc_by_tags = ["license:cc-by-4.0".to_string()];
        let cc_by_dec = check_hf_repo_license_safety(
            "nectec/thai-cc-by",
            None,
            &cc_by_tags,
            false,
            false,
        );
        assert_eq!(cc_by_dec.tier, LicenseTier::FreeCommercial);
        assert!(cc_by_dec.allowed_for_training);
    }

    #[test]
    fn test_hf_repo_sharegpt_and_gpt4_distillation_taint_blocked() {
        let sharegpt_dec = check_hf_repo_license_safety(
            "anon/ShareGPT_Vicuna_unfiltered",
            Some("apache-2.0"),
            &["license:apache-2.0".to_string()],
            true,
            true,
        );
        assert_eq!(sharegpt_dec.tier, LicenseTier::Quarantined);
        assert!(sharegpt_dec.distillation_taint_risk);
        assert!(!sharegpt_dec.allowed_for_training);
        assert!(!sharegpt_dec.allowed_for_rag);
        assert!(contains_thai(&sharegpt_dec.reason_th));

        let gpt4_tag_dec = check_hf_repo_license_safety(
            "org/thai-instructions",
            Some("mit"),
            &["license:mit".to_string(), "gpt-4".to_string()],
            false,
            false,
        );
        assert_eq!(gpt4_tag_dec.tier, LicenseTier::Quarantined);
        assert!(gpt4_tag_dec.distillation_taint_risk);
        assert!(!gpt4_tag_dec.allowed_for_training);
        assert!(!gpt4_tag_dec.allowed_for_rag);

        let gpt4_repo_dec = check_hf_repo_license_safety(
            "org/thai-gpt4-synthetic",
            Some("mit"),
            &[],
            false,
            false,
        );
        assert_eq!(gpt4_repo_dec.tier, LicenseTier::Quarantined);
        assert!(gpt4_repo_dec.distillation_taint_risk);
        assert!(!gpt4_repo_dec.allowed_for_training);

        let distilled_dec = check_hf_repo_license_safety(
            "org/thai-qa",
            Some("apache-2.0"),
            &["distilled-from-gpt".to_string()],
            false,
            false,
        );
        assert_eq!(distilled_dec.tier, LicenseTier::Quarantined);
        assert!(distilled_dec.distillation_taint_risk);
        assert!(!distilled_dec.allowed_for_training);

        let claude_dec = check_hf_repo_license_safety(
            "org/thai-sft",
            Some("mit"),
            &["claude-3".to_string()],
            false,
            false,
        );
        assert_eq!(claude_dec.tier, LicenseTier::Quarantined);
        assert!(claude_dec.distillation_taint_risk);
        assert!(!claude_dec.allowed_for_training);

        let no_distill_dec = check_hf_repo_license_safety(
            "org/thai-reference",
            Some("apache-2.0"),
            &["license:apache-2.0".to_string(), "no-distillation".to_string()],
            false,
            false,
        );
        assert_eq!(no_distill_dec.tier, LicenseTier::RagOnly);
        assert!(no_distill_dec.distillation_taint_risk);
        assert!(!no_distill_dec.allowed_for_training);
        assert!(no_distill_dec.allowed_for_rag);
    }

    #[test]
    fn test_hf_repo_cc_by_nc_and_restricted_tags_blocked() {
        let nc_tags = ["license:cc-by-nc-4.0".to_string(), "language:th".to_string()];
        let nc_dec = check_hf_repo_license_safety(
            "org/academic-thai-corpus",
            None,
            &nc_tags,
            false,
            false,
        );
        assert_eq!(nc_dec.normalized_license, "cc-by-nc-4.0");
        assert_eq!(nc_dec.tier, LicenseTier::NonCommercial);
        assert!(!nc_dec.allowed_for_training);
        assert!(!nc_dec.allowed_for_rag);
        assert!(!nc_dec.distillation_taint_risk);
        assert!(contains_thai(&nc_dec.reason_th));

        // Strictest-wins: NC tag overrides permissive card_license.
        let strict_dec = check_hf_repo_license_safety(
            "org/mixed-license-ds",
            Some("mit"),
            &nc_tags,
            false,
            false,
        );
        assert_eq!(strict_dec.tier, LicenseTier::NonCommercial);
        assert!(!strict_dec.allowed_for_training);

        // Llama3 and Gemma license tags are classified as NonCommercial.
        for tag in ["license:llama3", "license:gemma"] {
            let dec = check_hf_repo_license_safety(
                "org/model-derivatives",
                None,
                &[tag.to_string()],
                false,
                false,
            );
            assert_eq!(dec.tier, LicenseTier::NonCommercial, "expected NonCommercial for {tag}");
            assert!(!dec.allowed_for_training);
            assert!(!dec.allowed_for_rag);
        }

        // ShareAlike tag holds for RAG-only by default and allows training on opt-in.
        let sa_tags = ["license:cc-by-sa-4.0".to_string()];
        let sa_default = check_hf_repo_license_safety(
            "org/thai-wiki-dump",
            None,
            &sa_tags,
            false,
            false,
        );
        assert_eq!(sa_default.tier, LicenseTier::ShareAlike);
        assert!(!sa_default.allowed_for_training);
        assert!(sa_default.allowed_for_rag);

        let sa_opt_in = check_hf_repo_license_safety(
            "org/thai-wiki-dump",
            None,
            &sa_tags,
            true,
            false,
        );
        assert_eq!(sa_opt_in.tier, LicenseTier::ShareAlike);
        assert!(sa_opt_in.allowed_for_training);
    }

    #[test]
    fn test_hf_repo_open_weight_teacher_carveout_whisper_and_gpt_oss() {
        let whisper_dec = check_hf_repo_license_safety(
            "openai/whisper-large-v3",
            Some("apache-2.0"),
            &[
                "license:apache-2.0".to_string(),
                "automatic-speech-recognition".to_string(),
                "openai".to_string(),
            ],
            false,
            false,
        );
        assert_eq!(whisper_dec.dataset_name, "openai/whisper-large-v3");
        assert_eq!(whisper_dec.tier, LicenseTier::FreeCommercial);
        assert!(whisper_dec.allowed_for_training);
        assert!(whisper_dec.allowed_for_rag);
        assert!(!whisper_dec.distillation_taint_risk);

        let gpt_oss_dec = check_hf_repo_license_safety(
            "openai/gpt-oss-20b",
            Some("apache-2.0"),
            &[
                "license:apache-2.0".to_string(),
                "distilled-from-gpt-oss-20b".to_string(),
            ],
            false,
            false,
        );
        assert_eq!(gpt_oss_dec.tier, LicenseTier::FreeCommercial);
        assert!(gpt_oss_dec.allowed_for_training);
        assert!(gpt_oss_dec.allowed_for_rag);
        assert!(!gpt_oss_dec.distillation_taint_risk);
    }

    #[test]
    fn test_hf_repo_unknown_and_other_license_fails_closed() {
        let missing_dec = check_hf_repo_license_safety(
            "org/unlicensed-thai-dataset",
            None,
            &["language:th".to_string()],
            true,
            true,
        );
        assert_eq!(missing_dec.normalized_license, "unknown");
        assert_eq!(missing_dec.tier, LicenseTier::Unknown);
        assert!(!missing_dec.allowed_for_training);
        assert!(!missing_dec.allowed_for_rag);
        assert!(!missing_dec.distillation_taint_risk);
        assert!(contains_thai(&missing_dec.reason_th));

        let other_dec = check_hf_repo_license_safety(
            "org/custom-terms-dataset",
            None,
            &["license:other".to_string()],
            true,
            true,
        );
        assert_eq!(other_dec.normalized_license, "other");
        assert_eq!(other_dec.tier, LicenseTier::Unknown);
        assert!(!other_dec.allowed_for_training);
        assert!(!other_dec.allowed_for_rag);
        assert!(!other_dec.distillation_taint_risk);
    }

    #[test]
    fn test_spdx_and_expressions_strictest_wins() {
        let mut sa_req = make_req("mixed-code-ds", "MIT AND GPL-3.0");
        let sa_dec = evaluate_license_gate(&sa_req);
        assert_eq!(sa_dec.tier, LicenseTier::ShareAlike);
        assert!(!sa_dec.allowed_for_training);
        assert!(sa_dec.allowed_for_rag);
        assert!(!sa_dec.distillation_taint_risk);

        sa_req.allow_share_alike = true;
        let sa_opt_in = evaluate_license_gate(&sa_req);
        assert_eq!(sa_opt_in.tier, LicenseTier::ShareAlike);
        assert!(sa_opt_in.allowed_for_training);

        let nc_dec = evaluate_license_gate(&make_req("mixed-nc-ds", "Apache-2.0 AND CC-BY-NC-4.0"));
        assert_eq!(nc_dec.tier, LicenseTier::NonCommercial);
        assert!(!nc_dec.allowed_for_training);
        assert!(!nc_dec.allowed_for_rag);
        assert!(!nc_dec.distillation_taint_risk);

        let mut prop_req = make_req("mixed-prop-ds", "MIT AND proprietary");
        prop_req.allow_share_alike = true;
        prop_req.allow_non_commercial = true;
        let prop_dec = evaluate_license_gate(&prop_req);
        assert_eq!(prop_dec.tier, LicenseTier::Quarantined);
        assert!(prop_dec.distillation_taint_risk);
        assert!(!prop_dec.allowed_for_training);
        assert!(!prop_dec.allowed_for_rag);

        // Parenthesized compound expression & fail-closed unknown clause.
        let (paren_tier, paren_taint) = classify_license("(MIT OR Apache-2.0) AND GPL-3.0", None);
        assert_eq!(paren_tier, LicenseTier::ShareAlike);
        assert!(!paren_taint);

        let (unk_tier, unk_taint) = classify_license("MIT AND custom-unverified-v1", None);
        assert_eq!(unk_tier, LicenseTier::Unknown);
        assert!(!unk_taint);

        let (nc_nd_tier, nc_nd_taint) = classify_license("CC-BY-NC-4.0 AND CC-BY-ND-4.0", None);
        assert_eq!(nc_nd_tier, LicenseTier::Quarantined);
        assert!(nc_nd_taint);
    }

    #[test]
    fn test_spdx_or_expressions_most_permissive_and_taint_fail_closed() {
        let dual_free = evaluate_license_gate(&make_req("rust-crate-corpus", "MIT OR Apache-2.0"));
        assert_eq!(dual_free.tier, LicenseTier::FreeCommercial);
        assert!(dual_free.allowed_for_training);
        assert!(dual_free.allowed_for_rag);
        assert!(!dual_free.distillation_taint_risk);

        let perm_or_gpl = evaluate_license_gate(&make_req("dual-gpl-corpus", "Apache-2.0 OR GPL-3.0"));
        assert_eq!(perm_or_gpl.tier, LicenseTier::FreeCommercial);
        assert!(perm_or_gpl.allowed_for_training);
        assert!(perm_or_gpl.allowed_for_rag);
        assert!(!perm_or_gpl.distillation_taint_risk);

        let nc_or_sa = evaluate_license_gate(&make_req("dual-cc-corpus", "CC-BY-NC-4.0 OR CC-BY-SA-4.0"));
        assert_eq!(nc_or_sa.tier, LicenseTier::ShareAlike);
        assert!(!nc_or_sa.allowed_for_training);
        assert!(nc_or_sa.allowed_for_rag);
        assert!(!nc_or_sa.distillation_taint_risk);

        let (prec_tier, prec_taint) =
            classify_license("MIT OR (GPL-3.0 AND CC-BY-NC-4.0)", None);
        assert_eq!(prec_tier, LicenseTier::FreeCommercial);
        assert!(!prec_taint);

        // Even under a permissive dual-license, taint in notes or dataset_name MUST fail closed.
        let mut tainted_notes_req = make_req("dual-license-sft", "MIT OR Apache-2.0");
        tainted_notes_req.notes = Some("Synthetic dialogues distilled-from-claude".to_string());
        let tainted_notes_dec = evaluate_license_gate(&tainted_notes_req);
        assert_eq!(tainted_notes_dec.tier, LicenseTier::Quarantined);
        assert!(tainted_notes_dec.distillation_taint_risk);
        assert!(!tainted_notes_dec.allowed_for_training);
        assert!(!tainted_notes_dec.allowed_for_rag);

        let tainted_name_dec =
            evaluate_license_gate(&make_req("allenai/wildchat-gpt4", "Apache-2.0 OR GPL-3.0"));
        assert_eq!(tainted_name_dec.tier, LicenseTier::Quarantined);
        assert!(tainted_name_dec.distillation_taint_risk);
        assert!(!tainted_name_dec.allowed_for_training);
        assert!(!tainted_name_dec.allowed_for_rag);
    }

    #[test]
    fn test_spdx_with_exception_suffixes() {
        let llvm_dec =
            evaluate_license_gate(&make_req("llvm-ir-corpus", "Apache-2.0 WITH LLVM-exception"));
        assert_eq!(llvm_dec.tier, LicenseTier::FreeCommercial);
        assert!(llvm_dec.allowed_for_training);
        assert!(llvm_dec.allowed_for_rag);
        assert!(!llvm_dec.distillation_taint_risk);

        let classpath_dec = evaluate_license_gate(&make_req(
            "openjdk-corpus",
            "GPL-2.0-only WITH Classpath-exception-2.0",
        ));
        assert_eq!(classpath_dec.tier, LicenseTier::ShareAlike);
        assert!(!classpath_dec.allowed_for_training);
        assert!(classpath_dec.allowed_for_rag);
        assert!(!classpath_dec.distillation_taint_risk);

        let (or_with_tier, or_with_taint) =
            classify_license("(Apache-2.0 WITH LLVM-exception) OR GPL-3.0", None);
        assert_eq!(or_with_tier, LicenseTier::FreeCommercial);
        assert!(!or_with_taint);

        let (and_with_tier, and_with_taint) =
            classify_license("(Apache-2.0 WITH LLVM-exception) AND CC-BY-NC-4.0", None);
        assert_eq!(and_with_tier, LicenseTier::NonCommercial);
        assert!(!and_with_taint);

        // Restrictive exception suffix must not be silently bypassed.
        let (nd_with_tier, nd_with_taint) =
            classify_license("Apache-2.0 WITH no-distillation", None);
        assert_eq!(nd_with_tier, LicenseTier::RagOnly);
        assert!(nd_with_taint);
    }

    #[test]
    fn test_zero_width_stealth_and_synthetic_taint_evasion_blocked() {
        let stealth_notes_cases = [
            ("MIT", "Generated by g\u{200B}pt-4 teacher"),
            ("Apache-2.0", "Derived from share\u{200B}gpt conversations"),
            ("MIT OR Apache-2.0", "\u{FEFF}distilled-from-\u{200C}claude outputs"),
            ("CC-BY-4.0", "Cleaned anthro\u{200D}pic-output traces"),
            ("MIT", "Synthetic QA from g\u{200C}emini-generated pipeline"),
        ];

        for (lic, stealth_note) in stealth_notes_cases {
            let mut req = make_req("stealth-notes-ds", lic);
            req.notes = Some(stealth_note.to_string());
            req.allow_share_alike = true;
            req.allow_non_commercial = true;
            let dec = evaluate_license_gate(&req);
            assert_eq!(
                dec.tier,
                LicenseTier::Quarantined,
                "expected Quarantined for stealth note {stealth_note:?}"
            );
            assert!(dec.distillation_taint_risk);
            assert!(!dec.allowed_for_training);
            assert!(!dec.allowed_for_rag);
        }

        let synthetic_dataset_names = [
            "org/share\u{200B}gpt-thai",
            "org/g\u{200B}pt-4-instruct",
            "org/gemini-generated-th",
            "org/anthropic-output-sft",
            "org/wildchat-gpt4",
            "org/ultrachat-gpt-200k",
            "lmsys/lmsys-chat-\u{200D}1m",
            "org/thai-synthetic-gpt",
            "org/distilled-from-gpt-v2",
            "org/distilled-from-claude-v1",
        ];

        for name in synthetic_dataset_names {
            let mut req = make_req(name, "MIT OR Apache-2.0");
            req.allow_share_alike = true;
            req.allow_non_commercial = true;
            let dec = evaluate_license_gate(&req);
            assert_eq!(
                dec.tier,
                LicenseTier::Quarantined,
                "expected Quarantined for dataset_name {name:?}"
            );
            assert!(dec.distillation_taint_risk);
            assert!(!dec.allowed_for_training);
            assert!(!dec.allowed_for_rag);
        }
    }

    #[test]
    fn test_clean_thai_and_code_datasets_no_false_positives() {
        let clean_cases = [
            ("typhoon-ocr", "Apache-2.0", LicenseTier::FreeCommercial, true, true),
            (
                "open-thai-instruct-cc0",
                "CC0-1.0",
                LicenseTier::FreeCommercial,
                true,
                true,
            ),
            ("wikipedia-th", "CC-BY-SA-4.0", LicenseTier::ShareAlike, false, true),
            (
                "stack-v2-permissive",
                "MIT OR Apache-2.0",
                LicenseTier::FreeCommercial,
                true,
                true,
            ),
            (
                "scb10x/typhoon-ocr",
                "Apache-2.0 WITH LLVM-exception",
                LicenseTier::FreeCommercial,
                true,
                true,
            ),
        ];

        for (name, lic, expected_tier, expected_train, expected_rag) in clean_cases {
            let dec = evaluate_license_gate(&make_req(name, lic));
            assert_eq!(dec.tier, expected_tier, "unexpected tier for {name} ({lic})");
            assert_eq!(
                dec.allowed_for_training, expected_train,
                "unexpected training allowance for {name}"
            );
            assert_eq!(
                dec.allowed_for_rag, expected_rag,
                "unexpected RAG allowance for {name}"
            );
            assert!(
                !dec.distillation_taint_risk,
                "false-positive taint for clean dataset {name}"
            );
            assert!(contains_thai(&dec.reason_th));
        }
    }

    #[test]
    fn test_evaluate_spdx_batch_clean_vs_tainted() {
        let clean_batch = [
            ("typhoon-open-corpus", "Apache-2.0"),
            ("thai-mit-qa", "MIT"),
            ("rust-dual-corpus", "MIT OR Apache-2.0"),
        ];
        let clean_report = evaluate_spdx_batch(&clean_batch);
        assert_eq!(clean_report["total"].as_u64(), Some(3));
        assert_eq!(clean_report["allowed_count"].as_u64(), Some(3));
        assert_eq!(clean_report["blocked_count"].as_u64(), Some(0));
        assert_eq!(clean_report["zero_taint_passed"].as_bool(), Some(true));
        assert_eq!(clean_report["decisions"].as_array().map(Vec::len), Some(3));

        let mixed_batch = [
            ("clean-apache", "Apache-2.0"),
            ("clean-mit", "MIT"),
            ("copyleft-code", "GPL-3.0"),
            ("academic-nc", "CC-BY-NC-4.0"),
            ("compound-gpl", "MIT AND GPL-3.0"),
            ("org/sharegpt-thai", "MIT OR Apache-2.0"),
        ];
        let mixed_report = evaluate_spdx_batch(&mixed_batch);
        assert_eq!(mixed_report["total"].as_u64(), Some(6));
        assert_eq!(mixed_report["allowed_count"].as_u64(), Some(2));
        assert_eq!(mixed_report["blocked_count"].as_u64(), Some(4));
        assert_eq!(mixed_report["zero_taint_passed"].as_bool(), Some(false));

        let decisions = mixed_report["decisions"]
            .as_array()
            .expect("decisions should be a JSON array");
        assert_eq!(decisions.len(), 6);
        assert_eq!(decisions[0]["allowed_for_training"].as_bool(), Some(true));
        assert_eq!(decisions[2]["tier"].as_str(), Some("share_alike"));
        assert_eq!(decisions[2]["allowed_for_training"].as_bool(), Some(false));
        assert_eq!(decisions[3]["tier"].as_str(), Some("non_commercial"));
        assert_eq!(decisions[3]["allowed_for_training"].as_bool(), Some(false));
        assert_eq!(decisions[4]["tier"].as_str(), Some("share_alike"));
        assert_eq!(decisions[4]["allowed_for_training"].as_bool(), Some(false));
        assert_eq!(decisions[5]["tier"].as_str(), Some("quarantined"));
        assert_eq!(decisions[5]["distillation_taint_risk"].as_bool(), Some(true));
        assert_eq!(decisions[5]["allowed_for_training"].as_bool(), Some(false));
    }

    #[test]
    fn test_phase38_license_gate_survives_5000_nested_parens_and_bidi_taint() {
        let open_5000 = "(".repeat(5_000);
        let close_5000 = ")".repeat(5_000);

        let nested_mit = format!("{open_5000}MIT{close_5000}");
        let mit_dec = evaluate_license_gate(&make_req("deep-mit", &nested_mit));
        assert_eq!(mit_dec.tier, LicenseTier::Unknown);
        assert!(!mit_dec.allowed_for_training);
        assert!(!mit_dec.allowed_for_rag);
        assert!(!mit_dec.distillation_taint_risk);

        // Even with allow_share_alike=true, depth overflow on GPL must fail closed to Unknown.
        let nested_gpl = format!("{open_5000}GPL-3.0{close_5000}");
        let mut gpl_req = make_req("deep-gpl", &nested_gpl);
        gpl_req.allow_share_alike = true;
        let gpl_dec = evaluate_license_gate(&gpl_req);
        assert_eq!(gpl_dec.tier, LicenseTier::Unknown);
        assert!(!gpl_dec.allowed_for_training);
        assert!(!gpl_dec.allowed_for_rag);

        let nested_empty = format!("{open_5000}{close_5000}");
        let empty_dec = evaluate_license_gate(&make_req("deep-empty", &nested_empty));
        assert_eq!(empty_dec.tier, LicenseTier::Unknown);
        assert!(!empty_dec.allowed_for_training);
        assert!(!empty_dec.allowed_for_rag);

        // Exact boundary check at MAX_SPDX_DEPTH vs MAX_SPDX_DEPTH + 1.
        let open_max = "(".repeat(MAX_SPDX_DEPTH);
        let close_max = ")".repeat(MAX_SPDX_DEPTH);
        let at_limit = format!("{open_max}MIT{close_max}");
        let at_limit_dec = evaluate_license_gate(&make_req("at-limit", &at_limit));
        assert_eq!(at_limit_dec.tier, LicenseTier::FreeCommercial);
        assert!(at_limit_dec.allowed_for_training);

        let over_limit = format!("({at_limit})");
        let over_limit_dec = evaluate_license_gate(&make_req("over-limit", &over_limit));
        assert_eq!(over_limit_dec.tier, LicenseTier::Unknown);
        assert!(!over_limit_dec.allowed_for_training);
        assert!(!over_limit_dec.allowed_for_rag);

        // Soft hyphen (\u{00AD}) and BiDi controls (\u{202E}..=\u{2069}) must not evade taint.
        let mut shy_notes_req = make_req("clean-ds", "MIT");
        shy_notes_req.notes = Some("derived from sha\u{00AD}regpt dialogues".to_string());
        shy_notes_req.allow_share_alike = true;
        shy_notes_req.allow_non_commercial = true;
        let shy_notes_dec = evaluate_license_gate(&shy_notes_req);
        assert_eq!(shy_notes_dec.tier, LicenseTier::Quarantined);
        assert!(shy_notes_dec.distillation_taint_risk);
        assert!(!shy_notes_dec.allowed_for_training);
        assert!(!shy_notes_dec.allowed_for_rag);

        let shy_name_dec =
            evaluate_license_gate(&make_req("org/sha\u{00AD}regpt-thai", "Apache-2.0"));
        assert_eq!(shy_name_dec.tier, LicenseTier::Quarantined);
        assert!(shy_name_dec.distillation_taint_risk);
        assert!(!shy_name_dec.allowed_for_training);
        assert!(!shy_name_dec.allowed_for_rag);

        let mut bidi_taint_req = make_req("clean-ds", "MIT OR Apache-2.0");
        bidi_taint_req.notes = Some("synthetic g\u{202E}pt-4 and \u{2066}sharegpt\u{2069}".to_string());
        let bidi_taint_dec = evaluate_license_gate(&bidi_taint_req);
        assert_eq!(bidi_taint_dec.tier, LicenseTier::Quarantined);
        assert!(bidi_taint_dec.distillation_taint_risk);
        assert!(!bidi_taint_dec.allowed_for_training);
        assert!(!bidi_taint_dec.allowed_for_rag);

        // BiDi override inside copyleft license identifier ("g\u{202E}pl") must still be caught.
        let bidi_gpl_dec = evaluate_license_gate(&make_req("stealth-gpl", "g\u{202E}pl"));
        assert_eq!(bidi_gpl_dec.normalized_license, "gpl");
        assert_eq!(bidi_gpl_dec.tier, LicenseTier::ShareAlike);
        assert!(!bidi_gpl_dec.allowed_for_training);
        assert!(bidi_gpl_dec.allowed_for_rag);

        let bidi_compound_dec =
            evaluate_license_gate(&make_req("stealth-compound", "MIT AND g\u{202E}pl-3.0"));
        assert_eq!(bidi_compound_dec.tier, LicenseTier::ShareAlike);
        assert!(!bidi_compound_dec.allowed_for_training);
        assert!(bidi_compound_dec.allowed_for_rag);
    }

    #[test]
    fn test_phase40_spdx_with_allowlist_or_taint_and_malformed_fail_closed() {
        // 1. WITH allowlist: safe SPDX exceptions preserve base tier, unknown exceptions fail closed.
        for expr in [
            "Apache-2.0 WITH LLVM-exception",
            "MIT WITH Bison-exception-2.2",
            "Apache-2.0 WITH Swift-exception",
            "MIT WITH SHL-2.0",
        ] {
            let dec = evaluate_license_gate(&make_req("safe-exc", expr));
            assert_eq!(dec.tier, LicenseTier::FreeCommercial, "expected FreeCommercial for {expr}");
            assert!(dec.allowed_for_training);
            assert!(!dec.distillation_taint_risk);
        }

        let unknown_exc = evaluate_license_gate(&make_req("custom-exc", "MIT WITH custom-no-ai"));
        assert_eq!(unknown_exc.tier, LicenseTier::Unknown);
        assert!(!unknown_exc.allowed_for_training);
        assert!(!unknown_exc.allowed_for_rag);
        assert!(!unknown_exc.distillation_taint_risk);

        let sa_exc = evaluate_license_gate(&make_req("sa-exc", "MIT WITH CC-BY-SA-4.0"));
        assert_eq!(sa_exc.tier, LicenseTier::ShareAlike);
        assert!(!sa_exc.allowed_for_training);

        let taint_exc = evaluate_license_gate(&make_req("taint-exc", "MIT WITH gpt-4"));
        assert_eq!(taint_exc.tier, LicenseTier::Quarantined);
        assert!(taint_exc.distillation_taint_risk);

        // 2. combine_or NEVER downgrades distillation taint or quarantine.
        for expr in [
            "MIT OR gpt-4",
            "MIT OR no-distillation",
            "MIT OR CC-BY-ND-4.0",
            "Apache-2.0 OR proprietary",
        ] {
            let dec = evaluate_license_gate(&make_req("tainted-or", expr));
            assert_eq!(dec.tier, LicenseTier::Quarantined, "expected Quarantined for {expr}");
            assert!(dec.distillation_taint_risk);
            assert!(!dec.allowed_for_training);
            assert!(!dec.allowed_for_rag);
        }

        // 3. Malformed compound SPDX fails closed (Quarantined if tainted, else Unknown).
        for malformed in ["MIT AND (GPL-3.0", "MIT OR )", "MIT AND", "MIT WITH"] {
            let mut req = make_req("malformed-spdx", malformed);
            req.allow_share_alike = true;
            let dec = evaluate_license_gate(&req);
            assert_eq!(dec.tier, LicenseTier::Unknown, "expected Unknown for {malformed}");
            assert!(!dec.allowed_for_training);
            assert!(!dec.allowed_for_rag);
            assert!(!dec.distillation_taint_risk);
        }

        for malformed_tainted in ["MIT AND (gpt-4", "MIT AND (no-distillation"] {
            let dec = evaluate_license_gate(&make_req("malformed-taint", malformed_tainted));
            assert_eq!(
                dec.tier,
                LicenseTier::Quarantined,
                "expected Quarantined for {malformed_tainted}"
            );
            assert!(dec.distillation_taint_risk);
            assert!(!dec.allowed_for_training);
            assert!(!dec.allowed_for_rag);
        }
    }
}
