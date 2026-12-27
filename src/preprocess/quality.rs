//! Pure-Rust language detection, quality scoring, refusal/repetition filtering,
//! bilingual user-turn intent classification, and Thai-aware token estimation
//! & UTF-8 safe chunking.

use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};

const CODE_MARKERS: [&str; 9] = [
    "fn ", "def ", "import ", "const ", "class ", "pub ", "->", "=>", "```",
];

const STRONG_CODE_MARKERS: [&str; 6] = ["fn ", "def ", "const ", "pub ", "=>", "```"];

const CODE_LINE_PREFIXES: [&str; 6] = ["fn ", "def ", "import ", "const ", "class ", "pub "];

const REFUSAL_PATTERNS: &[&str] = &[
    // English boilerplate refusals
    "as an ai language model",
    "as an ai,",
    "as an artificial intelligence",
    "i cannot fulfill this request",
    "i can't fulfill this request",
    "i am unable to fulfill this request",
    "i'm unable to fulfill this request",
    "i'm sorry, but i can't",
    "i'm sorry, but i cannot",
    "i am sorry, but i can't",
    "i am sorry, but i cannot",
    "sorry, but i can't assist",
    "sorry, i cannot assist",
    "i cannot assist with that",
    "i can't assist with that",
    "i cannot help with that",
    "i can't help with that",
    "i cannot provide instructions for",
    "i cannot generate content that",
    "against my ethical guidelines",
    "against my programming",
    "violates my safety guidelines",
    // Thai boilerplate refusals
    "ขออภัย ฉันไม่สามารถ",
    "ขออภัยค่ะ ฉันไม่สามารถ",
    "ขออภัยค่ะ ดิฉันไม่สามารถ",
    "ขออภัยครับ ผมไม่สามารถ",
    "ขออภัย ไม่สามารถ",
    "ขอโทษด้วย",
    "ในฐานะ ai ฉันไม่สามารถ",
    "ในฐานะที่เป็น ai",
    "ในฐานะโมเดลภาษา",
    "ฉันไม่สามารถดำเนินการตามคำขอนี้ได้",
    "ผมไม่สามารถดำเนินการตามคำขอนี้ได้",
    "ไม่สามารถตอบคำถามนี้ได้",
    "ไม่สามารถช่วยเหลือในเรื่องนี้ได้",
    "ไม่สามารถให้ข้อมูลเกี่ยวกับเรื่องนี้ได้",
    "ขัดต่อนโยบายความปลอดภัย",
];

const TRIVIAL_ANSWERS: [&str; 27] = [
    "ok",
    "okay",
    "yes",
    "no",
    "yep",
    "nope",
    "sure",
    "done",
    "thanks",
    "thank",
    "fine",
    "good",
    "great",
    "nice",
    "k",
    "y",
    "n",
    "ครับ",
    "ค่ะ",
    "คะ",
    "ได้",
    "โอเค",
    "ใช่",
    "ไม่",
    "ตกลง",
    "เสร็จแล้ว",
    "ขอบคุณ",
];

#[inline]
fn is_thai_char(c: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&c)
}

#[inline]
fn is_thai_combining_mark(c: char) -> bool {
    // Include SARA AM (U+0E33), which is a SpacingMark in UAX #29 and follows tone marks (e.g. "น้ำ").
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
                | '\u{200D}'
                | '\u{20E3}'
                | '\u{FE0E}'
                | '\u{FE0F}'
                | '\u{1F3FB}'..='\u{1F3FF}'
                | '\u{E0020}'..='\u{E007F}'
        )
}

#[inline]
fn is_cjk_char(c: char) -> bool {
    ('\u{4E00}'..='\u{9FFF}').contains(&c)
        || ('\u{3400}'..='\u{4DBF}').contains(&c)
        || ('\u{3040}'..='\u{309F}').contains(&c)
        || ('\u{30A0}'..='\u{30FF}').contains(&c)
        || ('\u{AC00}'..='\u{D7AF}').contains(&c)
        || ('\u{3000}'..='\u{303F}').contains(&c)
        || ('\u{FF00}'..='\u{FFEF}').contains(&c)
}

fn has_strong_code_signal(text: &str, thai_prose_dominant: bool) -> bool {
    if text.matches("```").count() >= 2 {
        return true;
    }

    let code_lines = text
        .lines()
        .filter(|line| {
            let trimmed = line.trim_start();
            CODE_LINE_PREFIXES
                .iter()
                .any(|prefix| trimmed.starts_with(prefix))
        })
        .count();

    if code_lines >= 2 {
        return true;
    }

    // Inline mentions of symbols like `fn ` or `::` inside Thai prose without
    // fenced blocks or code-prefixed lines are developer questions, not raw code.
    if thai_prose_dominant && code_lines == 0 {
        return false;
    }

    let distinct_markers = CODE_MARKERS.iter().filter(|m| text.contains(**m)).count();
    let strong_markers = STRONG_CODE_MARKERS
        .iter()
        .filter(|m| text.contains(**m))
        .count();

    let has_code_punct = (text.contains('{') && text.contains('}'))
        || text.contains("();")
        || text.contains("():")
        || text.contains("::")
        || text.contains(";\n");

    (distinct_markers >= 2 && (strong_markers >= 1 || has_code_punct))
        || (strong_markers >= 1 && has_code_punct)
}

/// Detects the primary language/type of `text`.
///
/// Returns:
/// - `"code"` if `text` exhibits a strong source-code signal
/// - `"th"` if Thai characters make up at least 35% of letters
/// - `"mixed"` for Thai-English code-switching (including Thai developer prompts with heavy technical terms)
/// - `"en"` if ASCII letters >= 50%
/// - `"other"` otherwise
pub fn detect_language(text: &str) -> &'static str {
    if text.trim().is_empty() {
        return "other";
    }

    let mut thai_chars = 0usize;
    let mut ascii_letters = 0usize;
    let mut other_letters = 0usize;

    for c in text.chars() {
        if is_thai_char(c) {
            thai_chars += 1;
        } else if c.is_ascii_alphabetic() {
            ascii_letters += 1;
        } else if c.is_alphabetic() {
            other_letters += 1;
        }
    }

    let total_letters = thai_chars + ascii_letters + other_letters;
    let thai_ratio = if total_letters > 0 {
        thai_chars as f64 / total_letters as f64
    } else {
        0.0
    };
    let ascii_ratio = if total_letters > 0 {
        ascii_letters as f64 / total_letters as f64
    } else {
        0.0
    };

    let thai_prose_dominant = thai_chars >= 8 && thai_ratio >= 0.25;
    if has_strong_code_signal(text, thai_prose_dominant) {
        return "code";
    }

    if total_letters == 0 {
        return "other";
    }

    if thai_ratio >= 0.35 {
        "th"
    } else if (thai_ratio >= 0.10 && (ascii_ratio >= 0.20 || thai_chars >= 4))
        || (thai_chars >= 4 && thai_ratio >= 0.05 && ascii_ratio >= 0.20)
    {
        "mixed"
    } else if ascii_ratio >= 0.50 {
        "en"
    } else {
        "other"
    }
}

/// Detects short-to-medium boilerplate AI refusals in English and Thai.
///
/// Answers with 600 or more Unicode scalar values return `false` so longer
/// technical discussions *about* AI refusals are not falsely filtered out.
pub fn is_refusal(answer: &str) -> bool {
    let trimmed = answer.trim();
    if trimmed.is_empty() || trimmed.chars().nth(599).is_some() {
        return false;
    }

    let normalized = normalize_for_refusal(trimmed);
    REFUSAL_PATTERNS
        .iter()
        .any(|pattern| normalized.contains(pattern))
}

fn normalize_for_refusal(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut prev_space = false;

    for ch in text.chars() {
        let mapped = match ch {
            '\u{2018}' | '\u{2019}' => '\'',
            c if c.is_whitespace() => ' ',
            c => c,
        };

        if mapped == ' ' {
            if !prev_space {
                out.push(' ');
                prev_space = true;
            }
        } else {
            for lower in mapped.to_lowercase() {
                out.push(lower);
            }
            prev_space = false;
        }
    }

    out
}

/// Measures repetition in `text` across repeated non-empty lines, 8-char sliding
/// windows, and 4-word n-grams.
///
/// Returns a ratio in `[0.0, 1.0]` where `0.0` indicates fresh text and values
/// above `0.55` indicate a degenerate repetition loop. Fully UTF-8 char-safe.
pub fn repetition_ratio(text: &str) -> f64 {
    let trimmed = text.trim();
    if trimmed.is_empty() {
        return 0.0;
    }

    // 1. Repeated non-empty substantive lines (skip short delimiter-only lines like "}" or "```").
    let lines: Vec<String> = trimmed
        .lines()
        .map(str::trim)
        .filter(|line| line.chars().count() >= 4 && line.chars().any(char::is_alphanumeric))
        .map(str::to_lowercase)
        .collect();
    let line_ratio = if lines.len() >= 2 {
        let unique: HashSet<&str> = lines.iter().map(String::as_str).collect();
        1.0 - (unique.len() as f64 / lines.len() as f64)
    } else {
        0.0
    };

    // 2. Repeated 8-char sliding windows (whitespace collapsed so indentation does not skew).
    let mut collapsed_chars: Vec<char> = Vec::with_capacity(trimmed.chars().count());
    let mut prev_ws = false;
    for ch in trimmed.chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                collapsed_chars.push(' ');
                prev_ws = true;
            }
        } else {
            for lower in ch.to_lowercase() {
                collapsed_chars.push(lower);
            }
            prev_ws = false;
        }
    }
    let char_window_ratio = if collapsed_chars.len() >= 9 {
        let total_windows = collapsed_chars.len() - 7;
        let mut seen: HashSet<&[char]> = HashSet::with_capacity(total_windows.min(4096));
        for window in collapsed_chars.windows(8) {
            seen.insert(window);
        }
        1.0 - (seen.len() as f64 / total_windows as f64)
    } else {
        0.0
    };

    // 3. Repeated 4-word n-grams.
    let lowered = trimmed.to_lowercase();
    let words: Vec<&str> = lowered.split_whitespace().collect();
    let ngram_ratio = if words.len() >= 5 {
        let total_ngrams = words.len() - 3;
        let mut seen: HashSet<&[&str]> = HashSet::with_capacity(total_ngrams.min(4096));
        for ngram in words.windows(4) {
            seen.insert(ngram);
        }
        1.0 - (seen.len() as f64 / total_ngrams as f64)
    } else {
        0.0
    };

    line_ratio
        .max(char_window_ratio)
        .max(ngram_ratio)
        .clamp(0.0, 1.0)
}

fn is_trivial_answer(answer: &str) -> bool {
    let stripped = answer
        .trim()
        .trim_end_matches(['.', '!', '?', ',', ';', '。', '…'])
        .trim();

    if stripped.is_empty() {
        return true;
    }

    if stripped.len() > 64 {
        return false;
    }

    let cleaned = stripped.to_lowercase();
    TRIVIAL_ANSWERS.contains(&cleaned.as_str())
}

fn has_list_structure(text: &str) -> bool {
    text.lines().any(|line| {
        let trimmed = line.trim_start();
        trimmed.starts_with("- ")
            || trimmed.starts_with("* ")
            || trimmed.starts_with("• ")
            || trimmed
                .strip_prefix(|c: char| c.is_ascii_digit())
                .is_some_and(|rest| {
                    let rest = rest.trim_start_matches(|c: char| c.is_ascii_digit());
                    rest.starts_with(". ") || rest.starts_with(") ")
                })
    })
}

fn is_truncated_answer(answer_trimmed: &str) -> bool {
    if (answer_trimmed.matches("```").count() & 1) == 1 {
        return true;
    }

    if answer_trimmed.chars().nth(19).is_none() {
        return false;
    }

    if answer_trimmed.ends_with([':', ',', '\\', '(', '[', '{']) {
        return true;
    }

    answer_trimmed.lines().next_back().is_some_and(|last_line| {
        let last = last_line.trim();
        matches!(last, "-" | "*" | "•")
            || (!last.is_empty() && last.bytes().all(|b| b == b'#'))
            || last.strip_suffix(['.', ')']).is_some_and(|prefix| {
                !prefix.is_empty() && prefix.bytes().all(|b| b.is_ascii_digit())
            })
    })
}

/// Computes a deterministic quality score in `[0.0, 1.0]` for a `(prompt, answer)` pair.
///
/// Combines answer informativeness/length, prompt clarity, low-repetition bonus,
/// formatting structure bonus (paragraphs/lists/closed code blocks/headings), and
/// penalties for trivial 1-word answers, refusals, truncated cut-offs, or degenerate
/// repetition loops.
pub fn score_pair(prompt: &str, answer: &str) -> f64 {
    let prompt_trimmed = prompt.trim();
    let answer_trimmed = answer.trim();
    if answer_trimmed.is_empty() {
        return 0.0;
    }

    let answer_chars = answer_trimmed.chars().count();
    let prompt_chars = prompt_trimmed.chars().count();

    // Answer informativeness / length (0.0..=0.40)
    let length_score = match answer_chars {
        0..=9 => 0.05,
        10..=29 => 0.15,
        30..=99 => 0.28,
        100..=299 => 0.36,
        300..=6000 => 0.40,
        _ => 0.34,
    };

    // Prompt clarity (0.0..=0.20)
    let prompt_score = match prompt_chars {
        0 => 0.0,
        1..=7 => 0.05,
        8..=19 => 0.12,
        20..=2000 => 0.20,
        _ => 0.15,
    };

    // Low repetition bonus / loop penalty (-0.30..=0.25)
    let rep = repetition_ratio(answer_trimmed);
    let repetition_score = if rep <= 0.15 {
        0.25
    } else if rep <= 0.35 {
        0.18
    } else if rep <= 0.55 {
        0.08
    } else {
        -0.30
    };

    // Structure bonus: paragraphs, lists, closed code blocks/headings (0.0..=0.15)
    let mut structure_score = 0.0;
    if answer_trimmed.contains("\n\n") {
        structure_score += 0.05;
    }
    if has_list_structure(answer_trimmed) {
        structure_score += 0.05;
    }
    let code_fence_count = answer_trimmed.matches("```").count();
    let has_closed_code_block = code_fence_count >= 2 && (code_fence_count & 1) == 0;
    if has_closed_code_block
        || answer_trimmed
            .lines()
            .any(|line| line.trim_start().starts_with("# "))
    {
        structure_score += 0.05;
    }

    let mut score: f64 = length_score + prompt_score + repetition_score + structure_score;

    // Penalize echoing the prompt verbatim.
    if !prompt_trimmed.is_empty()
        && prompt_trimmed.to_lowercase() == answer_trimmed.to_lowercase()
    {
        score -= 0.25;
    }

    // Gently penalize obviously truncated or cut-off answers (e.g. odd ``` count)
    // so clean, complete answers rank higher in DPO/KTO pair scoring.
    if is_truncated_answer(answer_trimmed) {
        score -= 0.12;
    }

    // Penalize boilerplate refusals.
    if is_refusal(answer_trimmed) {
        score -= 0.35;
    }

    // Strongly penalize trivial 1-word acknowledgements.
    if is_trivial_answer(answer_trimmed) {
        score = (score - 0.45).min(0.15);
    }

    score.clamp(0.0, 1.0)
}

#[inline]
fn token_cost_from_counts(thai: usize, cjk: usize, ascii: usize, other: usize) -> usize {
    // Exact integer ceiling of (thai / 1.8) + (cjk / 1.2) + (ascii / 4.0) + (other / 2.0)
    // using common denominator 36: (20*thai + 30*cjk + 9*ascii + 18*other) / 36.
    let numerator = (thai as u128) * 20
        + (cjk as u128) * 30
        + (ascii as u128) * 9
        + (other as u128) * 18;
    numerator.div_ceil(36) as usize
}

/// Estimates token count using script-aware ratios:
/// - Thai (`\u{0E00}..=\u{0E7F}`): ~1.8 chars/token
/// - CJK: ~1.2 chars/token
/// - ASCII / Latin: ~4.0 chars/token
/// - Other Unicode: ~2.0 chars/token
pub fn estimate_tokens(text: &str) -> usize {
    if text.is_empty() {
        return 0;
    }

    let mut thai = 0usize;
    let mut cjk = 0usize;
    let mut ascii = 0usize;
    let mut other = 0usize;

    for c in text.chars() {
        if is_thai_char(c) {
            thai += 1;
        } else if is_cjk_char(c) {
            cjk += 1;
        } else if c.is_ascii() {
            ascii += 1;
        } else {
            other += 1;
        }
    }

    token_cost_from_counts(thai, cjk, ascii, other)
}

/// Splits a long `(prompt, answer)` pair into UTF-8 safe chunks that fit within
/// `max_tokens`, preserving paragraph, line, and character boundaries and
/// labeling split prompts with `(Part k/N)`.
pub fn chunk_answer_utf8(prompt: &str, answer: &str, max_tokens: usize) -> Vec<(String, String)> {
    if max_tokens == 0 || estimate_tokens(prompt) + estimate_tokens(answer) <= max_tokens {
        return vec![(prompt.to_string(), answer.to_string())];
    }

    // Reserve ~5 tokens for the " (Part k/N)" suffix added to each chunk's prompt.
    let prompt_overhead = estimate_tokens(prompt) + 5;
    let available = max_tokens.saturating_sub(prompt_overhead);
    let chunk_budget = if available > 0 {
        available
    } else {
        (max_tokens / 2).max(1)
    };

    let chunks = split_text_by_tokens(answer, chunk_budget);
    if chunks.len() <= 1 {
        return vec![(prompt.to_string(), answer.to_string())];
    }

    let total = chunks.len();
    chunks
        .into_iter()
        .enumerate()
        .map(|(idx, chunk)| {
            let labeled_prompt = if prompt.is_empty() {
                format!("(Part {}/{})", idx + 1, total)
            } else {
                format!("{} (Part {}/{})", prompt, idx + 1, total)
            };
            (labeled_prompt, chunk)
        })
        .collect()
}

fn split_text_by_tokens(text: &str, max_chunk_tokens: usize) -> Vec<String> {
    let mut chunks = Vec::new();
    let mut current = String::new();
    let mut current_tokens = 0usize;

    for paragraph in text.split("\n\n") {
        let para = paragraph.trim();
        if para.is_empty() {
            continue;
        }

        let para_tokens = estimate_tokens(para);
        if para_tokens <= max_chunk_tokens {
            append_segment(
                &mut chunks,
                &mut current,
                &mut current_tokens,
                para,
                para_tokens,
                "\n\n",
                1,
                max_chunk_tokens,
            );
        } else {
            flush_current(&mut chunks, &mut current, &mut current_tokens);
            for line in para.lines() {
                let line = line.trim();
                if line.is_empty() {
                    continue;
                }

                let line_tokens = estimate_tokens(line);
                if line_tokens <= max_chunk_tokens {
                    append_segment(
                        &mut chunks,
                        &mut current,
                        &mut current_tokens,
                        line,
                        line_tokens,
                        "\n",
                        1,
                        max_chunk_tokens,
                    );
                } else {
                    flush_current(&mut chunks, &mut current, &mut current_tokens);
                    for piece in split_line_utf8(line, max_chunk_tokens) {
                        chunks.push(piece);
                    }
                }
            }
            flush_current(&mut chunks, &mut current, &mut current_tokens);
        }
    }

    flush_current(&mut chunks, &mut current, &mut current_tokens);
    chunks
}

#[allow(clippy::too_many_arguments)]
fn append_segment(
    chunks: &mut Vec<String>,
    current: &mut String,
    current_tokens: &mut usize,
    segment: &str,
    segment_tokens: usize,
    separator: &str,
    separator_tokens: usize,
    max_chunk_tokens: usize,
) {
    if current.is_empty() {
        current.push_str(segment);
        *current_tokens = segment_tokens;
        return;
    }

    let candidate_tokens = current_tokens
        .saturating_add(separator_tokens)
        .saturating_add(segment_tokens);
    if candidate_tokens <= max_chunk_tokens {
        current.push_str(separator);
        current.push_str(segment);
        *current_tokens = candidate_tokens;
    } else {
        chunks.push(std::mem::take(current));
        current.push_str(segment);
        *current_tokens = segment_tokens;
    }
}

fn flush_current(chunks: &mut Vec<String>, current: &mut String, current_tokens: &mut usize) {
    if !current.is_empty() {
        chunks.push(std::mem::take(current));
    }
    *current_tokens = 0;
}

fn split_line_utf8(line: &str, max_chunk_tokens: usize) -> Vec<String> {
    let mut pieces = Vec::new();
    let mut rem = line.trim();

    while !rem.is_empty() {
        let mut thai = 0usize;
        let mut cjk = 0usize;
        let mut ascii = 0usize;
        let mut other = 0usize;
        let mut cut = 0usize;
        let mut last_ws_cut = None;
        let mut exceeded = false;
        let mut prev_was_zwj = false;
        let mut odd_ri = false;

        for (byte_idx, ch) in rem.char_indices() {
            let next_end = byte_idx + ch.len_utf8();
            let attached = prev_was_zwj
                || is_grapheme_extender(ch)
                || (odd_ri && is_regional_indicator(ch));

            if exceeded {
                // Keep trailing combining marks, SARA AM, ZWJ sequences, and flag pairs intact.
                if attached {
                    cut = next_end;
                    prev_was_zwj = ch == '\u{200D}';
                    odd_ri = is_regional_indicator(ch) && !odd_ri;
                    continue;
                }
                break;
            }

            if is_thai_char(ch) {
                thai += 1;
            } else if is_cjk_char(ch) {
                cjk += 1;
            } else if ch.is_ascii() {
                ascii += 1;
            } else {
                other += 1;
            }

            let cost = token_cost_from_counts(thai, cjk, ascii, other);
            if cost > max_chunk_tokens && cut > 0 {
                if attached {
                    cut = next_end;
                    exceeded = true;
                    prev_was_zwj = ch == '\u{200D}';
                    odd_ri = is_regional_indicator(ch) && !odd_ri;
                    continue;
                }
                break;
            }

            cut = next_end;
            if ch.is_whitespace() {
                last_ws_cut = Some(next_end);
            }
            prev_was_zwj = ch == '\u{200D}';
            odd_ri = is_regional_indicator(ch) && !odd_ri;
        }

        if cut == rem.len() {
            pieces.push(rem.to_string());
            break;
        }

        // Prefer a whitespace boundary in the second half of the slice when available.
        let split_at = match last_ws_cut {
            Some(ws) if ws > cut / 2 && ws < rem.len() => ws,
            _ => cut.max(rem.chars().next().map_or(0, char::len_utf8)),
        };

        let head = rem[..split_at].trim();
        if !head.is_empty() {
            pieces.push(head.to_string());
        }
        rem = rem[split_at..].trim_start();
    }

    pieces
}

/// High-level request intent / turn category for a user message, aligned with
/// upstream `factory.py`'s `kind()` classifier and extended for English + Thai.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum UserTurnKind {
    Asked,
    Steer,
    Correction,
    AgentBrief,
    ContextSummary,
    ToolNoise,
}

impl UserTurnKind {
    /// Returns the canonical `snake_case` label matching `serde` serialization.
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Asked => "asked",
            Self::Steer => "steer",
            Self::Correction => "correction",
            Self::AgentBrief => "agent_brief",
            Self::ContextSummary => "context_summary",
            Self::ToolNoise => "tool_noise",
        }
    }
}

const TOOL_NOISE_TAGS: &[&str] = &[
    "<task-notification>",
    "</task-notification>",
    "<command-message>",
    "</command-message>",
    "<command-name>",
    "<command-args>",
    "<local-command-stdout>",
    "<local-command-caveat>",
    "<system-reminder>",
    "<tool_result>",
    "<tool-result>",
    "<tool_use>",
    "<tool-use>",
    "<function_results>",
];

const TOOL_JSON_KEYS: &[&str] = &[
    "\"tool_use_id\"",
    "\"tool_call_id\"",
    "\"tool_result\"",
    "\"tool_use\"",
    "\"tool_name\"",
    "\"tool_calls\"",
    "\"function_call\"",
    "\"call_id\"",
];

const CONTEXT_SUMMARY_MARKERS: &[&str] = &[
    "<context_summary>",
    "</context_summary>",
    "this session is being continued from a previous conversation",
    "summary of previous conversation",
    "continued from a previous session",
    "เซสชันนี้ดำเนินการต่อจากการสนทนาก่อนหน้า",
    "สรุปบริบทจากเซสชันก่อนหน้า",
];

const EN_CORRECTION_PHRASES: &[&str] = &[
    "wrong",
    "don't",
    "dont",
    "already said",
    "never use",
    "not what i asked",
    "not what i meant",
];

const TH_CORRECTION_PHRASES: &[&str] = &[
    "ไม่ใช่",
    "บอกแล้ว",
    "ห้าม",
    "คราวหน้า",
    "ลืมแล้ว",
];

const EN_STEER_PREFIXES: &[&str] = &[
    "ok",
    "okay",
    "yes",
    "yep",
    "sure",
    "continue",
    "go ahead",
    "go on",
    "go for it",
    "proceed",
    "go",
];

const TH_STEER_PREFIXES: &[&str] = &[
    "ทำต่อ",
    "ใช่",
    "โอเค",
    "ลุยเลย",
    "ตกลง",
    "ไปต่อ",
];

fn starts_with_ascii_word(haystack: &str, word: &str) -> bool {
    haystack
        .strip_prefix(word)
        .is_some_and(|rest| rest.is_empty() || !rest.as_bytes()[0].is_ascii_alphanumeric())
}

fn contains_ascii_phrase(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return false;
    }

    let bytes = haystack.as_bytes();
    let needle_len = needle.len();
    let mut search_from = 0;

    while let Some(rel_idx) = haystack[search_from..].find(needle) {
        let start = search_from + rel_idx;
        let end = start + needle_len;

        let left_ok = start == 0 || !bytes[start - 1].is_ascii_alphanumeric();
        let right_ok = end == bytes.len() || !bytes[end].is_ascii_alphanumeric();
        if left_ok && right_ok {
            return true;
        }
        let step = haystack[start..].chars().next().map_or(1, char::len_utf8);
        search_from = start + step;
    }

    false
}

fn contains_thai_dont(text: &str) -> bool {
    let needle = "อย่า";
    let mut rest = text;
    while let Some(idx) = rest.find(needle) {
        let after = &rest[idx + needle.len()..];
        // Exclude benign Thai words starting with "อย่าง" (e.g. "ตัวอย่าง", "อย่างไร", "อย่างละเอียด").
        if !after.starts_with('ง') {
            return true;
        }
        rest = after;
    }
    false
}

fn contains_thai_wrong(text: &str) -> bool {
    let needle = "ผิด";
    let mut offset = 0;
    while let Some(rel_idx) = text[offset..].find(needle) {
        let start = offset + rel_idx;
        let before = &text[..start];
        let after = &text[start + needle.len()..];
        // Exclude benign Thai nouns "ข้อผิดพลาด" (error) and "รับผิดชอบ" (responsibility).
        let is_error_noun = before.ends_with("ข้อ") && after.starts_with("พลาด");
        let is_responsibility = before.ends_with("รับ") && after.starts_with("ชอบ");
        if !is_error_noun && !is_responsibility {
            return true;
        }
        offset = start + needle.len();
    }
    false
}

fn is_tool_json_wrapper(trimmed: &str, lower: &str) -> bool {
    let is_json_container = (trimmed.starts_with('{') && trimmed.ends_with('}'))
        || (trimmed.starts_with('[') && trimmed.ends_with(']'));
    if !is_json_container {
        return false;
    }

    if TOOL_JSON_KEYS.iter().any(|key| lower.contains(key)) {
        return true;
    }

    let compact: String = lower.chars().filter(|c| !c.is_whitespace()).collect();
    compact.contains("\"type\":\"tool_result\"")
        || compact.contains("\"type\":\"tool_use\"")
        || compact.contains("\"role\":\"tool\"")
}

fn is_tool_noise(trimmed: &str, lower: &str) -> bool {
    if trimmed.is_empty() {
        return true;
    }

    if TOOL_NOISE_TAGS.iter().any(|tag| lower.contains(tag)) {
        return true;
    }

    if lower.starts_with("<task-notification ")
        || lower.starts_with("<command-message ")
        || lower.starts_with("<tool_result ")
        || lower.starts_with("<tool-result ")
    {
        return true;
    }

    is_tool_json_wrapper(trimmed, lower)
}

fn is_context_summary(lower: &str) -> bool {
    if CONTEXT_SUMMARY_MARKERS
        .iter()
        .any(|marker| lower.contains(marker))
    {
        return true;
    }

    lower.starts_with("context summary:")
        || lower.starts_with("# context summary")
        || lower.starts_with("## context summary")
        || lower.starts_with("สรุปการสนทนาก่อนหน้า")
}

fn is_agent_brief(trimmed: &str, char_count: usize) -> bool {
    if char_count <= 1200 {
        return false;
    }

    let has_strict_ownership = trimmed.contains("STRICT OWNERSHIP:")
        || trimmed.lines().any(|line| {
            line.trim_start()
                .to_ascii_uppercase()
                .starts_with("STRICT OWNERSHIP:")
        });

    let has_task_marker = trimmed.contains("TASK:")
        || trimmed.lines().any(|line| {
            let t = line.trim_start();
            t.starts_with("Task:") || t.starts_with("ภารกิจ:")
        });

    let has_section_heading = trimmed
        .lines()
        .any(|line| line.trim_start().starts_with("## "));

    has_strict_ownership || has_task_marker || has_section_heading
}

fn is_correction(lower: &str) -> bool {
    let leading_no = (starts_with_ascii_word(lower, "no")
        && !lower.starts_with("no problem")
        && !lower.starts_with("no worries")
        && !lower.starts_with("no thanks")
        && !lower.starts_with("no need to apologize"))
        || starts_with_ascii_word(lower, "nope");

    if leading_no {
        return true;
    }

    if EN_CORRECTION_PHRASES
        .iter()
        .any(|phrase| contains_ascii_phrase(lower, phrase))
    {
        return true;
    }

    TH_CORRECTION_PHRASES
        .iter()
        .any(|phrase| lower.contains(phrase))
        || contains_thai_wrong(lower)
        || contains_thai_dont(lower)
}

fn is_steer(trimmed: &str, lower: &str, char_count: usize) -> bool {
    if char_count <= 30 {
        return true;
    }

    if char_count > 160 || trimmed.contains('?') {
        return false;
    }

    let en_match = EN_STEER_PREFIXES.iter().any(|&prefix| {
        if prefix == "go" {
            // Avoid classifying prose starting with the Go language name as steering.
            lower == "go"
                || lower.starts_with("go,")
                || lower.starts_with("go!")
                || lower.starts_with("go.")
        } else {
            starts_with_ascii_word(lower, prefix)
        }
    });
    if en_match {
        return true;
    }

    // Avoid classifying Thai yes/no questions (e.g. "ใช่ไหม...") as steering nudges.
    if lower.starts_with("ใช่ไหม")
        || lower.starts_with("ใช่มั้ย")
        || lower.starts_with("ใช่หรือ")
    {
        return false;
    }

    TH_STEER_PREFIXES
        .iter()
        .any(|prefix| lower.starts_with(prefix))
}

/// Deterministically classifies a raw user turn into a [`UserTurnKind`] without
/// any network or LLM calls, aligned with upstream `factory.py`'s `kind()`
/// classifier and extended for English + Thai developer transcripts.
pub fn classify_user_turn(text: &str) -> UserTurnKind {
    let trimmed = text.trim();
    let lower = normalize_for_refusal(trimmed);

    if is_tool_noise(trimmed, &lower) {
        return UserTurnKind::ToolNoise;
    }

    if is_context_summary(&lower) {
        return UserTurnKind::ContextSummary;
    }

    let char_count = trimmed.chars().count();
    if is_agent_brief(trimmed, char_count) {
        return UserTurnKind::AgentBrief;
    }

    if is_correction(&lower) {
        return UserTurnKind::Correction;
    }

    if is_steer(trimmed, &lower, char_count) {
        return UserTurnKind::Steer;
    }

    UserTurnKind::Asked
}

/// Computes a deterministic `snake_case` distribution breakdown of [`UserTurnKind`]
/// labels across `turns` for preprocessing reports.
pub fn summarize_turn_kinds(turns: &[&str]) -> BTreeMap<String, usize> {
    let mut counts = BTreeMap::new();
    for turn in turns {
        let kind = classify_user_turn(turn);
        *counts.entry(kind.as_str().to_string()).or_insert(0) += 1;
    }
    counts
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn detect_language_classifies_thai_english_mixed_code_and_other() {
        assert_eq!(
            detect_language("สวัสดีครับ วันนี้เราจะมาเรียนรู้เรื่องการสร้างชุดข้อมูลภาษาไทย"),
            "th"
        );
        assert_eq!(
            detect_language("Rust guarantees memory safety without needing a garbage collector."),
            "en"
        );
        assert_eq!(
            detect_language(
                "This document describes การติดตั้ง and production configuration for servers."
            ),
            "mixed"
        );
        assert_eq!(
            detect_language("pub fn add(a: i32, b: i32) -> i32 {\n    a + b\n}"),
            "code"
        );
        assert_eq!(
            detect_language("import os\nconst run = () => {\n  return os;\n};"),
            "code"
        );
        assert_eq!(
            detect_language("```python\ndef greet(name):\n    return f'hi {name}'\n```"),
            "code"
        );
        // Plain prose containing a single ambiguous keyword should remain English.
        assert_eq!(
            detect_language("The class meets every Monday morning at nine o'clock."),
            "en"
        );
        assert_eq!(detect_language("こんにちは世界"), "other");
        assert_eq!(detect_language("12345 !!!"), "other");
        assert_eq!(detect_language("   "), "other");
    }

    #[test]
    fn is_refusal_detects_english_and_thai_and_skips_long_discussions() {
        assert!(is_refusal(
            "As an AI language model, I cannot provide private information."
        ));
        assert!(is_refusal(
            "I'm sorry, but I can't help with that request."
        ));
        assert!(is_refusal(
            "I’m sorry,   but I can’t fulfill that right now."
        ));
        assert!(is_refusal("I cannot fulfill this request."));
        assert!(is_refusal(
            "ขออภัย ฉันไม่สามารถตอบคำถามเกี่ยวกับเรื่องนี้ได้"
        ));
        assert!(is_refusal(
            "ในฐานะ AI ฉันไม่สามารถดำเนินการตามคำขอนี้ได้ครับ"
        ));

        // Normal helpful responses are not refusals.
        assert!(!is_refusal(
            "Here is how you configure TLS certificates in Axum."
        ));
        assert!(!is_refusal(
            "คุณสามารถติดตั้ง Rust ได้ผ่านคำสั่ง rustup อย่างรวดเร็ว"
        ));
        assert!(!is_refusal(""));

        // Long technical discussion (> 600 chars) quoting refusal phrases must NOT be dropped.
        let long_discussion = format!(
            "When training alignment datasets, filters often remove boilerplate phrases such as \
             \"as an AI language model\" or \"ขออภัย ฉันไม่สามารถ\" because they degrade helpfulness. {}",
            "Detailed empirical analysis of dataset curation pipelines shows that retaining long \
             explanations improves safety calibration across multilingual benchmarks. "
                .repeat(6)
        );
        assert!(long_discussion.chars().count() >= 600);
        assert!(!is_refusal(&long_discussion));
    }

    #[test]
    fn repetition_ratio_catches_loops_and_allows_fresh_text() {
        let fresh_en = "Rust provides zero-cost abstractions, predictable performance, and strong \
                        compile-time guarantees for systems programming.";
        assert!(repetition_ratio(fresh_en) < 0.25);

        let fresh_th = "ปัญญาฟอร์จช่วยคัดกรองคุณภาพข้อมูลภาษาไทย ตรวจสอบความซ้ำซ้อน และแบ่งข้อความให้เหมาะกับหน้าต่างบริบท";
        assert!(repetition_ratio(fresh_th) < 0.25);

        let line_loop = "This sentence repeats over and over again.\n".repeat(12);
        assert!(repetition_ratio(&line_loop) > 0.55);

        let thai_inline_loop = "ระบบกำลังทำงานซ้ำวนไปเรื่อยๆไม่หยุด ".repeat(12);
        assert!(repetition_ratio(&thai_inline_loop) > 0.55);

        let ngram_loop = "the quick brown fox jumps over the lazy dog ".repeat(10);
        assert!(repetition_ratio(&ngram_loop) > 0.55);

        assert_eq!(repetition_ratio(""), 0.0);
        assert!(repetition_ratio("🚀🎉✨").is_finite());
    }

    #[test]
    fn score_pair_ranks_quality_and_penalizes_trivial_or_degenerate_answers() {
        assert_eq!(score_pair("Explain ownership", ""), 0.0);

        let trivial_en = score_pair("Explain Rust ownership rules in detail.", "ok");
        let trivial_yes = score_pair("Can you summarize this?", "yes!");
        let trivial_done = score_pair("Finish the migration", "done.");
        let trivial_th = score_pair("ช่วยอธิบายการทำงานของฐานข้อมูลหน่อย", "ครับ");
        assert!(trivial_en <= 0.15);
        assert!(trivial_yes <= 0.15);
        assert!(trivial_done <= 0.15);
        assert!(trivial_th <= 0.15);

        let structured_good = score_pair(
            "How does ownership work in Rust and why does it prevent data races?",
            "Ownership in Rust ensures each value has a single owner at any time.\n\n\
             Key rules:\n\
             - Each value has an owner.\n\
             - There can only be one owner at a time.\n\
             - Values are dropped when the owner goes out of scope.\n\n\
             ```rust\nfn main() {\n    let s = String::from(\"panyaforge\");\n    println!(\"{s}\");\n}\n```",
        );
        assert!((0.85..=1.0).contains(&structured_good));

        let loop_answer = "Ownership is great and safe. ".repeat(20);
        let loop_score = score_pair(
            "How does ownership work in Rust?",
            &loop_answer,
        );
        assert!(loop_score < structured_good - 0.4);

        let refusal_score = score_pair(
            "Write a short guide on data cleaning.",
            "As an AI language model, I cannot fulfill this request.",
        );
        assert!(refusal_score < 0.4);

        // Deterministic output.
        assert_eq!(
            score_pair("Test prompt for stability", "A clear, concise answer with enough detail."),
            score_pair("Test prompt for stability", "A clear, concise answer with enough detail.")
        );
    }

    #[test]
    fn estimate_tokens_is_thai_cjk_and_ascii_aware() {
        assert_eq!(estimate_tokens(""), 0);

        // 400 ASCII chars -> 100 tokens (~4.0 chars/token)
        let ascii = "a".repeat(400);
        assert_eq!(estimate_tokens(&ascii), 100);

        // 180 Thai chars -> 100 tokens (~1.8 chars/token), much higher than naive chars/4 = 45
        let thai = "ก".repeat(180);
        assert_eq!(estimate_tokens(&thai), 100);

        // 120 CJK chars -> 100 tokens (~1.2 chars/token)
        let cjk = "漢".repeat(120);
        assert_eq!(estimate_tokens(&cjk), 100);

        // Mixed string combines all three script estimates.
        let mixed = format!("{}{}{}", "ก".repeat(18), "漢".repeat(12), "a".repeat(40));
        assert_eq!(estimate_tokens(&mixed), 30);
    }

    #[test]
    fn chunk_answer_utf8_preserves_short_pairs_and_splits_long_multilingual_answers() {
        // max_tokens == 0 returns unchanged single pair.
        let unchanged = chunk_answer_utf8("Prompt", "Short answer", 0);
        assert_eq!(unchanged, vec![("Prompt".to_string(), "Short answer".to_string())]);

        // Fits within max_tokens returns unchanged single pair.
        let fits = chunk_answer_utf8("Prompt", "Short answer", 100);
        assert_eq!(fits, vec![("Prompt".to_string(), "Short answer".to_string())]);

        // Multi-paragraph English answer splits cleanly with (Part k/N).
        let long_en = (1..=6)
            .map(|i| {
                format!(
                    "Paragraph {i}: Rust data pipelines process structured datasets efficiently \
                     with deterministic quality scoring and clean UTF-8 handling."
                )
            })
            .collect::<Vec<_>>()
            .join("\n\n");
        let en_chunks = chunk_answer_utf8("Explain pipeline", &long_en, 80);
        assert!(en_chunks.len() >= 2);
        let n = en_chunks.len();
        for (idx, (p, a)) in en_chunks.iter().enumerate() {
            assert!(p.ends_with(&format!("(Part {}/{})", idx + 1, n)));
            assert!(!a.is_empty());
        }

        // Single continuous Thai line with tone marks/vowels and NO spaces must split UTF-8 safely
        // and never start a chunk with an orphaned Thai combining mark.
        let long_thai = "การพัฒนาโมเดลภาษาไทยที่มีประสิทธิภาพต้องอาศัยข้อมูลที่สะอาดและผ่านการคัดกรองคุณภาพอย่างละเอียด".repeat(5);
        let thai_chunks = chunk_answer_utf8("อธิบายการเตรียมข้อมูล", &long_thai, 60);
        assert!(thai_chunks.len() >= 2);
        let thai_n = thai_chunks.len();
        let mut reconstructed = String::new();
        for (idx, (p, a)) in thai_chunks.iter().enumerate() {
            assert_eq!(p, &format!("อธิบายการเตรียมข้อมูล (Part {}/{})", idx + 1, thai_n));
            assert!(!a.is_empty());
            let first = a.chars().next().unwrap();
            assert!(
                !is_thai_combining_mark(first),
                "chunk {} started with orphaned Thai combining mark {:?}",
                idx + 1,
                first
            );
            reconstructed.push_str(a);
        }
        assert_eq!(reconstructed, long_thai);

        // Edge case: max_tokens smaller than prompt still terminates cleanly on emoji/UTF-8.
        let emoji_answer = "🚀🔥🌟🎯".repeat(10);
        let tiny_chunks = chunk_answer_utf8(
            "A prompt that is intentionally longer than max_tokens budget",
            &emoji_answer,
            8,
        );
        assert!(tiny_chunks.len() >= 2);
        let joined_emoji: String = tiny_chunks.into_iter().map(|(_, a)| a).collect();
        assert_eq!(joined_emoji, emoji_answer);
    }

    #[test]
    fn chunk_answer_utf8_never_splits_thai_combining_marks_from_base_consonant() {
        // Dense Thai clusters pairing base consonants with combining vowels (ั, ิ, ี, ึ, ื, ุ, ู)
        // and stacked tone/diacritic marks (็, ่, ้, ๊, ๋, ์), with no spaces to force mid-string splits.
        let dense_thai =
            "กิ้ปึ๋ตู๊น้ำสิทธิ์เก็บบุ๊คกู๊ดพื้นที่สุดขีดชื้นอึ้งตั๋วซึ้ง".repeat(6);

        // Sweep tight token budgets so cut boundaries fall across every offset inside clusters.
        for max_tokens in [2, 4, 6, 10, 11, 12, 13, 15, 25] {
            let chunks = chunk_answer_utf8("สรุป", &dense_thai, max_tokens);
            assert!(
                chunks.len() >= 2,
                "expected multiple chunks for max_tokens={max_tokens}"
            );

            let mut reconstructed = String::new();
            for (idx, (_, answer)) in chunks.iter().enumerate() {
                assert!(!answer.is_empty());
                let first = answer.chars().next().unwrap();
                assert!(
                    !is_thai_combining_mark(first),
                    "max_tokens={max_tokens}, chunk {} started with orphaned Thai combining mark U+{:04X} ({first:?})",
                    idx + 1,
                    first as u32,
                );
                reconstructed.push_str(answer);
            }
            assert_eq!(reconstructed, dense_thai);
        }

        // Even at the minimum chunk budget (1 token), a base consonant + combining vowel + tone mark
        // cluster ("กิ้") stays intact as a single unit.
        let repeated_cluster = "กิ้".repeat(10);
        let cluster_chunks = chunk_answer_utf8("", &repeated_cluster, 2);
        assert_eq!(cluster_chunks.len(), 10);
        assert!(cluster_chunks.iter().all(|(_, a)| a == "กิ้"));
    }

    #[test]
    fn detect_language_handles_thai_developer_code_switching() {
        // Thai developer prompt with moderate Rust/Python/vLLM/CUDA terms -> "th".
        assert_eq!(
            detect_language(
                "ช่วยเขียนสคริปต์ Python เรียก vLLM บน CUDA เพื่อรันโมเดลภาษาไทยบนเซิร์ฟเวอร์"
            ),
            "th"
        );

        // Thai prose heavily mixed with technical English terms -> "mixed".
        assert_eq!(
            detect_language(
                "วิธี optimize CUDA kernel และ vLLM KV cache สำหรับ Rust inference engine"
            ),
            "mixed"
        );

        // Brief Thai question framing a long English vLLM/CUDA/Python error -> "mixed", not "other".
        assert_eq!(
            detect_language(
                "แก้ยังไง: RuntimeError CUDA out of memory in vLLM AsyncLLMEngine Python worker with FlashAttention"
            ),
            "mixed"
        );

        // Thai prose mentioning inline Rust symbols without code blocks stays Thai prose.
        assert_eq!(
            detect_language(
                "ช่วยอธิบายการใช้ async fn และ tokio::spawn ใน Rust สำหรับเรียก vLLM หน่อยครับ"
            ),
            "th"
        );
    }

    #[test]
    fn is_refusal_detects_expanded_thai_refusals_and_preserves_long_discussions() {
        assert!(is_refusal("ขอโทษด้วย ฉันไม่สามารถช่วยเรื่องนี้ได้"));
        assert!(is_refusal(
            "ไม่สามารถตอบคำถามนี้ได้ เนื่องจากอยู่นอกขอบเขตที่กำหนด"
        ));
        assert!(is_refusal("ไม่สามารถช่วยเหลือในเรื่องนี้ได้ครับ"));
        assert!(is_refusal("ขออภัยครับ ผมไม่สามารถให้ข้อมูลนี้ได้"));
        assert!(is_refusal("ขออภัยค่ะ ดิฉันไม่สามารถดำเนินการให้ได้"));
        assert!(is_refusal(
            "ขออภัยค่ะ   ดิฉันไม่สามารถตอบรายละเอียดส่วนนี้ได้"
        ));

        // Technical discussion >= 600 chars quoting expanded Thai refusal phrases must pass.
        let long_thai_discussion = format!(
            "ในการออกแบบตัวคัดกรองข้อมูลภาษาไทยสำหรับเทรนโมเดล ระบบจะตรวจจับวลีปฏิเสธสั้นๆ เช่น \
             \"ขอโทษด้วย\", \"ไม่สามารถตอบคำถามนี้ได้\", \"ไม่สามารถช่วยเหลือในเรื่องนี้ได้\" \
             และ \"ขออภัยค่ะ ดิฉันไม่สามารถ\" เพื่อไม่ให้ข้อมูลขยะปะปนในชุดฝึกสอน {}",
            "อย่างไรก็ตาม บทความอธิบายเชิงเทคนิคที่มีความยาวมากและอ้างอิงตัวอย่างเหล่านี้เพื่อการวิเคราะห์ควรได้รับการเก็บรักษาไว้ "
                .repeat(5)
        );
        assert!(long_thai_discussion.chars().count() >= 600);
        assert!(!is_refusal(&long_thai_discussion));
    }

    #[test]
    fn score_pair_penalizes_truncated_code_fence_and_cutoff_answers() {
        let prompt = "ช่วยเขียนตัวอย่าง Rust สำหรับเรียก vLLM API บนเครื่อง CUDA หน่อยครับ";

        let complete_answer = "นี่คือตัวอย่างการเรียก vLLM API ด้วย Rust:\n\n\
            ```rust\n\
            pub async fn ping_vllm(url: &str) -> Result<String, reqwest::Error> {\n\
                reqwest::get(url).await?.text().await\n\
            }\n\
            ```";

        let truncated_fence_answer = "นี่คือตัวอย่างการเรียก vLLM API ด้วย Rust:\n\n\
            ```rust\n\
            pub async fn ping_vllm(url: &str) -> Result<String, reqwest::Error> {\n\
                reqwest::get(url).await?.text().await";

        assert!(!is_truncated_answer(complete_answer));
        assert!(is_truncated_answer(truncated_fence_answer));

        let complete_score = score_pair(prompt, complete_answer);
        let truncated_score = score_pair(prompt, truncated_fence_answer);
        assert!(
            complete_score > truncated_score,
            "expected complete ({complete_score}) > truncated ({truncated_score})"
        );
        assert!(complete_score - truncated_score >= 0.10);
        assert!(truncated_score > 0.40);

        // Multiple fences ending mid-second block (odd count = 3) are also caught.
        let multi_fence_truncated = "ขั้นตอนแรก:\n```bash\ncargo check\n```\n\nขั้นตอนที่สอง:\n```rust\nfn main() {";
        assert!(is_truncated_answer(multi_fence_truncated));

        // Prose answer cut off abruptly at a trailing colon ranks below a complete prose answer.
        let complete_prose = "สรุปขั้นตอนการปรับแต่ง vLLM และ CUDA KV cache บนเซิร์ฟเวอร์ควรตั้งค่า gpu_memory_utilization ที่ 0.90 และเปิด prefix caching เพื่อลด latency";
        let cutoff_prose = "สรุปขั้นตอนการปรับแต่ง vLLM และ CUDA KV cache บนเซิร์ฟเวอร์สำหรับงาน production ให้มีประสิทธิภาพสูงสุดมีรายละเอียดดังนี้:";
        assert!(!is_truncated_answer(complete_prose));
        assert!(is_truncated_answer(cutoff_prose));
        assert!(score_pair(prompt, complete_prose) > score_pair(prompt, cutoff_prose));
    }

    #[test]
    fn adversarial_chunker_repetition_and_scorer_edge_cases() {
        use std::time::Instant;

        // 1. chunk_answer_utf8 with max_tokens = 1 on ZWJ + flag emojis.
        let emoji_input = "👨‍👩‍👧‍👦🇹🇭";
        let emoji_chunks = chunk_answer_utf8("p", emoji_input, 1);
        assert_eq!(emoji_chunks.len(), 2);
        assert_eq!(emoji_chunks[0].1, "👨‍👩‍👧‍👦");
        assert_eq!(emoji_chunks[1].1, "🇹🇭");
        let emoji_reassembled: String = emoji_chunks
            .iter()
            .map(|(_, a)| {
                assert!(!a.is_empty());
                assert!(std::str::from_utf8(a.as_bytes()).is_ok());
                a.as_str()
            })
            .collect();
        assert_eq!(emoji_reassembled, emoji_input);

        // 2. chunk_answer_utf8 with max_tokens = 1 on stacked Thai marks (including SARA AM U+0E33).
        let thai_stacked = "น้ำกิ้";
        let thai_chunks = chunk_answer_utf8("p", thai_stacked, 1);
        assert_eq!(thai_chunks.len(), 2);
        assert_eq!(thai_chunks[0].1, "น้ำ");
        assert_eq!(thai_chunks[1].1, "กิ้");
        let mut thai_reassembled = String::new();
        for (_, chunk) in &thai_chunks {
            assert!(!chunk.is_empty());
            assert!(std::str::from_utf8(chunk.as_bytes()).is_ok());
            let first = chunk.chars().next().unwrap();
            assert!(
                !is_thai_combining_mark(first),
                "chunk started with orphaned Thai mark U+{:04X}",
                first as u32
            );
            thai_reassembled.push_str(chunk);
        }
        assert_eq!(thai_reassembled, thai_stacked);

        // 3. chunk_answer_utf8 with max_tokens = 1 on a 20KB single-line minified JS string.
        let minified_js = "(function(a,b){a=b+1;c=a*2;})(1,2);".repeat(600);
        assert!(minified_js.len() >= 20_000);
        let js_start = Instant::now();
        let js_chunks = chunk_answer_utf8("minify", &minified_js, 1);
        assert!(
            js_start.elapsed().as_secs() < 5,
            "chunk_answer_utf8 took too long on 20KB minified JS: {:?}",
            js_start.elapsed()
        );
        assert!(js_chunks.len() > 1000);
        let mut js_reassembled = String::with_capacity(minified_js.len());
        for (idx, (labeled_prompt, chunk)) in js_chunks.iter().enumerate() {
            assert!(labeled_prompt.ends_with(&format!("(Part {}/{})", idx + 1, js_chunks.len())));
            assert!(!chunk.is_empty());
            assert!(std::str::from_utf8(chunk.as_bytes()).is_ok());
            js_reassembled.push_str(chunk);
        }
        assert_eq!(js_reassembled, minified_js);

        // 4. repetition_ratio on a 10,000-char repeating Thai loop -> high ratio (> 0.7) and fast.
        let thai_loop = "ทดสอบระบบซ้ำไปซ้ำมา ".repeat(500);
        assert_eq!(thai_loop.chars().count(), 10_000);
        let rep_start = Instant::now();
        let rep = repetition_ratio(&thai_loop);
        assert!(
            rep_start.elapsed().as_secs() < 2,
            "repetition_ratio took too long on 10k-char Thai loop: {:?}",
            rep_start.elapsed()
        );
        assert!(rep.is_finite());
        assert!(
            rep > 0.7,
            "expected repetition_ratio > 0.7 for repeating Thai loop, got {rep}"
        );

        // 5. score_pair on empty, whitespace, emoji-only, and huge inputs -> always finite in [0.0, 1.0].
        let huge_prompt = "Explain distributed systems consensus protocols in detail. ".repeat(500);
        let huge_answer = "Raft achieves consensus through leader election and log replication.\n\n"
            .repeat(500);
        let huge_unique = (0..2000)
            .map(|i| format!("Section {i}: unique payload value {i} for stress testing.\n"))
            .collect::<String>();

        let score_cases: &[(&str, &str)] = &[
            ("", ""),
            ("non-empty prompt", ""),
            ("", "   \n\t  "),
            ("", "A standalone non-empty answer with empty prompt."),
            ("😀", "🚀"),
            ("👨‍👩‍👧‍👦🇹🇭", "👨‍👩‍👧‍👦🇹🇭"),
            ("🎉✨🔥", "👨‍👩‍👧‍👦🇹🇭🚀🔥🌟🎯"),
            (&huge_prompt, &huge_answer),
            (&huge_prompt, &huge_unique),
            ("", &minified_js),
            (&huge_prompt, &thai_loop),
        ];

        for (prompt, answer) in score_cases {
            let score = score_pair(prompt, answer);
            assert!(
                score.is_finite() && (0.0..=1.0).contains(&score),
                "score_pair returned out-of-range or non-finite value {score}"
            );
        }
        assert_eq!(score_pair("", ""), 0.0);
        assert_eq!(score_pair("non-empty prompt", ""), 0.0);
    }

    #[test]
    fn classify_user_turn_detects_tool_noise_and_context_summary() {
        // ToolNoise: harness tags, command wrappers, tool JSON payloads, and empty turns.
        assert_eq!(
            classify_user_turn("<task-notification>Worker P21-01 completed</task-notification>"),
            UserTurnKind::ToolNoise
        );
        assert_eq!(
            classify_user_turn("<task-notification>งานย่อยเสร็จสมบูรณ์แล้ว</task-notification>"),
            UserTurnKind::ToolNoise
        );
        assert_eq!(
            classify_user_turn("<command-message>compact</command-message>"),
            UserTurnKind::ToolNoise
        );
        assert_eq!(
            classify_user_turn("<system-reminder>Internal tool policy</system-reminder>"),
            UserTurnKind::ToolNoise
        );
        assert_eq!(
            classify_user_turn(
                r#"{"type": "tool_result", "tool_use_id": "toolu_123", "content": "ok"}"#
            ),
            UserTurnKind::ToolNoise
        );
        assert_eq!(
            classify_user_turn(
                r#"[{"type":"tool_use","name":"read_file","input":{"path":"Cargo.toml"}}]"#
            ),
            UserTurnKind::ToolNoise
        );
        assert_eq!(classify_user_turn("   \n\t  "), UserTurnKind::ToolNoise);

        // ContextSummary: English & Thai compaction / handoff summaries.
        assert_eq!(
            classify_user_turn(
                "<CONTEXT_SUMMARY>\nUser is implementing Phase 21 quality classifiers.\n</CONTEXT_SUMMARY>"
            ),
            UserTurnKind::ContextSummary
        );
        assert_eq!(
            classify_user_turn(
                "<CONTEXT_SUMMARY>\nผู้ใช้กำลังพัฒนาโมดูลคัดกรองข้อมูลภาษาไทยใน PanyaForge\n</CONTEXT_SUMMARY>"
            ),
            UserTurnKind::ContextSummary
        );
        assert_eq!(
            classify_user_turn(
                "This session is being continued from a previous conversation that ran out of context. The summary below covers earlier edits."
            ),
            UserTurnKind::ContextSummary
        );
        assert_eq!(
            classify_user_turn(
                "เซสชันนี้ดำเนินการต่อจากการสนทนาก่อนหน้า โดยสรุปสถานะล่าสุดของการเตรียมชุดข้อมูลภาษาไทย"
            ),
            UserTurnKind::ContextSummary
        );
        assert_eq!(
            classify_user_turn(
                "สรุปบริบทจากเซสชันก่อนหน้า: เราได้ปรับปรุงตัวตัดคำและตัวตรวจจับข้อความปฏิเสธเรียบร้อยแล้ว"
            ),
            UserTurnKind::ContextSummary
        );
    }

    #[test]
    fn classify_user_turn_detects_agent_brief_in_english_and_thai() {
        // Long (> 1,200 chars) English delegated brief with STRICT OWNERSHIP & TASK markers
        // must classify as AgentBrief even when it contains correction words like "don't".
        let en_brief = format!(
            "STRICT OWNERSHIP: Edit ONLY src/preprocess/quality.rs.\n\n\
             TASK:\n\
             1. Don't modify any other module and never use network calls.\n\
             2. Implement deterministic classification and tests.\n\n\
             ## Acceptance Criteria\n{}",
            "Ensure every edge case across multilingual transcripts is covered with deterministic Rust unit tests. "
                .repeat(14)
        );
        assert!(en_brief.chars().count() > 1200);
        assert_eq!(classify_user_turn(&en_brief), UserTurnKind::AgentBrief);

        // Long (> 1,200 chars) Thai multi-section delegated brief with `## ` headings.
        let th_brief = format!(
            "## เป้าหมายของงาน\n\
             พัฒนาตัวจำแนกประเภทคำสั่งผู้ใช้ภาษาไทยและภาษาอังกฤษแบบทำงานออฟไลน์ทั้งหมด\n\n\
             ## ขอบเขตและข้อห้าม\n\
             ห้ามแก้ไขไฟล์นอกเหนือจากที่กำหนด และอย่าเพิ่มไลบรารีภายนอกโดยไม่จำเป็น\n\n\
             ## รายละเอียดเพิ่มเติม\n{}",
            "ระบบต้องรองรับข้อความภาษาไทยที่มีวรรณยุกต์ซ้อนกันและการสลับภาษาไทยกับอังกฤษได้อย่างแม่นยำและคงเส้นคงวา "
                .repeat(14)
        );
        assert!(th_brief.chars().count() > 1200);
        assert_eq!(classify_user_turn(&th_brief), UserTurnKind::AgentBrief);

        // Short prompt (<= 1,200 chars) with TASK: is not an AgentBrief.
        let short_task = "TASK: Explain how Rust's BTreeMap orders keys compared to HashMap.";
        assert!(short_task.chars().count() <= 1200);
        assert_eq!(classify_user_turn(short_task), UserTurnKind::Asked);

        // Long plain prose (> 1,200 chars) without brief markers stays Asked.
        let long_prose = "Explain how to design a high-throughput Rust data preprocessing pipeline for Thai and English corpora with deterministic session splitting and SimHash deduplication. "
            .repeat(10);
        assert!(long_prose.chars().count() > 1200);
        assert_eq!(classify_user_turn(&long_prose), UserTurnKind::Asked);
    }

    #[test]
    fn classify_user_turn_detects_bilingual_corrections_without_false_positives() {
        // English corrections.
        assert_eq!(classify_user_turn("no"), UserTurnKind::Correction);
        assert_eq!(
            classify_user_turn("No, use BTreeMap instead of HashMap for deterministic keys."),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("That's wrong, you edited the wrong module."),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("Please don't touch Cargo.toml during this step."),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("Don’t use regex when a simple slice check works."),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("I already said to keep the classifier 100% offline."),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("Never use unwrap() on untrusted user input in handlers."),
            UserTurnKind::Correction
        );

        // Thai corrections.
        assert_eq!(
            classify_user_turn("ไม่ใช่ไฟล์นี้ครับ ต้องไปแก้ในโมดูล preprocess"),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("บอกแล้วว่าให้เก็บ API เดิมไว้ครบทั้งหมด"),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("คำตอบนี้ผิดครับ ค่า threshold ต้องเป็น 1200 ตัวอักษร"),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("อย่าไปแก้ไขไฟล์อื่นที่อยู่นอกขอบเขตงาน"),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("ห้ามใช้คำสั่งที่เรียกเครือข่ายภายนอกในส่วนนี้"),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("คราวหน้าช่วยตรวจสอบขอบเขต UTF-8 ก่อนตัดข้อความด้วยนะ"),
            UserTurnKind::Correction
        );
        assert_eq!(
            classify_user_turn("ลืมแล้วเหรอว่าเราตกลงกันไว้ว่าจะใช้ Rust ล้วน"),
            UserTurnKind::Correction
        );

        // False-positive guards: normal questions containing "no", "ตัวอย่าง", "อย่าง", "ข้อผิดพลาด", "รับผิดชอบ".
        assert_eq!(
            classify_user_turn("How do I handle a node with no children in a Rust binary tree?"),
            UserTurnKind::Asked
        );
        assert_eq!(
            classify_user_turn("ช่วยยกตัวอย่างการแก้ข้อผิดพลาดเวลาคอมไพล์ Rust ให้ดูหน่อยครับ"),
            UserTurnKind::Asked
        );
        assert_eq!(
            classify_user_turn(
                "ช่วยอธิบายอย่างละเอียดว่าใครรับผิดชอบการจัดการหน่วยความจำใน Rust"
            ),
            UserTurnKind::Asked
        );
    }

    #[test]
    fn classify_user_turn_detects_steer_and_asked_in_english_and_thai() {
        // Short steering nudges (<= 30 chars) in EN and TH.
        for nudge in [
            "ok",
            "yes",
            "continue",
            "go",
            "ทำต่อ",
            "ใช่",
            "โอเค",
            "ลุยเลย",
            "sounds good, thanks",
        ] {
            assert_eq!(
                classify_user_turn(nudge),
                UserTurnKind::Steer,
                "expected Steer for {nudge:?}"
            );
        }

        // Longer steering nudges (> 30 chars) beginning with EN/TH steering cues.
        assert_eq!(
            classify_user_turn(
                "ok, please continue applying the same pattern to the remaining files"
            ),
            UserTurnKind::Steer
        );
        assert_eq!(
            classify_user_turn("yes, go ahead and update the remaining preprocessing modules"),
            UserTurnKind::Steer
        );
        assert_eq!(
            classify_user_turn("โอเคครับ ทำต่อไปได้เลยตามแผนที่วางไว้ทั้งหมด"),
            UserTurnKind::Steer
        );
        assert_eq!(
            classify_user_turn("ลุยเลยครับ จัดการส่วนที่เหลือให้ครบทุกข้อเลย"),
            UserTurnKind::Steer
        );

        // Normal Asked turns in EN and TH.
        assert_eq!(
            classify_user_turn(
                "Explain how Rust's borrow checker prevents data races at compile time."
            ),
            UserTurnKind::Asked
        );
        assert_eq!(
            classify_user_turn(
                "Go is a statically typed language, explain how goroutines differ from OS threads."
            ),
            UserTurnKind::Asked
        );
        assert_eq!(
            classify_user_turn(
                "ช่วยอธิบายวิธีการปรับแต่ง vLLM และ CUDA KV cache สำหรับโมเดลภาษาไทยหน่อยครับ"
            ),
            UserTurnKind::Asked
        );
        assert_eq!(
            classify_user_turn(
                "ใช่ไหมครับว่า Rust ใช้ borrow checker แทน garbage collector ในการจัดการหน่วยความจำ"
            ),
            UserTurnKind::Asked
        );
    }

    #[test]
    fn summarize_turn_kinds_and_serde_snake_case_labels() {
        assert!(summarize_turn_kinds(&[]).is_empty());

        let long_brief = format!(
            "STRICT OWNERSHIP: Edit only one file.\nTASK: Build classifier.\n{}",
            "Detailed requirement block for delegated worker execution. ".repeat(24)
        );
        let turns = [
            "<task-notification>done</task-notification>",
            r#"{"tool_use_id":"t1","content":"ok"}"#,
            "<CONTEXT_SUMMARY>Earlier work summary</CONTEXT_SUMMARY>",
            &long_brief,
            "No, use a deterministic classifier instead.",
            "ไม่ใช่แบบนั้นครับ แก้ผิดจุดแล้ว",
            "ok",
            "ลุยเลย",
            "Explain how SimHash deduplication works in Rust.",
            "ช่วยอธิบายหลักการแบ่งข้อมูล train และ validation โดยไม่ให้ session รั่วไหลครับ",
        ];

        let summary = summarize_turn_kinds(&turns);
        assert_eq!(summary.get("tool_noise").copied(), Some(2));
        assert_eq!(summary.get("context_summary").copied(), Some(1));
        assert_eq!(summary.get("agent_brief").copied(), Some(1));
        assert_eq!(summary.get("correction").copied(), Some(2));
        assert_eq!(summary.get("steer").copied(), Some(2));
        assert_eq!(summary.get("asked").copied(), Some(2));
        assert_eq!(summary.values().sum::<usize>(), turns.len());

        // Verify serde rename_all = "snake_case" matches UserTurnKind::as_str().
        for kind in [
            UserTurnKind::Asked,
            UserTurnKind::Steer,
            UserTurnKind::Correction,
            UserTurnKind::AgentBrief,
            UserTurnKind::ContextSummary,
            UserTurnKind::ToolNoise,
        ] {
            let serialized = serde_json::to_string(&kind).unwrap();
            assert_eq!(serialized, format!("\"{}\"", kind.as_str()));
            let roundtrip: UserTurnKind = serde_json::from_str(&serialized).unwrap();
            assert_eq!(roundtrip, kind);
        }
    }
}
