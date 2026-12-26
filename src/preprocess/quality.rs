//! Pure-Rust language detection, quality scoring, refusal/repetition filtering,
//! and Thai-aware token estimation & UTF-8 safe chunking.

use std::collections::HashSet;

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
}
