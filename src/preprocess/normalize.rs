//! Pure-Rust Unicode & Thai Text Normalization Engine.

use unicode_normalization::UnicodeNormalization;

/// Maximum consecutive combining marks retained before Unicode NFC so adversarial
/// stacked-mark runs cannot trigger O(k^2) canonical sorting stalls.
const MAX_CONSECUTIVE_COMBINING_MARKS: usize = 8;

/// Applies Unicode NFC normalization, converts `\r\n` and `\r` line endings to `\n`,
/// caps excessive consecutive combining marks before NFC, and strips NUL (`\0`) plus
/// stray C0/DEL/C1 control characters while preserving `\n` and `\t`.
pub fn normalize_unicode_nfc(text: &str) -> String {
    let mut filtered = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    let mut consecutive_combining = 0usize;

    while let Some(c) = chars.next() {
        match c {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                filtered.push('\n');
                consecutive_combining = 0;
            }
            '\n' | '\t' => {
                filtered.push(c);
                consecutive_combining = 0;
            }
            // `char::is_control` matches Unicode General Category Cc (C0, DEL, C1).
            c if c.is_control() => {}
            c => {
                if is_thai_combining_mark(c) || unicode_normalization::char::is_combining_mark(c) {
                    consecutive_combining += 1;
                    if consecutive_combining > MAX_CONSECUTIVE_COMBINING_MARKS {
                        continue;
                    }
                } else {
                    consecutive_combining = 0;
                }
                filtered.push(c);
            }
        }
    }

    // Apply NFC after stripping control chars so newly adjacent combining sequences compose once.
    filtered.nfc().collect()
}

#[inline]
fn is_zero_width_clutter(c: char) -> bool {
    matches!(
        c,
        '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{2060}' | '\u{FEFF}' | '\u{00AD}'
    )
}

#[inline]
fn is_bidi_control(c: char) -> bool {
    matches!(
        c,
        '\u{061C}' | '\u{200E}' | '\u{200F}' | '\u{202A}'..='\u{202E}' | '\u{2066}'..='\u{2069}'
    )
}

#[inline]
fn is_thai_tone(c: char) -> bool {
    matches!(c, '\u{0E48}'..='\u{0E4B}')
}

#[inline]
fn is_thai_upper_or_lower_vowel(c: char) -> bool {
    matches!(c, '\u{0E31}' | '\u{0E34}'..='\u{0E39}')
}

#[inline]
fn is_thai_combining_mark(c: char) -> bool {
    matches!(
        c,
        '\u{0E31}' | '\u{0E34}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

/// Detects a CommonMark opening code fence (0..=3 leading spaces + >=3 `` ` `` or `~`).
/// Backtick fences cannot contain backticks in their info string (prevents inline code matches).
fn parse_opening_fence(line: &str) -> Option<(char, usize)> {
    let trimmed_cr = line.trim_end_matches('\r');
    let leading_spaces = trimmed_cr.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return None;
    }

    let rest = &trimmed_cr[leading_spaces..];
    let first = rest.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }

    let count = rest.chars().take_while(|&c| c == first).count();
    if count < 3 {
        return None;
    }

    let info = &rest[count..];
    if first == '`' && info.contains('`') {
        return None;
    }

    Some((first, count))
}

/// Detects a CommonMark closing code fence matching `(fence_char, fence_len)`.
fn is_closing_fence(line: &str, fence_char: char, fence_len: usize) -> bool {
    let trimmed_cr = line.trim_end_matches('\r');
    let leading_spaces = trimmed_cr.bytes().take_while(|&b| b == b' ').count();
    if leading_spaces > 3 {
        return false;
    }

    let rest = &trimmed_cr[leading_spaces..];
    let count = rest.chars().take_while(|&c| c == fence_char).count();
    if count < fence_len {
        return false;
    }

    rest[count..].chars().all(|c| c == ' ' || c == '\t')
}

fn dedup_thai_marks(chars: &[char], fixes: &mut usize) -> Vec<char> {
    let mut out = Vec::with_capacity(chars.len());
    for &c in chars {
        if is_thai_combining_mark(c) && out.last() == Some(&c) {
            *fixes += 1;
        } else {
            out.push(c);
        }
    }
    out
}

fn normalize_thai_line(line: &str) -> (String, usize) {
    let mut fixes = 0usize;

    // 1. Strip zero-width clutter and BiDi controls first so hidden Thai mark sequences become adjacent.
    let mut chars = Vec::with_capacity(line.len());
    for c in line.chars() {
        if is_zero_width_clutter(c) || is_bidi_control(c) {
            fixes += 1;
        } else {
            chars.push(c);
        }
    }

    // 2. Replace double Sara E (`เเ` = \u{0E40}\u{0E40}) with Sara Ae (`แ` = \u{0E41}).
    let mut after_sara_ae = Vec::with_capacity(chars.len());
    let mut i = 0;
    while i < chars.len() {
        if chars[i] == '\u{0E40}' && chars.get(i + 1) == Some(&'\u{0E40}') {
            after_sara_ae.push('\u{0E41}');
            fixes += 1;
            i += 2;
        } else {
            after_sara_ae.push(chars[i]);
            i += 1;
        }
    }

    // 3a. Deduplicate consecutive identical Thai tone marks and upper/lower vowels.
    let deduped = dedup_thai_marks(&after_sara_ae, &mut fixes);

    // 3b. Recompose decomposed Sara Am (`\u{0E4D}\u{0E32}` or `\u{0E4D}<tone>\u{0E32}` -> `[<tone>]\u{0E33}`).
    let mut recomposed = Vec::with_capacity(deduped.len());
    i = 0;
    while i < deduped.len() {
        if deduped[i] == '\u{0E4D}' && deduped.get(i + 1) == Some(&'\u{0E32}') {
            recomposed.push('\u{0E33}');
            fixes += 1;
            i += 2;
        } else if deduped[i] == '\u{0E4D}'
            && deduped.get(i + 1).copied().is_some_and(is_thai_tone)
            && deduped.get(i + 2) == Some(&'\u{0E32}')
        {
            recomposed.push(deduped[i + 1]);
            recomposed.push('\u{0E33}');
            fixes += 1;
            i += 3;
        } else {
            recomposed.push(deduped[i]);
            i += 1;
        }
    }

    // 3c. Reorder broken `\u{0E33}<tone>` -> `<tone>\u{0E33}` and `<tone><upper/lower vowel>` -> `<vowel><tone>`
    // via two O(N) linear stable-partition passes producing the exact canonical fixed point.
    let mut reordered = recomposed;

    // Pass 1: move tones before `\u{0E33}` within contiguous `(\u{0E33} | tone)` runs.
    i = 0;
    while i < reordered.len() {
        if reordered[i] == '\u{0E33}' || is_thai_tone(reordered[i]) {
            let start = i;
            let mut seen_sara_am = 0usize;
            let mut inversions = 0usize;
            while i < reordered.len()
                && (reordered[i] == '\u{0E33}' || is_thai_tone(reordered[i]))
            {
                if reordered[i] == '\u{0E33}' {
                    seen_sara_am += 1;
                } else {
                    inversions = inversions.saturating_add(seen_sara_am);
                }
                i += 1;
            }
            if inversions > 0 {
                let run = &mut reordered[start..i];
                let mut tones = Vec::with_capacity(run.len() - seen_sara_am);
                for &c in &*run {
                    if is_thai_tone(c) {
                        tones.push(c);
                    }
                }
                let tone_count = tones.len();
                run[..tone_count].copy_from_slice(&tones);
                run[tone_count..].fill('\u{0E33}');
                fixes = fixes.saturating_add(inversions);
            }
        } else {
            i += 1;
        }
    }

    // Pass 2: move upper/lower vowels before tones within contiguous `(tone | vowel)` runs.
    i = 0;
    while i < reordered.len() {
        if is_thai_tone(reordered[i]) || is_thai_upper_or_lower_vowel(reordered[i]) {
            let start = i;
            let mut seen_tones = 0usize;
            let mut inversions = 0usize;
            while i < reordered.len()
                && (is_thai_tone(reordered[i]) || is_thai_upper_or_lower_vowel(reordered[i]))
            {
                if is_thai_tone(reordered[i]) {
                    seen_tones += 1;
                } else {
                    inversions = inversions.saturating_add(seen_tones);
                }
                i += 1;
            }
            if inversions > 0 {
                let run = &mut reordered[start..i];
                let mut vowels = Vec::with_capacity(run.len() - seen_tones);
                let mut tones = Vec::with_capacity(seen_tones);
                for &c in &*run {
                    if is_thai_upper_or_lower_vowel(c) {
                        vowels.push(c);
                    } else {
                        tones.push(c);
                    }
                }
                let vowel_count = vowels.len();
                run[..vowel_count].copy_from_slice(&vowels);
                run[vowel_count..].copy_from_slice(&tones);
                fixes = fixes.saturating_add(inversions);
            }
        } else {
            i += 1;
        }
    }

    // 3d. Final dedup pass catches duplicates exposed by reordering (e.g. `น\u{0E49}\u{0E33}\u{0E49}`).
    let final_chars = dedup_thai_marks(&reordered, &mut fixes);

    // 4. Strip stray leading Thai combining marks at line start (including after leading indentation).
    let leading_prefix_len = final_chars
        .iter()
        .copied()
        .take_while(|&c| c == ' ' || c == '\t' || is_thai_combining_mark(c))
        .count();
    let has_stray_leading = final_chars[..leading_prefix_len]
        .iter()
        .copied()
        .any(is_thai_combining_mark);
    let after_leading_marks = if has_stray_leading {
        let mut cleaned = Vec::with_capacity(final_chars.len());
        for &c in &final_chars[..leading_prefix_len] {
            if is_thai_combining_mark(c) {
                fixes += 1;
            } else {
                cleaned.push(c);
            }
        }
        cleaned.extend_from_slice(&final_chars[leading_prefix_len..]);
        cleaned
    } else {
        final_chars
    };

    // 5. Collapse multiple consecutive ASCII spaces before Thai Mai-Yamok (`ๆ`) to a single space.
    let mut after_maiyamok = Vec::with_capacity(after_leading_marks.len());
    i = 0;
    while i < after_leading_marks.len() {
        if after_leading_marks[i] == ' ' {
            let start = i;
            while i < after_leading_marks.len() && after_leading_marks[i] == ' ' {
                i += 1;
            }
            let run_len = i - start;
            if run_len >= 2 && after_leading_marks.get(i) == Some(&'\u{0E46}') {
                after_maiyamok.push(' ');
                fixes += 1;
            } else {
                after_maiyamok.extend_from_slice(&after_leading_marks[start..i]);
            }
        } else {
            after_maiyamok.push(after_leading_marks[i]);
            i += 1;
        }
    }

    let mut out: String = after_maiyamok.into_iter().collect();

    // 6. Trim trailing spaces and tabs on the line.
    let trimmed_len = out.trim_end_matches([' ', '\t']).len();
    if trimmed_len != out.len() {
        out.truncate(trimmed_len);
        fixes += 1;
    }

    (out, fixes)
}

/// Performs Thai NLP normalization while preserving fenced Markdown code blocks verbatim:
/// 1. Replaces double Sara E (`เเ`) with Sara Ae (`แ`).
/// 2. Fixes broken Sara Am + tone mark ordering (`\u{0E33}[\u{0E48}-\u{0E4B}]` -> `$1\u{0E33}`),
///    decomposed Sara Am (`\u{0E4D}[tone]\u{0E32}`), reversed tone + upper/lower vowel ordering,
///    and duplicate consecutive tone marks / upper & lower vowels.
/// 3. Strips zero-width clutter (`\u{200B}`, `\u{200C}`, `\u{200D}`, `\u{2060}`, `\u{FEFF}`, `\u{00AD}`) and
///    invisible BiDi control characters (`\u{061C}`, `\u{200E}`, `\u{200F}`, `\u{202A}..=\u{202E}`, `\u{2066}..=\u{2069}`).
/// 4. Strips stray leading Thai combining marks at line start and collapses multiple spaces before Mai-Yamok (`ๆ`).
/// 5. Collapses 4+ consecutive newlines (blank-line runs) into `\n\n` and trims trailing spaces per line.
///
/// Returns `(normalized_text, num_fixes)`.
pub fn normalize_thai(text: &str) -> (String, usize) {
    if text.is_empty() {
        return (String::new(), 0);
    }

    let raw_lines: Vec<&str> = text.split('\n').collect();
    // Each entry holds `(processed_line, is_code_block_line)`.
    let mut processed: Vec<(String, bool)> = Vec::with_capacity(raw_lines.len());
    let mut fixes = 0usize;
    let mut active_fence: Option<(char, usize)> = None;

    for raw_line in raw_lines {
        if let Some((fence_char, fence_len)) = active_fence {
            processed.push((raw_line.to_string(), true));
            if is_closing_fence(raw_line, fence_char, fence_len) {
                active_fence = None;
            }
        } else if let Some(fence) = parse_opening_fence(raw_line) {
            processed.push((raw_line.to_string(), true));
            active_fence = Some(fence);
        } else {
            let (norm, line_fixes) = normalize_thai_line(raw_line);
            fixes += line_fixes;
            // Stripping leading BOM/ZWSP/BiDi/combining marks can expose an opening code fence.
            let newly_opened = if line_fixes > 0 {
                parse_opening_fence(&norm)
            } else {
                None
            };
            if let Some(fence) = newly_opened {
                processed.push((norm, true));
                active_fence = Some(fence);
            } else {
                processed.push((norm, false));
            }
        }
    }

    // Collapse runs of 4+ consecutive newlines outside code blocks into `\n\n`.
    let total = processed.len();
    let mut collapsed: Vec<String> = Vec::with_capacity(total);
    let mut idx = 0;

    while idx < total {
        let (ref line, is_code) = processed[idx];
        if !is_code && line.is_empty() {
            let start = idx;
            while idx < total && !processed[idx].1 && processed[idx].0.is_empty() {
                idx += 1;
            }
            let end = idx;
            let count = end - start;

            if start == 0 && end == total {
                // Entire text consists of blank lines; newline count is `total - 1`.
                if total.saturating_sub(1) >= 4 {
                    collapsed.extend(["", "", ""].into_iter().map(str::to_string));
                    fixes += 1;
                } else {
                    for _ in 0..count {
                        collapsed.push(String::new());
                    }
                }
            } else if start == 0 || end == total {
                // Leading or trailing blank lines; newline count equals `count`.
                if count >= 4 {
                    collapsed.push(String::new());
                    collapsed.push(String::new());
                    fixes += 1;
                } else {
                    for _ in 0..count {
                        collapsed.push(String::new());
                    }
                }
            } else {
                // Internal blank lines between two non-blank lines; newline count is `count + 1`.
                if count >= 3 {
                    collapsed.push(String::new());
                    fixes += 1;
                } else {
                    for _ in 0..count {
                        collapsed.push(String::new());
                    }
                }
            }
        } else {
            collapsed.push(line.clone());
            idx += 1;
        }
    }

    (collapsed.join("\n"), fixes)
}

/// Runs optional Unicode NFC normalization and optional Thai NLP cleanup, then trims outer whitespace.
/// Returns `(cleaned_text, num_fixes)`.
pub fn clean_text(text: &str, do_unicode: bool, do_thai: bool) -> (String, usize) {
    let mut current = if do_unicode {
        normalize_unicode_nfc(text)
    } else {
        text.to_string()
    };

    let trimmed = current.trim();
    if trimmed.len() != current.len() {
        current = trimmed.to_string();
    }

    if !do_thai {
        return (current, 0);
    }

    let mut fixes = 0usize;
    loop {
        let (normalized, thai_fixes) = normalize_thai(&current);
        fixes += thai_fixes;

        if thai_fixes == 0 {
            current = normalized;
            break;
        }

        // Re-run NFC and outer trim if Thai cleanup exposed new combining pairs, fences, or whitespace.
        let (after_nfc, nfc_changed) = if do_unicode {
            let renorm = normalize_unicode_nfc(&normalized);
            let changed = renorm != normalized;
            (renorm, changed)
        } else {
            (normalized, false)
        };

        let trimmed = after_nfc.trim();
        let trim_changed = trimmed.len() != after_nfc.len();
        current = if trim_changed {
            trimmed.to_string()
        } else {
            after_nfc
        };

        if !nfc_changed && !trim_changed {
            break;
        }
    }

    (current, fixes)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn unicode_nfc_normalizes_crlf_cr_controls_and_preserves_tabs_newlines() {
        let nfd_e = "caf\u{0065}\u{0301}";
        let input = format!("{nfd_e}\r\nline\t2\rline\0 3\u{0007}\u{001F}\u{007F}\u{0085}end");
        let got = normalize_unicode_nfc(&input);
        assert_eq!(got, "caf\u{00E9}\nline\t2\nline 3end");
    }

    #[test]
    fn thai_double_sara_e_to_sara_ae() {
        let input = "\u{0E40}\u{0E40}ม่\u{0E40}\u{0E40}ละพ่อ";
        let (out, fixes) = normalize_thai(input);
        assert_eq!(out, "แม่และพ่อ");
        assert_eq!(fixes, 2);
    }

    #[test]
    fn thai_broken_sara_am_and_tone_mark_reordering() {
        // Broken: น + ำ (\u{0E33}) + ้ (\u{0E49}) -> Canonical: น + ้ (\u{0E49}) + ำ (\u{0E33}) = น้ำ
        let input = "น\u{0E33}\u{0E49} ค\u{0E33}\u{0E48} ช\u{0E33}\u{0E4A} จ\u{0E33}\u{0E4B}";
        let (out, fixes) = normalize_thai(input);
        assert_eq!(
            out,
            "น\u{0E49}\u{0E33} ค\u{0E48}\u{0E33} ช\u{0E4A}\u{0E33} จ\u{0E4B}\u{0E33}"
        );
        assert_eq!(out, "น้ำ ค่ำ ช้ำ จ๋ำ".replace("ช้ำ", "ช\u{0E4A}\u{0E33}"));
        assert_eq!(fixes, 4);
    }

    #[test]
    fn thai_decomposed_sara_am_and_reversed_vowel_tone() {
        // Decomposed nikhahit + mai tho + sara aa -> mai tho + sara am
        let decomposed = "น\u{0E4D}\u{0E49}\u{0E32} ท\u{0E4D}\u{0E32}";
        let (out, fixes) = normalize_thai(decomposed);
        assert_eq!(out, "น้ำ ทำ");
        assert_eq!(fixes, 2);

        // Tone mark mistakenly placed before upper/lower vowel
        let reversed_vowel = "ก\u{0E48}\u{0E35} ก\u{0E49}\u{0E38}";
        let (out2, fixes2) = normalize_thai(reversed_vowel);
        assert_eq!(out2, "กี่ กุ้");
        assert_eq!(fixes2, 2);
    }

    #[test]
    fn thai_duplicate_tone_marks_and_vowels() {
        let input = "ก\u{0E48}\u{0E48} ก\u{0E49}\u{0E49}\u{0E49} ก\u{0E35}\u{0E35} ก\u{0E38}\u{0E38} น\u{0E49}\u{0E33}\u{0E49}";
        let (out, fixes) = normalize_thai(input);
        assert_eq!(out, "ก\u{0E48} ก\u{0E49} ก\u{0E35} ก\u{0E38} น้ำ");
        assert_eq!(fixes, 7);

        // Distinct tone marks listed together in linguistic prose must not be collapsed.
        let list = "วรรณยุกต์ \u{0E48}\u{0E49}\u{0E4A}\u{0E4B}";
        let (out_list, fixes_list) = normalize_thai(list);
        assert_eq!(out_list, list);
        assert_eq!(fixes_list, 0);
    }

    #[test]
    fn strips_zero_width_clutter() {
        let input = "\u{FEFF}สวัส\u{200B}ดี\u{200C}ครับ\u{200D}ผม\u{00AD}";
        let (out, fixes) = normalize_thai(input);
        assert_eq!(out, "สวัสดีครับผม");
        assert_eq!(fixes, 5);
    }

    #[test]
    fn collapses_excessive_blank_lines_and_trims_trailing_spaces() {
        let input = "ย่อหน้าแรก   \n\n\n\nย่อหน้าสอง\t \n\n\nย่อหน้าสาม\n\n\n\n\nย่อหน้าสี่";
        let (out, fixes) = normalize_thai(input);
        assert_eq!(out, "ย่อหน้าแรก\n\nย่อหน้าสอง\n\n\nย่อหน้าสาม\n\nย่อหน้าสี่");
        // 2 trailing-space trims + 2 blank-line collapses
        assert_eq!(fixes, 4);
    }

    #[test]
    fn preserves_fenced_code_blocks_verbatim() {
        let input = concat!(
            "\u{0E40}\u{0E40}นะนำโค้ด   \n",
            "\n\n\n\n",
            "```rust\n",
            "fn demo() {\n",
            "    let raw = \"\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\u{200B}\";   \n",
            "\n\n\n\n",
            "    println!(\"{}\", raw);\n",
            "}\n",
            "```\n",
            "\n\n\n\n",
            "น\u{0E33}\u{0E49}ดี   "
        );

        let (out, fixes) = normalize_thai(input);
        let expected = concat!(
            "แนะนำโค้ด\n",
            "\n",
            "```rust\n",
            "fn demo() {\n",
            "    let raw = \"\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\u{200B}\";   \n",
            "\n\n\n\n",
            "    println!(\"{}\", raw);\n",
            "}\n",
            "```\n",
            "\n",
            "น้ำดี"
        );

        assert_eq!(out, expected);
        // Outside code block: เเ->แ (1), trailing space (1), blank run (1), blank run (1), น้ำ (1), trailing space (1) = 6
        assert_eq!(fixes, 6);
    }

    #[test]
    fn inline_triple_backticks_do_not_open_code_fence() {
        let input = "```code``` กับ \u{0E40}\u{0E40}ม่\nน\u{0E33}\u{0E49}";
        let (out, fixes) = normalize_thai(input);
        assert_eq!(out, "```code``` กับ แม่\nน้ำ");
        assert_eq!(fixes, 2);
    }

    #[test]
    fn clean_text_combines_options_and_trims_outer_whitespace() {
        let raw = "  \r\n\u{FEFF}\u{0E40}\u{0E40}ม่ดื่มน\u{0E33}\u{0E49}\r\n\r\n\r\n\r\n```\r\n    keep_indent()\r\n```\r\n  ";
        let (cleaned, fixes) = clean_text(raw, true, true);
        assert_eq!(cleaned, "แม่ดื่มน้ำ\n\n```\n    keep_indent()\n```");
        assert!(fixes >= 4);

        // Unicode only: no Thai fixes counted, CRLF normalized, outer whitespace trimmed.
        let (unicode_only, fixes_u) = clean_text("  \u{0E40}\u{0E40}\r\n\0ok  ", true, false);
        assert_eq!(unicode_only, "\u{0E40}\u{0E40}\nok");
        assert_eq!(fixes_u, 0);

        // Neither enabled: trims outer whitespace only.
        let (noop, fixes_n) = clean_text("  \u{0E40}\u{0E40}  ", false, false);
        assert_eq!(noop, "\u{0E40}\u{0E40}");
        assert_eq!(fixes_n, 0);
    }

    #[test]
    fn strips_bidi_controls_outside_fenced_code_blocks() {
        let input = concat!(
            "\u{200E}สวัส\u{200F}ดี",
            "\u{202A}\u{202B}\u{202C}\u{202D}\u{202E}",
            "ไทย",
            "\u{2066}\u{2067}\u{2068}\u{2069}",
            " น\u{202E}\u{0E33}\u{200E}\u{0E49}\n",
            "```txt\n",
            "keep \u{200E}\u{200F}\u{202E}\u{2066}\u{2069}\n",
            "```\n",
            "~~~md\n",
            "also keep \u{202A}\u{2067}\n",
            "~~~"
        );

        let (out, fixes) = normalize_thai(input);
        let expected = concat!(
            "สวัสดีไทย น้ำ\n",
            "```txt\n",
            "keep \u{200E}\u{200F}\u{202E}\u{2066}\u{2069}\n",
            "```\n",
            "~~~md\n",
            "also keep \u{202A}\u{2067}\n",
            "~~~"
        );

        assert_eq!(out, expected);
        // Line 1: 11 BiDi controls + 2 BiDi controls inside น้ำ + 1 Sara Am reorder = 14
        assert_eq!(fixes, 14);
    }

    #[test]
    fn mai_yamok_spacing_and_stray_leading_combining_marks() {
        let input = concat!(
            "ดี   ๆ มาก  ๆ เร็ว ๆ จริงๆ\n",
            "\u{0E48}สวัสดี\n",
            "\u{0E35}\u{0E49}ไทย\n",
            "  \u{0E48}ย่อหน้า\n",
            "\u{0E48}   \u{0E49}   ๆ\n",
            "\u{0E4D}\u{0E32}ไทย\n",
            "\u{0E33}\u{0E49}ไทย\n",
            "```text\n",
            "ดี   ๆ\n",
            "\u{0E48}keep_leading_mark\n",
            "```"
        );

        let (out, fixes) = normalize_thai(input);
        let expected = concat!(
            "ดี ๆ มาก ๆ เร็ว ๆ จริงๆ\n",
            "สวัสดี\n",
            "ไทย\n",
            "  ย่อหน้า\n",
            " ๆ\n",
            "\u{0E33}ไทย\n",
            "\u{0E33}ไทย\n",
            "```text\n",
            "ดี   ๆ\n",
            "\u{0E48}keep_leading_mark\n",
            "```"
        );

        assert_eq!(out, expected);
        assert_eq!(fixes, 12);
    }

    #[test]
    fn all_sara_am_and_tone_combinations_converge_canonically() {
        for tone in ['\u{0E48}', '\u{0E49}', '\u{0E4A}', '\u{0E4B}'] {
            let canonical = format!("น{tone}\u{0E33}");
            let cases = [
                (format!("น\u{0E4D}{tone}\u{0E32}"), 1),
                (format!("น{tone}\u{0E4D}\u{0E32}"), 1),
                (format!("น\u{0E4D}\u{0E32}{tone}"), 2),
                (format!("น\u{0E33}{tone}"), 1),
                (format!("น{tone}\u{0E33}"), 0),
                (format!("น{tone}\u{0E33}{tone}"), 2),
                (format!("น\u{0E4D}{tone}\u{0E32}{tone}"), 3),
            ];

            for (input, expected_fixes) in cases {
                let (out, fixes) = normalize_thai(&input);
                assert_eq!(out, canonical, "input={input:?}");
                assert_eq!(fixes, expected_fixes, "input={input:?}");

                let (second, second_fixes) = normalize_thai(&out);
                assert_eq!(second, out);
                assert_eq!(second_fixes, 0);
            }
        }
    }

    #[test]
    fn normalize_thai_is_idempotent_across_tricky_inputs() {
        let samples = [
            "",
            "   \t  ",
            "\u{0E40}\u{0E40}ม่\u{0E40}\u{0E40}\u{0E40}น\u{0E33}\u{0E49}",
            "น\u{0E4D}\u{0E49}\u{0E32} น\u{0E33}\u{0E48}\u{0E49} น\u{0E33}\u{0E33}\u{0E4A} น\u{0E4B}\u{0E33}\u{0E4B}",
            "ก\u{0E48}\u{0E49}\u{0E35} ก\u{0E48}\u{0E35}\u{0E38} ก\u{0E49}\u{0E35}\u{0E49}\u{0E35}",
            "น\u{200E}\u{0E4D}\u{200B}\u{0E49}\u{2066}\u{0E32} \u{202E}ดี \u{200F}  ๆ   ๆ\u{2069}   ",
            "\u{0E48}สวัสดี\n\u{0E48}   \u{0E49}   ๆ\n\u{0E33}\u{0E49}ดี\n\u{0E4D}\u{0E32}ดี",
            "\u{0E48}\n\u{200E}\n\u{0E49}\n\u{202E}\n\u{0E4A}\nจบ",
            concat!(
                "\u{202E}\u{0E40}\u{0E40}จ้งเตือน   ๆ   \n\n\n\n\n",
                "```rust\n",
                "let raw = \"\u{200E}\u{202E}น\u{0E33}\u{0E49} ดี   ๆ\";\n",
                "\u{0E48}leading_mark_in_code\n\n\n\n\n",
                "```\n\n\n\n",
                "\u{0E49}บรรทัดหลังโค้ด   ๆ\u{2066}\n",
                "~~~\n",
                "\u{2067}tilde   ๆ\n",
                "~~~"
            ),
        ];

        for s in samples {
            let (a, _) = normalize_thai(s);
            let (b, fixes) = normalize_thai(&a);
            assert_eq!(a, b, "not idempotent for input: {s:?}");
            assert_eq!(fixes, 0, "second pass reported fixes for input: {s:?}");
        }
    }

    #[test]
    fn adversarial_thai_bidi_combining_and_fence_idempotency_sweep() {
        let mut long_inversion = String::from("น");
        for _ in 0..50 {
            long_inversion.push('\u{0E33}');
        }
        for _ in 0..25 {
            long_inversion.push_str("\u{0E48}\u{0E49}");
        }
        for _ in 0..25 {
            long_inversion.push_str("\u{0E35}\u{0E38}");
        }

        let chunk_thai = "\u{202E}\u{0E40}\u{0E40}ม่\u{200B}น\u{0E33}\u{0E49}\u{0E48}\u{0E35} \u{0E48}ดี   ๆ\u{2069}\n\n\n\n\n";
        let large_thai = chunk_thai.repeat(200);
        assert!(large_thai.len() > 10_240);

        let chunk_fences = concat!(
            "\u{FEFF}````md\r\n",
            "```rust\r\n",
            "\tlet s = \"\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\0\u{202E}\";   \r\n",
            "```\r\n",
            "````\r\n",
            "~~~txt\r\n",
            "keep \u{0E48}\u{0E48}\0\t\r\n",
            "~~~\r\n",
            "\u{0E48}\u{0E40}\u{0E40}นอก\0\t   ๆ\r\n\r\n\r\n\r\n"
        );
        let mut large_fences = chunk_fences.repeat(90);
        large_fences.push_str("```unclosed\r\n\u{0E40}\u{0E40}tail\0\t   ");
        assert!(large_fences.len() > 10_240);

        let chunk_emoji = "🇹🇭\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}👍🏽❤️caf\u{0065}\0\u{0301} e\u{200B}\u{0301} ก\u{0E48}\u{200B}\u{0E3A}\u{0E48} 🔥\u{0E33}\u{0E49}\u{200D}\u{2066}\n";
        let large_emoji = chunk_emoji.repeat(130);
        assert!(large_emoji.len() > 10_240);

        let cases = [
            ("empty", String::new()),
            (
                "mixed_whitespace_and_controls",
                " \t\r\n\0\u{00A0}\u{2000}\u{3000}\r\r\n\n\n\n\n\t ".to_string(),
            ),
            (
                "stacked_all_thai_combining_marks",
                "ก\u{0E31}\u{0E34}\u{0E35}\u{0E36}\u{0E37}\u{0E38}\u{0E39}\u{0E3A}\u{0E47}\u{0E48}\u{0E48}\u{0E49}\u{0E49}\u{0E4A}\u{0E4B}\u{0E4C}\u{0E4D}\u{0E4E}\u{0E48}\u{0E35}\u{0E38}\u{0E49}\u{0E34}".to_string(),
            ),
            (
                "orphaned_marks_only",
                "\u{0E48}\u{0E49}\u{0E4A}\u{0E4B}\u{0E31}\u{0E34}\u{0E35}\u{0E36}\u{0E37}\u{0E38}\u{0E39}\u{0E3A}\u{0E47}\u{0E4C}\u{0E4D}\u{0E4E}".to_string(),
            ),
            (
                "orphaned_marks_with_nbsp_tabs_and_zwsp",
                "\u{00A0}\u{0E48}สวัสดี\n\t  \u{0E35}\u{0E49}\u{0E4D}\n\u{200B}\u{00A0}\u{0E4A}\u{0E4B}ไทย\n  \u{0E48}\t\u{0E49}   ".to_string(),
            ),
            (
                "reversed_sara_am_with_multiple_tones",
                "น\u{0E33}\u{0E48}\u{0E49}\u{0E4A}\u{0E4B}\u{0E33}\u{0E49}\u{0E49}\u{0E48} ค\u{0E33}\u{0E33}\u{0E4B}\u{0E4A}\u{0E49}\u{0E48}".to_string(),
            ),
            (
                "decomposed_sara_am_variants",
                "น\u{0E4D}\u{0E48}\u{0E48}\u{0E32} ท\u{0E4D}\u{200B}\u{0E49}\u{202E}\u{0E32} ข\u{0E4D}\u{0E48}\u{0E49}\u{0E32} ก\u{0E4D}\u{0E48}\u{0E35}\u{0E32} \u{0E4D}\u{0E32}\u{0E49}".to_string(),
            ),
            (
                "orphaned_sara_am_and_tones_at_line_start",
                "\u{0E33}\u{0E48}\u{0E49}\u{0E4A}\u{0E4B}\n\u{0E4D}\u{0E49}\u{0E32}\n  \u{0E33}\u{0E49}ไทย".to_string(),
            ),
            (
                "deep_tone_before_vowel_inversion",
                "ก\u{0E48}\u{0E49}\u{0E4A}\u{0E4B}\u{0E31}\u{0E34}\u{0E35}\u{0E36}\u{0E37}\u{0E38}\u{0E39}\u{0E48}\u{0E35}\u{0E49}\u{0E38}".to_string(),
            ),
            (
                "repeated_sara_e_with_zwsp_and_bidi",
                "\u{0E40}\u{200B}\u{0E40}\u{202E}\u{0E40}\u{200D}\u{0E40}\u{FEFF}\u{0E40}ม่\u{0E40}\u{0E40}\u{0E40}\u{0E40}".to_string(),
            ),
            (
                "all_bidi_overrides_with_rtl_and_thai",
                "\u{202E}\u{2067}مرحبا \u{2066}שלום\u{2069} \u{202B}น\u{200E}\u{0E33}\u{200F}\u{0E49}\u{202C}\u{2068}\u{0E40}\u{202D}\u{0E40}ม่\u{202A}\u{2069}".to_string(),
            ),
            (
                "nfd_split_by_nul_zwsp_and_bidi",
                "caf\u{0065}\0\u{0301} e\u{200B}\u{0301} a\u{202E}\u{0308} ก\u{0E48}\u{200B}\u{0E3A}\u{0E48} ก\u{0E48}\u{200B}\u{0334}\u{0E49}\u{0E35}".to_string(),
            ),
            (
                "non_thai_combining_marks_mixed_with_thai",
                "ก\u{0E48}\u{0E35}\u{0334}\u{0E35} ก\u{0301}\u{0E48}\u{0E38}\u{0323} ก\u{0E48}\u{0334}\u{0E48} \u{0301}\u{200B}\u{0323}".to_string(),
            ),
            (
                "unclosed_backtick_fence_with_blank_runs",
                "\u{0E40}\u{0E40}ก่อน\n\n\n\n\n```rust\nlet x = \"\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\u{200B}\";\n\n\n\n\n\n   ".to_string(),
            ),
            (
                "unclosed_tilde_fence_with_bidi",
                "~~~python\n# \u{202E}น\u{0E33}\u{0E49}   \n\n\n\n\n   ".to_string(),
            ),
            (
                "nested_backtick_fences_4_around_3",
                "````md\n```rust\n\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\n```\n````\n\u{0E40}\u{0E40}หลัง".to_string(),
            ),
            (
                "nested_tilde_inside_backtick_fence",
                "```md\n~~~\n\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\n~~~\n```\n\u{0E40}\u{0E40}หลัง".to_string(),
            ),
            (
                "nested_backtick_and_short_tilde_inside_4_tilde_fence",
                "~~~~md\n```rust\n\u{0E40}\u{0E40}น\u{0E33}\u{0E49}\n```\n~~~\n\u{0E40}\u{0E40}still_inside\n~~~~\n\u{0E40}\u{0E40}outside".to_string(),
            ),
            (
                "closing_fence_longer_than_opening_with_trailing_tabs",
                "```txt\n\u{0E40}\u{0E40}keep\n`````\t \n\u{0E40}\u{0E40}fix".to_string(),
            ),
            (
                "fake_closing_fence_with_info_string",
                "```\n\u{0E40}\u{0E40}inside\n```not_closing\n\u{0E40}\u{0E40}still_inside\n```\n\u{0E40}\u{0E40}outside".to_string(),
            ),
            (
                "bom_and_leading_mark_before_fences",
                "\u{FEFF}```rust\n\u{0E40}\u{0E40}keep\n```\n\u{0E40}\u{0E40}fix\n\u{0E48}~~~txt\n\u{202E}keep\n~~~\n\u{0E40}\u{0E40}fix2".to_string(),
            ),
            (
                "four_space_indented_fence_at_doc_start",
                "    ```\n\u{0E40}\u{0E40}line1\n```\n\u{0E40}\u{0E40}line2".to_string(),
            ),
            (
                "zwsp_plus_four_spaces_before_fence",
                "\u{200B}    ```\n\u{0E40}\u{0E40}line1\n```\n\u{0E40}\u{0E40}line2".to_string(),
            ),
            (
                "inline_backticks_and_tilde_info_with_tildes",
                "```inline``` \u{0E40}\u{0E40}ม่\n~~~info~~~more\n\u{0E40}\u{0E40}inside_tilde\n~~~\n\u{0E40}\u{0E40}after".to_string(),
            ),
            (
                "three_vs_four_leading_spaces_on_fences",
                "   ```\n\u{0E40}\u{0E40}in3\n   ```\n    ```\n\u{0E40}\u{0E40}not_fence\n    ```".to_string(),
            ),
            (
                "crlf_cr_tabs_nuls_and_c0_del_c1_controls",
                "\0\u{0001}\u{0007}\u{0008}\u{000B}\u{000C}\u{001B}\u{007F}\u{0080}\u{0085}\u{009F}\r\n\t\u{0E40}\u{0E40}ม่\r\r\r\r\r\tน\0\u{0E33}\u{0E49}\t \r\n".to_string(),
            ),
            (
                "emojis_zwj_flags_skin_tones_with_thai",
                "🇹🇭\u{1F468}\u{200D}\u{1F469}\u{200D}\u{1F467}\u{200D}\u{1F466}👍🏽❤️🔥\u{0E48}\u{0E48}\u{0E33}\u{0E49} สวัสดี\u{200D}ครับ\u{202E}🎉   ๆ   ".to_string(),
            ),
            (
                "mai_yamok_spacing_with_leading_marks_tabs_and_nbsp",
                "\u{0E48}   \u{0E49}   ๆ   ๆ\t  ๆ\u{00A0}  ๆ\n  \u{0E48}  \u{200B}  ๆ".to_string(),
            ),
            (
                "blank_line_runs_around_fences",
                "\n\n\n\n\n\n```sh\n\n\n\n\n\n```\n\n\n\n\n\n\u{0E40}\u{0E40}\n\n\n\n\n".to_string(),
            ),
            (
                "only_stray_marks_and_bidi_across_newlines",
                "\u{0E48}\n\u{200B}\n\u{202E}\n\u{0E49}\n\u{FEFF}\n\u{0E4A}".to_string(),
            ),
            (
                "chained_zwsp_nbsp_and_leading_marks",
                "\u{200B}\u{00A0}\u{0E48}\u{200B}\u{00A0}\u{0E49}\u{3000}\u{0E4A}ก".to_string(),
            ),
            (
                "unclosed_fence_with_only_controls_and_spaces",
                "```\n\0\u{0007}\t   \r\n   ".to_string(),
            ),
            ("long_sara_am_tone_vowel_inversion", long_inversion),
            ("large_10kb_thai_bidi_and_combining", large_thai),
            ("large_10kb_nested_fences_crlf_tabs_nuls", large_fences),
            ("large_10kb_emojis_nfd_and_thai", large_emoji),
        ];

        assert!(cases.len() >= 30);

        for (name, input) in &cases {
            for (do_unicode, do_thai) in [(true, true), (true, false), (false, true), (false, false)]
            {
                let (pass1, _) = clean_text(input, do_unicode, do_thai);
                let (pass2, pass2_fixes) = clean_text(&pass1, do_unicode, do_thai);
                assert_eq!(
                    pass1, pass2,
                    "clean_text({do_unicode}, {do_thai}) not idempotent on case `{name}`"
                );
                assert_eq!(
                    pass2_fixes, 0,
                    "clean_text({do_unicode}, {do_thai}) reported fixes on second pass for `{name}`"
                );
            }

            let (thai1, _) = normalize_thai(input);
            let (thai2, thai2_fixes) = normalize_thai(&thai1);
            assert_eq!(
                thai1, thai2,
                "normalize_thai not idempotent on case `{name}`"
            );
            assert_eq!(
                thai2_fixes, 0,
                "normalize_thai reported fixes on second pass for `{name}`"
            );
        }

        // Targeted regression checks for edge cases fixed during the adversarial sweep.
        assert_eq!(clean_text("e\0\u{0301}", true, true), ("é".to_string(), 0));
        assert_eq!(
            clean_text("e\u{200B}\u{0301}", true, true),
            ("é".to_string(), 1)
        );
        assert_eq!(
            clean_text("\u{FEFF}```rust\n\u{0E40}\u{0E40}keep\n```\n\u{0E40}\u{0E40}fix", true, true),
            ("```rust\n\u{0E40}\u{0E40}keep\n```\nแfix".to_string(), 2)
        );
        assert_eq!(
            clean_text("\u{200B}\u{00A0}\u{0E48}สวัสดี", true, true),
            ("สวัสดี".to_string(), 2)
        );
    }

    #[test]
    fn word_joiner_alm_combining_cap_and_linear_thai_reorder() {
        // Word Joiner (\u{2060}) and Arabic Letter Mark (\u{061C}) are stripped outside code fences.
        let invis = "\u{2060}สวัส\u{061C}ดี\u{2060}\n```\nkeep \u{2060}\u{061C}\n```";
        let (out, fixes) = normalize_thai(invis);
        assert_eq!(out, "สวัสดี\n```\nkeep \u{2060}\u{061C}\n```");
        assert_eq!(fixes, 3);

        // Excessive consecutive combining marks are capped before NFC to prevent O(k^2) stalls.
        let stacked_latin = format!("e{}", "\u{0301}".repeat(5_000));
        let norm_latin = normalize_unicode_nfc(&stacked_latin);
        assert!(norm_latin.chars().count() <= 1 + MAX_CONSECUTIVE_COMBINING_MARKS);
        assert_eq!(normalize_unicode_nfc(&norm_latin), norm_latin);

        let stacked_thai = format!("ก{}", "\u{0E48}\u{0E38}".repeat(2_500));
        let norm_thai = normalize_unicode_nfc(&stacked_thai);
        assert!(norm_thai.chars().count() <= 1 + MAX_CONSECUTIVE_COMBINING_MARKS);
        assert_eq!(normalize_unicode_nfc(&norm_thai), norm_thai);

        // Large inverted Thai mark runs normalize linearly and converge idempotently.
        let mut huge_inv = String::from("น");
        for _ in 0..2_000 {
            huge_inv.push('\u{0E33}');
        }
        for _ in 0..1_000 {
            huge_inv.push_str("\u{0E48}\u{0E49}");
        }
        huge_inv.push_str(" ก");
        for _ in 0..1_000 {
            huge_inv.push_str("\u{0E48}\u{0E49}");
        }
        for _ in 0..1_000 {
            huge_inv.push_str("\u{0E35}\u{0E38}");
        }
        let (reordered, first_fixes) = normalize_thai(&huge_inv);
        assert!(first_fixes > 0);
        let (second, second_fixes) = normalize_thai(&reordered);
        assert_eq!(reordered, second);
        assert_eq!(second_fixes, 0);
    }
}
