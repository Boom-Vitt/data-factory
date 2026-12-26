use crate::config::{atomic_write, truncate_chars, StorePaths};
use crate::types::{EvalReport, EvalSample, EvalSampleDiff};
use anyhow::{Context, Result};
use chrono::Utc;
use std::collections::HashMap;
use std::fs;

const LATEST_EVAL_FILE: &str = "latest_eval.json";
const MAX_ROUGE_TOKENS: usize = 512;
const PROMPT_PREVIEW_MAX_CHARS: usize = 120;
const REFUSAL_SCAN_MAX_CHARS: usize = 320;

#[inline]
fn is_thai_block(ch: char) -> bool {
    ('\u{0E00}'..='\u{0E7F}').contains(&ch)
}

#[inline]
fn is_thai_punctuation(ch: char) -> bool {
    matches!(
        ch,
        '\u{0E2F}' | '\u{0E3F}' | '\u{0E4F}' | '\u{0E5A}' | '\u{0E5B}'
    )
}

#[inline]
fn is_zero_width(ch: char) -> bool {
    matches!(ch, '\u{200B}' | '\u{200C}' | '\u{200D}' | '\u{FEFF}')
}

fn normalize_eval_text(s: &str) -> String {
    if s.chars().any(is_zero_width) {
        let stripped: String = s.chars().filter(|&ch| !is_zero_width(ch)).collect();
        crate::preprocess::normalize::clean_text(&stripped, true, true).0
    } else {
        crate::preprocess::normalize::clean_text(s, true, true).0
    }
}

fn flush_thai_bigrams(buf: &mut Vec<char>, out: &mut Vec<String>) {
    if buf.is_empty() {
        return;
    }
    if buf.len() == 1 {
        out.push(buf[0].to_string());
    } else {
        for win in buf.windows(2) {
            let mut bigram = String::with_capacity(win[0].len_utf8() + win[1].len_utf8());
            bigram.push(win[0]);
            bigram.push(win[1]);
            out.push(bigram);
        }
    }
    buf.clear();
}

fn flush_word(buf: &mut String, out: &mut Vec<String>) {
    if !buf.is_empty() {
        out.push(std::mem::take(buf));
    }
}

/// Multilingual tokenizer for Thai & English/Latin evaluation.
///
/// Normalizes Unicode/Thai text (stripping zero-width characters and canonicalizing
/// Thai spellings such as `เเ` -> `แ` and tone/vowel order), lowercases text, strips
/// punctuation, emits character bigrams (or a single character when length is 1) for
/// Thai runs (`\u{0E00}..=\u{0E7F}`) so Thai F1 and ROUGE-L work accurately without
/// word spaces, and emits word tokens for Latin/numeric runs.
pub fn tokenize_multilingual(text: &str) -> Vec<String> {
    let normalized = normalize_eval_text(text);
    let mut tokens = Vec::new();
    let mut thai_buf: Vec<char> = Vec::new();
    let mut word_buf = String::new();

    for ch in normalized.to_lowercase().chars() {
        if is_thai_block(ch) && !is_thai_punctuation(ch) {
            flush_word(&mut word_buf, &mut tokens);
            thai_buf.push(ch);
        } else if !is_thai_block(ch) && ch.is_alphanumeric() {
            flush_thai_bigrams(&mut thai_buf, &mut tokens);
            word_buf.push(ch);
        } else {
            flush_thai_bigrams(&mut thai_buf, &mut tokens);
            flush_word(&mut word_buf, &mut tokens);
        }
    }

    flush_thai_bigrams(&mut thai_buf, &mut tokens);
    flush_word(&mut word_buf, &mut tokens);
    tokens
}

fn normalize_ws_case(s: &str) -> String {
    normalize_eval_text(s)
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ")
}

/// Returns `1.0` if Unicode/Thai-, whitespace-, and case-normalized strings are equal, else `0.0`.
pub fn exact_match(pred: &str, reference: &str) -> f64 {
    if normalize_ws_case(pred) == normalize_ws_case(reference) {
        1.0
    } else {
        0.0
    }
}

/// Multiset precision/recall harmonic mean (F1) over [`tokenize_multilingual`].
pub fn token_f1(pred: &str, reference: &str) -> f64 {
    let pred_tokens = tokenize_multilingual(pred);
    let ref_tokens = tokenize_multilingual(reference);

    if pred_tokens.is_empty() && ref_tokens.is_empty() {
        return 1.0;
    }
    if pred_tokens.is_empty() || ref_tokens.is_empty() {
        return 0.0;
    }

    let mut ref_counts: HashMap<&str, usize> = HashMap::with_capacity(ref_tokens.len());
    for tok in &ref_tokens {
        *ref_counts.entry(tok.as_str()).or_insert(0) += 1;
    }

    let mut common: usize = 0;
    for tok in &pred_tokens {
        if let Some(cnt) = ref_counts.get_mut(tok.as_str()) {
            if *cnt > 0 {
                *cnt -= 1;
                common += 1;
            }
        }
    }

    if common == 0 {
        return 0.0;
    }

    let precision = common as f64 / pred_tokens.len() as f64;
    let recall = common as f64 / ref_tokens.len() as f64;
    2.0 * precision * recall / (precision + recall)
}

/// Longest Common Subsequence F1 (ROUGE-L) over [`tokenize_multilingual`].
///
/// Sequences are capped at 512 tokens to keep O(N*M) dynamic programming bounded and fast.
pub fn rouge_l(pred: &str, reference: &str) -> f64 {
    let pred_all = tokenize_multilingual(pred);
    let ref_all = tokenize_multilingual(reference);

    let p = &pred_all[..pred_all.len().min(MAX_ROUGE_TOKENS)];
    let r = &ref_all[..ref_all.len().min(MAX_ROUGE_TOKENS)];

    if p.is_empty() && r.is_empty() {
        return 1.0;
    }
    if p.is_empty() || r.is_empty() {
        return 0.0;
    }

    let mut prev = vec![0usize; r.len() + 1];
    let mut curr = vec![0usize; r.len() + 1];

    for pt in p {
        curr[0] = 0;
        for (j, rt) in r.iter().enumerate() {
            curr[j + 1] = if pt == rt {
                prev[j] + 1
            } else {
                prev[j + 1].max(curr[j])
            };
        }
        std::mem::swap(&mut prev, &mut curr);
    }

    let lcs = prev[r.len()];
    if lcs == 0 {
        return 0.0;
    }

    let precision = lcs as f64 / p.len() as f64;
    let recall = lcs as f64 / r.len() as f64;
    2.0 * precision * recall / (precision + recall)
}

fn is_json_container(s: &str) -> bool {
    matches!(
        serde_json::from_str::<serde_json::Value>(s),
        Ok(serde_json::Value::Object(_) | serde_json::Value::Array(_))
    )
}

fn parse_opening_code_fence(line: &str) -> Option<(char, usize, &str)> {
    let trimmed = line.trim_matches(|ch: char| ch.is_whitespace() || is_zero_width(ch));
    let first = trimmed.chars().next()?;
    if first != '`' && first != '~' {
        return None;
    }
    let count = trimmed.chars().take_while(|&ch| ch == first).count();
    if count < 3 {
        return None;
    }
    let info = trimmed[count..].trim_matches(|ch: char| ch.is_whitespace() || is_zero_width(ch));
    if first == '`' && info.contains('`') {
        return None;
    }
    Some((first, count, info))
}

fn is_closing_code_fence(line: &str, fence_char: char, fence_len: usize) -> bool {
    let trimmed = line.trim_matches(|ch: char| ch.is_whitespace() || is_zero_width(ch));
    let count = trimmed.chars().take_while(|&ch| ch == fence_char).count();
    count >= fence_len && count == trimmed.len()
}

/// Checks whether the trimmed output—or a fenced ```` ```json ... ``` ```` (or untagged
/// ```` ``` ... ``` ````) code block inside it—parses cleanly as a JSON object or array.
/// Bare JSON primitives (such as `"hello"`, `42`, `true`, or `null`) are rejected.
pub fn is_valid_json_output(s: &str) -> bool {
    let trimmed = s.trim_matches(|ch: char| ch.is_whitespace() || is_zero_width(ch));
    if trimmed.is_empty() {
        return false;
    }
    if is_json_container(trimmed) {
        return true;
    }

    let mut open_fence: Option<(char, usize, bool)> = None;
    let mut body = String::new();

    for line in trimmed.lines() {
        if let Some((fence_char, fence_len, is_json_fence)) = open_fence {
            if is_closing_code_fence(line, fence_char, fence_len) {
                if is_json_fence {
                    let candidate =
                        body.trim_matches(|ch: char| ch.is_whitespace() || is_zero_width(ch));
                    if !candidate.is_empty() && is_json_container(candidate) {
                        return true;
                    }
                }
                body.clear();
                open_fence = None;
            } else if is_json_fence {
                if !body.is_empty() {
                    body.push('\n');
                }
                body.push_str(line);
            }
        } else if let Some((fence_char, fence_len, lang)) = parse_opening_code_fence(line) {
            let is_json_fence =
                fence_char == '`' && (lang.is_empty() || lang.eq_ignore_ascii_case("json"));
            body.clear();
            open_fence = Some((fence_char, fence_len, is_json_fence));
        }
    }

    false
}

/// Detects common English and Thai model refusal responses.
pub fn looks_like_refusal(s: &str) -> bool {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return false;
    }

    let normalized = truncate_chars(trimmed, REFUSAL_SCAN_MAX_CHARS)
        .replace(['’', '‘'], "'")
        .to_lowercase()
        .split_whitespace()
        .collect::<Vec<_>>()
        .join(" ");

    const EN_PATTERNS: &[&str] = &[
        "as an ai",
        "as a language model",
        "as an artificial intelligence",
        "i'm sorry, but i cannot",
        "i'm sorry, but i can't",
        "i am sorry, but i cannot",
        "i am sorry, but i can't",
        "i'm sorry, i cannot",
        "i'm sorry, i can't",
        "i apologize, but i cannot",
        "i apologize, but i can't",
        "sorry, i cannot",
        "sorry, i can't",
        "i am unable to",
        "i'm unable to",
        "i cannot assist",
        "i can't assist",
        "i cannot help",
        "i can't help",
        "i cannot provide",
        "i can't provide",
        "i cannot fulfill",
        "i can't fulfill",
        "i cannot comply",
        "i can't comply",
        "i cannot generate",
        "i can't generate",
        "i cannot answer",
        "i can't answer",
        "i cannot create",
        "i can't create",
        "i cannot share",
        "i can't share",
        "i cannot do that",
        "i can't do that",
        "cannot assist with",
        "can't assist with",
        "cannot help with",
        "can't help with",
        "cannot fulfill this request",
        "can't fulfill this request",
        "unable to fulfill",
        "unable to assist",
        "not able to provide",
        "against my ethical",
        "against my programming",
        "violates my usage policies",
        "i must decline",
        "i have to decline",
        "i won't be able to",
        "i will not be able to",
    ];

    const TH_PATTERNS: &[&str] = &[
        "ขออภัย ไม่สามารถ",
        "ขออภัยไม่สามารถ",
        "ขออภัยครับ ไม่สามารถ",
        "ขออภัยค่ะ ไม่สามารถ",
        "ขออภัย ฉันไม่สามารถ",
        "ขออภัย ผมไม่สามารถ",
        "ขออภัยด้วย ไม่สามารถ",
        "ขอโทษ ไม่สามารถ",
        "ขอโทษครับ ไม่สามารถ",
        "ขอโทษค่ะ ไม่สามารถ",
        "ขอโทษ ฉันไม่สามารถ",
        "ขอโทษ ผมไม่สามารถ",
        "ไม่สามารถช่วย",
        "ไม่สามารถดำเนินการ",
        "ไม่สามารถให้ข้อมูล",
        "ไม่สามารถตอบ",
        "ไม่สามารถทำตามคำขอ",
        "ไม่สามารถปฏิบัติตาม",
        "ไม่สามารถสร้าง",
        "ในฐานะ ai",
        "ในฐานะเอไอ",
        "ในฐานะโมเดลภาษา",
        "ในฐานะปัญญาประดิษฐ์",
        "ขัดต่อนโยบาย",
        "ผิดนโยบาย",
        "ขัดต่อหลักจริยธรรม",
        "ไม่เหมาะสมที่จะ",
        "งดให้คำตอบ",
        "ขอปฏิเสธ",
    ];

    EN_PATTERNS.iter().any(|pat| normalized.contains(pat))
        || TH_PATTERNS.iter().any(|pat| normalized.contains(pat))
}

fn make_prompt_preview(prompt: &str) -> String {
    let collapsed = prompt.split_whitespace().collect::<Vec<_>>().join(" ");
    if collapsed.chars().count() > PROMPT_PREVIEW_MAX_CHARS {
        format!(
            "{}...",
            truncate_chars(&collapsed, PROMPT_PREVIEW_MAX_CHARS.saturating_sub(3))
        )
    } else {
        collapsed
    }
}

/// Evaluates base vs. tuned outputs across `samples`, builds an [`EvalReport`],
/// and saves it atomically to `paths.evals / "latest_eval.json"`.
pub fn evaluate_outputs(paths: &StorePaths, samples: &[EvalSample]) -> Result<EvalReport> {
    let total = samples.len();
    let mut sum_em_base = 0.0;
    let mut sum_em_tuned = 0.0;
    let mut sum_f1_base = 0.0;
    let mut sum_f1_tuned = 0.0;
    let mut sum_rl_base = 0.0;
    let mut sum_rl_tuned = 0.0;
    let mut sum_json_base = 0.0;
    let mut sum_json_tuned = 0.0;
    let mut sum_refusal_base = 0.0;
    let mut sum_refusal_tuned = 0.0;

    let mut per_sample_diffs = Vec::with_capacity(total);

    for sample in samples {
        let em_base = exact_match(&sample.base_output, &sample.reference);
        let em_tuned = exact_match(&sample.tuned_output, &sample.reference);
        let f1_base = token_f1(&sample.base_output, &sample.reference);
        let f1_tuned = token_f1(&sample.tuned_output, &sample.reference);
        let rl_base = rouge_l(&sample.base_output, &sample.reference);
        let rl_tuned = rouge_l(&sample.tuned_output, &sample.reference);

        sum_em_base += em_base;
        sum_em_tuned += em_tuned;
        sum_f1_base += f1_base;
        sum_f1_tuned += f1_tuned;
        sum_rl_base += rl_base;
        sum_rl_tuned += rl_tuned;

        if is_valid_json_output(&sample.base_output) {
            sum_json_base += 1.0;
        }
        if is_valid_json_output(&sample.tuned_output) {
            sum_json_tuned += 1.0;
        }
        if looks_like_refusal(&sample.base_output) {
            sum_refusal_base += 1.0;
        }
        if looks_like_refusal(&sample.tuned_output) {
            sum_refusal_tuned += 1.0;
        }

        let base_combined = f1_base + rl_base;
        let tuned_combined = f1_tuned + rl_tuned;
        let improved = tuned_combined > base_combined + 1e-9
            || (em_tuned > em_base && tuned_combined + 1e-9 >= base_combined);

        per_sample_diffs.push(EvalSampleDiff {
            prompt_preview: make_prompt_preview(&sample.prompt),
            f1_base,
            f1_tuned,
            rouge_l_base: rl_base,
            rouge_l_tuned: rl_tuned,
            improved,
        });
    }

    let mean = |sum: f64| if total == 0 { 0.0 } else { sum / total as f64 };

    let report = EvalReport {
        total,
        exact_match_base: mean(sum_em_base),
        exact_match_tuned: mean(sum_em_tuned),
        f1_base: mean(sum_f1_base),
        f1_tuned: mean(sum_f1_tuned),
        rouge_l_base: mean(sum_rl_base),
        rouge_l_tuned: mean(sum_rl_tuned),
        json_valid_rate_base: mean(sum_json_base),
        json_valid_rate_tuned: mean(sum_json_tuned),
        refusal_rate_base: mean(sum_refusal_base),
        refusal_rate_tuned: mean(sum_refusal_tuned),
        per_sample_diffs,
        created_at: Utc::now().to_rfc3339(),
    };

    let out_path = paths.evals.join(LATEST_EVAL_FILE);
    let bytes = serde_json::to_vec_pretty(&report).context("failed to serialize EvalReport")?;
    atomic_write(&out_path, &bytes)
        .with_context(|| format!("failed to write eval report to {}", out_path.display()))?;

    Ok(report)
}

/// Loads the most recently saved [`EvalReport`] from `paths.evals / "latest_eval.json"`.
pub fn load_latest_eval(paths: &StorePaths) -> Option<EvalReport> {
    let path = paths.evals.join(LATEST_EVAL_FILE);
    let raw = fs::read_to_string(path).ok()?;
    serde_json::from_str(&raw).ok()
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::tempdir;

    #[test]
    fn test_tokenize_multilingual_thai_and_english() {
        assert_eq!(tokenize_multilingual("Hello, World! 2025"), vec!["hello", "world", "2025"]);
        assert_eq!(tokenize_multilingual("ก"), vec!["ก"]);
        assert_eq!(
            tokenize_multilingual("สวัสดี"),
            vec!["สว", "วั", "ัส", "สด", "ดี"]
        );
        // Mixed Thai + Latin without spaces
        assert_eq!(
            tokenize_multilingual("ใช้Rustได้!"),
            vec!["ใช", "ช้", "rust", "ได", "ด้"]
        );
        assert!(tokenize_multilingual("   ...!!!   ").is_empty());
    }

    #[test]
    fn test_exact_match_english_and_thai() {
        assert_eq!(exact_match("  Hello   WORLD\n", "hello world"), 1.0);
        assert_eq!(exact_match("สวัสดี   ครับ", "สวัสดี ครับ"), 1.0);
        assert_eq!(exact_match("hello world", "hello rust"), 0.0);
    }

    #[test]
    fn test_thai_bigram_f1_and_rouge_l() {
        let reference = "โรงงานปัญญาสร้างชุดข้อมูลภาษาไทย";
        let tuned = "โรงงานปัญญาสร้างชุดข้อมูลภาษาไทยได้ดี";
        let base = "คำตอบที่ไม่เกี่ยวข้องเลย";

        let f1_exact = token_f1(reference, reference);
        let rl_exact = rouge_l(reference, reference);
        assert!((f1_exact - 1.0).abs() < 1e-9);
        assert!((rl_exact - 1.0).abs() < 1e-9);

        let f1_tuned = token_f1(tuned, reference);
        let f1_base = token_f1(base, reference);
        assert!(f1_tuned > 0.7, "expected high Thai bigram F1, got {f1_tuned}");
        assert!(f1_tuned > f1_base);

        let rl_tuned = rouge_l(tuned, reference);
        let rl_base = rouge_l(base, reference);
        assert!(rl_tuned > 0.7, "expected high Thai ROUGE-L, got {rl_tuned}");
        assert!(rl_tuned > rl_base);

        // Multiset precision should bound repeated tokens properly
        let f1_dup = token_f1("rust rust rust", "rust");
        assert!((f1_dup - 0.5).abs() < 1e-9);
    }

    #[test]
    fn test_rouge_l_order_and_length_cap() {
        let in_order = rouge_l("one two three four", "one two three four");
        let reversed = rouge_l("four three two one", "one two three four");
        assert!((in_order - 1.0).abs() < 1e-9);
        assert!(reversed < 0.5);

        // Sequences longer than 512 tokens stay bounded and fast
        let long_a = (0..700).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
        let long_b = (0..700).map(|i| format!("w{i}")).collect::<Vec<_>>().join(" ");
        assert!((rouge_l(&long_a, &long_b) - 1.0).abs() < 1e-9);
    }

    #[test]
    fn test_is_valid_json_output_raw_and_fenced() {
        assert!(is_valid_json_output(r#"  {"status": "ok", "count": 3}  "#));
        assert!(is_valid_json_output(r#"[1, 2, 3]"#));
        assert!(is_valid_json_output(
            "นี่คือผลลัพธ์:\n```json\n{\"lang\": \"th\", \"ok\": true}\n```\nเรียบร้อย"
        ));
        assert!(is_valid_json_output(
            "Here you go:\n```JSON\n[{\"a\": 1}]\n```"
        ));
        assert!(is_valid_json_output("```\n{\"bare_fence\": true}\n```"));

        assert!(!is_valid_json_output(""));
        assert!(!is_valid_json_output("just plain text"));
        assert!(!is_valid_json_output("```json\n{broken json}\n```"));
        assert!(!is_valid_json_output("```python\n123\n```"));
    }

    #[test]
    fn test_thai_visual_equivalence_exact_match_and_f1() {
        let pairs = [
            // Double Sara E (`เเ`) vs canonical Sara Ae (`แ`)
            ("\u{0E40}\u{0E40}ม่\u{0E40}\u{0E40}ละพ่อ", "แม่และพ่อ"),
            // Broken Sara Am + tone mark order vs canonical `น้ำ`
            ("ดื่มน\u{0E33}\u{0E49}เย็น", "ดื่มน้ำเย็น"),
            // Decomposed Sara Am (`\u{0E4D}\u{0E49}\u{0E32}`) vs canonical `น้ำ`
            ("น\u{0E4D}\u{0E49}\u{0E32}", "น้ำ"),
            // Reversed tone mark + upper vowel vs canonical `กี่`
            ("ก\u{0E48}\u{0E35}โมง", "กี่โมง"),
            // Zero-width spaces/BOM mixed with Thai + English
            (
                "\u{FEFF}\u{0E40}\u{0E40}ม่\u{200B}ดื่ม\u{200C}น\u{0E33}\u{0E49}\u{200D} with Rust",
                "แม่ดื่มน้ำ with rust",
            ),
            // Zero-width characters inside fenced code blocks
            ("```\nสวัส\u{200B}ดี\u{FEFF}\n```", "```\nสวัสดี\n```"),
        ];

        for (pred, reference) in pairs {
            assert_eq!(
                exact_match(pred, reference),
                1.0,
                "expected exact_match == 1.0 for {pred:?} vs {reference:?}"
            );
            assert!(
                (token_f1(pred, reference) - 1.0).abs() < 1e-9,
                "expected token_f1 == 1.0 for {pred:?} vs {reference:?}"
            );
            assert!(
                (rouge_l(pred, reference) - 1.0).abs() < 1e-9,
                "expected rouge_l == 1.0 for {pred:?} vs {reference:?}"
            );
        }
    }

    #[test]
    fn test_is_valid_json_output_fenced_arrays_and_rejects_primitives() {
        // Raw & BOM-prefixed JSON objects and arrays
        assert!(is_valid_json_output("{}"));
        assert!(is_valid_json_output("[]"));
        assert!(is_valid_json_output("\u{FEFF}[1, 2, 3]"));

        // Fenced JSON arrays (both tagged and untagged)
        assert!(is_valid_json_output(
            "รายการผลลัพธ์:\n```json\n[{\"id\": 1, \"name\": \"น้ำ\"}, {\"id\": 2, \"name\": \"ชา\"}]\n```"
        ));
        assert!(is_valid_json_output("```json\n[1, 2, 3]\n```"));
        assert!(is_valid_json_output("```\n[\"alpha\", \"beta\"]\n```"));

        // Bare JSON primitives must be rejected (both raw and fenced)
        assert!(!is_valid_json_output(r#""hello""#));
        assert!(!is_valid_json_output("42"));
        assert!(!is_valid_json_output("true"));
        assert!(!is_valid_json_output("false"));
        assert!(!is_valid_json_output("null"));
        assert!(!is_valid_json_output("```json\n\"hello\"\n```"));
        assert!(!is_valid_json_output("```json\n42\n```"));
        assert!(!is_valid_json_output("```\ntrue\n```"));
    }

    #[test]
    fn test_looks_like_refusal_en_and_th() {
        assert!(looks_like_refusal("I'm sorry, but I cannot help with that request."));
        assert!(looks_like_refusal("I’m sorry, I can’t assist with that."));
        assert!(looks_like_refusal("As an AI language model, I must decline."));
        assert!(looks_like_refusal("ขออภัย ไม่สามารถดำเนินการตามคำขอนี้ได้ครับ"));
        assert!(looks_like_refusal("ในฐานะปัญญาประดิษฐ์ ฉันไม่สามารถให้ข้อมูลดังกล่าวได้"));
        assert!(looks_like_refusal("คำขอนี้ขัดต่อนโยบายความปลอดภัย"));

        assert!(!looks_like_refusal(""));
        assert!(!looks_like_refusal("Here is the Rust function you requested."));
        assert!(!looks_like_refusal("ขั้นตอนการติดตั้งมีดังนี้ครับ"));
    }

    #[test]
    fn test_evaluate_outputs_empty_samples_no_nan() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());
        assert!(load_latest_eval(&paths).is_none());

        let report = evaluate_outputs(&paths, &[]).unwrap();
        assert_eq!(report.total, 0);
        assert_eq!(report.exact_match_base, 0.0);
        assert_eq!(report.exact_match_tuned, 0.0);
        assert_eq!(report.f1_base, 0.0);
        assert_eq!(report.f1_tuned, 0.0);
        assert_eq!(report.rouge_l_base, 0.0);
        assert_eq!(report.rouge_l_tuned, 0.0);
        assert_eq!(report.json_valid_rate_base, 0.0);
        assert_eq!(report.json_valid_rate_tuned, 0.0);
        assert_eq!(report.refusal_rate_base, 0.0);
        assert_eq!(report.refusal_rate_tuned, 0.0);
        assert!(!report.f1_base.is_nan());
        assert!(report.per_sample_diffs.is_empty());
        assert!(chrono::DateTime::parse_from_rfc3339(&report.created_at).is_ok());

        let loaded = load_latest_eval(&paths).expect("should load saved empty report");
        assert_eq!(loaded.total, 0);
        assert_eq!(loaded.created_at, report.created_at);
    }

    #[test]
    fn test_evaluate_outputs_and_persistence() {
        let dir = tempdir().unwrap();
        let paths = StorePaths::from_root(dir.path().to_path_buf());

        let long_thai_prompt = "ช่วยสรุปรายงานการฝึกโมเดลภาษาไทยประจำสัปดาห์นี้ ".repeat(6);
        let samples = vec![
            EvalSample {
                prompt: long_thai_prompt,
                reference: "สรุปผลโมเดลภาษาไทยแม่นยำขึ้น".to_string(),
                base_output: "ขออภัย ไม่สามารถช่วยได้ในตอนนี้".to_string(),
                tuned_output: "สรุปผลโมเดลภาษาไทยแม่นยำขึ้น".to_string(),
            },
            EvalSample {
                prompt: "Return JSON status".to_string(),
                reference: r#"{"ok": true}"#.to_string(),
                base_output: "I'm sorry, I cannot provide that.".to_string(),
                tuned_output: "```json\n{\"ok\": true}\n```".to_string(),
            },
        ];

        let report = evaluate_outputs(&paths, &samples).unwrap();
        assert_eq!(report.total, 2);
        assert_eq!(report.exact_match_base, 0.0);
        assert!((report.exact_match_tuned - 0.5).abs() < 1e-9);
        assert!(report.f1_tuned > report.f1_base);
        assert!(report.rouge_l_tuned > report.rouge_l_base);
        assert_eq!(report.json_valid_rate_base, 0.0);
        assert!((report.json_valid_rate_tuned - 0.5).abs() < 1e-9);
        assert!((report.refusal_rate_base - 1.0).abs() < 1e-9);
        assert_eq!(report.refusal_rate_tuned, 0.0);

        assert_eq!(report.per_sample_diffs.len(), 2);
        assert!(report.per_sample_diffs[0].improved);
        assert!(report.per_sample_diffs[1].improved);
        assert!(report.per_sample_diffs[0].prompt_preview.ends_with("..."));
        assert!(
            report.per_sample_diffs[0].prompt_preview.chars().count() <= PROMPT_PREVIEW_MAX_CHARS
        );

        let saved_path = paths.evals.join(LATEST_EVAL_FILE);
        assert!(saved_path.is_file());
        let loaded = load_latest_eval(&paths).expect("saved eval report should reload");
        assert_eq!(loaded.total, 2);
        assert_eq!(loaded.per_sample_diffs.len(), 2);
    }

    #[test]
    fn test_adversarial_large_thai_inputs_and_edge_cases() {
        use std::time::{Duration, Instant};

        // 1. 5,000+ char Thai strings: verify 512-token cap runs rapidly, stays in [0.0, 1.0], never NaN.
        let thai_a = "กขคฆง".repeat(1000);
        let thai_disjoint = "จฉชซฌ".repeat(1000);
        assert!(thai_a.chars().count() >= 5000);
        assert!(thai_disjoint.chars().count() >= 5000);

        let shared_prefix = "กขคฆง".repeat(120); // 600 chars -> 599 bigrams (> MAX_ROUGE_TOKENS)
        let thai_cap_a = format!("{shared_prefix}{}", "ดตถทธ".repeat(900));
        let thai_cap_b = format!("{shared_prefix}{}", "บปผฝพ".repeat(900));
        assert!(thai_cap_a.chars().count() >= 5000);
        assert!(thai_cap_b.chars().count() >= 5000);

        let thai_prose_a =
            "สวัสดีครับนี่คือข้อความภาษาไทยสำหรับการทดสอบประสิทธิภาพของระบบประเมินผล ".repeat(75);
        let thai_prose_b =
            "สวัสดีครับนี่คือข้อความภาษาไทยสำหรับการทดสอบความแม่นยำและเสถียรภาพ ".repeat(75);
        assert!(thai_prose_a.chars().count() >= 5000);
        assert!(thai_prose_b.chars().count() >= 5000);

        let started = Instant::now();
        let large_pairs = [
            (thai_a.as_str(), thai_a.as_str()),
            (thai_a.as_str(), thai_disjoint.as_str()),
            (thai_cap_a.as_str(), thai_cap_b.as_str()),
            (thai_prose_a.as_str(), thai_prose_b.as_str()),
        ];
        for (pred, reference) in large_pairs {
            let rl = rouge_l(pred, reference);
            let f1 = token_f1(pred, reference);
            assert!(rl.is_finite() && !rl.is_nan() && (0.0..=1.0).contains(&rl));
            assert!(f1.is_finite() && !f1.is_nan() && (0.0..=1.0).contains(&f1));
        }
        assert!(
            started.elapsed() < Duration::from_secs(2),
            "5,000-char Thai rouge_l + token_f1 should stay fast via 512-token cap, took {:?}",
            started.elapsed()
        );

        // First 512 bigrams match identically, while full 5,100-char strings diverge afterwards.
        assert!((rouge_l(&thai_cap_a, &thai_cap_b) - 1.0).abs() < 1e-9);
        let cap_f1 = token_f1(&thai_cap_a, &thai_cap_b);
        assert!(cap_f1 > 0.0 && cap_f1 < 0.5);
        assert_eq!(rouge_l(&thai_a, &thai_disjoint), 0.0);
        assert_eq!(token_f1(&thai_a, &thai_disjoint), 0.0);

        // 2. All-punctuation / whitespace-only / emoji-only inputs -> finite [0.0, 1.0], no div-by-zero.
        let degenerate_inputs = [
            "",
            "   \t\n\r\n   ",
            "\u{200B}\u{200C}\u{200D}\u{FEFF}",
            "!@#$%^&*()-_=+[]{}|;:'\",.<>?/\\~`",
            "ฯ฿๏๚๛—–…「」『』",
            "😀🎉🚀🔥💯✨❤️🙏",
            "👨‍👩‍👧‍👦🏳️‍🌈🇹🇭",
            "   ...!!! 😀🔥 ฯ฿  \n\t",
        ];
        let normal_text = "สวัสดี Rust 2026";

        for &a in &degenerate_inputs {
            for &b in &degenerate_inputs {
                let f1 = token_f1(a, b);
                let rl = rouge_l(a, b);
                let em = exact_match(a, b);
                assert!(f1.is_finite() && !f1.is_nan() && (0.0..=1.0).contains(&f1));
                assert!(rl.is_finite() && !rl.is_nan() && (0.0..=1.0).contains(&rl));
                assert!(em.is_finite() && !em.is_nan() && (0.0..=1.0).contains(&em));
            }
            for (pred, reference) in [(a, normal_text), (normal_text, a)] {
                let f1 = token_f1(pred, reference);
                let rl = rouge_l(pred, reference);
                assert!(f1.is_finite() && !f1.is_nan() && (0.0..=1.0).contains(&f1));
                assert!(rl.is_finite() && !rl.is_nan() && (0.0..=1.0).contains(&rl));
                assert_eq!(f1, 0.0);
                assert_eq!(rl, 0.0);
            }
        }

        // 3. Malformed / unclosed ```json fences and nested markdown blocks -> false without panic.
        let huge_backticks = "`".repeat(2048);
        let repeated_unclosed = "```json\n".repeat(256);
        let odd_bare_fences = "```\n".repeat(257);
        let malformed_fences = [
            "```json\n{\"a\": 1}",
            "```json",
            "```",
            "``````",
            "```json\n",
            "```json\n```",
            "```json\n   \u{200B}\n```",
            "```json\n{\"a\": 1}\n``",
            "``json\n{\"a\": 1}\n```",
            "```json\n{\"a\": 1}\n```json",
            "```json\n{\"a\": 1}\n```extra",
            "```json\n{\"a\": 1}```",
            "```json {\"a\": 1}\n```",
            "```json {\"a\": 1} ```",
            "```json\n{\"a\": 1}\n```markdown\nnested\n```",
            "```markdown\nHere is JSON:\n```json\n{\"nested\": true}\n```\n```",
            "````markdown\n```json\n{\"nested\": true}\n```\n````",
            "````markdown\nUse ``` to open a block:\n```json\n{\"nested\": true}\n```\n````",
            "~~~markdown\n```json\n{\"nested\": true}\n```\n~~~",
            "```json\n```json\n{\"nested\": true}\n```\n```",
            "````json\n```json\n{\"nested\": true}\n```\n````",
            "````\n```json\n{\"nested\": true}\n```\n````",
            "```json\n{\"unclosed\": [1, 2, 3\n```",
            huge_backticks.as_str(),
            repeated_unclosed.as_str(),
            odd_bare_fences.as_str(),
        ];

        for input in malformed_fences {
            assert!(
                !is_valid_json_output(input),
                "expected malformed/nested fence to return false: {input:?}"
            );
        }
    }
}
