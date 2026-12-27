//! Pure-Rust Preference Alignment (DPO / ORPO / SimPO / KTO) and
//! Verifiable Reinforcement Learning (GRPO / RLVR) dataset exporters.

use crate::preprocess::quality::{detect_language, is_refusal, score_pair};
use crate::types::{FinetuneParadigm, TurnPair};
use regex::Regex;
use serde::{Deserialize, Serialize};
use serde_json::{json, Value};
use std::collections::HashMap;
use std::sync::OnceLock;

const PROMPT_PREFIX_CHARS: usize = 160;
const IMPORTED_DPO_SOURCE: &str = "imported-dpo";
const CONTRASTIVE_MIN_SCORE: f64 = 0.45;
const CONTRASTIVE_MIN_ANSWER_CHARS: usize = 40;
const KTO_BASE_THRESHOLD: f64 = 0.50;
const KTO_MIN_VARIANCE: f64 = 0.05;
const EXACT_MAX_CHARS: usize = 240;
const EXACT_MAX_LINES: usize = 3;

const EN_MATH_KEYWORDS: [&str; 16] = [
    "calculate",
    "compute",
    "solve",
    "how many",
    "how much",
    "sum of",
    "total",
    "product of",
    "difference between",
    "average",
    "mean of",
    "percent",
    "percentage",
    "equation",
    "area of",
    "volume of",
];

const TH_MATH_KEYWORDS: [&str; 22] = [
    "คำนวณ",
    "บวก",
    "ลบ",
    "คูณ",
    "หาร",
    "เท่าไหร่",
    "เท่าไร",
    "กี่",
    "ผลรวม",
    "รวมทั้งหมด",
    "รวมเป็น",
    "ค่าเฉลี่ย",
    "ร้อยละ",
    "เปอร์เซ็นต์",
    "สมการ",
    "พื้นที่",
    "ปริมาตร",
    "ส่วนลด",
    "ดอกเบี้ย",
    "กำไร",
    "ขาดทุน",
    "เศษส่วน",
];

/// Output of preference-pair formatting (DPO / ORPO / SimPO), distinguishing
/// genuinely mined multi-answer pairs from transparent contrastive fallbacks.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct PreferenceExport {
    pub rows: Vec<serde_json::Value>,
    pub mined_real_pairs: usize,
    pub contrastive_pairs: usize,
}

#[derive(Debug, Clone)]
struct RankedCandidate<'a> {
    prompt: &'a str,
    answer: &'a str,
    source: &'a str,
    score: f64,
}

/// Formats conversation turns into preference pairs for DPO, ORPO, or SimPO.
///
/// - **Step 0 (Imported DPO preservation):** When two consecutive turns have
///   `source == "imported-dpo"` in the same session with the same prompt and
///   distinct non-empty answers, preserves their imported `(chosen, rejected)`
///   order directly as a real mined pair (`"mined": true`) rather than
///   re-ranking or flipping them by heuristic score/length.
/// - **Step 1 (Real mining):** Groups remaining turns by normalized prompt
///   prefix (lowercased, whitespace-collapsed). Whenever a prompt has at least
///   2 distinct answers, ranks them via `score_pair` and pairs the top answer
///   as `chosen` against the lowest-ranked distinct answer as `rejected`
///   (`"mined": true`).
/// - **Step 2 (Contrastive fallback):** For high-quality single-answer turns
///   (`score >= 0.45`, answer >= 40 chars), synthesizes a clearly degraded
///   terse/incomplete baseline `rejected` answer tagged
///   `"mined": false, "synthetic_rejected": true`.
/// - **Strict invariant:** Never emits a row where `chosen.trim() == rejected.trim()`,
///   or where `prompt`, `chosen`, or `rejected` is empty.
pub fn format_preference_pairs(pairs: &[TurnPair], kind: FinetuneParadigm) -> PreferenceExport {
    let format_name = match kind {
        FinetuneParadigm::Dpo | FinetuneParadigm::Orpo | FinetuneParadigm::Simpo => kind.as_str(),
        _ => FinetuneParadigm::Dpo.as_str(),
    };

    let mut export = PreferenceExport::default();
    let mut group_order: Vec<String> = Vec::new();
    let mut groups: HashMap<String, Vec<&TurnPair>> = HashMap::new();

    let mut idx = 0usize;
    while idx < pairs.len() {
        let pair = &pairs[idx];
        let prompt = pair.prompt.trim();
        let answer = pair.answer.trim();
        if prompt.is_empty() || answer.is_empty() {
            idx += 1;
            continue;
        }

        // Preserve explicit `(chosen, rejected)` order for consecutive `imported-dpo`
        // turns sharing a session and prompt instead of flipping short factual pairs.
        if let Some(next) = pairs
            .get(idx + 1)
            .filter(|next| is_imported_dpo_pair(pair, next))
        {
            let next_prompt = next.prompt.trim();
            let next_answer = next.answer.trim();
            let chosen_score = score_pair(prompt, answer);
            let rejected_score = score_pair(next_prompt, next_answer);
            if push_preference_row(
                &mut export.rows,
                prompt,
                answer,
                next_answer,
                format_name,
                true,
                chosen_score,
                rejected_score,
                IMPORTED_DPO_SOURCE,
            ) {
                export.mined_real_pairs += 1;
            }
            idx += 2;
            continue;
        }

        let key = normalize_prompt_prefix(prompt);
        if key.is_empty() {
            idx += 1;
            continue;
        }
        let entry = groups.entry(key.clone()).or_insert_with(|| {
            group_order.push(key);
            Vec::new()
        });
        entry.push(pair);
        idx += 1;
    }

    for key in group_order {
        let Some(group) = groups.get(&key) else {
            continue;
        };

        // Deduplicate answers by exact trimmed text, retaining the highest-scoring occurrence.
        let mut by_answer: HashMap<&str, RankedCandidate<'_>> = HashMap::new();
        for pair in group {
            let prompt = pair.prompt.trim();
            let answer = pair.answer.trim();
            if prompt.is_empty() || answer.is_empty() {
                continue;
            }
            let score = score_pair(prompt, answer);
            match by_answer.get_mut(answer) {
                Some(existing) if score > existing.score => {
                    existing.score = score;
                    existing.prompt = prompt;
                    existing.source = pair.source.as_str();
                }
                None => {
                    by_answer.insert(
                        answer,
                        RankedCandidate {
                            prompt,
                            answer,
                            source: pair.source.as_str(),
                            score,
                        },
                    );
                }
                _ => {}
            }
        }

        let mut candidates: Vec<RankedCandidate<'_>> = by_answer.into_values().collect();
        candidates.sort_by(|a, b| {
            b.score
                .total_cmp(&a.score)
                .then_with(|| b.answer.chars().count().cmp(&a.answer.chars().count()))
                .then_with(|| a.answer.cmp(b.answer))
        });

        if candidates.len() >= 2 {
            // Step 1: Real multi-answer preference mining.
            let best = &candidates[0];
            let worst = &candidates[candidates.len() - 1];
            if push_preference_row(
                &mut export.rows,
                best.prompt,
                best.answer,
                worst.answer,
                format_name,
                true,
                best.score,
                worst.score,
                best.source,
            ) {
                export.mined_real_pairs += 1;
            }
        } else if let Some(single) = candidates.first() {
            // Step 2: Transparent contrastive fallback for high-quality single answers.
            if single.score >= CONTRASTIVE_MIN_SCORE
                && single.answer.chars().count() >= CONTRASTIVE_MIN_ANSWER_CHARS
            {
                if let Some(degraded) = build_degraded_rejected(single.prompt, single.answer) {
                    let degraded_score = score_pair(single.prompt, &degraded);
                    if push_preference_row(
                        &mut export.rows,
                        single.prompt,
                        single.answer,
                        &degraded,
                        format_name,
                        false,
                        single.score,
                        degraded_score,
                        single.source,
                    ) {
                        export.contrastive_pairs += 1;
                    }
                }
            }
        }
    }

    export
}

/// Formats turns for Kahneman-Tversky Optimization (KTO), emitting binary
/// `label` (`true` = desirable, `false` = undesirable) alongside `quality_score`.
///
/// Preserves explicit `(true, false)` labels for consecutive `imported-dpo`
/// preference pairs. For unlabeled turns, uses a `0.50` quality threshold by
/// default and adapts to the score midpoint whenever the dataset exhibits
/// quality variance (`max - min >= 0.05`) so both classes are represented.
pub fn format_kto(pairs: &[TurnPair]) -> Vec<serde_json::Value> {
    let mut items: Vec<(&str, &str, f64, Option<bool>)> = Vec::with_capacity(pairs.len());
    let mut idx = 0usize;

    while idx < pairs.len() {
        let pair = &pairs[idx];
        let prompt = pair.prompt.trim();
        let answer = pair.answer.trim();
        if prompt.is_empty() || answer.is_empty() {
            idx += 1;
            continue;
        }

        if let Some(next) = pairs
            .get(idx + 1)
            .filter(|next| is_imported_dpo_pair(pair, next))
        {
            let next_prompt = next.prompt.trim();
            let next_answer = next.answer.trim();
            items.push((prompt, answer, score_pair(prompt, answer), Some(true)));
            items.push((
                next_prompt,
                next_answer,
                score_pair(next_prompt, next_answer),
                Some(false),
            ));
            idx += 2;
            continue;
        }

        items.push((prompt, answer, score_pair(prompt, answer), None));
        idx += 1;
    }

    if items.is_empty() {
        return Vec::new();
    }

    let mut threshold = KTO_BASE_THRESHOLD;
    let unlabeled_count = items.iter().filter(|(_, _, _, lbl)| lbl.is_none()).count();
    let pos_count = items
        .iter()
        .filter(|(_, _, s, lbl)| lbl.is_none() && *s >= threshold)
        .count();
    let neg_count = unlabeled_count - pos_count;

    if (pos_count == 0 || neg_count == 0) && unlabeled_count >= 2 {
        let mut min_s = f64::INFINITY;
        let mut max_s = f64::NEG_INFINITY;
        for &(_, _, s, lbl) in &items {
            if lbl.is_none() {
                min_s = min_s.min(s);
                max_s = max_s.max(s);
            }
        }
        if max_s - min_s >= KTO_MIN_VARIANCE {
            threshold = (min_s + max_s) / 2.0;
        }
    }

    items
        .into_iter()
        .map(|(prompt, completion, score, explicit_label)| {
            json!({
                "prompt": prompt,
                "completion": completion,
                "label": explicit_label.unwrap_or(score >= threshold),
                "quality_score": round4(score),
            })
        })
        .collect()
}

/// Formats verifiable turns for GRPO / RLVR trainers (TRL `GRPOTrainer`,
/// Unsloth GRPO, `verl`).
///
/// Auto-detects verifier type in priority order:
/// 1. `"json_schema"` — valid JSON object/array block present
/// 2. `"code"` — fenced code block present (with language hint)
/// 3. `"math"` — numeric/math calculation result (English or Thai)
/// 4. `"exact"` — concise non-refusal factual answer
///
/// Skips the paired rejected turn of consecutive `imported-dpo` pairs so
/// rejected answers are never emitted as RLVR ground truth.
pub fn format_grpo_rlvr(pairs: &[TurnPair]) -> Vec<serde_json::Value> {
    let mut rows = Vec::new();
    let mut idx = 0usize;

    while idx < pairs.len() {
        let pair = &pairs[idx];
        let step = if pairs
            .get(idx + 1)
            .is_some_and(|next| is_imported_dpo_pair(pair, next))
        {
            2
        } else {
            1
        };
        idx += step;

        let prompt = pair.prompt.trim();
        let answer = pair.answer.trim();
        if prompt.is_empty() || answer.is_empty() {
            continue;
        }

        let fenced = extract_fenced_blocks(answer);

        if let Some(json_gt) = extract_json_ground_truth(prompt, answer, &fenced) {
            rows.push(build_grpo_row(
                prompt,
                &json_gt,
                "json_schema",
                None,
                &pair.source,
            ));
        } else if let Some((code_gt, lang_hint)) = extract_code_ground_truth(&fenced) {
            rows.push(build_grpo_row(
                prompt,
                &code_gt,
                "code",
                Some(&lang_hint),
                &pair.source,
            ));
        } else if let Some(math_gt) = extract_math_ground_truth(prompt, answer) {
            rows.push(build_grpo_row(
                prompt,
                &math_gt,
                "math",
                None,
                &pair.source,
            ));
        } else if let Some(exact_gt) = extract_exact_ground_truth(answer) {
            rows.push(build_grpo_row(
                prompt,
                &exact_gt,
                "exact",
                None,
                &pair.source,
            ));
        }
    }

    rows
}

#[allow(clippy::too_many_arguments)]
fn push_preference_row(
    rows: &mut Vec<Value>,
    prompt: &str,
    chosen: &str,
    rejected: &str,
    format_name: &str,
    mined: bool,
    chosen_score: f64,
    rejected_score: f64,
    source: &str,
) -> bool {
    let prompt_t = prompt.trim();
    let chosen_t = chosen.trim();
    let rejected_t = rejected.trim();

    // Strict invariant: never emit empty fields or identical chosen/rejected text.
    if prompt_t.is_empty()
        || chosen_t.is_empty()
        || rejected_t.is_empty()
        || chosen_t == rejected_t
    {
        return false;
    }

    let mut row = json!({
        "prompt": prompt_t,
        "chosen": chosen_t,
        "rejected": rejected_t,
        "format": format_name,
        "mined": mined,
        "chosen_score": round4(chosen_score),
        "rejected_score": round4(rejected_score),
        "source": source,
    });

    if !mined {
        if let Some(obj) = row.as_object_mut() {
            obj.insert("synthetic_rejected".to_string(), Value::Bool(true));
        }
    }

    rows.push(row);
    true
}

fn prompts_match(a: &str, b: &str) -> bool {
    if a == b {
        return true;
    }

    let mut a_words = a.split_whitespace();
    let mut b_words = b.split_whitespace();
    loop {
        match (a_words.next(), b_words.next()) {
            (Some(wa), Some(wb)) => {
                if !wa.eq_ignore_ascii_case(wb) && wa.to_lowercase() != wb.to_lowercase() {
                    return false;
                }
            }
            (None, None) => return true,
            _ => return false,
        }
    }
}

fn is_imported_dpo_pair(first: &TurnPair, second: &TurnPair) -> bool {
    if first.source != IMPORTED_DPO_SOURCE
        || second.source != IMPORTED_DPO_SOURCE
        || first.session != second.session
    {
        return false;
    }

    let p1 = first.prompt.trim();
    let p2 = second.prompt.trim();
    let a1 = first.answer.trim();
    let a2 = second.answer.trim();

    !p1.is_empty()
        && !a1.is_empty()
        && !p2.is_empty()
        && !a2.is_empty()
        && a1 != a2
        && prompts_match(p1, p2)
}

fn normalize_prompt_prefix(prompt: &str) -> String {
    let mut out = String::with_capacity(prompt.len().min(PROMPT_PREFIX_CHARS * 3));
    let mut count = 0usize;
    let mut prev_ws = true;

    for ch in prompt.trim().chars() {
        if ch.is_whitespace() {
            if !prev_ws {
                if count >= PROMPT_PREFIX_CHARS {
                    break;
                }
                out.push(' ');
                count += 1;
                prev_ws = true;
            }
        } else {
            for lower in ch.to_lowercase() {
                if count >= PROMPT_PREFIX_CHARS {
                    return out.trim_end().to_string();
                }
                out.push(lower);
                count += 1;
            }
            prev_ws = false;
        }
    }

    out.trim_end().to_string()
}

#[inline]
fn is_thai_combining_mark(c: char) -> bool {
    c == '\u{0E31}'
        || ('\u{0E34}'..='\u{0E3A}').contains(&c)
        || ('\u{0E47}'..='\u{0E4E}').contains(&c)
}

fn build_degraded_rejected(prompt: &str, chosen: &str) -> Option<String> {
    let chosen_t = chosen.trim();
    if chosen_t.is_empty() {
        return None;
    }

    let lang = {
        let answer_lang = detect_language(chosen_t);
        if answer_lang == "th" || answer_lang == "mixed" {
            answer_lang
        } else {
            detect_language(prompt)
        }
    };

    // First try an overly terse, incomplete stub truncated from the opening prose line.
    if let Some(first_line) = chosen_t
        .lines()
        .map(str::trim)
        .find(|line| !line.is_empty() && !line.starts_with("```"))
    {
        let mut end_byte = 0usize;
        let mut char_count = 0usize;
        let max_chars = 24usize;

        for (idx, ch) in first_line.char_indices() {
            let next_end = idx + ch.len_utf8();
            if char_count >= max_chars {
                if is_thai_combining_mark(ch) {
                    end_byte = next_end;
                    continue;
                }
                break;
            }
            end_byte = next_end;
            char_count += 1;
        }

        let fragment = first_line[..end_byte]
            .trim()
            .trim_end_matches(['.', ',', ':', ';', '-', '—']);

        if fragment.chars().count() >= 4 {
            let stub = format!("{fragment}...");
            if stub.trim() != chosen_t && stub.chars().count() < chosen_t.chars().count() {
                return Some(stub);
            }
        }
    }

    let primary_stub = if lang == "th" || lang == "mixed" {
        "ไม่แน่ใจรายละเอียดทั้งหมด ลองตรวจสอบเพิ่มเติมดูครับ"
    } else {
        "Not sure about the full details; it depends on the context."
    };

    if primary_stub != chosen_t {
        return Some(primary_stub.to_string());
    }

    let alternate_stub = if lang == "th" || lang == "mixed" {
        "กรุณาดูรายละเอียดเพิ่มเติมจากเอกสารอ้างอิง"
    } else {
        "Please refer to the documentation for more details."
    };

    if alternate_stub != chosen_t {
        Some(alternate_stub.to_string())
    } else {
        None
    }
}

fn build_grpo_row(
    prompt: &str,
    ground_truth: &str,
    verifier: &str,
    language: Option<&str>,
    source: &str,
) -> Value {
    let mut row = json!({
        "prompt": prompt,
        "ground_truth": ground_truth,
        "verifier": verifier,
        "reward_rules": {
            "format_reward": 0.2,
            "accuracy_reward": 0.8
        },
        "source": source,
    });

    if let Some(lang) = language {
        if !lang.is_empty() {
            if let Some(obj) = row.as_object_mut() {
                obj.insert("language".to_string(), Value::String(lang.to_string()));
            }
        }
    }

    row
}

fn extract_fenced_blocks(text: &str) -> Vec<(String, String)> {
    let mut blocks = Vec::new();
    let mut in_fence = false;
    let mut current_lang = String::new();
    let mut current_lines: Vec<&str> = Vec::new();

    for raw_line in text.lines() {
        let line = raw_line.trim_end_matches('\r');
        let trimmed = line.trim_start();

        if !in_fence {
            if let Some(rest) = trimmed.strip_prefix("```") {
                in_fence = true;
                current_lang = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .trim_matches(|c: char| !c.is_ascii_alphanumeric() && c != '_' && c != '+' && c != '#' && c != '-')
                    .to_ascii_lowercase();
                current_lines.clear();
            }
        } else if trimmed
            .strip_prefix("```")
            .is_some_and(|rest| rest.trim().is_empty())
        {
            let body = current_lines.join("\n").trim().to_string();
            if !body.is_empty() {
                blocks.push((std::mem::take(&mut current_lang), body));
            } else {
                current_lang.clear();
            }
            current_lines.clear();
            in_fence = false;
        } else {
            current_lines.push(line);
        }
    }

    blocks
}

fn parse_json_container(candidate: &str) -> Option<String> {
    let trimmed = candidate.trim();
    if !trimmed.starts_with(['{', '[']) {
        return None;
    }
    let val: Value = serde_json::from_str(trimmed).ok()?;
    match val {
        Value::Object(_) | Value::Array(_) => serde_json::to_string(&val).ok(),
        _ => None,
    }
}

fn extract_json_ground_truth(
    prompt: &str,
    answer: &str,
    fenced: &[(String, String)],
) -> Option<String> {
    // 1. Explicit ```json fenced block.
    for (lang, body) in fenced {
        if lang == "json" || lang == "jsonc" {
            if let Some(canonical) = parse_json_container(body) {
                return Some(canonical);
            }
        }
    }

    // 2. Untagged fenced block containing valid JSON object/array.
    for (lang, body) in fenced {
        if lang.is_empty() {
            if let Some(canonical) = parse_json_container(body) {
                return Some(canonical);
            }
        }
    }

    // Do not misclassify non-JSON language-tagged code blocks (e.g. ```rust) as JSON.
    if fenced.iter().any(|(lang, _)| !lang.is_empty()) {
        return None;
    }

    // 3. Whole answer is a valid JSON object/array.
    if let Some(canonical) = parse_json_container(answer) {
        return Some(canonical);
    }

    // 4. Embedded balanced JSON object/array inside prose.
    let prompt_lower = prompt.to_lowercase();
    let asks_json = prompt_lower.contains("json")
        || prompt_lower.contains("schema")
        || prompt_lower.contains("เจสัน")
        || prompt_lower.contains("สคีมา");

    let mut best: Option<String> = None;
    for candidate in find_balanced_json_candidates(answer) {
        if !asks_json && candidate.len() < 4 {
            continue;
        }
        if let Some(canonical) = parse_json_container(candidate) {
            let is_longer = match &best {
                None => true,
                Some(b) => canonical.len() > b.len(),
            };
            if is_longer {
                best = Some(canonical);
            }
        }
    }

    best
}

fn find_balanced_json_candidates(text: &str) -> Vec<&str> {
    let bytes = text.as_bytes();
    let Some(last_close) = bytes.iter().rposition(|&b| b == b'}' || b == b']') else {
        return Vec::new();
    };
    let mut results = Vec::new();
    let mut i = 0usize;

    while i < last_close {
        let open = bytes[i];
        if open == b'{' || open == b'[' {
            let mut depth = 0usize;
            let mut in_string = false;
            let mut escape = false;
            let mut j = i;

            while j <= last_close {
                let b = bytes[j];
                if in_string {
                    if escape {
                        escape = false;
                    } else if b == b'\\' {
                        escape = true;
                    } else if b == b'"' {
                        in_string = false;
                    }
                } else {
                    match b {
                        b'"' => in_string = true,
                        b'{' | b'[' => depth += 1,
                        b'}' | b']' => {
                            if depth == 0 {
                                break;
                            }
                            depth -= 1;
                            if depth == 0 {
                                results.push(&text[i..=j]);
                                i = j;
                                break;
                            }
                        }
                        _ => {}
                    }
                }
                j += 1;
            }
        }
        i += 1;
    }

    results
}

fn extract_code_ground_truth(fenced: &[(String, String)]) -> Option<(String, String)> {
    let (lang, body) = fenced
        .iter()
        .filter(|(_, body)| !body.trim().is_empty())
        .max_by_key(|(_, body)| body.chars().count())?;

    let lang_hint = if !lang.is_empty() {
        lang.clone()
    } else {
        infer_code_language(body).to_string()
    };

    Some((body.trim().to_string(), lang_hint))
}

fn infer_code_language(code: &str) -> &'static str {
    if code.contains("fn ") || code.contains("pub fn ") || code.contains("println!(") {
        "rust"
    } else if code.contains("def ") || code.contains("import ") && code.contains(':') {
        "python"
    } else if code.contains("const ") || code.contains("function ") || code.contains("=>") {
        "javascript"
    } else if code.to_ascii_uppercase().contains("SELECT ")
        && code.to_ascii_uppercase().contains(" FROM ")
    {
        "sql"
    } else if code.starts_with("#!/bin/") || code.contains("echo ") {
        "bash"
    } else {
        "text"
    }
}

fn normalize_thai_digits(text: &str) -> String {
    text.chars()
        .map(|c| match c {
            '๐' => '0',
            '๑' => '1',
            '๒' => '2',
            '๓' => '3',
            '๔' => '4',
            '๕' => '5',
            '๖' => '6',
            '๗' => '7',
            '๘' => '8',
            '๙' => '9',
            other => other,
        })
        .collect()
}

fn clean_numeric_token(raw: &str) -> String {
    raw.trim().replace(',', "")
}

fn extract_last_boxed(text: &str) -> Option<String> {
    let needle = "\\boxed{";
    let mut search_from = 0usize;
    let mut last_match = None;

    while let Some(rel_idx) = text[search_from..].find(needle) {
        let start = search_from + rel_idx + needle.len();
        let mut depth = 1usize;
        let mut end = None;

        for (offset, ch) in text[start..].char_indices() {
            match ch {
                '{' => depth += 1,
                '}' => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(start + offset);
                        break;
                    }
                }
                _ => {}
            }
        }

        if let Some(end_idx) = end {
            let inner = text[start..end_idx].trim();
            let cleaned = clean_numeric_token(inner);
            if !cleaned.is_empty() {
                last_match = Some(cleaned);
            }
            search_from = end_idx + 1;
        } else {
            break;
        }
    }

    last_match
}

fn re_pure_numeric() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)^\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)\s*(?:บาท|thb|usd|\$|€|£|kg|g|mg|km|m|cm|mm|s|ms|hr|hrs|hours?|days?|วัน|คน|ชิ้น|อัน|ตัว|ลูก|เครื่อง|รอบ|หน่วย|ตารางเมตร|ตร\.ม\.|ลิตร)?\.?\s*$",
        )
        .expect("valid pure numeric regex")
    })
}

fn re_gsm8k_answer() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"####\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)").expect("valid gsm8k regex")
    })
}

fn re_labeled_math_answer() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(
            r"(?i)(?:final\s+answer|answer(?:\s+is)?|result(?:\s+is)?|total(?:\s+is)?|equals|คำตอบ(?:\s*คือ)?|ตอบ|ผลลัพธ์(?:\s*คือ)?|ได้เท่ากับ|เท่ากับ|รวมทั้งหมด|รวมเป็น)\s*[:=]?\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)",
        )
        .expect("valid labeled math regex")
    })
}

fn re_equals_number() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"=\s*([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)").expect("valid equals number regex")
    })
}

fn re_arithmetic_expr() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"\d+(?:\.\d+)?\s*(?:[+\-*/×÷^%]|x)\s*\d+(?:\.\d+)?")
            .expect("valid arithmetic expr regex")
    })
}

fn re_any_number() -> &'static Regex {
    static RE: OnceLock<Regex> = OnceLock::new();
    RE.get_or_init(|| {
        Regex::new(r"([+-]?\d+(?:,\d{3})*(?:\.\d+)?%?)").expect("valid number regex")
    })
}

fn has_math_prompt_signal(prompt: &str) -> bool {
    let normalized = normalize_thai_digits(prompt);
    let lower = normalized.to_lowercase();

    if re_arithmetic_expr().is_match(&lower) {
        return true;
    }

    if EN_MATH_KEYWORDS.iter().any(|kw| lower.contains(kw))
        || TH_MATH_KEYWORDS.iter().any(|kw| lower.contains(kw))
    {
        return true;
    }

    // e.g. "What is 15% of 200?" or "Find 20% discount on 500"
    lower.contains('%') && lower.chars().any(|c| c.is_ascii_digit())
}

fn extract_math_ground_truth(prompt: &str, answer: &str) -> Option<String> {
    let normalized = normalize_thai_digits(answer);

    // 1. LaTeX \boxed{...} final answer.
    if let Some(boxed) = extract_last_boxed(&normalized) {
        return Some(boxed);
    }

    // 2. GSM8K-style "#### <number>".
    if let Some(cap) = re_gsm8k_answer().captures_iter(&normalized).last() {
        if let Some(m) = cap.get(1) {
            return Some(clean_numeric_token(m.as_str()));
        }
    }

    // 3. Entire answer is a pure number (optionally with unit).
    if let Some(cap) = re_pure_numeric().captures(&normalized) {
        if let Some(m) = cap.get(1) {
            return Some(clean_numeric_token(m.as_str()));
        }
    }

    // 4. Explicit final-answer marker (English or Thai).
    if let Some(cap) = re_labeled_math_answer().captures_iter(&normalized).last() {
        if let Some(m) = cap.get(1) {
            return Some(clean_numeric_token(m.as_str()));
        }
    }

    // 5. Explicit equation result (`= <number>`), especially in step-by-step calculations.
    let prompt_is_math = has_math_prompt_signal(prompt);
    if (prompt_is_math || re_arithmetic_expr().is_match(&normalized))
        && re_equals_number().is_match(&normalized)
    {
        if let Some(cap) = re_equals_number().captures_iter(&normalized).last() {
            if let Some(m) = cap.get(1) {
                return Some(clean_numeric_token(m.as_str()));
            }
        }
    }

    // 6. Prompt clearly asks for a calculation -> extract last number in the answer.
    if prompt_is_math {
        if let Some(cap) = re_any_number().captures_iter(&normalized).last() {
            if let Some(m) = cap.get(1) {
                return Some(clean_numeric_token(m.as_str()));
            }
        }
    }

    None
}

fn extract_exact_ground_truth(answer: &str) -> Option<String> {
    let trimmed = answer.trim();
    if trimmed.is_empty() || is_refusal(trimmed) {
        return None;
    }

    let char_len = trimmed.chars().count();
    let non_empty_lines = trimmed.lines().filter(|l| !l.trim().is_empty()).count();

    if char_len <= EXACT_MAX_CHARS && non_empty_lines <= EXACT_MAX_LINES {
        Some(trimmed.to_string())
    } else {
        None
    }
}

#[inline]
fn round4(v: f64) -> f64 {
    (v * 10_000.0).round() / 10_000.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pair(prompt: &str, answer: &str, source: &str) -> TurnPair {
        TurnPair {
            source: source.to_string(),
            session: "sess-1".to_string(),
            prompt: prompt.to_string(),
            answer: answer.to_string(),
            model: None,
            ts: None,
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn mines_real_multi_answer_dpo_orpo_simpo_pairs() {
        let pairs = vec![
            make_pair(
                "Explain Rust ownership rules clearly.",
                "ok",
                "claude",
            ),
            make_pair(
                "  explain   rust ownership rules clearly. ",
                "Ownership in Rust guarantees memory safety without a garbage collector.\n\n\
                 Core rules:\n\
                 - Every value has a single owner.\n\
                 - Moving transfers ownership.\n\
                 - Values are dropped when their owner goes out of scope.",
                "claude",
            ),
            make_pair(
                "Explain Rust ownership rules clearly.",
                "Rust tracks memory using ownership and borrowing at compile time.",
                "codex",
            ),
        ];

        for kind in [
            FinetuneParadigm::Dpo,
            FinetuneParadigm::Orpo,
            FinetuneParadigm::Simpo,
        ] {
            let exported = format_preference_pairs(&pairs, kind);
            assert_eq!(exported.mined_real_pairs, 1);
            assert_eq!(exported.contrastive_pairs, 0);
            assert_eq!(exported.rows.len(), 1);

            let row = &exported.rows[0];
            assert_eq!(row["format"], kind.as_str());
            assert_eq!(row["mined"], true);
            assert!(row.get("synthetic_rejected").is_none());
            assert!(row["chosen"]
                .as_str()
                .unwrap()
                .contains("Ownership in Rust guarantees memory safety"));
            assert_eq!(row["rejected"], "ok");
            assert_ne!(
                row["chosen"].as_str().unwrap().trim(),
                row["rejected"].as_str().unwrap().trim()
            );
        }
    }

    #[test]
    fn contrastive_fallback_and_strict_non_equal_invariant() {
        let pairs = vec![
            // Duplicate identical answers must NOT be mined as a real pair;
            // instead they collapse to a single high-quality answer and use contrastive fallback.
            make_pair(
                "อธิบายการทำงานของ DPO ในการปรับจูนโมเดลภาษา",
                "DPO หรือ Direct Preference Optimization ช่วยปรับจูนโมเดลภาษาจากคู่คำตอบที่ดีและไม่ดีโดยตรง โดยไม่ต้องสร้าง Reward Model แยกต่างหาก",
                "chat",
            ),
            make_pair(
                "อธิบายการทำงานของ DPO ในการปรับจูนโมเดลภาษา",
                "  DPO หรือ Direct Preference Optimization ช่วยปรับจูนโมเดลภาษาจากคู่คำตอบที่ดีและไม่ดีโดยตรง โดยไม่ต้องสร้าง Reward Model แยกต่างหาก  ",
                "chat",
            ),
            // Low-quality / short single answer should be excluded.
            make_pair("Quick check?", "yes", "chat"),
            // Empty answer should be excluded.
            make_pair("Empty test", "   ", "chat"),
        ];

        let exported = format_preference_pairs(&pairs, FinetuneParadigm::Dpo);
        assert_eq!(exported.mined_real_pairs, 0);
        assert_eq!(exported.contrastive_pairs, 1);
        assert_eq!(exported.rows.len(), 1);

        let row = &exported.rows[0];
        assert_eq!(row["mined"], false);
        assert_eq!(row["synthetic_rejected"], true);
        let chosen = row["chosen"].as_str().unwrap().trim();
        let rejected = row["rejected"].as_str().unwrap().trim();
        assert!(!chosen.is_empty());
        assert!(!rejected.is_empty());
        assert_ne!(chosen, rejected);
    }

    #[test]
    fn kto_produces_both_classes_with_quality_variance() {
        // Case 1: Mixed clear high and low quality pairs.
        let mixed = vec![
            make_pair(
                "How do you configure Tokio runtime threads?",
                "Use `tokio::runtime::Builder::new_multi_thread().worker_threads(4).enable_all().build()`.\n\n\
                 - Set `worker_threads` to match physical cores.\n\
                 - Enable IO and time drivers with `enable_all()`.",
                "docs",
            ),
            make_pair("How do you configure Tokio runtime threads?", "ok", "docs"),
        ];

        let rows = format_kto(&mixed);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["label"], true);
        assert_eq!(rows[1]["label"], false);
        assert!(rows[0]["quality_score"].as_f64().unwrap() > rows[1]["quality_score"].as_f64().unwrap());

        // Case 2: All above 0.50, but with clear quality variance -> adaptive midpoint splits both classes.
        let high_variance = vec![
            make_pair(
                "Explain database indexing strategies in PostgreSQL.",
                "B-tree is the default index.",
                "db",
            ),
            make_pair(
                "Explain database indexing strategies in PostgreSQL.",
                "PostgreSQL supports several specialized index types for different workloads.\n\n\
                 - B-tree for equality and range queries.\n\
                 - GIN for JSONB, arrays, and full-text search.\n\
                 - GiST for geometric and spatial data.\n\n\
                 ```sql\nCREATE INDEX idx_events_payload ON events USING GIN (payload);\n```",
                "db",
            ),
        ];

        let adapted = format_kto(&high_variance);
        assert_eq!(adapted.len(), 2);
        assert!(adapted.iter().any(|r| r["label"] == true));
        assert!(adapted.iter().any(|r| r["label"] == false));
    }

    #[test]
    fn grpo_rlvr_auto_detects_json_code_math_exact_and_thai() {
        let pairs = vec![
            // 1. JSON schema verifier
            make_pair(
                "Extract user profile as JSON",
                "Here is the structured output:\n```json\n{\"name\": \"สมชาย\", \"role\": \"engineer\"}\n```",
                "api",
            ),
            // 2. Code verifier with language hint
            make_pair(
                "Write a Rust function to double an integer.",
                "You can implement it like this:\n```rust\npub fn double(x: i64) -> i64 {\n    x * 2\n}\n```",
                "coding",
            ),
            // 3. English math verifier
            make_pair(
                "Calculate 15 * 24 + 10.",
                "First, 15 * 24 = 360. Adding 10 gives 370. Final answer: 370",
                "math_en",
            ),
            // 4. Thai math verifier (with Thai calculation wording)
            make_pair(
                "คำนวณราคาสินค้า 1,200 บาท ลดราคา 25% เหลือเท่าไหร่?",
                "ส่วนลดคือ 1,200 * 0.25 = 300 บาท ดังนั้นราคาสุทธิ คำตอบคือ 900 บาท",
                "math_th",
            ),
            // 5. Thai exact factual verifier
            make_pair(
                "เมืองหลวงของประเทศไทยคืออะไร?",
                "กรุงเทพมหานคร",
                "facts_th",
            ),
            // 6. Long open-ended essay should NOT be emitted as verifiable
            make_pair(
                "Write a creative essay about clouds.",
                &format!(
                    "{}\n\n{}\n\n{}\n\n{}",
                    "Clouds drift lazily across the morning horizon, shifting color from amber to silver as sunlight filters through their delicate layers.",
                    "Observers on quiet hills often notice how cumulus towers expand vertically when warm currents rise from the valleys below.",
                    "By late afternoon, wispy cirrus ribbons trace high-altitude winds that carry weather systems across entire continents.",
                    "When dusk settles in, deep violet shadows fold across the sky and remind travelers of nature's constant quiet motion."
                ),
                "creative",
            ),
        ];

        let rows = format_grpo_rlvr(&pairs);
        assert_eq!(rows.len(), 5);

        // 1. JSON
        assert_eq!(rows[0]["verifier"], "json_schema");
        let parsed_gt: Value =
            serde_json::from_str(rows[0]["ground_truth"].as_str().unwrap()).unwrap();
        assert_eq!(parsed_gt["name"], "สมชาย");
        assert_eq!(parsed_gt["role"], "engineer");
        assert_eq!(rows[0]["reward_rules"]["format_reward"], 0.2);
        assert_eq!(rows[0]["reward_rules"]["accuracy_reward"], 0.8);
        assert_eq!(rows[0]["source"], "api");

        // 2. Code
        assert_eq!(rows[1]["verifier"], "code");
        assert_eq!(rows[1]["language"], "rust");
        assert!(rows[1]["ground_truth"]
            .as_str()
            .unwrap()
            .contains("pub fn double"));

        // 3. English math
        assert_eq!(rows[2]["verifier"], "math");
        assert_eq!(rows[2]["ground_truth"], "370");

        // 4. Thai math
        assert_eq!(rows[3]["verifier"], "math");
        assert_eq!(rows[3]["ground_truth"], "900");
        assert_eq!(rows[3]["source"], "math_th");

        // 5. Thai exact
        assert_eq!(rows[4]["verifier"], "exact");
        assert_eq!(rows[4]["ground_truth"], "กรุงเทพมหานคร");
        assert_eq!(rows[4]["source"], "facts_th");
    }

    #[test]
    fn grpo_handles_boxed_latex_and_thai_digits() {
        let pairs = vec![
            make_pair(
                "Solve 2x + 6 = 20",
                "Subtract 6 to get 2x = 14, so x = \\boxed{7}.",
                "math",
            ),
            make_pair(
                "บวกเลข ๑๕ + ๒๗ เท่ากับเท่าไร",
                "คำตอบคือ ๔๒",
                "thai_math",
            ),
        ];

        let rows = format_grpo_rlvr(&pairs);
        assert_eq!(rows.len(), 2);
        assert_eq!(rows[0]["verifier"], "math");
        assert_eq!(rows[0]["ground_truth"], "7");
        assert_eq!(rows[1]["verifier"], "math");
        assert_eq!(rows[1]["ground_truth"], "42");
    }

    #[test]
    fn utf8_safe_thai_and_emoji_contrastive_truncation() {
        let pairs = vec![
            // 1. Thai combining mark ('ี') lands right after the 24th char boundary;
            //    truncation must keep it attached and never panic on multi-byte UTF-8.
            make_pair(
                "ช่วยอธิบายการฝึกโมเดลภาษาไทยด้วยเทคโนโลยีขั้นสูง 🚀",
                "กึ่งสำเร็จรูปและเทคโนโลยีขั้นสูง 🚀✨ ช่วยพัฒนาโมเดลภาษาไทยให้เข้าใจบริบทและไวยากรณ์ได้อย่างแม่นยำมากขึ้น",
                "thai_comb",
            ),
            // 2. Multi-byte 4-byte emojis + Thai flag + Thai prose crossing the 24-char limit.
            make_pair(
                "สรุปจุดเด่นของระบบเทรนโมเดล AI แบบออฟไลน์บนเครื่องส่วนตัว",
                "🚀🔥✨🎉💡🧠⚡🌟🎯🔧📊📌🔍💎🌈🏆📚🎓🔬🧭🇹🇭 ระบบช่วยจัดการข้อมูลภาษาไทยและอีโมจิได้อย่างปลอดภัยโดยไม่ตัดกลางไบต์ UTF-8",
                "emoji_th",
            ),
            // 3. Very short emoji-only first line (< 4 chars) falls back to Thai degraded stub.
            make_pair(
                "แนะนำแนวทางการคัดกรองข้อมูลสำหรับปรับจูนโมเดลภาษาไทย",
                "✨🔥\nควรคัดกรองคำตอบที่สั้นเกินไป คำตอบปฏิเสธ และข้อความซ้ำซ้อนออกก่อนเริ่มฝึกโมเดลเสมอ เพื่อให้คุณภาพชุดข้อมูลดีที่สุด",
                "emoji_fallback",
            ),
        ];

        let exported = format_preference_pairs(&pairs, FinetuneParadigm::Dpo);
        assert_eq!(exported.mined_real_pairs, 0);
        assert_eq!(exported.contrastive_pairs, 3);
        assert_eq!(exported.rows.len(), 3);

        for row in &exported.rows {
            assert_eq!(row["mined"], false);
            assert_eq!(row["synthetic_rejected"], true);
            let chosen = row["chosen"].as_str().unwrap().trim();
            let rejected = row["rejected"].as_str().unwrap().trim();
            assert!(!chosen.is_empty());
            assert!(!rejected.is_empty());
            assert_ne!(chosen, rejected);
        }

        // Case 1 preserves the trailing Thai combining vowel 'ี' on 'เทคโนโลยี'.
        assert_eq!(
            exported.rows[0]["rejected"].as_str().unwrap(),
            "กึ่งสำเร็จรูปและเทคโนโลยี..."
        );

        // Case 2 truncates cleanly across 4-byte emojis without panicking.
        let emoji_chosen = exported.rows[1]["chosen"].as_str().unwrap();
        let emoji_rejected = exported.rows[1]["rejected"].as_str().unwrap();
        assert!(emoji_rejected.ends_with("..."));
        assert!(emoji_rejected.chars().count() < emoji_chosen.chars().count());

        // Case 3 falls back cleanly to the Thai baseline stub.
        assert_eq!(
            exported.rows[2]["rejected"].as_str().unwrap(),
            "ไม่แน่ใจรายละเอียดทั้งหมด ลองตรวจสอบเพิ่มเติมดูครับ"
        );
    }

    fn make_session_pair(session: &str, prompt: &str, answer: &str, source: &str) -> TurnPair {
        TurnPair {
            source: source.to_string(),
            session: session.to_string(),
            prompt: prompt.to_string(),
            answer: answer.to_string(),
            model: None,
            ts: None,
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn mines_imported_dpo_concise_factual_pairs_preserving_order() {
        let concise_pairs = vec![
            make_session_pair(
                "dpo-th-capital",
                "เมืองหลวงของประเทศไทยคืออะไร?",
                "กรุงเทพมหานคร",
                "imported-dpo",
            ),
            make_session_pair(
                "dpo-th-capital",
                "เมืองหลวงของประเทศไทยคืออะไร?",
                "เชียงใหม่",
                "imported-dpo",
            ),
        ];

        for kind in [
            FinetuneParadigm::Dpo,
            FinetuneParadigm::Orpo,
            FinetuneParadigm::Simpo,
        ] {
            let exported = format_preference_pairs(&concise_pairs, kind);
            assert_eq!(exported.mined_real_pairs, 1);
            assert_eq!(exported.contrastive_pairs, 0);
            assert_eq!(exported.rows.len(), 1);

            let row = &exported.rows[0];
            assert_eq!(row["format"], kind.as_str());
            assert_eq!(row["mined"], true);
            assert!(row.get("synthetic_rejected").is_none());
            assert_eq!(row["source"], "imported-dpo");
            assert_eq!(row["chosen"], "กรุงเทพมหานคร");
            assert_eq!(row["rejected"], "เชียงใหม่");
        }

        // Even when the rejected answer is longer (and would score higher heuristically),
        // consecutive imported-dpo turns in the same session must preserve `(chosen, rejected)`.
        let short_chosen_long_rejected = vec![
            make_session_pair(
                "dpo-th-no-flip",
                "เมืองหลวงของประเทศไทยคืออะไร?",
                "กรุงเทพมหานคร",
                "imported-dpo",
            ),
            make_session_pair(
                "dpo-th-no-flip",
                "เมืองหลวงของประเทศไทยคืออะไร?",
                "เชียงใหม่เป็นเมืองหลวงของประเทศไทยและเป็นศูนย์กลางเศรษฐกิจหลักของภูมิภาค",
                "imported-dpo",
            ),
        ];

        let no_flip = format_preference_pairs(&short_chosen_long_rejected, FinetuneParadigm::Dpo);
        assert_eq!(no_flip.mined_real_pairs, 1);
        assert_eq!(no_flip.contrastive_pairs, 0);
        assert_eq!(no_flip.rows.len(), 1);
        assert_eq!(no_flip.rows[0]["mined"], true);
        assert_eq!(no_flip.rows[0]["chosen"], "กรุงเทพมหานคร");
        assert_eq!(
            no_flip.rows[0]["rejected"],
            "เชียงใหม่เป็นเมืองหลวงของประเทศไทยและเป็นศูนย์กลางเศรษฐกิจหลักของภูมิภาค"
        );

        // KTO preserves explicit desirable/undesirable labels without flipping by length.
        let kto_rows = format_kto(&short_chosen_long_rejected);
        assert_eq!(kto_rows.len(), 2);
        assert_eq!(kto_rows[0]["completion"], "กรุงเทพมหานคร");
        assert_eq!(kto_rows[0]["label"], true);
        assert_eq!(kto_rows[1]["label"], false);

        // GRPO/RLVR uses only the chosen answer and never emits the rejected turn as ground truth.
        let grpo_rows = format_grpo_rlvr(&concise_pairs);
        assert_eq!(grpo_rows.len(), 1);
        assert_eq!(grpo_rows[0]["verifier"], "exact");
        assert_eq!(grpo_rows[0]["ground_truth"], "กรุงเทพมหานคร");
    }

    #[test]
    fn test_adversarial_preference_kto_and_grpo_invariants() {
        let shared_prompt = "อธิบายหลักการทำงานของ DPO ในการปรับจูนโมเดลภาษาไทย";

        // 1. 50 identical-prompt turns mixing identical answers, distinct Thai answers,
        //    1-char answers, and empty/whitespace answers across DPO, ORPO, and SimPO.
        let mut identical_prompt_turns: Vec<TurnPair> = Vec::with_capacity(50);

        // 15 identical answers (including whitespace-padded duplicates)
        let dup_answer = "DPO ปรับจูนโมเดลภาษาโดยใช้คู่คำตอบที่ต้องการและไม่ต้องการโดยตรง ลดความซับซ้อนจากการสร้าง Reward Model แยกต่างหาก";
        for i in 0..15 {
            let padded = if i < 5 {
                dup_answer.to_string()
            } else if i < 10 {
                format!("  {dup_answer}  ")
            } else {
                format!("\n{dup_answer}\t\n")
            };
            identical_prompt_turns.push(make_pair(shared_prompt, &padded, "dup_src"));
        }

        // 15 distinct Thai answers of varying length and structure
        let distinct_thai = [
            "ใช้คู่คำตอบ chosen และ rejected เพื่อเพิ่มความน่าจะเป็นของคำตอบที่ดีกว่า",
            "DPO ย่อมาจาก Direct Preference Optimization ช่วยลดต้นทุนการฝึกโมเดลภาษาไทย",
            "วิธีนี้เปรียบเทียบความต่างของ log-probability ระหว่างโมเดลปัจจุบันกับโมเดลอ้างอิง",
            "ข้อดีของ DPO คือเสถียรกว่า PPO และไม่ต้องเทรน Reward Model เพิ่มเติม",
            "เหมาะกับชุดข้อมูลภาษาไทยที่มีคู่คำตอบคุณภาพสูงและคำตอบที่ต้องการหลีกเลี่ยง",
            "สามารถปรับค่า beta เพื่อควบคุมไม่ให้โมเดลเบี่ยงเบนจากโมเดลตั้งต้นมากเกินไป",
            "การเตรียมข้อมูลควรตัดคู่คำตอบที่ซ้ำกันหรือว่างเปล่าออกก่อนเริ่มฝึกเสมอ",
            "DPO ทำงานได้ดีเมื่อคำตอบ chosen มีความชัดเจน ถูกต้อง และมีโครงสร้างครบถ้วน\n- ตรงประเด็น\n- ไม่มีข้อมูลเท็จ",
            "ORPO และ SimPO เป็นทางเลือกเพิ่มเติมที่ลดภาระหน่วยความจำจาก reference model",
            "ในภาษาไทยควรระวังการตัดข้อความกลางสระลอยหรือวรรณยุกต์เมื่อสร้างคำตอบเปรียบเทียบ 🚀",
            "ขั้นตอนหลัก:\n1. เตรียม prompt\n2. เลือก chosen\n3. เลือก rejected ที่ด้อยกว่า",
            "ถ้าทุกคำตอบเหมือนกันหมด ระบบต้องไม่สร้างคู่ที่ chosen เท่ากับ rejected เด็ดขาด",
            "การใช้ชุดข้อมูลคู่เปรียบเทียบที่หลากหลายช่วยให้โมเดลตอบคำถามภาษาไทยได้เป็นธรรมชาติมากขึ้น",
            "กึ่งสำเร็จรูปและเทคโนโลยีขั้นสูงช่วยยกระดับคุณภาพคำตอบภาษาไทยได้อย่างต่อเนื่อง",
            "สรุปสั้นๆ คือสอนโมเดลให้ชอบคำตอบที่ดีกว่าโดยตรงจากข้อมูลคู่เปรียบเทียบ",
        ];
        for ans in distinct_thai {
            identical_prompt_turns.push(make_pair(shared_prompt, ans, "thai_src"));
        }

        // 10 single-character answers (Thai, ASCII, digit, punctuation, 4-byte emoji)
        let one_char_answers = ["ก", "ข", "ค", "1", "a", "x", "?", "!", "ก", "🚀"];
        for ans in one_char_answers {
            identical_prompt_turns.push(make_pair(shared_prompt, ans, "one_char"));
        }

        // 10 empty / whitespace-only answers
        let empty_answers = [
            "",
            " ",
            "   ",
            "\t",
            "\n",
            "\r\n",
            "  \t  ",
            "\n\n\n",
            " \r\n\t ",
            "",
        ];
        for ans in empty_answers {
            identical_prompt_turns.push(make_pair(shared_prompt, ans, "empty_src"));
        }

        assert_eq!(identical_prompt_turns.len(), 50);

        // Also build 50 identical-prompt turns where every non-empty answer is identical
        // (exercises deduplication + contrastive fallback) and 50 turns of only 1-char/empty.
        let mut all_identical_long: Vec<TurnPair> = Vec::with_capacity(50);
        for i in 0..50 {
            let ans = if i < 40 { dup_answer } else { "   " };
            all_identical_long.push(make_pair(shared_prompt, ans, "same_long"));
        }
        let mut all_identical_tiny: Vec<TurnPair> = Vec::with_capacity(50);
        for i in 0..50 {
            let ans = if i < 40 { "ก" } else { "" };
            all_identical_tiny.push(make_pair(shared_prompt, ans, "same_tiny"));
        }

        for kind in [
            FinetuneParadigm::Dpo,
            FinetuneParadigm::Orpo,
            FinetuneParadigm::Simpo,
        ] {
            let mixed_export = format_preference_pairs(&identical_prompt_turns, kind);
            assert_eq!(mixed_export.mined_real_pairs, 1);
            assert_eq!(mixed_export.rows.len(), 1);

            let same_long_export = format_preference_pairs(&all_identical_long, kind);
            assert_eq!(same_long_export.mined_real_pairs, 0);
            assert_eq!(same_long_export.contrastive_pairs, 1);
            assert_eq!(same_long_export.rows.len(), 1);

            let same_tiny_export = format_preference_pairs(&all_identical_tiny, kind);
            assert!(same_tiny_export.rows.is_empty());

            for row in mixed_export
                .rows
                .iter()
                .chain(same_long_export.rows.iter())
                .chain(same_tiny_export.rows.iter())
            {
                let prompt = row["prompt"].as_str().expect("prompt must be string");
                let chosen = row["chosen"].as_str().expect("chosen must be string");
                let rejected = row["rejected"].as_str().expect("rejected must be string");

                assert!(!prompt.trim().is_empty(), "prompt must be non-empty");
                assert!(!chosen.trim().is_empty(), "chosen must be non-empty");
                assert!(!rejected.trim().is_empty(), "rejected must be non-empty");
                assert_ne!(
                    chosen.trim(),
                    rejected.trim(),
                    "chosen and rejected must differ after trimming"
                );
                assert_eq!(row["format"], kind.as_str());
            }
        }

        // 2. Adversarial GRPO / RLVR inputs: malformed \boxed{unclosed, deeply nested
        //    braces {{{{, empty ``` fences, and emoji/Thai math -> zero panics and valid verifier.
        let deep_open_braces = "{".repeat(512);
        let deep_balanced_braces = format!("{}{}", "{".repeat(200), "}".repeat(200));
        let grpo_adversarial = [
            make_pair("Solve x + 1 = 2", "Result is \\boxed{unclosed", "adv_boxed"),
            make_pair(
                "Solve x + 1 = 2",
                "First \\boxed{42} then \\boxed{unclosed 🚀 กขค",
                "adv_boxed_mix",
            ),
            make_pair("Compute value", "\\boxed{,,,}", "adv_boxed_commas"),
            make_pair("Compute value", "\\boxed{}", "adv_boxed_empty"),
            make_pair("Nested boxed", "\\boxed{{{{{42", "adv_boxed_nested_open"),
            make_pair("Nested boxed", "\\boxed{{{{{42}}}}}", "adv_boxed_nested_ok"),
            make_pair("Return JSON schema", &deep_open_braces, "adv_braces_open"),
            make_pair(
                "Return JSON schema",
                &deep_balanced_braces,
                "adv_braces_balanced",
            ),
            make_pair("Return JSON", "prefix {{{{ malformed", "adv_braces_short"),
            make_pair("Write code", "```\n```", "adv_empty_fence"),
            make_pair("Write Rust code", "```rust\n   \n```", "adv_empty_rust_fence"),
            make_pair("Return JSON", "```json\n\t\n```", "adv_empty_json_fence"),
            make_pair("Unclosed fence", "```", "adv_unclosed_fence"),
            make_pair("Inline empty fence", "``````", "adv_inline_fence"),
            make_pair(
                "🧮 คำนวณ ๕ + ๗ เท่ากับเท่าไร?",
                "🚀 ๕ + ๗ = ๑๒ 🎉",
                "adv_emoji_thai_math_1",
            ),
            make_pair(
                "🍎 มีแอปเปิ้ล ๑๐๐ ลูก แบ่งให้เพื่อน ๒๕ ลูก เหลือกี่ลูก?",
                "ตอบ ๗๕ ลูก 🍎✨",
                "adv_emoji_thai_math_2",
            ),
            make_pair(
                "💎 คำนวณ 3 * 4 เท่ากับเท่าไร",
                "✨ \\boxed{๑๒} 🚀",
                "adv_emoji_thai_boxed",
            ),
        ];

        let grpo_rows = format_grpo_rlvr(&grpo_adversarial);
        assert!(!grpo_rows.is_empty());

        for row in &grpo_rows {
            let verifier = row["verifier"]
                .as_str()
                .expect("verifier must be a string");
            assert!(
                matches!(verifier, "json_schema" | "code" | "math" | "exact"),
                "invalid verifier emitted: {verifier}"
            );
            let prompt = row["prompt"].as_str().expect("prompt must be a string");
            let ground_truth = row["ground_truth"]
                .as_str()
                .expect("ground_truth must be a string");
            assert!(!prompt.trim().is_empty(), "prompt must be non-empty");
            assert!(
                !ground_truth.trim().is_empty(),
                "ground_truth must be non-empty"
            );
        }

        // Verify emoji/Thai math rows were recognized accurately as math.
        let thai_math_1 = grpo_rows
            .iter()
            .find(|r| r["source"] == "adv_emoji_thai_math_1")
            .expect("emoji/Thai math row 1 should be emitted");
        assert_eq!(thai_math_1["verifier"], "math");
        assert_eq!(thai_math_1["ground_truth"], "12");

        let thai_math_2 = grpo_rows
            .iter()
            .find(|r| r["source"] == "adv_emoji_thai_math_2")
            .expect("emoji/Thai math row 2 should be emitted");
        assert_eq!(thai_math_2["verifier"], "math");
        assert_eq!(thai_math_2["ground_truth"], "75");

        let thai_boxed = grpo_rows
            .iter()
            .find(|r| r["source"] == "adv_emoji_thai_boxed")
            .expect("emoji/Thai boxed math row should be emitted");
        assert_eq!(thai_boxed["verifier"], "math");
        assert_eq!(thai_boxed["ground_truth"], "12");

        // 3. Uniform-score pairs through format_kto -> zero panics for uniform-low,
        //    uniform-high, single-item, and empty inputs.
        let uniform_low: Vec<TurnPair> = (0..12)
            .map(|_| make_pair("Quick ping?", "ok", "kto_uniform_low"))
            .collect();
        let uniform_high: Vec<TurnPair> = (0..12)
            .map(|_| make_pair(shared_prompt, dup_answer, "kto_uniform_high"))
            .collect();
        let single_uniform = [make_pair("Single?", "ก", "kto_single")];

        let low_rows = format_kto(&uniform_low);
        let high_rows = format_kto(&uniform_high);
        let single_rows = format_kto(&single_uniform);
        let empty_rows = format_kto(&[]);

        assert_eq!(low_rows.len(), 12);
        assert_eq!(high_rows.len(), 12);
        assert_eq!(single_rows.len(), 1);
        assert!(empty_rows.is_empty());

        for row in low_rows
            .iter()
            .chain(high_rows.iter())
            .chain(single_rows.iter())
        {
            assert!(row["label"].is_boolean());
            let score = row["quality_score"]
                .as_f64()
                .expect("quality_score must be f64");
            assert!(score.is_finite());
            assert!(!row["prompt"].as_str().unwrap().trim().is_empty());
            assert!(!row["completion"].as_str().unwrap().trim().is_empty());
        }
    }
}
