use serde_json::json;

use crate::types::TurnPair;

/// Default maximum characters per packed Continued Pretraining (CPT) row.
pub const DEFAULT_CPT_PACK_CHARS: usize = 8192;

const EOT_SEPARATOR: &str = "\n<|endoftext|>\n";

fn is_valid_sft_pair(pair: &TurnPair) -> bool {
    !pair.prompt.trim().is_empty() && !pair.answer.trim().is_empty()
}

/// Formats turn pairs into ChatML / OpenAI messages JSONL rows.
///
/// Compatible with OpenAI fine-tuning, MLX (`mlx_lm.lora`), TRL (`SFTTrainer`),
/// Unsloth, and Axolotl.
pub fn format_sft_chatml(pairs: &[TurnPair]) -> Vec<serde_json::Value> {
    format_sft_chatml_with_system(pairs, None)
}

/// Formats turn pairs into ChatML / OpenAI messages JSONL rows, optionally
/// prepending a non-empty `system` message to each row's `messages` array.
///
/// Compatible with OpenAI fine-tuning, MLX (`mlx_lm.lora`), TRL (`SFTTrainer`),
/// Unsloth, and Axolotl.
pub fn format_sft_chatml_with_system(
    pairs: &[TurnPair],
    system_prompt: Option<&str>,
) -> Vec<serde_json::Value> {
    let system = system_prompt.map(str::trim).filter(|s| !s.is_empty());

    pairs
        .iter()
        .filter(|pair| is_valid_sft_pair(pair))
        .map(|pair| {
            let mut messages = Vec::with_capacity(if system.is_some() { 3 } else { 2 });
            if let Some(sys_content) = system {
                messages.push(json!({ "role": "system", "content": sys_content }));
            }
            messages.push(json!({ "role": "user", "content": pair.prompt }));
            messages.push(json!({ "role": "assistant", "content": pair.answer }));
            json!({
                "source": pair.source,
                "messages": messages
            })
        })
        .collect()
}

/// Formats turn pairs into ShareGPT conversation JSONL rows.
///
/// Compatible with LLaMA-Factory and Axolotl ShareGPT datasets.
pub fn format_sft_sharegpt(pairs: &[TurnPair]) -> Vec<serde_json::Value> {
    pairs
        .iter()
        .filter(|pair| is_valid_sft_pair(pair))
        .map(|pair| {
            json!({
                "source": pair.source,
                "conversations": [
                    { "from": "human", "value": pair.prompt },
                    { "from": "gpt", "value": pair.answer }
                ]
            })
        })
        .collect()
}

/// Formats turn pairs into Stanford Alpaca / LLaMA-Factory JSONL rows.
pub fn format_sft_alpaca(pairs: &[TurnPair]) -> Vec<serde_json::Value> {
    pairs
        .iter()
        .filter(|pair| is_valid_sft_pair(pair))
        .map(|pair| {
            json!({
                "instruction": pair.prompt,
                "input": "",
                "output": pair.answer,
                "source": pair.source
            })
        })
        .collect()
}

/// Formats turn pairs into classic prompt/completion JSONL rows.
///
/// Compatible with MLX completions and legacy completion trainers.
pub fn format_sft_completions(pairs: &[TurnPair]) -> Vec<serde_json::Value> {
    pairs
        .iter()
        .filter(|pair| is_valid_sft_pair(pair))
        .map(|pair| {
            json!({
                "prompt": pair.prompt,
                "completion": pair.answer,
                "source": pair.source
            })
        })
        .collect()
}

fn pair_to_cpt_doc(pair: &TurnPair) -> Option<String> {
    let prompt = pair.prompt.trim();
    let answer = pair.answer.trim();
    match (prompt.is_empty(), answer.is_empty()) {
        (true, true) => None,
        (false, true) => Some(prompt.to_string()),
        (true, false) => Some(answer.to_string()),
        (false, false) => Some(format!("{prompt}\n\n{answer}")),
    }
}

fn is_thai_combining(c: char) -> bool {
    matches!(
        c,
        '\u{0E31}' | '\u{0E33}'..='\u{0E3A}' | '\u{0E47}'..='\u{0E4E}'
    )
}

fn find_preferred_cut(window: &str, half_byte: usize) -> usize {
    if let Some(end) = window
        .rfind("\n\n")
        .map(|idx| idx + 2)
        .filter(|&end| end >= half_byte)
    {
        return end;
    }

    if let Some(end) = window
        .rfind('\n')
        .map(|idx| idx + 1)
        .filter(|&end| end >= half_byte)
    {
        return end;
    }

    window
        .char_indices()
        .rev()
        .find_map(|(idx, ch)| {
            let end = idx + ch.len_utf8();
            if ch.is_whitespace() && end >= half_byte {
                Some(end)
            } else {
                None
            }
        })
        .unwrap_or(window.len())
}

/// Splits `text` into UTF-8 safe slices of at most `max_chars` Unicode scalar values.
fn split_utf8_chunks(text: &str, max_chars: usize) -> Vec<&str> {
    if text.is_empty() || max_chars == 0 {
        return Vec::new();
    }

    let mut chunks = Vec::new();
    let mut remaining = text;

    while !remaining.is_empty() {
        let mut split_byte = None;
        let mut half_byte = 0usize;
        let half_target = max_chars / 2;

        for (count, (byte_idx, _)) in remaining.char_indices().enumerate() {
            if count == half_target {
                half_byte = byte_idx;
            }
            if count == max_chars {
                split_byte = Some(byte_idx);
                break;
            }
        }

        let Some(hard_cut) = split_byte else {
            chunks.push(remaining);
            break;
        };

        // Prefer breaking at paragraph, line, or whitespace boundaries in the second half.
        let mut cut = find_preferred_cut(&remaining[..hard_cut], half_byte);

        // Keep Thai base characters attached to their combining vowels, tone marks, and SARA AM.
        let mut candidate = cut;
        while candidate > 0
            && matches!(
                remaining[candidate..].chars().next(),
                Some(ch) if is_thai_combining(ch)
            )
        {
            if let Some((prev_idx, _)) = remaining[..candidate].char_indices().next_back() {
                candidate = prev_idx;
            } else {
                break;
            }
        }
        if candidate > 0 {
            cut = candidate;
        }

        chunks.push(&remaining[..cut]);
        remaining = &remaining[cut..];
    }

    chunks
}

/// Packs domain text documents with `<|endoftext|>` separators up to `max_pack_chars`
/// Unicode characters (defaults to `DEFAULT_CPT_PACK_CHARS` when `0`), producing
/// `{"text": "..."}` rows for Continued Pretraining (CPT / Domain Adaptation).
pub fn format_cpt(pairs: &[TurnPair], max_pack_chars: usize) -> Vec<serde_json::Value> {
    let limit = if max_pack_chars == 0 {
        DEFAULT_CPT_PACK_CHARS
    } else {
        max_pack_chars
    };
    let sep_chars = EOT_SEPARATOR.chars().count();

    let mut rows = Vec::new();
    let mut current = String::new();
    let mut current_chars = 0usize;

    for pair in pairs {
        let Some(doc) = pair_to_cpt_doc(pair) else {
            continue;
        };
        let doc_chars = doc.chars().count();

        if doc_chars <= limit {
            if current.is_empty() {
                current.push_str(&doc);
                current_chars = doc_chars;
            } else if current_chars + sep_chars + doc_chars <= limit {
                current.push_str(EOT_SEPARATOR);
                current.push_str(&doc);
                current_chars += sep_chars + doc_chars;
            } else {
                rows.push(json!({ "text": std::mem::take(&mut current) }));
                current.push_str(&doc);
                current_chars = doc_chars;
            }
        } else {
            if !current.is_empty() {
                rows.push(json!({ "text": std::mem::take(&mut current) }));
                current_chars = 0;
            }
            let chunks = split_utf8_chunks(&doc, limit);
            if let Some((last, head)) = chunks.split_last() {
                for chunk in head {
                    rows.push(json!({ "text": chunk }));
                }
                current.push_str(last);
                current_chars = last.chars().count();
            }
        }
    }

    if !current.is_empty() {
        rows.push(json!({ "text": current }));
    }

    rows
}

#[cfg(test)]
mod tests {
    use super::*;

    fn make_pair(source: &str, prompt: &str, answer: &str) -> TurnPair {
        TurnPair {
            source: source.to_string(),
            session: "sess-1".to_string(),
            prompt: prompt.to_string(),
            answer: answer.to_string(),
            model: Some("test-model".to_string()),
            ts: Some("2026-12-26T00:00:00Z".to_string()),
            tool_calls: Vec::new(),
        }
    }

    #[test]
    fn test_format_sft_chatml_with_thai_and_empty_filtering() {
        let pairs = vec![
            make_pair("claude", "Explain LoRA briefly.", "LoRA trains low-rank adapter matrices."),
            make_pair(
                "local-thai",
                "ช่วยอธิบายเรื่อง fine-tuning ภาษาไทยแบบสั้นๆ",
                "การ fine-tuning คือการปรับแต่งโมเดลด้วยข้อมูลเฉพาะทางภาษาไทยครับ",
            ),
            make_pair("skip", "   ", "non-empty"),
            make_pair("skip", "non-empty", "\n\t"),
        ];

        let rows = format_sft_chatml(&pairs);
        assert_eq!(rows.len(), 2);

        assert_eq!(rows[0]["source"], "claude");
        assert_eq!(rows[0]["messages"][0]["role"], "user");
        assert_eq!(rows[0]["messages"][0]["content"], "Explain LoRA briefly.");
        assert_eq!(rows[0]["messages"][1]["role"], "assistant");
        assert_eq!(
            rows[0]["messages"][1]["content"],
            "LoRA trains low-rank adapter matrices."
        );

        assert_eq!(rows[1]["source"], "local-thai");
        assert_eq!(
            rows[1]["messages"][0]["content"],
            "ช่วยอธิบายเรื่อง fine-tuning ภาษาไทยแบบสั้นๆ"
        );
        assert_eq!(
            rows[1]["messages"][1]["content"],
            "การ fine-tuning คือการปรับแต่งโมเดลด้วยข้อมูลเฉพาะทางภาษาไทยครับ"
        );
    }

    #[test]
    fn test_format_sft_sharegpt_with_thai() {
        let pairs = vec![
            make_pair(
                "codex",
                "สรุปข้อดีของ Rust",
                "Rust มีความปลอดภัยของหน่วยความจำและประสิทธิภาพสูง",
            ),
            make_pair("empty", "", ""),
        ];

        let rows = format_sft_sharegpt(&pairs);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["source"], "codex");
        assert_eq!(rows[0]["conversations"][0]["from"], "human");
        assert_eq!(rows[0]["conversations"][0]["value"], "สรุปข้อดีของ Rust");
        assert_eq!(rows[0]["conversations"][1]["from"], "gpt");
        assert_eq!(
            rows[0]["conversations"][1]["value"],
            "Rust มีความปลอดภัยของหน่วยความจำและประสิทธิภาพสูง"
        );
    }

    #[test]
    fn test_format_sft_alpaca_with_thai() {
        let pairs = vec![make_pair(
            "thai-qa",
            "แปลคำว่า data factory เป็นภาษาไทย",
            "โรงงานข้อมูล",
        )];

        let rows = format_sft_alpaca(&pairs);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["instruction"], "แปลคำว่า data factory เป็นภาษาไทย");
        assert_eq!(rows[0]["input"], "");
        assert_eq!(rows[0]["output"], "โรงงานข้อมูล");
        assert_eq!(rows[0]["source"], "thai-qa");
    }

    #[test]
    fn test_format_sft_completions_with_thai() {
        let pairs = vec![make_pair(
            "mlx-comp",
            "สวัสดีครับ",
            "สวัสดีครับ มีอะไรให้ช่วยไหมครับ",
        )];

        let rows = format_sft_completions(&pairs);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0]["prompt"], "สวัสดีครับ");
        assert_eq!(rows[0]["completion"], "สวัสดีครับ มีอะไรให้ช่วยไหมครับ");
        assert_eq!(rows[0]["source"], "mlx-comp");
    }

    #[test]
    fn test_format_cpt_exact_packing_boundary() {
        // Each single-sided doc is 10 chars; separator "\n<|endoftext|>\n" is 15 chars.
        // 10 + 15 + 10 = 35 chars -> fits exactly when max_pack_chars == 35.
        let pairs = vec![
            make_pair("doc1", "", "0123456789"),
            make_pair("doc2", "", "abcdefghij"),
            make_pair("doc3", "", "klmnopqrst"),
        ];

        let packed_exact = format_cpt(&pairs, 35);
        assert_eq!(packed_exact.len(), 2);
        assert_eq!(
            packed_exact[0]["text"],
            "0123456789\n<|endoftext|>\nabcdefghij"
        );
        assert_eq!(packed_exact[1]["text"], "klmnopqrst");

        // At 34 chars, doc1 + sep + doc2 (35) exceeds the limit, so each doc gets its own row.
        let packed_tight = format_cpt(&pairs, 34);
        assert_eq!(packed_tight.len(), 3);
        assert_eq!(packed_tight[0]["text"], "0123456789");
        assert_eq!(packed_tight[1]["text"], "abcdefghij");
        assert_eq!(packed_tight[2]["text"], "klmnopqrst");
    }

    #[test]
    fn test_format_cpt_utf8_safe_thai_splitting_and_default_limit() {
        // Long Thai document with combining vowels and tone marks (multi-byte UTF-8, no spaces).
        let thai_doc = "ปัญญาฟอร์จช่วยจัดการข้อมูลภาษาไทยสำหรับการฝึกโมเดลต่อเนื่องอย่างปลอดภัยและแม่นยำ".repeat(3);
        let pairs = vec![
            make_pair("thai-cpt", "", &thai_doc),
            make_pair("tail", "คำถาม", "คำตอบ"),
            make_pair("blank", "   ", ""),
        ];

        let max_chars = 40;
        let rows = format_cpt(&pairs, max_chars);
        assert!(rows.len() >= 5);

        let mut reconstructed = String::new();
        for (idx, row) in rows.iter().enumerate() {
            let text = row["text"].as_str().expect("row must contain text string");
            assert!(
                text.chars().count() <= max_chars,
                "row {idx} exceeded max_pack_chars: {} > {max_chars}",
                text.chars().count()
            );
            // Ensure no split chunk begins with an orphaned Thai combining mark.
            if let Some(first) = text.chars().next() {
                assert!(
                    !is_thai_combining(first),
                    "row {idx} started with orphaned Thai combining mark: {first:?}"
                );
            }
            if !text.contains("<|endoftext|>") && text != "คำถาม\n\nคำตอบ" {
                reconstructed.push_str(text);
            } else if let Some((head, _)) = text.split_once(EOT_SEPARATOR) {
                reconstructed.push_str(head);
            }
        }

        assert_eq!(reconstructed, thai_doc);

        // Passing 0 uses DEFAULT_CPT_PACK_CHARS (8192) and packs both docs into one row.
        let default_rows = format_cpt(&pairs, 0);
        assert_eq!(default_rows.len(), 1);
        let packed_text = default_rows[0]["text"].as_str().unwrap();
        assert!(packed_text.contains("<|endoftext|>"));
        assert!(packed_text.contains("คำถาม\n\nคำตอบ"));
        assert!(packed_text.chars().count() <= DEFAULT_CPT_PACK_CHARS);
    }

    #[test]
    fn test_format_sft_chatml_with_system_thai_and_none_fallback() {
        let pairs = vec![
            make_pair(
                "local-thai",
                "อธิบายความต่างระหว่าง LoRA กับ QLoRA",
                "QLoRA บีบอัดโมเดลฐานเป็น 4-bit เพื่อลดการใช้ VRAM ขณะที่ LoRA เทรนบนน้ำหนัก 16-bit",
            ),
            make_pair("claude", "What is CPT?", "Continued pretraining adapts base models."),
            make_pair("blank-prompt", "   \n\t ", "ignored"),
            make_pair("blank-answer", "ignored", "   "),
        ];

        let thai_system = "คุณคือผู้ช่วยด้านวิศวกรรม AI ภาษาไทยที่ตอบกระชับและแม่นยำ";
        let with_sys = format_sft_chatml_with_system(&pairs, Some(thai_system));
        assert_eq!(with_sys.len(), 2);

        for row in &with_sys {
            let messages = row["messages"].as_array().expect("messages must be array");
            assert_eq!(messages.len(), 3);
            assert_eq!(messages[0]["role"], "system");
            assert_eq!(messages[0]["content"], thai_system);
            assert_eq!(messages[1]["role"], "user");
            assert_eq!(messages[2]["role"], "assistant");
        }
        assert_eq!(with_sys[0]["source"], "local-thai");
        assert_eq!(
            with_sys[0]["messages"][1]["content"],
            "อธิบายความต่างระหว่าง LoRA กับ QLoRA"
        );

        let without_sys = format_sft_chatml_with_system(&pairs, None);
        assert_eq!(without_sys, format_sft_chatml(&pairs));
        assert_eq!(without_sys.len(), 2);
        assert_eq!(without_sys[0]["messages"].as_array().unwrap().len(), 2);
        assert_eq!(without_sys[0]["messages"][0]["role"], "user");

        // Empty or whitespace-only system prompts must fall back cleanly without prepending.
        assert_eq!(format_sft_chatml_with_system(&pairs, Some("")), without_sys);
        assert_eq!(
            format_sft_chatml_with_system(&pairs, Some("  \n\t  ")),
            without_sys
        );
    }

    #[test]
    fn test_format_cpt_multi_doc_packing_and_multiparagraph_thai_english() {
        let only_whitespace = vec![
            make_pair("ws1", "   \n\t ", "\r\n"),
            make_pair("ws2", "\u{00A0}", "\u{3000}  "),
        ];
        assert!(format_cpt(&only_whitespace, 100).is_empty());

        let long_prompt = "บทนำ: Rust + Thai NLP";
        let long_answer = "ย่อหน้า 1: ระบบรองรับภาษาไทยที่มีสระและวรรณยุกต์ เช่น กี่ กี้ กี๊ กี๋ และคำว่าน้ำดื่ม\n\nย่อหน้า 2: ใช้ QLoRA NF4 สำหรับการปรับจูนโมเดลภาษาไทยบนการ์ดจอ RTX ได้อย่างมีประสิทธิภาพ";
        let expected_long_doc = format!("{long_prompt}\n\n{long_answer}");

        let pairs = vec![
            make_pair("blank-start", "  \n ", "\t"),
            make_pair("short-1", "หัวข้อ A", "รายละเอียด Tokio runtime"),
            make_pair("blank-mid", "\u{00A0}", "   "),
            make_pair("short-2", "", "สรุปผล QLoRA 4-bit"),
            make_pair("multi-para", long_prompt, long_answer),
            make_pair("tail-note", "หมายเหตุ", "   "),
        ];

        let max_chars = 100;
        let rows = format_cpt(&pairs, max_chars);
        assert!(rows.len() >= 3);

        // First two short docs pack cleanly together while skipping whitespace-only pairs.
        assert_eq!(
            rows[0]["text"],
            "หัวข้อ A\n\nรายละเอียด Tokio runtime\n<|endoftext|>\nสรุปผล QLoRA 4-bit"
        );

        let mut reconstructed_long = String::new();
        let mut saw_tail_note = false;
        for (idx, row) in rows.iter().enumerate() {
            let text = row["text"].as_str().expect("row must contain text string");
            assert!(!text.trim().is_empty());
            assert!(
                text.chars().count() <= max_chars,
                "row {idx} exceeded max_pack_chars: {} > {max_chars}",
                text.chars().count()
            );
            if let Some(first) = text.chars().next() {
                assert!(
                    !is_thai_combining(first),
                    "row {idx} started with orphaned Thai combining mark: {first:?}"
                );
            }

            if idx >= 1 {
                for segment in text.split(EOT_SEPARATOR) {
                    if segment == "หมายเหตุ" {
                        saw_tail_note = true;
                    } else {
                        reconstructed_long.push_str(segment);
                    }
                }
            }
        }

        assert_eq!(reconstructed_long, expected_long_doc);
        assert!(saw_tail_note);

        // Paragraph boundaries in the second half of the window are preferred over mid-sentence cuts.
        let para_doc = "Para 1: Rust async runtime.\n\nPara 2: ภาษาไทยและการปรับจูนโมเดล";
        let para_chunks = split_utf8_chunks(para_doc, 45);
        assert_eq!(para_chunks.len(), 2);
        assert_eq!(para_chunks[0], "Para 1: Rust async runtime.\n\n");
        assert_eq!(para_chunks[1], "Para 2: ภาษาไทยและการปรับจูนโมเดล");

        // Stress-test Thai combining marks & SARA AM across tight chunk limits.
        let stress_doc =
            "Rust+Tokio\n\nการทำงานของน้ำดื่มและเครื่องมือภาษาไทยที่มีวรรณยุกต์ เช่น กี่ กี้ กี๊ กี๋ สำหรับ QLoRA";
        for limit in 6..=30 {
            let chunks = split_utf8_chunks(stress_doc, limit);
            assert!(!chunks.is_empty());
            assert_eq!(chunks.concat(), stress_doc);
            for chunk in chunks {
                assert!(chunk.chars().count() <= limit);
                if let Some(first) = chunk.chars().next() {
                    assert!(
                        !is_thai_combining(first),
                        "limit {limit}: chunk started with Thai combining mark {first:?}: {chunk:?}"
                    );
                }
            }
        }
    }

    #[test]
    fn test_adversarial_sft_and_cpt_edge_cases() {
        // 1. Empty pairs slice -> empty vec for all 5 formatters (+ ChatML with system prompt).
        let empty: &[TurnPair] = &[];
        assert!(format_sft_chatml(empty).is_empty());
        assert!(format_sft_chatml_with_system(empty, Some("System prompt")).is_empty());
        assert!(format_sft_sharegpt(empty).is_empty());
        assert!(format_sft_alpaca(empty).is_empty());
        assert!(format_sft_completions(empty).is_empty());
        assert!(format_cpt(empty, 512).is_empty());
        assert!(format_cpt(empty, 0).is_empty());

        // 2. Whitespace-only prompts/answers -> safely skipped.
        let ws_only_both = [
            make_pair("ws-empty", "", ""),
            make_pair("ws-ascii", "   \n\t\r\n  ", " \t \n "),
            make_pair("ws-unicode", "\u{00A0}\u{3000}", " \u{00A0}\n"),
        ];
        let ws_partial = [
            make_pair("ws-prompt", " \t\n\r\n ", "คำตอบภาษาไทย"),
            make_pair("ws-answer", "คำถามภาษาไทย", "   \u{00A0}\t "),
        ];
        let all_invalid_sft: Vec<TurnPair> = ws_only_both
            .iter()
            .chain(ws_partial.iter())
            .cloned()
            .collect();

        assert!(format_sft_chatml(&all_invalid_sft).is_empty());
        assert!(format_sft_chatml_with_system(&all_invalid_sft, Some("ระบบ")).is_empty());
        assert!(format_sft_sharegpt(&all_invalid_sft).is_empty());
        assert!(format_sft_alpaca(&all_invalid_sft).is_empty());
        assert!(format_sft_completions(&all_invalid_sft).is_empty());
        assert!(format_cpt(&ws_only_both, 512).is_empty());

        let valid_pair = make_pair(
            "thai-valid",
            "อธิบาย \"CPT\" แบบสั้น",
            "CPT คือการเทรนต่อยอดความรู้เฉพาะทางบนข้อความดิบ",
        );
        let mut mixed = all_invalid_sft;
        mixed.push(valid_pair.clone());
        assert_eq!(format_sft_chatml(&mixed).len(), 1);
        assert_eq!(format_sft_sharegpt(&mixed).len(), 1);
        assert_eq!(format_sft_alpaca(&mixed).len(), 1);
        assert_eq!(format_sft_completions(&mixed).len(), 1);

        // 3. Huge >25KB Thai single-paragraph CPT document split with max_pack_chars = 512.
        let thai_seed = "ปัญญาฟอร์จช่วยฝึกจัดการข้อมูลภาษาไทยที่รวดเร็วมีสระและวรรณยุกต์ซับซ้อนเช่นน้ำดื่มกี่กี้กี๊กี๋ผู้เชี่ยวชาญเครื่องมือปรับจูนโมเดลอัตโนมัติสำหรับองค์กรยุคใหม่ที่ต้องการความแม่นยำสูงและปลอดภัยครบถ้วนสมบูรณ์มาก";
        let huge_thai_doc = thai_seed.repeat(45);
        assert!(
            huge_thai_doc.len() >= 25 * 1024,
            "expected >= 25KB Thai doc, got {} bytes",
            huge_thai_doc.len()
        );
        assert!(!huge_thai_doc.contains('\n'));

        let cpt_rows = format_cpt(&[make_pair("huge-thai-cpt", "", &huge_thai_doc)], 512);
        assert!(cpt_rows.len() > 15);

        let mut reconstructed = String::with_capacity(huge_thai_doc.len());
        for (idx, row) in cpt_rows.iter().enumerate() {
            let serialized =
                serde_json::to_string(row).expect("CPT row must serialize to valid JSON");
            let parsed: serde_json::Value =
                serde_json::from_str(&serialized).expect("CPT row must deserialize as valid JSON");
            let text = parsed["text"]
                .as_str()
                .expect("CPT row must contain a string 'text' field");
            assert!(!text.is_empty(), "CPT row {idx} text must be non-empty");
            assert!(
                !text.trim().is_empty(),
                "CPT row {idx} text must not be whitespace-only"
            );
            assert!(
                text.chars().count() <= 512,
                "CPT row {idx} exceeded max_pack_chars=512: {}",
                text.chars().count()
            );
            let first = text
                .chars()
                .next()
                .expect("non-empty CPT text must have a first char");
            assert!(
                !is_thai_combining(first),
                "CPT row {idx} started with orphaned Thai combining mark: {first:?}"
            );
            reconstructed.push_str(text);
        }
        assert_eq!(reconstructed, huge_thai_doc);

        // 4. System prompt with quotes, newlines, backslashes, and Thai text -> clean JSON round-trip.
        let tricky_system = "คุณคือผู้ช่วย \"ปัญญาฟอร์จ\" (PanyaForge)\nกฎข้อที่ 1: ตอบเป็นภาษาไทยอย่างแม่นยำและห้ามเดา\nรูปแบบอ้างอิง: {\"mode\": \"strict\", \"path\": \"C:\\\\models\\\\thai\"} และ 'concise'";
        let sys_rows =
            format_sft_chatml_with_system(std::slice::from_ref(&valid_pair), Some(tricky_system));
        assert_eq!(sys_rows.len(), 1);

        let serialized =
            serde_json::to_string(&sys_rows[0]).expect("ChatML row with tricky system must serialize");
        assert!(
            !serialized.contains('\n'),
            "serialized JSONL row must escape embedded newlines"
        );
        let roundtrip: serde_json::Value =
            serde_json::from_str(&serialized).expect("ChatML row must round-trip cleanly as JSON");
        assert_eq!(roundtrip, sys_rows[0]);
        assert_eq!(roundtrip["source"], "thai-valid");
        assert_eq!(roundtrip["messages"][0]["role"], "system");
        assert_eq!(roundtrip["messages"][0]["content"], tricky_system);
        assert_eq!(roundtrip["messages"][1]["role"], "user");
        assert_eq!(roundtrip["messages"][1]["content"], valid_pair.prompt);
        assert_eq!(roundtrip["messages"][2]["role"], "assistant");
        assert_eq!(roundtrip["messages"][2]["content"], valid_pair.answer);
    }
}
